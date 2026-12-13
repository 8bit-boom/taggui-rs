//! Settings and command-line construction for launching a local
//! `vllm serve` process from the app (the process handling lives in the
//! GUI). Pure so it can be unit-tested.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VllmSettings {
    /// Launcher, split on whitespace: `vllm`, or e.g. `wsl vllm` /
    /// `python -m vllm.entrypoints.openai.api_server` style prefixes.
    pub command: String,
    /// Hugging Face repo id or local path.
    pub model: String,
    pub port: u16,
    /// `--gpu-memory-utilization` (0.1 - 1.0).
    pub gpu_memory_utilization: f64,
    /// `--max-model-len`; 0 = let vLLM decide.
    pub max_model_len: u32,
    /// `--tensor-parallel-size`.
    pub tensor_parallel_size: u32,
    /// `--api-key`; empty = none.
    pub api_key: String,
    /// `--served-model-name`; empty = the model id.
    pub served_model_name: String,
    /// Extra arguments, shell-style quoting, e.g. `--dtype bfloat16`.
    pub extra_args: String,
}

impl Default for VllmSettings {
    fn default() -> Self {
        Self {
            command: String::from("vllm"),
            model: String::new(),
            port: 8000,
            gpu_memory_utilization: 0.90,
            max_model_len: 0,
            tensor_parallel_size: 1,
            api_key: String::new(),
            served_model_name: String::new(),
            extra_args: String::new(),
        }
    }
}

/// Split a command line on whitespace, honouring single/double quotes and
/// backslash escapes outside single quotes.
pub fn split_args(text: &str) -> Vec<String> {
    let mut args = Vec::new();
    let mut current = String::new();
    let mut in_token = false;
    let mut quote: Option<char> = None;
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        match quote {
            Some(q) if c == q => quote = None,
            Some('"') if c == '\\' && matches!(chars.peek(), Some('"') | Some('\\')) => {
                current.push(chars.next().unwrap());
            }
            Some(_) => current.push(c),
            None => match c {
                '"' | '\'' => {
                    quote = Some(c);
                    in_token = true;
                }
                c if c.is_whitespace() => {
                    if in_token {
                        args.push(std::mem::take(&mut current));
                        in_token = false;
                    }
                }
                _ => {
                    current.push(c);
                    in_token = true;
                }
            },
        }
    }
    if in_token {
        args.push(current);
    }
    args
}

impl VllmSettings {
    /// `(program, args)` for `<command> serve <model> ...`. Errors with a
    /// message the UI can show.
    pub fn build_command(&self) -> Result<(String, Vec<String>), String> {
        let mut launcher = split_args(&self.command);
        if launcher.is_empty() {
            return Err("Set the vLLM launcher command (e.g. `vllm`).".into());
        }
        if self.model.trim().is_empty() {
            return Err("Set the model (a Hugging Face repo id or a local path).".into());
        }
        let program = launcher.remove(0);
        let mut args = launcher;
        args.push("serve".into());
        args.push(self.model.trim().to_owned());
        args.extend(["--port".into(), self.port.to_string()]);
        args.extend([
            "--gpu-memory-utilization".into(),
            format!("{}", self.gpu_memory_utilization.clamp(0.1, 1.0)),
        ]);
        if self.max_model_len > 0 {
            args.extend(["--max-model-len".into(), self.max_model_len.to_string()]);
        }
        if self.tensor_parallel_size > 1 {
            args.extend([
                "--tensor-parallel-size".into(),
                self.tensor_parallel_size.to_string(),
            ]);
        }
        if !self.api_key.trim().is_empty() {
            args.extend(["--api-key".into(), self.api_key.trim().to_owned()]);
        }
        if !self.served_model_name.trim().is_empty() {
            args.extend([
                "--served-model-name".into(),
                self.served_model_name.trim().to_owned(),
            ]);
        }
        args.extend(split_args(&self.extra_args));
        Ok((program, args))
    }

    /// The OpenAI-compatible base URL the launched server will answer on.
    pub fn base_url(&self) -> String {
        format!("http://127.0.0.1:{}/v1", self.port)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_with_quotes() {
        assert_eq!(
            split_args(r#"--a "b c" 'd e' f\ g "x\"y" """#),
            vec!["--a", "b c", "d e", "f\\", "g", "x\"y", ""]
        );
        assert!(split_args("   ").is_empty());
    }

    #[test]
    fn builds_command() {
        let settings = VllmSettings {
            command: "wsl vllm".into(),
            model: " Qwen/Qwen3-VL-8B-Instruct ".into(),
            max_model_len: 8192,
            tensor_parallel_size: 2,
            api_key: "k".into(),
            served_model_name: "qwen".into(),
            extra_args: "--dtype bfloat16 --limit-mm-per-prompt '{\"image\": 1}'".into(),
            ..Default::default()
        };
        let (program, args) = settings.build_command().unwrap();
        assert_eq!(program, "wsl");
        assert_eq!(
            args,
            [
                "vllm",
                "serve",
                "Qwen/Qwen3-VL-8B-Instruct",
                "--port",
                "8000",
                "--gpu-memory-utilization",
                "0.9",
                "--max-model-len",
                "8192",
                "--tensor-parallel-size",
                "2",
                "--api-key",
                "k",
                "--served-model-name",
                "qwen",
                "--dtype",
                "bfloat16",
                "--limit-mm-per-prompt",
                "{\"image\": 1}",
            ]
        );
        assert_eq!(settings.base_url(), "http://127.0.0.1:8000/v1");
    }

    #[test]
    fn rejects_missing_model_or_command() {
        assert!(VllmSettings::default().build_command().is_err());
        let s = VllmSettings {
            command: " ".into(),
            model: "m".into(),
            ..Default::default()
        };
        assert!(s.build_command().is_err());
    }
}
