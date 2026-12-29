//! Settings and command-line construction for launching a local
//! `vllm serve` process from the app (the process handling lives in the
//! GUI). Pure so it can be unit-tested. Also builds `llama-server`
//! (llama.cpp) command lines, which serve the same OpenAI-compatible API
//! and run GGUF models the bundled engine is too old for (e.g. Inkling 2).

use serde::{Deserialize, Serialize};

/// Which server program the launcher starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ServerKind {
    #[default]
    Vllm,
    /// llama.cpp's `llama-server`.
    Llama,
}

impl ServerKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Vllm => "vLLM",
            Self::Llama => "llama-server (llama.cpp)",
        }
    }

    /// Short name for messages.
    pub fn short(self) -> &'static str {
        match self {
            Self::Vllm => "vLLM",
            Self::Llama => "llama-server",
        }
    }
}

/// Run inside WSL: start the first vLLM found, passing on the arguments.
const FIND_VLLM: &str = "for v in $HOME/vllm/bin/vllm $HOME/.ndforge/vllm/bin/vllm vllm; \
    do command -v $v >/dev/null && exec $v \"$@\"; done; \
    echo vLLM was not found inside WSL; exit 127";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VllmSettings {
    /// vLLM or llama-server.
    pub kind: ServerKind,
    /// llama-server launcher, split on whitespace (`llama-server`, or
    /// e.g. `wsl llama-server`).
    pub llama_command: String,
    /// llama-server model: a Hugging Face `owner/repo[:quant]` (downloaded
    /// by llama-server itself, projector included) or a path to a `.gguf`.
    pub llama_model: String,
    /// llama-server `--mmproj` (only with a `.gguf` path model).
    pub llama_mmproj: String,
    /// llama-server `-ngl`; 999 = offload everything.
    pub llama_gpu_layers: i32,
    /// llama-server `-c` context size; 0 = the model's default.
    pub llama_ctx: u32,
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
            kind: ServerKind::Vllm,
            llama_command: String::from("llama-server"),
            llama_model: String::new(),
            llama_mmproj: String::new(),
            llama_gpu_layers: 999,
            llama_ctx: 8192,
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
        if self.kind == ServerKind::Llama {
            return self.build_llama_command();
        }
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

    /// `(program, args)` for `llama-server`.
    fn build_llama_command(&self) -> Result<(String, Vec<String>), String> {
        let mut launcher = split_args(&self.llama_command);
        if launcher.is_empty() {
            return Err("Set the llama-server launcher command (e.g. `llama-server`).".into());
        }
        let model = self.llama_model.trim();
        if model.is_empty() {
            return Err(
                "Set the model: a Hugging Face repo such as ggml-org/Inkling-2-Mini-GGUF:IQ4_NL, \
                 or the path to a .gguf file."
                    .into(),
            );
        }
        let program = launcher.remove(0);
        let mut args = launcher;
        if model.to_lowercase().ends_with(".gguf") {
            args.extend(["-m".into(), model.to_owned()]);
            if !self.llama_mmproj.trim().is_empty() {
                args.extend(["--mmproj".into(), self.llama_mmproj.trim().to_owned()]);
            }
        } else {
            args.extend(["-hf".into(), model.to_owned()]);
        }
        args.extend(["--host".into(), "127.0.0.1".into()]);
        args.extend(["--port".into(), self.port.to_string()]);
        args.extend(["-ngl".into(), self.llama_gpu_layers.to_string()]);
        if self.llama_ctx > 0 {
            args.extend(["-c".into(), self.llama_ctx.to_string()]);
        }
        if !self.api_key.trim().is_empty() {
            args.extend(["--api-key".into(), self.api_key.trim().to_owned()]);
        }
        if !self.served_model_name.trim().is_empty() {
            args.extend(["--alias".into(), self.served_model_name.trim().to_owned()]);
        }
        args.extend(split_args(&self.extra_args));
        Ok((program, args))
    }

    /// For a server started through `wsl`: the command that ends it inside
    /// WSL. Killing `wsl.exe` on Windows leaves the Linux process running,
    /// still holding GPU memory. `None` for other launchers.
    pub fn wsl_stop_command(&self) -> Option<(String, Vec<String>)> {
        let (launcher, process) = match self.kind {
            ServerKind::Vllm => (&self.command, "vllm serve"),
            ServerKind::Llama => (&self.llama_command, "llama-server"),
        };
        let launcher = split_args(launcher);
        let program = launcher.first()?;
        let file = program.rsplit(['/', '\\']).next()?.to_ascii_lowercase();
        if file != "wsl" && file != "wsl.exe" {
            return None;
        }
        let mut args = Vec::new();
        if let Some(at) = launcher
            .iter()
            .position(|arg| arg == "-d" || arg == "--distribution")
        {
            args.extend(launcher.get(at..at + 2)?.iter().cloned());
        }
        // `--exec` runs pkill without a shell, so the pattern stays intact.
        // The end anchor keeps port 800 from matching 8000.
        args.extend(["--exec", "pkill", "-f"].map(str::to_owned));
        args.push(format!("{process}.*--port {}( |$)", self.port));
        Some((program.clone(), args))
    }

    /// The command for the "vLLM (this PC)" backend: `vllm serve <model>`.
    /// On Windows the default launcher (`vllm`) means "vLLM inside WSL",
    /// found in the usual places there.
    pub fn managed_command(
        &self,
        model: &str,
        windows: bool,
    ) -> Result<(String, Vec<String>), String> {
        if model.trim().is_empty() {
            return Err(
                "Set the model (a Hugging Face repo id, e.g. Qwen/Qwen3-VL-4B-Instruct).".into(),
            );
        }
        let mut settings = self.clone();
        settings.kind = ServerKind::Vllm;
        settings.model = model.trim().to_owned();
        if windows && settings.command.trim() == "vllm" {
            let (_, serve_args) = settings.build_command()?;
            let mut args: Vec<String> = ["--exec", "bash", "-lc", FIND_VLLM, "vllm"]
                .map(str::to_owned)
                .to_vec();
            args.extend(serve_args);
            return Ok(("wsl".to_owned(), args));
        }
        settings.build_command()
    }

    /// The stop command that goes with [`Self::managed_command`].
    pub fn managed_stop_command(&self, windows: bool) -> Option<(String, Vec<String>)> {
        let mut settings = self.clone();
        settings.kind = ServerKind::Vllm;
        if windows && settings.command.trim() == "vllm" {
            settings.command = "wsl".into();
        }
        settings.wsl_stop_command()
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
    fn only_wsl_launchers_get_a_stop_command() {
        let mut settings = VllmSettings {
            command: "wsl -d Ubuntu /home/u/vllm/bin/vllm".into(),
            port: 8000,
            ..VllmSettings::default()
        };
        let (program, args) = settings.wsl_stop_command().unwrap();
        assert_eq!(program, "wsl");
        assert_eq!(
            args,
            [
                "-d",
                "Ubuntu",
                "--exec",
                "pkill",
                "-f",
                "vllm serve.*--port 8000( |$)"
            ]
        );
        settings.command = "C:\\Windows\\System32\\WSL.EXE vllm".into();
        assert_eq!(settings.wsl_stop_command().unwrap().1[0], "--exec");
        settings.command = "vllm".into();
        assert_eq!(settings.wsl_stop_command(), None);
        settings.kind = ServerKind::Llama;
        settings.llama_command = "wsl llama-server".into();
        let (_, args) = settings.wsl_stop_command().unwrap();
        assert_eq!(args[3], "llama-server.*--port 8000( |$)");
    }

    #[test]
    fn managed_command_runs_in_wsl_on_windows() {
        let settings = VllmSettings::default();
        let (program, args) = settings.managed_command("org/model", true).unwrap();
        assert_eq!(program, "wsl");
        assert_eq!(args[..3], ["--exec", "bash", "-lc"]);
        assert_eq!(args[4..7], ["vllm", "serve", "org/model"]);
        let (_, stop) = settings.managed_stop_command(true).unwrap();
        assert_eq!(stop[..3], ["--exec", "pkill", "-f"]);

        let (program, args) = settings.managed_command("org/model", false).unwrap();
        assert_eq!((program.as_str(), args[0].as_str()), ("vllm", "serve"));
        assert_eq!(settings.managed_stop_command(false), None);
        assert!(settings.managed_command("  ", true).is_err());
    }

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
    fn builds_llama_server_command_for_repo_and_file() {
        let repo = VllmSettings {
            kind: ServerKind::Llama,
            llama_model: "ggml-org/Inkling-2-Mini-GGUF:IQ4_NL".into(),
            port: 8080,
            llama_ctx: 16384,
            api_key: "k".into(),
            served_model_name: "inkling".into(),
            extra_args: "--jinja".into(),
            ..Default::default()
        };
        let (program, args) = repo.build_command().unwrap();
        assert_eq!(program, "llama-server");
        assert_eq!(
            args,
            [
                "-hf",
                "ggml-org/Inkling-2-Mini-GGUF:IQ4_NL",
                "--host",
                "127.0.0.1",
                "--port",
                "8080",
                "-ngl",
                "999",
                "-c",
                "16384",
                "--api-key",
                "k",
                "--alias",
                "inkling",
                "--jinja",
            ]
        );
        let file = VllmSettings {
            kind: ServerKind::Llama,
            llama_command: "wsl llama-server".into(),
            llama_model: "/m/Model.Q4_K_M.GGUF".into(),
            llama_mmproj: "/m/mmproj.gguf".into(),
            llama_ctx: 0,
            ..Default::default()
        };
        let (program, args) = file.build_command().unwrap();
        assert_eq!(program, "wsl");
        assert_eq!(
            &args[..5],
            [
                "llama-server",
                "-m",
                "/m/Model.Q4_K_M.GGUF",
                "--mmproj",
                "/m/mmproj.gguf"
            ]
        );
        assert!(!args.contains(&"-c".to_string()));
        assert!(VllmSettings {
            kind: ServerKind::Llama,
            ..Default::default()
        }
        .build_command()
        .is_err());
    }

    #[test]
    fn old_settings_files_default_to_vllm() {
        let parsed: VllmSettings = toml::from_str("command = \"vllm\"\nmodel = \"m\"\n").unwrap();
        assert_eq!(parsed.kind, ServerKind::Vllm);
        assert_eq!(parsed.llama_gpu_layers, 999);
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
