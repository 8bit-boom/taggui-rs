//! Core of the one-button AI comparison, port of
//! `auto_captioning/ai_comparison.py`: build prompt x settings
//! candidates, build the judging prompt, parse the judge's verdict
//! defensively, call an OpenAI-compatible judge server, and detect an
//! Unsloth Studio endpoint. Pure except `judge_captions` /
//! `detect_unsloth_endpoint`.

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::Value;

use crate::client::{EndpointConfig, GenerationParams};

/// Cap on prompts x settings so one click can't launch hundreds of runs.
pub const MAX_CANDIDATES: usize = 24;

#[derive(Debug, Clone)]
pub struct SettingsCandidate {
    pub name: String,
    pub params: GenerationParams,
}

#[derive(Debug, Clone)]
pub struct Candidate {
    pub label: String,
    pub prompt: String,
    pub settings_name: String,
    pub params: GenerationParams,
    pub description: String,
}

/// A, B, ... Z, AA, AB, ...
pub fn candidate_label(index: usize) -> String {
    let mut label = String::new();
    let mut n = index + 1;
    while n > 0 {
        let remainder = (n - 1) % 26;
        n = (n - 1) / 26;
        label.insert(0, (b'A' + remainder as u8) as char);
    }
    label
}

pub fn build_candidates(
    prompt_candidates: &[String],
    settings_candidates: &[SettingsCandidate],
    base: &GenerationParams,
) -> Vec<Candidate> {
    let prompts: Vec<&String> = prompt_candidates
        .iter()
        .filter(|p| !p.trim().is_empty())
        .collect();
    let default_settings = [SettingsCandidate {
        name: "Current settings".to_owned(),
        params: base.clone(),
    }];
    let settings: &[SettingsCandidate] = if settings_candidates.is_empty() {
        &default_settings
    } else {
        settings_candidates
    };
    let mut candidates = Vec::new();
    for prompt in prompts {
        for setting in settings {
            if candidates.len() >= MAX_CANDIDATES {
                return candidates;
            }
            let snippet = prompt.trim().replace('\n', " ");
            let snippet = if snippet.chars().count() > 50 {
                format!("{}...", snippet.chars().take(50).collect::<String>())
            } else {
                snippet
            };
            candidates.push(Candidate {
                label: candidate_label(candidates.len()),
                prompt: prompt.clone(),
                settings_name: setting.name.clone(),
                params: setting.params.clone(),
                description: format!("\"{snippet}\" [{}]", setting.name),
            });
        }
    }
    candidates
}

/// One sampled image's captions keyed by candidate label.
pub struct ImageResult {
    pub image: String,
    pub captions: BTreeMap<String, String>,
}

pub fn build_judge_prompt(
    candidates: &[Candidate],
    results: &[ImageResult],
    target_description: &str,
) -> String {
    let labels: Vec<&str> = candidates.iter().map(|c| c.label.as_str()).collect();
    let mut lines: Vec<String> = vec![
        "You are an expert judge of image captions used to train generative AI models. \
         Several candidate captioning configurations (different command prompts and \
         generation settings) were each run on the same sample images. Compare the \
         captions they produced and decide which configuration is best."
            .into(),
        String::new(),
        "Judge caption quality on: accuracy to the image, useful visual detail, clarity, \
         and suitability for training (no refusals, preambles, meta-commentary, or \
         repeated filler). Penalize empty, truncated, or off-topic captions."
            .into(),
    ];
    if !target_description.is_empty() {
        lines.push(String::new());
        lines.push(format!(
            "The captions are intended for: {target_description}."
        ));
    }
    lines.push(String::new());
    lines.push("The candidates are:".into());
    for candidate in candidates {
        lines.push(format!("  {}: {}", candidate.label, candidate.description));
    }
    lines.push(String::new());
    lines.push("Captions per image:".into());
    for result in results {
        lines.push(format!("Image: {}", result.image));
        for label in &labels {
            let caption = result
                .captions
                .get(*label)
                .filter(|c| !c.is_empty())
                .map_or("(empty)", String::as_str);
            lines.push(format!("  {label}: {caption}"));
        }
        lines.push(String::new());
    }
    lines.extend([
        "Reply with ONLY a JSON object (no markdown, no commentary) of this exact shape:".into(),
        "{".into(),
        "  \"per_image\": [{\"image\": \"<name>\", \"scores\": {\"<label>\": <0-10>}, \
         \"best\": \"<label>\", \"comment\": \"<short>\"}],"
            .into(),
        "  \"overall\": {\"scores\": {\"<label>\": <0-10 average>}, \
         \"ranking\": [\"<best label>\", \"...\"], \"best\": \"<label>\", \
         \"reasoning\": \"<why the winner is best, 2-4 sentences>\"}"
            .into(),
        "}".into(),
        format!("Use exactly these candidate labels: {}.", labels.join(", ")),
    ]);
    lines.join("\n")
}

/// `THINK_BLOCK_PATTERN` (`(?:<think>)?.*?</think>\s*`): drop everything
/// up to and including the first `</think>` (plus trailing whitespace).
pub fn strip_think_block(text: &str) -> String {
    match text.find("</think>") {
        Some(end) => text[end + "</think>".len()..].trim_start().to_owned(),
        None => text.to_owned(),
    }
}

/// First JSON object in a model response; tolerates think blocks, code
/// fences and trailing commentary.
pub fn extract_json(text: &str) -> Option<Value> {
    let text = strip_think_block(text);
    let mut text = text.trim().to_owned();
    if let Some(fence_start) = text.find("```") {
        let after = &text[fence_start + 3..];
        let after = after.strip_prefix("json").unwrap_or(after);
        if let Some(fence_end) = after.find("```") {
            let inner = after[..fence_end].trim().to_owned();
            if inner.starts_with('{') {
                text = inner;
            }
        }
    }
    let start = text.find('{')?;
    let mut end = text.rfind('}')?;
    while end > start {
        if let Ok(value) = serde_json::from_str::<Value>(&text[start..=end]) {
            return Some(value);
        }
        end = text[start..end].rfind('}').map(|p| p + start)?;
    }
    None
}

#[derive(Debug, Clone, PartialEq)]
pub struct Verdict {
    pub ranking: Vec<String>,
    pub scores: BTreeMap<String, f64>,
    pub best: Option<String>,
    pub reasoning: String,
    pub valid: bool,
}

pub fn parse_judge_response(text: &str, labels: &[String]) -> Verdict {
    let fallback = Verdict {
        ranking: labels.to_vec(),
        scores: labels.iter().map(|l| (l.clone(), 0.0)).collect(),
        best: labels.first().cloned(),
        reasoning: "The judge did not return a usable ranking.".into(),
        valid: false,
    };
    let Some(data) = extract_json(text) else {
        return fallback;
    };
    let Some(overall) = data.get("overall").filter(|v| v.is_object()) else {
        // Valid JSON, but no overall block: Python treats it as empty.
        return finish_verdict(&Value::Null, labels);
    };
    finish_verdict(overall, labels)
}

fn finish_verdict(overall: &Value, labels: &[String]) -> Verdict {
    let raw_scores = overall.get("scores");
    let scores: BTreeMap<String, f64> = labels
        .iter()
        .map(|label| {
            let value = raw_scores
                .and_then(|s| s.get(label))
                .and_then(|v| match v {
                    Value::Number(n) => n.as_f64(),
                    Value::String(s) => s.trim().parse().ok(),
                    _ => None,
                })
                .unwrap_or(0.0);
            (label.clone(), value)
        })
        .collect();
    let mut ranking: Vec<String> = match overall.get("ranking").and_then(Value::as_array) {
        Some(list) => {
            let mut ranked: Vec<String> = list
                .iter()
                .filter_map(Value::as_str)
                .filter(|l| labels.iter().any(|x| x == l))
                .map(str::to_owned)
                .collect();
            for label in labels {
                if !ranked.contains(label) {
                    ranked.push(label.clone());
                }
            }
            ranked
        }
        None => {
            let mut sorted = labels.to_vec();
            sorted.sort_by(|a, b| {
                scores[b]
                    .partial_cmp(&scores[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            sorted
        }
    };
    if ranking.is_empty() {
        ranking = labels.to_vec();
    }
    let best = overall
        .get("best")
        .and_then(Value::as_str)
        .filter(|b| labels.iter().any(|l| l == b))
        .map(str::to_owned)
        .or_else(|| ranking.first().cloned());
    let reasoning = match overall.get("reasoning") {
        Some(Value::String(s)) => s.trim().to_owned(),
        Some(Value::Null) | None => String::new(),
        Some(other) => other.to_string(),
    };
    Verdict {
        ranking,
        scores,
        best,
        reasoning,
        valid: true,
    }
}

/// Send the judging prompt to an OpenAI-compatible server (greedy) and
/// return the raw response text.
pub fn judge_captions(
    base_url: &str,
    api_key: &str,
    model: &str,
    judge_prompt: &str,
) -> Result<String, String> {
    let config = EndpointConfig {
        base_url: base_url.to_owned(),
        api_key: Some(api_key.to_owned()),
        model_name: Some(model.to_owned()),
    };
    let resolved = config.resolve_model_name().map_err(|error| {
        format!(
            "Could not reach a judge model at {base_url} ({error}). Start a local \
             OpenAI-compatible server (Ollama / vLLM / llama.cpp) serving a capable LLM, \
             or set the judge model name explicitly."
        )
    })?;
    let base = config.base_url().map_err(|e| e.to_string())?;
    let payload = serde_json::json!({
        "model": resolved,
        "messages": [{"role": "user", "content": judge_prompt}],
        "temperature": 0,
        "max_tokens": 2000,
    });
    let mut request = reqwest::blocking::Client::new()
        .post(format!("{base}/chat/completions"))
        .timeout(std::time::Duration::from_secs(900))
        .json(&payload);
    if !api_key.trim().is_empty() {
        request = request.bearer_auth(api_key.trim());
    }
    let response: Value = request
        .send()
        .and_then(|r| r.error_for_status())
        .map_err(|e| e.to_string())?
        .json()
        .map_err(|e| e.to_string())?;
    response["choices"][0]["message"]["content"]
        .as_str()
        .map(str::to_owned)
        .ok_or_else(|| format!("The judge server returned an unexpected response: {response}"))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnslothCommand {
    pub port: u16,
    pub api_key_file: Option<String>,
    pub alias: Option<String>,
}

fn word_after(line: &str, flag: &str) -> Option<String> {
    let mut parts = line.split_whitespace();
    while let Some(part) = parts.next() {
        if part == flag {
            return parts.next().map(str::to_owned);
        }
    }
    None
}

/// `parse_unsloth_llama_command`.
pub fn parse_unsloth_llama_command(line: &str) -> Option<UnslothCommand> {
    if !line.contains("llama-server") || !line.contains("--port") {
        return None;
    }
    let port = word_after(line, "--port")?.parse().ok()?;
    Some(UnslothCommand {
        port,
        api_key_file: word_after(line, "--api-key-file"),
        alias: word_after(line, "--alias"),
    })
}

/// `(base_url, api_key, model)` of the model loaded in Unsloth Studio.
pub fn detect_unsloth_endpoint(studio_home: Option<&Path>) -> Option<(String, String, String)> {
    let home = match studio_home {
        Some(home) => home.to_path_buf(),
        None => dirs_home()?.join(".unsloth").join("studio"),
    };
    let mut logs: Vec<_> = std::fs::read_dir(home.join("logs"))
        .ok()?
        .flatten()
        .filter(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            name.starts_with("backend-") && name.ends_with(".log")
        })
        .filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path())))
        .collect();
    logs.sort_by_key(|entry| std::cmp::Reverse(entry.0));
    for (_, path) in logs {
        let Ok(bytes) = std::fs::read(&path) else {
            continue;
        };
        let text = String::from_utf8_lossy(&bytes);
        let Some(line) = text.lines().rfind(|l| l.contains("Starting llama-server:")) else {
            continue;
        };
        let Some(command) = parse_unsloth_llama_command(line) else {
            continue;
        };
        let api_key = command
            .api_key_file
            .and_then(|f| std::fs::read_to_string(f).ok())
            .map(|k| k.trim().to_owned())
            .unwrap_or_default();
        return Some((
            format!("http://127.0.0.1:{}/v1", command.port),
            api_key,
            command.alias.unwrap_or_default(),
        ));
    }
    None
}

fn dirs_home() -> Option<std::path::PathBuf> {
    std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(Into::into)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn labels(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn labels_roll_over() {
        assert_eq!(candidate_label(0), "A");
        assert_eq!(candidate_label(25), "Z");
        assert_eq!(candidate_label(26), "AA");
        assert_eq!(candidate_label(27), "AB");
    }

    #[test]
    fn candidates_are_capped_and_described() {
        let prompts: Vec<String> = (0..30).map(|i| format!("prompt {i}")).collect();
        let base = GenerationParams::default();
        let c = build_candidates(&prompts, &[], &base);
        assert_eq!(c.len(), MAX_CANDIDATES);
        assert_eq!(c[0].description, "\"prompt 0\" [Current settings]");
        assert!(build_candidates(&[" ".into()], &[], &base).is_empty());
    }

    #[test]
    fn parses_fenced_and_noisy_verdicts() {
        let l = labels(&["A", "B", "C"]);
        let text = "<think>hmm</think>\n```json\n{\"overall\": {\"scores\": {\"A\": 3, \"B\": \"8.5\"}, \
                    \"ranking\": [\"B\", \"A\", \"Z\"], \"best\": \"B\", \"reasoning\": \" B wins \"}}\n```\nthanks";
        let v = parse_judge_response(text, &l);
        assert!(v.valid);
        assert_eq!(v.ranking, labels(&["B", "A", "C"]));
        assert_eq!(v.scores["B"], 8.5);
        assert_eq!(v.scores["C"], 0.0);
        assert_eq!(v.best.as_deref(), Some("B"));
        assert_eq!(v.reasoning, "B wins");
        // Trailing prose after the object.
        let v = parse_judge_response("{\"overall\": {\"best\": \"C\"}} trailing {oops}", &l);
        assert_eq!(v.best.as_deref(), Some("C"));
        // Garbage -> fallback.
        let v = parse_judge_response("no json here", &l);
        assert!(!v.valid);
        assert_eq!(v.ranking, l);
    }

    #[test]
    fn ranking_falls_back_to_scores_and_bad_best_to_top() {
        let l = labels(&["A", "B"]);
        let v = parse_judge_response(
            "{\"overall\": {\"scores\": {\"A\": 1, \"B\": 9}, \"best\": \"nope\"}}",
            &l,
        );
        assert_eq!(v.ranking, labels(&["B", "A"]));
        assert_eq!(v.best.as_deref(), Some("B"));
    }

    #[test]
    fn judge_prompt_lists_everything() {
        let base = GenerationParams::default();
        let cands = build_candidates(&["p".into()], &[], &base);
        let mut captions = BTreeMap::new();
        captions.insert("A".to_string(), String::new());
        let prompt = build_judge_prompt(
            &cands,
            &[ImageResult {
                image: "x.png".into(),
                captions,
            }],
            "SDXL",
        );
        assert!(prompt.contains("The captions are intended for: SDXL."));
        assert!(prompt.contains("  A: (empty)"));
        assert!(prompt.ends_with("Use exactly these candidate labels: A."));
    }

    #[test]
    fn unsloth_line_parsing() {
        let line = "INFO Starting llama-server: llama-server -m x.gguf --port 8123 \
                    --api-key-file /tmp/k --alias qwen";
        let c = parse_unsloth_llama_command(line).unwrap();
        assert_eq!(c.port, 8123);
        assert_eq!(c.api_key_file.as_deref(), Some("/tmp/k"));
        assert_eq!(c.alias.as_deref(), Some("qwen"));
        assert!(parse_unsloth_llama_command("llama-server -m x").is_none());
    }
}
