//! Pure logic for the AI comparison feature, ported from
//! `auto_captioning/ai_comparison.py`. Candidates = prompt variants x
//! settings variants captioned on sample images (never applied), judged by
//! an LLM returning a JSON verdict. Everything here is network- and GUI-
//! free so the Python unit tests (`tests/test_ai_comparison.py`) map 1:1.
//!
//! Not ported by design: Unsloth Studio endpoint auto-detection
//! (`parse_unsloth_llama_command` / `detect_unsloth_endpoint`) is
//! transformers/Unsloth-Studio-specific.

use std::collections::BTreeMap;

use serde_json::Value;
use tg_core::settings::CaptionSettings;

/// Python `MAX_CANDIDATES`: cap the cartesian product so a stray selection
/// can't launch hundreds of captioning runs from one button press.
pub const MAX_CANDIDATES: usize = 24;

/// Python `candidate_label`: A..Z, AA, AB, ... (bijective base-26).
pub fn candidate_label(mut index: usize) -> String {
    let mut label = String::new();
    index += 1;
    while index > 0 {
        let (quotient, remainder) = ((index - 1) / 26, (index - 1) % 26);
        label.insert(0, (b'A' + remainder as u8) as char);
        index = quotient;
    }
    label
}

/// The generation-parameter subset of a settings candidate. Python stores a
/// raw `generation_parameters` dict; the Rust form keeps those fields flat
/// in `CaptionSettings`, so a variant carries the same flat overrides.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GenerationOverride {
    pub min_new_tokens: Option<u32>,
    pub max_tokens: Option<u32>,
    pub do_sample: Option<bool>,
    pub temperature: Option<f64>,
    pub top_k: Option<u32>,
    pub top_p: Option<f64>,
    pub repetition_penalty: Option<f64>,
}

impl GenerationOverride {
    fn apply_to(&self, settings: &mut CaptionSettings) {
        if let Some(value) = self.min_new_tokens {
            settings.min_new_tokens = value;
        }
        if let Some(value) = self.max_tokens {
            settings.max_tokens = value;
        }
        if let Some(value) = self.do_sample {
            settings.do_sample = value;
        }
        if let Some(value) = self.temperature {
            settings.temperature = value;
        }
        if let Some(value) = self.top_k {
            settings.top_k = value;
        }
        if let Some(value) = self.top_p {
            settings.top_p = value;
        }
        if let Some(value) = self.repetition_penalty {
            settings.repetition_penalty = value;
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SettingsVariant {
    pub name: String,
    pub generation: GenerationOverride,
}

#[derive(Debug, Clone)]
pub struct Candidate {
    pub label: String,
    pub prompt: String,
    pub settings_name: String,
    pub settings: CaptionSettings,
    pub description: String,
}

/// Python `build_candidates`. Blank prompts are skipped; an empty variant
/// list means "Current settings"; each candidate forces `Do not add to
/// tags` + `test_run_count = 0` (comparison captions are never applied and
/// a test-run pause has no handler here). The base is never mutated.
pub fn build_candidates(
    prompts: &[String],
    variants: &[SettingsVariant],
    base: &CaptionSettings,
) -> Vec<Candidate> {
    let prompts: Vec<&String> = prompts.iter().filter(|p| !p.trim().is_empty()).collect();
    if prompts.is_empty() {
        return Vec::new();
    }
    let current = GenerationOverride {
        min_new_tokens: Some(base.min_new_tokens),
        max_tokens: Some(base.max_tokens),
        do_sample: Some(base.do_sample),
        temperature: Some(base.temperature),
        top_k: Some(base.top_k),
        top_p: Some(base.top_p),
        repetition_penalty: Some(base.repetition_penalty),
    };
    let effective: Vec<CowVariant> = if variants.is_empty() {
        vec![CowVariant {
            name: "Current settings".to_string(),
            generation: current,
        }]
    } else {
        variants
            .iter()
            .map(|variant| CowVariant {
                name: variant.name.clone(),
                generation: variant.generation.clone(),
            })
            .collect()
    };
    let mut candidates = Vec::new();
    for prompt in prompts {
        for variant in &effective {
            if candidates.len() >= MAX_CANDIDATES {
                return candidates;
            }
            let mut settings = base.clone();
            settings.prompt = prompt.clone();
            variant.generation.apply_to(&mut settings);
            settings.caption_position = "Do not add to tags".to_string();
            settings.test_run_count = 0;
            let mut snippet: String = prompt
                .trim()
                .chars()
                .map(|c| if c == '\n' { ' ' } else { c })
                .collect();
            if snippet.chars().count() > 50 {
                snippet = format!("{}...", snippet.chars().take(50).collect::<String>());
            }
            let description = format!("\"{snippet}\" [{}]", variant.name);
            let index = candidates.len();
            candidates.push(Candidate {
                label: candidate_label(index),
                prompt: prompt.clone(),
                settings_name: variant.name.clone(),
                settings,
                description,
            });
        }
    }
    candidates
}

struct CowVariant {
    name: String,
    generation: GenerationOverride,
}

/// Captions collected for one sample image: candidate label -> caption.
pub type ImageCaptions = BTreeMap<String, String>;

/// Python `build_judge_prompt` (line-for-line).
pub fn build_judge_prompt(
    candidates: &[Candidate],
    results: &[(String, ImageCaptions)],
    target_description: &str,
) -> String {
    let labels: Vec<&str> = candidates.iter().map(|c| c.label.as_str()).collect();
    let mut lines = vec![
        "You are an expert judge of image captions used to train generative \
AI models. Several candidate captioning configurations (different command \
prompts and generation settings) were each run on the same sample images. \
Compare the captions they produced and decide which configuration is best."
            .to_string(),
        String::new(),
        "Judge caption quality on: accuracy to the image, useful visual \
detail, clarity, and suitability for training (no refusals, preambles, \
meta-commentary, or repeated filler). Penalize empty, truncated, or \
off-topic captions."
            .to_string(),
    ];
    if !target_description.is_empty() {
        lines.push(String::new());
        lines.push(format!(
            "The captions are intended for: {target_description}."
        ));
    }
    lines.push(String::new());
    lines.push("The candidates are:".to_string());
    for candidate in candidates {
        lines.push(format!("  {}: {}", candidate.label, candidate.description));
    }
    lines.push(String::new());
    lines.push("Captions per image:".to_string());
    for (image, captions) in results {
        lines.push(format!("Image: {image}"));
        for label in &labels {
            let caption = captions.get(*label).map(String::as_str).unwrap_or("");
            let caption = if caption.is_empty() {
                "(empty)"
            } else {
                caption
            };
            lines.push(format!("  {label}: {caption}"));
        }
        lines.push(String::new());
    }
    lines.extend(
        [
            "Reply with ONLY a JSON object (no markdown, no commentary) of this exact shape:",
            "{",
            "  \"per_image\": [{\"image\": \"<name>\", \"scores\": {\"<label>\": <0-10>}, \"best\": \"<label>\", \"comment\": \"<short>\"}],",
            "  \"overall\": {\"scores\": {\"<label>\": <0-10 average>}, \"ranking\": [\"<best label>\", \"...\"], \"best\": \"<label>\", \"reasoning\": \"<why the winner is best, 2-4 sentences>\"}",
            "}",
            &format!("Use exactly these candidate labels: {}.", labels.join(", ")),
        ]
        .map(str::to_string),
    );
    lines.join("\n")
}

/// Python `THINK_BLOCK_PATTERN.sub('', ...)`: remove every
/// `(?:<think>)?.*?</think>\s*` run, dotall.
pub fn strip_think_blocks(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(close) = rest.find("</think>") {
        // The non-greedy match starts at the last optional `<think>`
        // before the close tag (or the previous match end).
        let search_region = &rest[..close];
        let start = search_region.rfind("<think>").unwrap_or(0);
        out.push_str(&rest[..start]);
        let mut tail = &rest[close + "</think>".len()..];
        tail = tail.trim_start_matches([' ', '\n', '\r', '\t']);
        rest = tail;
    }
    out.push_str(rest);
    out
}

/// Python `_extract_json`: pull the first JSON object out of a response,
/// tolerating think blocks, markdown fences, and trailing commentary.
pub fn extract_json(text: &str) -> Option<Value> {
    let stripped = strip_think_blocks(text);
    let mut text = stripped.as_str().trim();
    // Markdown fence: ```(json)? ... { ... } ... ```
    if let Some(open) = text.find("```") {
        let after = &text[open + 3..];
        let body = after.strip_prefix("json").unwrap_or(after);
        if let Some(brace) = body.find('{') {
            let from_brace = &body[brace..];
            if let Some(close) = from_brace.find("```") {
                let inner = &from_brace[..close];
                if let Some(end) = inner.rfind('}') {
                    text = &from_brace[..=end];
                }
            }
        }
    }
    let start = text.find('{')?;
    let mut end = text.rfind('}')?;
    while end > start {
        if let Ok(value) = serde_json::from_str(&text[start..=end]) {
            return Some(value);
        }
        match text[start..end].rfind('}') {
            Some(offset) => end = start + offset,
            None => break,
        }
    }
    None
}

#[derive(Debug, Clone, PartialEq)]
pub struct Verdict {
    pub ranking: Vec<String>,
    pub scores: BTreeMap<String, f64>,
    pub best: Option<String>,
    pub reasoning: String,
    pub per_image: Vec<Value>,
    pub valid: bool,
}

/// Python `parse_judge_response`: normalize a judge response; malformed
/// input yields a fallback ranking (candidate order, valid=false) instead
/// of crashing.
pub fn parse_judge_response(text: &str, labels: &[String]) -> Verdict {
    let fallback = || Verdict {
        ranking: labels.to_vec(),
        scores: labels.iter().map(|label| (label.clone(), 0.0)).collect(),
        best: labels.first().cloned(),
        reasoning: "The judge did not return a usable ranking.".to_string(),
        per_image: Vec::new(),
        valid: false,
    };
    let Some(data) = extract_json(text) else {
        return fallback();
    };
    let Some(data) = data.as_object() else {
        return fallback();
    };
    let empty = serde_json::Map::new();
    let overall = data
        .get("overall")
        .and_then(Value::as_object)
        .unwrap_or(&empty);

    let raw_scores = overall.get("scores").and_then(Value::as_object);
    let mut scores = BTreeMap::new();
    for label in labels {
        let value = match raw_scores {
            Some(map) => map.get(label).and_then(|v| match v {
                Value::Number(number) => number.as_f64(),
                Value::String(text) => text.parse::<f64>().ok(),
                _ => None,
            }),
            None => None,
        };
        scores.insert(label.clone(), value.unwrap_or(0.0));
    }

    let mut ranking: Vec<String> = match overall.get("ranking").and_then(Value::as_array) {
        Some(list) => {
            let mut kept: Vec<String> = list
                .iter()
                .filter_map(Value::as_str)
                .filter(|label| labels.iter().any(|known| known == label))
                .map(str::to_string)
                .collect();
            let missing: Vec<String> = labels
                .iter()
                .filter(|label| !kept.iter().any(|kept_label| kept_label == *label))
                .cloned()
                .collect();
            kept.extend(missing);
            kept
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
        .filter(|best| labels.iter().any(|label| label == best))
        .map(str::to_string)
        .or_else(|| ranking.first().cloned());
    let reasoning = match overall.get("reasoning") {
        Some(Value::String(text)) => text.clone(),
        Some(other) => other.to_string(),
        None => String::new(),
    };
    let per_image = data
        .get("per_image")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    Verdict {
        ranking,
        scores,
        best,
        reasoning: reasoning.trim().to_string(),
        per_image,
        valid: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tg_core::settings::CaptionSettings;

    fn prompts(items: &[&str]) -> Vec<String> {
        items.iter().map(|p| p.to_string()).collect()
    }

    #[test]
    fn labels_are_bijective_base26() {
        // tests/test_ai_comparison.py invariants.
        assert_eq!(candidate_label(0), "A");
        assert_eq!(candidate_label(1), "B");
        assert_eq!(candidate_label(25), "Z");
        assert_eq!(candidate_label(26), "AA");
        assert_eq!(candidate_label(27), "AB");
        assert_eq!(candidate_label(51), "AZ");
        assert_eq!(candidate_label(52), "BA");
    }

    #[test]
    fn cartesian_order_and_forced_fields() {
        let base = CaptionSettings::default();
        let variants = vec![
            SettingsVariant {
                name: "Current settings".into(),
                generation: GenerationOverride::default(),
            },
            SettingsVariant {
                name: "Qwen3-VL".into(),
                generation: GenerationOverride {
                    temperature: Some(0.7),
                    ..Default::default()
                },
            },
        ];
        let candidates = build_candidates(&prompts(&["p1", "p2"]), &variants, &base);
        let labels: Vec<&str> = candidates.iter().map(|c| c.label.as_str()).collect();
        assert_eq!(labels, vec!["A", "B", "C", "D"]);
        assert_eq!(candidates[2].prompt, "p2");
        assert_eq!(candidates[3].settings_name, "Qwen3-VL");
        assert_eq!(candidates[3].settings.temperature, 0.7);
        assert_eq!(candidates[1].settings.temperature, base.temperature);
        for candidate in &candidates {
            assert_eq!(candidate.settings.caption_position, "Do not add to tags");
            assert_eq!(candidate.settings.test_run_count, 0);
        }
        // Base is never mutated.
        assert_eq!(base.temperature, CaptionSettings::default().temperature);
    }

    #[test]
    fn blanks_skipped_and_cap_enforced() {
        let base = CaptionSettings::default();
        let many: Vec<String> = (0..30).map(|i| format!("prompt {i}")).collect();
        let candidates = build_candidates(&many, &[], &base);
        assert_eq!(candidates.len(), MAX_CANDIDATES);
        let with_blanks = build_candidates(&prompts(&["", "  ", "real"]), &[], &base);
        assert_eq!(with_blanks.len(), 1);
        assert_eq!(with_blanks[0].settings_name, "Current settings");
        assert!(build_candidates(&prompts(&["", "  "]), &[], &base).is_empty());
    }

    #[test]
    fn judge_prompt_contains_everything() {
        let base = CaptionSettings::default();
        let candidates = build_candidates(&prompts(&["describe {tags}"]), &[], &base);
        let mut captions = ImageCaptions::new();
        captions.insert("A".to_string(), "a caption".to_string());
        let prompt = build_judge_prompt(
            &candidates,
            &[("one.png".to_string(), captions)],
            "SDXL training captions",
        );
        assert!(prompt.contains("A: \"describe {tags}\" [Current settings]"));
        assert!(prompt.contains("Image: one.png"));
        assert!(prompt.contains("  A: a caption"));
        assert!(prompt.contains("The captions are intended for: SDXL training"));
        assert!(prompt.contains("Use exactly these candidate labels: A."));
        assert!(prompt.contains("\"ranking\""));
    }

    #[test]
    fn judge_prompt_marks_missing_captions_empty() {
        let base = CaptionSettings::default();
        let candidates = build_candidates(&prompts(&["x", "y"]), &[], &base);
        let captions = ImageCaptions::new();
        let prompt = build_judge_prompt(&candidates, &[("i.png".to_string(), captions)], "");
        assert!(prompt.contains("A: (empty)"));
        assert!(prompt.contains("B: (empty)"));
        assert!(!prompt.contains("intended for"));
    }

    #[test]
    fn extract_json_tolerates_fences_and_think_blocks() {
        let fenced = "```json\n{\"overall\": {\"best\": \"A\"}}\n```";
        assert_eq!(
            extract_json(fenced).unwrap()["overall"]["best"].as_str(),
            Some("A")
        );
        let thought = "<think>planning</think>{\"overall\": {\"best\": \"B\"}}";
        assert_eq!(
            extract_json(thought).unwrap()["overall"]["best"].as_str(),
            Some("B")
        );
        let trailing = "Here you go: {\"a\": 1} hope that helps!";
        assert_eq!(extract_json(trailing).unwrap()["a"].as_i64(), Some(1));
        assert!(extract_json("no json here").is_none());
    }

    #[test]
    fn parse_valid_response() {
        let labels = prompts(&["A", "B"]);
        let text = r#"{"per_image": [{"image": "x.png"}], "overall": {"scores": {"A": 9, "B": "7.5"}, "ranking": ["A", "B"], "best": "A", "reasoning": " A wins. "}}"#;
        let verdict = parse_judge_response(text, &labels);
        assert!(verdict.valid);
        assert_eq!(verdict.best.as_deref(), Some("A"));
        assert_eq!(verdict.scores["B"], 7.5);
        assert_eq!(verdict.reasoning, "A wins.");
        assert_eq!(verdict.per_image.len(), 1);
    }

    #[test]
    fn parse_repairs_ranking_and_rejects_bad_best() {
        let labels = prompts(&["A", "B", "C"]);
        let text =
            r#"{"overall": {"ranking": ["B", "bogus"], "best": "Z", "scores": {"C": "high"}}}"#;
        let verdict = parse_judge_response(text, &labels);
        assert!(verdict.valid);
        // Unknown labels dropped; omitted labels appended in candidate order.
        assert_eq!(verdict.ranking, vec!["B", "A", "C"]);
        // Invalid best falls back to the ranking head; bad score coerces to 0.
        assert_eq!(verdict.best.as_deref(), Some("B"));
        assert_eq!(verdict.scores["C"], 0.0);
    }

    #[test]
    fn parse_fallbacks() {
        let labels = prompts(&["A", "B"]);
        // Non-list ranking -> sort by score descending.
        let verdict = parse_judge_response(
            r#"{"overall": {"ranking": "A then B", "scores": {"A": 1, "B": 5}}}"#,
            &labels,
        );
        assert_eq!(verdict.ranking, vec!["B", "A"]);
        // No JSON at all -> fallback.
        let verdict = parse_judge_response("I think A is better!", &labels);
        assert!(!verdict.valid);
        assert_eq!(verdict.ranking, labels);
        assert_eq!(verdict.best.as_deref(), Some("A"));
        assert_eq!(verdict.scores["A"], 0.0);
        // Empty JSON object -> valid but degraded.
        let verdict = parse_judge_response("{}", &labels);
        assert!(verdict.valid);
        assert_eq!(verdict.ranking, vec!["A", "B"]);
    }
}
