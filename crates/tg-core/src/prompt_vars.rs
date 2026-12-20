//! Prompt template variables, port of `replace_template_variables` in
//! `auto_captioning/auto_captioning_model.py`: `{tags}`, `{name}`,
//! `{directory}` / `{folder}` (case-insensitive) are replaced per image;
//! `\{` and `\}` escape literal braces. Unknown variables are left as-is.
//!
//! Model chains add the outputs of earlier steps for the same image:
//! `{step1}`, `{step2}`, ... (1-based), `{previous}` / `{last}` (the most
//! recent step) and `{captions}` (every non-empty earlier output, labelled).

use std::path::Path;

/// The caption one earlier model-chain step produced for an image.
/// `label` names the model; `text` is empty when that step produced nothing
/// for the image (it failed, or it was not reached).
#[derive(Clone, Debug, PartialEq)]
pub struct StepOutput {
    pub label: String,
    pub text: String,
}

pub fn replace_template_variables(text: &str, tags: &[String], image_path: &Path) -> String {
    replace_template_variables_with_steps(text, tags, image_path, &[])
}

/// Like [`replace_template_variables`], also expanding the earlier chain
/// step outputs for this image (`steps[0]` is step 1).
pub fn replace_template_variables_with_steps(
    text: &str,
    tags: &[String],
    image_path: &Path,
    steps: &[StepOutput],
) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c == '\\' && i + 1 < chars.len() && (chars[i + 1] == '{' || chars[i + 1] == '}') {
            out.push(chars[i + 1]); // unescape
            i += 2;
            continue;
        }
        if c == '{' {
            // `{[^{}]+}` with an unescaped closing brace.
            let mut j = i + 1;
            while j < chars.len() && chars[j] != '{' && chars[j] != '}' {
                j += 1;
            }
            if j < chars.len() && chars[j] == '}' && j > i + 1 && chars[j - 1] != '\\' {
                let name: String = chars[i + 1..j].iter().collect();
                if let Some(value) = variable(&name.to_lowercase(), tags, image_path, steps) {
                    out.push_str(&value);
                    i = j + 1;
                    continue;
                }
            }
        }
        out.push(c);
        i += 1;
    }
    out
}

fn variable(name: &str, tags: &[String], path: &Path, steps: &[StepOutput]) -> Option<String> {
    match name {
        "tags" => Some(tags.join(", ")),
        "name" => Some(
            path.file_stem()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned(),
        ),
        "directory" | "folder" => Some(
            path.parent()
                .and_then(|p| p.file_name())
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned(),
        ),
        "previous" | "last" => Some(
            steps
                .last()
                .map(|step| step.text.clone())
                .unwrap_or_default(),
        ),
        "captions" => Some(
            steps
                .iter()
                .enumerate()
                .filter(|(_, step)| !step.text.is_empty())
                .map(|(index, step)| {
                    format!("Caption {} ({}): {}", index + 1, step.label, step.text)
                })
                .collect::<Vec<String>>()
                .join("\n\n"),
        ),
        _ => step_variable(name, steps),
    }
}

/// `{stepN}`: digits only, 1-based. Out of range (including `{step0}`) is
/// empty; a bare `{step}` is not a variable and stays literal.
fn step_variable(name: &str, steps: &[StepOutput]) -> Option<String> {
    let digits = name.strip_prefix("step")?;
    if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let number: usize = digits.parse().unwrap_or(0);
    Some(
        number
            .checked_sub(1)
            .and_then(|index| steps.get(index))
            .map(|step| step.text.clone())
            .unwrap_or_default(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn step(label: &str, text: &str) -> StepOutput {
        StepOutput {
            label: label.to_string(),
            text: text.to_string(),
        }
    }

    #[test]
    fn replaces_known_variables() {
        let tags = vec!["a".to_string(), "b".to_string()];
        let path = Path::new("/data/set1/img01.png");
        assert_eq!(
            replace_template_variables("Tags: {Tags}; {name} in {FOLDER}/{directory}", &tags, path),
            "Tags: a, b; img01 in set1/set1"
        );
        assert_eq!(
            replace_template_variables(r"literal \{tags\} and {unknown}", &tags, path),
            "literal {tags} and {unknown}"
        );
        assert_eq!(
            replace_template_variables("no vars {", &tags, path),
            "no vars {"
        );
    }

    #[test]
    fn step_variables_expand_to_earlier_outputs() {
        let path = Path::new("/data/set1/img01.png");
        let steps = [
            step("WD tagger", "1girl, smile"),
            step("Qwen", "A girl smiles."),
            step("JoyCaption", "A smiling girl in a park."),
        ];
        let expand = |text: &str| replace_template_variables_with_steps(text, &[], path, &steps);
        assert_eq!(expand("{step1}"), "1girl, smile");
        assert_eq!(expand("{STEP2}"), "A girl smiles.");
        assert_eq!(expand("{step3}"), "A smiling girl in a park.");
        assert_eq!(expand("{previous}"), "A smiling girl in a park.");
        assert_eq!(expand("{Last}"), "A smiling girl in a park.");
        assert_eq!(
            expand("{captions}"),
            "Caption 1 (WD tagger): 1girl, smile\n\n\
             Caption 2 (Qwen): A girl smiles.\n\n\
             Caption 3 (JoyCaption): A smiling girl in a park."
        );
    }

    #[test]
    fn out_of_range_step_variables_are_empty() {
        let path = Path::new("/data/img.png");
        let steps = [step("A", "one")];
        let expand = |text: &str| replace_template_variables_with_steps(text, &[], path, &steps);
        assert_eq!(expand("[{step0}]"), "[]");
        assert_eq!(expand("[{step2}]"), "[]");
        assert_eq!(expand("[{step99}]"), "[]");
        assert_eq!(expand("[{step99999999999999999999999}]"), "[]");
    }

    #[test]
    fn bare_step_stays_literal() {
        let path = Path::new("/data/img.png");
        let steps = [step("A", "one")];
        let expand = |text: &str| replace_template_variables_with_steps(text, &[], path, &steps);
        assert_eq!(expand("{step}"), "{step}");
        assert_eq!(expand("{stepx}"), "{stepx}");
        assert_eq!(expand("{steps1}"), "{steps1}");
    }

    #[test]
    fn previous_and_captions_are_empty_without_steps() {
        let path = Path::new("/data/img.png");
        assert_eq!(
            replace_template_variables_with_steps("<{previous}|{last}|{captions}>", &[], path, &[]),
            "<||>"
        );
        assert_eq!(
            replace_template_variables_with_steps("{step1}", &[], path, &[]),
            ""
        );
    }

    #[test]
    fn empty_step_texts_are_skipped_in_captions_but_keep_numbering() {
        let path = Path::new("/data/img.png");
        let steps = [step("WD", ""), step("Qwen", "A cat."), step("Joy", "")];
        let expand = |text: &str| replace_template_variables_with_steps(text, &[], path, &steps);
        assert_eq!(expand("{captions}"), "Caption 2 (Qwen): A cat.");
        assert_eq!(expand("{step1}"), "");
        assert_eq!(expand("{step2}"), "A cat.");
        // The most recent step produced nothing, so the text is empty.
        assert_eq!(expand("{previous}"), "");
    }

    #[test]
    fn multi_line_step_text_is_kept_verbatim() {
        let path = Path::new("/data/img.png");
        let steps = [step("Qwen", "Line one.\nLine two.")];
        assert_eq!(
            replace_template_variables_with_steps("{step1}", &[], path, &steps),
            "Line one.\nLine two."
        );
        assert_eq!(
            replace_template_variables_with_steps("{captions}", &[], path, &steps),
            "Caption 1 (Qwen): Line one.\nLine two."
        );
    }

    #[test]
    fn escapes_apply_to_step_variables() {
        let path = Path::new("/data/img.png");
        let steps = [step("A", "one")];
        assert_eq!(
            replace_template_variables_with_steps(
                r"literal \{step1\} and {step1}",
                &[],
                path,
                &steps
            ),
            "literal {step1} and one"
        );
    }

    #[test]
    fn step_text_is_not_rescanned_for_variables() {
        let path = Path::new("/data/img.png");
        let steps = [step("A", "{tags}")];
        assert_eq!(
            replace_template_variables_with_steps("{step1}", &["x".to_string()], path, &steps),
            "{tags}"
        );
    }
}
