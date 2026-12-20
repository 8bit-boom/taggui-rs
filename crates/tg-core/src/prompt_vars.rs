//! Prompt template variables, port of `replace_template_variables` in
//! `auto_captioning/auto_captioning_model.py`: `{tags}`, `{name}`,
//! `{directory}` / `{folder}` (case-insensitive) are replaced per image;
//! `\{` and `\}` escape literal braces. Unknown variables are left as-is.
//!
//! Model chains add the outputs of earlier steps for the same image:
//! `{step1}`, `{step2}`, ... (1-based), `{previous}` / `{last}` (the most
//! recent step), and `{captions}` / `{inputs}` (the chosen outputs, labelled).
//! Each step chooses which earlier outputs it reads (`selected`, 1-based step
//! numbers; empty means all earlier steps). `{tags}` switches to the chosen
//! WD tagger outputs when there are any.

use std::path::Path;

/// The output one earlier model-chain step produced for an image.
/// `label` names the model; `text` is empty when that step produced nothing
/// for the image (it failed, or it was not reached). `is_tags` marks a WD
/// tagger output (a tag list, not prose).
#[derive(Clone, Debug, PartialEq)]
pub struct StepOutput {
    pub label: String,
    pub text: String,
    pub is_tags: bool,
}

pub fn replace_template_variables(text: &str, tags: &[String], image_path: &Path) -> String {
    replace_template_variables_with_steps(text, tags, image_path, &[], &[])
}

/// Like [`replace_template_variables`], also expanding the earlier chain
/// step outputs for this image (`steps[0]` is step 1). `selected` lists the
/// 1-based step numbers whose outputs this step reads; empty means all of
/// the earlier steps. A selected step that is not earlier is ignored.
pub fn replace_template_variables_with_steps(
    text: &str,
    tags: &[String],
    image_path: &Path,
    steps: &[StepOutput],
    selected: &[u32],
) -> String {
    replace_template_variables_with_trust(text, tags, image_path, steps, selected, &[])
}

/// Trust level of 1-based step `number`: 0 low, 1 medium (default), 2 high.
fn trust_of(trust: &[(u32, u8)], number: usize) -> u8 {
    trust
        .iter()
        .find(|(step, _)| *step as usize == number)
        .map(|(_, level)| (*level).min(2))
        .unwrap_or(1)
}

/// Like [`replace_template_variables_with_steps`], also telling the model how
/// far to trust each chosen output. `trust` is `(step number, level)`.
pub fn replace_template_variables_with_trust(
    text: &str,
    tags: &[String],
    image_path: &Path,
    steps: &[StepOutput],
    selected: &[u32],
    trust: &[(u32, u8)],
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
                let context = Context {
                    tags,
                    path: image_path,
                    steps,
                    selected,
                    trust,
                };
                if let Some(value) = variable(&name.to_lowercase(), &context) {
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

#[derive(Clone, Copy)]
struct Context<'a> {
    tags: &'a [String],
    path: &'a Path,
    steps: &'a [StepOutput],
    selected: &'a [u32],
    trust: &'a [(u32, u8)],
}

/// The earlier steps this step reads, as `(1-based step number, output)`,
/// in step order. Empty texts are kept here; callers skip them as needed.
fn chosen_steps<'a>(steps: &'a [StepOutput], selected: &[u32]) -> Vec<(usize, &'a StepOutput)> {
    steps
        .iter()
        .enumerate()
        .map(|(index, step)| (index + 1, step))
        .filter(|(number, _)| selected.is_empty() || selected.contains(&(*number as u32)))
        .collect()
}

/// One chosen output as `Caption 2 (Qwen): text` or `Tags 1 (WD tagger): ...`.
fn labelled(number: usize, step: &StepOutput, level: u8) -> String {
    let kind = if step.is_tags { "Tags" } else { "Caption" };
    let note = match level {
        0 => " [trust: low]",
        2 => " [trust: high]",
        _ => "",
    };
    format!("{kind} {number} ({}){note}: {}", step.label, step.text)
}

/// One line explaining the trust marks, only when some chosen output has one.
const TRUST_LEGEND: &str = "Trust marks: \"low\" outputs are only hints, so ignore them wherever they disagree with the image; \"high\" outputs are reliable, so keep them unless the image clearly contradicts them; unmarked outputs are normally reliable.";

fn variable(name: &str, context: &Context<'_>) -> Option<String> {
    let Context {
        tags,
        path,
        steps,
        selected,
        trust,
    } = *context;
    match name {
        "tags" => {
            // WD tagger outputs the step EXPLICITLY picked replace the sidecar
            // tags; with no picks `{tags}` keeps reading the sidecar, as it
            // always has.
            let tag_outputs: Vec<(usize, &str)> = if selected.is_empty() {
                Vec::new()
            } else {
                chosen_steps(steps, selected)
                    .into_iter()
                    .filter(|(_, step)| step.is_tags && !step.text.is_empty())
                    .map(|(number, step)| (number, step.text.as_str()))
                    .collect()
            };
            if tag_outputs.is_empty() {
                Some(tags.join(", "))
            } else {
                let joined = tag_outputs
                    .iter()
                    .map(|(_, text)| *text)
                    .collect::<Vec<_>>()
                    .join(", ");
                // The strongest level among the chosen taggers sets the note
                // only when every one of them agrees; mixed levels stay plain.
                let levels: Vec<u8> = tag_outputs
                    .iter()
                    .map(|(number, _)| trust_of(trust, *number))
                    .collect();
                let note = if levels.iter().all(|level| *level == 0) {
                    " (low trust: these tags are only hints, ignore any the image contradicts)"
                } else if levels.iter().all(|level| *level == 2) {
                    " (high trust: these tags are reliable, keep them unless the image clearly contradicts them)"
                } else {
                    ""
                };
                Some(format!("{joined}{note}"))
            }
        }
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
        "captions" | "inputs" => {
            let chosen: Vec<(usize, &StepOutput)> = chosen_steps(steps, selected)
                .into_iter()
                .filter(|(_, step)| !step.text.is_empty())
                .collect();
            let marked = chosen
                .iter()
                .any(|(number, _)| trust_of(trust, *number) != 1);
            let mut body = chosen
                .into_iter()
                .map(|(number, step)| labelled(number, step, trust_of(trust, number)))
                .collect::<Vec<String>>()
                .join("\n\n");
            if marked {
                body = format!("{TRUST_LEGEND}\n\n{body}");
            }
            Some(body)
        }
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
            is_tags: false,
        }
    }

    #[test]
    fn trust_levels_mark_captions_and_add_a_legend() {
        let steps = vec![step("A", "one"), step("B", "two")];
        let path = Path::new("/d/x.png");
        let plain =
            replace_template_variables_with_trust("{captions}", &[], path, &steps, &[], &[]);
        assert_eq!(plain, "Caption 1 (A): one\n\nCaption 2 (B): two");
        let marked = replace_template_variables_with_trust(
            "{captions}",
            &[],
            path,
            &steps,
            &[],
            &[(1, 0), (2, 2)],
        );
        assert!(marked.starts_with("Trust marks:"));
        assert!(marked.contains("Caption 1 (A) [trust: low]: one"));
        assert!(marked.contains("Caption 2 (B) [trust: high]: two"));
        // Medium everywhere: no marks, no legend.
        let medium =
            replace_template_variables_with_trust("{captions}", &[], path, &steps, &[], &[(1, 1)]);
        assert_eq!(medium, plain);
    }

    #[test]
    fn trust_notes_follow_picked_tag_outputs() {
        let tagger = StepOutput {
            label: "WD".into(),
            text: "1girl".into(),
            is_tags: true,
        };
        let path = Path::new("/d/x.png");
        let steps = [tagger];
        let low =
            replace_template_variables_with_trust("{tags}", &[], path, &steps, &[1], &[(1, 0)]);
        assert!(low.starts_with("1girl (low trust"));
        let normal = replace_template_variables_with_trust("{tags}", &[], path, &steps, &[1], &[]);
        assert_eq!(normal, "1girl");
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
        let expand =
            |text: &str| replace_template_variables_with_steps(text, &[], path, &steps, &[]);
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
        let expand =
            |text: &str| replace_template_variables_with_steps(text, &[], path, &steps, &[]);
        assert_eq!(expand("[{step0}]"), "[]");
        assert_eq!(expand("[{step2}]"), "[]");
        assert_eq!(expand("[{step99}]"), "[]");
        assert_eq!(expand("[{step99999999999999999999999}]"), "[]");
    }

    #[test]
    fn bare_step_stays_literal() {
        let path = Path::new("/data/img.png");
        let steps = [step("A", "one")];
        let expand =
            |text: &str| replace_template_variables_with_steps(text, &[], path, &steps, &[]);
        assert_eq!(expand("{step}"), "{step}");
        assert_eq!(expand("{stepx}"), "{stepx}");
        assert_eq!(expand("{steps1}"), "{steps1}");
    }

    #[test]
    fn previous_and_captions_are_empty_without_steps() {
        let path = Path::new("/data/img.png");
        assert_eq!(
            replace_template_variables_with_steps(
                "<{previous}|{last}|{captions}>",
                &[],
                path,
                &[],
                &[]
            ),
            "<||>"
        );
        assert_eq!(
            replace_template_variables_with_steps("{step1}", &[], path, &[], &[]),
            ""
        );
    }

    #[test]
    fn empty_step_texts_are_skipped_in_captions_but_keep_numbering() {
        let path = Path::new("/data/img.png");
        let steps = [step("WD", ""), step("Qwen", "A cat."), step("Joy", "")];
        let expand =
            |text: &str| replace_template_variables_with_steps(text, &[], path, &steps, &[]);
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
            replace_template_variables_with_steps("{step1}", &[], path, &steps, &[]),
            "Line one.\nLine two."
        );
        assert_eq!(
            replace_template_variables_with_steps("{captions}", &[], path, &steps, &[]),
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
                &steps,
                &[]
            ),
            "literal {step1} and one"
        );
    }

    #[test]
    fn step_text_is_not_rescanned_for_variables() {
        let path = Path::new("/data/img.png");
        let steps = [step("A", "{tags}")];
        assert_eq!(
            replace_template_variables_with_steps("{step1}", &["x".to_string()], path, &steps, &[]),
            "{tags}"
        );
    }

    fn tag_step(label: &str, text: &str) -> StepOutput {
        StepOutput {
            label: label.to_string(),
            text: text.to_string(),
            is_tags: true,
        }
    }

    #[test]
    fn selected_steps_feed_captions_and_inputs() {
        let path = Path::new("/data/img.png");
        let steps = [step("A", "one"), step("B", "two"), step("C", "three")];
        let expand = |text: &str, selected: &[u32]| {
            replace_template_variables_with_steps(text, &[], path, &steps, selected)
        };
        // A subset: only steps 1 and 3 are read, numbering stays absolute.
        assert_eq!(
            expand("{captions}", &[1, 3]),
            "Caption 1 (A): one\n\nCaption 3 (C): three"
        );
        assert_eq!(expand("{inputs}", &[2]), "Caption 2 (B): two");
        // The {inputs} alias matches {captions} exactly.
        assert_eq!(expand("{inputs}", &[1, 3]), expand("{captions}", &[1, 3]));
        // Empty selection = all earlier steps.
        assert_eq!(expand("{captions}", &[]), expand("{captions}", &[1, 2, 3]));
        // Step-number and previous variables ignore the selection.
        assert_eq!(expand("{step2}|{previous}", &[1]), "two|three");
    }

    #[test]
    fn selected_step_that_is_not_earlier_is_ignored() {
        let path = Path::new("/data/img.png");
        // Only two earlier steps exist for the current (third) step.
        let steps = [step("A", "one"), step("B", "two")];
        let expand = |text: &str, selected: &[u32]| {
            replace_template_variables_with_steps(text, &[], path, &steps, selected)
        };
        assert_eq!(expand("{captions}", &[2, 5]), "Caption 2 (B): two");
        assert_eq!(expand("{captions}", &[5]), "");
        assert_eq!(expand("{captions}", &[0]), "");
    }

    #[test]
    fn empty_chosen_outputs_are_skipped() {
        let path = Path::new("/data/img.png");
        let steps = [step("A", ""), step("B", "two")];
        let expand = |text: &str, selected: &[u32]| {
            replace_template_variables_with_steps(text, &[], path, &steps, selected)
        };
        assert_eq!(expand("{captions}", &[1]), "");
        assert_eq!(expand("{inputs}", &[1, 2]), "Caption 2 (B): two");
    }

    #[test]
    fn chosen_tag_output_replaces_sidecar_tags() {
        let path = Path::new("/data/img.png");
        let sidecar = ["sidecar".to_string()];
        let steps = [
            tag_step("WD tagger", "1girl, smile"),
            step("Qwen", "A girl."),
            tag_step("WD tagger", "outdoors"),
        ];
        let expand = |text: &str, selected: &[u32]| {
            replace_template_variables_with_steps(text, &sidecar, path, &steps, selected)
        };
        // Choosing the tag step: its tags, not the sidecar.
        assert_eq!(expand("{tags}", &[1]), "1girl, smile");
        // Several chosen tag outputs are joined with ", ".
        assert_eq!(expand("{tags}", &[1, 3]), "1girl, smile, outdoors");
        // No picks: the sidecar tags, exactly as before this feature.
        assert_eq!(expand("{tags}", &[]), "sidecar");
        // Only prose chosen: the sidecar tags are used.
        assert_eq!(expand("{tags}", &[2]), "sidecar");
        // A chosen tag output that is empty falls back to the sidecar.
        let empty_tags = [tag_step("WD tagger", "")];
        assert_eq!(
            replace_template_variables_with_steps("{tags}", &sidecar, path, &empty_tags, &[1]),
            "sidecar"
        );
    }

    #[test]
    fn mixed_tags_and_captions_are_labelled_by_kind() {
        let path = Path::new("/data/img.png");
        let steps = [
            tag_step("WD tagger", "1girl, smile"),
            step("Qwen", "A girl smiles."),
            step("JoyCaption", "A smiling girl in a park."),
        ];
        assert_eq!(
            replace_template_variables_with_steps("{inputs}", &[], path, &steps, &[]),
            "Tags 1 (WD tagger): 1girl, smile\n\n\
             Caption 2 (Qwen): A girl smiles.\n\n\
             Caption 3 (JoyCaption): A smiling girl in a park."
        );
        assert_eq!(
            replace_template_variables_with_steps("{captions}", &[], path, &steps, &[1, 2]),
            "Tags 1 (WD tagger): 1girl, smile\n\nCaption 2 (Qwen): A girl smiles."
        );
    }

    #[test]
    fn old_behaviour_is_unchanged_without_selection_or_tags() {
        let path = Path::new("/data/set1/img01.png");
        let tags = ["a".to_string(), "b".to_string()];
        let steps = [step("A", "one"), step("B", "two")];
        // The 3-argument wrapper still expands sidecar tags and no steps.
        assert_eq!(
            replace_template_variables("{tags}|{step1}", &tags, path),
            "a, b|"
        );
        // Captions with no tag outputs read exactly as before.
        assert_eq!(
            replace_template_variables_with_steps("{captions}", &tags, path, &steps, &[]),
            "Caption 1 (A): one\n\nCaption 2 (B): two"
        );
        assert_eq!(
            replace_template_variables_with_steps("{tags}", &tags, path, &steps, &[]),
            "a, b"
        );
    }
}
