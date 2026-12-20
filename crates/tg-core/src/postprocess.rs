//! Output cleanup for model replies before they are saved as captions:
//! strip markdown, drop a "Here is the caption:" preamble, tidy whitespace,
//! and add a LoRA-style trigger word. Every step is optional; with all of
//! them off `apply` returns the input unchanged.

/// Lowercase openings of a conversational preamble ("Here is ...").
const PREAMBLE_PREFIXES: [&str; 7] = [
    "here is",
    "here's",
    "sure",
    "certainly",
    "of course",
    "okay,",
    "ok,",
];

/// Lowercase openings of a model's apology or refusal ("I'm sorry, I cannot
/// ...") rather than a caption.
const REFUSAL_PREFIXES: [&str; 11] = [
    "i'm sorry",
    "i am sorry",
    "i cannot",
    "i can't",
    "i can not",
    "i'm unable",
    "i am unable",
    "sorry,",
    "as an ai",
    "i apologize",
    "unfortunately, i",
];

/// Shortest caption accepted, in characters (after trimming).
const MIN_CAPTION_CHARS: usize = 3;

/// How much of a refusal is quoted in its error message.
const REFUSAL_QUOTE_CHARS: usize = 60;

/// Check a finished caption before it is saved. Empty and very short text is
/// rejected, and so is a reply that opens like an apology or refusal.
///
/// This is a deliberately conservative prefix heuristic, so it also rejects
/// some legitimate captions: "I cannot stress how..." is treated as a
/// refusal. Only use it when the user has turned the validation setting on.
pub fn validate_caption(text: &str) -> Result<(), String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(String::from("caption is empty"));
    }
    if trimmed.chars().count() < MIN_CAPTION_CHARS {
        return Err(String::from("caption is too short"));
    }
    let lower = trimmed.to_lowercase();
    if REFUSAL_PREFIXES
        .iter()
        .any(|prefix| lower.starts_with(prefix))
    {
        let quoted: String = trimmed.chars().take(REFUSAL_QUOTE_CHARS).collect();
        return Err(format!("model refused: {quoted}"));
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct PostProcess {
    pub strip_markdown: bool,
    pub strip_preamble: bool,
    pub collapse_whitespace: bool,
    /// Join the paragraphs of a multi-paragraph reply into one line.
    pub join_paragraphs: bool,
    pub trigger_word: String,
    pub trigger_prepend: bool,
}

impl PostProcess {
    /// True when `apply` would return its input unchanged.
    pub fn is_noop(&self) -> bool {
        !self.strip_markdown
            && !self.strip_preamble
            && !self.collapse_whitespace
            && !self.join_paragraphs
            && self.trigger_word.trim().is_empty()
    }

    pub fn apply(&self, text: &str) -> String {
        if self.is_noop() {
            return text.to_string();
        }
        let mut result = text.to_string();
        if self.strip_markdown {
            result = strip_markdown(&result);
        }
        if self.strip_preamble {
            result = strip_preamble(&result);
        }
        if self.collapse_whitespace {
            result = collapse_whitespace(&result);
        }
        if self.join_paragraphs {
            result = join_paragraphs(&result);
        }
        self.add_trigger_word(result)
    }

    fn add_trigger_word(&self, text: String) -> String {
        let word = self.trigger_word.trim();
        if word.is_empty() {
            return text;
        }
        if text.trim().is_empty() {
            return String::new();
        }
        let lower_text = text.to_lowercase();
        let lower_word = word.to_lowercase();
        if self.trigger_prepend {
            if lower_text.starts_with(&lower_word) {
                text
            } else {
                format!("{word}, {text}")
            }
        } else if lower_text.ends_with(&lower_word) {
            text
        } else {
            format!("{text}, {word}")
        }
    }
}

/// Remove `**`/`__` emphasis markers, heading and bullet markers at line
/// starts, and ``` fence lines. The text content is kept.
fn strip_markdown(text: &str) -> String {
    let mut without_emphasis = text.to_string();
    // Repeat until stable so that e.g. "_**_" cannot leave a marker behind.
    while without_emphasis.contains("**") || without_emphasis.contains("__") {
        without_emphasis = without_emphasis.replace("**", "").replace("__", "");
    }
    without_emphasis
        .split('\n')
        .filter(|line| !line.trim_start().starts_with("```"))
        .map(strip_line_markers)
        .collect::<Vec<_>>()
        .join("\n")
}

/// Strip leading heading (`#`..`######` + space) and bullet (`- `, `* `)
/// markers, repeating so that a second pass finds nothing more to remove.
fn strip_line_markers(line: &str) -> String {
    let indent_len = line.len() - line.trim_start().len();
    let (indent, mut body) = line.split_at(indent_len);
    while let Some(rest) = strip_heading_marker(body).or_else(|| strip_bullet_marker(body)) {
        body = rest.trim_start();
    }
    format!("{indent}{body}")
}

fn strip_heading_marker(body: &str) -> Option<&str> {
    let hashes = body.bytes().take_while(|&byte| byte == b'#').count();
    if (1..=6).contains(&hashes) {
        body[hashes..].strip_prefix(' ')
    } else {
        None
    }
}

fn strip_bullet_marker(body: &str) -> Option<&str> {
    body.strip_prefix("- ").or_else(|| body.strip_prefix("* "))
}

/// Drop a conversational first line such as "Here is the caption:" when
/// more text follows it. Conservative: a line without a colon must be short
/// and end its line, so a sentence that merely starts with "Sure" stays.
fn strip_preamble(text: &str) -> String {
    let mut result = text.to_string();
    // Repeat so that stacked preambles ("Sure:" then "Here is...:") go too.
    while let Some(rest) = drop_first_preamble_line(&result) {
        result = rest;
    }
    result
}

fn drop_first_preamble_line(text: &str) -> Option<String> {
    let segments: Vec<&str> = text.split_inclusive('\n').collect();
    let index = segments
        .iter()
        .position(|segment| !segment.trim().is_empty())?;
    let line = segments[index].trim();
    let lower = line.to_lowercase();
    if !PREAMBLE_PREFIXES
        .iter()
        .any(|prefix| lower.starts_with(prefix))
    {
        return None;
    }
    let rest = &segments[index + 1..];
    if rest.iter().all(|segment| segment.trim().is_empty()) {
        return None;
    }
    let ends_line = segments[index].ends_with('\n');
    let is_preamble = line.ends_with(':') || (ends_line && line.chars().count() < 80);
    if !is_preamble {
        return None;
    }
    Some(
        rest.iter()
            .skip_while(|segment| segment.trim().is_empty())
            .copied()
            .collect(),
    )
}

/// Trim trailing blanks on each line, squeeze runs of spaces and tabs to one
/// space, keep at most one blank line between paragraphs, and trim the ends.
fn collapse_whitespace(text: &str) -> String {
    let mut lines: Vec<String> = Vec::new();
    for line in text.split('\n') {
        let squeezed = squeeze_spaces(line.trim_end());
        if squeezed.is_empty() && lines.last().is_some_and(|last| last.is_empty()) {
            continue;
        }
        lines.push(squeezed);
    }
    lines.join("\n").trim().to_string()
}

/// Turn every line break into a single space: each line is trimmed, empty
/// lines are dropped, and the rest are joined with one space. A reply made
/// of several paragraphs becomes one line; a single line is unchanged.
fn join_paragraphs(text: &str) -> String {
    text.split('\n')
        .map(str::trim)
        .filter(|piece| !piece.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

fn squeeze_spaces(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut in_run = false;
    for character in line.chars() {
        if character == ' ' || character == '\t' {
            if !in_run {
                out.push(' ');
            }
            in_run = true;
        } else {
            out.push(character);
            in_run = false;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn only(configure: impl FnOnce(&mut PostProcess)) -> PostProcess {
        let mut post = PostProcess::default();
        configure(&mut post);
        post
    }

    fn markdown() -> PostProcess {
        only(|post| post.strip_markdown = true)
    }

    fn preamble() -> PostProcess {
        only(|post| post.strip_preamble = true)
    }

    fn whitespace() -> PostProcess {
        only(|post| post.collapse_whitespace = true)
    }

    fn trigger(word: &str, prepend: bool) -> PostProcess {
        PostProcess {
            trigger_word: word.to_string(),
            trigger_prepend: prepend,
            ..PostProcess::default()
        }
    }

    #[test]
    fn each_option_alone() {
        let cases: Vec<(PostProcess, &str, &str)> = vec![
            (markdown(), "**A** red __car__.", "A red car."),
            (markdown(), "# Title\n- one\n* two", "Title\none\ntwo"),
            (markdown(), "```text\nA dog.\n```", "A dog."),
            (markdown(), "## ## Nested", "Nested"),
            (preamble(), "Here is the caption:\nA red car.", "A red car."),
            (preamble(), "Sure, here you go:\n\nA red car.", "A red car."),
            (whitespace(), "a   b\t c  \n\n\n\nd  ", "a b c\n\nd"),
            (whitespace(), "  x  ", "x"),
            (trigger("sks", true), "A red car.", "sks, A red car."),
            (trigger("sks", false), "A red car.", "A red car., sks"),
        ];
        for (post, input, expected) in cases {
            assert_eq!(post.apply(input), expected, "input: {input:?}");
        }
    }

    #[test]
    fn preamble_kept_without_colon_or_following_text() {
        let cases = [
            "Sure Shot Photography of a tall man",
            "Here is the caption:",
            "Sure",
            "Certainly a long descriptive sentence that goes on and on and on past the limit",
        ];
        for input in cases {
            assert_eq!(preamble().apply(input), input, "input: {input:?}");
        }
    }

    #[test]
    fn combinations() {
        let post = PostProcess {
            strip_markdown: true,
            strip_preamble: true,
            collapse_whitespace: true,
            join_paragraphs: false,
            trigger_word: "ohwx".into(),
            trigger_prepend: true,
        };
        assert_eq!(
            post.apply("Here is the caption:\n**A  red** car.  \n\n\n\n- Parked."),
            "ohwx, A red car.\n\nParked."
        );
    }

    #[test]
    fn apply_is_idempotent() {
        let inputs = [
            "Here is the caption:\n**A** red   car.\n\n\n\n# Bye",
            "Sure:\nHere's:\nbody text",
            "- - nested\n__x__",
            "  spaced\t\tout  ",
        ];
        let post = PostProcess {
            strip_markdown: true,
            strip_preamble: true,
            collapse_whitespace: true,
            join_paragraphs: false,
            trigger_word: "ohwx".into(),
            trigger_prepend: false,
        };
        for input in inputs {
            let once = post.apply(input);
            assert_eq!(post.apply(&once), once, "input: {input:?}");
        }
    }

    #[test]
    fn unicode_text_is_preserved() {
        let post = PostProcess {
            strip_markdown: true,
            strip_preamble: true,
            collapse_whitespace: true,
            join_paragraphs: false,
            trigger_word: String::new(),
            trigger_prepend: true,
        };
        assert_eq!(
            post.apply("Here is the caption:\n**日本語**  café 🐈\n"),
            "日本語 café 🐈"
        );
        assert_eq!(
            trigger("ñandú", true).apply("ÑANDÚ ya"),
            "ÑANDÚ ya",
            "case-insensitive check on the start"
        );
    }

    #[test]
    fn empty_input() {
        assert_eq!(PostProcess::default().apply(""), "");
        assert_eq!(markdown().apply(""), "");
        assert_eq!(whitespace().apply(""), "");
        assert_eq!(preamble().apply(""), "");
        assert_eq!(trigger("sks", true).apply(""), "");
        assert_eq!(trigger("sks", false).apply("  \n "), "");
    }

    #[test]
    fn trigger_word_not_duplicated() {
        assert_eq!(trigger("sks", true).apply("SKS, a dog"), "SKS, a dog");
        assert_eq!(trigger("sks", false).apply("a dog, sks"), "a dog, sks");
        assert_eq!(trigger("sks", true).apply("a dog, sks"), "sks, a dog, sks");
    }

    #[test]
    fn trigger_word_on_empty_text_is_not_added() {
        let post = trigger("sks", true);
        assert_eq!(post.apply(""), "");
        assert_eq!(post.apply("   "), "");
    }

    fn join() -> PostProcess {
        only(|post| post.join_paragraphs = true)
    }

    #[test]
    fn join_paragraphs_table() {
        let cases: Vec<(PostProcess, &str, &str)> = vec![
            (
                join(),
                "A red car.\n\nParked by a wall.",
                "A red car. Parked by a wall.",
            ),
            (join(), "A.\r\n\r\nB.", "A. B."),
            (join(), "\n\n  \n\t\n", ""),
            (join(), "Just one line.", "Just one line."),
            (join(), "  padded  \n  lines  ", "padded lines"),
            (join(), "one\n\n\ntwo\nthree", "one two three"),
            (
                join(),
                "Unicode 日本語。\n\ncafé 🐈",
                "Unicode 日本語。 café 🐈",
            ),
            (
                PostProcess {
                    join_paragraphs: true,
                    trigger_word: "ohwx".into(),
                    trigger_prepend: true,
                    ..PostProcess::default()
                },
                "A.\n\nB.",
                "ohwx, A. B.",
            ),
            (
                PostProcess {
                    join_paragraphs: true,
                    trigger_word: "ohwx".into(),
                    trigger_prepend: false,
                    ..PostProcess::default()
                },
                "A.\n\nB.",
                "A. B., ohwx",
            ),
            (
                PostProcess {
                    join_paragraphs: true,
                    trigger_word: "ohwx".into(),
                    trigger_prepend: true,
                    ..PostProcess::default()
                },
                "ohwx, A.\n\nB.",
                "ohwx, A. B.",
            ),
        ];
        for (post, input, expected) in cases {
            assert_eq!(post.apply(input), expected, "input: {input:?}");
        }
    }

    #[test]
    fn join_paragraphs_is_not_a_noop_and_default_keeps_paragraphs() {
        assert!(!join().is_noop());
        assert!(PostProcess::default().is_noop());
        let input = "A.\n\nB.";
        assert_eq!(PostProcess::default().apply(input), input);
    }

    #[test]
    fn join_paragraphs_is_idempotent() {
        let post = PostProcess {
            strip_markdown: true,
            strip_preamble: true,
            collapse_whitespace: true,
            join_paragraphs: true,
            trigger_word: "ohwx".into(),
            trigger_prepend: true,
        };
        let inputs = [
            "Here is the caption:\n**A** red\n\ncar.\r\n\r\nParked.",
            "one\n\ntwo",
            "\n\n",
        ];
        for input in inputs {
            let once = post.apply(input);
            assert_eq!(post.apply(&once), once, "input: {input:?}");
        }
    }

    #[test]
    fn blank_trigger_word_is_a_noop() {
        let post = trigger("   ", true);
        assert!(post.is_noop());
        assert_eq!(post.apply("  keep  me "), "  keep  me ");
    }

    #[test]
    fn default_is_noop_and_unchanged() {
        let post = PostProcess::default();
        assert!(post.is_noop());
        assert_eq!(post.apply("  **x**\n\n\n"), "  **x**\n\n\n");
    }

    #[test]
    fn validate_caption_rejects_empty_and_short_text() {
        let cases = [
            ("", "caption is empty"),
            ("   \n\t ", "caption is empty"),
            ("ab", "caption is too short"),
            ("  ab  ", "caption is too short"),
            ("é🐈", "caption is too short"),
            ("日本", "caption is too short"),
        ];
        for (input, expected) in cases {
            assert_eq!(
                validate_caption(input),
                Err(expected.to_string()),
                "input: {input:?}"
            );
        }
    }

    #[test]
    fn validate_caption_accepts_ordinary_captions() {
        let cases = [
            "abc",
            "A red car parked by a wall.",
            "日本語",
            "café 🐈 on a sofa",
            "A sorry-looking dog on the grass",
            "A sorry dog",
            "Unfortunately the dog is brown",
            "I see a red car",
        ];
        for input in cases {
            assert_eq!(validate_caption(input), Ok(()), "input: {input:?}");
        }
    }

    #[test]
    fn validate_caption_rejects_refusal_openings() {
        let cases = [
            "I'm sorry, I can't see that.",
            "I am sorry, but this image is blocked",
            "I cannot describe this image.",
            "I can't tell what's in this one",
            "I can not help with that",
            "I'm unable to view the picture",
            "I am unable to comply",
            "Sorry, the image is too dark.",
            "As an AI, I do not have eyes",
            "I apologize, but I cannot",
            "Unfortunately, I cannot tell",
            "  I'm sorry  ",
            "I CANNOT do it",
        ];
        for input in cases {
            let quoted: String = input.trim().chars().take(60).collect();
            assert_eq!(
                validate_caption(input),
                Err(format!("model refused: {quoted}")),
                "input: {input:?}"
            );
        }
    }

    #[test]
    fn validate_caption_known_false_positive_is_rejected() {
        // Known limitation of the prefix heuristic: a caption that opens with
        // "I cannot" is treated as a refusal even when it is not one.
        assert!(validate_caption("I cannot stress how much this dog loves the sun").is_err());
    }

    #[test]
    fn validate_caption_quotes_at_most_sixty_characters() {
        let long = format!("I'm sorry, {}", "x".repeat(100));
        let expected = format!("model refused: {}", &long[..60]);
        assert_eq!(validate_caption(&long), Err(expected));
        // Multi-byte characters must be cut on a character boundary.
        let wide = format!("I cannot {}", "日".repeat(80));
        let message = validate_caption(&wide).unwrap_err();
        let quoted = message.strip_prefix("model refused: ").unwrap();
        assert_eq!(quoted.chars().count(), 60);
    }
}
