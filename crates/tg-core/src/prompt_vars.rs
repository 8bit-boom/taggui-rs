//! Prompt template variables, port of `replace_template_variables` in
//! `auto_captioning/auto_captioning_model.py`: `{tags}`, `{name}`,
//! `{directory}` / `{folder}` (case-insensitive) are replaced per image;
//! `\{` and `\}` escape literal braces. Unknown variables are left as-is.

use std::path::Path;

pub fn replace_template_variables(text: &str, tags: &[String], image_path: &Path) -> String {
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
                if let Some(value) = variable(&name.to_lowercase(), tags, image_path) {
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

fn variable(name: &str, tags: &[String], path: &Path) -> Option<String> {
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
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
