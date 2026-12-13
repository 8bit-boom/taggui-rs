//! Dataset export, port of `dialogs/export_dataset_dialog.py`. Every
//! function renders the file content for a slice of images; the GUI picks
//! the scope and destination.

use std::collections::HashMap;
use std::path::Path;

use crate::image_entry::ImageEntry;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportFormat {
    Csv,
    Json,
    Jsonl,
    TagFrequencyCsv,
    FileList,
}

impl ExportFormat {
    pub const ALL: [ExportFormat; 5] = [
        ExportFormat::Csv,
        ExportFormat::Json,
        ExportFormat::Jsonl,
        ExportFormat::TagFrequencyCsv,
        ExportFormat::FileList,
    ];

    pub fn label(self) -> &'static str {
        match self {
            ExportFormat::Csv => "CSV",
            ExportFormat::Json => "JSON",
            ExportFormat::Jsonl => "JSONL (metadata.jsonl)",
            ExportFormat::TagFrequencyCsv => "Tag frequency CSV",
            ExportFormat::FileList => "File list (.txt)",
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            ExportFormat::Csv | ExportFormat::TagFrequencyCsv => "csv",
            ExportFormat::Json => "json",
            ExportFormat::Jsonl => "jsonl",
            ExportFormat::FileList => "txt",
        }
    }
}

/// Python `csv.writer` quoting (QUOTE_MINIMAL, `\r\n` line terminator).
fn csv_field(value: &str) -> String {
    if value.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", value.replace('"', "\"\""))
    } else {
        value.to_owned()
    }
}

fn csv_row(fields: &[String]) -> String {
    let mut row = fields
        .iter()
        .map(|field| csv_field(field))
        .collect::<Vec<_>>()
        .join(",");
    row.push_str("\r\n");
    row
}

/// `json.dumps(..., ensure_ascii=False)` string escaping.
fn json_string(value: &str) -> String {
    serde_json::to_string(value).expect("string serialization cannot fail")
}

/// `path,caption,tags,width,height,chars,tokens`. `token_count` is the
/// CLIP token count of a caption.
pub fn csv(images: &[&ImageEntry], separator: &str, token_count: &dyn Fn(&str) -> usize) -> String {
    let mut out = csv_row(&[
        "path".into(),
        "caption".into(),
        "tags".into(),
        "width".into(),
        "height".into(),
        "chars".into(),
        "tokens".into(),
    ]);
    for image in images {
        let caption = image.tags.join(separator);
        let (width, height) = match image.dimensions {
            Some((w, h)) => (w.to_string(), h.to_string()),
            None => (String::new(), String::new()),
        };
        out.push_str(&csv_row(&[
            image.path.display().to_string(),
            caption.clone(),
            caption.clone(),
            width,
            height,
            caption.chars().count().to_string(),
            token_count(&caption).to_string(),
        ]));
    }
    out
}

/// Pretty-printed array of `{path, caption, tags}` (2-space indent).
pub fn json(images: &[&ImageEntry], separator: &str) -> String {
    if images.is_empty() {
        return "[]".to_owned();
    }
    let records: Vec<String> = images
        .iter()
        .map(|image| {
            let tags = if image.tags.is_empty() {
                "[]".to_owned()
            } else {
                let items: Vec<String> = image
                    .tags
                    .iter()
                    .map(|tag| format!("      {}", json_string(tag)))
                    .collect();
                format!("[\n{}\n    ]", items.join(",\n"))
            };
            format!(
                "  {{\n    \"path\": {},\n    \"caption\": {},\n    \"tags\": {}\n  }}",
                json_string(&image.path.display().to_string()),
                json_string(&image.tags.join(separator)),
                tags
            )
        })
        .collect();
    format!("[\n{}\n]", records.join(",\n"))
}

/// One `{"file_name", "text"}` object per line; `file_name` is relative
/// to `export_root` when possible, else the bare file name.
pub fn jsonl(images: &[&ImageEntry], separator: &str, export_root: &Path) -> String {
    let mut out = String::new();
    for image in images {
        let file_name = match image.path.strip_prefix(export_root) {
            Ok(relative) => relative.display().to_string(),
            Err(_) => image
                .path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned(),
        };
        out.push_str(&format!(
            "{{\"file_name\": {}, \"text\": {}}}\n",
            json_string(&file_name),
            json_string(&image.tags.join(separator))
        ));
    }
    out
}

/// `name,category,post_count,aliases`, most common first (ties keep
/// first-seen order, like `Counter.most_common`).
pub fn tag_frequency_csv(images: &[&ImageEntry]) -> String {
    let mut order: Vec<&str> = Vec::new();
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for image in images {
        for tag in &image.tags {
            let count = counts.entry(tag.as_str()).or_insert(0);
            if *count == 0 {
                order.push(tag.as_str());
            }
            *count += 1;
        }
    }
    let mut ranked: Vec<(&str, usize)> = order.into_iter().map(|t| (t, counts[t])).collect();
    ranked.sort_by_key(|entry| std::cmp::Reverse(entry.1)); // stable
    let mut out = csv_row(&[
        "name".into(),
        "category".into(),
        "post_count".into(),
        "aliases".into(),
    ]);
    for (tag, count) in ranked {
        out.push_str(&csv_row(&[
            tag.to_owned(),
            String::new(),
            count.to_string(),
            String::new(),
        ]));
    }
    out
}

pub fn file_list(images: &[&ImageEntry]) -> String {
    images
        .iter()
        .map(|image| format!("{}\n", image.path.display()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn entry(path: &str, tags: &[&str], dims: Option<(u32, u32)>) -> ImageEntry {
        ImageEntry {
            path: PathBuf::from(path),
            dimensions: dims,
            tags: tags.iter().map(|t| t.to_string()).collect(),
            file_size: None,
            has_caption_file: true,
            thumbnail: None,
        }
    }

    #[test]
    fn csv_matches_python_writer() {
        let a = entry("/d/a.png", &["x", "say \"hi\""], Some((10, 20)));
        let b = entry("/d/b.png", &[], None);
        let out = csv(&[&a, &b], ", ", &|c| c.len());
        assert_eq!(
            out,
            "path,caption,tags,width,height,chars,tokens\r\n\
             /d/a.png,\"x, say \"\"hi\"\"\",\"x, say \"\"hi\"\"\",10,20,11,11\r\n\
             /d/b.png,,,,,0,0\r\n"
        );
    }

    #[test]
    fn json_matches_python_dump() {
        let a = entry("/d/a.png", &["é", "b"], None);
        let out = json(&[&a], ", ");
        assert_eq!(
            out,
            "[\n  {\n    \"path\": \"/d/a.png\",\n    \"caption\": \"é, b\",\n    \"tags\": [\n      \"é\",\n      \"b\"\n    ]\n  }\n]"
        );
        assert_eq!(json(&[], ", "), "[]");
    }

    #[test]
    fn jsonl_relative_and_fallback() {
        let a = entry("/d/sub/a.png", &["t"], None);
        let b = entry("/other/b.png", &["u"], None);
        let out = jsonl(&[&a, &b], ", ", Path::new("/d"));
        assert_eq!(
            out,
            "{\"file_name\": \"sub/a.png\", \"text\": \"t\"}\n{\"file_name\": \"b.png\", \"text\": \"u\"}\n"
        );
    }

    #[test]
    fn frequency_and_file_list() {
        let a = entry("/d/a.png", &["x", "y"], None);
        let b = entry("/d/b.png", &["y"], None);
        assert_eq!(
            tag_frequency_csv(&[&a, &b]),
            "name,category,post_count,aliases\r\ny,,2,\r\nx,,1,\r\n"
        );
        assert_eq!(file_list(&[&a, &b]), "/d/a.png\n/d/b.png\n");
    }
}
