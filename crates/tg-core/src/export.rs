//! Dataset export, port of `dialogs/export_dataset_dialog.py`. Every
//! function renders the file content for a slice of images; the GUI picks
//! the scope and destination.

use std::collections::{HashMap, HashSet};
use std::fs;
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

/// Reads the exported folder into the rows Unsloth's vision trainer takes.
const UNSLOTH_LOADER: &str = r#""""Load this folder for Unsloth vision fine-tuning.

    from load_dataset import load_dataset
    converted_dataset = load_dataset()
"""
import json
import pathlib

from PIL import Image, ImageOps


def load_dataset(folder=pathlib.Path(__file__).parent):
    folder = pathlib.Path(folder)
    rows = []
    with open(folder / "dataset.jsonl", encoding="utf-8") as lines:
        for line in lines:
            row = json.loads(line)
            for message in row["messages"]:
                for part in message["content"]:
                    if part["type"] == "image":
                        image = Image.open(folder / part["image"])
                        part["image"] = ImageOps.exif_transpose(image).convert("RGB")
            rows.append(row)
    return rows
"#;

/// What [`unsloth`] wrote.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct TrainingExport {
    pub written: usize,
    /// Images left out because they have no caption.
    pub uncaptioned: usize,
}

/// A name for `path` in the flat `images` folder that no earlier image
/// took, ignoring case (Windows). Subfolders become part of the name.
fn flat_name(path: &Path, root: &Path, taken: &mut HashSet<String>) -> String {
    let relative = path
        .strip_prefix(root)
        .ok()
        .unwrap_or_else(|| Path::new(path.file_name().unwrap_or_default()));
    let name = relative.to_string_lossy().replace(['/', '\\'], "_");
    let mut candidate = name.clone();
    let mut number = 1;
    while !taken.insert(candidate.to_lowercase()) {
        number += 1;
        candidate = format!("{number}_{name}");
    }
    candidate
}

/// Write a vision fine-tuning dataset for Unsloth into `destination`:
/// copies of the captioned images in `images/`, one chat row per image in
/// `dataset.jsonl`, and `load_dataset.py` to read them. Nothing that is
/// already there is overwritten.
pub fn unsloth(
    images: &[&ImageEntry],
    separator: &str,
    instruction: &str,
    root: &Path,
    destination: &Path,
) -> Result<TrainingExport, String> {
    let folder = destination.join("images");
    let dataset = destination.join("dataset.jsonl");
    let loader = destination.join("load_dataset.py");
    if let Some(existing) = [&folder, &dataset, &loader]
        .into_iter()
        .find(|p| p.exists())
    {
        return Err(format!(
            "{} already exists. Choose an empty folder.",
            existing.display()
        ));
    }
    let failed = |path: &Path, error: std::io::Error| format!("{}: {error}", path.display());
    fs::create_dir_all(&folder).map_err(|error| failed(&folder, error))?;
    let mut done = TrainingExport::default();
    let mut taken = HashSet::new();
    let mut rows = String::new();
    for image in images {
        let caption = image.tags.join(separator);
        if caption.trim().is_empty() {
            done.uncaptioned += 1;
            continue;
        }
        let name = flat_name(&image.path, root, &mut taken);
        fs::copy(&image.path, folder.join(&name)).map_err(|error| failed(&image.path, error))?;
        rows.push_str(&format!(
            "{{\"messages\": [{{\"role\": \"user\", \"content\": [\
             {{\"type\": \"text\", \"text\": {}}}, {{\"type\": \"image\", \"image\": {}}}]}}, \
             {{\"role\": \"assistant\", \"content\": [{{\"type\": \"text\", \"text\": {}}}]}}]}}\n",
            json_string(instruction),
            json_string(&format!("images/{name}")),
            json_string(&caption)
        ));
        done.written += 1;
    }
    fs::write(&dataset, rows).map_err(|error| failed(&dataset, error))?;
    fs::write(&loader, UNSLOTH_LOADER).map_err(|error| failed(&loader, error))?;
    Ok(done)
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
    fn unsloth_folder_has_images_rows_and_loader() {
        let source = tempfile::tempdir().unwrap();
        let out = tempfile::tempdir().unwrap();
        std::fs::create_dir(source.path().join("sub")).unwrap();
        let paths = ["a.png", "sub/a.png", "sub_a.png", "none.png"];
        let entries: Vec<ImageEntry> = paths
            .iter()
            .map(|name| {
                let path = source.path().join(name);
                std::fs::write(&path, name).unwrap();
                let tags: &[&str] = if *name == "none.png" {
                    &[]
                } else {
                    &["a \"cat\"", "indoors"]
                };
                entry(path.to_str().unwrap(), tags, None)
            })
            .collect();
        let images: Vec<&ImageEntry> = entries.iter().collect();
        let done = unsloth(&images, ", ", "Describe.", source.path(), out.path()).unwrap();
        assert_eq!((done.written, done.uncaptioned), (3, 1));

        let rows = std::fs::read_to_string(out.path().join("dataset.jsonl")).unwrap();
        let rows: Vec<serde_json::Value> = rows
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        let messages = &rows[0]["messages"];
        assert_eq!(messages[0]["content"][0]["text"], "Describe.");
        assert_eq!(messages[1]["content"][0]["text"], "a \"cat\", indoors");
        let names: Vec<&str> = rows
            .iter()
            .map(|row| row["messages"][0]["content"][1]["image"].as_str().unwrap())
            .collect();
        // The third name would collide with the flattened second one.
        assert_eq!(
            names,
            ["images/a.png", "images/sub_a.png", "images/2_sub_a.png"]
        );
        assert_eq!(
            std::fs::read_to_string(out.path().join(names[2])).unwrap(),
            "sub_a.png"
        );
        assert!(out.path().join("load_dataset.py").is_file());
        // A second export does not overwrite the first.
        assert!(unsloth(&images, ", ", "x", source.path(), out.path()).is_err());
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
