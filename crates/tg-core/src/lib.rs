//! tg-core: the data layer for taggui-rs, ported from the Python TagGUI
//! (`jhc13/taggui` fork `8bit-boom/taggui`). Everything in this crate is
//! byte-parity-tested against the Python app's behavior via golden
//! fixtures - see PORT_GUIDE.md at the repository root.

pub mod dupemove;
pub mod dupes;
pub mod export;
pub mod filter;
pub mod health;
pub mod image_entry;
pub mod imageio;
pub mod insertion;
pub mod postprocess;
pub mod prompt_vars;
pub mod settings;
pub mod sidecar;
pub mod stats;
pub mod tags;
pub mod vllm;

/// Scan a directory for images and load their sidecar tags, ported from
/// `ImageListModel.load_directory` (`image_list_model.py`): images sorted
/// by path, tags parsed from the sidecar file, dimensions and file sizes
/// read where possible.
pub fn scan_directory(
    directory_path: &std::path::Path,
    file_formats: &str,
    tag_separator: &str,
) -> Result<Vec<image_entry::ImageEntry>, std::io::Error> {
    let suffixes: Vec<String> = file_formats
        .split(',')
        .map(|format| format.trim().to_lowercase())
        .filter(|format| !format.is_empty())
        .collect();
    // First pass: collect the matching image paths (cheap directory work).
    let mut paths = Vec::new();
    for dir_entry in std::fs::read_dir(directory_path)? {
        let dir_entry = dir_entry?;
        let path = dir_entry.path();
        if !path.is_file() {
            continue;
        }
        let extension = path
            .extension()
            .map(|extension| extension.to_string_lossy().to_lowercase());
        let Some(extension) = extension else {
            continue;
        };
        if !suffixes.contains(&extension) {
            continue;
        }
        paths.push(path);
    }
    // Second pass: read the per-image metadata, in parallel for big folders.
    let mut entries = load_entries(paths, tag_separator);
    entries.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(entries)
}

/// Folders with fewer images than this are loaded sequentially; thread
/// startup would cost more than it saves.
const PARALLEL_THRESHOLD: usize = 16;
/// Upper bound on worker threads used to read image metadata.
const MAX_WORKERS: usize = 8;

/// Load one [`ImageEntry`] per path, preserving the order of `paths`.
/// Uses scoped std threads that pull work from a shared atomic index, so
/// slow files do not leave one worker holding up the rest. A panicking
/// worker propagates to the caller when joined.
fn load_entries(
    paths: Vec<std::path::PathBuf>,
    tag_separator: &str,
) -> Vec<image_entry::ImageEntry> {
    let available = std::thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1);
    let workers = available.clamp(1, MAX_WORKERS).min(paths.len());
    if paths.len() < PARALLEL_THRESHOLD || workers <= 1 {
        return paths
            .into_iter()
            .map(|path| load_entry(path, tag_separator))
            .collect();
    }

    let next_index = std::sync::atomic::AtomicUsize::new(0);
    let paths = &paths;
    let next_index = &next_index;
    let mut indexed: Vec<(usize, image_entry::ImageEntry)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(move || {
                    let mut local = Vec::new();
                    loop {
                        let index = next_index.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(path) = paths.get(index) else {
                            break;
                        };
                        local.push((index, load_entry(path.clone(), tag_separator)));
                    }
                    local
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|handle| {
                handle
                    .join()
                    .unwrap_or_else(|payload| std::panic::resume_unwind(payload))
            })
            .collect()
    });
    indexed.sort_by_key(|(index, _)| *index);
    indexed.into_iter().map(|(_, entry)| entry).collect()
}

/// Read the metadata for a single image: dimensions, file size, and the
/// sidecar caption file's existence and tags.
fn load_entry(path: std::path::PathBuf, tag_separator: &str) -> image_entry::ImageEntry {
    // Read the image header for dimensions (the `image` crate only parses
    // the header here, it does not decode pixel data).
    let dimensions = image::ImageReader::open(&path)
        .and_then(|reader| reader.with_guessed_format())
        .ok()
        .and_then(|reader| reader.into_dimensions().ok());
    let file_size = std::fs::metadata(&path).ok().map(|meta| meta.len());
    let has_caption_file = sidecar::has_caption_file(&path);
    let tags = if has_caption_file {
        sidecar::read_tags(&path, tag_separator).unwrap_or_default()
    } else {
        Vec::new()
    };
    image_entry::ImageEntry {
        path,
        dimensions,
        tags,
        file_size,
        has_caption_file,
        thumbnail: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn scan_reads_sidecars_and_sorts_by_path() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("a.png");
        let b = dir.path().join("b.png");
        let c = dir.path().join("c.txt"); // not an image
        let d = dir.path().join("d.webp");
        fs::write(&a, []).unwrap();
        fs::write(&b, []).unwrap();
        fs::write(&c, "ignored").unwrap();
        fs::write(&d, []).unwrap();
        fs::write(a.with_extension("txt"), "1girl, solo").unwrap();
        let entries = scan_directory(dir.path(), "png, webp", ", ").unwrap();
        assert_eq!(entries.len(), 3);
        assert_eq!(entries[0].path.file_name().unwrap(), "a.png");
        assert_eq!(entries[0].tags, ["1girl", "solo"]);
        assert!(entries[0].has_caption_file);
        assert!(!entries[1].has_caption_file);
        assert!(entries[1].tags.is_empty());
        assert_eq!(entries[2].path.file_name().unwrap(), "d.webp");
    }

    #[test]
    fn scan_case_insensitive_suffixes() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("x.JPG"), []).unwrap();
        let entries = scan_directory(dir.path(), "jpg", ", ").unwrap();
        assert_eq!(entries.len(), 1);
    }

    /// A temp folder unique to this process and test, removed on drop.
    struct ScratchDir(std::path::PathBuf);

    impl ScratchDir {
        fn new(test_name: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "tg-core-scan-{}-{}",
                std::process::id(),
                test_name
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for ScratchDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn write_tiny_png(path: &std::path::Path) {
        image::RgbImage::new(2, 3).save(path).unwrap();
    }

    #[test]
    fn scan_parallel_path_matches_sequential_contract() {
        let scratch = ScratchDir::new("parallel");
        let root = &scratch.0;
        let count = 40;
        for index in (0..count).rev() {
            write_tiny_png(&root.join(format!("img_{index:02}.png")));
            if index % 3 == 0 {
                fs::write(
                    root.join(format!("img_{index:02}.txt")),
                    format!("tag_{index}, shared"),
                )
                .unwrap();
            }
        }
        // Non-image files and a directory that merely looks like an image.
        fs::write(root.join("notes.txt"), "not an image").unwrap();
        fs::write(root.join("readme.md"), "not an image").unwrap();
        fs::create_dir(root.join("folder.png")).unwrap();

        let entries = scan_directory(root, "png", ", ").unwrap();
        assert_eq!(entries.len(), count);
        for window in entries.windows(2) {
            assert!(window[0].path < window[1].path, "entries must be sorted");
        }
        for (position, entry) in entries.iter().enumerate() {
            let name = entry
                .path
                .file_name()
                .unwrap()
                .to_string_lossy()
                .into_owned();
            assert_eq!(name, format!("img_{position:02}.png"));
            assert_eq!(entry.dimensions, Some((2, 3)));
            assert!(entry.file_size.unwrap() > 0);
            if position % 3 == 0 {
                assert!(entry.has_caption_file);
                assert_eq!(
                    entry.tags,
                    [format!("tag_{position}"), "shared".to_string()]
                );
            } else {
                assert!(!entry.has_caption_file);
                assert!(entry.tags.is_empty());
            }
        }
    }

    #[test]
    fn scan_small_folder_sequential_path() {
        let scratch = ScratchDir::new("small");
        let root = &scratch.0;
        write_tiny_png(&root.join("b.png"));
        write_tiny_png(&root.join("a.png"));
        fs::write(root.join("a.txt"), "x, y").unwrap();
        fs::write(root.join("c.txt"), "ignored").unwrap();

        let entries = scan_directory(root, "png", ", ").unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].path.file_name().unwrap(), "a.png");
        assert_eq!(entries[0].dimensions, Some((2, 3)));
        assert!(entries[0].has_caption_file);
        assert_eq!(entries[0].tags, ["x", "y"]);
        assert_eq!(entries[1].path.file_name().unwrap(), "b.png");
        assert!(!entries[1].has_caption_file);
        assert!(entries[1].tags.is_empty());
    }
}
