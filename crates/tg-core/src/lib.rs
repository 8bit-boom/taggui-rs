//! tg-core: the data layer for taggui-rs, ported from the Python TagGUI
//! (`jhc13/taggui` fork `8bit-boom/taggui`). Everything in this crate is
//! byte-parity-tested against the Python app's behavior via golden
//! fixtures - see PORT_GUIDE.md at the repository root.

pub mod chainresume;
pub mod dimcache;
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
pub mod runmanifest;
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
    scan_directory_with(directory_path, file_formats, tag_separator, false, 0)
}

/// Like [`scan_directory`], and with `include_subfolders` also the images in
/// subfolders, `max_depth` levels down (0 = no limit). Hidden folders (names
/// starting with `.`) and symbolic links to folders are skipped, so a link
/// cannot loop back.
pub fn scan_directory_with(
    directory_path: &std::path::Path,
    file_formats: &str,
    tag_separator: &str,
    include_subfolders: bool,
    max_depth: u32,
) -> Result<Vec<image_entry::ImageEntry>, std::io::Error> {
    let suffixes: Vec<String> = file_formats
        .split(',')
        .map(|format| format.trim().to_lowercase())
        .filter(|format| !format.is_empty())
        .collect();
    // First pass: collect the matching image paths (cheap directory work).
    let mut paths = Vec::new();
    // How many folder levels below the opened one may be entered: none,
    // `max_depth` levels, or unlimited when `max_depth` is 0.
    let levels = match (include_subfolders, max_depth) {
        (false, _) => 0,
        (true, 0) => u32::MAX,
        (true, depth) => depth,
    };
    collect_image_paths(directory_path, &suffixes, levels, &mut paths)?;
    // Second pass: read the per-image metadata, in parallel for big folders.
    // Dimensions come from the folder's cache when the file is unchanged.
    let mut cache = dimcache::DimCache::load(directory_path);
    let loaded = load_entries(paths, directory_path, tag_separator, &cache);
    let mut entries = Vec::with_capacity(loaded.len());
    for (entry, fresh) in loaded {
        // Workers only report new readings; the cache is updated here, after
        // the join, so no thread ever shares a mutable cache.
        if let Some(fresh) = fresh {
            if let Some(key) = cache_key(directory_path, &entry.path) {
                cache.insert(&key, fresh.size, fresh.mtime, fresh.width, fresh.height);
            }
        }
        entries.push(entry);
    }
    // A read-only folder cannot keep a cache; that is fine.
    let _ = cache.save(directory_path);
    entries.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(entries)
}

/// Append the paths of the image files in `directory` (and, while
/// `levels_left` allows, in its subfolders) whose extension is in `suffixes`.
fn collect_image_paths(
    directory: &std::path::Path,
    suffixes: &[String],
    levels_left: u32,
    paths: &mut Vec<std::path::PathBuf>,
) -> Result<(), std::io::Error> {
    for dir_entry in std::fs::read_dir(directory)? {
        let dir_entry = dir_entry?;
        let path = dir_entry.path();
        // `file_type` does not follow symbolic links.
        if dir_entry.file_type()?.is_dir() {
            let hidden = dir_entry.file_name().to_string_lossy().starts_with('.');
            if levels_left > 0 && !hidden {
                // An unreadable subfolder is skipped, not an error for the
                // whole scan.
                let _ = collect_image_paths(&path, suffixes, levels_left - 1, paths);
            }
            continue;
        }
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
    Ok(())
}

/// The dimension-cache key of an image: its path relative to the scanned
/// folder, with `/` separators. For a top-level image this is the plain file
/// name, so existing caches keep working.
fn cache_key(root: &std::path::Path, path: &std::path::Path) -> Option<String> {
    let relative = path.strip_prefix(root).ok()?;
    let parts: Vec<String> = relative
        .components()
        .map(|part| part.as_os_str().to_str().map(str::to_owned))
        .collect::<Option<_>>()?;
    Some(parts.join("/"))
}

/// Folders with fewer images than this are loaded sequentially; thread
/// startup would cost more than it saves.
const PARALLEL_THRESHOLD: usize = 16;
/// Upper bound on worker threads used to read image metadata.
const MAX_WORKERS: usize = 8;

/// A dimension reading that is not in the cache yet: what the cache needs to
/// remember it for the next scan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FreshDimensions {
    size: u64,
    mtime: i64,
    width: u32,
    height: u32,
}

/// Load one [`ImageEntry`] per path, preserving the order of `paths`. Each
/// entry comes with the dimensions read from the image header, if that was
/// needed (not found in `cache`).
/// Uses scoped std threads that pull work from a shared atomic index, so
/// slow files do not leave one worker holding up the rest. A panicking
/// worker propagates to the caller when joined.
fn load_entries(
    paths: Vec<std::path::PathBuf>,
    root: &std::path::Path,
    tag_separator: &str,
    cache: &dimcache::DimCache,
) -> Vec<(image_entry::ImageEntry, Option<FreshDimensions>)> {
    let available = std::thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1);
    let workers = available.clamp(1, MAX_WORKERS).min(paths.len());
    if paths.len() < PARALLEL_THRESHOLD || workers <= 1 {
        return paths
            .into_iter()
            .map(|path| load_entry(path, root, tag_separator, cache))
            .collect();
    }

    let next_index = std::sync::atomic::AtomicUsize::new(0);
    let paths = &paths;
    let next_index = &next_index;
    let mut indexed: Vec<(usize, (image_entry::ImageEntry, Option<FreshDimensions>))> =
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers)
                .map(|_| {
                    scope.spawn(move || {
                        let mut local = Vec::new();
                        loop {
                            let index =
                                next_index.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            let Some(path) = paths.get(index) else {
                                break;
                            };
                            local.push((
                                index,
                                load_entry(path.clone(), root, tag_separator, cache),
                            ));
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

/// Read the metadata for a single image: dimensions (from `cache` when the
/// file's size and mtime still match, else from the image header), file
/// size, and the sidecar caption file's existence and tags.
fn load_entry(
    path: std::path::PathBuf,
    root: &std::path::Path,
    tag_separator: &str,
    cache: &dimcache::DimCache,
) -> (image_entry::ImageEntry, Option<FreshDimensions>) {
    let metadata = std::fs::metadata(&path).ok();
    let file_size = metadata.as_ref().map(|meta| meta.len());
    let mtime = metadata.as_ref().and_then(modified_secs);
    let cached = match (file_size, mtime, cache_key(root, &path)) {
        (Some(size), Some(mtime), Some(key)) => cache.get(&key, size, mtime),
        _ => None,
    };
    let mut fresh = None;
    let dimensions = match cached {
        Some(dimensions) => Some(dimensions),
        None => {
            // Read the image header for dimensions (the `image` crate only
            // parses the header here, it does not decode pixel data).
            let dimensions = image::ImageReader::open(&path)
                .and_then(|reader| reader.with_guessed_format())
                .ok()
                .and_then(|reader| reader.into_dimensions().ok());
            if let (Some((width, height)), Some(size), Some(mtime)) = (dimensions, file_size, mtime)
            {
                fresh = Some(FreshDimensions {
                    size,
                    mtime,
                    width,
                    height,
                });
            }
            dimensions
        }
    };
    let has_caption_file = sidecar::has_caption_file(&path);
    let tags = if has_caption_file {
        sidecar::read_tags(&path, tag_separator).unwrap_or_default()
    } else {
        Vec::new()
    };
    let entry = image_entry::ImageEntry {
        path,
        dimensions,
        tags,
        file_size,
        has_caption_file,
        thumbnail: None,
    };
    (entry, fresh)
}

/// Modification time as seconds since the Unix epoch (negative before it).
fn modified_secs(metadata: &std::fs::Metadata) -> Option<i64> {
    let modified = metadata.modified().ok()?;
    Some(match modified.duration_since(std::time::UNIX_EPOCH) {
        Ok(after) => after.as_secs() as i64,
        Err(before) => -(before.duration().as_secs() as i64),
    })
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

    #[test]
    fn scan_includes_subfolders_only_when_asked() {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("top.png"), b"x").unwrap();
        std::fs::create_dir(root.path().join("sub")).unwrap();
        std::fs::write(root.path().join("sub").join("inner.png"), b"x").unwrap();
        std::fs::create_dir(root.path().join("sub").join("deeper")).unwrap();
        std::fs::write(
            root.path().join("sub").join("deeper").join("deep.png"),
            b"x",
        )
        .unwrap();
        std::fs::create_dir(root.path().join(".hidden")).unwrap();
        std::fs::write(root.path().join(".hidden").join("skip.png"), b"x").unwrap();

        let flat = scan_directory_with(root.path(), "png", ", ", false, 0).unwrap();
        assert_eq!(flat.len(), 1);
        assert!(flat[0].path.ends_with("top.png"));

        let depth_one = scan_directory_with(root.path(), "png", ", ", true, 1).unwrap();
        assert_eq!(depth_one.len(), 2);
        let deep = scan_directory_with(root.path(), "png", ", ", true, 0).unwrap();
        let names: Vec<_> = deep
            .iter()
            .map(|entry| entry.path.strip_prefix(root.path()).unwrap().to_path_buf())
            .collect();
        assert_eq!(
            names,
            vec![
                std::path::PathBuf::from("sub/deeper/deep.png"),
                std::path::PathBuf::from("sub/inner.png"),
                std::path::PathBuf::from("top.png"),
            ]
        );
    }

    #[test]
    fn scan_twice_gives_identical_entries_and_writes_cache() {
        let scratch = ScratchDir::new("cache-twice");
        let root = &scratch.0;
        for index in 0..20 {
            write_tiny_png(&root.join(format!("img_{index:02}.png")));
        }
        fs::write(root.join("img_00.txt"), "a, b").unwrap();

        let first = scan_directory(root, "png", ", ").unwrap();
        assert!(root.join(".taggui-cache").is_file());
        let second = scan_directory(root, "png", ", ").unwrap();
        assert_eq!(first.len(), 20);
        assert_eq!(first.len(), second.len());
        for (a, b) in first.iter().zip(&second) {
            assert_eq!(a.path, b.path);
            assert_eq!(a.dimensions, b.dimensions);
            assert_eq!(a.file_size, b.file_size);
            assert_eq!(a.tags, b.tags);
            assert_eq!(a.has_caption_file, b.has_caption_file);
        }
        assert!(first.iter().all(|entry| entry.dimensions == Some((2, 3))));
    }

    #[test]
    fn scan_uses_cached_dimensions_only_while_size_and_mtime_match() {
        let scratch = ScratchDir::new("cache-hit");
        let root = &scratch.0;
        write_tiny_png(&root.join("a.png"));
        scan_directory(root, "png", ", ").unwrap();

        // Replace the cache with a value no header could produce. Matching
        // size and mtime must serve it, proving the header was not re-read.
        let path = root.join("a.png");
        let meta = fs::metadata(&path).unwrap();
        let mtime = modified_secs(&meta).unwrap();
        let fake = format!(
            "taggui-dimcache 1\na.png\t{}\t{}\t99\t98\n",
            meta.len(),
            mtime
        );
        fs::write(root.join(".taggui-cache"), fake).unwrap();
        let entries = scan_directory(root, "png", ", ").unwrap();
        assert_eq!(entries[0].dimensions, Some((99, 98)));

        // A changed file size invalidates the entry and the real size wins.
        image::RgbImage::new(5, 7).save(&path).unwrap();
        let entries = scan_directory(root, "png", ", ").unwrap();
        assert_eq!(entries[0].dimensions, Some((5, 7)));
        let entries = scan_directory(root, "png", ", ").unwrap();
        assert_eq!(entries[0].dimensions, Some((5, 7)));
    }

    #[test]
    fn scan_tolerates_corrupt_cache_file() {
        let scratch = ScratchDir::new("cache-corrupt");
        let root = &scratch.0;
        write_tiny_png(&root.join("a.png"));
        fs::write(root.join(".taggui-cache"), "garbage\x00\n\tnot a row").unwrap();
        let entries = scan_directory(root, "png", ", ").unwrap();
        assert_eq!(entries[0].dimensions, Some((2, 3)));
    }
}
