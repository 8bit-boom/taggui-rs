//! Sidecar `.txt` caption files, ported byte-for-byte from
//! `taggui/models/image_list_model.py`:
//!
//! Read  (line 157): `read_text(encoding='utf-8', errors='replace')`,
//!        split on `tag_separator`, strip each tag, drop empties.
//! Write (line 184): `write_text(tag_separator.join(tags),
//!        encoding='utf-8', errors='replace')` - joined with the
//!        separator, **no trailing newline**.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::image_entry::with_txt_suffix;

/// Errors that can occur while reading or writing a sidecar file.
#[derive(Debug, thiserror::Error)]
pub enum SidecarError {
    #[error("failed to read {path}: {source}")]
    Read {
        path: Box<Path>,
        source: std::io::Error,
    },
    #[error("failed to write {path}: {source}")]
    Write {
        path: Box<Path>,
        source: std::io::Error,
    },
}

/// Parse caption text into tags exactly like the Python app: split on the
/// separator, strip whitespace from each tag, drop empty tags.
///
/// Invalid UTF-8 becomes U+FFFD replacement characters, matching Python's
/// `errors='replace'`.
pub fn parse_tags(caption: &str, tag_separator: &str) -> Vec<String> {
    caption
        .split(tag_separator)
        .map(|tag| tag.trim())
        .filter(|tag| !tag.is_empty())
        .map(str::to_owned)
        .collect()
}

/// Read a sidecar `.txt` file and parse it into tags.
pub fn read_tags(image_path: &Path, tag_separator: &str) -> Result<Vec<String>, SidecarError> {
    let caption_path = with_txt_suffix(image_path);
    let bytes = fs::read(&caption_path).map_err(|source| SidecarError::Read {
        path: caption_path.clone().into_boxed_path(),
        source,
    })?;
    // `String::from_utf8_lossy` inserts U+FFFD for invalid bytes, the same
    // replacement marker Python's `errors='replace'` inserts.
    let caption = String::from_utf8_lossy(&bytes);
    Ok(parse_tags(&caption, tag_separator))
}

/// Write tags to the sidecar `.txt` file, joined with the separator and
/// with no trailing newline - byte-identical to the Python app's
/// `write_text(self.tag_separator.join(image.tags), encoding='utf-8')`.
pub fn write_tags(
    image_path: &Path,
    tags: &[String],
    tag_separator: &str,
) -> Result<(), SidecarError> {
    let caption_path = with_txt_suffix(image_path);
    let caption = tags.join(tag_separator);
    fs::write(&caption_path, caption.as_bytes()).map_err(|source| SidecarError::Write {
        path: caption_path.clone().into_boxed_path(),
        source,
    })
}

/// Whether a sidecar `.txt` file exists for the given image path.
pub fn has_caption_file(image_path: &Path) -> bool {
    with_txt_suffix(image_path).is_file()
}

/// Copy the sidecar `.txt` of every image in `image_paths` (images without
/// one are skipped) into `<backup_root>/.taggui-backup/<YYYYMMDD-HHMMSS>/`,
/// keeping file names. The folder is only created when at least one file is
/// copied. Returns the backup folder path and the number of files copied.
/// The timestamp is UTC.
pub fn backup_all(
    image_paths: &[PathBuf],
    backup_root: &Path,
) -> std::io::Result<(PathBuf, usize)> {
    let backup_dir = backup_root
        .join(".taggui-backup")
        .join(backup_folder_name(SystemTime::now()));
    let mut sidecars: Vec<PathBuf> = image_paths
        .iter()
        .map(|image_path| with_txt_suffix(image_path))
        .filter(|caption_path| caption_path.is_file())
        .collect();
    sidecars.sort();
    sidecars.dedup();
    if sidecars.is_empty() {
        return Ok((backup_dir, 0));
    }
    fs::create_dir_all(&backup_dir)?;
    for caption_path in &sidecars {
        if let Some(file_name) = caption_path.file_name() {
            fs::copy(caption_path, backup_dir.join(file_name))?;
        }
    }
    Ok((backup_dir, sidecars.len()))
}

/// Delete all but the newest `keep` timestamp folders inside
/// `<backup_root>/.taggui-backup/`. Folder names are `YYYYMMDD-HHMMSS`, so
/// sorting by name is chronological. Non-directory entries are left alone,
/// and a missing backup folder is not an error. Returns how many folders were
/// removed.
pub fn prune_backups(backup_root: &Path, keep: usize) -> std::io::Result<usize> {
    let backups = backup_root.join(".taggui-backup");
    let entries = match fs::read_dir(&backups) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(error) => return Err(error),
    };
    let mut folders: Vec<(std::ffi::OsString, PathBuf)> = Vec::new();
    for entry in entries {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            folders.push((entry.file_name(), entry.path()));
        }
    }
    folders.sort_by(|a, b| a.0.cmp(&b.0));
    let remove_count = folders.len().saturating_sub(keep);
    for (_, path) in &folders[..remove_count] {
        fs::remove_dir_all(path)?;
    }
    Ok(remove_count)
}

/// `YYYYMMDD-HHMMSS` (UTC) for the given instant. Uses plain civil-date
/// arithmetic so no date/time crate is needed.
fn backup_folder_name(now: SystemTime) -> String {
    let secs = now
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs() as i64)
        .unwrap_or(0);
    let (year, month, day) = civil_from_days(secs.div_euclid(86_400));
    let second_of_day = secs.rem_euclid(86_400);
    format!(
        "{year:04}{month:02}{day:02}-{:02}{:02}{:02}",
        second_of_day / 3600,
        second_of_day % 3600 / 60,
        second_of_day % 60
    )
}

/// Days since 1970-01-01 to (year, month, day), proleptic Gregorian
/// calendar (Howard Hinnant's `civil_from_days`).
fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let day_of_era = z.rem_euclid(146_097);
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_index = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_index + 2) / 5 + 1;
    let month = if month_index < 10 {
        month_index + 3
    } else {
        month_index - 9
    };
    let year = year_of_era + era * 400 + i64::from(month <= 2);
    (year, month, day)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::Duration;

    fn write_file(path: &Path, contents: &[u8]) {
        fs::write(path, contents).unwrap();
    }

    #[test]
    fn folder_name_is_utc_timestamp() {
        let epoch = UNIX_EPOCH;
        assert_eq!(backup_folder_name(epoch), "19700101-000000");
        // 2024-01-01 00:00:00 UTC, then + 1 h 1 min 1 s.
        let instant = UNIX_EPOCH + Duration::from_secs(1_704_067_200 + 3_661);
        assert_eq!(backup_folder_name(instant), "20240101-010101");
        // Leap day: 2028-02-29 12:34:56 UTC.
        let leap = UNIX_EPOCH + Duration::from_secs(1_835_440_496);
        assert_eq!(backup_folder_name(leap), "20280229-123456");
    }

    #[test]
    fn backup_copies_existing_sidecars_byte_for_byte() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let image_a = root.join("a.png");
        let image_b = root.join("b.png");
        let image_c = root.join("c.png");
        write_file(&image_a, b"png");
        write_file(&image_b, b"png");
        write_file(&image_c, b"png");
        // Non-UTF-8 bytes must survive the copy unchanged.
        write_file(&root.join("a.txt"), b"1girl, solo \xff");
        write_file(&root.join("b.txt"), b"");
        // c.png has no sidecar and is skipped.

        let images = vec![image_a.clone(), image_b.clone(), image_c.clone()];
        let (backup_dir, copied) = backup_all(&images, root).unwrap();

        assert_eq!(copied, 2);
        assert!(backup_dir.starts_with(root.join(".taggui-backup")));
        assert_eq!(
            fs::read(backup_dir.join("a.txt")).unwrap(),
            b"1girl, solo \xff"
        );
        assert_eq!(fs::read(backup_dir.join("b.txt")).unwrap(), b"");
        assert!(!backup_dir.join("c.txt").exists());
        // Originals are untouched.
        assert_eq!(fs::read(root.join("a.txt")).unwrap(), b"1girl, solo \xff");
        assert_eq!(fs::read(root.join("b.txt")).unwrap(), b"");
        assert!(image_a.is_file() && image_b.is_file() && image_c.is_file());
    }

    #[test]
    fn backup_skips_missing_images_and_creates_no_folder_when_nothing_to_copy() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let missing = root.join("gone.png");
        let (backup_dir, copied) = backup_all(std::slice::from_ref(&missing), root).unwrap();
        assert_eq!(copied, 0);
        assert!(!backup_dir.exists());
        assert!(!root.join(".taggui-backup").exists());
    }

    #[test]
    fn backup_does_not_double_count_images_sharing_a_sidecar() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        write_file(&root.join("a.png"), b"png");
        write_file(&root.join("a.txt"), b"tag");
        let images = vec![root.join("a.png"), root.join("a.png")];
        let (backup_dir, copied) = backup_all(&images, root).unwrap();
        assert_eq!(copied, 1);
        assert_eq!(fs::read(backup_dir.join("a.txt")).unwrap(), b"tag");
    }

    #[test]
    fn backup_folder_is_not_scanned_as_dataset_images() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        write_file(&root.join("top.png"), b"png");
        write_file(&root.join("top.txt"), b"tag");
        let backup_dir = root.join(".taggui-backup").join("20240101-000000");
        fs::create_dir_all(&backup_dir).unwrap();
        write_file(&backup_dir.join("x.png"), b"png");
        write_file(&backup_dir.join("x.txt"), b"tag");

        let entries = crate::scan_directory(root, "png", ", ").unwrap();
        let names: Vec<String> = entries
            .iter()
            .map(|entry| {
                entry
                    .path
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        assert_eq!(names, ["top.png"]);
    }

    #[test]
    fn prune_keeps_newest_backups() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let backups = root.join(".taggui-backup");
        for name in [
            "20240101-000000",
            "20240103-000000",
            "20240102-000000",
            "20240104-000000",
        ] {
            fs::create_dir_all(backups.join(name)).unwrap();
            write_file(&backups.join(name).join("a.txt"), b"tag");
        }

        let removed = prune_backups(root, 2).unwrap();

        assert_eq!(removed, 2);
        let mut left: Vec<String> = fs::read_dir(&backups)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        left.sort();
        assert_eq!(left, ["20240103-000000", "20240104-000000"]);
    }

    #[test]
    fn prune_is_noop_when_fewer_than_keep() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let backups = root.join(".taggui-backup");
        fs::create_dir_all(backups.join("20240101-000000")).unwrap();
        fs::create_dir_all(backups.join("20240102-000000")).unwrap();

        assert_eq!(prune_backups(root, 5).unwrap(), 0);
        assert!(backups.join("20240101-000000").is_dir());
        assert!(backups.join("20240102-000000").is_dir());
    }

    #[test]
    fn prune_ignores_files_and_missing_folder() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        // No backup folder yet.
        assert_eq!(prune_backups(root, 5).unwrap(), 0);

        let backups = root.join(".taggui-backup");
        fs::create_dir_all(&backups).unwrap();
        write_file(&backups.join("stray.txt"), b"not a backup");
        for name in ["20240101-000000", "20240102-000000", "20240103-000000"] {
            fs::create_dir_all(backups.join(name)).unwrap();
        }

        assert_eq!(prune_backups(root, 1).unwrap(), 2);
        assert!(backups.join("stray.txt").is_file());
        assert!(backups.join("20240103-000000").is_dir());
        assert!(!backups.join("20240101-000000").exists());
    }

    #[test]
    fn parses_tags_with_default_separator() {
        let tags = parse_tags("1girl, solo, long hair", ", ");
        assert_eq!(tags, ["1girl", "solo", "long hair"]);
    }

    #[test]
    fn strips_and_drops_empty_tags() {
        // Matches Python: `split` then `strip` then drop falsy. The part
        // 'b  ,' keeps its trailing comma - a comma is not whitespace, so
        // the strip leaves it (Python behaves identically).
        let tags = parse_tags("  a , , b  ,, c ", ", ");
        assert_eq!(tags, ["a", "b  ,", "c"]);
    }

    #[test]
    fn parses_tags_with_custom_separator() {
        let tags = parse_tags("a; b", "; ");
        assert_eq!(tags, ["a", "b"]);
    }

    #[test]
    fn round_trips_without_trailing_newline() {
        let dir = tempfile::tempdir().unwrap();
        let image_path = dir.path().join("img.png");
        write_file(&image_path, b"png");
        let tags = vec!["1girl".to_string(), "solo".to_string()];
        write_tags(&image_path, &tags, ", ").unwrap();
        let raw = fs::read(image_path.with_extension("txt")).unwrap();
        // Byte-exact: joined with ', ', no trailing newline.
        assert_eq!(raw, b"1girl, solo");
        assert_eq!(read_tags(&image_path, ", ").unwrap(), tags);
    }

    #[test]
    fn reading_replacement_markers_survive() {
        let dir = tempfile::tempdir().unwrap();
        let image_path = dir.path().join("img.png");
        // Invalid UTF-8 byte -> both implementations show U+FFFD.
        write_file(&image_path.with_extension("txt"), b"bad \xff tag, ok");
        let tags = read_tags(&image_path, ", ").unwrap();
        assert_eq!(tags, ["bad \u{fffd} tag", "ok"]);
    }

    #[test]
    fn empty_sidecar_yields_no_tags() {
        let dir = tempfile::tempdir().unwrap();
        let image_path = dir.path().join("img.png");
        write_file(&image_path.with_extension("txt"), b"");
        assert_eq!(read_tags(&image_path, ", ").unwrap(), Vec::<String>::new());
    }

    #[test]
    fn tags_containing_separator_survive_a_write_read_cycle_only_verbatim() {
        // The Python app has the same behavior: a tag containing the
        // separator is written verbatim and re-read as two tags. Document
        // it as a test so the Rust port never "fixes" it silently.
        let dir = tempfile::tempdir().unwrap();
        let image_path = dir.path().join("img.png");
        write_file(&image_path, b"png");
        let tags = vec!["a, b".to_string()];
        write_tags(&image_path, &tags, ", ").unwrap();
        assert_eq!(read_tags(&image_path, ", ").unwrap(), ["a", "b"]);
    }
}
