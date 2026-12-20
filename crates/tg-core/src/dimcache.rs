//! Per-folder image dimension cache.
//!
//! Reading an image header to get its width and height is the slowest part
//! of opening a big folder. The cache file `.taggui-cache` in the folder
//! remembers `(file name -> size, mtime, width, height)`; an entry is only
//! used while both the file size and the modification time still match,
//! so an edited or replaced image is read again. The file is a small text
//! format: a header line, then one tab-separated entry per line. It is safe
//! to delete at any time.

use std::collections::HashMap;
use std::path::Path;

/// File name of the cache inside the scanned folder.
pub const CACHE_FILE_NAME: &str = ".taggui-cache";
/// First line of the cache file; a different first line means "no cache".
const HEADER: &str = "taggui-dimcache 1";
/// The cache never holds more entries than this.
const MAX_ENTRIES: usize = 200_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Record {
    size: u64,
    mtime: i64,
    width: u32,
    height: u32,
}

/// Image dimensions remembered for one folder.
#[derive(Debug, Default, Clone)]
pub struct DimCache {
    entries: HashMap<String, Record>,
    dirty: bool,
}

/// A name can be stored only if it survives the line-based format.
fn is_storable(name: &str) -> bool {
    !name.is_empty() && !name.contains(['\t', '\n', '\r'])
}

impl DimCache {
    /// Load the cache of `dir`. A missing, unreadable or corrupt file gives
    /// an empty cache; this never fails.
    pub fn load(dir: &Path) -> DimCache {
        let Ok(text) = std::fs::read_to_string(dir.join(CACHE_FILE_NAME)) else {
            return DimCache::default();
        };
        Self::parse(&text).unwrap_or_default()
    }

    fn parse(text: &str) -> Option<DimCache> {
        let mut lines = text.lines();
        if lines.next()? != HEADER {
            return None;
        }
        let mut entries = HashMap::new();
        for line in lines {
            let mut fields = line.split('\t');
            let name = fields.next()?;
            let size = fields.next()?.parse().ok()?;
            let mtime = fields.next()?.parse().ok()?;
            let width = fields.next()?.parse().ok()?;
            let height = fields.next()?.parse().ok()?;
            if fields.next().is_some() || !is_storable(name) {
                return None;
            }
            entries.insert(
                name.to_owned(),
                Record {
                    size,
                    mtime,
                    width,
                    height,
                },
            );
        }
        Some(DimCache {
            entries,
            dirty: false,
        })
    }

    /// The cached dimensions of `name`, but only if the file's size and
    /// modification time (seconds since the Unix epoch) still match.
    pub fn get(&self, name: &str, size: u64, mtime: i64) -> Option<(u32, u32)> {
        let record = self.entries.get(name)?;
        (record.size == size && record.mtime == mtime).then_some((record.width, record.height))
    }

    /// Remember the dimensions of `name`. Names that cannot be stored in the
    /// line format are ignored, and so is a new entry beyond the size cap.
    pub fn insert(&mut self, name: &str, size: u64, mtime: i64, width: u32, height: u32) {
        if !is_storable(name) {
            return;
        }
        let record = Record {
            size,
            mtime,
            width,
            height,
        };
        if self.entries.get(name) == Some(&record) {
            return;
        }
        if !self.entries.contains_key(name) && self.entries.len() >= MAX_ENTRIES {
            return;
        }
        self.entries.insert(name.to_owned(), record);
        self.dirty = true;
    }

    /// True when entries changed since the cache was loaded or last saved.
    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Write the cache to `dir` through a temporary file and a rename, so a
    /// crash never leaves a half-written cache. Does nothing when nothing
    /// changed. Errors (for example a read-only folder) are returned for the
    /// caller to ignore.
    pub fn save(&self, dir: &Path) -> std::io::Result<()> {
        if !self.dirty {
            return Ok(());
        }
        let mut names: Vec<&String> = self.entries.keys().collect();
        names.sort();
        let mut text = String::with_capacity(names.len() * 48 + HEADER.len() + 1);
        text.push_str(HEADER);
        text.push('\n');
        for name in names {
            let record = self.entries[name];
            text.push_str(&format!(
                "{name}\t{}\t{}\t{}\t{}\n",
                record.size, record.mtime, record.width, record.height
            ));
        }
        let temp = dir.join(format!("{CACHE_FILE_NAME}.{}.tmp", std::process::id()));
        std::fs::write(&temp, text)?;
        if let Err(error) = std::fs::rename(&temp, dir.join(CACHE_FILE_NAME)) {
            let _ = std::fs::remove_file(&temp);
            return Err(error);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_save_and_load() {
        let dir = tempfile::tempdir().unwrap();
        let mut cache = DimCache::default();
        cache.insert("a.png", 100, 1_700_000_000, 640, 480);
        cache.insert("b b.jpg", 7, -5, 1, 2);
        assert!(cache.is_dirty());
        cache.save(dir.path()).unwrap();
        assert!(dir.path().join(CACHE_FILE_NAME).is_file());

        let loaded = DimCache::load(dir.path());
        assert!(!loaded.is_dirty());
        assert_eq!(loaded.get("a.png", 100, 1_700_000_000), Some((640, 480)));
        assert_eq!(loaded.get("b b.jpg", 7, -5), Some((1, 2)));
    }

    #[test]
    fn size_or_mtime_mismatch_is_a_miss() {
        let mut cache = DimCache::default();
        cache.insert("a.png", 100, 50, 10, 20);
        assert_eq!(cache.get("a.png", 100, 50), Some((10, 20)));
        assert_eq!(cache.get("a.png", 101, 50), None);
        assert_eq!(cache.get("a.png", 100, 51), None);
        assert_eq!(cache.get("missing.png", 100, 50), None);
    }

    #[test]
    fn corrupt_or_foreign_file_loads_as_empty() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(CACHE_FILE_NAME);
        for text in [
            "not a cache at all",
            "taggui-dimcache 1\na.png\tnot-a-number\t1\t2\t3\n",
            "taggui-dimcache 1\na.png\t1\t2\n",
            "taggui-dimcache 2\na.png\t1\t2\t3\t4\n",
        ] {
            std::fs::write(&path, text).unwrap();
            let cache = DimCache::load(dir.path());
            assert_eq!(cache.get("a.png", 1, 2), None, "text: {text:?}");
            assert!(!cache.is_dirty());
        }
    }

    #[test]
    fn missing_file_loads_as_empty() {
        let dir = tempfile::tempdir().unwrap();
        let cache = DimCache::load(dir.path());
        assert_eq!(cache.get("a.png", 1, 2), None);
    }

    #[test]
    fn unstorable_names_are_not_cached() {
        let mut cache = DimCache::default();
        cache.insert("bad\tname.png", 1, 2, 3, 4);
        cache.insert("bad\nname.png", 1, 2, 3, 4);
        assert!(!cache.is_dirty());
        assert_eq!(cache.get("bad\tname.png", 1, 2), None);
    }

    #[test]
    fn save_is_skipped_when_clean() {
        let dir = tempfile::tempdir().unwrap();
        DimCache::default().save(dir.path()).unwrap();
        assert!(!dir.path().join(CACHE_FILE_NAME).exists());
    }

    #[test]
    fn save_to_missing_folder_returns_error() {
        let dir = tempfile::tempdir().unwrap();
        let mut cache = DimCache::default();
        cache.insert("a.png", 1, 2, 3, 4);
        let missing = dir.path().join("does-not-exist");
        assert!(cache.save(&missing).is_err());
    }
}
