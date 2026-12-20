//! Manifest of an in-progress captioning run, so an interrupted run can be
//! resumed later.
//!
//! While a run is going, the dataset folder holds a `.taggui-run` file that
//! lists the run's target image file names and the ones already captioned.
//! It is removed when every target was reported, and kept when the run was
//! cancelled or stopped early. The format is a small text file: a header
//! line, then one `key<TAB>value` line per fact.

use std::collections::HashSet;
use std::path::Path;

/// File name of the manifest inside the dataset folder.
pub const MANIFEST_FILE_NAME: &str = ".taggui-run";
/// First line of the manifest file; anything else counts as corrupt.
const HEADER: &str = "taggui-run 1";

/// A captioning run that may still have images left to caption.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunManifest {
    /// When the run started, in seconds since the Unix epoch.
    pub started_unix: u64,
    /// The caption backend the run used (for example `remote`).
    pub backend: String,
    /// File names of the images the run covers, in run order.
    pub targets: Vec<String>,
    /// File names of the targets captioned successfully so far.
    pub done: Vec<String>,
}

/// A name survives the line format only without tabs or line breaks.
fn is_storable(name: &str) -> bool {
    !name.contains(['\t', '\n', '\r'])
}

/// Keeps a free-text value on one line.
fn one_line(value: &str) -> String {
    value
        .chars()
        .map(|c| {
            if matches!(c, '\t' | '\n' | '\r') {
                ' '
            } else {
                c
            }
        })
        .collect()
}

impl RunManifest {
    /// Start a manifest for a run with the given targets and nothing done.
    pub fn new(started_unix: u64, backend: &str, targets: Vec<String>) -> RunManifest {
        RunManifest {
            started_unix,
            backend: backend.to_owned(),
            targets,
            done: Vec::new(),
        }
    }

    /// Write the manifest into `dir` through a temporary file and a rename.
    /// Targets and done names that contain tabs or line breaks are skipped.
    pub fn save(&self, dir: &Path) -> std::io::Result<()> {
        let mut text = String::new();
        text.push_str(HEADER);
        text.push('\n');
        text.push_str(&format!("started\t{}\n", self.started_unix));
        text.push_str(&format!("backend\t{}\n", one_line(&self.backend)));
        for target in self.targets.iter().filter(|name| is_storable(name)) {
            text.push_str(&format!("target\t{target}\n"));
        }
        for done in self.done.iter().filter(|name| is_storable(name)) {
            text.push_str(&format!("done\t{done}\n"));
        }
        let temp = dir.join(format!("{MANIFEST_FILE_NAME}.{}.tmp", std::process::id()));
        std::fs::write(&temp, text)?;
        if let Err(error) = std::fs::rename(&temp, dir.join(MANIFEST_FILE_NAME)) {
            let _ = std::fs::remove_file(&temp);
            return Err(error);
        }
        Ok(())
    }

    /// Read the manifest of `dir`. `None` when there is no file or it is
    /// corrupt; this never fails loudly.
    pub fn load(dir: &Path) -> Option<RunManifest> {
        let text = std::fs::read_to_string(dir.join(MANIFEST_FILE_NAME)).ok()?;
        Self::parse(&text)
    }

    fn parse(text: &str) -> Option<RunManifest> {
        let mut lines = text.lines();
        if lines.next()? != HEADER {
            return None;
        }
        let mut started_unix = None;
        let mut backend = None;
        let mut targets = Vec::new();
        let mut done = Vec::new();
        for line in lines {
            let (key, value) = line.split_once('\t')?;
            match key {
                "started" if started_unix.is_none() => {
                    started_unix = Some(value.parse().ok()?);
                }
                "backend" if backend.is_none() => backend = Some(value.to_owned()),
                "target" => targets.push(value.to_owned()),
                "done" => done.push(value.to_owned()),
                _ => return None,
            }
        }
        Some(RunManifest {
            started_unix: started_unix?,
            backend: backend?,
            targets,
            done,
        })
    }

    /// Delete the manifest file of `dir`. A missing file is not an error.
    pub fn clear(dir: &Path) -> std::io::Result<()> {
        match std::fs::remove_file(dir.join(MANIFEST_FILE_NAME)) {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(error),
        }
    }

    /// Targets not captioned yet, in the order the run lists them.
    pub fn remaining(&self) -> Vec<String> {
        let done: HashSet<&String> = self.done.iter().collect();
        self.targets
            .iter()
            .filter(|target| !done.contains(target))
            .cloned()
            .collect()
    }

    /// Record a target as captioned. Recording the same name twice has no
    /// further effect.
    pub fn mark_done(&mut self, name: &str) {
        if !self.done.iter().any(|done| done == name) {
            self.done.push(name.to_owned());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> RunManifest {
        RunManifest::new(
            1_700_000_123,
            "remote",
            vec!["a.png".into(), "b b.jpg".into(), "c.webp".into()],
        )
    }

    #[test]
    fn roundtrip_save_and_load() {
        let dir = tempfile::tempdir().unwrap();
        let mut manifest = sample();
        manifest.mark_done("b b.jpg");
        manifest.save(dir.path()).unwrap();
        assert!(dir.path().join(MANIFEST_FILE_NAME).is_file());
        assert_eq!(RunManifest::load(dir.path()), Some(manifest));
    }

    #[test]
    fn remaining_keeps_target_order() {
        let mut manifest = sample();
        assert_eq!(manifest.remaining(), ["a.png", "b b.jpg", "c.webp"]);
        manifest.mark_done("b b.jpg");
        assert_eq!(manifest.remaining(), ["a.png", "c.webp"]);
        manifest.mark_done("a.png");
        assert_eq!(manifest.remaining(), ["c.webp"]);
    }

    #[test]
    fn mark_done_is_idempotent() {
        let mut manifest = sample();
        manifest.mark_done("a.png");
        manifest.mark_done("a.png");
        assert_eq!(manifest.done, ["a.png"]);
        assert_eq!(manifest.remaining(), ["b b.jpg", "c.webp"]);
    }

    #[test]
    fn corrupt_file_loads_as_none() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(MANIFEST_FILE_NAME);
        for text in [
            "garbage",
            "taggui-run 2\nstarted\t1\nbackend\tremote\n",
            "taggui-run 1\nstarted\tnot-a-number\nbackend\tremote\n",
            "taggui-run 1\nbackend\tremote\n",
            "taggui-run 1\nstarted\t1\n",
            "taggui-run 1\nstarted\t1\nbackend\tremote\nweird\tline\n",
            "taggui-run 1\nstarted\t1\nbackend\tremote\nnoseparator\n",
        ] {
            std::fs::write(&path, text).unwrap();
            assert_eq!(RunManifest::load(dir.path()), None, "text: {text:?}");
        }
    }

    #[test]
    fn missing_file_loads_as_none() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(RunManifest::load(dir.path()), None);
    }

    #[test]
    fn clear_removes_file_and_tolerates_missing() {
        let dir = tempfile::tempdir().unwrap();
        sample().save(dir.path()).unwrap();
        RunManifest::clear(dir.path()).unwrap();
        assert!(!dir.path().join(MANIFEST_FILE_NAME).exists());
        assert_eq!(RunManifest::load(dir.path()), None);
        RunManifest::clear(dir.path()).unwrap();
    }

    #[test]
    fn names_with_line_breaks_are_skipped() {
        let dir = tempfile::tempdir().unwrap();
        let manifest = RunManifest::new(5, "local", vec!["ok.png".into(), "bad\nname.png".into()]);
        manifest.save(dir.path()).unwrap();
        let loaded = RunManifest::load(dir.path()).unwrap();
        assert_eq!(loaded.targets, ["ok.png"]);
        assert_eq!(loaded.backend, "local");
    }
}
