//! The resume point of a model chain that was stopped or interrupted.
//!
//! Stored as TOML next to the app's `config.toml`, not in the dataset folder:
//! the step snapshots hold API keys, and datasets get copied and shared.

use std::io;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::settings::CaptionSettings;

/// File name of the resume point, beside `config.toml`.
pub const FILE_NAME: &str = "chain-resume.toml";

/// What one finished step produced for one image.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SavedOutput {
    pub label: String,
    pub text: String,
    pub is_tags: bool,
}

/// One image the chain runs over.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SavedImage {
    pub path: PathBuf,
    /// The current step already captioned this image.
    pub done: bool,
    /// Step captions so far, one per step, for `{stepN}` in later prompts.
    #[serde(default)]
    pub outputs: Vec<SavedOutput>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChainResume {
    /// The dataset folder the chain was started in.
    pub folder: PathBuf,
    /// The step (0-based) to continue with.
    pub step_index: usize,
    /// The steps as they were when the run started.
    pub steps: Vec<CaptionSettings>,
    /// The run's images, in run order.
    pub images: Vec<SavedImage>,
}

impl ChainResume {
    /// The resume point at `path`; `None` when there is none, or the file is
    /// unreadable, corrupt or does not point at one of its steps.
    pub fn load(path: &Path) -> Option<ChainResume> {
        let text = std::fs::read_to_string(path).ok()?;
        let resume: ChainResume = toml::from_str(&text).ok()?;
        (resume.step_index < resume.steps.len()).then_some(resume)
    }

    /// Write atomically (temporary file, then rename).
    pub fn save(&self, path: &Path) -> io::Result<()> {
        let text = toml::to_string(self).map_err(io::Error::other)?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let temporary = path.with_extension("toml.tmp");
        std::fs::write(&temporary, text)?;
        std::fs::rename(&temporary, path)
    }

    /// Remove the file; a missing file is not an error.
    pub fn clear(path: &Path) -> io::Result<()> {
        match std::fs::remove_file(path) {
            Err(error) if error.kind() != io::ErrorKind::NotFound => Err(error),
            _ => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> ChainResume {
        ChainResume {
            folder: PathBuf::from("/data/set"),
            step_index: 1,
            steps: vec![CaptionSettings::default(), CaptionSettings::default()],
            images: vec![
                SavedImage {
                    path: PathBuf::from("/data/set/a.png"),
                    done: true,
                    outputs: vec![SavedOutput {
                        label: "tagger".into(),
                        text: "cat, \"dog\"\nsecond line".into(),
                        is_tags: true,
                    }],
                },
                SavedImage {
                    path: PathBuf::from("/data/set/sub/b.png"),
                    done: false,
                    outputs: Vec::new(),
                },
            ],
        }
    }

    #[test]
    fn round_trips_and_clears() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nested").join(FILE_NAME);
        assert_eq!(ChainResume::load(&path), None);
        sample().save(&path).unwrap();
        assert_eq!(ChainResume::load(&path), Some(sample()));
        ChainResume::clear(&path).unwrap();
        ChainResume::clear(&path).unwrap();
        assert_eq!(ChainResume::load(&path), None);
    }

    #[test]
    fn corrupt_or_out_of_range_files_are_ignored() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(FILE_NAME);
        std::fs::write(&path, "not = [toml").unwrap();
        assert_eq!(ChainResume::load(&path), None);
        let mut resume = sample();
        resume.step_index = 2;
        resume.save(&path).unwrap();
        assert_eq!(ChainResume::load(&path), None);
    }
}
