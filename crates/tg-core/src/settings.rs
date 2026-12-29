//! App settings, ported from `taggui/utils/settings.py`'s defaults.
//! Stored as `config.toml` next to nothing in particular: the GUI decides
//! where to keep it (platform config dir). This intentionally does NOT
//! reuse the Python app's QSettings store - that's a documented
//! divergence (see PORT_STATUS.md).

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// Tag separator used for sidecar files (the Python default appends a
    /// space: `insert_space_after_tag_separator`).
    pub tag_separator: String,
    /// Whether to append a space after the tag separator (Python default:
    /// true, making the effective separator ", ").
    pub insert_space_after_tag_separator: bool,
    pub image_list_file_formats: String,
    pub image_list_image_width: u32,
    pub autocomplete_tags: bool,
    pub font_size: u32,
    /// UI scale in percent (50-300), the Python `ui_scale_percent`.
    pub ui_scale_percent: u32,
    /// How the zoom is chosen: "auto" (from the monitor size), "manual"
    /// (`ui_scale_percent`), or "" when unset. Unset is resolved by
    /// [`Settings::resolved_scale_mode`].
    pub ui_scale_mode: String,
    pub danbooru_tags_csv_path: String,
    /// Saved image-list filters, name -> filter text.
    pub saved_filters: std::collections::BTreeMap<String, String>,
    /// Tag presets: reusable tag lists applied to images.
    pub tag_presets: Vec<TagPreset>,
    /// Saved captioning profiles, keyed by name (Python stores these as a
    /// JSON blob in QSettings; here they live in config.toml).
    pub caption_profiles: std::collections::BTreeMap<String, CaptionSettings>,
    /// Saved model chains: name -> ordered caption-settings steps
    /// (Python stores JSON in QSettings key `model_chains`).
    pub model_chains: std::collections::BTreeMap<String, Vec<CaptionSettings>>,
    /// Per-backend settings snapshots (Python: `model_settings`): switching
    /// the model/backend saves the outgoing form and restores the incoming
    /// backend's own last settings.
    pub backend_settings: std::collections::BTreeMap<String, CaptionSettings>,
    /// Settings remembered per model (key from the Auto-Captioner:
    /// `local:<path>`, `wd:<path>` or `remote:<url>|<model>`): selecting the
    /// model again restores its prompt, sampling, thinking, image-size and
    /// GPU settings.
    pub model_settings: std::collections::BTreeMap<String, CaptionSettings>,
    /// The Auto-Captioner form as it was when the app last ran, restored at
    /// startup.
    pub last_caption_form: Option<CaptionSettings>,
    /// Launcher for a local `vllm serve` process.
    pub vllm: crate::vllm::VllmSettings,
    /// Directory where downloaded captioning models are stored.
    pub models_directory_path: String,
    /// Hugging Face repo ids the user added to the model list (Python's
    /// `user_models`), shown in the model picker next to the built-ins.
    pub user_models: Vec<String>,
    /// Most-recently opened image folders, newest first (the "Recent" menu).
    pub recent_folders: Vec<String>,
    /// Main window size in points, restored on the next start.
    pub window_size: Option<[f32; 2]>,
    pub window_maximized: bool,
    /// Open the most recent folder automatically at startup.
    pub reopen_last_folder: bool,
    /// Also list the images in subfolders of the opened folder.
    pub include_subfolders: bool,
    /// Keep the PC awake while a captioning or chain run is busy.
    pub keep_awake_during_run: bool,
    /// Turn the PC off (after a short delay) when a run finishes.
    pub shutdown_after_run: bool,
    /// How many folder levels below the opened folder to include (0 = no limit).
    pub subfolder_depth: u32,
    /// Last prompt-template picker choices (target model, purpose,
    /// captioning model), by name, shared by the Auto-Captioner and the
    /// model-chain editor. Empty = first entry.
    pub template_model: String,
    pub template_purpose: String,
    pub template_captioner: String,
    /// Copy every existing caption (.txt) file into a `.taggui-backup`
    /// folder before a captioning run starts. On by default; the newest
    /// backups are kept (see `sidecar::prune_backups`).
    pub backup_before_caption_run: bool,
    /// Colour theme: "system" (follow the OS), "dark" or "light".
    pub theme: String,
    /// Stronger text and outline contrast for low-vision use.
    pub high_contrast: bool,
    /// View menu state (which side panels are shown).
    pub show_presets: bool,
    pub show_tags: bool,
    pub show_captioner: bool,
    pub show_dataset: bool,
    /// Sampling knobs for caption generation (Python's advanced-captioning
    /// settings; the remote/local backends pass them straight through).
    pub top_k: u32,
    pub top_p: f64,
    pub repetition_penalty: f64,
    /// Persisted "Delete original files" checkbox in the Convert Images
    /// dialog (Python `SettingsBigCheckBox` key
    /// `convert_images_delete_originals`).
    pub convert_images_delete_originals: bool,
    /// Python `SettingsBigCheckBox` key
    /// `show_alert_when_captioning_finished`: the checkbox in the
    /// multi-image caption confirmation. Default true (Python default).
    #[serde(default = "default_true")]
    pub show_alert_when_captioning_finished: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TagPreset {
    pub name: String,
    pub tags: Vec<String>,
}

/// A saved snapshot of the Auto-Captioner form ("caption profile"),
/// ported from the dict returned by `auto_captioner.py::get_caption_settings`.
/// Stored per-profile in `Settings::caption_profiles`; every field has a
/// default so older/incomplete files still load (Python's
/// `apply_caption_settings` keeps current values for missing keys).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CaptionSettings {
    pub backend: String,
    pub api_base_url: String,
    pub api_key: String,
    pub api_model_name: String,
    /// "vLLM (this PC)": the Hugging Face model it loads.
    pub vllm_model: String,
    pub prompt: String,
    pub batch_size: usize,
    pub max_tokens: u32,
    pub do_sample: bool,
    pub temperature: f64,
    pub test_run_count: usize,
    pub skip_already_captioned: bool,
    pub caption_position: String,
    /// Sampling knobs lifted from app-level settings so profiles, chains,
    /// and presets travel with the form (Python stores them inside
    /// `generation_parameters` in the same snapshot).
    pub top_k: u32,
    pub top_p: f64,
    pub repetition_penalty: f64,
    pub min_new_tokens: u32,
    pub disable_thinking: bool,
    pub keep_thinking: bool,
    pub local_model_path: String,
    pub local_mmproj_path: String,
    pub local_gpu_layers: i32,
    /// Local models: keep the attention (KV) cache in 8 bits instead of 16,
    /// which halves its memory.
    pub local_kv_cache_8bit: bool,
    /// Local vision models with dynamic resolution (Qwen-VL family) scale each
    /// image to between these many image tokens.
    pub image_min_tokens: u32,
    pub image_max_tokens: u32,
    /// Remote API: downscale the longest side to this many pixels before
    /// sending (0 = send the original size).
    pub remote_max_side: u32,
    pub wd_model_path: String,
    pub wd_min_probability: f32,
    pub wd_max_tags: usize,
    pub wd_tags_to_exclude: String,
    /// Output cleanup applied to every caption from a language model (not
    /// to WD tagger tags): see `postprocess::PostProcess`.
    pub strip_markdown: bool,
    pub strip_preamble: bool,
    pub collapse_whitespace: bool,
    /// Opt-in: join multi-paragraph replies into one line. Off by default so
    /// saved captions stay byte-identical to the Python TagGUI.
    #[serde(default)]
    pub join_paragraphs: bool,
    pub trigger_word: String,
    pub trigger_prepend: bool,
    /// Skip captions that look like a model refusal or are empty: they are
    /// reported as failures and not saved (see `postprocess::validate_caption`).
    pub validate_captions: bool,
    /// Model chains only: the 1-based numbers of the earlier steps whose
    /// outputs this step reads (`{captions}`, `{inputs}`, `{tags}`). Empty
    /// means every earlier step. Ignored outside a chain.
    #[serde(default)]
    pub input_steps: Vec<u32>,
    /// Model chains only: how far this step trusts each earlier step's
    /// output. Steps not listed use the medium level.
    #[serde(default)]
    pub input_trust: Vec<InputTrust>,
}

/// Trust in one earlier chain step's output. `level`: 0 low, 1 medium
/// (default), 2 high.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputTrust {
    pub step: u32,
    pub level: u8,
}

impl Settings {
    /// The effective UI scale mode, `"auto"` or `"manual"`. An unset mode
    /// (`ui_scale_mode` empty, as in configs from before the option existed)
    /// is manual when the user had changed the scale from 100%, so their
    /// choice is kept, and auto otherwise.
    pub fn resolved_scale_mode(&self) -> &'static str {
        match self.ui_scale_mode.as_str() {
            "manual" => "manual",
            "auto" => "auto",
            _ if self.ui_scale_percent != 100 => "manual",
            _ => "auto",
        }
    }
}

impl Default for CaptionSettings {
    fn default() -> Self {
        Self {
            backend: String::from("remote"),
            api_base_url: String::from("http://127.0.0.1:8000/v1"),
            api_key: String::new(),
            api_model_name: String::new(),
            vllm_model: String::new(),
            prompt: String::from("Describe this image in detail."),
            batch_size: 4,
            max_tokens: 300,
            do_sample: false,
            temperature: 0.7,
            test_run_count: 0,
            skip_already_captioned: false,
            caption_position: String::from("Insert after last tag"),
            top_k: 50,
            top_p: 1.0,
            repetition_penalty: 1.0,
            min_new_tokens: 1,
            disable_thinking: false,
            keep_thinking: false,
            local_model_path: String::new(),
            local_mmproj_path: String::new(),
            local_gpu_layers: 0,
            local_kv_cache_8bit: false,
            image_min_tokens: 2048,
            image_max_tokens: 4096,
            remote_max_side: 0,
            wd_model_path: String::new(),
            wd_min_probability: 0.35,
            wd_max_tags: 30,
            wd_tags_to_exclude: String::new(),
            strip_markdown: true,
            strip_preamble: true,
            collapse_whitespace: true,
            join_paragraphs: false,
            trigger_word: String::new(),
            trigger_prepend: true,
            validate_captions: true,
            input_steps: Vec::new(),
            input_trust: Vec::new(),
        }
    }
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            tag_separator: String::from(","),
            insert_space_after_tag_separator: true,
            image_list_file_formats: String::from(
                "avif, bmp, gif, jpg, jpeg, png, tif, tiff, webp",
            ),
            image_list_image_width: 200,
            autocomplete_tags: true,
            font_size: 16,
            ui_scale_percent: 100,
            ui_scale_mode: String::new(),
            danbooru_tags_csv_path: String::new(),
            saved_filters: std::collections::BTreeMap::new(),
            tag_presets: Vec::new(),
            caption_profiles: std::collections::BTreeMap::new(),
            model_chains: std::collections::BTreeMap::new(),
            backend_settings: std::collections::BTreeMap::new(),
            model_settings: std::collections::BTreeMap::new(),
            last_caption_form: None,
            vllm: Default::default(),
            models_directory_path: String::new(),
            user_models: Vec::new(),
            recent_folders: Vec::new(),
            window_size: None,
            window_maximized: false,
            reopen_last_folder: true,
            include_subfolders: false,
            keep_awake_during_run: false,
            shutdown_after_run: false,
            subfolder_depth: 0,
            template_model: String::new(),
            template_purpose: String::new(),
            template_captioner: String::new(),
            backup_before_caption_run: true,
            theme: "system".to_owned(),
            high_contrast: false,
            show_presets: true,
            show_tags: true,
            show_captioner: true,
            show_dataset: true,
            top_k: 50,
            top_p: 1.0,
            repetition_penalty: 1.0,
            convert_images_delete_originals: false,
            show_alert_when_captioning_finished: true,
        }
    }
}

impl Settings {
    /// The separator actually used to join/split tags: the separator plus
    /// an appended space when `insert_space_after_tag_separator` is set
    /// (Python's `get_tag_separator`).
    pub fn effective_tag_separator(&self) -> String {
        // The settings dialog accepts `\n` for a newline separator (stored
        // as a real newline; no trailing space is added then).
        if self.tag_separator == "\\n" || self.tag_separator == "\n" {
            return String::from("\n");
        }
        let mut separator = self.tag_separator.clone();
        if self.insert_space_after_tag_separator {
            separator.push(' ');
        }
        separator
    }

    pub fn load(path: &Path) -> Result<Self, toml::de::Error> {
        let text = std::fs::read_to_string(path).unwrap_or_default();
        toml::from_str(&text)
    }

    /// Writes the settings atomically: the text goes to a sibling
    /// `<file name>.tmp` first, which is then renamed over `path`, so a crash
    /// mid-write never leaves a truncated config file behind.
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let text = toml::to_string_pretty(self).expect("settings serialize as TOML");
        let tmp = path_with_suffix(path, ".tmp");
        let result = std::fs::write(&tmp, text).and_then(|()| std::fs::rename(&tmp, path));
        if result.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        result
    }

    /// Loads settings for startup. A missing or empty file gives defaults.
    /// A file that fails to parse is renamed to `<file name>.bad-<unix
    /// seconds>` (so the next save cannot overwrite it) and defaults are
    /// used; the returned string is a one-line warning for the user.
    pub fn load_or_backup(path: &Path) -> (Settings, Option<String>) {
        let text = match std::fs::read_to_string(path) {
            Ok(text) => text,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return (Settings::default(), None);
            }
            Err(error) => return Self::back_up_corrupt(path, &error.to_string()),
        };
        if text.trim().is_empty() {
            return (Settings::default(), None);
        }
        match toml::from_str::<Settings>(&text) {
            Ok(settings) => (settings, None),
            Err(error) => Self::back_up_corrupt(path, &error.to_string()),
        }
    }

    fn back_up_corrupt(path: &Path, error: &str) -> (Settings, Option<String>) {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|elapsed| elapsed.as_secs())
            .unwrap_or(0);
        let backup = path_with_suffix(path, &format!(".bad-{stamp}"));
        let message = if std::fs::rename(path, &backup).is_ok() {
            format!(
                "The settings file could not be read ({error}); it was saved as {} and defaults are used.",
                backup.display()
            )
        } else {
            format!(
                "The settings file could not be read ({error}) and could not be backed up; defaults are used."
            )
        };
        (Settings::default(), Some(message))
    }
}

/// `path` with `suffix` appended to its file name, in the same directory.
fn path_with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(suffix);
    path.with_file_name(name)
}

/// The default config file path for this platform.
pub fn default_config_path() -> PathBuf {
    if let Some(dir) = dirs::config_dir() {
        return dir.join("taggui-rs").join("config.toml");
    }
    PathBuf::from("taggui-rs-config.toml")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effective_separator_matches_python_default() {
        let settings = Settings::default();
        assert_eq!(settings.effective_tag_separator(), ", ");
        let no_space = Settings {
            insert_space_after_tag_separator: false,
            ..Settings::default()
        };
        assert_eq!(no_space.effective_tag_separator(), ",");
    }

    #[test]
    fn round_trips_through_toml() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        Settings::default().save(&path).unwrap();
        let loaded = Settings::load(&path).unwrap();
        assert_eq!(loaded, Settings::default());
    }

    #[test]
    fn old_caption_settings_load_output_cleanup_defaults() {
        let old = "backend = \"local\"\nprompt = \"Describe.\"\n";
        let loaded: CaptionSettings = toml::from_str(old).unwrap();
        assert_eq!(loaded.backend, "local");
        assert!(loaded.strip_markdown);
        assert!(loaded.strip_preamble);
        assert!(loaded.collapse_whitespace);
        assert!(!loaded.join_paragraphs);
        assert!(loaded.trigger_word.is_empty());
        assert!(loaded.trigger_prepend);
        assert_eq!(
            loaded,
            CaptionSettings {
                backend: "local".into(),
                prompt: "Describe.".into(),
                ..CaptionSettings::default()
            }
        );
    }

    #[test]
    fn join_paragraphs_defaults_off_and_round_trips() {
        let old = "backend = \"remote\"\ncollapse_whitespace = true\n";
        let loaded: CaptionSettings = toml::from_str(old).unwrap();
        assert!(!loaded.join_paragraphs);
        let on: CaptionSettings = toml::from_str("join_paragraphs = true\n").unwrap();
        assert!(on.join_paragraphs);
        let text = toml::to_string(&on).unwrap();
        let back: CaptionSettings = toml::from_str(&text).unwrap();
        assert_eq!(back, on);
    }

    #[test]
    fn input_trust_round_trips_and_defaults_empty() {
        let loaded: CaptionSettings = toml::from_str("").unwrap();
        assert!(loaded.input_trust.is_empty());
        let s = CaptionSettings {
            input_trust: vec![InputTrust { step: 2, level: 2 }],
            ..CaptionSettings::default()
        };
        let text = toml::to_string(&s).unwrap();
        let back: CaptionSettings = toml::from_str(&text).unwrap();
        assert_eq!(back.input_trust, vec![InputTrust { step: 2, level: 2 }]);
    }

    #[test]
    fn old_caption_settings_load_with_no_input_steps() {
        let old = "backend = \"wd_tagger\"\ncaption_position = \"Do not add to tags\"\n";
        let loaded: CaptionSettings = toml::from_str(old).unwrap();
        assert!(loaded.input_steps.is_empty());
        assert_eq!(loaded.caption_position, "Do not add to tags");
        // Chains saved before the picker existed round-trip with the new key
        // and keep their steps' picks.
        let picked: CaptionSettings = toml::from_str("input_steps = [1, 3]\n").unwrap();
        assert_eq!(picked.input_steps, vec![1, 3]);
        let text = toml::to_string(&picked).unwrap();
        let back: CaptionSettings = toml::from_str(&text).unwrap();
        assert_eq!(back.input_steps, vec![1, 3]);
    }

    #[test]
    fn old_caption_settings_load_validate_captions_default() {
        let old = "backend = \"remote\"\nstrip_preamble = false\n";
        let loaded: CaptionSettings = toml::from_str(old).unwrap();
        assert!(loaded.validate_captions);
        assert!(!loaded.strip_preamble);
    }

    #[test]
    fn backup_before_caption_run_defaults_to_true_when_key_missing() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(&path, "font_size = 20\n").unwrap();
        let loaded = Settings::load(&path).unwrap();
        assert!(loaded.backup_before_caption_run);
    }

    #[test]
    fn backup_before_caption_run_keeps_explicit_false() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(&path, "backup_before_caption_run = false\n").unwrap();
        let loaded = Settings::load(&path).unwrap();
        assert!(!loaded.backup_before_caption_run);
    }

    #[test]
    fn backup_before_caption_run_round_trips_true() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        let settings = Settings {
            backup_before_caption_run: true,
            ..Settings::default()
        };
        settings.save(&path).unwrap();
        let loaded = Settings::load(&path).unwrap();
        assert!(loaded.backup_before_caption_run);
    }

    #[test]
    fn partial_file_fills_defaults() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(&path, "font_size = 20\n").unwrap();
        let loaded = Settings::load(&path).unwrap();
        assert_eq!(loaded.font_size, 20);
        assert_eq!(loaded.tag_separator, ",");
        assert!(loaded.show_alert_when_captioning_finished);
        assert!(!loaded.high_contrast);
    }

    #[test]
    fn model_chains_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        let mut settings = Settings::default();
        settings.model_chains.insert(
            "wd then qwen".to_string(),
            vec![CaptionSettings::default(), CaptionSettings::default()],
        );
        settings.save(&path).unwrap();
        let loaded = Settings::load(&path).unwrap();
        assert_eq!(loaded, settings);
        assert_eq!(loaded.model_chains["wd then qwen"].len(), 2);
    }

    #[test]
    fn save_leaves_no_tmp_file_behind() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        Settings::default().save(&path).unwrap();
        assert!(path.exists());
        assert!(!dir.path().join("config.toml.tmp").exists());
        let names: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        assert_eq!(names.len(), 1);
    }

    #[test]
    fn corrupt_file_is_backed_up_and_defaults_used() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(&path, "this is = not [valid").unwrap();
        let (loaded, warning) = Settings::load_or_backup(&path);
        assert_eq!(loaded, Settings::default());
        let warning = warning.expect("a warning for a corrupt file");
        assert!(warning.contains("config.toml.bad-"));
        assert!(!path.exists());
        let backups: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|name| name.starts_with("config.toml.bad-"))
            .collect();
        assert_eq!(backups.len(), 1);
    }

    #[test]
    fn valid_file_loads_without_warning() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        let settings = Settings {
            font_size: 22,
            ..Settings::default()
        };
        settings.save(&path).unwrap();
        let (loaded, warning) = Settings::load_or_backup(&path);
        assert_eq!(loaded, settings);
        assert!(warning.is_none());
        assert!(path.exists());
    }

    #[test]
    fn missing_file_yields_defaults_without_warning() {
        let dir = tempfile::tempdir().unwrap();
        let (loaded, warning) = Settings::load_or_backup(&dir.path().join("config.toml"));
        assert_eq!(loaded, Settings::default());
        assert!(warning.is_none());
    }

    #[test]
    fn missing_file_yields_defaults() {
        let dir = tempfile::tempdir().unwrap();
        let loaded = Settings::load(&dir.path().join("nope.toml")).unwrap();
        assert_eq!(loaded, Settings::default());
    }

    #[test]
    fn newline_separator_has_no_space() {
        let settings = Settings {
            tag_separator: String::from("\\n"),
            ..Default::default()
        };
        assert_eq!(settings.effective_tag_separator(), "\n");
        assert_eq!(Settings::default().effective_tag_separator(), ", ");
    }

    #[test]
    fn window_and_view_state_round_trip_and_old_files_default() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        // A settings file from before these fields existed still loads.
        std::fs::write(&path, "tag_separator = \", \"\n").unwrap();
        let loaded = Settings::load(&path).unwrap();
        assert!(loaded.show_tags && loaded.show_dataset && loaded.window_size.is_none());
        let settings = Settings {
            window_size: Some([1200.0, 800.0]),
            show_presets: false,
            ..Settings::default()
        };
        settings.save(&path).unwrap();
        let again = Settings::load(&path).unwrap();
        assert_eq!(again.window_size, Some([1200.0, 800.0]));
        assert!(!again.show_presets && again.show_captioner);
    }

    #[test]
    fn resolved_scale_mode_defaults_by_percent() {
        let unset_100 = Settings::default();
        assert_eq!(unset_100.resolved_scale_mode(), "auto");
        let unset_150 = Settings {
            ui_scale_percent: 150,
            ..Settings::default()
        };
        assert_eq!(unset_150.resolved_scale_mode(), "manual");
    }

    #[test]
    fn resolved_scale_mode_explicit_values_win() {
        let manual_100 = Settings {
            ui_scale_mode: "manual".to_owned(),
            ..Settings::default()
        };
        assert_eq!(manual_100.resolved_scale_mode(), "manual");
        let auto_150 = Settings {
            ui_scale_mode: "auto".to_owned(),
            ui_scale_percent: 150,
            ..Settings::default()
        };
        assert_eq!(auto_150.resolved_scale_mode(), "auto");
    }

    #[test]
    fn old_toml_without_scale_mode_loads() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(&path, "ui_scale_percent = 125\n").unwrap();
        let loaded = Settings::load(&path).unwrap();
        assert_eq!(loaded.ui_scale_mode, "");
        assert_eq!(loaded.resolved_scale_mode(), "manual");
    }
}
