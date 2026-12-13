//! The main application state and panel layout, porting the Python app's
//! dock layout: image list (left), image viewer (center), tag editor
//! (right), Auto-Captioner settings (right, below).

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;

use egui::{ColorImage, Key, TextureHandle, TextureOptions};
use tg_caption::client::{caption_image, EndpointConfig, GenerationParams};
use tg_caption::hf;
use tg_caption::local::{self, LocalModelConfig, LocalProgress};
use tg_caption::wd_tagger::{WdTagger, WdTaggerError, WdTaggerSettings};
use tg_core::filter::Filter;
use tg_core::image_entry::ImageEntry;
use tg_core::settings::Settings;
use tg_core::sidecar;
use tg_core::tags::{add_caption_to_tags, CaptionPosition};

/// A captioning result arriving from a worker thread.
pub struct CaptionResult {
    pub index: usize,
    pub caption: Option<String>,
    pub error: Option<String>,
    pub elapsed_seconds: f64,
}

/// A thumbnail decoded on a worker thread.
struct LoadedThumbnail {
    index: usize,
    image: ColorImage,
}

/// A full-size image decoded on a worker thread.
struct LoadedViewerImage {
    index: usize,
    image: ColorImage,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptionBackend {
    RemoteApi,
    LocalGguf,
    WdTagger,
}

impl CaptionBackend {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::RemoteApi => "Remote API (vLLM / SGLang)",
            Self::LocalGguf => "Local GGUF model",
            Self::WdTagger => "WD Tagger (ONNX)",
        }
    }
}

pub struct TagGuiApp {
    pub settings: Settings,
    pub images: Vec<ImageEntry>,
    pub folder: Option<PathBuf>,
    pub selected: Option<usize>,
    /// Extra multi-selection (Ctrl/Shift-click), always including
    /// `selected` when non-empty. Indices into `images`.
    pub multi_selected: std::collections::BTreeSet<usize>,
    /// Anchor for Shift-click range selection (position in `images`).
    pub select_anchor: Option<usize>,
    /// Image list shown as a thumbnail grid instead of a single column.
    pub grid_view: bool,
    pub settings_open: bool,
    pub vllm: crate::vllm_server::VllmServer,
    /// Prompt template picker selections (model, purpose, captioner).
    pub template_pick: (usize, usize, usize),
    pub ai_compare: crate::ai_compare_dialog::AiCompareState,
    pub chains: crate::chains::ChainState,
    pub chain_save_prompt: bool,
    /// When set, captioning runs over exactly these images (model chains).
    pub caption_targets_override: Option<Vec<usize>>,
    /// Lazily-built CLIP tokenizer for the editor's token counter.
    pub token_counter: Option<tg_core::filter::TokenCounter>,
    pub tag_list: crate::tag_list::TagListState,
    /// `(font_size, ui_scale_percent)` last applied to the egui context.
    pub applied_appearance: Option<(u32, u32)>,
    /// Filter text as typed; `filter_parsed` is the parsed result.
    pub filter_text: String,
    pub filter_parsed: Option<Filter>,
    /// Tag text of the selected image as shown in the editor.
    pub tag_edit_text: String,
    /// Indices (into `images`) that pass the filter, in display order.
    pub visible_indices: Vec<usize>,
    /// Undo/redo stacks of full tag states (like the Python app's
    /// `undo_stack`/`redo_stack`).
    pub undo_stack: VecDeque<Vec<Vec<String>>>,
    pub redo_stack: Vec<Vec<Vec<String>>>,
    // Texture caches, keyed by image index.
    pub thumbnails: std::collections::HashMap<usize, TextureHandle>,
    pub viewer_image: Option<(usize, TextureHandle)>,
    // Background loading channels.
    thumbnail_sender: Option<mpsc::Sender<LoadedThumbnail>>,
    viewer_sender: Option<mpsc::Sender<LoadedViewerImage>>,
    pending_thumbnails: mpsc::Receiver<LoadedThumbnail>,
    pending_viewer: mpsc::Receiver<LoadedViewerImage>,
    viewer_requests: Arc<Mutex<VecDeque<(usize, PathBuf)>>>,
    thumbnail_requests: Arc<Mutex<VecDeque<(usize, PathBuf)>>>,
    // Viewer transform.
    pub zoom: f32,
    pub pan: egui::Vec2,
    // Captioning run state.
    pub backend: CaptionBackend,
    pub api_base_url: String,
    pub api_key: String,
    pub api_model_name: String,
    pub caption_prompt: String,
    pub batch_size: usize,
    pub max_tokens: u32,
    pub do_sample: bool,
    pub temperature: f64,
    pub test_run_count: usize,
    /// Skip images that already have tags (crash-resume in one click).
    pub skip_already_captioned: bool,
    pub caption_position: CaptionPosition,
    caption_results: mpsc::Receiver<CaptionResult>,
    caption_result_sender: Option<mpsc::Sender<CaptionResult>>,
    pub caption_cancel: Arc<AtomicBool>,
    pub caption_total: Arc<AtomicUsize>,
    pub caption_running: bool,
    pub caption_started_at: Option<std::time::Instant>,
    pub caption_failures: Vec<(String, String)>,
    pub caption_done_count: usize,
    pub caption_target_count: usize,
    pub log: VecDeque<String>,
    // Local GGUF settings.
    pub local_model_path: String,
    pub local_mmproj_path: String,
    pub local_gpu_layers: i32,
    /// GPUs found at startup (name + VRAM where reported).
    pub gpus: Vec<tg_caption::gpu::GpuInfo>,
    // WD tagger settings.
    pub wd_model_path: String,
    pub wd_min_probability: f32,
    pub wd_max_tags: usize,
    pub wd_tags_to_exclude: String,
    // Model manager downloads.
    pub download_repo: String,
    pub download_files: String,
    pub download_active: bool,
    pub download_progress: Vec<String>,
    /// File list fetched from the Hub for the current repo (the
    /// auto-install suggestions).
    pub download_repo_files: Vec<String>,
    pub download_fetching: bool,
    pub extras: crate::extras::ExtrasState,
    /// Tag presets dock state (new/edit/delete dialogs).
    pub presets: crate::presets::PresetsState,
    /// Name of the currently loaded captioning profile ("" = none).
    pub active_profile: String,
    pub profile_name_input: String,
    pub profile_save_prompt_open: bool,
    /// Two-step overwrite confirmation for profile saving.
    pub profile_overwrite_ok: bool,
    pub profile_delete_confirm: bool,
    /// Compare Prompts dialog state.
    pub compare: crate::compare::CompareState,
    /// Convert Images dialog state.
    pub convert: crate::convert::ConvertState,
}

impl TagGuiApp {
    pub fn new(settings: Settings) -> Self {
        let (thumbnail_tx, thumbnail_rx) = mpsc::channel();
        let (viewer_tx, viewer_rx) = mpsc::channel();
        let (_caption_tx, caption_rx) = mpsc::channel();
        let mut app = Self {
            settings,
            images: Vec::new(),
            folder: None,
            selected: None,
            multi_selected: Default::default(),
            select_anchor: None,
            grid_view: false,
            settings_open: false,
            vllm: Default::default(),
            template_pick: (0, 0, 0),
            ai_compare: Default::default(),
            chains: Default::default(),
            chain_save_prompt: false,
            caption_targets_override: None,
            token_counter: None,
            tag_list: Default::default(),
            applied_appearance: None,
            filter_text: String::new(),
            filter_parsed: None,
            tag_edit_text: String::new(),
            visible_indices: Vec::new(),
            undo_stack: VecDeque::new(),
            redo_stack: Vec::new(),
            thumbnails: std::collections::HashMap::new(),
            viewer_image: None,
            thumbnail_sender: Some(thumbnail_tx),
            viewer_sender: Some(viewer_tx),
            pending_thumbnails: thumbnail_rx,
            pending_viewer: viewer_rx,
            viewer_requests: Arc::new(Mutex::new(VecDeque::new())),
            thumbnail_requests: Arc::new(Mutex::new(VecDeque::new())),
            zoom: 1.0,
            pan: egui::Vec2::ZERO,
            backend: CaptionBackend::RemoteApi,
            api_base_url: String::from("http://127.0.0.1:8000/v1"),
            api_key: String::new(),
            api_model_name: String::new(),
            caption_prompt: String::from("Describe this image in detail."),
            batch_size: 4,
            max_tokens: 300,
            do_sample: false,
            temperature: 0.7,
            test_run_count: 0,
            skip_already_captioned: false,
            caption_position: CaptionPosition::AfterLastTag,
            caption_results: caption_rx,
            caption_result_sender: None,
            caption_cancel: Arc::new(AtomicBool::new(false)),
            caption_total: Arc::new(AtomicUsize::new(0)),
            caption_running: false,
            caption_started_at: None,
            caption_failures: Vec::new(),
            caption_done_count: 0,
            caption_target_count: 0,
            log: VecDeque::new(),
            local_model_path: String::new(),
            local_mmproj_path: String::new(),
            local_gpu_layers: 0,
            gpus: Vec::new(),
            wd_model_path: String::new(),
            wd_min_probability: 0.35,
            wd_max_tags: 30,
            wd_tags_to_exclude: String::new(),
            download_repo: String::new(),
            download_files: String::new(),
            download_active: false,
            download_progress: Vec::new(),
            download_repo_files: Vec::new(),
            download_fetching: false,
            extras: crate::extras::ExtrasState::default(),
            presets: crate::presets::PresetsState::default(),
            active_profile: String::new(),
            profile_name_input: String::new(),
            profile_save_prompt_open: false,
            profile_overwrite_ok: false,
            profile_delete_confirm: false,
            convert: crate::convert::ConvertState::default(),
            compare: crate::compare::CompareState::default(),
        };
        app.setup_gpu();
        app
    }

    /// Detect GPUs once at startup and auto-configure local-model
    /// settings: with a CUDA build and an NVIDIA GPU present, offload
    /// everything; otherwise warn about mismatches.
    pub fn setup_gpu(&mut self) {
        self.gpus = tg_caption::gpu::detect_gpus();
        let build_backend = tg_caption::gpu::gpu_backend();
        let has_nvidia = self.gpus.iter().any(|gpu| gpu.is_nvidia);
        if has_nvidia && build_backend == "cuda" {
            self.local_gpu_layers = 999;
            let names = self
                .gpus
                .iter()
                .filter(|gpu| gpu.is_nvidia)
                .map(|gpu| gpu.name.clone())
                .collect::<Vec<_>>()
                .join(", ");
            self.log(format!(
                "GPU detected ({names}): local GGUF models will offload \
                 all layers to it. Build: CUDA."
            ));
        } else if has_nvidia {
            self.log(format!(
                "NVIDIA GPU detected, but this build is CPU-only (build \
                 backend: {build_backend}). Re-run install.bat to build \
                 with CUDA for fast local captioning."
            ));
        } else if !self.gpus.is_empty() {
            if build_backend == "vulkan" {
                self.local_gpu_layers = 999;
                self.log(
                    "GPU detected: local GGUF models will use Vulkan. \
                     Build: vulkan."
                        .to_string(),
                );
            } else {
                let name = &self.gpus[0].name;
                self.log(format!(
                    "Display adapter detected ({name}) - no NVIDIA CUDA \
                     path. Local GGUF models will run on CPU; a Vulkan \
                     build could use this GPU."
                ));
            }
        } else {
            self.log(format!(
                "No GPU detected - local GGUF models will run on CPU \
                 (slow for vision models). The remote API backend is \
                 unaffected. Build backend: {build_backend}."
            ));
        }
    }

    /// Refresh the tag editor text from the selected image (after batch
    /// operations changed tags behind the editor).
    pub fn sync_tag_edit(&mut self) {
        if let Some(selected) = self.selected {
            self.tag_edit_text = self.images[selected]
                .tags
                .join(&self.settings.effective_tag_separator());
        }
    }

    pub fn log(&mut self, message: impl Into<String>) {
        self.log.push_back(message.into());
        while self.log.len() > 500 {
            self.log.pop_front();
        }
    }

    /// Load a folder's images and sidecars (`ImageListModel.load_directory`).
    pub fn open_folder(&mut self, folder: PathBuf) {
        match tg_core::scan_directory(
            &folder,
            &self.settings.image_list_file_formats,
            &self.settings.effective_tag_separator(),
        ) {
            Ok(images) => {
                let count = images.len();
                self.images = images;
                self.folder = Some(folder.clone());
                self.thumbnails.clear();
                self.viewer_image = None;
                self.selected = None;
                self.multi_selected.clear();
                self.select_anchor = None;
                self.undo_stack.clear();
                self.redo_stack.clear();
                self.apply_filter();
                self.log(format!("Opened {} images in {}", count, folder.display()));
                // Queue thumbnails for decoding, oldest selections first.
                let requests: Vec<(usize, PathBuf)> = (0..self.images.len())
                    .map(|index| (index, self.images[index].path.clone()))
                    .collect();
                *self.thumbnail_requests.lock().unwrap() = requests.into_iter().collect();
            }
            Err(error) => self.log(format!("Failed to open folder: {error}")),
        }
    }

    /// Rescan the current folder after a Convert Images run so the new
    /// files appear (and deleted originals disappear), preserving unsaved
    /// edits by flushing them to their sidecars first.
    pub fn refresh_folder_images_after_convert(&mut self) {
        let Some(folder) = self.folder.clone() else {
            return;
        };
        for image in &self.images {
            let _ = tg_core::sidecar::write_tags(
                &image.path,
                &image.tags,
                &self.settings.effective_tag_separator(),
            );
        }
        match tg_core::scan_directory(
            &folder,
            &self.settings.image_list_file_formats,
            &self.settings.effective_tag_separator(),
        ) {
            Ok(images) => {
                let count = images.len();
                self.images = images;
                self.thumbnails.clear();
                self.viewer_image = None;
                self.selected = None;
                self.multi_selected.clear();
                self.select_anchor = None;
                self.apply_filter();
                self.log(format!(
                    "Converted: reloaded {count} images from {}",
                    folder.display()
                ));
                let requests: Vec<(usize, PathBuf)> = (0..self.images.len())
                    .map(|index| (index, self.images[index].path.clone()))
                    .collect();
                *self.thumbnail_requests.lock().unwrap() = requests.into_iter().collect();
            }
            Err(error) => self.log(format!("Failed to reload folder: {error}")),
        }
    }

    /// Recompute `visible_indices` from the filter text.
    pub fn apply_filter(&mut self) {
        self.filter_parsed = Filter::parse(&self.filter_text);
        let separator = self.settings.effective_tag_separator();
        self.visible_indices = (0..self.images.len())
            .filter(|&index| match &self.filter_parsed {
                Some(filter) => {
                    let image = &self.images[index];
                    let input = tg_core::filter::FilterInput {
                        path: &image.path,
                        dimensions: image.dimensions,
                        file_size: image.file_size,
                        tags: &image.tags,
                        tag_separator: &separator,
                        token_counter: None,
                    };
                    filter.matches(&input)
                }
                None => true,
            })
            .collect();
        // Keep the selection valid.
        if let Some(selected) = self.selected {
            if !self.visible_indices.contains(&selected) {
                let nearest = self
                    .visible_indices
                    .iter()
                    .copied()
                    .min_by_key(|&index| index.abs_diff(selected));
                self.selected = nearest;
            }
        } else if let Some(&first) = self.visible_indices.first() {
            self.selected = Some(first);
        }
        let visible: std::collections::HashSet<usize> =
            self.visible_indices.iter().copied().collect();
        self.multi_selected.retain(|index| visible.contains(index));
        if self.multi_selected.len() < 2 {
            self.multi_selected.clear();
        } else if let Some(selected) = self.selected {
            self.multi_selected.insert(selected);
        }
    }

    /// Images the batch actions (presets, compare) apply to: the
    /// multi-selection if there is one, else the single selection.
    pub fn selection_targets(&self) -> Vec<usize> {
        if self.multi_selected.len() > 1 {
            self.multi_selected.iter().copied().collect()
        } else {
            self.selected.into_iter().collect()
        }
    }

    /// Click handling shared by the list and grid views: plain click
    /// selects one, Ctrl toggles, Shift selects the range from the anchor
    /// (over the filtered display order).
    pub fn click_image(&mut self, index: usize, ctrl: bool, shift: bool) {
        if shift {
            let anchor = self.select_anchor.or(self.selected).unwrap_or(index);
            let pos = |i: usize| self.visible_indices.iter().position(|&v| v == i);
            if let (Some(a), Some(b)) = (pos(anchor), pos(index)) {
                let (lo, hi) = (a.min(b), a.max(b));
                self.multi_selected = self.visible_indices[lo..=hi].iter().copied().collect();
            }
            self.select(index);
            if self.multi_selected.len() < 2 {
                self.multi_selected.clear();
            }
        } else if ctrl {
            let mut set = self.multi_selected.clone();
            if set.is_empty() {
                set.extend(self.selected);
            }
            if !set.remove(&index) {
                set.insert(index);
                self.select_anchor = Some(index);
                self.select(index);
            } else if self.selected == Some(index) {
                if let Some(&other) = set.iter().next() {
                    self.select(other);
                }
            }
            self.multi_selected = if set.len() > 1 {
                set
            } else {
                Default::default()
            };
        } else {
            self.multi_selected.clear();
            self.select_anchor = Some(index);
            self.select(index);
        }
    }

    pub fn select(&mut self, index: usize) {
        if self.selected == Some(index) {
            return;
        }
        // Save any pending edit for the outgoing selection first.
        self.commit_tag_edit();
        self.selected = Some(index);
        self.tag_list.selected_rows.clear();
        self.tag_edit_text = self.images[index]
            .tags
            .join(&self.settings.effective_tag_separator());
        self.viewer_image = None;
        self.zoom = 1.0;
        self.pan = egui::Vec2::ZERO;
        self.viewer_requests
            .lock()
            .unwrap()
            .push_back((index, self.images[index].path.clone()));
    }

    /// Move the selection within the filtered list (keyboard navigation).
    pub fn move_selection(&mut self, offset: isize) {
        let Some(selected) = self.selected else {
            return;
        };
        let position = self
            .visible_indices
            .iter()
            .position(|&index| index == selected);
        let Some(position) = position else {
            return;
        };
        let new_position =
            (position as isize + offset).clamp(0, self.visible_indices.len() as isize - 1) as usize;
        if let Some(&new_index) = self.visible_indices.get(new_position) {
            self.select(new_index);
        }
    }

    /// Push the current tag state onto the undo stack.
    pub fn push_undo(&mut self) {
        let state: Vec<Vec<String>> = self.images.iter().map(|image| image.tags.clone()).collect();
        self.undo_stack.push_back(state);
        if self.undo_stack.len() > 50 {
            self.undo_stack.pop_front();
        }
        self.redo_stack.clear();
    }

    pub fn undo(&mut self) {
        let Some(state) = self.undo_stack.pop_back() else {
            return;
        };
        let current: Vec<Vec<String>> =
            self.images.iter().map(|image| image.tags.clone()).collect();
        self.redo_stack.push(current);
        self.restore_tags(state);
    }

    pub fn redo(&mut self) {
        let Some(state) = self.redo_stack.pop() else {
            return;
        };
        let current: Vec<Vec<String>> =
            self.images.iter().map(|image| image.tags.clone()).collect();
        self.undo_stack.push_back(current);
        self.restore_tags(state);
    }

    fn restore_tags(&mut self, state: Vec<Vec<String>>) {
        for (image, tags) in self.images.iter_mut().zip(state) {
            if image.tags != tags {
                let separator = self.settings.effective_tag_separator();
                let _ = sidecar::write_tags(&image.path, &tags, &separator);
                image.tags = tags;
            }
        }
        if let Some(selected) = self.selected {
            self.tag_edit_text = self.images[selected]
                .tags
                .join(&self.settings.effective_tag_separator());
        }
        self.apply_filter();
    }

    /// Parse the tag editor's text and persist it (called on image switch
    /// and on every edit, like the Python app writes on change).
    pub fn commit_tag_edit(&mut self) {
        let Some(selected) = self.selected else {
            return;
        };
        let separator = self.settings.effective_tag_separator();
        let tags = sidecar::parse_tags(&self.tag_edit_text, &separator);
        if tags == self.images[selected].tags {
            return;
        }
        match sidecar::write_tags(&self.images[selected].path, &tags, &separator) {
            Ok(()) => {
                self.images[selected].tags = tags;
                self.apply_filter();
            }
            Err(error) => self.log(format!("Failed to save tags: {error}")),
        }
    }

    /// Apply a generated caption to the selected image
    /// (`add_caption_to_tags` semantics) and persist.
    pub fn apply_caption(&mut self, index: usize, caption: &str) {
        let separator = self.settings.effective_tag_separator();
        self.push_undo();
        let tags = add_caption_to_tags(
            &self.images[index].tags,
            caption,
            self.caption_position,
            &separator,
        );
        match sidecar::write_tags(&self.images[index].path, &tags, &separator) {
            Ok(()) => {
                self.images[index].tags = tags;
                if self.selected == Some(index) {
                    self.tag_edit_text = self.images[index].tags.join(&separator);
                }
                self.apply_filter();
            }
            Err(error) => self.log(format!("Failed to save tags: {error}")),
        }
    }

    /// Fetch the Hub file list for the repo and pre-fill the files
    /// field with everything the local engine can use (GGUF shards,
    /// mmproj projectors, ONNX models, tag CSVs) - the auto-install
    /// path: one click per repo instead of hunting filenames.
    pub fn fetch_repo_files(&mut self) {
        if self.download_fetching {
            return;
        }
        let repo = self.download_repo.trim().to_owned();
        if repo.is_empty() {
            self.log("Enter a repository id first.");
            return;
        }
        self.download_fetching = true;
        self.download_repo_files.clear();
        let sender = repo_files_sender();
        thread::spawn(move || {
            if let Ok(files) = hf::list_files(&repo, None) {
                let _ = sender.send((repo, files));
            }
        });
    }

    pub fn poll_repo_files(&mut self) {
        for (repo, files) in take_repo_files() {
            self.download_fetching = false;
            self.download_repo_files = files.clone();
            // Auto-pick: GGUF files (model shards + projectors), ONNX
            // models, and the WD tag CSV.
            let wanted: Vec<String> = files
                .into_iter()
                .filter(|file| {
                    let lower = file.to_lowercase();
                    lower.ends_with(".gguf")
                        || lower.ends_with(".onnx")
                        || lower.ends_with("selected_tags.csv")
                })
                .collect();
            self.log(format!(
                "{repo}: {} downloadable model files found",
                wanted.len()
            ));
            if !wanted.is_empty() {
                self.download_files = wanted.join(", ");
            }
        }
    }

    /// Launch a background download of the Model Manager's repo/files.
    /// The worker locks the shared slot only briefly per progress update;
    /// the UI copies the slot every frame in `poll_background`.
    pub fn start_download(&mut self) {
        if self.download_active {
            return;
        }
        let repo = self.download_repo.trim().to_owned();
        let files: Vec<String> = self
            .download_files
            .split(',')
            .map(|file| file.trim().to_owned())
            .filter(|file| !file.is_empty())
            .collect();
        if repo.is_empty() || files.is_empty() {
            self.log("Enter a repository id and at least one file name.");
            return;
        }
        let models_dir = dirs::config_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("taggui-rs")
            .join("models");
        self.download_active = true;
        self.download_progress.clear();
        let slot = download_progress_slot();
        let slot_for_worker = Arc::clone(&slot);
        let done = Arc::new(AtomicBool::new(false));
        download_done_flags()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(Arc::clone(&done));
        thread::spawn(move || {
            let slot = slot_for_worker;
            for file in &files {
                {
                    let mut slot_lock =
                        slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                    slot_lock.push(format!("{file}: downloading..."));
                }
                let file_name = file.clone();
                let result = hf::download_file(
                    &repo,
                    file,
                    None,
                    &models_dir,
                    &mut |done_bytes, total| {
                        let mut slot_lock =
                            slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                        if let Some(line) = slot_lock.last_mut() {
                            if total > 0 {
                                *line = format!(
                                    "{file_name}: {done_bytes} / {total}                                      bytes");
                            } else {
                                *line = format!("{file_name}: {done_bytes} bytes");
                            }
                        }
                    },
                );
                let mut slot_lock = slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                match result {
                    Ok(path) => {
                        if let Some(line) = slot_lock.last_mut() {
                            *line = format!("{file}: saved to {}", path.display());
                        }
                    }
                    Err(error) => {
                        if let Some(line) = slot_lock.last_mut() {
                            *line = format!("{file}: FAILED - {error}");
                        }
                    }
                }
            }
            done.store(true, Ordering::Relaxed);
        });
        self.download_progress = slot
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
    }

    /// Images a captioning run covers: the multi-selection if there is
    /// one, otherwise the visible (filtered) images; optionally without
    /// those that already have tags.
    /// Per-image prompts with `{tags}`/`{name}`/`{folder}` substituted.
    pub fn image_prompts(
        &self,
        indices: &[usize],
        template: &str,
    ) -> Arc<std::collections::HashMap<usize, String>> {
        Arc::new(
            indices
                .iter()
                .map(|&index| {
                    let image = &self.images[index];
                    let prompt = tg_core::prompt_vars::replace_template_variables(
                        template,
                        &image.tags,
                        &image.path,
                    );
                    (index, prompt)
                })
                .collect(),
        )
    }

    pub fn caption_targets(&self) -> Vec<usize> {
        if let Some(targets) = &self.caption_targets_override {
            return targets.clone();
        }
        let base: Vec<usize> = if self.multi_selected.len() > 1 {
            self.visible_indices
                .iter()
                .copied()
                .filter(|index| self.multi_selected.contains(index))
                .collect()
        } else {
            self.visible_indices.clone()
        };
        if self.skip_already_captioned {
            base.into_iter()
                .filter(|&index| self.images[index].tags.is_empty())
                .collect()
        } else {
            base
        }
    }

    /// Start a captioning run with the selected backend over the visible
    /// images.
    pub fn start_captioning(&mut self) {
        if self.caption_running {
            return;
        }
        match self.backend {
            CaptionBackend::RemoteApi => self.start_remote_captioning(),
            CaptionBackend::LocalGguf => self.start_local_captioning(),
            CaptionBackend::WdTagger => self.start_wd_captioning(),
        }
    }

    /// Start a WD tagger run (local ONNX, sequential).
    fn start_wd_captioning(&mut self) {
        let model_path = self.wd_model_path.trim().to_owned();
        if model_path.is_empty() || !Path::new(&model_path).is_file() {
            self.log("Set a valid WD tagger model.onnx path first                 (download one from the Model Manager).");
            return;
        }
        let settings = WdTaggerSettings {
            min_probability: self.wd_min_probability,
            max_tags: self.wd_max_tags,
            tags_to_exclude: self
                .wd_tags_to_exclude
                .split(',')
                .map(|tag| tag.trim().replace('_', " "))
                .filter(|tag| !tag.is_empty())
                .collect(),
        };
        let separator = self.settings.effective_tag_separator();
        let targets: Vec<(usize, PathBuf)> = self
            .caption_targets()
            .into_iter()
            .map(|index| (index, self.images[index].path.clone()))
            .collect();
        self.caption_cancel = Arc::new(AtomicBool::new(false));
        self.caption_running = true;
        self.caption_started_at = Some(std::time::Instant::now());
        self.caption_failures.clear();
        self.caption_done_count = 0;
        self.caption_target_count = targets.len();
        let cancel = self.caption_cancel.clone();
        let caption_sender = self.caption_result_sender.clone();
        let position = self.caption_position;
        thread::spawn(move || {
            let mut tagger = match WdTagger::load(Path::new(&model_path)) {
                Ok(tagger) => tagger,
                Err(error) => {
                    if let Some(sender) = caption_sender {
                        let _ = sender.send(CaptionResult {
                            index: 0,
                            caption: None,
                            error: Some(error.to_string()),
                            elapsed_seconds: 0.0,
                        });
                    }
                    return;
                }
            };
            for (index, path) in targets {
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                let started = std::time::Instant::now();
                let (caption, error) = match tagger.generate_tags(&path, &settings) {
                    Ok(tags) => {
                        let caption = tags
                            .iter()
                            .map(|(tag, _)| tag.as_str())
                            .collect::<Vec<&str>>()
                            .join(&separator);
                        (Some(caption), None)
                    }
                    Err(error @ WdTaggerError::Image { .. }) => (None, Some(error.to_string())),
                    Err(error) => (None, Some(error.to_string())),
                };
                let _ = position;
                if let Some(sender) = &caption_sender {
                    let _ = sender.send(CaptionResult {
                        index,
                        caption,
                        error,
                        elapsed_seconds: started.elapsed().as_secs_f64(),
                    });
                }
            }
        });
    }

    /// Start a local GGUF captioning run (sequential on one thread).
    fn start_local_captioning(&mut self) {
        let model_path = self.local_model_path.trim().to_owned();
        if model_path.is_empty() || !Path::new(&model_path).is_file() {
            self.log("Set a valid GGUF model path first (download one via                 the Model Manager).");
            return;
        }
        let mmproj = self.local_mmproj_path.trim().to_owned();
        let config = LocalModelConfig {
            model_path: PathBuf::from(&model_path),
            mmproj_path: if mmproj.is_empty() {
                None
            } else {
                Some(PathBuf::from(mmproj))
            },
            n_gpu_layers: self.local_gpu_layers,
            n_ctx: 4096,
            n_threads: 0,
        };
        let params = self.generation_params();
        let target_indices = self.caption_targets();
        let prompts = self.image_prompts(&target_indices, &self.caption_prompt);
        let targets: Vec<(usize, PathBuf)> = target_indices
            .into_iter()
            .map(|index| (index, self.images[index].path.clone()))
            .collect();
        self.caption_cancel = Arc::new(AtomicBool::new(false));
        self.caption_running = true;
        self.caption_started_at = Some(std::time::Instant::now());
        self.caption_failures.clear();
        self.caption_done_count = 0;
        self.caption_target_count = targets.len();
        let cancel = self.caption_cancel.clone();
        let caption_sender = self.caption_result_sender.clone();
        thread::spawn(move || {
            local::run_local_captioning(
                targets,
                &config,
                &|index| prompts.get(&index).cloned().unwrap_or_default(),
                &params,
                &cancel,
                |progress: LocalProgress| {
                    if let Some(sender) = &caption_sender {
                        let _ = sender.send(CaptionResult {
                            index: progress.index,
                            caption: progress.caption,
                            error: progress.error,
                            elapsed_seconds: progress.elapsed_seconds,
                        });
                    }
                },
            );
        });
    }

    pub fn generation_params(&self) -> GenerationParams {
        GenerationParams {
            max_tokens: self.max_tokens,
            do_sample: self.do_sample,
            temperature: self.temperature,
            top_k: self.settings.top_k,
            top_p: self.settings.top_p,
            repetition_penalty: self.settings.repetition_penalty,
        }
    }

    /// Start a remote endpoint run (concurrent requests).
    fn start_remote_captioning(&mut self) {
        let config = EndpointConfig {
            base_url: self.api_base_url.clone(),
            api_key: Some(self.api_key.clone()),
            model_name: Some(self.api_model_name.clone()),
        };
        // Fail fast like the Python app: resolve the server-side model
        // name before spawning anything.
        let model = match config.resolve_model_name() {
            Ok(model) => model,
            Err(error) => {
                self.log(format!("Cannot start captioning: {error}"));
                return;
            }
        };
        self.log(format!(
            "Captioning with {model} on {} images",
            self.caption_targets().len()
        ));
        let (sender, _receiver) = mpsc::channel();
        // Keep a clone alive in the app (dropped when the run ends); the
        // workers get their own clones.
        self.caption_result_sender = Some(sender.clone());
        self.caption_cancel = Arc::new(AtomicBool::new(false));
        self.caption_total = Arc::new(AtomicUsize::new(0));
        self.caption_running = true;
        self.caption_started_at = Some(std::time::Instant::now());
        self.caption_failures.clear();
        self.caption_done_count = 0;
        let mut targets = self.caption_targets();
        if self.test_run_count > 0 {
            targets.truncate(self.test_run_count);
            self.log(format!(
                "Test run: captioning the first {} images",
                targets.len()
            ));
        }
        self.caption_target_count = targets.len();
        let prompts = self.image_prompts(&targets, &self.caption_prompt);
        let items: Vec<(usize, PathBuf)> = targets
            .into_iter()
            .map(|index| (index, self.images[index].path.clone()))
            .collect();
        let queue = Arc::new(Mutex::new(VecDeque::from(items)));
        let params = Arc::new(GenerationParams {
            max_tokens: self.max_tokens,
            do_sample: self.do_sample,
            temperature: self.temperature,
            top_k: self.settings.top_k,
            top_p: self.settings.top_p,
            repetition_penalty: self.settings.repetition_penalty,
        });
        let cancel = self.caption_cancel.clone();
        let total = self.caption_total.clone();
        let batch_size = self.batch_size.clamp(1, 64);
        for _ in 0..batch_size {
            let queue = queue.clone();
            let cancel = cancel.clone();
            let total = total.clone();
            let sender = sender.clone();
            let config = config.clone();
            let params = params.clone();
            let prompts = prompts.clone();
            thread::spawn(move || loop {
                if cancel.load(Ordering::Relaxed) {
                    return;
                }
                let Some((index, path)) = queue.lock().unwrap().pop_front() else {
                    return;
                };
                let started = std::time::Instant::now();
                let prompt = prompts.get(&index).cloned().unwrap_or_default();
                let result = caption_image(&config, &path, &prompt, &params);
                let _ = total.fetch_add(1, Ordering::Relaxed);
                let (caption, error) = match result {
                    Ok(caption) => (Some(caption), None),
                    Err(error) => (None, Some(error.to_string())),
                };
                let _ = sender.send(CaptionResult {
                    index,
                    caption,
                    error,
                    elapsed_seconds: started.elapsed().as_secs_f64(),
                });
            });
        }
    }

    pub fn stop_captioning(&mut self) {
        if self.caption_running {
            self.caption_cancel.store(true, Ordering::Relaxed);
            self.log("Canceling captioning...");
        }
    }

    /// Poll background channels once per frame.
    pub fn poll_background(&mut self, ctx: &egui::Context) {
        // Hub file-list lookups.
        self.poll_repo_files();
        // Model download progress.
        if self.download_active {
            self.download_progress = download_progress_slot()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone();
            let all_done = download_done_flags()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .iter()
                .all(|flag| flag.load(Ordering::Relaxed));
            if all_done {
                self.download_active = false;
            }
            ctx.request_repaint_after(std::time::Duration::from_millis(200));
        }
        // Thumbnails.
        while let Ok(loaded) = self.pending_thumbnails.try_recv() {
            let handle = ctx.load_texture(
                format!("thumb{}", loaded.index),
                loaded.image,
                TextureOptions::default(),
            );
            self.thumbnails.insert(loaded.index, handle);
        }
        // Full viewer image.
        while let Ok(loaded) = self.pending_viewer.try_recv() {
            let handle = ctx.load_texture(
                format!("view{}", loaded.index),
                loaded.image,
                TextureOptions::default(),
            );
            self.viewer_image = Some((loaded.index, handle));
        }
        // Caption results.
        let mut results = Vec::new();
        while let Ok(result) = self.caption_results.try_recv() {
            results.push(result);
        }
        for result in results {
            self.caption_done_count += 1;
            match (result.caption, result.error) {
                (Some(caption), _) => {
                    let name = self.images[result.index].path.display().to_string();
                    let elapsed = result.elapsed_seconds;
                    self.log(format!(
                        "{} ({elapsed:.1} s): {caption}",
                        self.images[result.index]
                            .path
                            .file_name()
                            .unwrap_or_default()
                            .to_string_lossy()
                    ));
                    self.apply_caption(result.index, &caption);
                    let _ = name;
                }
                (None, Some(error)) => {
                    self.caption_failures.push((
                        self.images[result.index]
                            .path
                            .file_name()
                            .unwrap_or_default()
                            .to_string_lossy()
                            .into_owned(),
                        error,
                    ));
                }
                (None, None) => {}
            }
        }
        if self.caption_running && self.caption_done_count >= self.caption_target_count {
            self.caption_running = false;
            let elapsed = self
                .caption_started_at
                .map(|started| started.elapsed().as_secs_f64())
                .unwrap_or(0.0);
            let per_image = if self.caption_done_count > 0 {
                elapsed / self.caption_done_count as f64
            } else {
                0.0
            };
            self.log(format!(
                "Finished captioning {} images in {elapsed:.1} s \
                ({per_image:.1} s/image); {} failed",
                self.caption_done_count,
                self.caption_failures.len()
            ));
        }
        // Kick background decode jobs.
        self.pump_decode_queues();
    }

    fn pump_decode_queues(&mut self) {
        let thumbnail_sender = self.thumbnail_sender.clone();
        let thumbnail_requests = self.thumbnail_requests.clone();
        thread::spawn(move || {
            while let Some((index, path)) = thumbnail_requests.lock().unwrap().pop_front() {
                if let Ok(image) = image::open(&path) {
                    // EXIF orientation (the Python app rotates per the tag).
                    let orientation = crate::extras::exif_orientation(&path);
                    let mut rgba = image.to_rgba8();
                    crate::extras::apply_orientation(&mut rgba, orientation);
                    let rgba = image::imageops::thumbnail(&rgba, 200, 200);
                    let color_image = ColorImage::from_rgba_unmultiplied(
                        [rgba.width() as usize, rgba.height() as usize],
                        rgba.as_raw(),
                    );
                    let Some(sender) = thumbnail_sender.as_ref() else {
                        return; // app closed
                    };
                    if sender
                        .send(LoadedThumbnail {
                            index,
                            image: color_image,
                        })
                        .is_err()
                    {
                        return; // app closed
                    }
                }
            }
        });
        let viewer_sender = self.viewer_sender.clone();
        let viewer_requests = self.viewer_requests.clone();
        thread::spawn(move || {
            while let Some((index, path)) = viewer_requests.lock().unwrap().pop_front() {
                if let Ok(image) = image::open(&path) {
                    let orientation = crate::extras::exif_orientation(&path);
                    let mut rgba = image.to_rgba8();
                    crate::extras::apply_orientation(&mut rgba, orientation);
                    let color_image = ColorImage::from_rgba_unmultiplied(
                        [rgba.width() as usize, rgba.height() as usize],
                        rgba.as_raw(),
                    );
                    let Some(sender) = viewer_sender.as_ref() else {
                        return; // app closed
                    };
                    if sender
                        .send(LoadedViewerImage {
                            index,
                            image: color_image,
                        })
                        .is_err()
                    {
                        return; // app closed
                    }
                }
            }
        });
    }

    /// Global keyboard shortcuts, mirroring the Python app's core flow.
    pub fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        ctx.input(|input| {
            if input.key_pressed(Key::ArrowDown) && !input.modifiers.ctrl {
                self.move_selection(1);
            }
            if input.key_pressed(Key::ArrowUp) && !input.modifiers.ctrl {
                self.move_selection(-1);
            }
            if input.modifiers.ctrl && input.key_pressed(Key::Z) {
                if input.modifiers.shift {
                    self.redo();
                } else {
                    self.undo();
                }
            }
            if input.modifiers.ctrl && input.key_pressed(Key::Y) {
                self.redo();
            }
        });
    }
}

/// Shared slot the download worker writes progress lines into; the UI
/// copies it every frame.
static DOWNLOAD_PROGRESS: std::sync::OnceLock<Arc<Mutex<Vec<String>>>> = std::sync::OnceLock::new();

fn download_progress_slot() -> Arc<Mutex<Vec<String>>> {
    DOWNLOAD_PROGRESS
        .get_or_init(|| Arc::new(Mutex::new(Vec::new())))
        .clone()
}

/// Completion flags for each download run.
static DOWNLOAD_DONE: std::sync::OnceLock<Mutex<Vec<Arc<AtomicBool>>>> = std::sync::OnceLock::new();

fn download_done_flags() -> &'static Mutex<Vec<Arc<AtomicBool>>> {
    DOWNLOAD_DONE.get_or_init(|| Mutex::new(Vec::new()))
}

/// A fetched Hub file list: (repo id, file names).
type RepoFiles = (String, Vec<String>);

/// Channel delivering Hub file lists fetched on worker threads.
static REPO_FILES_CHANNEL: std::sync::OnceLock<mpsc::SyncSender<RepoFiles>> =
    std::sync::OnceLock::new();

static REPO_FILES_RECEIVER: std::sync::OnceLock<Mutex<mpsc::Receiver<RepoFiles>>> =
    std::sync::OnceLock::new();

fn repo_files_sender() -> mpsc::SyncSender<(String, Vec<String>)> {
    REPO_FILES_CHANNEL
        .get_or_init(|| {
            let (sender, receiver) = mpsc::sync_channel(8);
            REPO_FILES_RECEIVER
                .set(Mutex::new(receiver))
                .expect("repo files receiver set once");
            sender
        })
        .clone()
}

fn take_repo_files() -> Vec<(String, Vec<String>)> {
    // Ensure the sender side exists (it installs the receiver).
    let _ = repo_files_sender();
    let mut taken = Vec::new();
    if let Some(receiver) = REPO_FILES_RECEIVER.get() {
        let receiver = receiver
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while let Ok(item) = receiver.try_recv() {
            taken.push(item);
        }
    }
    taken
}

impl eframe::App for TagGuiApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        super::settings_dialog::apply_appearance(ctx, self);
        super::vllm_server::poll(self);
        if self.vllm.status == super::vllm_server::Status::Starting {
            ctx.request_repaint_after(std::time::Duration::from_millis(500));
        }
        self.handle_shortcuts(ctx);
        self.poll_background(ctx);
        if self.caption_running {
            // Keep repainting while a run is in flight.
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
        super::panels::top_bar(ctx, self);
        let mut extras = std::mem::take(&mut self.extras);
        super::extras::saved_filters_ui(ctx, self, &mut extras);
        self.extras = extras;
        super::presets::presets_panel(ctx, self);
        super::panels::image_list(ctx, self);
        super::panels::viewer(ctx, self);
        super::panels::tag_editor(ctx, self);
        super::panels::captioner(ctx, self);
        super::panels::log_panel(ctx, self);
        // The extras panel owns the bottom slot; it borrows the app's
        // extras state separately from the app borrow itself.
        let mut extras = std::mem::take(&mut self.extras);
        super::extras::extras_panel(ctx, self, &mut extras);
        self.extras = extras;
        super::convert::convert_window(ctx, self);
        super::convert::summary_window(ctx, self);
        super::compare::window(ctx, self);
        super::chains::window(ctx, self);
        super::ai_compare_dialog::window(ctx, self);
        super::settings_dialog::settings_window(ctx, self);
    }

    fn on_exit(&mut self, _glow: Option<&eframe::glow::Context>) {
        self.vllm.stop();
        // Persist settings.
        let _ = self
            .settings
            .save(&tg_core::settings::default_config_path());
    }
}

#[cfg(test)]
mod selection_tests {
    use super::*;

    fn app_with(n: usize) -> TagGuiApp {
        let mut app = TagGuiApp::new(Settings::default());
        app.images = (0..n)
            .map(|i| ImageEntry {
                path: PathBuf::from(format!("/nonexistent/{i}.png")),
                dimensions: None,
                tags: Vec::new(),
                file_size: None,
                has_caption_file: false,
                thumbnail: None,
            })
            .collect();
        app.visible_indices = (0..n).collect();
        app
    }

    #[test]
    fn ctrl_and_shift_selection() {
        let mut app = app_with(6);
        app.click_image(1, false, false);
        app.click_image(3, true, false);
        assert_eq!(app.selection_targets(), vec![1, 3]);
        app.click_image(1, true, false); // toggle off
        assert_eq!(app.selection_targets(), vec![3]);
        assert_eq!(app.selected, Some(3));
        app.click_image(2, false, false);
        app.click_image(5, false, true);
        assert_eq!(app.selection_targets(), vec![2, 3, 4, 5]);
        app.click_image(0, false, false);
        assert_eq!(app.selection_targets(), vec![0]);
    }
}
