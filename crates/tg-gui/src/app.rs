//! The main application state and panel layout, porting the Python app's
//! dock layout: image list (left), image viewer (center), tag editor
//! (right), Auto-Captioner settings (right, below).

use std::collections::{HashSet, VecDeque};
use std::ops::Range;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::Duration;

use egui::{ColorImage, Key, TextureHandle, TextureOptions};
use tg_caption::hf;
use tg_core::filter::Filter;
use tg_core::image_entry::ImageEntry;
use tg_core::settings::Settings;
use tg_core::sidecar;
use tg_core::tags::{add_caption_to_tags, CaptionPosition};

/// A running near-duplicate scan (report only). The worker hashes every
/// image, then sends back the groups of similar image indices.
pub struct DupeJob {
    /// Images hashed so far, out of `total`.
    pub done: Arc<AtomicUsize>,
    pub total: usize,
    /// Set when the folder changes so the worker stops and its results are
    /// dropped (they would hold stale indices).
    pub cancel: Arc<AtomicBool>,
    pub result: mpsc::Receiver<Vec<Vec<usize>>>,
}

/// A captioning result arriving from a worker thread.
pub struct CaptionResult {
    pub index: usize,
    pub caption: Option<String>,
    pub error: Option<String>,
    pub elapsed_seconds: f64,
}

/// One failed caption in the Auto-Captioner's failures list.
#[derive(Debug, Clone, PartialEq)]
pub struct CaptionFailure {
    /// Index of the image that failed, or `None` for a run-level failure
    /// such as a model that could not be loaded.
    pub index: Option<usize>,
    /// File name of the image, or "(model load)" for run-level failures.
    pub name: String,
    pub error: String,
}

/// Most thumbnail textures kept at once; the rest are evicted farthest
/// from the list's first visible image (see `indices_to_evict`).
pub const THUMB_CACHE_MAX: usize = 800;

/// How long a decode worker sleeps when its queue is empty.
const WORKER_IDLE_SLEEP: Duration = Duration::from_millis(25);

/// A thumbnail decode result from a worker thread. `image` is `None` when
/// the file could not be decoded, so the index leaves the pending set.
struct LoadedThumbnail {
    generation: u64,
    index: usize,
    image: Option<ColorImage>,
}

/// A queued thumbnail decode: (generation, image index, file path).
type ThumbRequest = (u64, usize, PathBuf);

/// Whether a thumbnail result belongs to the folder currently shown.
pub fn accept_thumbnail(current: u64, loaded: u64) -> bool {
    current == loaded
}

/// Whether a queued request belongs to an earlier folder and can be skipped.
fn is_stale_request(request: u64, current: u64) -> bool {
    request < current
}

/// The cached thumbnail indices to evict so that at most `max` remain,
/// farthest from `focus` first. Ties on distance go to the higher index,
/// so the result is deterministic. Nothing is evicted at or under the cap.
pub fn indices_to_evict(cached: &[usize], focus: usize, max: usize) -> Vec<usize> {
    if cached.len() <= max {
        return Vec::new();
    }
    let mut ranked: Vec<(usize, usize)> = cached
        .iter()
        .map(|&index| (index.abs_diff(focus), index))
        .collect();
    // Ascending by (distance, index): the farthest entries sort last.
    ranked.sort_unstable();
    ranked
        .into_iter()
        .skip(max)
        .map(|(_, index)| index)
        .collect()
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
    /// Lazily-built CLIP tokenizer for the editor's token counter.
    pub token_counter: Option<tg_core::filter::TokenCounter>,
    pub tag_list: crate::tag_list::TagListState,
    /// `(font_size, ui_scale_percent)` last applied to the egui context.
    pub applied_appearance: Option<(u32, u32, String, bool)>,
    /// Filter text as typed; `filter_parsed` is the parsed result.
    pub filter_text: String,
    /// Set by Ctrl+F; the filter box takes focus on the next frame.
    pub focus_filter: bool,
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
    thumbnail_requests: Arc<Mutex<VecDeque<ThumbRequest>>>,
    /// Bumped on every folder change; results and queued requests from an
    /// older generation are dropped. `thumb_generation_shared` mirrors it
    /// for the workers, which skip stale requests before decoding.
    thumb_generation: u64,
    thumb_generation_shared: Arc<AtomicU64>,
    /// Image indices requested but not yet delivered (queued or decoding).
    thumb_pending: HashSet<usize>,
    /// Image index of the first visible list row; eviction keeps the
    /// thumbnails nearest to it.
    pub thumb_focus: usize,
    /// Row range the list showed last frame (in rows, not images).
    pub list_shown_rows: Range<usize>,
    /// Set by keyboard selection moves; the list scrolls the selected row
    /// into view on its next frame if it is off screen.
    pub scroll_to_selected: bool,
    /// Decode workers are started on the first pump, once a context exists.
    decode_workers_started: bool,
    /// Set on drop so the persistent decode workers exit.
    decode_shutdown: Arc<AtomicBool>,
    // Viewer transform.
    pub zoom: f32,
    /// View menu: side panels can be hidden to give the viewer more room.
    pub show_presets: bool,
    pub show_tags: bool,
    pub show_captioner: bool,
    pub show_dataset: bool,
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
    // Sampling knobs (seeded from settings, edited via presets; like
    // Python's generation-parameters widgets).
    pub top_k: u32,
    pub top_p: f64,
    pub repetition_penalty: f64,
    pub min_new_tokens: u32,
    pub disable_thinking: bool,
    pub keep_thinking: bool,
    // Output cleanup (see `tg_core::postprocess`).
    pub strip_markdown: bool,
    pub strip_preamble: bool,
    pub collapse_whitespace: bool,
    pub trigger_word: String,
    pub trigger_prepend: bool,
    /// Skip refusal-like or too-short captions (`postprocess::validate_caption`).
    pub validate_captions: bool,
    /// Selected index in the generation/load preset pickers.
    pub generation_preset_index: usize,
    pub load_preset_index: usize,
    caption_results: mpsc::Receiver<CaptionResult>,
    /// Worker threads of the current run; the run ends when every image
    /// reported or every worker returned (cancel / run-level error).
    pub caption_workers: Vec<thread::JoinHandle<()>>,
    pub caption_cancel: Arc<AtomicBool>,
    pub caption_running: bool,
    /// True while one undo entry covers a whole captioning run or chain
    /// step: `apply_caption_at` then skips its per-image `push_undo`, so a
    /// run costs one snapshot and one Ctrl+Z reverts all of it.
    pub undo_grouped: bool,
    pub caption_started_at: Option<std::time::Instant>,
    pub caption_failures: Vec<CaptionFailure>,
    /// Images for the next run only, set by "Retry failed". When `Some`,
    /// `caption_targets` returns exactly these indices (still bounded by
    /// the image count) and `start_captioning` clears the field once the
    /// run's targets are built, so it never affects a later run.
    pub retry_targets: Option<Vec<usize>>,
    pub caption_done_count: usize,
    pub caption_target_count: usize,
    /// Multi-image caption confirmation modal (Python
    /// `CaptionMultipleImagesDialog`) is open.
    pub caption_confirm_open: bool,
    /// Checkbox state inside the confirmation modal.
    pub caption_confirm_show_alert: bool,
    /// Whether this run should log a finish alert (Python wires the
    /// QMessageBox only when the modal's checkbox was ticked).
    pub caption_show_alert: bool,
    pub log: VecDeque<String>,
    // Local GGUF settings.
    pub local_model_path: String,
    pub local_mmproj_path: String,
    pub local_gpu_layers: i32,
    pub image_min_tokens: u32,
    pub image_max_tokens: u32,
    pub remote_max_side: u32,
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
    /// Set by `cancel_download`; the worker stops at the next chunk.
    pub download_cancel: Arc<AtomicBool>,
    pub download_progress: Vec<String>,
    /// File list fetched from the Hub for the current repo (the
    /// auto-install suggestions).
    pub download_repo_files: Vec<String>,
    pub download_fetching: bool,
    /// Repo of the download in flight; on completion it joins the model
    /// list and is selected for the matching backend.
    pub download_pending: Option<String>,
    /// A projector-only download is running for this model repo; select the
    /// model again when it finishes.
    projector_for: Option<String>,
    pub extras: crate::extras::ExtrasState,
    /// Tag presets dock state (new/edit/delete dialogs).
    pub presets: crate::presets::PresetsState,
    /// Name of the currently loaded captioning profile ("" = none).
    pub active_profile: String,
    /// The model the Auto-Captioner form currently refers to (see
    /// `presets::sync_model_settings`).
    pub model_key: String,
    pub profile_name_input: String,
    pub profile_save_prompt_open: bool,
    /// Two-step overwrite confirmation for profile saving.
    pub profile_overwrite_ok: bool,
    pub profile_delete_confirm: bool,
    /// Compare Prompts dialog state.
    pub compare: crate::compare::CompareState,
    /// Dataset health window (report only): open flag, thresholds and the
    /// results of the last "Run check" (cleared when a folder is opened).
    pub health_open: bool,
    pub health_options: tg_core::health::HealthOptions,
    pub health_issues: Vec<tg_core::health::Issue>,
    /// Near-duplicate window (report only): open flag, the maximum Hamming
    /// distance for a match, the running scan (if any) and the groups found
    /// by the last scan (cleared when a folder is opened).
    pub dupes_open: bool,
    pub dupes_max_distance: u32,
    pub dupes_job: Option<DupeJob>,
    pub dupes_groups: Vec<Vec<usize>>,
    /// Caption review window: open flag, and the image indices the reviewer
    /// approved or flagged (cleared when a folder is opened or reloaded,
    /// since they index into `images`).
    pub review_open: bool,
    pub reviewed: HashSet<usize>,
    pub flagged: HashSet<usize>,
    /// Convert Images dialog state.
    pub convert: crate::convert::ConvertState,
    /// Model Chains dialog state.
    pub chain: crate::chains::ChainState,
    /// AI comparison dialog state.
    pub ai_compare: crate::ai_compare::AiCompareState,
    /// True when the open caption-confirmation modal belongs to a model
    /// chain run (Python: the chain dialog reuses the same confirmation
    /// but ignores the alert choice).
    pub caption_confirm_runs_chain: bool,
}

impl TagGuiApp {
    pub fn new(settings: Settings) -> Self {
        let (show_presets, show_tags, show_captioner, show_dataset) = (
            settings.show_presets,
            settings.show_tags,
            settings.show_captioner,
            settings.show_dataset,
        );
        let (thumbnail_tx, thumbnail_rx) = mpsc::channel();
        let (viewer_tx, viewer_rx) = mpsc::channel();
        let (_caption_tx, caption_rx) = mpsc::channel();
        let (seed_top_k, seed_top_p, seed_repetition_penalty) =
            (settings.top_k, settings.top_p, settings.repetition_penalty);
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
            token_counter: None,
            tag_list: Default::default(),
            applied_appearance: None,
            filter_text: String::new(),
            focus_filter: false,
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
            thumb_generation: 0,
            thumb_generation_shared: Arc::new(AtomicU64::new(0)),
            thumb_pending: HashSet::new(),
            thumb_focus: 0,
            list_shown_rows: 0..0,
            scroll_to_selected: false,
            decode_workers_started: false,
            decode_shutdown: Arc::new(AtomicBool::new(false)),
            zoom: 1.0,
            show_presets,
            show_tags,
            show_captioner,
            show_dataset,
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
            top_k: seed_top_k,
            top_p: seed_top_p,
            repetition_penalty: seed_repetition_penalty,
            min_new_tokens: 1,
            disable_thinking: false,
            keep_thinking: false,
            strip_markdown: true,
            strip_preamble: true,
            collapse_whitespace: true,
            trigger_word: String::new(),
            trigger_prepend: true,
            validate_captions: true,
            generation_preset_index: 0,
            load_preset_index: 0,
            caption_results: caption_rx,
            caption_workers: Vec::new(),
            caption_cancel: Arc::new(AtomicBool::new(false)),
            caption_running: false,
            undo_grouped: false,
            caption_started_at: None,
            caption_failures: Vec::new(),
            retry_targets: None,
            caption_done_count: 0,
            caption_target_count: 0,
            caption_confirm_open: false,
            caption_confirm_show_alert: true,
            caption_show_alert: false,
            log: VecDeque::new(),
            local_model_path: String::new(),
            local_mmproj_path: String::new(),
            local_gpu_layers: 0,
            image_min_tokens: 2048,
            image_max_tokens: 4096,
            remote_max_side: 0,
            gpus: Vec::new(),
            wd_model_path: String::new(),
            wd_min_probability: 0.35,
            wd_max_tags: 30,
            wd_tags_to_exclude: String::new(),
            download_repo: String::new(),
            download_files: String::new(),
            download_active: false,
            download_cancel: Arc::new(AtomicBool::new(false)),
            download_progress: Vec::new(),
            download_repo_files: Vec::new(),
            download_fetching: false,
            download_pending: None,
            projector_for: None,
            extras: crate::extras::ExtrasState::default(),
            presets: crate::presets::PresetsState::default(),
            active_profile: String::new(),
            model_key: String::new(),
            profile_name_input: String::new(),
            profile_save_prompt_open: false,
            profile_overwrite_ok: false,
            profile_delete_confirm: false,
            convert: crate::convert::ConvertState::default(),
            compare: crate::compare::CompareState::default(),
            health_open: false,
            health_options: Default::default(),
            health_issues: Vec::new(),
            dupes_open: false,
            dupes_max_distance: 4,
            dupes_job: None,
            dupes_groups: Vec::new(),
            review_open: false,
            reviewed: HashSet::new(),
            flagged: HashSet::new(),
            chain: crate::chains::ChainState::default(),
            ai_compare: crate::ai_compare::AiCompareState::default(),
            caption_confirm_runs_chain: false,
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
        let message = message.into();
        tracing::info!(target: "console", "{message}");
        self.log.push_back(message);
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
                self.reset_thumbnails();
                // Health results hold indices into `images`: stale now.
                self.health_issues.clear();
                self.clear_dupe_results();
                self.clear_review_results();
                self.viewer_image = None;
                self.selected = None;
                self.multi_selected.clear();
                self.select_anchor = None;
                self.undo_stack.clear();
                self.redo_stack.clear();
                self.apply_filter();
                self.log(format!("Opened {} images in {}", count, folder.display()));
                let entry = folder.display().to_string();
                self.settings.recent_folders.retain(|f| f != &entry);
                self.settings.recent_folders.insert(0, entry);
                self.settings.recent_folders.truncate(10);
                let _ = self
                    .settings
                    .save(&tg_core::settings::default_config_path());
                // Thumbnails are requested on demand by the list as rows
                // scroll into view (see `request_thumbnails`).
            }
            Err(error) => self.log(format!("Failed to open folder: {error}")),
        }
    }

    /// Start a new thumbnail generation: forget the cached, queued and
    /// pending thumbnails of the previous image list.
    fn reset_thumbnails(&mut self) {
        self.thumb_generation += 1;
        self.thumb_generation_shared
            .store(self.thumb_generation, Ordering::Relaxed);
        self.thumbnails.clear();
        self.thumbnail_requests.lock().unwrap().clear();
        self.thumb_pending.clear();
        self.thumb_focus = 0;
        self.list_shown_rows = 0..0;
    }

    /// Ask for thumbnails of the given image indices (the rows the list
    /// shows, plus a prefetch margin). Indices already cached or already
    /// pending are skipped. Queued requests that are not in `indices` any
    /// more are dropped, so fast scrolling does not leave a backlog. The
    /// queue is ordered as given, so the first index decodes first.
    pub fn request_thumbnails(&mut self, indices: impl Iterator<Item = usize>) {
        let len = self.images.len();
        let mut wanted: Vec<usize> = Vec::new();
        let mut seen = HashSet::new();
        for index in indices {
            if index < len && seen.insert(index) {
                wanted.push(index);
            }
        }
        let queue_handle = self.thumbnail_requests.clone();
        let mut queue = queue_handle.lock().unwrap();
        // Existing queued requests, keyed by index so they can be reused.
        let mut queued: std::collections::HashMap<usize, ThumbRequest> = queue
            .drain(..)
            .map(|request| (request.1, request))
            .collect();
        let mut rebuilt: VecDeque<ThumbRequest> = VecDeque::with_capacity(wanted.len());
        for index in wanted {
            if self.thumbnails.contains_key(&index) {
                continue;
            }
            if let Some(request) = queued.remove(&index) {
                rebuilt.push_back(request);
            } else if self.thumb_pending.insert(index) {
                rebuilt.push_back((
                    self.thumb_generation,
                    index,
                    self.images[index].path.clone(),
                ));
            }
        }
        // Whatever is left was queued but no longer wanted: drop it.
        for index in queued.into_keys() {
            self.thumb_pending.remove(&index);
        }
        *queue = rebuilt;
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
                self.reset_thumbnails();
                // Health results hold indices into `images`: stale now.
                self.health_issues.clear();
                self.clear_dupe_results();
                self.clear_review_results();
                self.viewer_image = None;
                self.selected = None;
                self.multi_selected.clear();
                self.select_anchor = None;
                self.apply_filter();
                self.log(format!(
                    "Converted: reloaded {count} images from {}",
                    folder.display()
                ));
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
        // Keep the selection valid. Go through `select` so the viewer and
        // the tag text load for the new selection (assigning `selected`
        // directly left the viewer blank after opening a folder).
        let new_selection = if let Some(selected) = self.selected {
            if self.visible_indices.contains(&selected) {
                None
            } else {
                self.visible_indices
                    .iter()
                    .copied()
                    .min_by_key(|&index| index.abs_diff(selected))
            }
        } else {
            self.visible_indices.first().copied()
        };
        if let Some(index) = new_selection {
            self.select(index);
        } else if self.selected.is_some() && self.visible_indices.is_empty() {
            self.selected = None;
            self.viewer_image = None;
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

    /// Drop near-duplicate results and stop any running scan: its indices
    /// refer to the previous folder's image list.
    pub fn clear_dupe_results(&mut self) {
        if let Some(job) = self.dupes_job.take() {
            job.cancel.store(true, Ordering::Relaxed);
        }
        self.dupes_groups.clear();
    }

    /// Forget the caption review verdicts: they hold indices into `images`.
    pub fn clear_review_results(&mut self) {
        self.reviewed.clear();
        self.flagged.clear();
    }

    /// Review "Approve": mark the selected image reviewed (dropping any
    /// flag), then move on to the next visible image not yet decided.
    pub fn review_approve(&mut self) {
        let Some(current) = self.selected else {
            return;
        };
        self.flagged.remove(&current);
        self.reviewed.insert(current);
        self.review_advance(current);
    }

    /// Review "Flag": mark the selected image flagged (dropping any
    /// approval), then move on to the next visible image not yet decided.
    pub fn review_flag(&mut self) {
        let Some(current) = self.selected else {
            return;
        };
        self.reviewed.remove(&current);
        self.flagged.insert(current);
        self.review_advance(current);
    }

    /// Select the next undecided visible image after `from`, or log that
    /// the review is finished.
    fn review_advance(&mut self, from: usize) {
        match next_unreviewed(
            &self.visible_indices,
            Some(from),
            &self.reviewed,
            &self.flagged,
        ) {
            Some(next) => self.select(next),
            None => self.log("Review complete."),
        }
    }

    /// "Next unreviewed" button: jump to the next undecided visible image
    /// after the selection, wrapping around.
    pub fn review_next_unreviewed(&mut self) {
        match next_unreviewed(
            &self.visible_indices,
            self.selected,
            &self.reviewed,
            &self.flagged,
        ) {
            Some(next) => self.select(next),
            None => self.log("No unreviewed images left."),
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
            self.scroll_to_selected = true;
            self.select(new_index);
        }
    }

    /// Select the first (`to_end == false`) or last visible image.
    pub fn jump_selection(&mut self, to_end: bool) {
        let target = if to_end {
            self.visible_indices.last()
        } else {
            self.visible_indices.first()
        };
        if let Some(&index) = target {
            self.scroll_to_selected = true;
            self.select(index);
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
        self.apply_caption_at(index, caption, self.caption_position);
    }

    /// Like `apply_caption` with an explicit caption position (chain steps
    /// carry their own). `DoNotAdd` leaves the tags untouched.
    pub fn apply_caption_at(&mut self, index: usize, caption: &str, position: CaptionPosition) {
        if position == CaptionPosition::DoNotAdd {
            return;
        }
        let separator = self.settings.effective_tag_separator();
        if !self.undo_grouped {
            self.push_undo();
        }
        let tags = add_caption_to_tags(&self.images[index].tags, caption, position, &separator);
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

    /// Directory holding downloaded models (Settings, else the default).
    pub fn models_dir(&self) -> PathBuf {
        let configured = self.settings.models_directory_path.trim();
        if configured.is_empty() {
            dirs::config_dir()
                .unwrap_or_else(|| PathBuf::from("."))
                .join("taggui-rs")
                .join("models")
        } else {
            PathBuf::from(configured)
        }
    }

    /// Downloaded files of `repo`, if complete.
    pub fn local_model(&self, repo: &str) -> Option<tg_caption::catalog::LocalModel> {
        tg_caption::catalog::resolve_local(
            &self.models_dir(),
            repo,
            tg_caption::catalog::kind_of_repo(repo),
        )
    }

    /// Model picker entries for a backend: the user's repos first, then
    /// the built-in catalog (Python's `get_all_models`). `(repo, label,
    /// downloaded)`.
    pub fn model_choices(
        &self,
        kind: tg_caption::catalog::ModelKind,
    ) -> Vec<(String, String, bool)> {
        let mut repos: Vec<(String, &str)> = self
            .settings
            .user_models
            .iter()
            .filter(|repo| tg_caption::catalog::kind_of_repo(repo) == kind)
            .map(|repo| (repo.clone(), ""))
            .collect();
        for entry in tg_caption::catalog::CATALOG
            .iter()
            .filter(|e| e.kind == kind)
        {
            if !repos.iter().any(|(repo, _)| repo == entry.repo) {
                repos.push((entry.repo.to_owned(), entry.note));
            }
        }
        repos
            .into_iter()
            .map(|(repo, note)| {
                let downloaded = self.local_model(&repo).is_some();
                let mark = if downloaded {
                    "[downloaded]"
                } else {
                    "[download]"
                };
                let label = if note.is_empty() {
                    format!("{repo}  {mark}")
                } else {
                    format!("{repo}  ({note})  {mark}")
                };
                (repo, label, downloaded)
            })
            .collect()
    }

    /// Point the active backend's path fields at a downloaded model.
    pub fn select_model(&mut self, repo: &str) {
        let Some(local) = self.local_model(repo) else {
            return;
        };
        match tg_caption::catalog::kind_of_repo(repo) {
            tg_caption::catalog::ModelKind::Gguf => {
                self.local_model_path = local.model.display().to_string();
                self.local_mmproj_path = local
                    .mmproj
                    .map(|path| path.display().to_string())
                    .unwrap_or_default();
            }
            tg_caption::catalog::ModelKind::WdTagger => {
                self.wd_model_path = local.model.display().to_string();
            }
        }
    }

    /// A download finished: remember the repo and select it.
    fn finish_download(&mut self, repo: &str) {
        if let Some(model_repo) = self.projector_for.take() {
            // The model's separate projector just finished downloading.
            self.select_model(&model_repo);
            self.log(format!(
                "{repo}: projector downloaded; {model_repo} selected."
            ));
            return;
        }
        if self.local_model(repo).is_none() {
            self.log(format!("{repo}: download incomplete - see progress above."));
            return;
        }
        let built_in = tg_caption::catalog::CATALOG.iter().any(|e| e.repo == repo);
        if !built_in && !self.settings.user_models.iter().any(|m| m == repo) {
            self.settings.user_models.push(repo.to_owned());
            let _ = self
                .settings
                .save(&tg_core::settings::default_config_path());
        }
        self.select_model_with_projector(repo);
        self.log(format!("{repo}: downloaded and selected."));
    }

    /// Select a model and, if it is a vision model whose projector lives in
    /// another repo (JoyCaption) and is not on disk yet, fetch it.
    pub fn select_model_with_projector(&mut self, repo: &str) {
        self.select_model(repo);
        let missing_projector = self
            .local_model(repo)
            .is_some_and(|local| local.mmproj.is_none());
        if let (true, Some((projector_repo, file))) = (
            missing_projector,
            tg_caption::catalog::companion_projector(repo),
        ) {
            self.log(format!(
                "{repo} has no projector; downloading {file} from {projector_repo}..."
            ));
            self.projector_for = Some(repo.to_owned());
            self.download_repo = projector_repo.to_owned();
            self.download_files = file.to_owned();
            self.start_download();
        }
    }

    /// Delete a model's downloaded files (and drop it from the user list).
    pub fn delete_model(&mut self, repo: &str) {
        let dir = tg_caption::catalog::repo_dir(&self.models_dir(), repo);
        if dir.is_dir() {
            let _ = std::fs::remove_dir_all(&dir);
        }
        self.settings.user_models.retain(|m| m != repo);
        let _ = self
            .settings
            .save(&tg_core::settings::default_config_path());
        self.log(format!("{repo}: removed."));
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
        if repo.is_empty() {
            self.log("Enter a repository id first.");
            return;
        }
        // No explicit file list: the worker lists the repo and picks the
        // right quantization / projector / tagger files itself.
        let models_dir = tg_caption::catalog::repo_dir(&self.models_dir(), &repo);
        self.download_pending = Some(repo.clone());
        self.download_active = true;
        self.download_progress.clear();
        self.download_cancel.store(false, Ordering::Relaxed);
        let cancel = Arc::clone(&self.download_cancel);
        let slot = download_progress_slot();
        let slot_for_worker = Arc::clone(&slot);
        let done = Arc::new(AtomicBool::new(false));
        download_done_flags()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clear();
        download_done_flags()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(Arc::clone(&done));
        thread::spawn(move || {
            let slot = slot_for_worker;
            let mut files = files;
            if files.is_empty() {
                match hf::list_files(&repo, None) {
                    Ok(listing) => {
                        let kind = tg_caption::catalog::detect_kind(&listing)
                            .unwrap_or_else(|| tg_caption::catalog::kind_of_repo(&repo));
                        files = tg_caption::catalog::pick_files(kind, &listing);
                    }
                    Err(error) => {
                        slot.lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner())
                            .push(format!("{repo}: FAILED - {error}"));
                    }
                }
                if files.is_empty() {
                    slot.lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .push(format!("{repo}: no usable model files found"));
                }
            }
            for file in &files {
                {
                    let mut slot_lock =
                        slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                    slot_lock.push(format!("{file}: downloading..."));
                }
                let file_name = file.clone();
                let result = hf::download_file_cancellable(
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
                    &cancel,
                );
                let mut slot_lock = slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                match result {
                    Ok(path) => {
                        if let Some(line) = slot_lock.last_mut() {
                            *line = format!("{file}: saved to {}", path.display());
                        }
                    }
                    Err(hf::HfError::Cancelled { .. }) => {
                        if let Some(line) = slot_lock.last_mut() {
                            *line = format!("{file}: cancelled (partial file kept)");
                        }
                        slot_lock.push("Download cancelled.".to_owned());
                        break;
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

    /// Ask the running model download to stop. The partial `.part` file is
    /// kept, so starting the same download again resumes it.
    pub fn cancel_download(&mut self) {
        if self.download_active {
            self.download_cancel.store(true, Ordering::Relaxed);
            self.log("Canceling download...");
        }
    }

    pub fn start_captioning(&mut self) {
        if self.caption_running {
            return;
        }
        let settings = crate::presets::capture_caption_settings(self);
        let target_count = self.caption_run_target_count();
        let retrying = self.retry_targets.is_some();
        if target_count == 0 {
            // Clear the one-run override so a retry that found nothing
            // cannot leak into the next run.
            self.retry_targets = None;
            self.log("Select at least one image first.");
            return;
        }
        let targets: Vec<(usize, PathBuf)> = self
            .caption_targets()
            .into_iter()
            .take(target_count)
            .map(|index| (index, self.images[index].path.clone()))
            .collect();
        // The override applies to this run only.
        self.retry_targets = None;
        let target_indices: Vec<usize> = targets.iter().map(|(index, _)| *index).collect();
        let (sender, receiver) = mpsc::channel();
        self.caption_results = receiver;
        self.caption_cancel = Arc::new(AtomicBool::new(false));
        let separator = self.settings.effective_tag_separator();
        let started = match crate::runner::spawn_caption_run(
            crate::runner::RunOptions {
                settings: &settings,
                prompt: None,
                tag_separator: &separator,
                targets,
                keep_models_loaded: false,
            },
            self.caption_cancel.clone(),
            sender,
        ) {
            Ok(started) => started,
            Err(message) => {
                self.log(message);
                return;
            }
        };
        for line in started.log_lines {
            self.log(line);
        }
        if self.test_run_count > 0 && !retrying {
            self.log(format!(
                "Test run: captioning the first {target_count} images"
            ));
        }
        // Remember this model's settings now that a run really used them.
        super::presets::remember_model_settings(self);
        self.caption_workers = started.workers;
        self.caption_running = true;
        if self.settings.backup_before_caption_run {
            self.backup_captions_before_run(&target_indices);
        }
        // One undo entry for the whole run, pushed before any caption lands.
        if self.caption_position != CaptionPosition::DoNotAdd {
            self.push_undo();
            self.undo_grouped = true;
        }
        self.caption_started_at = Some(std::time::Instant::now());
        self.caption_failures.clear();
        self.caption_done_count = 0;
        self.caption_target_count = target_count;
    }

    /// Opt-in safety copy: copies the existing caption files of the run's
    /// target images into a `.taggui-backup` folder. A failure is logged and
    /// never stops the run.
    pub(crate) fn backup_captions_before_run(&mut self, targets: &[usize]) {
        let folder = self.folder.clone().or_else(|| {
            targets
                .first()
                .and_then(|&index| self.images[index].path.parent().map(PathBuf::from))
        });
        let Some(folder) = folder else {
            return;
        };
        let paths: Vec<PathBuf> = targets
            .iter()
            .map(|&index| self.images[index].path.clone())
            .collect();
        match sidecar::backup_all(&paths, &folder) {
            Ok((_, 0)) => self.log("No caption files to back up."),
            Ok((backup_dir, count)) => self.log(format!(
                "Backed up {count} caption files to {}",
                backup_dir.display()
            )),
            Err(error) => self.log(format!("Could not back up captions: {error}")),
        }
    }

    /// Images a captioning run covers: the multi-selection if there is
    /// one, otherwise the visible (filtered) images; optionally without
    /// those that already have tags.
    pub fn caption_targets(&self) -> Vec<usize> {
        if let Some(retry) = &self.retry_targets {
            return retry
                .iter()
                .copied()
                .filter(|&index| index < self.images.len())
                .collect();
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

    /// How many images the next run would target (test-run truncation
    /// included), mirroring Python's `selected_image_count` gate for the
    /// caption confirmation dialog.
    pub fn caption_run_target_count(&self) -> usize {
        let base = self.caption_targets().len();
        if self.retry_targets.is_none() && self.test_run_count > 0 {
            base.min(self.test_run_count)
        } else {
            base
        }
    }

    fn ingest_caption_result(&mut self, result: CaptionResult) {
        if result.index >= self.images.len() {
            // Run-level failure (e.g. the model could not be loaded).
            if let Some(error) = result.error {
                self.caption_failures.push(CaptionFailure {
                    index: None,
                    name: String::from("(model load)"),
                    error,
                });
            }
            return;
        }
        self.caption_done_count += 1;
        match (result.caption, result.error) {
            (Some(caption), _) => {
                let name = self.images[result.index]
                    .path
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned();
                let elapsed = result.elapsed_seconds;
                self.log(format!("{name} ({elapsed:.1} s): {caption}"));
                self.apply_caption(result.index, &caption);
            }
            (None, Some(error)) => {
                let path = &self.images[result.index].path;
                tracing::warn!(image = %path.display(), error = %error, "caption failed");
                let name = path
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned();
                self.caption_failures.push(CaptionFailure {
                    index: Some(result.index),
                    name,
                    error,
                });
            }
            (None, None) => {}
        }
    }

    /// Re-runs captioning for the images whose captions failed in the last
    /// run. Skips the "are you sure" confirmation on purpose.
    pub fn retry_failed_captions(&mut self) {
        if self.caption_running {
            return;
        }
        let mut indices: Vec<usize> = Vec::new();
        for failure in &self.caption_failures {
            if let Some(index) = failure.index {
                if !indices.contains(&index) {
                    indices.push(index);
                }
            }
        }
        if indices.is_empty() {
            self.log("No failed images to retry.");
            return;
        }
        self.retry_targets = Some(indices);
        self.start_captioning();
    }

    /// Ends the current run: joins workers, logs the summary, and emits
    /// the Python finish alert (log-only, skipped on cancel).
    fn finish_caption_run(&mut self, completed: bool) {
        self.undo_grouped = false;
        for handle in self.caption_workers.drain(..) {
            let _ = handle.join();
        }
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
        let canceled = self.caption_cancel.load(Ordering::Relaxed);
        if completed {
            self.log(format!(
                "Finished captioning {} images in {elapsed:.1} s \
                ({per_image:.1} s/image); {} failed",
                self.caption_done_count,
                self.caption_failures.len()
            ));
            if self.caption_done_count > 0 {
                self.log("Press Ctrl+Z to undo the whole captioning run.");
            }
            if self.caption_show_alert {
                if self.caption_done_count > 0
                    && self.caption_failures.len() >= self.caption_done_count
                {
                    self.log(
                        "An error occurred during captioning. \
                        See the console for more information.",
                    );
                } else {
                    self.log("Captioning has finished.");
                }
            }
        } else if canceled {
            self.log(format!(
                "Captioning canceled after {} images",
                self.caption_done_count
            ));
        } else {
            self.log(format!(
                "Captioning stopped after {} images (run-level error)",
                self.caption_done_count
            ));
        }
        self.caption_show_alert = false;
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
                if let Some(repo) = self.download_pending.take() {
                    self.finish_download(&repo);
                }
            }
            ctx.request_repaint_after(std::time::Duration::from_millis(200));
        }
        // Thumbnails.
        while let Ok(loaded) = self.pending_thumbnails.try_recv() {
            if !accept_thumbnail(self.thumb_generation, loaded.generation) {
                continue; // decoded for a folder that is no longer open
            }
            self.thumb_pending.remove(&loaded.index);
            let Some(image) = loaded.image else {
                continue; // undecodable: stays uncached, not re-requested
            };
            let handle = ctx.load_texture(
                format!("thumb{}", loaded.index),
                image,
                TextureOptions::default(),
            );
            self.thumbnails.insert(loaded.index, handle);
        }
        if self.thumbnails.len() > THUMB_CACHE_MAX {
            let cached: Vec<usize> = self.thumbnails.keys().copied().collect();
            for index in indices_to_evict(&cached, self.thumb_focus, THUMB_CACHE_MAX) {
                self.thumbnails.remove(&index);
            }
        }
        if !self.thumb_pending.is_empty() {
            ctx.request_repaint_after(Duration::from_millis(50));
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
        if self.caption_running {
            let mut results = Vec::new();
            while let Ok(result) = self.caption_results.try_recv() {
                results.push(result);
            }
            for result in results {
                self.ingest_caption_result(result);
            }
            let all_reported = self.caption_done_count >= self.caption_target_count;
            let workers_done = self
                .caption_workers
                .iter()
                .all(|handle| handle.is_finished());
            if all_reported || workers_done {
                // A worker can enqueue its last result the instant before
                // `is_finished` flips; drain once more before closing.
                while let Ok(result) = self.caption_results.try_recv() {
                    self.ingest_caption_result(result);
                }
                self.finish_caption_run(all_reported);
            }
        }
        // Kick background decode jobs (persistent workers, started once).
        self.pump_decode_queues(ctx);
    }

    /// Start the persistent decode workers the first time there is a
    /// context to wake the UI with. Later calls do nothing.
    fn pump_decode_queues(&mut self, ctx: &egui::Context) {
        if self.decode_workers_started {
            return;
        }
        self.decode_workers_started = true;
        let thumbnail_workers = thread::available_parallelism()
            .map(|count| count.get())
            .unwrap_or(2)
            .clamp(1, 4);
        for _ in 0..thumbnail_workers {
            self.spawn_thumbnail_worker(ctx);
        }
        self.spawn_viewer_worker(ctx);
    }

    fn spawn_thumbnail_worker(&self, ctx: &egui::Context) {
        let sender = self.thumbnail_sender.clone();
        let requests = self.thumbnail_requests.clone();
        let current = self.thumb_generation_shared.clone();
        let shutdown = self.decode_shutdown.clone();
        let ctx = ctx.clone();
        thread::spawn(move || loop {
            if shutdown.load(Ordering::Relaxed) {
                return;
            }
            // The lock is held only for the pop, never while decoding.
            let next = requests.lock().unwrap().pop_front();
            let Some((generation, index, path)) = next else {
                thread::sleep(WORKER_IDLE_SLEEP);
                continue;
            };
            if is_stale_request(generation, current.load(Ordering::Relaxed)) {
                continue; // queued for a folder that is no longer open
            }
            let image = match tg_core::imageio::open_image(&path) {
                Ok(image) => {
                    // EXIF orientation (the Python app rotates per the tag).
                    let orientation = crate::extras::exif_orientation(&path);
                    let mut rgba = image.to_rgba8();
                    crate::extras::apply_orientation(&mut rgba, orientation);
                    let rgba = image::imageops::thumbnail(&rgba, 200, 200);
                    Some(ColorImage::from_rgba_unmultiplied(
                        [rgba.width() as usize, rgba.height() as usize],
                        rgba.as_raw(),
                    ))
                }
                Err(_) => None,
            };
            let Some(sender) = sender.as_ref() else {
                return; // app closed
            };
            if sender
                .send(LoadedThumbnail {
                    generation,
                    index,
                    image,
                })
                .is_err()
            {
                return; // app closed
            }
            ctx.request_repaint();
        });
    }

    fn spawn_viewer_worker(&self, ctx: &egui::Context) {
        let sender = self.viewer_sender.clone();
        let requests = self.viewer_requests.clone();
        let shutdown = self.decode_shutdown.clone();
        let ctx = ctx.clone();
        thread::spawn(move || loop {
            if shutdown.load(Ordering::Relaxed) {
                return;
            }
            // The lock is held only for the pop, never while decoding.
            let next = requests.lock().unwrap().pop_front();
            let Some((index, path)) = next else {
                thread::sleep(WORKER_IDLE_SLEEP);
                continue;
            };
            if let Ok(image) = tg_core::imageio::open_image(&path) {
                let orientation = crate::extras::exif_orientation(&path);
                let mut rgba = image.to_rgba8();
                crate::extras::apply_orientation(&mut rgba, orientation);
                let color_image = ColorImage::from_rgba_unmultiplied(
                    [rgba.width() as usize, rgba.height() as usize],
                    rgba.as_raw(),
                );
                let Some(sender) = sender.as_ref() else {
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
                ctx.request_repaint();
            }
        });
    }

    /// Global keyboard shortcuts, mirroring the Python app's core flow.
    /// While a text widget has focus, arrows and undo/redo belong to the
    /// text field, so they are skipped; Esc releases the focus instead.
    pub fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        let typing = ctx.wants_keyboard_input();
        if typing && ctx.input(|input| input.key_pressed(Key::Escape)) {
            ctx.memory_mut(|memory| memory.stop_text_input());
        }
        // Ctrl+F works even while typing: it moves focus to the filter box.
        if ctx.input(|input| input.modifiers.ctrl && input.key_pressed(Key::F)) {
            self.focus_filter = true;
        }
        if !shortcut_actions_allowed(typing) {
            return;
        }
        ctx.input(|input| {
            if input.key_pressed(Key::Home) {
                self.jump_selection(false);
            }
            if input.key_pressed(Key::End) {
                self.jump_selection(true);
            }
            if input.key_pressed(Key::PageDown) {
                self.move_selection(10);
            }
            if input.key_pressed(Key::PageUp) {
                self.move_selection(-10);
            }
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

/// Whether global single-key shortcuts (arrows, Ctrl+Z/Y, Alt+digit) may
/// fire. They must not fire while a text field is taking keyboard input.
pub fn shortcut_actions_allowed(wants_keyboard_input: bool) -> bool {
    !wants_keyboard_input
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

/// The next visible image after `current` (wrapping around) that is
/// neither approved nor flagged. With no `current`, the search starts at the
/// first visible image; a `current` that is not visible starts at the first
/// visible image with a larger index. Returns `None` when nothing is left.
pub fn next_unreviewed(
    visible: &[usize],
    current: Option<usize>,
    reviewed: &HashSet<usize>,
    flagged: &HashSet<usize>,
) -> Option<usize> {
    let n = visible.len();
    if n == 0 {
        return None;
    }
    // (first position to try, number of positions to try)
    let (start, count) = match current {
        None => (0, n),
        Some(current) => match visible.iter().position(|&index| index == current) {
            // Visible: every other position, ending just before `current`.
            Some(position) => (position + 1, n - 1),
            None => (
                visible
                    .iter()
                    .position(|&index| index > current)
                    .unwrap_or(n),
                n,
            ),
        },
    };
    (0..count)
        .map(|offset| visible[(start + offset) % n])
        .find(|index| !reviewed.contains(index) && !flagged.contains(index))
}

impl Drop for TagGuiApp {
    fn drop(&mut self) {
        // The persistent decode workers poll this and exit.
        self.decode_shutdown.store(true, Ordering::Relaxed);
    }
}

impl eframe::App for TagGuiApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        super::settings_dialog::apply_appearance(ctx, self);
        super::vllm_server::poll(self);
        if self.vllm.status == super::vllm_server::Status::Starting {
            ctx.request_repaint_after(std::time::Duration::from_millis(500));
        }
        // Remember the window geometry for the next start (unless maximized:
        // keep the last normal size so un-maximizing restores it).
        ctx.input(|input| {
            let viewport = input.viewport();
            let maximized = viewport.maximized.unwrap_or(false);
            self.settings.window_maximized = maximized;
            if !maximized && !viewport.minimized.unwrap_or(false) {
                if let Some(rect) = viewport.inner_rect {
                    let size = rect.size();
                    if size.x >= 600.0 && size.y >= 400.0 {
                        self.settings.window_size = Some([size.x, size.y]);
                    }
                }
            }
        });
        super::presets::sync_model_settings(self);
        // No run in flight: nothing may keep the grouped-undo flag set (a chain
        // canceled by closing its window never reaches its own cleanup).
        if !self.caption_running && !self.chain.running {
            self.undo_grouped = false;
        }
        self.handle_shortcuts(ctx);
        self.poll_background(ctx);
        if self.caption_running {
            // Keep repainting while a run is in flight.
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
        super::panels::top_bar(ctx, self);
        // Drop a folder (or a file inside it) onto the window to open it.
        let dropped = ctx.input(|input| input.raw.dropped_files.clone());
        if let Some(path) = dropped.iter().filter_map(|file| file.path.clone()).next() {
            let folder = if path.is_dir() {
                Some(path)
            } else {
                path.parent().map(|parent| parent.to_path_buf())
            };
            if let Some(folder) = folder {
                self.open_folder(folder);
            }
        }
        // The console spans the full window width, below everything else.
        super::panels::log_panel(ctx, self);
        let mut extras = std::mem::take(&mut self.extras);
        super::extras::saved_filters_ui(ctx, self, &mut extras);
        self.extras = extras;
        if self.show_presets {
            super::presets::presets_panel(ctx, self);
        }
        super::panels::image_list(ctx, self);
        if self.show_tags {
            super::panels::tag_editor(ctx, self);
        }
        if self.show_captioner {
            super::panels::captioner(ctx, self);
        }
        // The extras panel owns the bottom slot; it borrows the app's
        // extras state separately from the app borrow itself.
        let mut extras = std::mem::take(&mut self.extras);
        if self.show_dataset {
            super::extras::extras_panel(ctx, self, &mut extras);
        }
        self.extras = extras;
        // The central panel must come after every side/bottom panel so it
        // sizes itself to the space that is actually left over.
        super::panels::viewer(ctx, self);
        super::convert::convert_window(ctx, self);
        super::convert::summary_window(ctx, self);
        super::compare::window(ctx, self);
        super::panels::health_window(ctx, self);
        super::panels::dupes_window(ctx, self);
        super::panels::review_window(ctx, self);
        super::chains::window(ctx, self);
        super::ai_compare::window(ctx, self);
        super::settings_dialog::settings_window(ctx, self);
        super::panels::caption_confirm_window(ctx, self);
    }

    fn on_exit(&mut self, _glow: Option<&eframe::glow::Context>) {
        self.vllm.stop();
        super::presets::remember_model_settings(self);
        self.settings.last_caption_form = Some(super::presets::capture_caption_settings(self));
        self.settings.show_presets = self.show_presets;
        self.settings.show_tags = self.show_tags;
        self.settings.show_captioner = self.show_captioner;
        self.settings.show_dataset = self.show_dataset;
        // Persist settings.
        let _ = self
            .settings
            .save(&tg_core::settings::default_config_path());
    }
}

#[cfg(test)]
mod thumbnail_tests {
    use super::*;

    #[test]
    fn nothing_evicted_at_or_under_cap() {
        let cached: Vec<usize> = (0..5).collect();
        assert!(indices_to_evict(&cached, 0, 5).is_empty());
        assert!(indices_to_evict(&cached, 0, 10).is_empty());
        assert!(indices_to_evict(&[], 0, 0).is_empty());
    }

    #[test]
    fn evicts_farthest_from_focus() {
        // Focus 10. Distances: 0->10, 8->2, 9->1, 10->0, 11->1, 12->2.
        // Keeping the three nearest (10, 9, 11) evicts 0, 8 and 12.
        let cached = [0, 8, 9, 10, 11, 12];
        let mut evicted = indices_to_evict(&cached, 10, 3);
        evicted.sort_unstable();
        assert_eq!(evicted, vec![0, 8, 12]);
    }

    #[test]
    fn eviction_ties_are_deterministic() {
        // Focus 2: indices 1 and 3 are both at distance 1. Keeping one
        // evicts the higher index, every time.
        let cached = [3, 1];
        assert_eq!(indices_to_evict(&cached, 2, 1), vec![3]);
        assert_eq!(indices_to_evict(&cached, 2, 1), vec![3]);
    }

    #[test]
    fn stale_results_are_rejected() {
        assert!(accept_thumbnail(3, 3));
        assert!(!accept_thumbnail(3, 2));
        assert!(!accept_thumbnail(3, 4));
        assert!(is_stale_request(2, 3));
        assert!(!is_stale_request(3, 3));
    }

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

    fn queued(app: &TagGuiApp) -> Vec<usize> {
        app.thumbnail_requests
            .lock()
            .unwrap()
            .iter()
            .map(|request| request.1)
            .collect()
    }

    #[test]
    fn requests_are_queued_front_first() {
        let mut app = app_with(10);
        app.request_thumbnails([4, 5, 6].into_iter());
        assert_eq!(queued(&app), vec![4, 5, 6]);
        assert!(app.thumb_pending.contains(&4));
        assert!(app.thumb_pending.contains(&6));
    }

    #[test]
    fn requests_skip_pending_and_out_of_range() {
        let mut app = app_with(10);
        app.request_thumbnails([1, 2].into_iter());
        // 1 and 2 are pending (not cached), 42 is out of range.
        app.request_thumbnails([1, 2, 3, 42].into_iter());
        assert_eq!(queued(&app), vec![1, 2, 3]);
        assert_eq!(app.thumb_pending.len(), 3);
    }

    #[test]
    fn requests_skip_cached() {
        let mut app = app_with(4);
        let ctx = egui::Context::default();
        let texture = ctx.load_texture("t", ColorImage::example(), TextureOptions::default());
        app.thumbnails.insert(0, texture);
        app.request_thumbnails([0, 1].into_iter());
        assert_eq!(queued(&app), vec![1]);
    }

    #[test]
    fn new_wanted_set_drops_stale_queue_entries() {
        let mut app = app_with(10);
        app.request_thumbnails([0, 1, 2, 3].into_iter());
        assert_eq!(queued(&app), vec![0, 1, 2, 3]);
        // Scrolled away: only 7 and 8 are wanted now.
        app.request_thumbnails([7, 8].into_iter());
        assert_eq!(queued(&app), vec![7, 8]);
        assert!(!app.thumb_pending.contains(&0));
        assert!(app.thumb_pending.contains(&7));
        assert_eq!(app.thumb_pending.len(), 2);
    }

    #[test]
    fn folder_change_clears_queue_and_pending() {
        let mut app = app_with(5);
        app.request_thumbnails([0, 1].into_iter());
        let before = app.thumb_generation;
        app.reset_thumbnails();
        assert_eq!(app.thumb_generation, before + 1);
        assert!(queued(&app).is_empty());
        assert!(app.thumb_pending.is_empty());
    }
}

#[cfg(test)]
mod selection_tests {
    use super::*;

    #[test]
    fn jump_and_page_selection() {
        let mut app = app_with(30);
        app.jump_selection(true);
        assert_eq!(app.selected, Some(29));
        app.jump_selection(false);
        assert_eq!(app.selected, Some(0));
        app.move_selection(10);
        assert_eq!(app.selected, Some(10));
        app.move_selection(-100);
        assert_eq!(app.selected, Some(0));
        app.visible_indices = vec![3, 5, 7];
        app.jump_selection(true);
        assert_eq!(app.selected, Some(7));
    }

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

    /// Like `app_with`, but each image points at a real file in `dir` so
    /// `apply_caption_at` can write its sidecar.
    fn app_with_files(dir: &std::path::Path, n: usize) -> TagGuiApp {
        let mut app = app_with(n);
        for (i, image) in app.images.iter_mut().enumerate() {
            let path = dir.join(format!("{i}.png"));
            std::fs::write(&path, b"dummy").unwrap();
            image.path = path;
        }
        app
    }

    #[test]
    fn grouped_caption_run_is_one_undo_step() {
        let dir = tempfile::tempdir().unwrap();
        let mut app = app_with_files(dir.path(), 3);
        app.push_undo();
        app.undo_grouped = true;
        for i in 0..3 {
            app.apply_caption_at(i, "a cat", CaptionPosition::AfterLastTag);
        }
        assert_eq!(app.undo_stack.len(), 1);
        for image in &app.images {
            assert!(!image.tags.is_empty());
        }
        app.undo();
        for image in &app.images {
            assert!(image.tags.is_empty());
        }
    }

    #[test]
    fn ungrouped_captions_push_one_undo_step_each() {
        let dir = tempfile::tempdir().unwrap();
        let mut app = app_with_files(dir.path(), 3);
        assert!(!app.undo_grouped);
        for i in 0..3 {
            app.apply_caption_at(i, "a cat", CaptionPosition::AfterLastTag);
        }
        assert_eq!(app.undo_stack.len(), 3);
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

    #[test]
    fn shortcuts_are_suppressed_while_typing() {
        assert!(shortcut_actions_allowed(false));
        assert!(!shortcut_actions_allowed(true));
    }

    #[test]
    fn caption_failures_record_image_and_run_level_errors() {
        let mut app = app_with(3);
        app.ingest_caption_result(CaptionResult {
            index: 1,
            caption: None,
            error: Some(String::from("bad image")),
            elapsed_seconds: 0.0,
        });
        app.ingest_caption_result(CaptionResult {
            index: 99,
            caption: None,
            error: Some(String::from("no model")),
            elapsed_seconds: 0.0,
        });
        assert_eq!(
            app.caption_failures,
            vec![
                CaptionFailure {
                    index: Some(1),
                    name: String::from("1.png"),
                    error: String::from("bad image"),
                },
                CaptionFailure {
                    index: None,
                    name: String::from("(model load)"),
                    error: String::from("no model"),
                },
            ]
        );
    }

    #[test]
    fn retry_targets_override_targets_and_count() {
        let mut app = app_with(3);
        app.visible_indices = vec![1];
        app.test_run_count = 1;
        app.retry_targets = Some(vec![2, 0]);
        assert_eq!(app.caption_targets(), vec![2, 0]);
        assert_eq!(app.caption_run_target_count(), 2);
    }

    #[test]
    fn next_unreviewed_finds_next_undecided_visible_image() {
        let visible = [0, 1, 2, 3];
        let reviewed: HashSet<usize> = [2].into_iter().collect();
        let flagged = HashSet::new();
        assert_eq!(
            next_unreviewed(&visible, Some(0), &reviewed, &flagged),
            Some(1)
        );
        assert_eq!(
            next_unreviewed(&visible, Some(1), &reviewed, &flagged),
            Some(3)
        );
    }

    #[test]
    fn next_unreviewed_wraps_and_skips_flagged() {
        let visible = [0, 1, 2, 3];
        let reviewed: HashSet<usize> = [0].into_iter().collect();
        let flagged: HashSet<usize> = [1].into_iter().collect();
        assert_eq!(
            next_unreviewed(&visible, Some(3), &reviewed, &flagged),
            Some(2)
        );
        assert_eq!(
            next_unreviewed(&visible, Some(2), &HashSet::new(), &flagged),
            Some(3)
        );
    }

    #[test]
    fn next_unreviewed_returns_none_when_nothing_is_left() {
        let visible = [4, 5];
        let reviewed: HashSet<usize> = [4].into_iter().collect();
        let flagged: HashSet<usize> = [5].into_iter().collect();
        assert_eq!(
            next_unreviewed(&visible, Some(4), &reviewed, &flagged),
            None
        );
        assert_eq!(
            next_unreviewed(&[], None, &HashSet::new(), &HashSet::new()),
            None
        );
    }

    #[test]
    fn next_unreviewed_with_current_not_visible_uses_next_larger_index() {
        let visible = [3, 5, 7];
        let empty = HashSet::new();
        assert_eq!(next_unreviewed(&visible, Some(4), &empty, &empty), Some(5));
        // Past the last visible index: wrap to the start.
        assert_eq!(next_unreviewed(&visible, Some(9), &empty, &empty), Some(3));
        assert_eq!(next_unreviewed(&visible, None, &empty, &empty), Some(3));
    }

    #[test]
    fn review_approve_and_flag_update_sets_and_advance() {
        let mut app = app_with(4);
        app.selected = Some(0);
        app.review_approve();
        assert!(app.reviewed.contains(&0));
        assert_eq!(app.selected, Some(1));

        app.review_flag();
        assert!(app.flagged.contains(&1));
        assert!(!app.reviewed.contains(&1));
        assert_eq!(app.selected, Some(2));

        // Flagging an approved image drops its approval; approving drops a flag.
        app.reviewed.insert(2);
        app.selected = Some(2);
        app.review_flag();
        assert!(app.flagged.contains(&2));
        assert!(!app.reviewed.contains(&2));
        app.selected = Some(1);
        app.review_approve();
        assert!(app.reviewed.contains(&1));
        assert!(!app.flagged.contains(&1));
    }

    #[test]
    fn review_without_selection_changes_nothing() {
        let mut app = app_with(2);
        app.review_approve();
        app.review_flag();
        assert!(app.reviewed.is_empty());
        assert!(app.flagged.is_empty());
        assert_eq!(app.selected, None);
    }

    #[test]
    fn clear_review_results_empties_both_sets() {
        let mut app = app_with(3);
        app.reviewed.insert(0);
        app.flagged.insert(1);
        app.clear_review_results();
        assert!(app.reviewed.is_empty());
        assert!(app.flagged.is_empty());
    }

    #[test]
    fn retry_failed_captions_without_failures_does_nothing() {
        let mut app = app_with(2);
        app.retry_failed_captions();
        assert_eq!(app.retry_targets, None);
        assert!(!app.caption_running);
    }
}
