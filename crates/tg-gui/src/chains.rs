//! Model Chains dialog. Port of `dialogs/model_chain_dialog.py` +
//! `auto_captioning/model_chains.py`.
//!
//! A chain is a named, ordered list of full caption-settings snapshots.
//! Running one executes each step over the same images sequentially (the
//! same way running each step manually would), so a later step's prompt
//! can reference an earlier step's output. Chains persist as a TOML map
//! (`settings.model_chains`) instead of Python's JSON-in-QSettings.
//!
//! Documented divergence: Python runs over the image-list multi-selection;
//! this GUI has a single selection, so the chain runs over the visible
//! (filter-passing) images captured when the run starts.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::thread::JoinHandle;

use tg_core::chainresume::{ChainResume, SavedImage, SavedOutput};
use tg_core::prompt_vars::StepOutput;
use tg_core::settings::{CaptionSettings, InputTrust};
use tg_core::tags::CaptionPosition;

use crate::app::{CaptionResult, TagGuiApp};
use crate::presets::pluralize;

/// Smallest gap between two writes of the resume point while results arrive.
const RESUME_SAVE_INTERVAL: std::time::Duration = std::time::Duration::from_secs(2);

#[derive(Default)]
pub struct ChainState {
    pub open: bool,
    /// Combo selection ("" = no chain loaded).
    pub chain_name: String,
    /// The chain whose steps are in the working list; reload only on change.
    loaded_name: String,
    /// Working steps (unsaved until "Save As...").
    pub steps: Vec<CaptionSettings>,
    pub selected_step: Option<usize>,
    // Save-As inline prompt (Python QInputDialog).
    pub name_prompt_open: bool,
    pub name_input: String,
    pub overwrite_ok: bool,
    pub delete_confirm: bool,
    // Run state (compare.rs shape).
    pub running: bool,
    pub canceling: bool,
    pub step_index: usize,
    targets: Vec<(usize, PathBuf)>,
    /// Finished steps' captions per image (index = step - 1), handed to
    /// later steps for `{step1}`, `{previous}`, `{captions}`.
    pub step_outputs: HashMap<PathBuf, Vec<StepOutput>>,
    cancel: Arc<AtomicBool>,
    receiver: Option<Receiver<CaptionResult>>,
    workers: Vec<JoinHandle<()>>,
    step_failed: usize,
    step_total: usize,
    step_done: usize,
    pub confirm_continue: bool,
    pub console: Vec<String>,
    /// Folder of the current run; `None` when it cannot be resumed.
    run_folder: Option<PathBuf>,
    /// Images the current step has captioned.
    step_completed: HashSet<PathBuf>,
    /// The stopped or interrupted run that "Continue Chain" picks up.
    pub resume: Option<ChainResume>,
    resume_loaded: bool,
    resume_saved_at: Option<std::time::Instant>,
    /// Where the resume point is kept (`None` = beside `config.toml`).
    resume_path: Option<PathBuf>,
}

impl ChainState {
    /// Screenshot aid: `TAGGUI_DEBUG_CHAIN=1` opens the editor with sample
    /// steps (a tagger, two captioners and a merge step).
    pub fn debug_sample_or_default() -> Self {
        let mut state = Self::default();
        if std::env::var_os("TAGGUI_DEBUG_CHAIN").is_none() {
            return state;
        }
        let make = |backend: &str, model: &str, prompt: &str, position: &str| CaptionSettings {
            backend: backend.to_string(),
            api_model_name: model.to_string(),
            prompt: prompt.to_string(),
            caption_position: position.to_string(),
            ..CaptionSettings::default()
        };
        let mut merge = make(
            "remote",
            "gemma",
            tg_caption::prompt_templates::MERGE_PROMPT,
            "Insert after last tag",
        );
        merge.input_steps = vec![1, 2];
        merge.input_trust = vec![
            InputTrust { step: 1, level: 0 },
            InputTrust { step: 2, level: 2 },
        ];
        // A fourth step with a ticked input its prompt never uses, so the
        // one-click fix and Fix all show up.
        let mut loose = make("remote", "gemma", "Describe.", "Insert after last tag");
        loose.input_steps = vec![1];
        state.steps = vec![
            make("wd_tagger", "", "", "Do not add to tags"),
            make(
                "remote",
                "qwen3-vl",
                "Describe the image.",
                "Do not add to tags",
            ),
            merge,
            loose,
        ];
        state.selected_step = Some(3);
        state.open = true;
        state
    }
}

impl ChainState {
    fn finish_run(&mut self) {
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
        self.receiver = None;
        // A chain that ends, fails or is canceled frees what its steps kept
        // loaded between them.
        tg_caption::local::release_cached_model();
        tg_caption::wd_tagger::release_cached_tagger();
        crate::vllm_managed::release_idle();
        self.running = false;
        self.canceling = false;
        self.confirm_continue = false;
    }

    fn resume_file(&self) -> PathBuf {
        self.resume_path.clone().unwrap_or_else(|| {
            tg_core::settings::default_config_path().with_file_name(tg_core::chainresume::FILE_NAME)
        })
    }

    /// Read the resume point left by an earlier session, once.
    fn load_resume(&mut self) {
        if !self.resume_loaded {
            self.resume_loaded = true;
            if !self.running {
                self.resume = ChainResume::load(&self.resume_file());
            }
        }
    }

    /// Record where the run stands, in memory and on disk.
    fn save_resume(&mut self) {
        let Some(folder) = self.run_folder.clone() else {
            return;
        };
        let images = self
            .targets
            .iter()
            .map(|(_, path)| SavedImage {
                path: path.clone(),
                done: self.step_completed.contains(path),
                outputs: self
                    .step_outputs
                    .get(path)
                    .into_iter()
                    .flatten()
                    .map(|output| SavedOutput {
                        label: output.label.clone(),
                        text: output.text.clone(),
                        is_tags: output.is_tags,
                    })
                    .collect(),
            })
            .collect();
        let resume = ChainResume {
            folder,
            step_index: self.step_index,
            steps: self.steps.clone(),
            images,
        };
        self.resume_saved_at = Some(std::time::Instant::now());
        if let Err(error) = resume.save(&self.resume_file()) {
            tracing::warn!(%error, "could not save the model chain resume point");
        }
        self.resume = Some(resume);
    }

    fn clear_resume(&mut self) {
        self.resume = None;
        self.run_folder = None;
        if let Err(error) = ChainResume::clear(&self.resume_file()) {
            tracing::warn!(%error, "could not remove the model chain resume point");
        }
    }
}

/// Stop the running chain and keep a resume point. Only results that have
/// already arrived are kept: a model stopped mid-image returns a cut-off
/// caption, so that image is done again on continue.
pub fn stop_run(app: &mut TagGuiApp) {
    if !app.chain.running {
        return;
    }
    drain_results(app);
    app.chain.cancel.store(true, Ordering::Relaxed);
    app.chain.save_resume();
    app.chain.finish_run();
}

/// True when there is a stopped run for the folder that is open now.
pub fn can_continue(app: &TagGuiApp) -> bool {
    !app.chain.running
        && app
            .chain
            .resume
            .as_ref()
            .is_some_and(|resume| Some(&resume.folder) == app.folder.as_ref())
}

/// Carry on a stopped run: its saved steps, the images the current step has
/// not captioned yet, and the captions of the finished steps.
pub fn continue_run(app: &mut TagGuiApp) {
    if !can_continue(app) {
        return;
    }
    let Some(resume) = app.chain.resume.clone() else {
        return;
    };
    let indices: HashMap<&Path, usize> = app
        .images
        .iter()
        .enumerate()
        .map(|(index, image)| (image.path.as_path(), index))
        .collect();
    let mut targets = Vec::new();
    let mut completed = HashSet::new();
    let mut step_outputs = HashMap::new();
    let mut missing = 0;
    for image in &resume.images {
        let Some(&index) = indices.get(image.path.as_path()) else {
            missing += 1;
            continue;
        };
        targets.push((index, image.path.clone()));
        if image.done {
            completed.insert(image.path.clone());
        }
        let outputs: Vec<StepOutput> = image
            .outputs
            .iter()
            .map(|output| StepOutput {
                label: output.label.clone(),
                text: output.text.clone(),
                is_tags: output.is_tags,
            })
            .collect();
        step_outputs.insert(image.path.clone(), outputs);
    }
    if targets.is_empty() {
        app.log("Cannot continue the chain: none of its images are in the list.");
        return;
    }
    let mut step_index = resume.step_index;
    // Stopped just as a step finished: go straight to the next one.
    if completed.len() == targets.len() {
        step_index += 1;
        completed.clear();
    }
    if step_index >= resume.steps.len() {
        app.chain.clear_resume();
        app.log("The model chain had already finished.");
        return;
    }
    let state = &mut app.chain;
    state.steps = resume.steps;
    state.selected_step = None;
    state.targets = targets;
    state.step_completed = completed;
    state.step_outputs = step_outputs;
    state.step_index = step_index;
    state.run_folder = Some(resume.folder);
    state.cancel = Arc::new(AtomicBool::new(false));
    state.running = true;
    state
        .console
        .push(format!("Continuing from step {}.", step_index + 1));
    if missing > 0 {
        app.log(format!(
            "Model chain: {missing} of its images are no longer in the list and are skipped."
        ));
    }
    start_step(app);
}

/// Move on after a step that failed for every image ("Yes" in the dialog).
fn skip_failed_step(app: &mut TagGuiApp) {
    app.chain.finish_run();
    if app.chain.step_index + 1 >= app.chain.steps.len() {
        app.chain.clear_resume();
        app.log("Model chain finished.");
        return;
    }
    app.chain.running = true;
    app.chain.step_index += 1;
    app.chain.step_completed.clear();
    start_step(app);
}

/// One list entry: `{n}. {model} ({position}) - "{prompt...}"` with the
/// prompt flattened and truncated at 60 chars (Python `describe_step`).
/// The Rust snapshot has no `model_id` combo; the backend/model fields
/// identify the step instead.
pub fn describe_step(step: &CaptionSettings, number: usize) -> String {
    let model = step_label(step);
    let mut prompt: String = step
        .prompt
        .trim()
        .chars()
        .map(|c| if c == '\n' { ' ' } else { c })
        .collect();
    if prompt.chars().count() > 60 {
        prompt = format!("{}...", prompt.chars().take(60).collect::<String>());
    }
    let uses = if step.input_steps.is_empty() {
        String::new()
    } else {
        let numbers: Vec<String> = step.input_steps.iter().map(u32::to_string).collect();
        format!(" [uses {}]", numbers.join(","))
    };
    let mut description = format!("{number}. {model} ({}){uses}", step.caption_position);
    if !prompt.is_empty() {
        description.push_str(&format!(" - \"{prompt}\""));
    }
    description
}

/// Whether a step runs the WD tagger, whose output is a tag list.
pub fn is_tagger(step: &CaptionSettings) -> bool {
    step.backend == "wd_tagger"
}

/// Short name of the model a step runs (no position or prompt). It labels
/// the step's output for `{captions}`.
pub fn step_label(step: &CaptionSettings) -> String {
    match step.backend.as_str() {
        "local" => Path::new(step.local_model_path.trim())
            .file_stem()
            .map(|stem| stem.to_string_lossy().into_owned())
            .filter(|stem| !stem.is_empty())
            .unwrap_or_else(|| "local model".to_string()),
        "wd_tagger" => "WD tagger".to_string(),
        "vllm" => match step.vllm_model.trim().rsplit('/').next() {
            Some(name) if !name.is_empty() => name.to_string(),
            _ => "vLLM".to_string(),
        },
        _ => {
            if step.api_model_name.trim().is_empty() {
                "remote API".to_string()
            } else {
                step.api_model_name.clone()
            }
        }
    }
}

/// Make sure every target's output list has an entry for each step before
/// `step_index` (empty text where the step produced nothing for the image),
/// so `{stepN}` numbering stays aligned with the step numbers.
pub fn pad_to_step(outputs: &mut Vec<StepOutput>, step_index: usize) {
    if outputs.len() < step_index {
        outputs.resize_with(step_index, || StepOutput {
            label: String::new(),
            text: String::new(),
            is_tags: false,
        });
    }
}

/// Record the caption step `step_index` (0-based) produced for an image.
/// `is_tags` marks a WD tagger output (see [`is_tagger`]).
pub fn record_step_output(
    map: &mut HashMap<PathBuf, Vec<StepOutput>>,
    path: &Path,
    step_index: usize,
    label: &str,
    text: &str,
    is_tags: bool,
) {
    let outputs = map.entry(path.to_path_buf()).or_default();
    pad_to_step(outputs, step_index);
    let entry = StepOutput {
        label: label.to_string(),
        text: text.to_string(),
        is_tags,
    };
    if outputs.len() == step_index {
        outputs.push(entry);
    } else {
        outputs[step_index] = entry;
    }
}

/// Python `step_finished` branch matrix (pure for testing).
#[derive(Debug, PartialEq, Eq)]
pub enum ChainTransition {
    Finish,
    AskContinue,
    NextStep,
}

pub fn next_action(
    canceled: bool,
    every_image_failed: bool,
    step_index: usize,
    step_count: usize,
) -> ChainTransition {
    if canceled {
        return ChainTransition::Finish;
    }
    if every_image_failed {
        return ChainTransition::AskContinue;
    }
    if step_index + 1 < step_count {
        return ChainTransition::NextStep;
    }
    ChainTransition::Finish
}

/// Open the dialog with the saved chain names.
pub fn open(app: &mut TagGuiApp) {
    let state = &mut app.chain;
    state.open = true;
    state.running = false;
    state.canceling = false;
    state.steps.clear();
    state.chain_name.clear();
    state.selected_step = None;
    state.console.clear();
    state.name_prompt_open = false;
    state.delete_confirm = false;
    state.confirm_continue = false;
}

/// The images a chain run covers: the multi-selection when there is one, else
/// the single selected image, else every visible image. The "skip tagged"
/// option does not apply: later steps need tagged images.
pub fn chain_targets(app: &TagGuiApp) -> Vec<usize> {
    if app.multi_selected.len() > 1 {
        return app
            .visible_indices
            .iter()
            .copied()
            .filter(|index| app.multi_selected.contains(index))
            .collect();
    }
    match app.selected {
        Some(selected) if app.visible_indices.contains(&selected) => vec![selected],
        _ => app.visible_indices.clone(),
    }
}

/// Snapshot the target images and begin at step 0 (called after the
/// multi-image confirmation, or directly for a single image).
pub fn begin_run(app: &mut TagGuiApp) {
    let indices: Vec<usize> = chain_targets(app);
    let targets: Vec<(usize, PathBuf)> = indices
        .into_iter()
        .map(|index| (index, app.images[index].path.clone()))
        .collect();
    let mut warnings: Vec<String> = invalid_inputs(&app.chain.steps)
        .into_iter()
        .map(|(number, picked)| {
            format!("Step {number} uses outputs of step {picked}, which has not run yet - ignored.")
        })
        .collect();
    warnings.extend(chain_warnings(&app.chain.steps));
    for warning in &warnings {
        app.log(warning.clone());
    }
    if app.settings.backup_before_caption_run {
        let target_indices: Vec<usize> = targets.iter().map(|(index, _)| *index).collect();
        app.backup_captions_before_run(&target_indices);
    }
    let folder = app.folder.clone();
    let state = &mut app.chain;
    // A new run replaces any stopped one.
    state.clear_resume();
    state.run_folder = folder;
    state.step_completed.clear();
    state.targets = targets;
    state.step_index = 0;
    state.step_outputs.clear();
    state.console.clear();
    state.console.extend(warnings);
    state.cancel = Arc::new(AtomicBool::new(false));
    state.running = true;
    start_step(app);
}

fn start_step(app: &mut TagGuiApp) {
    let mut step = app.chain.steps[app.chain.step_index].clone();
    // Python forces test_run off: a step's test-run pause has nowhere to
    // surface here and would freeze the chain.
    step.test_run_count = 0;
    let applies = CaptionPosition::from_str_opt(&step.caption_position)
        .map(|position| position != CaptionPosition::DoNotAdd)
        .unwrap_or(true);
    // A continued step only runs the images it has not captioned yet.
    let targets: Vec<(usize, PathBuf)> = app
        .chain
        .targets
        .iter()
        .filter(|(_, path)| !app.chain.step_completed.contains(path))
        .cloned()
        .collect();
    let image_count = targets.len();
    if applies {
        app.push_undo();
        app.undo_grouped = true;
        app.log(format!(
            "Run Model Chain Step {} ({})",
            app.chain.step_index + 1,
            pluralize("Image", image_count)
        ));
    }
    let settings = step;
    let cancel = app.chain.cancel.clone();
    let separator = app.settings.effective_tag_separator();
    let (sender, receiver) = mpsc::channel();
    let state = &mut app.chain;
    // Every image now has an output slot for each finished step, so an
    // image that failed earlier still lines up with the step numbers.
    for (_, path) in &state.targets {
        pad_to_step(
            state.step_outputs.entry(path.clone()).or_default(),
            state.step_index,
        );
    }
    let step_outputs = Arc::new(state.step_outputs.clone());
    state.receiver = Some(receiver);
    state.workers.clear();
    state.step_failed = 0;
    state.step_total = state.targets.len();
    state.step_done = state.step_total - targets.len();
    state.save_resume();
    match crate::runner::spawn_caption_run(
        crate::runner::RunOptions {
            settings: &settings,
            prompt: None,
            tag_separator: &separator,
            targets,
            // Reuse the loaded model for the next step; the last step frees it.
            keep_models_loaded: state.step_index + 1 < state.steps.len(),
            step_outputs: Some(step_outputs),
            vllm: &app.settings.vllm,
        },
        cancel,
        sender,
    ) {
        Ok(started) => {
            let number = state.step_index + 1;
            for line in started.log_lines {
                state.console.push(format!("[Step {number}] {line}"));
            }
            state.workers = started.workers;
        }
        Err(message) => {
            let number = state.step_index + 1;
            state.console.push(format!("[Step {number}] {message}"));
            state.finish_run();
        }
    }
}

/// Apply the results that have arrived; true when there were any.
fn drain_results(app: &mut TagGuiApp) -> bool {
    let receiver = app.chain.receiver.take();
    if let Some(receiver) = receiver {
        let mut results = Vec::new();
        while let Ok(result) = receiver.try_recv() {
            results.push(result);
        }
        app.chain.receiver = Some(receiver);
        let any = !results.is_empty();
        for result in results {
            app.chain.step_done += 1;
            let number = app.chain.step_index + 1;
            match (result.caption, result.error) {
                (Some(caption), _) => {
                    let name = app
                        .images
                        .get(result.index)
                        .and_then(|image| image.path.file_name())
                        .unwrap_or_default()
                        .to_string_lossy()
                        .into_owned();
                    app.chain
                        .console
                        .push(format!("[Step {number}] {name}: {caption}"));
                    // Later steps see this output through `{stepN}` etc.,
                    // whatever this step's caption position (even "Do not add").
                    let step = app.chain.steps.get(app.chain.step_index).cloned();
                    if let (Some(path), Some(step)) = (
                        app.images.get(result.index).map(|image| image.path.clone()),
                        step.as_ref(),
                    ) {
                        record_step_output(
                            &mut app.chain.step_outputs,
                            &path,
                            app.chain.step_index,
                            &step_label(step),
                            &caption,
                            is_tagger(step),
                        );
                    }
                    // Each step applies its own caption position (e.g. step 1
                    // "Overwrite all tags"), not the main panel's setting.
                    let position = step
                        .as_ref()
                        .and_then(|step| CaptionPosition::from_str_opt(&step.caption_position))
                        .unwrap_or(app.caption_position);
                    app.apply_caption_at(result.index, &caption, position);
                    if let Some(image) = app.images.get(result.index) {
                        app.chain.step_completed.insert(image.path.clone());
                    }
                }
                (None, Some(error)) => {
                    app.chain.step_failed += 1;
                    app.chain.console.push(format!("[Step {number}] {error}"));
                }
                (None, None) => {}
            }
        }
        return any;
    }
    false
}

fn poll(app: &mut TagGuiApp) {
    // Any end of a chain run (finish, cancel, failure) lands here on a later
    // frame; a normal captioning run owns the flag itself, so leave it alone.
    if !app.chain.running && !app.caption_running {
        app.undo_grouped = false;
    }
    if !app.chain.running {
        return;
    }
    // The image list was replaced under the run: its indices are no longer
    // valid, so stop before a caption lands on the wrong image.
    if app.chain.run_folder.is_some() && app.chain.run_folder != app.folder {
        app.chain.cancel.store(true, Ordering::Relaxed);
        app.chain.save_resume();
        app.chain.finish_run();
        app.log("Model chain stopped because another folder was opened.");
        return;
    }
    // Checked before draining, so a finished run's last result cannot be missed.
    let done = !app.chain.workers.is_empty()
        && app.chain.workers.iter().all(|handle| handle.is_finished());
    if drain_results(app) {
        let due = app
            .chain
            .resume_saved_at
            .is_none_or(|saved| saved.elapsed() >= RESUME_SAVE_INTERVAL);
        if due {
            app.chain.save_resume();
        }
    }
    if app.chain.confirm_continue {
        return;
    }
    if !done {
        return;
    }
    let canceled = app.chain.cancel.load(Ordering::Relaxed);
    // Python `is_error`: every target failed (a model-load error counts as
    // failing the whole step).
    let every_image_failed =
        app.chain.step_failed > 0 && app.chain.step_failed >= app.chain.step_total;
    let step_index = app.chain.step_index;
    let step_count = app.chain.steps.len();
    match next_action(canceled, every_image_failed, step_index, step_count) {
        ChainTransition::Finish => {
            app.chain.finish_run();
            if !canceled {
                app.chain.clear_resume();
            }
            app.log("Model chain finished.");
            if !canceled && app.settings.shutdown_after_run {
                app.request_shutdown_after_run();
            }
        }
        ChainTransition::AskContinue => {
            app.chain.save_resume();
            app.chain.confirm_continue = true;
        }
        ChainTransition::NextStep => {
            app.chain.step_index += 1;
            app.chain.step_completed.clear();
            start_step(app);
        }
    }
}

/// Prompt recipes offered by the Selected step editor: name and prompt text.
/// Each is `(name, full prompt, add-on block for appending)`.
const RECIPES: [(&str, &str, &str); 3] = [
    (
        "Merge selected captions",
        tg_caption::prompt_templates::MERGE_PROMPT,
        tg_caption::prompt_templates::MERGE_ADDON,
    ),
    (
        "Tags to natural language",
        tg_caption::prompt_templates::TAGS_TO_PROSE_PROMPT,
        tg_caption::prompt_templates::TAGS_ADDON,
    ),
    (
        "Describe with tags as hints",
        tg_caption::prompt_templates::HINTS_PROMPT,
        tg_caption::prompt_templates::TAGS_ADDON,
    ),
];

/// Apply recipe `recipe` (0-based) to a step's prompt. Replacing sets the
/// recipe's full prompt. Appending keeps the current prompt (for example one
/// made from a prompt template) and adds the recipe's add-on block after it;
/// an empty prompt, or one that already holds the add-on, is handled
/// sensibly (full prompt, or left unchanged).
pub fn apply_recipe(current: &str, recipe: usize, append: bool) -> String {
    let (_, full, addon) = RECIPES[recipe];
    if !append || current.trim().is_empty() {
        return full.to_string();
    }
    if current.contains(addon) {
        return current.to_string();
    }
    format!("{}\n\n{addon}", current.trim_end())
}

/// One finding about how a step uses earlier outputs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hint {
    /// A problem (true) or a confirmation of what the step reads (false).
    pub warn: bool,
    pub text: String,
    /// A one-click repair for the problem, when there is one.
    pub fix: Option<Fix>,
}

/// A one-click repair offered next to a warning.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fix {
    /// Append the captions or tags block for the ticked inputs to the prompt.
    AddInputsBlock,
    /// Tick these (earlier tagger) steps as inputs.
    PickTaggers(Vec<u32>),
    /// Stop keeping the step's output out of the caption file.
    WriteToFile,
}

impl Fix {
    pub fn label(&self) -> &'static str {
        match self {
            Self::AddInputsBlock => "Add inputs to prompt",
            Self::PickTaggers(_) => "Pick the tagger",
            Self::WriteToFile => "Write to caption file",
        }
    }
}

/// Apply every available one-click fix, re-checking after each round because
/// one repair can clear or change another. Returns how many fixes ran.
pub fn fix_all(steps: &mut [CaptionSettings]) -> usize {
    let mut applied = 0;
    // Each round fixes at least one warning or stops; the cap is a guard.
    for _ in 0..8 {
        let mut changed = false;
        for index in 0..steps.len() {
            let fix = check_chain(steps)[index]
                .iter()
                .find_map(|hint| hint.fix.clone());
            if let Some(fix) = fix {
                apply_fix(steps, index, &fix);
                applied += 1;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    applied
}

/// Number of warnings in the chain that have a one-click fix.
pub fn fixable_count(steps: &[CaptionSettings]) -> usize {
    check_chain(steps)
        .iter()
        .flatten()
        .filter(|hint| hint.fix.is_some())
        .count()
}

/// Apply `fix` to step `index` (0-based).
pub fn apply_fix(steps: &mut [CaptionSettings], index: usize, fix: &Fix) {
    let number = index as u32 + 1;
    match fix {
        Fix::AddInputsBlock => {
            let inputs = effective_inputs(&steps[index], number);
            let tags_only = !inputs.is_empty()
                && inputs
                    .iter()
                    .all(|n| steps.get(*n as usize - 1).is_some_and(is_tagger));
            let recipe = if tags_only { 1 } else { 0 };
            steps[index].prompt = apply_recipe(&steps[index].prompt, recipe, true);
        }
        Fix::PickTaggers(numbers) => {
            for number in numbers {
                toggle_input(&mut steps[index].input_steps, *number, true);
            }
        }
        Fix::WriteToFile => {
            steps[index].caption_position = CaptionPosition::AfterLastTag.as_str().to_string();
        }
    }
}

/// Which chain variables a prompt uses.
#[derive(Default)]
struct PromptUse {
    captions: bool,
    tags: bool,
    previous: bool,
    steps: Vec<u32>,
}

fn prompt_use(prompt: &str) -> PromptUse {
    let lower = prompt.to_lowercase();
    let mut used = PromptUse {
        captions: lower.contains("{captions}") || lower.contains("{inputs}"),
        tags: lower.contains("{tags}"),
        previous: lower.contains("{previous}") || lower.contains("{last}"),
        steps: Vec::new(),
    };
    let mut rest = lower.as_str();
    while let Some(at) = rest.find("{step") {
        rest = &rest[at + 5..];
        let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
        if !digits.is_empty() && rest[digits.len()..].starts_with('}') {
            if let Ok(number) = digits.parse() {
                used.steps.push(number);
            }
        }
    }
    used
}

/// The earlier steps (1-based) that step `number` really reads: its valid
/// picks, or every earlier step when it picks none.
fn effective_inputs(step: &CaptionSettings, number: u32) -> Vec<u32> {
    if step.input_steps.is_empty() {
        (1..number).collect()
    } else {
        step.input_steps
            .iter()
            .copied()
            .filter(|picked| *picked < number)
            .collect()
    }
}

/// Check every step's use of tags and merged captions. `result[i]` holds the
/// hints for step `i + 1`: warnings for setups that will not work as meant
/// and a confirmation line when the step reads earlier outputs properly.
pub fn check_chain(steps: &[CaptionSettings]) -> Vec<Vec<Hint>> {
    let warn = |text: String| Hint {
        warn: true,
        text,
        fix: None,
    };
    let note = |text: String| Hint {
        warn: false,
        text,
        fix: None,
    };
    let fixable = |text: String, fix: Fix| Hint {
        warn: true,
        text,
        fix: Some(fix),
    };
    let mut result = Vec::new();
    for (index, step) in steps.iter().enumerate() {
        let number = index as u32 + 1;
        let used = prompt_use(&step.prompt);
        let inputs = effective_inputs(step, number);
        let mut hints = Vec::new();
        let reads_anything = used.captions || used.previous || !used.steps.is_empty();
        if number == 1 && (reads_anything || !step.input_steps.is_empty()) {
            hints.push(warn(
                "The first step has no earlier outputs; {captions}, {previous} and {stepN} will be empty.".into(),
            ));
        } else {
            if used.captions && inputs.is_empty() {
                hints.push(warn(
                    "{captions} has nothing to read: none of the picked steps comes before this one.".into(),
                ));
            }
            let picked_tagger = inputs
                .iter()
                .any(|n| steps.get(*n as usize - 1).is_some_and(is_tagger));
            if used.tags && !step.input_steps.is_empty() && !picked_tagger {
                let text =
                    "{tags} reads the caption file's tags: none of the picked steps is a tagger."
                        .to_string();
                let taggers: Vec<u32> = (1..number)
                    .filter(|n| steps.get(*n as usize - 1).is_some_and(is_tagger))
                    .collect();
                hints.push(if taggers.is_empty() {
                    warn(text)
                } else {
                    fixable(text, Fix::PickTaggers(taggers))
                });
            }
            if !step.input_steps.is_empty()
                && !used.captions
                && !used.tags
                && !used.previous
                && used.steps.is_empty()
            {
                hints.push(fixable(
                    "Inputs are ticked but the prompt never uses {captions} or {tags}; choose a Prompt recipe.".into(),
                    Fix::AddInputsBlock,
                ));
            }
            for wanted in &used.steps {
                if *wanted == 0 || *wanted >= number {
                    hints.push(warn(format!(
                        "{{step{wanted}}} is not an earlier step, so it will be empty."
                    )));
                }
            }
            if used.captions && !inputs.is_empty() {
                let list: Vec<String> = inputs.iter().map(u32::to_string).collect();
                hints.push(note(format!(
                    "Merges the captions of step(s) {}.",
                    list.join(", ")
                )));
            }
            if used.tags && !step.input_steps.is_empty() && picked_tagger {
                let list: Vec<String> = inputs
                    .iter()
                    .filter(|n| steps.get(**n as usize - 1).is_some_and(is_tagger))
                    .map(u32::to_string)
                    .collect();
                hints.push(note(format!(
                    "Reads the tags of step(s) {}.",
                    list.join(", ")
                )));
            }
        }
        // A helper whose output goes nowhere.
        let hidden = CaptionPosition::from_str_opt(&step.caption_position)
            == Some(CaptionPosition::DoNotAdd);
        if hidden {
            let read_later = steps
                .iter()
                .enumerate()
                .skip(index + 1)
                .any(|(later, other)| {
                    let later_number = later as u32 + 1;
                    let other_use = prompt_use(&other.prompt);
                    let reads = effective_inputs(other, later_number).contains(&number);
                    (reads && (other_use.captions || (other_use.tags && is_tagger(step))))
                        || other_use.steps.contains(&number)
                        || (other_use.previous && later_number == number + 1)
                });
            if !read_later {
                hints.push(fixable(
                    "Output is kept out of the caption file and no later step reads it.".into(),
                    Fix::WriteToFile,
                ));
            }
        }
        result.push(hints);
    }
    result
}

/// Every warning of [`check_chain`] as `Step N: ...`, for the run log.
pub fn chain_warnings(steps: &[CaptionSettings]) -> Vec<String> {
    check_chain(steps)
        .into_iter()
        .enumerate()
        .flat_map(|(index, hints)| {
            hints
                .into_iter()
                .filter(|hint| hint.warn)
                .map(move |hint| format!("Step {}: {}", index + 1, hint.text))
        })
        .collect()
}

/// Tick or untick one earlier step as an input. The list stays sorted and
/// without repeats.
pub fn toggle_input(inputs: &mut Vec<u32>, number: u32, on: bool) {
    if on {
        inputs.push(number);
    } else {
        inputs.retain(|picked| *picked != number);
    }
    inputs.sort_unstable();
    inputs.dedup();
}

/// Picks that name a step which is not earlier than the step using them, as
/// `(step number, picked number)`, both 1-based. The chain ignores them.
pub fn invalid_inputs(steps: &[CaptionSettings]) -> Vec<(usize, u32)> {
    steps
        .iter()
        .enumerate()
        .flat_map(|(index, step)| {
            let number = index + 1;
            step.input_steps
                .iter()
                .filter(move |picked| **picked as usize >= number)
                .map(move |picked| (number, *picked))
        })
        .collect()
}

/// Renumber every step's picks after a reorder or removal, so each pick
/// keeps pointing at the same step. `map` gives the new number for an old
/// one, or `None` when that step is gone.
fn remap_inputs(steps: &mut [CaptionSettings], map: impl Fn(u32) -> Option<u32>) {
    for step in steps {
        let mut mapped: Vec<u32> = step.input_steps.iter().filter_map(|n| map(*n)).collect();
        mapped.sort_unstable();
        mapped.dedup();
        step.input_steps = mapped;
        let trust: Vec<InputTrust> = step
            .input_trust
            .iter()
            .filter_map(|t| {
                map(t.step).map(|step| InputTrust {
                    step,
                    level: t.level,
                })
            })
            .collect();
        step.input_trust = trust;
    }
}

/// Trust level (0 low, 1 medium, 2 high) this step gives earlier step `number`.
pub fn trust_level(step: &CaptionSettings, number: u32) -> u8 {
    step.input_trust
        .iter()
        .find(|t| t.step == number)
        .map(|t| t.level.min(2))
        .unwrap_or(1)
}

/// Set the trust level; medium is the default and is not stored.
pub fn set_trust_level(step: &mut CaptionSettings, number: u32, level: u8) {
    step.input_trust.retain(|t| t.step != number);
    if level != 1 {
        step.input_trust.push(InputTrust {
            step: number,
            level: level.min(2),
        });
        step.input_trust.sort_by_key(|t| t.step);
    }
}

/// After the steps at `second - 1` and `second` (0-based) swap, the picks
/// that named the two of them swap too.
fn swap_numbers_in_inputs(steps: &mut [CaptionSettings], second: usize) {
    let first = second as u32;
    let later = first + 1;
    remap_inputs(steps, |number| {
        Some(if number == first {
            later
        } else if number == later {
            first
        } else {
            number
        })
    });
}

/// The Selected step editor (`index` is valid): which earlier outputs the
/// step reads, whether its own output stays out of the caption file, and a
/// prompt recipe to fill the step's prompt with.
fn step_editor(ui: &mut egui::Ui, app: &mut TagGuiApp, index: usize, running: bool) {
    let number = index + 1;
    ui.strong(format!("Step {number} inputs"));
    ui.add_enabled_ui(!running, |ui| {
        // Labels first: the checkboxes below borrow the step list mutably.
        let earlier: Vec<String> = app.chain.steps[..index]
            .iter()
            .enumerate()
            .map(|(earlier_index, step)| {
                let tags = if is_tagger(step) { " (tags)" } else { "" };
                format!("{}. {}{tags}", earlier_index + 1, step_label(step))
            })
            .collect();
        if earlier.is_empty() {
            ui.weak("The first step has no earlier outputs to read.");
        }
        for (earlier_index, label) in earlier.iter().enumerate() {
            let input = earlier_index as u32 + 1;
            let mut ticked = app.chain.steps[index].input_steps.contains(&input);
            ui.horizontal(|ui| {
                if ui.checkbox(&mut ticked, label.as_str()).changed() {
                    toggle_input(&mut app.chain.steps[index].input_steps, input, ticked);
                }
                let mut level = trust_level(&app.chain.steps[index], input);
                let names = ["Low trust", "Medium trust", "High trust"];
                egui::ComboBox::from_id_salt(("trust", index, earlier_index))
                    .selected_text(names[level as usize])
                    .show_ui(ui, |ui| {
                        for (value, name) in names.iter().enumerate() {
                            ui.selectable_value(&mut level, value as u8, *name);
                        }
                    })
                    .response
                    .on_hover_text(
                        "How far this step should trust that output. Low: only a hint, ignored when it disagrees with the image. High: reliable, kept unless the image clearly contradicts it.",
                    );
                if level != trust_level(&app.chain.steps[index], input) {
                    set_trust_level(&mut app.chain.steps[index], input, level);
                }
            });
        }
        if !earlier.is_empty() {
            ui.weak("None ticked = all earlier steps");
        }
        let mut out_of_file =
            CaptionPosition::from_str_opt(&app.chain.steps[index].caption_position)
                == Some(CaptionPosition::DoNotAdd);
        if ui
            .checkbox(
                &mut out_of_file,
                "Keep this step's output out of the caption file (Do not add)",
            )
            .changed()
        {
            let position = if out_of_file {
                CaptionPosition::DoNotAdd
            } else {
                CaptionPosition::AfterLastTag
            };
            app.chain.steps[index].caption_position = position.as_str().to_string();
        }
        template_picker(ui, app, index);
        let append_id = ui.id().with("recipe_append");
        let mut append: bool = ui.data(|data| data.get_temp(append_id)).unwrap_or(false);
        if ui
            .checkbox(&mut append, "Add to the current prompt instead of replacing it")
            .on_hover_text(
                "Keeps the prompt as it is (for example one made from a prompt template) and adds the recipe's captions/tags block after it.",
            )
            .changed()
        {
            ui.data_mut(|data| data.insert_temp(append_id, append));
        }

        ui.horizontal(|ui| {
            ui.label("Prompt recipe:");
            // 0 = nothing picked; a pick applies once and then resets.
            let pick_id = ui.id().with("recipe_pick");
            let mut pick: usize = ui.data(|data| data.get_temp(pick_id)).unwrap_or(0);
            egui::ComboBox::from_id_salt("chain_recipe")
                .selected_text("Choose...")
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut pick, 0, "Choose...");
                    for (recipe_index, (name, _, _)) in RECIPES.iter().enumerate() {
                        ui.selectable_value(&mut pick, recipe_index + 1, *name);
                    }
                });
            if pick > 0 {
                let name = RECIPES[pick - 1].0;
                let step = &mut app.chain.steps[index];
                step.prompt = apply_recipe(&step.prompt, pick - 1, append);
                let how = if append { "added to" } else { "set to" };
                app.chain.console.push(format!(
                    "Step {number}: the \"{name}\" recipe was {how} the prompt."
                ));
                pick = 0;
            }
            ui.data_mut(|data| data.insert_temp(pick_id, pick));
        });
    });
    // Indications: what this step reads, and anything that will not work.
    let hints = check_chain(&app.chain.steps)
        .into_iter()
        .nth(index)
        .unwrap_or_default();
    let mut clicked: Option<Fix> = None;
    for hint in hints {
        let (mark, color) = if hint.warn {
            ("\u{26A0}", egui::Color32::from_rgb(230, 160, 40))
        } else {
            ("\u{2714}", egui::Color32::from_rgb(90, 190, 110))
        };
        ui.horizontal_wrapped(|ui| {
            ui.label(egui::RichText::new(format!("{mark} {}", hint.text)).color(color));
            if let Some(fix) = &hint.fix {
                if ui
                    .add_enabled(!running, egui::Button::new(fix.label()))
                    .clicked()
                {
                    clicked = Some(fix.clone());
                }
            }
        });
    }
    if let Some(fix) = clicked {
        apply_fix(&mut app.chain.steps, index, &fix);
        app.chain.console.push(format!(
            "Step {number}: fixed - {}.",
            fix.label().to_lowercase()
        ));
    }
}

/// Base prompt for a step from the prompt template library (target model +
/// purpose + captioning-model suffix), the same one the Auto-Captioner offers.
/// Combine with a recipe by choosing the template first, then a recipe with
/// "Add to the current prompt" ticked.
fn template_picker(ui: &mut egui::Ui, app: &mut TagGuiApp, index: usize) {
    use tg_caption::prompt_templates::{CAPTIONERS, PURPOSES};
    let (mut model, mut purpose, mut captioner) = app.template_pick;
    ui.horizontal_wrapped(|ui| {
        ui.label("Prompt template:");
        egui::ComboBox::from_id_salt("chain_tpl_model")
            .selected_text(crate::panels::TEMPLATE_MODELS[model])
            .show_ui(ui, |ui| {
                for (i, name) in crate::panels::TEMPLATE_MODELS.iter().enumerate() {
                    ui.selectable_value(&mut model, i, *name);
                }
            });
        egui::ComboBox::from_id_salt("chain_tpl_purpose")
            .selected_text(PURPOSES[purpose])
            .show_ui(ui, |ui| {
                for (i, name) in PURPOSES.iter().enumerate() {
                    ui.selectable_value(&mut purpose, i, *name);
                }
            });
        egui::ComboBox::from_id_salt("chain_tpl_captioner")
            .selected_text(CAPTIONERS[captioner])
            .show_ui(ui, |ui| {
                for (i, name) in CAPTIONERS.iter().enumerate() {
                    ui.selectable_value(&mut captioner, i, *name);
                }
            });
        if ui
            .button("Use as prompt")
            .on_hover_text("Replace this step's prompt with the template. Add a tags/merge recipe after it with \"Add to the current prompt\" ticked.")
            .clicked()
        {
            if let Some(text) = crate::panels::build_template_prompt(
                crate::panels::TEMPLATE_MODELS[model],
                PURPOSES[purpose],
                CAPTIONERS[captioner],
            ) {
                app.chain.steps[index].prompt = text;
                app.chain.console.push(format!(
                    "Step {}: prompt set from the {} / {} template.",
                    index + 1,
                    crate::panels::TEMPLATE_MODELS[model],
                    PURPOSES[purpose]
                ));
            }
        }
    });
    crate::panels::store_template_pick(app, (model, purpose, captioner));
}

/// The keep-awake and shut-down checkboxes. These are the same settings as in
/// the Settings window, so they also apply to captioning runs, and they can be
/// changed while a chain is running.
fn power_options(ui: &mut egui::Ui, app: &mut TagGuiApp) {
    ui.horizontal_wrapped(|ui| {
        let mut changed = ui
            .checkbox(&mut app.settings.keep_awake_during_run, "Keep PC awake")
            .on_hover_text("Stops Windows from sleeping while a run is busy.")
            .changed();
        changed |= ui
            .checkbox(
                &mut app.settings.shutdown_after_run,
                "Shut down PC after tasks",
            )
            .on_hover_text(
                "Windows only. Starts a shutdown 60 seconds after the chain or a \
                 captioning run finishes. Not after Stop. Run `shutdown /a` in a \
                 terminal to cancel it.",
            )
            .changed();
        if changed {
            // Saved at once: a shutdown must not lose the choice.
            if let Err(error) = app.settings.save(&tg_core::settings::default_config_path()) {
                tracing::warn!(%error, "could not save the power settings");
            }
        }
    });
}

pub fn window(ctx: &egui::Context, app: &mut TagGuiApp) {
    if !app.chain.open {
        return;
    }
    ctx.request_repaint_after(std::time::Duration::from_millis(200));
    app.chain.load_resume();
    poll(app);
    let mut is_open = app.chain.open;
    let mut close_clicked = false;
    crate::layout::constrain(
        egui::Window::new("Model Chains"),
        ctx,
        520.0,
    )
        .id(egui::Id::new("model_chains"))
        .open(&mut is_open)
        .show(ctx, |ui| {
            egui::ScrollArea::both()
                .auto_shrink([false, true])
                .show(ui, |ui| {
            let running = app.chain.running;
            let names: Vec<String> = app.settings.model_chains.keys().cloned().collect();
            ui.horizontal(|ui| {
                egui::ComboBox::from_id_salt("chain_combo")
                    .selected_text(if app.chain.chain_name.is_empty() {
                        "(no chain)".to_string()
                    } else {
                        app.chain.chain_name.clone()
                    })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut app.chain.chain_name, String::new(), "(no chain)");
                        for name in &names {
                            ui.selectable_value(&mut app.chain.chain_name, name.clone(), name);
                        }
                    });
                if app.chain.chain_name != app.chain.loaded_name {
                    // Load a chain only when the selection changes, so edits
                    // to the working steps are not reverted every frame.
                    if let Some(steps) = app.settings.model_chains.get(&app.chain.chain_name) {
                        app.chain.steps = steps.clone();
                        app.chain.selected_step = None;
                    }
                    app.chain.loaded_name = app.chain.chain_name.clone();
                }
                ui.add_enabled_ui(!running, |ui| {
                    let can_save = !app.chain.chain_name.is_empty()
                        && app.settings.model_chains.contains_key(&app.chain.chain_name);
                    if ui
                        .add_enabled(can_save, egui::Button::new("Save"))
                        .on_hover_text("Save the edited steps over the selected chain.")
                        .clicked()
                    {
                        if app.chain.steps.is_empty() {
                            app.chain
                                .console
                                .push("Add at least one step first.".to_string());
                        } else {
                            let name = app.chain.chain_name.clone();
                            app.settings
                                .model_chains
                                .insert(name.clone(), app.chain.steps.clone());
                            let _ = app.settings.save(&tg_core::settings::default_config_path());
                            app.chain.console.push(format!("Saved chain \"{name}\"."));
                        }
                    }
                    if ui.button("Save As...").clicked() {
                        if app.chain.steps.is_empty() {
                            app.chain
                                .console
                                .push("Add at least one step first.".to_string());
                        } else {
                            app.chain.name_input.clear();
                            app.chain.overwrite_ok = false;
                            app.chain.name_prompt_open = true;
                        }
                    }
                    if ui.button("Delete").clicked() && !app.chain.chain_name.is_empty() {
                        app.chain.delete_confirm = true;
                    }
                });
            });
            power_options(ui, app);

            egui::Frame::new()
                .stroke(egui::Stroke::new(
                    1.0_f32,
                    ui.visuals().widgets.inactive.fg_stroke.color,
                ))
                .show(ui, |ui| {
                    egui::ScrollArea::vertical()
                        .id_salt("chain_steps")
                        .max_height(160.0)
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            let checks = check_chain(&app.chain.steps);
                            for (index, step) in app.chain.steps.iter().enumerate() {
                                let selected = app.chain.selected_step == Some(index);
                                let mut text = describe_step(step, index + 1);
                                if checks[index].iter().any(|hint| hint.warn) {
                                    text.push_str("  \u{26A0}");
                                }
                                if ui
                                    .add_enabled(
                                        !running,
                                        egui::Button::selectable(selected, text),
                                    )
                                    .clicked()
                                {
                                    app.chain.selected_step = Some(index);
                                }
                            }
                            if app.chain.steps.is_empty() {
                                ui.weak("(no steps)");
                            }
                        });
                });

            ui.horizontal_wrapped(|ui| {
                ui.add_enabled_ui(!running, |ui| {
                    if ui.button("Add Current Settings as Step").clicked() {
                        let snapshot = crate::presets::capture_caption_settings(app);
                        app.chain.steps.push(snapshot);
                        app.chain.selected_step = Some(app.chain.steps.len() - 1);
                    }
                    let has_selection = app.chain.selected_step.is_some();
                    if ui
                        .add_enabled(has_selection, egui::Button::new("Replace Step"))
                        .on_hover_text("Overwrite the selected step with the current settings.")
                        .clicked()
                    {
                        if let Some(index) = app.chain.selected_step {
                            if index < app.chain.steps.len() {
                                // The Auto-Captioner has no input picks; keep the step's.
                                let picks = app.chain.steps[index].input_steps.clone();
                                let mut snapshot = crate::presets::capture_caption_settings(app);
                                snapshot.input_steps = picks;
                                snapshot.input_trust =
                                    app.chain.steps[index].input_trust.clone();
                                app.chain.steps[index] = snapshot;
                            }
                        }
                    }
                    if ui
                        .add_enabled(has_selection, egui::Button::new("Load Step"))
                        .on_hover_text("Copy the selected step into the Auto-Captioner settings so you can change it, then press Replace Step.")
                        .clicked()
                    {
                        if let Some(step) = app
                            .chain
                            .selected_step
                            .and_then(|index| app.chain.steps.get(index).cloned())
                        {
                            crate::presets::apply_caption_settings(app, &step);
                        }
                    }
                    if ui.button("Remove Step").clicked() {
                        if let Some(index) = app.chain.selected_step.take() {
                            if index < app.chain.steps.len() {
                                app.chain.steps.remove(index);
                                let removed = index as u32 + 1;
                                remap_inputs(&mut app.chain.steps, |number| {
                                    match number.cmp(&removed) {
                                        std::cmp::Ordering::Equal => None,
                                        std::cmp::Ordering::Greater => Some(number - 1),
                                        std::cmp::Ordering::Less => Some(number),
                                    }
                                });
                            }
                        }
                    }
                    if ui.button("Move Up").clicked() {
                        if let Some(index) = app.chain.selected_step {
                            if index > 0 {
                                app.chain.steps.swap(index - 1, index);
                                swap_numbers_in_inputs(&mut app.chain.steps, index);
                                app.chain.selected_step = Some(index - 1);
                            }
                        }
                    }
                    if ui.button("Move Down").clicked() {
                        if let Some(index) = app.chain.selected_step {
                            if index + 1 < app.chain.steps.len() {
                                app.chain.steps.swap(index, index + 1);
                                swap_numbers_in_inputs(&mut app.chain.steps, index + 1);
                                app.chain.selected_step = Some(index + 1);
                            }
                        }
                    }
                });
                let fixable = fixable_count(&app.chain.steps);
                if fixable > 0
                    && ui
                        .add_enabled(!running, egui::Button::new(format!("Fix all ({fixable})")))
                        .on_hover_text("Apply every one-click fix in the chain (see the warnings under each step).")
                        .clicked()
                {
                    let applied = fix_all(&mut app.chain.steps);
                    app.chain
                        .console
                        .push(format!("Fixed {applied} chain warning(s)."));
                }
            });

            if let Some(index) = app
                .chain
                .selected_step
                .filter(|index| *index < app.chain.steps.len())
            {
                ui.separator();
                step_editor(ui, app, index, running);
            }

            if running {
                let total = app.chain.step_total.max(1);
                let done = app.chain.step_done.min(total);
                let step_count = app.chain.steps.len();
                let text = if done == 0 {
                    format!(
                        "Step {}/{step_count} - loading the model (a missing image projector is \
                         downloaded first - this can take a while)...",
                        app.chain.step_index + 1
                    )
                } else {
                    format!(
                        "Step {}/{step_count} - image {done}/{total}",
                        app.chain.step_index + 1
                    )
                };
                // Overall progress across all steps.
                let overall = (app.chain.step_index * total + done) as f32
                    / (step_count.max(1) * total) as f32;
                if let Some(status) = crate::vllm_managed::starting_status() {
                    ui.colored_label(egui::Color32::YELLOW, status);
                }
                ui.add(egui::ProgressBar::new(overall).text(text));
            }
            if !app.chain.console.is_empty() {
                egui::ScrollArea::vertical()
                    .id_salt("chain_console")
                    .max_height(120.0)
                    .stick_to_bottom(true)
                    .show(ui, |ui| {
                        for line in &app.chain.console {
                            ui.label(line);
                        }
                    });
            }

            if app.chain.confirm_continue {
                ui.separator();
                ui.label(format!(
                    "Step {} failed for every image (see the console \
                     above). Continue with the next step anyway?",
                    app.chain.step_index + 1
                ));
                ui.horizontal(|ui| {
                    if ui.button("Yes").clicked() {
                        skip_failed_step(app);
                    }
                    if ui.button("No").clicked() {
                        app.chain.finish_run();
                        app.log("Model chain stopped after a failed step.");
                    }
                });
            }

            if app.chain.name_prompt_open {
                ui.separator();
                ui.label("Chain name");
                ui.add(egui::TextEdit::singleline(&mut app.chain.name_input).desired_width(200.0));
                ui.horizontal(|ui| {
                    if ui.button("OK").clicked() {
                        let name = app.chain.name_input.trim().to_string();
                        if !name.is_empty() {
                            let exists = app.settings.model_chains.contains_key(&name);
                            if !exists || app.chain.overwrite_ok {
                                app.settings
                                    .model_chains
                                    .insert(name.clone(), app.chain.steps.clone());
                                let _ =
                                    app.settings.save(&tg_core::settings::default_config_path());
                                app.chain.loaded_name = name.clone();
                                app.chain.chain_name = name;
                                app.chain.name_prompt_open = false;
                                app.chain.overwrite_ok = false;
                            } else {
                                app.chain.overwrite_ok = true;
                                app.chain.console.push(format!(
                                    "Chain \"{name}\" exists - press OK again to overwrite."
                                ));
                            }
                        }
                    }
                    if ui.button("Cancel").clicked() {
                        app.chain.name_prompt_open = false;
                        app.chain.overwrite_ok = false;
                    }
                });
            }

            if app.chain.delete_confirm {
                ui.separator();
                ui.label(format!(
                    "Delete the model chain \"{}\"?",
                    app.chain.chain_name
                ));
                ui.horizontal(|ui| {
                    if ui.button("Yes").clicked() {
                        app.settings.model_chains.remove(&app.chain.chain_name);
                        let _ = app.settings.save(&tg_core::settings::default_config_path());
                        app.chain.chain_name.clear();
                        app.chain.loaded_name.clear();
                        app.chain.delete_confirm = false;
                    }
                    if ui.button("No").clicked() {
                        app.chain.delete_confirm = false;
                    }
                });
            }

            ui.separator();
            ui.horizontal(|ui| {
                ui.add_enabled_ui(!app.chain.canceling && !app.caption_running, |ui| {
                    let label = if running { "Stop Chain" } else { "Run Chain" };
                    let hover = if running {
                        "Stop now. Continue Chain picks up from here."
                    } else {
                        "Start the chain from step 1."
                    };
                    if ui.button(label).on_hover_text(hover).clicked() {
                        if running {
                            stop_run(app);
                            app.log("Model chain stopped.");
                        } else if app.chain.steps.is_empty() {
                            app.chain
                                .console
                                .push("Add at least one step first.".to_string());
                        } else if app.visible_indices.is_empty() {
                            app.chain
                                .console
                                .push("Select at least one image first.".to_string());
                        } else if chain_targets(app).len() > 1 {
                            app.caption_confirm_show_alert =
                                app.settings.show_alert_when_captioning_finished;
                            app.caption_confirm_runs_chain = true;
                            app.caption_confirm_open = true;
                        } else {
                            begin_run(app);
                        }
                    }
                });
                if can_continue(app) {
                    let step = app.chain.resume.as_ref().map_or(0, |r| r.step_index);
                    if ui
                        .add_enabled(!app.caption_running, egui::Button::new("Continue Chain"))
                        .on_hover_text(format!(
                            "Carry on the stopped run at step {}, with the steps as \
                             they were when it started.",
                            step + 1
                        ))
                        .clicked()
                    {
                        continue_run(app);
                    }
                }
                ui.add_enabled_ui(!running, |ui| {
                    if ui.button("Close").clicked() {
                        close_clicked = true;
                    }
                });
            });
            });
        });
    if !is_open || close_clicked {
        app.chain.open = false;
        if app.chain.running {
            // Python closeEvent cancels the in-flight run.
            stop_run(app);
            app.log("Model chain stopped.");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn step(backend: &str, prompt: &str, position: &str) -> CaptionSettings {
        CaptionSettings {
            backend: backend.to_string(),
            prompt: prompt.to_string(),
            caption_position: position.to_string(),
            ..CaptionSettings::default()
        }
    }

    #[test]
    fn describe_step_truncates_and_flattens_prompt() {
        let long = "a very long prompt that keeps going and going past sixty characters easily\nsecond line";
        let described = describe_step(&step("remote", long, "Insert after last tag"), 2);
        assert!(described.starts_with("2. remote API (Insert after last tag) - \""));
        assert!(!described.contains('\n'));
        assert!(described.ends_with("...\""));
        // 60 chars of prompt + ellipsis.
        let quoted = described.split("\"").nth(1).unwrap();
        assert_eq!(quoted.chars().count(), 63);
        assert_eq!(
            describe_step(&step("wd_tagger", "", "Do not add to tags"), 1),
            "1. WD tagger (Do not add to tags)"
        );
    }

    #[test]
    fn transition_matrix_matches_python() {
        use ChainTransition::*;
        // canceled wins even when everything failed.
        assert_eq!(next_action(true, true, 0, 2), Finish);
        assert_eq!(next_action(true, false, 0, 2), Finish);
        // every image failed -> ask, even on the last step.
        assert_eq!(next_action(false, true, 1, 2), AskContinue);
        // normal advance / finish.
        assert_eq!(next_action(false, false, 0, 2), NextStep);
        assert_eq!(next_action(false, false, 1, 2), Finish);
    }

    #[test]
    fn step_label_names_the_model_without_position_or_prompt() {
        let mut local = step("local", "a prompt", "Overwrite all tags");
        local.local_model_path = "/models/Qwen3-VL-8B.gguf".into();
        assert_eq!(step_label(&local), "Qwen3-VL-8B");
        assert_eq!(
            step_label(&step("wd_tagger", "", "Do not add")),
            "WD tagger"
        );
        let mut remote = step("remote", "x", "Do not add");
        remote.api_model_name = "gemma-4".into();
        assert_eq!(step_label(&remote), "gemma-4");
        assert_eq!(step_label(&step("remote", "x", "Do not add")), "remote API");
        assert!(describe_step(&remote, 3).starts_with("3. gemma-4 (Do not add)"));
    }

    #[test]
    fn recording_pads_failed_steps_so_numbering_stays_aligned() {
        let image = PathBuf::from("/data/a.png");
        let mut map: HashMap<PathBuf, Vec<StepOutput>> = HashMap::new();
        // Step 1 failed for this image (nothing recorded), step 2 produced text.
        pad_to_step(map.entry(image.clone()).or_default(), 1);
        record_step_output(&mut map, &image, 1, "Qwen", "A cat.", false);
        let outputs = &map[&image];
        assert_eq!(outputs.len(), 2);
        assert_eq!(
            outputs[0],
            StepOutput {
                label: String::new(),
                text: String::new(),
                is_tags: false,
            }
        );
        assert_eq!(
            outputs[1],
            StepOutput {
                label: "Qwen".into(),
                text: "A cat.".into(),
                is_tags: false,
            }
        );
        // Recording a later step with no earlier record pads the gap too.
        record_step_output(&mut map, &image, 3, "Joy", "Cat, sitting.", false);
        let outputs = &map[&image];
        assert_eq!(outputs.len(), 4);
        assert!(outputs[2].text.is_empty());
        assert_eq!(outputs[3].text, "Cat, sitting.");
        // Re-recording the same step replaces it rather than appending.
        record_step_output(&mut map, &image, 1, "Qwen", "A cat sits.", false);
        assert_eq!(map[&image].len(), 4);
        assert_eq!(map[&image][1].text, "A cat sits.");
        // Another image is independent.
        record_step_output(&mut map, Path::new("/data/b.png"), 0, "WD", "1girl", true);
        assert_eq!(map[Path::new("/data/b.png")].len(), 1);
    }

    #[test]
    fn merged_captions_reach_a_later_step_prompt() {
        use tg_core::prompt_vars::replace_template_variables_with_steps;
        let image = PathBuf::from("/data/a.png");
        let mut map: HashMap<PathBuf, Vec<StepOutput>> = HashMap::new();
        record_step_output(&mut map, &image, 0, "WD tagger", "1girl, smile", true);
        pad_to_step(map.get_mut(&image).unwrap(), 1);
        record_step_output(&mut map, &image, 2, "JoyCaption", "A smiling girl.", false);
        let expanded = replace_template_variables_with_steps(
            tg_caption::prompt_templates::MERGE_PROMPT,
            &[],
            &image,
            &map[&image],
            &[],
        );
        assert!(expanded.contains("Tags 1 (WD tagger): 1girl, smile"));
        assert!(expanded.contains("Caption 3 (JoyCaption): A smiling girl."));
        assert!(!expanded.contains("{captions}"));
    }

    #[test]
    fn tags_to_prose_reads_the_tagger_output_even_when_it_is_not_written_to_the_file() {
        use tg_core::prompt_vars::replace_template_variables_with_steps;
        let image = PathBuf::from("/data/a.png");
        let mut map: HashMap<PathBuf, Vec<StepOutput>> = HashMap::new();
        // Step 1 is the WD tagger with "Do not add": the sidecar stays empty.
        record_step_output(&mut map, &image, 0, "WD tagger", "1girl, smile", true);
        let outputs = &map[&image];
        // Step 2 picks step 1 and uses the tags-to-prose recipe.
        let expanded = replace_template_variables_with_steps(
            tg_caption::prompt_templates::TAGS_TO_PROSE_PROMPT,
            &[],
            &image,
            outputs,
            &[1],
        );
        assert!(expanded.starts_with("These tags were produced by an image tagger: 1girl, smile"));
        // Step 2 picks no tagger output: the sidecar tags (none) are used.
        let unpicked = replace_template_variables_with_steps("[{tags}]", &[], &image, outputs, &[]);
        assert_eq!(unpicked, "[]");
    }

    #[test]
    fn trust_levels_default_to_medium_and_follow_renumbering() {
        let mut s = step("remote", "x", "Insert after last tag");
        assert_eq!(trust_level(&s, 1), 1);
        set_trust_level(&mut s, 2, 2);
        set_trust_level(&mut s, 1, 0);
        assert_eq!(trust_level(&s, 2), 2);
        set_trust_level(&mut s, 2, 1); // medium is not stored
        assert_eq!(s.input_trust.len(), 1);
        let mut steps = vec![s];
        remap_inputs(&mut steps, |n| if n == 1 { Some(3) } else { None });
        assert_eq!(trust_level(&steps[0], 3), 0);
        assert_eq!(steps[0].input_trust.len(), 1);
    }

    #[test]
    fn recipes_replace_or_append_to_a_template_prompt() {
        let template = "Describe the character in detail.";
        assert_eq!(apply_recipe(template, 0, false), RECIPES[0].1);
        let merged = apply_recipe(template, 0, true);
        assert!(merged.starts_with(template));
        assert!(merged.ends_with(RECIPES[0].2));
        // Appending twice does not duplicate the block.
        assert_eq!(apply_recipe(&merged, 0, true), merged);
        // An empty prompt gets the full recipe.
        assert_eq!(apply_recipe("  ", 1, true), RECIPES[1].1);
        let tags = apply_recipe(template, 1, true);
        assert!(tags.contains("{tags}"));
    }

    #[test]
    fn check_chain_confirms_a_working_tags_and_merge_chain() {
        let mut tag_to_prose = step(
            "remote",
            tg_caption::prompt_templates::TAGS_TO_PROSE_PROMPT,
            "Do not add to tags",
        );
        tag_to_prose.input_steps = vec![1];
        let mut merge = step(
            "remote",
            tg_caption::prompt_templates::MERGE_PROMPT,
            "Insert after last tag",
        );
        merge.input_steps = vec![2];
        let steps = vec![
            step("wd_tagger", "", "Do not add to tags"),
            tag_to_prose,
            merge,
        ];
        let hints = check_chain(&steps);
        assert!(hints.iter().flatten().all(|hint| !hint.warn), "{hints:?}");
        assert_eq!(hints[1][0].text, "Reads the tags of step(s) 1.");
        assert_eq!(hints[2][0].text, "Merges the captions of step(s) 2.");
        assert!(chain_warnings(&steps).is_empty());
    }

    #[test]
    fn check_chain_flags_broken_setups() {
        let mut no_tagger = step("remote", "Use {tags}", "Insert after last tag");
        no_tagger.input_steps = vec![1];
        let mut unused = step("remote", "Describe it.", "Insert after last tag");
        unused.input_steps = vec![1];
        let steps = vec![
            step(
                "remote",
                "Look at {captions} and {step2}",
                "Do not add to tags",
            ),
            no_tagger,
            unused,
        ];
        let hints = check_chain(&steps);
        let first: Vec<&str> = hints[0].iter().map(|h| h.text.as_str()).collect();
        assert!(first
            .iter()
            .any(|t| t.starts_with("The first step has no earlier")));
        assert!(first.iter().any(|t| t.contains("no later step reads it")));
        assert!(hints[1]
            .iter()
            .any(|h| h.warn && h.text.contains("none of the picked steps is a tagger")));
        assert!(hints[2]
            .iter()
            .any(|h| h.warn && h.text.contains("never uses {captions}")));
    }

    #[test]
    fn one_click_fixes_clear_their_warnings() {
        let mut no_tagger = step("remote", "Use {tags}", "Insert after last tag");
        no_tagger.input_steps = vec![2];
        let mut unused = step("remote", "Describe it.", "Insert after last tag");
        unused.input_steps = vec![1];
        let mut steps = vec![
            step("wd_tagger", "", "Do not add to tags"),
            step("remote", "Describe.", "Do not add to tags"),
            no_tagger,
            unused,
        ];
        for round in 0..3 {
            let mut applied = false;
            for index in 0..steps.len() {
                let fix = check_chain(&steps)[index]
                    .iter()
                    .find_map(|hint| hint.fix.clone());
                if let Some(fix) = fix {
                    apply_fix(&mut steps, index, &fix);
                    applied = true;
                }
            }
            assert!(applied || round > 0);
        }
        let leftover: Vec<String> = chain_warnings(&steps);
        assert!(leftover.is_empty(), "{leftover:?}");
        assert_eq!(steps[2].input_steps, vec![1, 2]);
        assert!(steps[3].prompt.contains("{tags}"));
    }

    #[test]
    fn fix_all_repairs_the_whole_chain_in_one_go() {
        let mut no_tagger = step("remote", "Use {tags}", "Insert after last tag");
        no_tagger.input_steps = vec![2];
        let mut unused = step("remote", "Describe it.", "Do not add to tags");
        unused.input_steps = vec![1];
        let mut steps = vec![
            step("wd_tagger", "", "Do not add to tags"),
            step("remote", "Describe.", "Do not add to tags"),
            no_tagger,
            unused,
        ];
        assert!(fixable_count(&steps) > 0);
        assert!(fix_all(&mut steps) > 0);
        assert_eq!(fixable_count(&steps), 0);
        assert!(
            chain_warnings(&steps).is_empty(),
            "{:?}",
            chain_warnings(&steps)
        );
    }

    #[test]
    fn describe_step_shows_picked_inputs() {
        let mut picked = step("remote", "x", "Insert after last tag");
        picked.input_steps = vec![1, 3];
        assert_eq!(
            describe_step(&picked, 4),
            "4. remote API (Insert after last tag) [uses 1,3] - \"x\""
        );
        let plain = step("wd_tagger", "", "Do not add to tags");
        assert_eq!(
            describe_step(&plain, 1),
            "1. WD tagger (Do not add to tags)"
        );
    }

    #[test]
    fn toggling_inputs_keeps_them_sorted_and_unique() {
        let mut inputs = Vec::new();
        toggle_input(&mut inputs, 3, true);
        toggle_input(&mut inputs, 1, true);
        toggle_input(&mut inputs, 3, true);
        assert_eq!(inputs, vec![1, 3]);
        toggle_input(&mut inputs, 1, false);
        assert_eq!(inputs, vec![3]);
        toggle_input(&mut inputs, 3, false);
        // Unticking everything is the default: all earlier steps.
        assert!(inputs.is_empty());
    }

    #[test]
    fn picks_of_a_later_or_own_step_are_reported() {
        let mut second = step("remote", "x", "Insert after last tag");
        second.input_steps = vec![1, 2, 3];
        let mut first = step("wd_tagger", "", "Do not add to tags");
        first.input_steps = vec![1];
        let steps = [first, second, step("remote", "y", "Insert after last tag")];
        assert_eq!(invalid_inputs(&steps), vec![(1, 1), (2, 2), (2, 3)]);
        assert!(invalid_inputs(&[step("remote", "x", "Insert after last tag")]).is_empty());
    }

    #[test]
    fn reordering_and_removing_steps_keeps_picks_on_the_same_steps() {
        let mut a = step("wd_tagger", "", "Do not add to tags");
        let mut b = step("remote", "b", "Do not add to tags");
        let mut c = step("remote", "c", "Insert after last tag");
        b.input_steps = vec![1];
        c.input_steps = vec![1, 2];
        let mut steps = vec![a.clone(), b.clone(), c.clone()];
        // Move step 2 up: its pick of step 1 becomes a pick of step 2 (itself).
        steps.swap(0, 1);
        swap_numbers_in_inputs(&mut steps, 1);
        assert_eq!(steps[0].input_steps, vec![2]); // moved step now reads itself
        assert_eq!(steps[2].input_steps, vec![1, 2]); // unchanged numbers still swapped
                                                      // Remove the first step: picks of it vanish and later numbers shift down.
        a.input_steps.clear();
        let mut steps = vec![a, b, c];
        steps.remove(0);
        remap_inputs(&mut steps, |number| match number.cmp(&1) {
            std::cmp::Ordering::Equal => None,
            std::cmp::Ordering::Greater => Some(number - 1),
            std::cmp::Ordering::Less => Some(number),
        });
        assert!(steps[0].input_steps.is_empty());
        assert_eq!(steps[1].input_steps, vec![1]);
    }

    /// A fake chat-completions server: answers "caption N" after `delay`.
    fn fake_server(delay: std::time::Duration) -> String {
        use std::io::{BufRead, BufReader, Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            for (number, stream) in listener.incoming().enumerate() {
                let Ok(mut stream) = stream else { return };
                std::thread::spawn(move || {
                    let mut reader = BufReader::new(stream.try_clone().unwrap());
                    let mut length = 0;
                    loop {
                        let mut line = String::new();
                        if reader.read_line(&mut line).unwrap_or(0) == 0 {
                            return;
                        }
                        let line = line.to_ascii_lowercase();
                        if let Some(value) = line.strip_prefix("content-length:") {
                            length = value.trim().parse().unwrap();
                        }
                        if line == "\r\n" {
                            break;
                        }
                    }
                    let mut body = vec![0; length];
                    reader.read_exact(&mut body).unwrap();
                    std::thread::sleep(delay);
                    let reply = format!(
                        r#"{{"choices":[{{"message":{{"content":"caption {number}"}}}}]}}"#
                    );
                    let _ = write!(
                        stream,
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
                         Content-Length: {}\r\nConnection: close\r\n\r\n{reply}",
                        reply.len()
                    );
                });
            }
        });
        url
    }

    /// An app with three images open and a two-step chain on `url`.
    fn chain_app(folder: &Path, resume_file: &Path, url: &str) -> TagGuiApp {
        for name in ["a.png", "b.png", "c.png"] {
            image::RgbImage::new(4, 4).save(folder.join(name)).unwrap();
        }
        let mut app = TagGuiApp::new(tg_core::settings::Settings::default());
        app.open_folder(folder.to_path_buf());
        app.selected = None;
        app.chain.resume_path = Some(resume_file.to_path_buf());
        app.chain.resume_loaded = true;
        let step = |prompt: &str| CaptionSettings {
            backend: "remote".to_string(),
            api_base_url: url.to_string(),
            api_model_name: "fake".to_string(),
            prompt: prompt.to_string(),
            caption_position: "Insert after last tag".to_string(),
            batch_size: 1,
            ..CaptionSettings::default()
        };
        app.chain.steps = vec![step("first"), step("then {step1}")];
        app
    }

    fn poll_until(app: &mut TagGuiApp, mut reached: impl FnMut(&TagGuiApp) -> bool) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        while !reached(app) {
            assert!(std::time::Instant::now() < deadline, "chain run timed out");
            std::thread::sleep(std::time::Duration::from_millis(5));
            poll(app);
        }
    }

    #[test]
    fn a_stopped_chain_continues_where_it_stopped() {
        let dir = tempfile::tempdir().unwrap();
        let resume_file = dir.path().join("resume.toml");
        let url = fake_server(std::time::Duration::from_millis(150));
        let mut app = chain_app(dir.path(), &resume_file, &url);
        begin_run(&mut app);
        poll_until(&mut app, |app| app.chain.step_done == 1);
        stop_run(&mut app);
        assert!(!app.chain.running);
        assert!(can_continue(&app));
        let saved = ChainResume::load(&resume_file).unwrap();
        assert_eq!(saved.step_index, 0);
        assert_eq!(saved.images.iter().filter(|image| image.done).count(), 1);
        assert_eq!(app.images[0].tags.len(), 1);
        assert!(app.images[1].tags.is_empty());

        // As after a restart: only the file is left.
        let mut app = chain_app(dir.path(), &resume_file, &url);
        app.chain.steps.clear();
        app.chain.resume_loaded = false;
        app.chain.load_resume();
        continue_run(&mut app);
        assert!(app.chain.running);
        assert_eq!((app.chain.step_done, app.chain.step_total), (1, 3));
        poll_until(&mut app, |app| !app.chain.running);
        // One caption per step per image: nothing redone, nothing skipped.
        for image in &app.images {
            assert_eq!(image.tags.len(), 2, "{:?}", image.path);
        }
        assert!(!can_continue(&app));
        assert!(!resume_file.exists());
    }

    #[test]
    fn continue_is_offered_only_for_the_folder_of_the_run() {
        let dir = tempfile::tempdir().unwrap();
        let other = tempfile::tempdir().unwrap();
        let resume_file = dir.path().join("resume.toml");
        let url = fake_server(std::time::Duration::from_millis(100));
        let mut app = chain_app(dir.path(), &resume_file, &url);
        begin_run(&mut app);
        // Opening another folder stops the run instead of captioning it.
        app.open_folder(other.path().to_path_buf());
        poll(&mut app);
        assert!(!app.chain.running);
        assert!(!can_continue(&app));
        app.open_folder(dir.path().to_path_buf());
        assert!(can_continue(&app));
    }
}
