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

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::thread::JoinHandle;

use tg_core::prompt_vars::StepOutput;
use tg_core::settings::CaptionSettings;
use tg_core::tags::CaptionPosition;

use crate::app::{CaptionResult, TagGuiApp};
use crate::presets::pluralize;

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
        self.running = false;
        self.canceling = false;
    }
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
    let mut description = format!("{number}. {model} ({})", step.caption_position);
    if !prompt.is_empty() {
        description.push_str(&format!(" - \"{prompt}\""));
    }
    description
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
        });
    }
}

/// Record the caption step `step_index` (0-based) produced for an image.
pub fn record_step_output(
    map: &mut HashMap<PathBuf, Vec<StepOutput>>,
    path: &Path,
    step_index: usize,
    label: &str,
    text: &str,
) {
    let outputs = map.entry(path.to_path_buf()).or_default();
    pad_to_step(outputs, step_index);
    let entry = StepOutput {
        label: label.to_string(),
        text: text.to_string(),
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

/// Snapshot the visible images and begin at step 0 (called after the
/// multi-image confirmation, or directly for a single image).
pub fn begin_run(app: &mut TagGuiApp) {
    // The multi-selection if there is one, else the visible images (the
    // "skip tagged" option does not apply: later steps need tagged images).
    let indices: Vec<usize> = if app.multi_selected.len() > 1 {
        app.visible_indices
            .iter()
            .copied()
            .filter(|index| app.multi_selected.contains(index))
            .collect()
    } else {
        app.visible_indices.clone()
    };
    let targets: Vec<(usize, PathBuf)> = indices
        .into_iter()
        .map(|index| (index, app.images[index].path.clone()))
        .collect();
    if app.settings.backup_before_caption_run {
        let target_indices: Vec<usize> = targets.iter().map(|(index, _)| *index).collect();
        app.backup_captions_before_run(&target_indices);
    }
    let state = &mut app.chain;
    state.targets = targets;
    state.step_index = 0;
    state.step_outputs.clear();
    state.console.clear();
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
    let image_count = app.chain.targets.len();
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
    let targets = app.chain.targets.clone();
    let cancel = app.chain.cancel.clone();
    let separator = app.settings.effective_tag_separator();
    let (sender, receiver) = mpsc::channel();
    let state = &mut app.chain;
    // Every image now has an output slot for each finished step, so an
    // image that failed earlier still lines up with the step numbers.
    for (_, path) in &targets {
        pad_to_step(
            state.step_outputs.entry(path.clone()).or_default(),
            state.step_index,
        );
    }
    let step_outputs = Arc::new(state.step_outputs.clone());
    state.receiver = Some(receiver);
    state.workers.clear();
    state.step_failed = 0;
    state.step_done = 0;
    state.step_total = targets.len();
    match crate::runner::spawn_caption_run(
        crate::runner::RunOptions {
            settings: &settings,
            prompt: None,
            tag_separator: &separator,
            targets,
            // Reuse the loaded model for the next step; the last step frees it.
            keep_models_loaded: state.step_index + 1 < state.steps.len(),
            step_outputs: Some(step_outputs),
        },
        cancel,
        sender,
    ) {
        Ok(started) => state.workers = started.workers,
        Err(message) => {
            let number = state.step_index + 1;
            state.console.push(format!("[Step {number}] {message}"));
            state.finish_run();
        }
    }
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
    let receiver = app.chain.receiver.take();
    if let Some(receiver) = receiver {
        let mut results = Vec::new();
        while let Ok(result) = receiver.try_recv() {
            results.push(result);
        }
        app.chain.receiver = Some(receiver);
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
                        );
                    }
                    // Each step applies its own caption position (e.g. step 1
                    // "Overwrite all tags"), not the main panel's setting.
                    let position = step
                        .as_ref()
                        .and_then(|step| CaptionPosition::from_str_opt(&step.caption_position))
                        .unwrap_or(app.caption_position);
                    app.apply_caption_at(result.index, &caption, position);
                }
                (None, Some(error)) => {
                    app.chain.step_failed += 1;
                    app.chain.console.push(format!("[Step {number}] {error}"));
                }
                (None, None) => {}
            }
        }
    }
    if app.chain.confirm_continue {
        return;
    }
    let done = !app.chain.workers.is_empty()
        && app.chain.workers.iter().all(|handle| handle.is_finished());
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
            app.log("Model chain finished.");
        }
        ChainTransition::AskContinue => app.chain.confirm_continue = true,
        ChainTransition::NextStep => {
            app.chain.step_index += 1;
            start_step(app);
        }
    }
}

pub fn window(ctx: &egui::Context, app: &mut TagGuiApp) {
    if !app.chain.open {
        return;
    }
    ctx.request_repaint_after(std::time::Duration::from_millis(200));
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
                            for (index, step) in app.chain.steps.iter().enumerate() {
                                let selected = app.chain.selected_step == Some(index);
                                if ui
                                    .add_enabled(
                                        !running,
                                        egui::Button::selectable(
                                            selected,
                                            describe_step(step, index + 1),
                                        ),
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

            ui.horizontal(|ui| {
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
                                app.chain.steps[index] =
                                    crate::presets::capture_caption_settings(app);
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
                            }
                        }
                    }
                    if ui.button("Move Up").clicked() {
                        if let Some(index) = app.chain.selected_step {
                            if index > 0 {
                                app.chain.steps.swap(index - 1, index);
                                app.chain.selected_step = Some(index - 1);
                            }
                        }
                    }
                    if ui.button("Move Down").clicked() {
                        if let Some(index) = app.chain.selected_step {
                            if index + 1 < app.chain.steps.len() {
                                app.chain.steps.swap(index, index + 1);
                                app.chain.selected_step = Some(index + 1);
                            }
                        }
                    }
                });
            });

            ui.horizontal(|ui| {
                ui.add_enabled_ui(!running, |ui| {
                    if ui
                        .button("Use merge prompt")
                        .on_hover_text(
                            "Fills the prompt box with a prompt for a final step that merges \
                             the captions from all earlier steps. Earlier steps can use 'Do not \
                             add' as their caption position so only the final caption is saved.",
                        )
                        .clicked()
                    {
                        app.caption_prompt = tg_caption::prompt_templates::MERGE_PROMPT.to_string();
                    }
                    if ui
                        .button("Use tags-to-prose prompt")
                        .on_hover_text(
                            "Fills the prompt box with a prompt that turns the WD tagger's tags \
                             ({tags}) into a natural-language description. Use it in a step after \
                             a WD tagger step, with 'Overwrite all tags' as its caption position.",
                        )
                        .clicked()
                    {
                        app.caption_prompt =
                            tg_caption::prompt_templates::TAGS_TO_PROSE_PROMPT.to_string();
                    }
                });
            });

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
                        app.chain.confirm_continue = false;
                        app.chain.finish_run();
                        app.chain.running = true;
                        app.chain.step_index += 1;
                        start_step(app);
                    }
                    if ui.button("No").clicked() {
                        app.chain.confirm_continue = false;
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
                    let label = if running { "Cancel Chain" } else { "Run Chain" };
                    if ui.button(label).clicked() {
                        if running {
                            // Python cancel_current_run: flag the threads,
                            // finish immediately; late signals ignored.
                            app.chain.cancel.store(true, Ordering::Relaxed);
                            app.chain.finish_run();
                            app.log("Model chain canceled.");
                        } else if app.chain.steps.is_empty() {
                            app.chain
                                .console
                                .push("Add at least one step first.".to_string());
                        } else if app.visible_indices.is_empty() {
                            app.chain
                                .console
                                .push("Select at least one image first.".to_string());
                        } else if app.visible_indices.len() > 1 {
                            app.caption_confirm_show_alert =
                                app.settings.show_alert_when_captioning_finished;
                            app.caption_confirm_runs_chain = true;
                            app.caption_confirm_open = true;
                        } else {
                            begin_run(app);
                        }
                    }
                });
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
            app.chain.cancel.store(true, Ordering::Relaxed);
            app.chain.finish_run();
            app.log("Model chain canceled.");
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
        record_step_output(&mut map, &image, 1, "Qwen", "A cat.");
        let outputs = &map[&image];
        assert_eq!(outputs.len(), 2);
        assert_eq!(
            outputs[0],
            StepOutput {
                label: String::new(),
                text: String::new()
            }
        );
        assert_eq!(
            outputs[1],
            StepOutput {
                label: "Qwen".into(),
                text: "A cat.".into()
            }
        );
        // Recording a later step with no earlier record pads the gap too.
        record_step_output(&mut map, &image, 3, "Joy", "Cat, sitting.");
        let outputs = &map[&image];
        assert_eq!(outputs.len(), 4);
        assert!(outputs[2].text.is_empty());
        assert_eq!(outputs[3].text, "Cat, sitting.");
        // Re-recording the same step replaces it rather than appending.
        record_step_output(&mut map, &image, 1, "Qwen", "A cat sits.");
        assert_eq!(map[&image].len(), 4);
        assert_eq!(map[&image][1].text, "A cat sits.");
        // Another image is independent.
        record_step_output(&mut map, Path::new("/data/b.png"), 0, "WD", "1girl");
        assert_eq!(map[Path::new("/data/b.png")].len(), 1);
    }

    #[test]
    fn merged_captions_reach_a_later_step_prompt() {
        use tg_core::prompt_vars::replace_template_variables_with_steps;
        let image = PathBuf::from("/data/a.png");
        let mut map: HashMap<PathBuf, Vec<StepOutput>> = HashMap::new();
        record_step_output(&mut map, &image, 0, "WD tagger", "1girl, smile");
        pad_to_step(map.get_mut(&image).unwrap(), 1);
        record_step_output(&mut map, &image, 2, "JoyCaption", "A smiling girl.");
        let expanded = replace_template_variables_with_steps(
            tg_caption::prompt_templates::MERGE_PROMPT,
            &[],
            &image,
            &map[&image],
        );
        assert!(expanded.contains("Caption 1 (WD tagger): 1girl, smile"));
        assert!(expanded.contains("Caption 3 (JoyCaption): A smiling girl."));
        assert!(!expanded.contains("{captions}"));
    }
}
