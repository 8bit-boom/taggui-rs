//! Compare Prompts dialog. Port of `dialogs/prompt_comparison_dialog.py`.
//!
//! Captions a few selected images with two different prompts (A/B) without
//! applying the captions, and shows the outputs side by side. Runs the same
//! backend machinery as normal captioning, but results are only collected
//! into the table — the image list model is never modified and no undo
//! stack entry is created.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::thread;

use crate::app::{CaptionResult, TagGuiApp};

#[derive(Default)]
pub struct CompareState {
    pub open: bool,
    pub prompt_a: String,
    pub prompt_b: String,
    pub image_count: i32,
    /// Running A then B sequentially (mirrors `prompt_index`).
    pub running: bool,
    pub canceling: bool,
    cancel: Arc<AtomicBool>,
    receiver: Option<Receiver<CaptionResult>>,
    /// Worker threads for the current prompt run; the run is finished
    /// once all of them have returned (join succeeds without blocking).
    workers: Vec<thread::JoinHandle<()>>,
    /// False while Prompt A runs, true once it finished and B runs
    /// (mirrors Python's `prompt_index`).
    pending_a: bool,
    /// {(row): [caption A, caption B]} — sorted by row when displayed,
    /// like Python's `sorted(self.captions.items(), key=row)`.
    captions: BTreeMap<usize, [String; 2]>,
    console: Vec<String>,
    show_results: bool,
}

pub fn sample_indices(app: &TagGuiApp, count: i32) -> Vec<(usize, PathBuf)> {
    // Python uses the image-list selection order; the Rust GUI has a
    // single selection, so start from it and fill up with the following
    // visible images ("Images (first selected)").
    if app.multi_selected.len() > 1 {
        return app
            .multi_selected
            .iter()
            .take(count.max(1) as usize)
            .map(|&index| (index, app.images[index].path.clone()))
            .collect();
    }
    let start = app.selected.unwrap_or(0);
    let position = app
        .visible_indices
        .iter()
        .position(|&index| index == start)
        .unwrap_or(0);
    app.visible_indices[position..]
        .iter()
        .take(count.max(1) as usize)
        .map(|&index| (index, app.images[index].path.clone()))
        .collect()
}

/// Start one backend run for the current prompt through the shared
/// snapshot runner; results arrive on the dialog's own channel and are
/// collected into the table only (never applied).
fn start_next_run(app: &mut TagGuiApp) {
    // Snapshot everything needed before touching app.compare, to keep the
    // borrow checker happy (app is borrowed mutably for the state below).
    let prompt = if app.compare.pending_a {
        app.compare.prompt_a.clone()
    } else {
        app.compare.prompt_b.clone()
    };
    let targets = sample_indices(app, app.compare.image_count);
    let cancel = app.compare.cancel.clone();
    let mut settings = crate::presets::capture_caption_settings(app);
    settings.prompt = prompt;
    let separator = app.settings.effective_tag_separator();

    let (sender, receiver) = mpsc::channel();
    let state = &mut app.compare;
    state.workers.clear();
    state.receiver = Some(receiver);
    match crate::runner::spawn_caption_run(
        crate::runner::RunOptions {
            settings: &settings,
            prompt: None,
            tag_separator: &separator,
            targets,
            keep_models_loaded: false,
            step_outputs: None,
            vllm: &app.settings.vllm,
        },
        cancel,
        sender,
    ) {
        Ok(started) => {
            state.console.extend(started.log_lines);
            state.workers = started.workers;
        }
        Err(message) => {
            state.console.push(message);
            state.running = false;
            state.canceling = false;
            state.show_results = true;
        }
    }
}

/// Open the dialog (fresh defaults per Python `__init__`).
pub fn open(app: &mut TagGuiApp) {
    let state = &mut app.compare;
    state.open = true;
    state.running = false;
    state.canceling = false;
    state.show_results = false;
    state.captions.clear();
    state.console.clear();
    state.prompt_a = app.caption_prompt.clone();
    // Python: min(5, max(1, len(selected))). The Rust grid has a single
    // selection, so this is 1 with a selection and the spin-box minimum
    // otherwise; the user raises it from there.
    state.image_count = if app.selected.is_some() { 1 } else { 5 };
}

fn poll(app: &mut TagGuiApp) {
    let state = &mut app.compare;
    if !state.running {
        return;
    }
    let Some(receiver) = state.receiver.as_ref() else {
        return;
    };
    let mut events = Vec::new();
    while let Ok(event) = receiver.try_recv() {
        events.push(event);
    }
    for event in events {
        match (event.caption, event.error) {
            (Some(caption), _) => {
                let slot = state
                    .captions
                    .entry(event.index)
                    .or_insert_with(|| [String::new(), String::new()]);
                let column = if state.pending_a { 0 } else { 1 };
                slot[column] = caption;
            }
            (None, Some(error)) => {
                // update_console_text_edit: skip blank lines.
                let trimmed = error.trim().to_owned();
                if !trimmed.is_empty() {
                    state.console.push(trimmed);
                }
            }
            (None, None) => {}
        }
    }
    // run_finished: once every worker of the current prompt run has
    // returned, advance A -> B or finish. Workers are never joined while
    // still running, so try_join-style polling via a shared counter would
    // need extra plumbing; instead check `is_finished` (Rust >= 1.64...
    // not available on JoinHandle before 1.79? It is: thread::JoinHandle::
    // is_finished stabilized in 1.64).
    if state.workers.iter().all(|handle| handle.is_finished()) {
        for handle in state.workers.drain(..) {
            let _ = handle.join();
        }
        if state.pending_a {
            state.pending_a = false;
            start_next_run(app);
        } else {
            state.running = false;
            state.canceling = false;
            state.show_results = true;
        }
    }
}

pub fn window(ctx: &egui::Context, app: &mut TagGuiApp) {
    if !app.compare.open {
        return;
    }
    ctx.request_repaint_after(std::time::Duration::from_millis(200));
    let mut is_open = app.compare.open;
    crate::layout::constrain(egui::Window::new("Compare Prompts"), ctx, 720.0)
        .id(egui::Id::new("compare_prompts"))
        .open(&mut is_open)
        .show(ctx, |ui| {
            egui::ScrollArea::both()
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    poll(app);
                    let state = &mut app.compare;
                    let running = state.running;

                    ui.horizontal(|ui| {
                        ui.label("Prompt A");
                    });
                    ui.add(
                        egui::TextEdit::multiline(&mut state.prompt_a)
                            .desired_rows(3)
                            .desired_width(f32::INFINITY),
                    );
                    ui.label("Prompt B");
                    ui.add(
                        egui::TextEdit::multiline(&mut state.prompt_b)
                            .hint_text("Enter a second prompt to compare against")
                            .desired_rows(3)
                            .desired_width(f32::INFINITY),
                    );
                    ui.horizontal(|ui| {
                        ui.label("Images (first selected)");
                        ui.add_enabled_ui(!running, |ui| {
                            ui.add(egui::DragValue::new(&mut state.image_count).range(1..=100));
                        });
                    });
                    ui.separator();

                    // Buttons.
                    let start_clicked = ui
                        .horizontal(|ui| {
                            let button_label = if running && state.canceling {
                                "Canceling..."
                            } else if running {
                                "Cancel Comparison"
                            } else {
                                "Start Comparison"
                            };
                            let start_clicked = ui
                                .add_enabled(!state.canceling, egui::Button::new(button_label))
                                .clicked();
                            ui.add_enabled_ui(!running, |ui| {
                                if ui.button("Close").clicked() {
                                    state.open = false;
                                }
                            });
                            start_clicked
                        })
                        .inner;
                    if start_clicked {
                        let state = &mut app.compare;
                        if state.running {
                            // cancel_current_run: signal cancel, then finish up
                            // immediately like the Python dialog does (late
                            // signals are ignored because we stop polling).
                            state.cancel.store(true, Ordering::Relaxed);
                            state.running = false;
                            state.canceling = false;
                            state.workers.clear();
                            state.receiver = None;
                            state.show_results = true;
                        } else if app.visible_indices.is_empty() {
                            // QMessageBox: "Select at least one image first."
                            state
                                .console
                                .push("Select at least one image first.".to_owned());
                        } else if state.prompt_b.trim().is_empty() {
                            // QMessageBox: "Enter a second prompt to compare against."
                            state
                                .console
                                .push("Enter a second prompt to compare against.".to_owned());
                        } else {
                            state.captions.clear();
                            state.console.clear();
                            state.show_results = false;
                            state.cancel = Arc::new(AtomicBool::new(false));
                            state.receiver = None;
                            state.pending_a = true;
                            state.running = true;
                            state.canceling = false;
                            start_next_run(app);
                        }
                    }
                    let state = &mut app.compare;

                    // Console (hidden until a run starts, like the Qt version).
                    if !state.console.is_empty() {
                        ui.separator();
                        egui::ScrollArea::vertical()
                            .id_salt("compare_console")
                            .max_height(90.0)
                            .auto_shrink([false, false])
                            .show(ui, |ui| {
                                for line in &state.console {
                                    ui.label(line);
                                }
                            });
                    }

                    // Results table.
                    if state.show_results {
                        ui.separator();
                        egui::Grid::new("compare_results").show(ui, |ui| {
                            ui.strong("Image");
                            ui.strong("Prompt A");
                            ui.strong("Prompt B");
                            ui.end_row();
                            for (row, captions) in &state.captions {
                                let name = app
                                    .images
                                    .get(*row)
                                    .map(|image| {
                                        image
                                            .path
                                            .file_name()
                                            .unwrap_or_default()
                                            .to_string_lossy()
                                            .into_owned()
                                    })
                                    .unwrap_or_default();
                                ui.label(name);
                                ui.label(&captions[0]);
                                ui.label(&captions[1]);
                                ui.end_row();
                            }
                        });
                    }
                });
        });
    app.compare.open = is_open;
}
