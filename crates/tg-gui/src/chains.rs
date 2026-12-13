//! Model Chains dialog, port of `dialogs/model_chain_dialog.py`: run a
//! sequence of captioning passes (each a full Auto-Captioner settings
//! snapshot) over the same images, one step after another. Every step's
//! captions are applied (so a later step's prompt can use `{tags}`).
//!
//! The runner drives the normal captioning machinery: it loads a step's
//! settings into the form, starts a run restricted to the chain's images,
//! and advances when the run finishes. The user's own form settings are
//! restored when the chain ends.

use tg_core::settings::CaptionSettings;

use crate::app::TagGuiApp;
use crate::presets::{apply_caption_settings, capture_caption_settings, persist};

#[derive(Default)]
pub struct ChainState {
    pub open: bool,
    pub steps: Vec<CaptionSettings>,
    pub active_name: String,
    pub selected_step: Option<usize>,
    pub name_input: String,
    pub overwrite_ok: bool,
    pub delete_confirm: bool,
    pub console: Vec<String>,
    // Run state.
    pub running: bool,
    pub step_index: usize,
    /// True once the current step's captioning run has actually started.
    pub step_started: bool,
    pub targets: Vec<usize>,
    pub saved_form: Option<CaptionSettings>,
}

/// `describe_step`.
pub fn describe_step(step: &CaptionSettings, number: usize) -> String {
    let prompt = step.prompt.trim().replace('\n', " ");
    let prompt: String = if prompt.chars().count() > 60 {
        format!("{}...", prompt.chars().take(60).collect::<String>())
    } else {
        prompt
    };
    let model = match step.backend.as_str() {
        "local" => file_name(&step.local_model_path),
        "wd_tagger" => format!("WD Tagger {}", file_name(&step.wd_model_path)),
        _ => format!(
            "Remote {}",
            if step.api_model_name.is_empty() {
                "(auto model)"
            } else {
                &step.api_model_name
            }
        ),
    };
    let mut description = format!("{number}. {model} ({})", step.caption_position);
    if !prompt.is_empty() && step.backend != "wd_tagger" {
        description.push_str(&format!(" - \"{prompt}\""));
    }
    description
}

fn file_name(path: &str) -> String {
    std::path::Path::new(path)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .filter(|n| !n.is_empty())
        .unwrap_or_else(|| "(no model)".into())
}

pub fn open(app: &mut TagGuiApp) {
    app.chains.open = true;
}

/// Move step `row` by `direction`; returns the new row when moved.
pub fn move_step(steps: &mut [CaptionSettings], row: usize, direction: isize) -> Option<usize> {
    let new_row = row as isize + direction;
    if new_row < 0 || new_row as usize >= steps.len() {
        return None;
    }
    steps.swap(row, new_row as usize);
    Some(new_row as usize)
}

fn start_chain(app: &mut TagGuiApp) {
    if app.caption_running {
        app.log("Wait for the current captioning run to finish first.");
        return;
    }
    if app.chains.steps.is_empty() {
        app.log("Model Chains: add at least one step first.");
        return;
    }
    let targets = app.selection_targets();
    if targets.is_empty() {
        app.log("Model Chains: select at least one image first.");
        return;
    }
    app.chains.saved_form = Some(capture_caption_settings(app));
    app.chains.targets = targets;
    app.chains.console.clear();
    app.chains.step_index = 0;
    app.chains.running = true;
    start_step(app);
}

fn start_step(app: &mut TagGuiApp) {
    let index = app.chains.step_index;
    let mut step = app.chains.steps[index].clone();
    // A step's test-run pause has nowhere to surface during a chain.
    step.test_run_count = 0;
    apply_caption_settings(app, &step);
    app.caption_targets_override = Some(app.chains.targets.clone());
    let line = format!("[Step {}] started", index + 1);
    app.chains.console.push(line);
    app.chains.step_started = false;
    app.start_captioning();
    if app.caption_running {
        app.chains.step_started = true;
    } else {
        app.chains
            .console
            .push(format!("[Step {}] could not start (see log)", index + 1));
        finish(app);
    }
}

fn finish(app: &mut TagGuiApp) {
    app.chains.running = false;
    app.chains.step_started = false;
    app.caption_targets_override = None;
    if let Some(saved) = app.chains.saved_form.take() {
        apply_caption_settings(app, &saved);
    }
}

/// Advance the chain when a step's run has finished. Called every frame.
pub fn poll(app: &mut TagGuiApp) {
    if !app.chains.running || !app.chains.step_started || app.caption_running {
        return;
    }
    let step = app.chains.step_index + 1;
    if app
        .caption_cancel
        .load(std::sync::atomic::Ordering::Relaxed)
    {
        app.chains.console.push(format!("[Step {step}] canceled"));
        finish(app);
        return;
    }
    let failed = app.caption_failures.len();
    if failed > 0 && failed >= app.caption_done_count {
        app.chains.console.push(format!(
            "[Step {step}] failed for every image - chain stopped"
        ));
        finish(app);
        return;
    }
    app.chains.console.push(format!(
        "[Step {step}] done ({} images, {failed} failed)",
        app.caption_done_count
    ));
    app.chains.step_index += 1;
    if app.chains.step_index < app.chains.steps.len() {
        start_step(app);
    } else {
        app.chains.console.push("Chain finished.".to_string());
        finish(app);
    }
}

pub fn window(ctx: &egui::Context, app: &mut TagGuiApp) {
    poll(app);
    if !app.chains.open {
        return;
    }
    let mut state = std::mem::take(&mut app.chains);
    let mut open = true;
    egui::Window::new("Model Chains")
        .open(&mut open)
        .default_width(520.0)
        .show(ctx, |ui| {
            chain_picker(ui, app, &mut state);
            ui.separator();
            for (i, step) in state.steps.iter().enumerate() {
                let selected = state.selected_step == Some(i);
                if ui
                    .selectable_label(selected, describe_step(step, i + 1))
                    .clicked()
                {
                    state.selected_step = Some(i);
                }
            }
            if state.steps.is_empty() {
                ui.label("No steps yet.");
            }
            ui.horizontal(|ui| {
                if ui
                    .button("Add Current Settings as Step")
                    .on_hover_text(
                        "Append a snapshot of every current Auto-Captioner \
                         setting as the next step in this chain.",
                    )
                    .clicked()
                {
                    state.steps.push(capture_caption_settings(app));
                    state.selected_step = Some(state.steps.len() - 1);
                }
                let row = state.selected_step.filter(|&r| r < state.steps.len());
                if ui
                    .add_enabled(row.is_some(), egui::Button::new("Remove Step"))
                    .clicked()
                {
                    state.steps.remove(row.unwrap());
                    state.selected_step = None;
                }
                if ui
                    .add_enabled(row.is_some(), egui::Button::new("Move Up"))
                    .clicked()
                {
                    state.selected_step = move_step(&mut state.steps, row.unwrap(), -1).or(row);
                }
                if ui
                    .add_enabled(row.is_some(), egui::Button::new("Move Down"))
                    .clicked()
                {
                    state.selected_step = move_step(&mut state.steps, row.unwrap(), 1).or(row);
                }
            });
            ui.separator();
            ui.horizontal(|ui| {
                if state.running {
                    if ui.button("Cancel Chain").clicked() {
                        app.stop_captioning();
                    }
                    ui.spinner();
                    ui.label(format!(
                        "Step {} of {}",
                        state.step_index + 1,
                        state.steps.len()
                    ));
                } else if ui.button("Run Chain").clicked() {
                    // Hand the state back to the app, which owns the run.
                    app.chains = std::mem::take(&mut state);
                    start_chain(app);
                    state = std::mem::take(&mut app.chains);
                }
                ui.label(format!(
                    "{} image(s) selected",
                    app.selection_targets().len()
                ));
            });
            egui::ScrollArea::vertical()
                .max_height(120.0)
                .stick_to_bottom(true)
                .show(ui, |ui| {
                    for line in &state.console {
                        ui.small(line);
                    }
                });
        });
    if !open {
        state.open = false;
    }
    app.chains = state;
}

fn chain_picker(ui: &mut egui::Ui, app: &mut TagGuiApp, state: &mut ChainState) {
    let names: Vec<String> = app.settings.model_chains.keys().cloned().collect();
    ui.horizontal(|ui| {
        let mut chosen = state.active_name.clone();
        egui::ComboBox::from_id_salt("chain_picker")
            .selected_text(if chosen.is_empty() {
                "(no chain)".to_string()
            } else {
                chosen.clone()
            })
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut chosen, String::new(), "(none)");
                for name in &names {
                    ui.selectable_value(&mut chosen, name.clone(), name);
                }
            });
        if chosen != state.active_name {
            if let Some(steps) = app.settings.model_chains.get(&chosen) {
                state.steps = steps.clone();
                state.selected_step = None;
            }
            state.active_name = chosen;
        }
        if ui.button("Save As...").clicked() && !state.steps.is_empty() {
            state.name_input = state.active_name.clone();
            state.overwrite_ok = false;
            state.delete_confirm = false;
            app.chain_save_prompt = true;
        }
        if !state.active_name.is_empty() && ui.button("Delete").clicked() {
            state.delete_confirm = true;
        }
    });
    if app.chain_save_prompt {
        ui.horizontal(|ui| {
            ui.label("Chain name");
            ui.add(egui::TextEdit::singleline(&mut state.name_input).desired_width(140.0));
            if ui.button("OK").clicked() {
                let name = state.name_input.trim().to_string();
                if !name.is_empty() {
                    if !app.settings.model_chains.contains_key(&name) || state.overwrite_ok {
                        app.settings
                            .model_chains
                            .insert(name.clone(), state.steps.clone());
                        persist(app);
                        state.active_name = name;
                        app.chain_save_prompt = false;
                        state.overwrite_ok = false;
                    } else {
                        state.overwrite_ok = true;
                        app.log(format!(
                            "A chain named \"{name}\" exists - press OK again to overwrite."
                        ));
                    }
                }
            }
            if ui.button("Cancel").clicked() {
                app.chain_save_prompt = false;
            }
        });
    }
    if state.delete_confirm {
        ui.horizontal(|ui| {
            ui.label(format!("Delete the model chain \"{}\"?", state.active_name));
            if ui.button("Yes").clicked() {
                app.settings.model_chains.remove(&state.active_name);
                persist(app);
                state.active_name.clear();
                state.delete_confirm = false;
            }
            if ui.button("No").clicked() {
                state.delete_confirm = false;
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn step(prompt: &str) -> CaptionSettings {
        CaptionSettings {
            prompt: prompt.into(),
            ..Default::default()
        }
    }

    #[test]
    fn describes_and_moves_steps() {
        let long = "x".repeat(70);
        let text = describe_step(&step(&long), 2);
        assert!(text.starts_with("2. Remote (auto model) (Insert after last tag)"));
        assert!(text.contains(&format!("\"{}...\"", "x".repeat(60))));
        let mut steps = vec![step("a"), step("b"), step("c")];
        assert_eq!(move_step(&mut steps, 0, -1), None);
        assert_eq!(move_step(&mut steps, 0, 1), Some(1));
        assert_eq!(steps[0].prompt, "b");
        assert_eq!(move_step(&mut steps, 2, 1), None);
    }
}
