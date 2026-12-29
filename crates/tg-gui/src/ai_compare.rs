//! AI comparison dialog. Port of `dialogs/ai_comparison_dialog.py`.
//!
//! Captions a few sample images with every candidate (prompt x generation
//! preset), asks an AI judge (OpenAI-compatible server or an in-app local
//! GGUF) to rank them, and lets the user apply the winner. Captions are
//! never applied to the dataset and no undo entries are created.
//!
//! Not ported by design: Unsloth Studio endpoint auto-detection
//! (transformers-specific).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::thread::JoinHandle;

use tg_caption::ai_compare::{
    build_candidates, build_judge_prompt, parse_judge_response, Candidate, GenerationOverride,
    ImageCaptions, SettingsVariant, Verdict,
};
use tg_caption::prompt_templates::{prompt_template, MODELS, PURPOSES};
use tg_core::settings::CaptionSettings;

use crate::app::{CaptionResult, TagGuiApp};

pub struct AiCompareState {
    pub open: bool,
    // Candidate selection.
    pub target_model_index: usize,
    pub include_current_prompt: bool,
    pub purpose_checked: Vec<bool>,
    pub preset_checked: Vec<bool>,
    pub image_count: i32,
    // Judge configuration.
    pub judge_local: bool,
    pub gguf_paths: Vec<PathBuf>,
    pub gguf_index: usize,
    pub judge_gpu_layers: i32,
    pub judge_ctx: u32,
    pub judge_base_url: String,
    pub judge_model: String,
    pub judge_api_key: String,
    // Run state.
    pub running: bool,
    candidates: Vec<Candidate>,
    candidate_index: usize,
    /// (file name, image index) -> {candidate label -> caption}.
    captions: BTreeMap<(String, usize), ImageCaptions>,
    image_order: Vec<(String, usize)>,
    receiver: Option<Receiver<CaptionResult>>,
    workers: Vec<JoinHandle<()>>,
    cancel: Arc<AtomicBool>,
    judge_rx: Option<Receiver<(String, String)>>,
    pub verdict: Option<Verdict>,
    pub console: Vec<String>,
}

impl Default for AiCompareState {
    fn default() -> Self {
        Self {
            open: false,
            target_model_index: 0,
            include_current_prompt: true,
            purpose_checked: PURPOSES
                .iter()
                .map(|purpose| matches!(*purpose, "General" | "Character" | "Style"))
                .collect(),
            preset_checked: vec![false; tg_caption::presets::GENERATION_PRESETS.len()],
            image_count: 1,
            judge_local: true,
            gguf_paths: Vec::new(),
            gguf_index: 0,
            judge_gpu_layers: -1,
            judge_ctx: 8192,
            judge_base_url: String::from("http://127.0.0.1:11434/v1"),
            judge_model: String::new(),
            judge_api_key: String::new(),
            running: false,
            candidates: Vec::new(),
            candidate_index: 0,
            captions: BTreeMap::new(),
            image_order: Vec::new(),
            receiver: None,
            workers: Vec::new(),
            cancel: Arc::new(AtomicBool::new(false)),
            judge_rx: None,
            verdict: None,
            console: Vec::new(),
        }
    }
}

pub fn open(app: &mut TagGuiApp) {
    let mut state = AiCompareState {
        open: true,
        judge_base_url: app.api_base_url.clone(),
        ..AiCompareState::default()
    };
    let models_dir = tg_core::settings::default_config_path()
        .parent()
        .map(|dir| dir.join("models"))
        .unwrap_or_else(|| PathBuf::from("models"));
    state.gguf_paths = tg_caption::local::discover_gguf_models(&[models_dir]);
    app.ai_compare = state;
}

/// Python `_prompt_candidates`: current prompt first, then one template per
/// checked purpose for the target model, deduped in order.
fn prompt_candidates(state: &AiCompareState, current_prompt: &str) -> Vec<String> {
    let mut prompts = Vec::new();
    if state.include_current_prompt && !current_prompt.trim().is_empty() {
        prompts.push(current_prompt.to_string());
    }
    let model = MODELS[state.target_model_index.min(MODELS.len() - 1)];
    for (index, purpose) in PURPOSES.iter().enumerate() {
        if state.purpose_checked.get(index).copied().unwrap_or(false) {
            if let Some(text) = prompt_template(model, purpose) {
                prompts.push(text.to_string());
            }
        }
    }
    let mut unique: Vec<String> = Vec::new();
    for prompt in prompts {
        if !unique.contains(&prompt) {
            unique.push(prompt);
        }
    }
    unique
}

/// Python `_settings_candidates`: current settings always, plus each
/// checked generation preset.
fn settings_candidates(state: &AiCompareState, base: &CaptionSettings) -> Vec<SettingsVariant> {
    let mut variants = vec![SettingsVariant {
        name: "Current settings".to_string(),
        generation: GenerationOverride {
            min_new_tokens: Some(base.min_new_tokens),
            max_tokens: Some(base.max_tokens),
            do_sample: Some(base.do_sample),
            temperature: Some(base.temperature),
            top_k: Some(base.top_k),
            top_p: Some(base.top_p),
            repetition_penalty: Some(base.repetition_penalty),
        },
    }];
    for (index, preset) in tg_caption::presets::GENERATION_PRESETS.iter().enumerate() {
        if state.preset_checked.get(index).copied().unwrap_or(false) {
            variants.push(SettingsVariant {
                name: preset.name.to_string(),
                generation: GenerationOverride {
                    min_new_tokens: Some(preset.min_new_tokens),
                    max_tokens: Some(preset.max_new_tokens),
                    do_sample: Some(preset.do_sample),
                    temperature: Some(preset.temperature),
                    top_k: Some(preset.top_k),
                    top_p: Some(preset.top_p),
                    repetition_penalty: Some(preset.repetition_penalty),
                },
            });
        }
    }
    variants
}

fn sample_targets(app: &TagGuiApp, count: i32) -> Vec<(usize, PathBuf)> {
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

fn start_candidate_run(app: &mut TagGuiApp) {
    let candidate = app.ai_compare.candidates[app.ai_compare.candidate_index].clone();
    app.ai_compare
        .console
        .push(format!("[{}] {}", candidate.label, candidate.description));
    let targets = sample_targets(app, app.ai_compare.image_count);
    let cancel = app.ai_compare.cancel.clone();
    let separator = app.settings.effective_tag_separator();
    let (sender, receiver) = mpsc::channel();
    let state = &mut app.ai_compare;
    state.receiver = Some(receiver);
    state.workers.clear();
    match crate::runner::spawn_caption_run(
        crate::runner::RunOptions {
            settings: &candidate.settings,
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
        }
    }
}

fn start_judging(app: &mut TagGuiApp) {
    let target = MODELS[app.ai_compare.target_model_index.min(MODELS.len() - 1)].to_string();
    let (judge_prompt, judge_local, path, gpu_layers, ctx, base_url, model, api_key) = {
        let state = &mut app.ai_compare;
        let results: Vec<(String, ImageCaptions)> = state
            .image_order
            .iter()
            .filter_map(|key| {
                state
                    .captions
                    .get(key)
                    .map(|captions| (key.0.clone(), captions.clone()))
            })
            .collect();
        let judge_prompt = build_judge_prompt(
            &state.candidates,
            &results,
            &format!("{target} training captions"),
        );
        let path = state.gguf_paths.get(state.gguf_index).cloned();
        (
            judge_prompt,
            state.judge_local,
            path,
            state.judge_gpu_layers,
            state.judge_ctx,
            state.judge_base_url.trim().to_string(),
            state.judge_model.trim().to_string(),
            state.judge_api_key.trim().to_string(),
        )
    };
    let (tx, rx) = mpsc::channel();
    app.ai_compare.judge_rx = Some(rx);
    if judge_local {
        let Some(path) = path else {
            let state = &mut app.ai_compare;
            state.console.push(
                "No local GGUF judge selected. Pick a model or use the server source.".to_string(),
            );
            state.running = false;
            return;
        };
        app.ai_compare.console.push(format!(
            "Asking the in-app local judge ({}) to rank the candidates...",
            path.file_name().unwrap_or_default().to_string_lossy()
        ));
        std::thread::spawn(move || {
            let (text, error) =
                match tg_caption::local::chat_local(&path, gpu_layers, ctx, &judge_prompt, 2000) {
                    Ok(text) => (text, String::new()),
                    Err(error) => (String::new(), error.to_string()),
                };
            let _ = tx.send((text, error));
        });
    } else {
        let config = tg_caption::client::EndpointConfig {
            base_url,
            api_key: Some(api_key),
            model_name: Some(model),
        };
        app.ai_compare
            .console
            .push("Asking the AI judge to rank the candidates...".to_string());
        std::thread::spawn(move || {
            let (text, error) = match tg_caption::client::chat_text(&config, &judge_prompt) {
                Ok(text) => (text, String::new()),
                Err(error) => (String::new(), error.to_string()),
            };
            let _ = tx.send((text, error));
        });
    }
}

fn finish_run(app: &mut TagGuiApp) {
    let state = &mut app.ai_compare;
    for handle in state.workers.drain(..) {
        let _ = handle.join();
    }
    state.receiver = None;
    state.judge_rx = None;
    state.running = false;
}

fn poll(app: &mut TagGuiApp) {
    if !app.ai_compare.running {
        return;
    }
    // Drain caption results for the current candidate.
    if let Some(receiver) = app.ai_compare.receiver.take() {
        let label = app.ai_compare.candidates[app.ai_compare.candidate_index]
            .label
            .clone();
        for result in receiver.try_iter() {
            let Some(image) = app.images.get(result.index) else {
                continue;
            };
            let key = (
                image
                    .path
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned(),
                result.index,
            );
            if !app.ai_compare.captions.contains_key(&key) {
                app.ai_compare
                    .captions
                    .insert(key.clone(), ImageCaptions::new());
                app.ai_compare.image_order.push(key.clone());
            }
            let caption = result
                .caption
                .unwrap_or_else(|| format!("(error: {})", result.error.unwrap_or_default()));
            app.ai_compare
                .captions
                .entry(key)
                .or_default()
                .insert(label.clone(), caption);
        }
        app.ai_compare.receiver = Some(receiver);
    }
    // Judge reply?
    let judge = app
        .ai_compare
        .judge_rx
        .as_ref()
        .and_then(|rx| rx.try_recv().ok());
    if let Some((text, error)) = judge {
        if !error.is_empty() {
            app.ai_compare
                .console
                .push(format!("Judge failed: {error}"));
            app.ai_compare.console.push(
                "The AI judge could not be reached - the results table below \
                 still shows every candidate's output so you can compare \
                 them manually."
                    .to_string(),
            );
        } else {
            let labels: Vec<String> = app
                .ai_compare
                .candidates
                .iter()
                .map(|candidate| candidate.label.clone())
                .collect();
            app.ai_compare.verdict = Some(parse_judge_response(&text, &labels));
        }
        finish_run(app);
        return;
    }
    // Candidate run finished?
    let judging = app.ai_compare.judge_rx.is_some();
    if !judging
        && !app.ai_compare.workers.is_empty()
        && app
            .ai_compare
            .workers
            .iter()
            .all(|handle| handle.is_finished())
    {
        app.ai_compare.workers.clear();
        app.ai_compare.receiver = None;
        if app.ai_compare.candidate_index + 1 < app.ai_compare.candidates.len() {
            app.ai_compare.candidate_index += 1;
            start_candidate_run(app);
        } else {
            start_judging(app);
        }
    }
}

pub fn window(ctx: &egui::Context, app: &mut TagGuiApp) {
    if !app.ai_compare.open {
        return;
    }
    ctx.request_repaint_after(std::time::Duration::from_millis(200));
    poll(app);
    let mut is_open = app.ai_compare.open;
    let mut close_clicked = false;
    crate::layout::constrain(
        egui::Window::new("AI Compare Prompts & Settings"),
        ctx,
        820.0,
    )
    .id(egui::Id::new("ai_compare"))
    .open(&mut is_open)
    .show(ctx, |ui| {
        egui::ScrollArea::both()
            .auto_shrink([false, true])
            .show(ui, |ui| {
                let running = app.ai_compare.running;

                ui.group(|ui| {
                    ui.strong("Candidates to compare");
                    ui.horizontal(|ui| {
                        ui.label("Prompt templates for:");
                        let selected =
                            MODELS[app.ai_compare.target_model_index.min(MODELS.len() - 1)];
                        egui::ComboBox::from_id_salt("ai_target_model")
                            .selected_text(selected)
                            .show_ui(ui, |ui| {
                                for (index, model) in MODELS.iter().enumerate() {
                                    ui.selectable_value(
                                        &mut app.ai_compare.target_model_index,
                                        index,
                                        *model,
                                    );
                                }
                            });
                        ui.checkbox(
                            &mut app.ai_compare.include_current_prompt,
                            "Include current prompt",
                        );
                    });
                    ui.horizontal_wrapped(|ui| {
                        ui.label("Purposes:");
                        for (index, purpose) in PURPOSES.iter().enumerate() {
                            if index < app.ai_compare.purpose_checked.len() {
                                ui.checkbox(&mut app.ai_compare.purpose_checked[index], *purpose);
                            }
                        }
                    });
                    ui.horizontal_wrapped(|ui| {
                        ui.label("Generation presets:");
                        for (index, preset) in
                            tg_caption::presets::GENERATION_PRESETS.iter().enumerate()
                        {
                            if index < app.ai_compare.preset_checked.len() {
                                ui.checkbox(&mut app.ai_compare.preset_checked[index], preset.name);
                            }
                        }
                        ui.weak("(current settings always included)");
                    });
                    ui.horizontal(|ui| {
                        ui.label("Sample images (first selected):");
                        ui.add_enabled_ui(!running, |ui| {
                            ui.add(
                                egui::DragValue::new(&mut app.ai_compare.image_count).range(1..=50),
                            );
                        });
                        let count = prompt_candidates(&app.ai_compare, &app.caption_prompt).len()
                            * settings_candidates(
                                &app.ai_compare,
                                &crate::presets::capture_caption_settings(app),
                            )
                            .len();
                        ui.weak(format!("{count} candidate configurations"));
                    });
                });

                ui.group(|ui| {
                    ui.strong("AI judge");
                    ui.horizontal(|ui| {
                        ui.label("Judge source:");
                        ui.selectable_value(
                            &mut app.ai_compare.judge_local,
                            true,
                            "Local GGUF (in-app, no server)",
                        );
                        ui.selectable_value(
                            &mut app.ai_compare.judge_local,
                            false,
                            "OpenAI server (URL)",
                        );
                    });
                    if app.ai_compare.judge_local {
                        if app.ai_compare.gguf_paths.is_empty() {
                            ui.weak(
                                "No GGUF models found in the Hugging Face cache or the app \
                             models directory.",
                            );
                        } else {
                            ui.horizontal(|ui| {
                                ui.label("Judge GGUF");
                                let current = app
                                    .ai_compare
                                    .gguf_paths
                                    .get(app.ai_compare.gguf_index)
                                    .map(|path| path.display().to_string())
                                    .unwrap_or_default();
                                egui::ComboBox::from_id_salt("ai_judge_gguf")
                                    .selected_text(current)
                                    .show_ui(ui, |ui| {
                                        for (index, path) in
                                            app.ai_compare.gguf_paths.iter().enumerate()
                                        {
                                            ui.selectable_value(
                                                &mut app.ai_compare.gguf_index,
                                                index,
                                                path.display().to_string(),
                                            );
                                        }
                                    });
                            });
                            ui.horizontal(|ui| {
                                ui.label("GPU layers");
                                ui.add(
                                    egui::DragValue::new(&mut app.ai_compare.judge_gpu_layers)
                                        .range(-1..=999),
                                );
                                ui.label("Context");
                                ui.add(
                                    egui::DragValue::new(&mut app.ai_compare.judge_ctx)
                                        .range(2048..=262144),
                                );
                            });
                        }
                    } else {
                        ui.horizontal(|ui| {
                            ui.label("Server URL");
                            ui.add(
                                egui::TextEdit::singleline(&mut app.ai_compare.judge_base_url)
                                    .desired_width(ui.available_width().min(280.0)),
                            );
                        });
                        ui.horizontal(|ui| {
                            ui.label("Model (empty = auto)");
                            ui.add(
                                egui::TextEdit::singleline(&mut app.ai_compare.judge_model)
                                    .desired_width(200.0),
                            );
                            ui.label("API key");
                            ui.add(
                                egui::TextEdit::singleline(&mut app.ai_compare.judge_api_key)
                                    .desired_width(140.0)
                                    .password(true),
                            );
                        });
                    }
                });

                if !app.ai_compare.console.is_empty() {
                    egui::ScrollArea::vertical()
                        .id_salt("ai_console")
                        .max_height(96.0)
                        .stick_to_bottom(true)
                        .show(ui, |ui| {
                            for line in &app.ai_compare.console {
                                ui.label(line);
                            }
                        });
                }

                if let Some(verdict) = app.ai_compare.verdict.clone() {
                    ui.separator();
                    ui.strong("AI ranking (best first):");
                    for (rank, label) in verdict.ranking.iter().enumerate() {
                        let description = app
                            .ai_compare
                            .candidates
                            .iter()
                            .find(|candidate| &candidate.label == label)
                            .map(|candidate| candidate.description.clone())
                            .unwrap_or_else(|| label.clone());
                        let score = verdict.scores.get(label).copied().unwrap_or(0.0);
                        ui.label(format!(
                            "  {}. {label} (score {score:.1}) - {description}",
                            rank + 1
                        ));
                    }
                    if let Some(best) = &verdict.best {
                        ui.label(format!("Winner: {best}"));
                    }
                    if !verdict.reasoning.is_empty() {
                        ui.label(format!("Reasoning:\n{}", verdict.reasoning));
                    }
                    if !verdict.valid {
                        ui.weak(
                            "(Note: the judge response was not fully parseable; \
                         showing a fallback ranking.)",
                        );
                    }
                }
                if !app.ai_compare.image_order.is_empty() {
                    ui.separator();
                    egui::ScrollArea::vertical()
                        .id_salt("ai_results")
                        .max_height(220.0)
                        .show(ui, |ui| {
                            egui::Grid::new("ai_results_grid").show(ui, |ui| {
                                ui.strong("Image");
                                for candidate in &app.ai_compare.candidates {
                                    ui.strong(candidate.label.clone());
                                }
                                ui.end_row();
                                for key in app.ai_compare.image_order.clone() {
                                    ui.label(key.0.clone());
                                    let labels: Vec<String> = app
                                        .ai_compare
                                        .candidates
                                        .iter()
                                        .map(|candidate| candidate.label.clone())
                                        .collect();
                                    let row = app.ai_compare.captions.get(&key).cloned();
                                    for label in &labels {
                                        let caption = row
                                            .as_ref()
                                            .and_then(|row| row.get(label))
                                            .cloned()
                                            .unwrap_or_default();
                                        let shown: String = caption.chars().take(40).collect();
                                        let truncated = caption.chars().count() > 40;
                                        let text = if truncated {
                                            format!("{shown}...")
                                        } else if shown.is_empty() {
                                            "-".to_string()
                                        } else {
                                            shown
                                        };
                                        ui.label(text).on_hover_text(caption);
                                    }
                                    ui.end_row();
                                }
                            });
                        });
                }

                ui.separator();
                ui.horizontal(|ui| {
                    let label = if app.ai_compare.running {
                        "Cancel Comparison"
                    } else {
                        "Run AI Comparison"
                    };
                    if ui.button(label).clicked() {
                        if app.ai_compare.running {
                            app.ai_compare.cancel.store(true, Ordering::Relaxed);
                            app.ai_compare
                                .console
                                .push("Comparison canceled.".to_string());
                            finish_run(app);
                        } else if app.visible_indices.is_empty() {
                            app.ai_compare
                                .console
                                .push("Select at least one image first.".to_string());
                        } else {
                            let base = crate::presets::capture_caption_settings(app);
                            let prompts =
                                prompt_candidates(&app.ai_compare, &app.caption_prompt).clone();
                            let variants = settings_candidates(&app.ai_compare, &base);
                            let candidates = build_candidates(&prompts, &variants, &base);
                            if candidates.is_empty() {
                                app.ai_compare.console.push(
                                    "No candidates to compare. Add a prompt or select a \
                                 purpose/preset."
                                        .to_string(),
                                );
                            } else {
                                let count = candidates.len();
                                app.ai_compare.candidates = candidates;
                                app.ai_compare.candidate_index = 0;
                                app.ai_compare.captions.clear();
                                app.ai_compare.image_order.clear();
                                app.ai_compare.verdict = None;
                                app.ai_compare.console.push(format!(
                                    "Comparing {count} candidates on {} images...",
                                    app.ai_compare
                                        .image_count
                                        .max(1)
                                        .min(app.visible_indices.len() as i32)
                                ));
                                app.ai_compare.cancel = Arc::new(AtomicBool::new(false));
                                app.ai_compare.running = true;
                                start_candidate_run(app);
                            }
                        }
                    }
                    let winner_ready = app
                        .ai_compare
                        .verdict
                        .as_ref()
                        .and_then(|verdict| verdict.best.clone())
                        .is_some();
                    if ui
                        .add_enabled(!running && winner_ready, egui::Button::new("Apply Winner"))
                        .clicked()
                    {
                        apply_winner(app);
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
        app.ai_compare.open = false;
        if app.ai_compare.running {
            app.ai_compare.cancel.store(true, Ordering::Relaxed);
            finish_run(app);
        }
    }
}

/// Python `apply_winner`: prompt + generation parameters only; caption
/// position and everything else stay as the user had them.
fn apply_winner(app: &mut TagGuiApp) {
    let Some(best) = app
        .ai_compare
        .verdict
        .as_ref()
        .and_then(|verdict| verdict.best.clone())
    else {
        return;
    };
    let Some(winner) = app
        .ai_compare
        .candidates
        .iter()
        .find(|candidate| candidate.label == best)
        .cloned()
    else {
        return;
    };
    app.caption_prompt = winner.prompt.clone();
    app.min_new_tokens = winner.settings.min_new_tokens;
    app.max_tokens = winner.settings.max_tokens;
    app.do_sample = winner.settings.do_sample;
    app.temperature = winner.settings.temperature;
    app.top_k = winner.settings.top_k;
    app.top_p = winner.settings.top_p;
    app.repetition_penalty = winner.settings.repetition_penalty;
    app.ai_compare.console.push(format!(
        "Applied winner {}: {}",
        winner.label, winner.description
    ));
    app.log(format!("Applied AI-comparison winner {}", winner.label));
}
