//! AI Compare dialog, port of `dialogs/ai_comparison_dialog.py`: one
//! button sweeps prompt x generation-preset candidates over a few sample
//! images (captions are never applied), asks a judge LLM on an
//! OpenAI-compatible server to rank them, and can apply the winner.
//!
//! Divergence: the judge is an OpenAI-compatible server only (Ollama /
//! vLLM / llama.cpp / Unsloth Studio, with auto-detection); the in-app
//! GGUF judge source is not ported. Only the Remote API and Local GGUF
//! captioning backends can be swept (WD Tagger has no prompt).

use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::thread;

use tg_caption::ai_compare::{
    self, Candidate, ImageResult, SettingsCandidate, Verdict, MAX_CANDIDATES,
};
use tg_caption::client::{EndpointConfig, GenerationParams};
use tg_caption::local::LocalModelConfig;
use tg_caption::prompt_templates::PURPOSES;

use crate::app::{CaptionBackend, TagGuiApp};
use crate::panels::{GENERATION_PRESETS, TEMPLATE_MODELS};

type CaptionEvent = (usize, Result<String, String>);

#[derive(Clone)]
enum Job {
    Remote {
        config: EndpointConfig,
        batch: usize,
    },
    Local {
        config: LocalModelConfig,
    },
}

#[derive(Default, PartialEq, Eq, Clone, Copy)]
enum Phase {
    #[default]
    Idle,
    Captioning,
    Judging,
}

#[derive(Default)]
pub struct AiCompareState {
    pub open: bool,
    initialized: bool,
    include_current: bool,
    target_model: usize,
    purposes: [bool; 5],
    presets: [bool; 2],
    image_count: usize,
    judge_url: String,
    judge_model: String,
    judge_key: String,
    phase: Phase,
    job: Option<Job>,
    candidates: Vec<Candidate>,
    candidate_index: usize,
    sample: Vec<(usize, PathBuf)>,
    captions: BTreeMap<usize, BTreeMap<String, String>>,
    received: usize,
    rx: Option<Receiver<CaptionEvent>>,
    cancel: Arc<AtomicBool>,
    judge_rx: Option<Receiver<Result<String, String>>>,
    verdict: Option<Verdict>,
    verdict_note: String,
    console: Vec<String>,
}

pub fn open(app: &mut TagGuiApp) {
    let state = &mut app.ai_compare;
    state.open = true;
    if !state.initialized {
        state.initialized = true;
        state.include_current = true;
        state.image_count = 3;
        state.judge_url = "http://127.0.0.1:11434/v1".to_owned();
    }
}

fn prompt_candidates(app: &TagGuiApp) -> Vec<String> {
    let state = &app.ai_compare;
    let mut prompts: Vec<String> = Vec::new();
    if state.include_current && !app.caption_prompt.trim().is_empty() {
        prompts.push(app.caption_prompt.clone());
    }
    for (i, purpose) in PURPOSES.iter().enumerate() {
        if state.purposes[i] {
            if let Some(template) = tg_caption::prompt_templates::prompt_template(
                TEMPLATE_MODELS[state.target_model],
                purpose,
            ) {
                prompts.push(template.to_owned());
            }
        }
    }
    let mut seen = std::collections::HashSet::new();
    prompts.retain(|p| seen.insert(p.clone()));
    prompts
}

fn settings_candidates(app: &TagGuiApp) -> Vec<SettingsCandidate> {
    let mut candidates = vec![SettingsCandidate {
        name: "Current settings".to_owned(),
        params: app.generation_params(),
    }];
    for (i, preset) in GENERATION_PRESETS.iter().enumerate() {
        if app.ai_compare.presets[i] {
            candidates.push(SettingsCandidate {
                name: preset.name.to_owned(),
                params: GenerationParams {
                    max_tokens: preset.max_tokens,
                    do_sample: true,
                    temperature: preset.temperature,
                    top_k: preset.top_k,
                    top_p: preset.top_p,
                    repetition_penalty: preset.repetition_penalty,
                },
            });
        }
    }
    candidates
}

fn start(app: &mut TagGuiApp) {
    if app.caption_running || app.compare.running {
        app.ai_compare
            .console
            .push("Wait for the running captioning job first.".into());
        return;
    }
    let job = match app.backend {
        CaptionBackend::RemoteApi => Job::Remote {
            config: EndpointConfig {
                base_url: app.api_base_url.clone(),
                api_key: Some(app.api_key.clone()),
                model_name: Some(app.api_model_name.clone()),
            },
            batch: app.batch_size.clamp(1, 64),
        },
        CaptionBackend::LocalGguf => {
            let mmproj = app.local_mmproj_path.trim();
            Job::Local {
                config: LocalModelConfig {
                    model_path: PathBuf::from(app.local_model_path.trim()),
                    mmproj_path: (!mmproj.is_empty()).then(|| PathBuf::from(mmproj)),
                    n_gpu_layers: app.local_gpu_layers,
                    n_ctx: 4096,
                    n_threads: 0,
                },
            }
        }
        CaptionBackend::WdTagger => {
            app.ai_compare.console.push(
                "The WD Tagger has no prompt - choose the Remote API or Local GGUF backend.".into(),
            );
            return;
        }
    };
    let prompts = prompt_candidates(app);
    let candidates = ai_compare::build_candidates(
        &prompts,
        &settings_candidates(app),
        &app.generation_params(),
    );
    if candidates.is_empty() {
        app.ai_compare
            .console
            .push("Add at least one prompt candidate.".into());
        return;
    }
    let sample = crate::compare::sample_indices(app, app.ai_compare.image_count as i32);
    if sample.is_empty() {
        app.ai_compare
            .console
            .push("Open a folder with images first.".into());
        return;
    }
    let state = &mut app.ai_compare;
    state.console.clear();
    state.verdict = None;
    state.verdict_note.clear();
    state.captions.clear();
    state.cancel = Arc::new(AtomicBool::new(false));
    state.job = Some(job);
    state.candidates = candidates;
    state.candidate_index = 0;
    state.sample = sample;
    state.phase = Phase::Captioning;
    start_candidate(app);
}

fn start_candidate(app: &mut TagGuiApp) {
    let (job, candidate, sample, cancel) = {
        let s = &app.ai_compare;
        (
            s.job.clone().expect("job set"),
            s.candidates[s.candidate_index].clone(),
            s.sample.clone(),
            s.cancel.clone(),
        )
    };
    let indices: Vec<usize> = sample.iter().map(|(i, _)| *i).collect();
    let prompts = app.image_prompts(&indices, &candidate.prompt);
    let (sender, receiver) = mpsc::channel::<CaptionEvent>();
    app.ai_compare
        .console
        .push(format!("[{}] {}", candidate.label, candidate.description));
    app.ai_compare.received = 0;
    app.ai_compare.rx = Some(receiver);
    let params = candidate.params;
    match job {
        Job::Remote { config, batch } => {
            let queue = Arc::new(Mutex::new(VecDeque::from(sample)));
            for _ in 0..batch {
                let (queue, cancel, sender) = (queue.clone(), cancel.clone(), sender.clone());
                let (config, params, prompts) = (config.clone(), params.clone(), prompts.clone());
                thread::spawn(move || loop {
                    if cancel.load(Ordering::Relaxed) {
                        return;
                    }
                    let Some((index, path)) = queue.lock().unwrap().pop_front() else {
                        return;
                    };
                    let prompt = prompts.get(&index).cloned().unwrap_or_default();
                    let result =
                        tg_caption::client::caption_image(&config, &path, &prompt, &params)
                            .map_err(|e| e.to_string());
                    let _ = sender.send((index, result));
                });
            }
        }
        Job::Local { config } => {
            thread::spawn(move || {
                tg_caption::local::run_local_captioning(
                    sample,
                    &config,
                    &|index| prompts.get(&index).cloned().unwrap_or_default(),
                    &params,
                    &cancel,
                    |progress| {
                        let result = match (progress.caption, progress.error) {
                            (Some(caption), _) => Ok(caption),
                            (None, Some(error)) => Err(error),
                            (None, None) => return,
                        };
                        let _ = sender.send((progress.index, result));
                    },
                );
            });
        }
    }
}

fn start_judging(app: &mut TagGuiApp) {
    let state = &mut app.ai_compare;
    state.phase = Phase::Judging;
    let results: Vec<ImageResult> = state
        .sample
        .iter()
        .map(|(index, path)| ImageResult {
            image: path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned(),
            captions: state.captions.get(index).cloned().unwrap_or_default(),
        })
        .collect();
    let target = if state.purposes.iter().any(|&p| p) {
        TEMPLATE_MODELS[state.target_model]
    } else {
        ""
    };
    let judge_prompt = ai_compare::build_judge_prompt(&state.candidates, &results, target);
    state
        .console
        .push("Asking the AI judge to rank the candidates...".into());
    let (url, key, model) = (
        state.judge_url.clone(),
        state.judge_key.clone(),
        state.judge_model.trim().to_owned(),
    );
    let (sender, receiver) = mpsc::channel();
    state.judge_rx = Some(receiver);
    thread::spawn(move || {
        let _ = sender.send(ai_compare::judge_captions(
            &url,
            &key,
            &model,
            &judge_prompt,
        ));
    });
}

/// Drain worker channels and advance the run. Called every frame.
fn poll(app: &mut TagGuiApp) {
    let state = &mut app.ai_compare;
    match state.phase {
        Phase::Idle => {}
        Phase::Captioning => {
            let mut events = Vec::new();
            if let Some(rx) = &state.rx {
                while let Ok(event) = rx.try_recv() {
                    events.push(event);
                }
            }
            let label = state.candidates[state.candidate_index].label.clone();
            for (index, result) in events {
                state.received += 1;
                let caption = match result {
                    Ok(caption) => caption,
                    Err(error) => {
                        state.console.push(format!("[{label}] error: {error}"));
                        String::new()
                    }
                };
                state
                    .captions
                    .entry(index)
                    .or_default()
                    .insert(label.clone(), caption);
            }
            if state.cancel.load(Ordering::Relaxed) {
                state.phase = Phase::Idle;
                state.console.push("Canceled.".into());
            } else if state.received >= state.sample.len() {
                state.candidate_index += 1;
                if state.candidate_index < state.candidates.len() {
                    start_candidate(app);
                } else {
                    start_judging(app);
                }
            }
        }
        Phase::Judging => {
            let Some(result) = state.judge_rx.as_ref().and_then(|rx| rx.try_recv().ok()) else {
                return;
            };
            state.phase = Phase::Idle;
            match result {
                Ok(text) => {
                    let labels: Vec<String> =
                        state.candidates.iter().map(|c| c.label.clone()).collect();
                    state.verdict = Some(ai_compare::parse_judge_response(&text, &labels));
                }
                Err(error) => {
                    state.console.push(format!("Judge failed: {error}"));
                    state.verdict_note = format!(
                        "The AI judge could not be reached:\n{error}\n\nThe caption table \
                         below still shows every candidate's output for manual comparison."
                    );
                }
            }
        }
    }
}

fn apply_winner(app: &mut TagGuiApp) {
    let Some(best) = app.ai_compare.verdict.as_ref().and_then(|v| v.best.clone()) else {
        return;
    };
    let Some(winner) = app
        .ai_compare
        .candidates
        .iter()
        .find(|c| c.label == best)
        .cloned()
    else {
        return;
    };
    // Only the prompt and generation parameters; run settings stay as-is.
    app.caption_prompt = winner.prompt.clone();
    app.max_tokens = winner.params.max_tokens;
    app.do_sample = winner.params.do_sample;
    app.temperature = winner.params.temperature;
    app.settings.top_k = winner.params.top_k;
    app.settings.top_p = winner.params.top_p;
    app.settings.repetition_penalty = winner.params.repetition_penalty;
    app.log(format!(
        "Applied winner {}: {}",
        winner.label, winner.description
    ));
}

pub fn window(ctx: &egui::Context, app: &mut TagGuiApp) {
    poll(app);
    if app.ai_compare.phase != Phase::Idle {
        ctx.request_repaint_after(std::time::Duration::from_millis(150));
    }
    if !app.ai_compare.open {
        return;
    }
    let mut open = true;
    egui::Window::new("AI Compare")
        .open(&mut open)
        .default_width(620.0)
        .show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| form(ui, app));
        });
    app.ai_compare.open = open;
}

fn form(ui: &mut egui::Ui, app: &mut TagGuiApp) {
    let running = app.ai_compare.phase != Phase::Idle;
    ui.add_enabled_ui(!running, |ui| {
        let state = &mut app.ai_compare;
        ui.horizontal(|ui| {
            ui.label("Prompt templates for:");
            egui::ComboBox::from_id_salt("aic_target")
                .selected_text(TEMPLATE_MODELS[state.target_model])
                .show_ui(ui, |ui| {
                    for (i, name) in TEMPLATE_MODELS.iter().enumerate() {
                        ui.selectable_value(&mut state.target_model, i, *name);
                    }
                });
            ui.checkbox(&mut state.include_current, "Include current prompt");
        });
        ui.horizontal_wrapped(|ui| {
            ui.label("Purposes:");
            for (i, purpose) in PURPOSES.iter().enumerate() {
                ui.checkbox(&mut state.purposes[i], *purpose);
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.label("Generation presets:");
            for (i, preset) in GENERATION_PRESETS.iter().enumerate() {
                ui.checkbox(&mut state.presets[i], preset.name);
            }
            ui.small("(current settings always included)");
        });
        ui.horizontal(|ui| {
            ui.label("Sample images (first selected):");
            ui.add(egui::DragValue::new(&mut state.image_count).range(1..=20));
        });
        egui::Grid::new("aic_judge").num_columns(2).show(ui, |ui| {
            ui.label("Judge server URL");
            ui.text_edit_singleline(&mut state.judge_url);
            ui.end_row();
            ui.label("Judge model");
            ui.add(
                egui::TextEdit::singleline(&mut state.judge_model)
                    .hint_text("(blank = first model the server lists)"),
            );
            ui.end_row();
            ui.label("API key (optional)");
            ui.add(egui::TextEdit::singleline(&mut state.judge_key).password(true));
            ui.end_row();
        });
        if ui.button("Detect Unsloth Studio").clicked() {
            match ai_compare::detect_unsloth_endpoint(None) {
                Some((url, key, model)) => {
                    state.judge_url = url;
                    state.judge_key = key;
                    state.judge_model = model;
                    state
                        .console
                        .push("Detected an Unsloth Studio endpoint.".into());
                }
                None => state
                    .console
                    .push("No Unsloth Studio model found (load one in Studio first).".into()),
            }
        }
    });
    let count = prompt_candidates(app).len() * settings_candidates(app).len();
    ui.label(format!(
        "{} candidate configurations{}",
        count.min(MAX_CANDIDATES),
        if count > MAX_CANDIDATES {
            " (capped)"
        } else {
            ""
        }
    ));
    ui.horizontal(|ui| {
        if running {
            if ui.button("Cancel").clicked() {
                app.ai_compare.cancel.store(true, Ordering::Relaxed);
            }
            ui.spinner();
            match app.ai_compare.phase {
                Phase::Captioning => ui.label(format!(
                    "Candidate {} of {}",
                    app.ai_compare.candidate_index + 1,
                    app.ai_compare.candidates.len()
                )),
                _ => ui.label("Judging..."),
            };
        } else if ui.button("Run AI Comparison").clicked() {
            start(app);
        }
    });
    ui.separator();
    for line in &app.ai_compare.console {
        ui.small(line);
    }
    if let Some(verdict) = app.ai_compare.verdict.clone() {
        ui.separator();
        ui.strong("AI ranking (best first)");
        for (rank, label) in verdict.ranking.iter().enumerate() {
            let description = app
                .ai_compare
                .candidates
                .iter()
                .find(|c| &c.label == label)
                .map_or(label.as_str(), |c| c.description.as_str());
            let score = verdict.scores.get(label).copied().unwrap_or(0.0);
            ui.label(format!(
                "{}. {label} (score {score:.1}) - {description}",
                rank + 1
            ));
        }
        if let Some(best) = &verdict.best {
            ui.label(format!("Winner: {best}"));
        }
        if !verdict.reasoning.is_empty() {
            ui.label(format!("Reasoning: {}", verdict.reasoning));
        }
        if !verdict.valid {
            ui.small("(The judge response was not fully parseable; showing a fallback ranking.)");
        }
        if ui.button("Apply Winner").clicked() {
            apply_winner(app);
        }
    }
    if !app.ai_compare.verdict_note.is_empty() {
        ui.separator();
        ui.label(&app.ai_compare.verdict_note);
    }
    results_table(ui, app);
}

fn results_table(ui: &mut egui::Ui, app: &TagGuiApp) {
    let state = &app.ai_compare;
    if state.captions.is_empty() {
        return;
    }
    ui.separator();
    ui.strong("Captions");
    for (index, path) in &state.sample {
        let Some(by_label) = state.captions.get(index) else {
            continue;
        };
        ui.collapsing(
            path.file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned(),
            |ui| {
                for (label, caption) in by_label {
                    ui.label(format!("{label}: {caption}"));
                }
            },
        );
    }
}
