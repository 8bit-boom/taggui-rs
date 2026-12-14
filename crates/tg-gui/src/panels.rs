//! Panel layout, mirroring the Python app's docks: image list (left),
//! image viewer (center), tag editor + Auto-Captioner (right).

use egui::{Color32, Vec2};

use crate::app::TagGuiApp;

/// Top bar: folder opening, the filter input, and counters.
pub fn top_bar(ctx: &egui::Context, app: &mut TagGuiApp) {
    egui::TopBottomPanel::top("top_bar").show(ctx, |ui| {
        ui.horizontal(|ui| {
            if ui.button("Open Folder...").clicked() {
                if let Some(folder) = rfd::FileDialog::new().pick_folder() {
                    app.open_folder(folder);
                }
            }
            if ui.button("Convert Images...").clicked() {
                crate::convert::open(app);
            }
            if ui.button("Compare Prompts...").clicked() {
                crate::compare::open(app);
            }
            let filter_response = ui.add(
                egui::TextEdit::singleline(&mut app.filter_text)
                    .hint_text("Filter images (e.g. tags:>3 AND ext:png)")
                    .desired_width(280.0),
            );
            if filter_response.changed() {
                app.apply_filter();
            }
            if !app.filter_text.is_empty() && ui.small_button("Clear").clicked() {
                app.filter_text.clear();
                app.apply_filter();
            }
            ui.separator();
            let total = app.images.len();
            let visible = app.visible_indices.len();
            ui.label(format!("{visible} / {total} images"));
            if let Some(folder) = &app.folder {
                ui.label(folder.display().to_string());
            }
        });
    });
}

/// Left panel: the image list with thumbnails, like the Python app's
/// image list dock.
pub fn image_list(ctx: &egui::Context, app: &mut TagGuiApp) {
    egui::SidePanel::left("image_list")
        .resizable(true)
        .default_width(230.0)
        .show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                let visible = app.visible_indices.clone();
                for index in visible {
                    let name = app.images[index]
                        .path
                        .file_name()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .into_owned();
                    let is_selected = app.selected == Some(index);
                    let row = ui.horizontal(|ui| {
                        if let Some(handle) = app.thumbnails.get(&index) {
                            let size = handle.size_vec2();
                            let scale = if size.x > 0.0 {
                                (160.0 / size.x).min(1.0)
                            } else {
                                1.0
                            };
                            ui.add(
                                egui::Image::new(handle)
                                    .fit_to_exact_size(Vec2::new(size.x * scale, size.y * scale)),
                            );
                        } else {
                            let (rect, _) =
                                ui.allocate_exact_size(Vec2::splat(48.0), egui::Sense::hover());
                            ui.painter().rect_filled(rect, 2.0, Color32::from_gray(40));
                        }
                        ui.add(egui::Label::new(name).wrap());
                    });
                    let response = ui.allocate_rect(row.response.rect, egui::Sense::click());
                    if response.clicked() {
                        app.select(index);
                    }
                    if is_selected {
                        ui.painter().rect_stroke(
                            row.response.rect,
                            2.0,
                            egui::Stroke::new(2.0_f32, Color32::from_rgb(0, 120, 215)),
                            egui::StrokeKind::Inside,
                        );
                    }
                }
            });
        });
}

/// Center panel: the image viewer with scroll-zoom and drag-pan.
pub fn viewer(ctx: &egui::Context, app: &mut TagGuiApp) {
    egui::CentralPanel::default().show(ctx, |ui| {
        let Some(selected) = app.selected else {
            ui.centered_and_justified(|ui| {
                ui.label("Open a folder to start");
            });
            return;
        };
        let available = ui.available_size();
        let Some((loaded_index, handle)) = &app.viewer_image else {
            ui.centered_and_justified(|ui| {
                ui.spinner();
                ui.label("Loading image...");
            });
            return;
        };
        if *loaded_index != selected {
            ui.centered_and_justified(|ui| {
                ui.spinner();
                ui.label("Loading image...");
            });
            return;
        }
        let image_size = handle.size_vec2();
        let fit_scale = (available.x / image_size.x.max(1.0))
            .min(available.y / image_size.y.max(1.0))
            .min(1.0);
        let scale = fit_scale * app.zoom;
        let target_size = Vec2::new(image_size.x * scale, image_size.y * scale);
        let (rect, response) =
            ui.allocate_exact_size(ui.available_size(), egui::Sense::click_and_drag());
        // Zoom with the scroll wheel.
        let scroll = ctx.input(|input| input.raw_scroll_delta.y);
        if response.hovered() && scroll != 0.0 {
            app.zoom = (app.zoom * (1.0 + scroll / 600.0)).clamp(0.05, 20.0);
        }
        // Pan with dragging.
        if response.dragged() {
            app.pan += response.drag_delta();
        }
        let center = rect.center() + app.pan;
        let draw_rect = egui::Rect::from_center_size(center, target_size);
        let uv = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
        ui.painter()
            .image(handle.id(), draw_rect, uv, Color32::WHITE);
    });
}

/// Right panel: the tag editor for the selected image.
pub fn tag_editor(ctx: &egui::Context, app: &mut TagGuiApp) {
    egui::SidePanel::right("tag_editor")
        .resizable(true)
        .default_width(340.0)
        .show(ctx, |ui| {
            ui.heading("Tags");
            if app.selected.is_none() {
                ui.label("No image selected.");
                return;
            }
            // Commit on change (the Python app writes on every change);
            // the parse handles separator splitting and trimming.
            let response =
                ui.add(egui::TextEdit::multiline(&mut app.tag_edit_text).desired_rows(6));
            if response.changed() {
                app.commit_tag_edit();
            }
            // Danbooru autocomplete (Python app's tag autocomplete).
            let mut extras = std::mem::take(&mut app.extras);
            let clicked = crate::extras::autocomplete_popup(ui, app, &mut extras);
            app.extras = extras;
            if clicked {
                app.commit_tag_edit();
            }
            ui.separator();
            let tag_count = app
                .selected
                .and_then(|index| app.images.get(index))
                .map(|image| image.tags.len())
                .unwrap_or(0);
            ui.label(format!(
                "{tag_count} tags - saved to the .txt sidecar \
                on every change. Up/Down switches images, Ctrl+Z undoes."
            ));
        });
}

/// Right panel (below tags): the Auto-Captioner with backend selection,
/// per-backend settings, and a model downloader.
pub fn captioner(ctx: &egui::Context, app: &mut TagGuiApp) {
    egui::SidePanel::right("auto_captioner")
        .resizable(true)
        .default_width(340.0)
        .show(ctx, |ui| {
            ui.heading("Auto-Captioner");
            crate::presets::profiles_row(ui, app);
            ui.horizontal(|ui| {
                // Python refuses to open the chain dialog while a normal
                // captioning run shares the model cache.
                let response =
                    ui.add_enabled(!app.caption_running, egui::Button::new("Model Chains..."));
                if response.clicked() {
                    crate::chains::open(app);
                }
                let ai_response = ui.add_enabled(
                    !app.caption_running && !app.chain.running,
                    egui::Button::new("AI Compare..."),
                );
                if ai_response.clicked() {
                    crate::ai_compare::open(app);
                }
            });
            // GPU status line.
            let build_backend = tg_caption::gpu::gpu_backend();
            let nvidia_count = app.gpus.iter().filter(|gpu| gpu.is_nvidia).count();
            let status = if nvidia_count > 0 && build_backend == "cuda" {
                format!(
                    "GPU: {} - build: CUDA (offloaded)",
                    app.gpus
                        .iter()
                        .filter(|gpu| gpu.is_nvidia)
                        .map(|gpu| match gpu.vram_mb {
                            Some(vram) => {
                                format!("{} ({} MiB)", gpu.name, vram)
                            }
                            None => gpu.name.clone(),
                        })
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            } else if nvidia_count > 0 {
                "GPU detected, but this build is CPU-only. Re-run \
                 install.bat for a CUDA build."
                    .to_string()
            } else if !app.gpus.is_empty() {
                format!(
                    "GPUs: {} - build: {build_backend}",
                    app.gpus
                        .iter()
                        .map(|gpu| gpu.name.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            } else {
                format!("No GPU detected - build: {build_backend}")
            };
            ui.small(status);
            egui::ComboBox::from_id_salt("backend")
                .selected_text(app.backend.as_str())
                .show_ui(ui, |ui| {
                    for backend in [
                        crate::app::CaptionBackend::RemoteApi,
                        crate::app::CaptionBackend::LocalGguf,
                        crate::app::CaptionBackend::WdTagger,
                    ] {
                        ui.selectable_value(&mut app.backend, backend, backend.as_str());
                    }
                });
            ui.separator();
            match app.backend {
                crate::app::CaptionBackend::RemoteApi => {
                    remote_api_settings(ui, app);
                }
                crate::app::CaptionBackend::LocalGguf => {
                    local_gguf_settings(ui, app);
                }
                crate::app::CaptionBackend::WdTagger => {
                    wd_tagger_settings(ui, app);
                }
            }
            ui.separator();
            run_controls(ui, app);
            if !app.caption_failures.is_empty() {
                ui.separator();
                ui.label(format!("{} failed:", app.caption_failures.len()));
                for (name, error) in app.caption_failures.iter().take(10) {
                    ui.label(format!("{name}: {error}"));
                }
            }
            ui.separator();
            model_manager(ui, app);
        });
}

fn remote_api_settings(ui: &mut egui::Ui, app: &mut TagGuiApp) {
    egui::Grid::new("remote_settings").show(ui, |ui| {
        ui.label("Server URL");
        ui.add(egui::TextEdit::singleline(&mut app.api_base_url));
        ui.end_row();
        ui.label("API key");
        ui.add(egui::TextEdit::singleline(&mut app.api_key).password(true));
        ui.end_row();
        ui.label("Model (blank = detect)");
        ui.add(egui::TextEdit::singleline(&mut app.api_model_name));
        ui.end_row();
        generation_grid(ui, app);
    });
}

fn generation_grid(ui: &mut egui::Ui, app: &mut TagGuiApp) {
    ui.label("Prompt");
    ui.add(egui::TextEdit::multiline(&mut app.caption_prompt).desired_rows(3));
    ui.end_row();
    ui.label("Max tokens");
    ui.add(egui::DragValue::new(&mut app.max_tokens).range(1..=2000));
    ui.end_row();
    ui.label("Sampling");
    ui.checkbox(&mut app.do_sample, "");
    ui.end_row();
    ui.label("Temperature");
    ui.add(
        egui::DragValue::new(&mut app.temperature)
            .range(0.0..=2.0)
            .speed(0.01),
    );
    ui.end_row();
    ui.label("Test run (0 = off)");
    ui.add(egui::DragValue::new(&mut app.test_run_count).range(0..=1000));
    ui.end_row();
    ui.label("Caption position");
    egui::ComboBox::from_id_salt("caption_position")
        .selected_text(app.caption_position.as_str())
        .show_ui(ui, |ui| {
            for position in [
                tg_core::tags::CaptionPosition::AfterLastTag,
                tg_core::tags::CaptionPosition::BeforeFirstTag,
                tg_core::tags::CaptionPosition::OverwriteFirstTag,
                tg_core::tags::CaptionPosition::OverwriteAllTags,
                tg_core::tags::CaptionPosition::DoNotAdd,
            ] {
                ui.selectable_value(&mut app.caption_position, position, position.as_str());
            }
        });
    ui.end_row();
    // Python: "Apply Preset" / "Apply" next to the preset pickers.
    ui.label("Generation preset");
    ui.horizontal(|ui| {
        let names: Vec<&str> = tg_caption::presets::GENERATION_PRESETS
            .iter()
            .map(|preset| preset.name)
            .collect();
        let index = app
            .generation_preset_index
            .min(names.len().saturating_sub(1));
        egui::ComboBox::from_id_salt("generation_preset")
            .selected_text(names[index])
            .show_ui(ui, |ui| {
                for (i, name) in names.iter().enumerate() {
                    ui.selectable_value(&mut app.generation_preset_index, i, *name);
                }
            });
        if ui.button("Apply").clicked() {
            let preset = tg_caption::presets::GENERATION_PRESETS[index];
            crate::presets::apply_generation_preset(app, &preset);
        }
    });
    ui.end_row();
    ui.label("Load preset");
    ui.horizontal(|ui| {
        let names: Vec<&str> = tg_caption::presets::LOAD_PRESETS
            .iter()
            .map(|preset| preset.name)
            .collect();
        let index = app.load_preset_index.min(names.len().saturating_sub(1));
        egui::ComboBox::from_id_salt("load_preset")
            .selected_text(names[index])
            .show_ui(ui, |ui| {
                for (i, name) in names.iter().enumerate() {
                    ui.selectable_value(&mut app.load_preset_index, i, *name);
                }
            });
        if ui.button("Apply").clicked() {
            let preset = tg_caption::presets::LOAD_PRESETS[index];
            crate::presets::apply_load_preset(app, &preset);
        }
    });
    ui.end_row();
}

fn local_gguf_settings(ui: &mut egui::Ui, app: &mut TagGuiApp) {
    egui::Grid::new("local_settings").show(ui, |ui| {
        ui.label("Model GGUF");
        ui.add(egui::TextEdit::singleline(&mut app.local_model_path));
        ui.end_row();
        ui.label("mmproj GGUF");
        ui.add(egui::TextEdit::singleline(&mut app.local_mmproj_path));
        ui.end_row();
        ui.label("GPU layers");
        ui.add(egui::DragValue::new(&mut app.local_gpu_layers).range(0..=999));
        ui.end_row();
        generation_grid(ui, app);
    });
    ui.small("0 GPU layers = CPU-only; higher values offload more to the         GPU (needs a CUDA/Vulkan build of the binary). Local captioning         runs one image at a time.");
}

fn wd_tagger_settings(ui: &mut egui::Ui, app: &mut TagGuiApp) {
    egui::Grid::new("wd_settings").show(ui, |ui| {
        ui.label("model.onnx path");
        ui.add(egui::TextEdit::singleline(&mut app.wd_model_path));
        ui.end_row();
        ui.label("Min probability");
        ui.add(
            egui::DragValue::new(&mut app.wd_min_probability)
                .range(0.01..=1.0)
                .speed(0.01),
        );
        ui.end_row();
        ui.label("Max tags");
        ui.add(egui::DragValue::new(&mut app.wd_max_tags).range(1..=999));
        ui.end_row();
        ui.label("Tags to exclude");
        ui.add(egui::TextEdit::singleline(&mut app.wd_tags_to_exclude));
        ui.end_row();
        ui.label("Caption position");
        egui::ComboBox::from_id_salt("wd_caption_position")
            .selected_text(app.caption_position.as_str())
            .show_ui(ui, |ui| {
                for position in [
                    tg_core::tags::CaptionPosition::AfterLastTag,
                    tg_core::tags::CaptionPosition::BeforeFirstTag,
                    tg_core::tags::CaptionPosition::OverwriteFirstTag,
                    tg_core::tags::CaptionPosition::OverwriteAllTags,
                    tg_core::tags::CaptionPosition::DoNotAdd,
                ] {
                    ui.selectable_value(&mut app.caption_position, position, position.as_str());
                }
            });
        ui.end_row();
    });
}

fn run_controls(ui: &mut egui::Ui, app: &mut TagGuiApp) {
    ui.horizontal(|ui| {
        if app.caption_running {
            if ui.button("Stop Captioning").clicked() {
                app.stop_captioning();
            }
        } else if ui
            .add_enabled(
                !app.chain.running && !app.ai_compare.running,
                egui::Button::new("Start Captioning"),
            )
            .clicked()
        {
            // Python `generate_captions`: more than one image -> confirm
            // first; a single image starts without the dialog or alert.
            if app.caption_run_target_count() > 1 {
                app.caption_confirm_show_alert = app.settings.show_alert_when_captioning_finished;
                app.caption_confirm_open = true;
            } else {
                app.caption_show_alert = false;
                app.start_captioning();
            }
        }
        if app.caption_running {
            let done = app.caption_done_count;
            let total = app.caption_target_count;
            let eta = app
                .caption_started_at
                .map(|started| {
                    let elapsed = started.elapsed().as_secs_f64();
                    if done > 0 {
                        elapsed / done as f64 * (total - done) as f64
                    } else {
                        0.0
                    }
                })
                .unwrap_or(0.0);
            ui.label(format!("{done} / {total} - ETA {eta:.0} s"));
        }
    });
}

/// "Caption N selected images?" confirmation, ported from Python's
/// `CaptionMultipleImagesDialog`. The alert checkbox persists to settings
/// on toggle (Python `SettingsBigCheckBox`); its value for this run
/// decides whether a finish alert is logged.
pub fn caption_confirm_window(ctx: &egui::Context, app: &mut TagGuiApp) {
    if !app.caption_confirm_open {
        return;
    }
    egui::Window::new("Generate Captions")
        .collapsible(false)
        .resizable(false)
        .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
        .show(ctx, |ui| {
            let count = app.caption_run_target_count();
            ui.label(format!("Caption {count} selected images?"));
            let before = app.caption_confirm_show_alert;
            ui.checkbox(
                &mut app.caption_confirm_show_alert,
                "Show alert when finished",
            );
            if app.caption_confirm_show_alert != before {
                app.settings.show_alert_when_captioning_finished = app.caption_confirm_show_alert;
                crate::presets::persist(app);
            }
            ui.horizontal(|ui| {
                if ui.button("Yes").clicked() {
                    app.caption_confirm_open = false;
                    if app.caption_confirm_runs_chain {
                        // The chain dialog ignores the alert choice
                        // (Python `model_chain_dialog.py`).
                        app.caption_confirm_runs_chain = false;
                        crate::chains::begin_run(app);
                    } else {
                        app.caption_show_alert = app.caption_confirm_show_alert;
                        app.start_captioning();
                    }
                }
                if ui.button("No").clicked() {
                    app.caption_confirm_open = false;
                    app.caption_confirm_runs_chain = false;
                }
            });
        });
}

/// Download GGUF / mmproj / ONNX models from the Hugging Face Hub into
/// the app's models directory (`%APPDATA%/taggui-rs/models`).
fn model_manager(ui: &mut egui::Ui, app: &mut TagGuiApp) {
    egui::CollapsingHeader::new("Model Manager (downloads)")
        .default_open(false)
        .show(ui, |ui| {
            ui.label("Repository id");
            ui.add(egui::TextEdit::singleline(&mut app.download_repo));
            ui.horizontal(|ui| {
                if ui
                    .add_enabled(
                        !app.download_fetching,
                        egui::Button::new("Find model files"),
                    )
                    .clicked()
                {
                    app.fetch_repo_files();
                }
                if app.download_fetching {
                    ui.small("Looking up the repository...");
                }
            });
            ui.small("Quick picks:");
            ui.horizontal_wrapped(|ui| {
                for (label, repo) in [
                    ("Qwen3-VL 4B (GGUF)", "ggml-org/Qwen3-VL-4B-Instruct-GGUF"),
                    ("Qwen3-VL 8B (GGUF)", "ggml-org/Qwen3-VL-8B-Instruct-GGUF"),
                    (
                        "Qwen2.5-VL 7B (GGUF)",
                        "ggml-org/Qwen2.5-VL-7B-Instruct-GGUF",
                    ),
                    (
                        "WD EVA02-Large tagger (ONNX)",
                        "SmilingWolf/wd-eva02-large-tagger-v3",
                    ),
                    (
                        "WD ViT-Large tagger (ONNX)",
                        "SmilingWolf/wd-vit-large-tagger-v3",
                    ),
                ] {
                    if ui.small_button(label).clicked() {
                        app.download_repo = repo.to_owned();
                        app.fetch_repo_files();
                    }
                }
            });
            ui.label("Files (auto-filled by Find model files; edit to taste)");
            ui.add(egui::TextEdit::singleline(&mut app.download_files));
            if ui
                .add_enabled(!app.download_active, egui::Button::new("Download"))
                .clicked()
            {
                app.start_download();
            }
            for line in &app.download_progress {
                ui.label(line);
            }
        });
}

/// Bottom panel: the captioning log (the Python app's console dock).
pub fn log_panel(ctx: &egui::Context, app: &mut TagGuiApp) {
    egui::TopBottomPanel::bottom("log")
        .default_height(120.0)
        .resizable(true)
        .show(ctx, |ui| {
            ui.heading("Console");
            egui::ScrollArea::vertical()
                .stick_to_bottom(true)
                .show(ui, |ui| {
                    for line in &app.log {
                        ui.label(line);
                    }
                });
        });
}
