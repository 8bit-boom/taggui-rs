//! Panel layout, mirroring the Python app's docks: image list (left),
//! image viewer (center), tag editor + Auto-Captioner (right).

use std::ops::Range;

use egui::{Color32, Vec2};

use crate::app::TagGuiApp;

/// A settings label that explains itself on hover.
fn hint_label(ui: &mut egui::Ui, text: &str, tip: &str) {
    ui.add(egui::Label::new(text).sense(egui::Sense::hover()))
        .on_hover_text(tip);
}

/// Top bar: folder opening, the filter input, and counters.
pub fn top_bar(ctx: &egui::Context, app: &mut TagGuiApp) {
    egui::TopBottomPanel::top("top_bar").show(ctx, |ui| {
        ui.horizontal(|ui| {
            if ui
                .button("Open Folder...")
                .on_hover_text(
                    "Open a folder of images (you can also drop a folder onto the window).",
                )
                .clicked()
            {
                if let Some(folder) = rfd::FileDialog::new().pick_folder() {
                    app.open_folder(folder);
                }
            }
            let recent = app.settings.recent_folders.clone();
            ui.add_enabled_ui(!recent.is_empty(), |ui| {
                ui.menu_button("Recent", |ui| {
                    for folder in &recent {
                        if ui.button(folder).clicked() {
                            app.open_folder(std::path::PathBuf::from(folder));
                            ui.close();
                        }
                    }
                });
            });
            ui.menu_button("View", |ui| {
                ui.checkbox(&mut app.show_presets, "Tag presets");
                ui.checkbox(&mut app.show_tags, "Tag editor");
                ui.checkbox(&mut app.show_captioner, "Auto-captioner");
                ui.checkbox(&mut app.show_dataset, "Dataset statistics");
            });
            if ui
                .button("Settings...")
                .on_hover_text("Application settings.")
                .clicked()
            {
                app.settings_open = true;
            }
            if ui
                .button("Convert Images...")
                .on_hover_text("Batch-convert images to another format.")
                .clicked()
            {
                crate::convert::open(app);
            }
            if ui
                .button("Open logs")
                .on_hover_text(crate::logging::log_dir().display().to_string())
                .clicked()
            {
                crate::logging::open_log_dir();
            }
            if ui
                .button("Health...")
                .on_hover_text("Report possible dataset problems (missing captions, tag counts, small or odd-shaped images). Changes nothing.")
                .clicked()
            {
                app.health_open = true;
            }
            if ui
                .button("Duplicates...")
                .on_hover_text("Find near-duplicate images by comparing their appearance. Changes nothing.")
                .clicked()
            {
                app.dupes_open = true;
            }
            if ui
                .button("Review...")
                .on_hover_text("Step through the images one by one, approving or flagging their captions. Changes nothing.")
                .clicked()
            {
                app.review_open = true;
            }
            if ui
                .button("Compare Prompts...")
                .on_hover_text("Caption the same images with two prompts and compare the results.")
                .clicked()
            {
                crate::compare::open(app);
            }
            let filter_response = ui.add(
                egui::TextEdit::singleline(&mut app.filter_text)
                    .hint_text("Filter images (e.g. tags:>3 AND ext:png)")
                    .desired_width(280.0),
            );
            if std::mem::take(&mut app.focus_filter) {
                filter_response.request_focus();
            }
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

/// Side of a grid cell (a square thumbnail box).
const GRID_CELL: f32 = 96.0;
/// Gap between list rows and grid cells.
const GAP: f32 = 4.0;
/// Height of one list row, gap included. The thumbnail box is 100 high,
/// the name label sits below it.
const LIST_ROW_H: f32 = 132.0;
/// Height of a list thumbnail box.
const LIST_THUMB_H: f32 = 100.0;

/// Grid columns that fit `width`: `floor((width + GAP) / (GRID_CELL + GAP))`,
/// never fewer than one.
pub fn grid_columns(width: f32) -> usize {
    (((width + GAP) / (GRID_CELL + GAP)).floor() as usize).max(1)
}

/// Left panel: the image list with thumbnails, like the Python app's
/// image list dock.
pub fn image_list(ctx: &egui::Context, app: &mut TagGuiApp) {
    egui::SidePanel::left("image_list")
        .resizable(true)
        .default_width(if app.grid_view { 420.0 } else { 230.0 })
        .min_width(150.0)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.selectable_value(&mut app.grid_view, false, "List");
                ui.selectable_value(&mut app.grid_view, true, "Grid");
                if app.multi_selected.len() > 1 {
                    ui.label(format!("{} selected", app.multi_selected.len()));
                }
            });
            ui.separator();
            image_list_body(ui, app);
        });
}

/// The virtualised rows of the image list. Only the rows on screen (plus
/// a prefetch margin) are laid out, and their thumbnails are requested.
fn image_list_body(ui: &mut egui::Ui, app: &mut TagGuiApp) {
    ui.spacing_mut().item_spacing = Vec2::splat(GAP);
    let grid = app.grid_view;
    let total = app.visible_indices.len();
    // Grid columns, measured without the scrollbar's share of the width.
    let width = ui.available_width() - ui.spacing().scroll.allocated_width();
    let columns = if grid { grid_columns(width) } else { 1 };
    let rows = total.div_ceil(columns);
    // Row height without the gap (ScrollArea::show_rows adds the gap).
    let (row_height, row_pitch) = if grid {
        (GRID_CELL, GRID_CELL + GAP)
    } else {
        (LIST_ROW_H - GAP, LIST_ROW_H)
    };

    let mut scroll = egui::ScrollArea::vertical();
    if std::mem::take(&mut app.scroll_to_selected) {
        let selected_pos = app
            .selected
            .and_then(|selected| app.visible_indices.iter().position(|&i| i == selected));
        if let Some(pos) = selected_pos {
            let row = pos / columns;
            let shown = app.list_shown_rows.clone();
            if row < shown.start {
                scroll = scroll.vertical_scroll_offset(row as f32 * row_pitch);
            } else if row >= shown.end {
                // Bring the row to the bottom edge of the viewport.
                let offset = (row + 1) as f32 * row_pitch - ui.available_height();
                scroll = scroll.vertical_scroll_offset(offset.max(0.0));
            }
        }
    }

    scroll.show_rows(ui, row_height, rows, |ui, range| {
        app.list_shown_rows = range.clone();
        // Image positions (into `visible_indices`) for a row range.
        let to_positions =
            |rows: Range<usize>| (rows.start * columns).min(total)..(rows.end * columns).min(total);
        // Thumbnails for the shown rows plus one screenful on each side,
        // the shown rows first so they decode first.
        let margin = range.len().max(1);
        let below = range.end..(range.end + margin).min(rows);
        let above = range.start.saturating_sub(margin)..range.start;
        let wanted: Vec<usize> = to_positions(range.clone())
            .chain(to_positions(below))
            .chain(to_positions(above))
            .map(|pos| app.visible_indices[pos])
            .collect();
        if let Some(&first) = app.visible_indices.get(to_positions(range.clone()).start) {
            app.thumb_focus = first;
        }
        app.request_thumbnails(wanted.into_iter());

        if grid {
            for row in range {
                ui.horizontal(|ui| {
                    for pos in to_positions(row..row + 1) {
                        let index = app.visible_indices[pos];
                        grid_cell(ui, app, index);
                    }
                });
            }
        } else {
            for pos in range {
                let index = app.visible_indices[pos];
                list_row(ui, app, index);
            }
        }
    });
}

fn is_highlighted(app: &TagGuiApp, index: usize) -> bool {
    app.selected == Some(index) || app.multi_selected.contains(&index)
}

fn draw_selection(ui: &egui::Ui, app: &TagGuiApp, index: usize, rect: egui::Rect) {
    if is_highlighted(app, index) {
        let primary = app.selected == Some(index);
        let color = if primary {
            Color32::from_rgb(0, 120, 215)
        } else {
            Color32::from_rgb(100, 160, 220)
        };
        // Width differs too, so primary vs. secondary is not colour-only.
        let width = if primary { 3.0_f32 } else { 1.5_f32 };
        ui.painter().rect_stroke(
            rect,
            2.0,
            egui::Stroke::new(width, color),
            egui::StrokeKind::Inside,
        );
    }
}

fn handle_click(ui: &egui::Ui, app: &mut TagGuiApp, index: usize, response: &egui::Response) {
    if response.clicked() {
        let (ctrl, shift) = ui.input(|i| (i.modifiers.command, i.modifiers.shift));
        app.click_image(index, ctrl, shift);
    }
}

fn grid_cell(ui: &mut egui::Ui, app: &mut TagGuiApp, index: usize) {
    let (rect, response) = ui.allocate_exact_size(Vec2::splat(GRID_CELL), egui::Sense::click());
    ui.painter()
        .rect_filled(rect, 2.0, ui.visuals().faint_bg_color);
    if let Some(handle) = app.thumbnails.get(&index) {
        let size = handle.size_vec2();
        let scale = (GRID_CELL / size.x.max(1.0)).min(GRID_CELL / size.y.max(1.0));
        let fitted = size * scale;
        let image_rect = egui::Rect::from_center_size(rect.center(), fitted);
        egui::Image::new(handle).paint_at(ui, image_rect);
    }
    let name = app.images[index]
        .path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    let response = response.on_hover_text(name);
    draw_selection(ui, app, index, rect);
    handle_click(ui, app, index, &response);
}

fn list_row(ui: &mut egui::Ui, app: &mut TagGuiApp, index: usize) {
    let name = app.images[index]
        .path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    // Thumbnail on top, one-line name below: long hash-style file names no
    // longer wrap into a ragged column beside the picture. Every row takes
    // the same height so the virtualised list can skip off-screen rows.
    let tag_count = app.images[index].tags.len();
    let width = ui.available_width().clamp(60.0, 220.0);
    let (rect, response) =
        ui.allocate_exact_size(Vec2::new(width, LIST_ROW_H - GAP), egui::Sense::click());
    let thumb_rect = egui::Rect::from_min_size(rect.min, Vec2::new(width, LIST_THUMB_H));
    ui.painter()
        .rect_filled(thumb_rect, 2.0, ui.visuals().faint_bg_color);
    if let Some(handle) = app.thumbnails.get(&index) {
        let size = handle.size_vec2();
        let scale = (width / size.x.max(1.0))
            .min(LIST_THUMB_H / size.y.max(1.0))
            .min(1.0);
        let fitted = size * scale;
        let image_rect = egui::Rect::from_center_size(thumb_rect.center(), fitted);
        egui::Image::new(handle).paint_at(ui, image_rect);
    }
    // A child UI does not advance the row's cursor, so the label stays
    // inside the row's fixed height.
    let label_rect = egui::Rect::from_min_max(
        egui::pos2(rect.left(), thumb_rect.bottom() + GAP),
        rect.right_bottom(),
    );
    let mut label_ui = ui.new_child(egui::UiBuilder::new().max_rect(label_rect));
    label_ui
        .add(egui::Label::new(&name).truncate())
        .on_hover_text(format!("{name}\n{tag_count} tags"));
    let response = response.on_hover_text(format!("{name}\n{tag_count} tags"));
    draw_selection(ui, app, index, rect);
    handle_click(ui, app, index, &response);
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
        // Zoom with the scroll wheel, keeping the point under the cursor fixed.
        let scroll = ctx.input(|input| input.raw_scroll_delta.y);
        if response.hovered() && scroll != 0.0 {
            let old_zoom = app.zoom;
            let new_zoom = (old_zoom * (1.0 + scroll / 600.0)).clamp(0.05, 20.0);
            if let Some(pointer) = response.hover_pos() {
                app.pan = zoom_pan(app.pan, pointer - rect.center(), new_zoom / old_zoom);
            }
            app.zoom = new_zoom;
        }
        // Pan with dragging.
        if response.dragged() {
            app.pan += response.drag_delta();
        }
        // Double-click or `F`: fit to the window. `1`: actual size (100%).
        let typing = ctx.wants_keyboard_input();
        let (fit_key, actual_key) = ctx.input(|input| {
            (
                input.key_pressed(egui::Key::F) && !input.modifiers.any(),
                input.key_pressed(egui::Key::Num1) && !input.modifiers.any(),
            )
        });
        if response.double_clicked() || (fit_key && !typing) {
            app.zoom = 1.0;
            app.pan = Vec2::ZERO;
        } else if actual_key && !typing {
            app.zoom = (1.0 / fit_scale.max(f32::EPSILON)).clamp(0.05, 20.0);
            app.pan = Vec2::ZERO;
        }
        let center = rect.center() + app.pan;
        let draw_rect = egui::Rect::from_center_size(center, target_size);
        let uv = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
        ui.painter()
            .image(handle.id(), draw_rect, uv, Color32::WHITE);
        // Status overlay: size and zoom, so the view state is never a guess.
        let name = app.images[selected]
            .path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        let overlay = format!(
            "{name}  {}x{}  {:.0}%   (double-click or F: fit, 1: 100%)",
            image_size.x as u32,
            image_size.y as u32,
            scale * 100.0
        );
        ui.painter().text(
            rect.left_bottom() + Vec2::new(8.0, -8.0),
            egui::Align2::LEFT_BOTTOM,
            overlay,
            egui::FontId::proportional(12.0),
            ui.visuals().weak_text_color(),
        );
    });
}

/// New pan after zooming by `ratio` about `cursor` (relative to the view
/// centre), so the image point under the cursor stays put.
pub fn zoom_pan(pan: Vec2, cursor: Vec2, ratio: f32) -> Vec2 {
    cursor - (cursor - pan) * ratio
}

/// Right panel: the tag editor for the selected image.
pub fn tag_editor(ctx: &egui::Context, app: &mut TagGuiApp) {
    egui::SidePanel::right("tag_editor")
        .resizable(true)
        .default_width(300.0)
        .min_width(220.0)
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
            crate::tag_list::tag_list_ui(ui, app);
            ui.separator();
            let tag_count = app
                .selected
                .and_then(|index| app.images.get(index))
                .map(|image| image.tags.len())
                .unwrap_or(0);
            if app.token_counter.is_none() {
                app.token_counter = tg_core::filter::TokenCounter::bundled().ok();
            }
            if let (Some(counter), Some(index)) = (&app.token_counter, app.selected) {
                let caption = app.images[index]
                    .tags
                    .join(&app.settings.effective_tag_separator());
                let tokens = counter.token_count(&caption);
                let text = format!("{tokens} / {} tokens", tg_core::stats::MAX_TOKEN_COUNT);
                if tokens > tg_core::stats::MAX_TOKEN_COUNT {
                    ui.colored_label(ui.visuals().error_fg_color, text);
                } else {
                    ui.label(text);
                }
            }
            ui.label(format!(
                "{tag_count} tags - saved to the .txt sidecar \
                on every change. Up/Down switches images, Ctrl+Z undoes."
            ));
        });
}

/// The failed captions of the last run: retry, copy, and a scrollable list
/// where clicking a row selects its image.
fn failures_list(ui: &mut egui::Ui, app: &mut TagGuiApp) {
    let mut retry = false;
    let mut select: Option<usize> = None;
    egui::CollapsingHeader::new(format!("{} failed", app.caption_failures.len()))
        .default_open(true)
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                let retry_button =
                    ui.add_enabled(!app.caption_running, egui::Button::new("Retry failed"));
                retry = retry_button.clicked();
                if ui.button("Copy errors").clicked() {
                    let text = app
                        .caption_failures
                        .iter()
                        .map(|failure| format!("{}: {}", failure.name, failure.error))
                        .collect::<Vec<_>>()
                        .join("\n");
                    ui.ctx().copy_text(text);
                }
            });
            egui::ScrollArea::vertical()
                .max_height(160.0)
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    for failure in &app.caption_failures {
                        let text = egui::RichText::new(format!(
                            "Error: {}: {}",
                            failure.name, failure.error
                        ))
                        .color(ui.visuals().error_fg_color);
                        let response = ui
                            .add(egui::Button::selectable(false, text))
                            .on_hover_text(failure.error.as_str());
                        if let (true, Some(index)) = (response.clicked(), failure.index) {
                            select = Some(index);
                        }
                    }
                });
        });
    if retry {
        app.retry_failed_captions();
    }
    if let Some(index) = select {
        app.select(index);
    }
}

/// Right panel (below tags): the Auto-Captioner with backend selection,
/// per-backend settings, and a model downloader.
pub fn captioner(ctx: &egui::Context, app: &mut TagGuiApp) {
    egui::SidePanel::right("auto_captioner")
        .resizable(true)
        .default_width(320.0)
        .min_width(260.0)
        .show(ctx, |ui| {
            // Start/Stop and progress stay pinned at the bottom so they are
            // always reachable however long the settings above get.
            egui::TopBottomPanel::bottom("caption_run").show_inside(ui, |ui| {
                ui.add_space(4.0);
                run_controls(ui, app);
                if !app.caption_failures.is_empty() {
                    ui.separator();
                    failures_list(ui, app);
                }
                ui.add_space(4.0);
            });
            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.heading("Auto-Captioner");
                    crate::presets::profiles_row(ui, app);
                    ui.horizontal(|ui| {
                        // Python refuses to open the chain dialog while a normal
                        // captioning run shares the model cache.
                        let response = ui.add_enabled(
                            !app.caption_running,
                            egui::Button::new("Model Chains..."),
                        );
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
                    let previous_backend = app.backend;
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
                    if app.backend != previous_backend {
                        crate::presets::switch_backend_settings(app, previous_backend);
                    }
                    ui.separator();
                    match app.backend {
                        crate::app::CaptionBackend::RemoteApi => {
                            remote_api_settings(ui, app);
                            crate::vllm_server::panel(ui, app);
                        }
                        crate::app::CaptionBackend::LocalGguf => {
                            local_gguf_settings(ui, app);
                        }
                        crate::app::CaptionBackend::WdTagger => {
                            wd_tagger_settings(ui, app);
                        }
                    }
                    ui.separator();
                    model_manager(ui, app);
                });
        });
}

fn remote_api_settings(ui: &mut egui::Ui, app: &mut TagGuiApp) {
    egui::Grid::new("remote_settings").show(ui, |ui| {
        hint_label(ui, "Server URL", "Base URL of an OpenAI-compatible server (vLLM, SGLang, llama-server...), e.g. http://127.0.0.1:8000/v1.");
        ui.add(egui::TextEdit::singleline(&mut app.api_base_url));
        ui.end_row();
        hint_label(ui, "API key", "Only needed if the server requires one. Stored in your settings file.");
        ui.add(egui::TextEdit::singleline(&mut app.api_key).password(true));
        ui.end_row();
        hint_label(ui, "Model (blank = detect)", "Model name sent to the server. Leave blank to use the first model the server reports.");
        ui.add(egui::TextEdit::singleline(&mut app.api_model_name));
        ui.end_row();
        hint_label(
            ui,
            "Max image side (px)",
            "Shrink the longest side of each image to this many pixels before sending it to the server (0 = send the original). Lowers upload size; the server still applies its own limits.",
        );
        ui.add(
            egui::DragValue::new(&mut app.remote_max_side)
                .range(0..=8192)
                .speed(16),
        );
        ui.end_row();
        generation_grid(ui, app);
    });
    sampling_section(ui, app);
    output_cleanup_section(ui, app);
}

/// Collapsible advanced generation parameters.
fn sampling_section(ui: &mut egui::Ui, app: &mut TagGuiApp) {
    egui::CollapsingHeader::new("Generation parameters")
        .default_open(false)
        .show(ui, |ui| {
            egui::Grid::new("sampling_settings").show(ui, |ui| sampling_grid(ui, app));
        });
}

/// Collapsible cleanup of the model's reply before it is saved as a caption
/// (language-model backends only; the WD tagger never shows it).
fn output_cleanup_section(ui: &mut egui::Ui, app: &mut TagGuiApp) {
    egui::CollapsingHeader::new("Output cleanup")
        .default_open(false)
        .show(ui, |ui| {
            egui::Grid::new("output_cleanup_settings").show(ui, |ui| {
                hint_label(
                    ui,
                    "Markdown",
                    "Models often wrap captions in markdown. Removes **bold**, __underline__, # headings, - and * bullets and ``` fences; the words are kept.",
                );
                ui.checkbox(&mut app.strip_markdown, "Strip markdown (bold, headings, bullets)");
                ui.end_row();
                hint_label(
                    ui,
                    "Preamble",
                    "Drops a chatty first line such as \"Here is the caption:\" when a caption follows it.",
                );
                ui.checkbox(&mut app.strip_preamble, "Strip 'Here is the caption:' preambles");
                ui.end_row();
                hint_label(
                    ui,
                    "Whitespace",
                    "Removes trailing spaces, squeezes repeated spaces and extra blank lines, and trims the caption's ends.",
                );
                ui.checkbox(&mut app.collapse_whitespace, "Tidy whitespace");
                ui.end_row();
                hint_label(
                    ui,
                    "Trigger word",
                    "A word every caption should start or end with, such as a LoRA trigger word. Added only if the caption does not already have it. Empty captions get no trigger word.",
                );
                ui.add(
                    egui::TextEdit::singleline(&mut app.trigger_word)
                        .hint_text("optional, e.g. a LoRA trigger"),
                );
                ui.end_row();
                hint_label(
                    ui,
                    "Trigger position",
                    "Where the trigger word goes. Needs a trigger word.",
                );
                let has_trigger = !app.trigger_word.trim().is_empty();
                ui.add_enabled_ui(has_trigger, |ui| {
                    ui.checkbox(
                        &mut app.trigger_prepend,
                        "Put trigger word first (otherwise last)",
                    );
                });
                ui.end_row();
                hint_label(
                    ui,
                    "Refusals",
                    "Model replies such as \"I'm sorry, I cannot...\" and empty or very short captions.",
                );
                ui.checkbox(
                    &mut app.validate_captions,
                    "Skip captions that look like refusals or are empty",
                )
                .on_hover_text(
                    "Such captions are reported as failures and not saved, so they never overwrite a good caption. Use Retry failed afterwards.",
                );
                ui.end_row();
            });
        });
}

/// Target image-generation models of the prompt template library
/// (`PROMPT_TEMPLATE_MODELS`, in Python's order).
pub const TEMPLATE_MODELS: [&str; 6] = [
    "SDXL",
    "Flux.1",
    "Flux.2",
    "Z-Image",
    "Krea 2 Turbo",
    "Anima",
];

/// `insert_prompt_template`: template for model + purpose, plus the
/// captioning-model suffix when one is chosen.
pub fn build_template_prompt(model: &str, purpose: &str, captioner: &str) -> Option<String> {
    let template = tg_caption::prompt_templates::prompt_template(model, purpose)?;
    Some(
        match tg_caption::prompt_templates::captioner_suffix(captioner) {
            Some(suffix) => format!("{template} {suffix}"),
            None => template.to_owned(),
        },
    )
}

fn prompt_template_picker(ui: &mut egui::Ui, app: &mut TagGuiApp) {
    use tg_caption::prompt_templates::{CAPTIONERS, PURPOSES};
    let (mut model, mut purpose, mut captioner) = app.template_pick;
    egui::ComboBox::from_id_salt("tpl_model")
        .selected_text(TEMPLATE_MODELS[model])
        .show_ui(ui, |ui| {
            for (i, name) in TEMPLATE_MODELS.iter().enumerate() {
                ui.selectable_value(&mut model, i, *name);
            }
        });
    egui::ComboBox::from_id_salt("tpl_purpose")
        .selected_text(PURPOSES[purpose])
        .show_ui(ui, |ui| {
            // Two groups: the short everyday purposes, then the long-form
            // "Detailed ..." ones.
            for (heading, detailed) in [("Basic", false), ("Detailed", true)] {
                ui.label(egui::RichText::new(heading).weak().small());
                for (i, name) in PURPOSES.iter().enumerate() {
                    if name.starts_with("Detailed") == detailed {
                        ui.selectable_value(&mut purpose, i, *name);
                    }
                }
                if !detailed {
                    ui.separator();
                }
            }
        });
    egui::ComboBox::from_id_salt("tpl_captioner")
        .selected_text(CAPTIONERS[captioner])
        .show_ui(ui, |ui| {
            for (i, name) in CAPTIONERS.iter().enumerate() {
                ui.selectable_value(&mut captioner, i, *name);
            }
        });
    app.template_pick = (model, purpose, captioner);
    if ui.button("Insert prompt template").clicked() {
        if let Some(prompt) = build_template_prompt(
            TEMPLATE_MODELS[model],
            PURPOSES[purpose],
            CAPTIONERS[captioner],
        ) {
            app.caption_prompt = prompt;
            // The long-form templates write several paragraphs; the usual
            // 300-token limit would cut them off mid-sentence.
            if PURPOSES[purpose].starts_with("Detailed") && app.max_tokens < 1024 {
                app.max_tokens = 1024;
                app.log("Max tokens raised to 1024 for a detailed template.");
            }
        }
    }
}

fn generation_grid(ui: &mut egui::Ui, app: &mut TagGuiApp) {
    hint_label(
        ui,
        "Prompt",
        "The instruction sent to the model together with each image.",
    );
    ui.add(egui::TextEdit::multiline(&mut app.caption_prompt).desired_rows(3));
    ui.end_row();
    hint_label(
        ui,
        "Prompt template",
        "Pick a ready-made prompt for a target image model and purpose, then press Insert.",
    );
    ui.vertical(|ui| prompt_template_picker(ui, app));
    ui.end_row();
    hint_label(
        ui,
        "Max tokens",
        "Longest caption to generate, in tokens (about 0.75 words each).",
    );
    ui.add(egui::DragValue::new(&mut app.max_tokens).range(1..=2000));
    ui.end_row();
    hint_label(
        ui,
        "Thinking",
        "For reasoning models (Qwen3.x and similar) that emit <think>…</think> before the answer.",
    );
    ui.vertical(|ui| {
        ui.checkbox(&mut app.disable_thinking, "Disable thinking")
            .on_hover_text("Ask the model to skip its reasoning: faster, and nothing to clean up.");
        ui.add_enabled_ui(!app.disable_thinking, |ui| {
            ui.checkbox(&mut app.keep_thinking, "Save reasoning to .think.txt")
                .on_hover_text(
                    "Write the model's <think> reasoning to <image>.think.txt next to each image. The caption itself stays clean.",
                );
        });
    });
    ui.end_row();
    hint_label(
        ui,
        "Skip tagged images",
        "Leave images that already have tags untouched.",
    );
    ui.checkbox(
        &mut app.skip_already_captioned,
        "Skip images that already have tags",
    );
    ui.end_row();
    hint_label(ui, "Test run (0 = off)", "Caption only the first N images to check settings before a full run. 0 captions everything selected.");
    ui.add(egui::DragValue::new(&mut app.test_run_count).range(0..=1000));
    ui.end_row();
    hint_label(
        ui,
        "Caption position",
        "Where the new caption goes among the image's existing tags.",
    );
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
}

/// Advanced sampling knobs and preset pickers (collapsed by default).
fn sampling_grid(ui: &mut egui::Ui, app: &mut TagGuiApp) {
    hint_label(ui, "Sampling", "On: randomised output using temperature/top-k/top-p. Off: always the most likely token (repeatable).");
    ui.checkbox(&mut app.do_sample, "");
    ui.end_row();
    hint_label(
        ui,
        "Temperature",
        "Higher = more varied captions, lower = more predictable. Only used with Sampling on.",
    );
    ui.add(
        egui::DragValue::new(&mut app.temperature)
            .range(0.0..=2.0)
            .speed(0.01),
    );
    ui.end_row();
    hint_label(
        ui,
        "Top-k",
        "Only choose among the k most likely next tokens (0 = no limit).",
    );
    ui.add(egui::DragValue::new(&mut app.settings.top_k).range(0..=1000));
    ui.end_row();
    hint_label(
        ui,
        "Top-p",
        "Only choose among the most likely tokens whose probabilities add up to p.",
    );
    ui.add(
        egui::DragValue::new(&mut app.settings.top_p)
            .range(0.0..=1.0)
            .speed(0.01),
    );
    ui.end_row();
    hint_label(
        ui,
        "Repetition penalty",
        "Above 1.0 discourages repeating the same words.",
    );
    ui.add(
        egui::DragValue::new(&mut app.settings.repetition_penalty)
            .range(0.5..=2.0)
            .speed(0.01),
    );
    ui.end_row();
    // Python: "Apply Preset" / "Apply" next to the preset pickers.
    hint_label(
        ui,
        "Generation preset",
        "Recommended sampling values for a model family. Press Apply to use them.",
    );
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
    hint_label(ui, "Load preset", "Recommended local-model settings (GPU layers etc.) for a model class. Press Apply to use them.");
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

/// Repo id of the model whose files `path` points into (cheap: a prefix
/// check against the models directory, no disk access).
fn repo_of_path(app: &TagGuiApp, path: &str) -> Option<String> {
    let relative = std::path::Path::new(path.trim())
        .strip_prefix(app.models_dir())
        .ok()?;
    let mut parts = relative.components();
    let owner = parts.next()?.as_os_str().to_string_lossy().into_owned();
    let name = parts.next()?.as_os_str().to_string_lossy().into_owned();
    Some(format!("{owner}/{name}"))
}

/// The model list (user models + built-in catalog). Choosing a downloaded
/// model fills the path fields; choosing a missing one downloads it.
fn model_picker(ui: &mut egui::Ui, app: &mut TagGuiApp, kind: tg_caption::catalog::ModelKind) {
    let current_path = match kind {
        tg_caption::catalog::ModelKind::Gguf => app.local_model_path.clone(),
        tg_caption::catalog::ModelKind::WdTagger => app.wd_model_path.clone(),
    };
    let selected_text = match repo_of_path(app, &current_path) {
        Some(repo) => repo,
        None if current_path.trim().is_empty() => "Choose a model...".to_owned(),
        None => "(custom path)".to_owned(),
    };
    let mut chosen: Option<(String, bool)> = None;
    ui.horizontal(|ui| {
        ui.label("Model");
        egui::ComboBox::from_id_salt(("model_picker", kind as u8))
            .width(250.0)
            .selected_text(selected_text)
            .show_ui(ui, |ui| {
                for (repo, label, downloaded) in app.model_choices(kind) {
                    if ui.selectable_label(false, label).clicked() {
                        chosen = Some((repo, downloaded));
                    }
                }
            });
    });
    if let Some((repo, downloaded)) = chosen {
        if downloaded {
            app.select_model_with_projector(&repo);
        } else if !app.download_active {
            app.download_repo = repo;
            app.download_files.clear();
            app.start_download();
        }
    }
    if app.download_active {
        ui.horizontal(|ui| {
            ui.spinner();
            ui.small(
                app.download_pending
                    .as_deref()
                    .map(|repo| format!("Downloading {repo}..."))
                    .unwrap_or_default(),
            );
        });
        for line in &app.download_progress {
            ui.small(line);
        }
    }
}

fn local_gguf_settings(ui: &mut egui::Ui, app: &mut TagGuiApp) {
    model_picker(ui, app, tg_caption::catalog::ModelKind::Gguf);
    egui::Grid::new("local_settings").show(ui, |ui| {
        hint_label(ui, "Model GGUF", "Path to the model weights (.gguf).");
        ui.add(egui::TextEdit::singleline(&mut app.local_model_path));
        ui.end_row();
        hint_label(ui, "mmproj GGUF", "Path to the image projector (mmproj .gguf). Vision models cannot see images without it.");
        ui.add(egui::TextEdit::singleline(&mut app.local_mmproj_path));
        ui.end_row();
        hint_label(ui, "GPU layers", "How many model layers to put on the GPU. 0 = CPU only, 999 = everything that fits.");
        ui.add(egui::DragValue::new(&mut app.local_gpu_layers).range(0..=999));
        ui.end_row();
        hint_label(
            ui,
            "Image tokens (min / max)",
            "Detail the model sees per image. Qwen-VL style models scale each image to between these token counts (about 1000 tokens is 1 megapixel): higher = finer detail but slower and more memory. Fixed-resolution models (JoyCaption, LLaVA) ignore this.",
        );
        ui.horizontal(|ui| {
            ui.add(
                egui::DragValue::new(&mut app.image_min_tokens)
                    .range(64..=8192)
                    .speed(16),
            );
            ui.label("-");
            ui.add(
                egui::DragValue::new(&mut app.image_max_tokens)
                    .range(64..=8192)
                    .speed(16),
            );
        });
        app.image_max_tokens = app.image_max_tokens.max(app.image_min_tokens);
        ui.end_row();
        generation_grid(ui, app);
    });
    sampling_section(ui, app);
    output_cleanup_section(ui, app);
    ui.small("0 GPU layers = CPU-only; higher values offload more to the         GPU (needs a CUDA/Vulkan build of the binary). Local captioning         runs one image at a time.");
}

fn wd_tagger_settings(ui: &mut egui::Ui, app: &mut TagGuiApp) {
    model_picker(ui, app, tg_caption::catalog::ModelKind::WdTagger);
    egui::Grid::new("wd_settings").show(ui, |ui| {
        hint_label(
            ui,
            "model.onnx path",
            "Path to the WD tagger model.onnx. selected_tags.csv must sit next to it.",
        );
        ui.add(egui::TextEdit::singleline(&mut app.wd_model_path));
        ui.end_row();
        hint_label(
            ui,
            "Min probability",
            "Only keep tags the tagger is at least this sure about (0.35 is a common choice).",
        );
        ui.add(
            egui::DragValue::new(&mut app.wd_min_probability)
                .range(0.01..=1.0)
                .speed(0.01),
        );
        ui.end_row();
        hint_label(
            ui,
            "Max tags",
            "Keep at most this many tags per image, most likely first.",
        );
        ui.add(egui::DragValue::new(&mut app.wd_max_tags).range(1..=999));
        ui.end_row();
        hint_label(ui, "Tags to exclude", "Comma-separated tags to never add.");
        ui.add(egui::TextEdit::singleline(&mut app.wd_tags_to_exclude));
        ui.end_row();
        hint_label(
            ui,
            "Caption position",
            "Where the new caption goes among the image's existing tags.",
        );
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
            let fraction = if total > 0 {
                done as f32 / total as f32
            } else {
                0.0
            };
            ui.add(
                egui::ProgressBar::new(fraction)
                    .desired_width(180.0)
                    .text(format!("{done} / {total} - ETA {eta:.0} s")),
            );
        }
    });
}

/// Start a near-duplicate scan on a background thread. Each image is hashed
/// (progress is published through an atomic counter), then the groups are
/// sent back over a channel that `poll_dupe_job` reads each frame.
fn start_dupe_scan(ctx: &egui::Context, app: &mut TagGuiApp) {
    if app.dupes_job.is_some() || app.images.is_empty() {
        return;
    }
    let paths: Vec<(usize, std::path::PathBuf)> = app
        .images
        .iter()
        .enumerate()
        .map(|(index, image)| (index, image.path.clone()))
        .collect();
    let total = paths.len();
    let max_distance = app.dupes_max_distance;
    let done = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let (sender, receiver) = std::sync::mpsc::channel();
    let worker_done = std::sync::Arc::clone(&done);
    let worker_cancel = std::sync::Arc::clone(&cancel);
    let worker_ctx = ctx.clone();
    std::thread::spawn(move || {
        let mut hashes = Vec::with_capacity(paths.len());
        for (index, path) in paths {
            if worker_cancel.load(std::sync::atomic::Ordering::Relaxed) {
                return;
            }
            if let Some(hash) = tg_core::dupes::dhash_file(&path) {
                hashes.push((index, hash));
            }
            worker_done.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            worker_ctx.request_repaint();
        }
        let groups = tg_core::dupes::group_similar(&hashes, max_distance);
        let _ = sender.send(groups);
        worker_ctx.request_repaint();
    });
    app.dupes_groups.clear();
    app.dupes_job = Some(crate::app::DupeJob {
        done,
        total,
        cancel,
        result: receiver,
    });
}

/// Collect the result of a finished near-duplicate scan, if there is one.
fn poll_dupe_job(app: &mut TagGuiApp) {
    let Some(job) = app.dupes_job.as_ref() else {
        return;
    };
    match job.result.try_recv() {
        Ok(groups) => {
            app.dupes_groups = groups;
            app.dupes_job = None;
        }
        // The worker stopped without a result (cancelled or it panicked).
        Err(std::sync::mpsc::TryRecvError::Disconnected) => app.dupes_job = None,
        Err(std::sync::mpsc::TryRecvError::Empty) => {}
    }
}

/// Near-duplicate window (report only): a difference threshold, a run
/// button that hashes the loaded images in the background, and the groups
/// found. Clicking a file name selects that image.
pub fn dupes_window(ctx: &egui::Context, app: &mut TagGuiApp) {
    // Poll even while the window is closed, so a finished scan is collected.
    poll_dupe_job(app);
    if app.dupes_job.is_some() {
        ctx.request_repaint_after(std::time::Duration::from_millis(100));
    }
    if !app.dupes_open {
        return;
    }
    let mut is_open = app.dupes_open;
    let mut clicked = None;
    let mut start = false;
    egui::Window::new("Near-duplicate images")
        .id(egui::Id::new("near_duplicates"))
        .default_width(560.0)
        .open(&mut is_open)
        .show(ctx, |ui| {
            ui.label("Report only - files are never changed.");
            egui::Grid::new("dupes_options")
                .num_columns(2)
                .show(ui, |ui| {
                    ui.label("Max difference (0 = identical, 6 = near-identical)");
                    ui.add(egui::DragValue::new(&mut app.dupes_max_distance).range(0..=16));
                    ui.end_row();
                });
            let running = app.dupes_job.is_some();
            ui.horizontal(|ui| {
                if ui
                    .add_enabled(
                        !running && !app.images.is_empty(),
                        egui::Button::new("Find duplicates"),
                    )
                    .on_hover_text("Compare every loaded image. Nothing is modified.")
                    .clicked()
                {
                    start = true;
                }
                if let Some(job) = app.dupes_job.as_ref() {
                    let done = job.done.load(std::sync::atomic::Ordering::Relaxed);
                    ui.label(format!("Hashing {}/{}...", done, job.total));
                }
            });
            ui.separator();
            if app.dupes_job.is_none() && app.dupes_groups.is_empty() {
                ui.label("No groups listed. Find duplicates scans the loaded images.");
            } else if app.dupes_job.is_none() {
                ui.label(format!(
                    "{} groups of similar images",
                    app.dupes_groups.len()
                ));
            }
            ui.separator();
            egui::ScrollArea::vertical()
                .max_height(300.0)
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    for (group_number, group) in app.dupes_groups.iter().enumerate() {
                        ui.strong(format!(
                            "Group {}: {} images",
                            group_number + 1,
                            group.len()
                        ));
                        for &index in group {
                            let name = app
                                .images
                                .get(index)
                                .and_then(|image| image.path.file_name())
                                .map(|name| name.to_string_lossy().into_owned())
                                .unwrap_or_else(|| String::from("?"));
                            if ui
                                .selectable_label(app.selected == Some(index), name)
                                .clicked()
                            {
                                clicked = Some(index);
                            }
                        }
                        ui.add_space(4.0);
                    }
                });
        });
    app.dupes_open = is_open;
    if start {
        start_dupe_scan(ctx, app);
    }
    if let Some(index) = clicked {
        if index < app.images.len() {
            app.select(index);
        }
    }
}

/// Dataset health window (report only): thresholds, a run button, a
/// per-kind summary and a scrollable issue list. Clicking an issue selects
/// its image.
pub fn health_window(ctx: &egui::Context, app: &mut TagGuiApp) {
    if !app.health_open {
        return;
    }
    let mut is_open = app.health_open;
    let mut clicked = None;
    egui::Window::new("Dataset health")
        .id(egui::Id::new("dataset_health"))
        .default_width(560.0)
        .open(&mut is_open)
        .show(ctx, |ui| {
            let options = &mut app.health_options;
            egui::Grid::new("health_options")
                .num_columns(2)
                .show(ui, |ui| {
                    ui.label("Min side (px)");
                    ui.add(egui::DragValue::new(&mut options.min_side).range(0..=100_000));
                    ui.end_row();
                    ui.label("Min tags");
                    ui.add(egui::DragValue::new(&mut options.min_tags).range(0..=10_000));
                    ui.end_row();
                    ui.label("Max tags");
                    ui.add(egui::DragValue::new(&mut options.max_tags).range(0..=100_000));
                    ui.end_row();
                    ui.label("Max caption chars");
                    ui.add(
                        egui::DragValue::new(&mut options.max_caption_chars).range(0..=1_000_000),
                    );
                    ui.end_row();
                });
            if ui
                .button("Run check")
                .on_hover_text("Check every loaded image. Nothing is modified.")
                .clicked()
            {
                let separator = app.settings.effective_tag_separator();
                app.health_issues =
                    tg_core::health::check(&app.images, &app.health_options, &separator);
            }
            ui.separator();
            if app.health_issues.is_empty() {
                ui.label("No issues listed. Run check scans the loaded images.");
            }
            for (kind, count) in tg_core::health::summarize(&app.health_issues) {
                ui.label(format!("{count} images: {}", kind.label()));
            }
            ui.separator();
            egui::ScrollArea::vertical()
                .max_height(300.0)
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    for issue in &app.health_issues {
                        let name = app
                            .images
                            .get(issue.index)
                            .and_then(|image| image.path.file_name())
                            .map(|name| name.to_string_lossy().into_owned())
                            .unwrap_or_else(|| String::from("?"));
                        let text = format!("{name} - {} - {}", issue.kind.label(), issue.detail);
                        if ui
                            .selectable_label(app.selected == Some(issue.index), text)
                            .clicked()
                        {
                            clicked = Some(issue.index);
                        }
                    }
                });
        });
    app.health_open = is_open;
    if let Some(index) = clicked {
        if index < app.images.len() {
            app.select(index);
        }
    }
}

/// Caption review window: step through the visible images, approve or flag
/// each caption, and retry the flagged ones. Only the main tag editor
/// changes tags; this window shows the selected caption read-only.
pub fn review_window(ctx: &egui::Context, app: &mut TagGuiApp) {
    if !app.review_open {
        return;
    }
    let mut is_open = app.review_open;
    let separator = app.settings.effective_tag_separator();
    let reviewed_visible = app
        .visible_indices
        .iter()
        .filter(|index| app.reviewed.contains(index))
        .count();
    let visible_count = app.visible_indices.len();
    let flagged_count = app.flagged.len();
    let mut approve = false;
    let mut flag = false;
    let mut next_unreviewed = false;
    let mut step: Option<isize> = None;
    let mut select: Option<usize> = None;
    let mut retry = false;
    let mut clear_flags = false;
    egui::Window::new("Review captions")
        .id(egui::Id::new("review_captions"))
        .default_width(460.0)
        .open(&mut is_open)
        .show(ctx, |ui| {
            ui.label(format!(
                "Reviewed {reviewed_visible} / {visible_count} visible, {flagged_count} flagged"
            ));
            ui.separator();
            match app
                .selected
                .and_then(|index| app.images.get(index).map(|image| (index, image)))
            {
                Some((index, image)) => {
                    let name = image
                        .path
                        .file_name()
                        .map(|name| name.to_string_lossy().into_owned())
                        .unwrap_or_else(|| String::from("?"));
                    let status = if app.reviewed.contains(&index) {
                        "Approved"
                    } else if app.flagged.contains(&index) {
                        "Flagged"
                    } else {
                        "Not reviewed"
                    };
                    ui.strong(name);
                    ui.label(format!("Status: {status}"));
                    let caption = image.tags.join(&separator);
                    egui::ScrollArea::vertical()
                        .max_height(220.0)
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            ui.add(egui::Label::new(caption).wrap());
                        });
                }
                None => {
                    ui.label("No image selected.");
                }
            }
            ui.separator();
            ui.horizontal_wrapped(|ui| {
                if ui.button("Previous").clicked() {
                    step = Some(-1);
                }
                if ui.button("Next").clicked() {
                    step = Some(1);
                }
                let has_selection = app.selected.is_some();
                if ui
                    .add_enabled(has_selection, egui::Button::new("Approve"))
                    .on_hover_text("Mark reviewed and go to the next undecided image.")
                    .clicked()
                {
                    approve = true;
                }
                if ui
                    .add_enabled(has_selection, egui::Button::new("Flag"))
                    .on_hover_text("Flag for a retry and go to the next undecided image.")
                    .clicked()
                {
                    flag = true;
                }
                if ui
                    .button("Next unreviewed")
                    .on_hover_text("Jump to the next image that is neither approved nor flagged.")
                    .clicked()
                {
                    next_unreviewed = true;
                }
            });
            ui.separator();
            egui::CollapsingHeader::new(format!("Flagged ({flagged_count})"))
                .default_open(false)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        let retry_button = ui.add_enabled(
                            !app.caption_running && flagged_count > 0,
                            egui::Button::new("Retry flagged"),
                        );
                        retry = retry_button.clicked();
                        let clear_button =
                            ui.add_enabled(flagged_count > 0, egui::Button::new("Clear flags"));
                        clear_flags = clear_button.clicked();
                    });
                    let mut flagged: Vec<usize> = app.flagged.iter().copied().collect();
                    flagged.sort_unstable();
                    egui::ScrollArea::vertical()
                        .max_height(160.0)
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            for index in flagged {
                                let name = app
                                    .images
                                    .get(index)
                                    .and_then(|image| image.path.file_name())
                                    .map(|name| name.to_string_lossy().into_owned())
                                    .unwrap_or_else(|| String::from("?"));
                                if ui
                                    .selectable_label(app.selected == Some(index), name)
                                    .clicked()
                                {
                                    select = Some(index);
                                }
                            }
                        });
                });
        });
    app.review_open = is_open;
    if let Some(offset) = step {
        app.move_selection(offset);
    }
    if approve {
        app.review_approve();
    }
    if flag {
        app.review_flag();
    }
    if next_unreviewed {
        app.review_next_unreviewed();
    }
    if let Some(index) = select {
        app.select(index);
    }
    if clear_flags {
        app.flagged.clear();
    }
    if retry {
        let mut indices: Vec<usize> = app.flagged.iter().copied().collect();
        indices.sort_unstable();
        app.retry_targets = Some(indices);
        app.start_captioning();
    }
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

/// Model Manager (Python's dialog): your downloaded/added models with
/// delete, plus "add from Hugging Face" - enter any repo id and it
/// downloads the right files into the models directory.
fn model_manager(ui: &mut egui::Ui, app: &mut TagGuiApp) {
    egui::CollapsingHeader::new("Model Manager")
        .default_open(false)
        .show(ui, |ui| {
            ui.small(format!("Models directory: {}", app.models_dir().display()));
            ui.label("Your models");
            let mut to_delete: Option<String> = None;
            if app.settings.user_models.is_empty() {
                ui.small("None yet - downloads below are added here.");
            }
            for repo in app.settings.user_models.clone() {
                ui.horizontal(|ui| {
                    let downloaded = app.local_model(&repo).is_some();
                    ui.label(format!(
                        "{repo} {}",
                        if downloaded {
                            "[downloaded]"
                        } else {
                            "[missing]"
                        }
                    ));
                    if ui.small_button("Delete").clicked() {
                        to_delete = Some(repo.clone());
                    }
                });
            }
            if let Some(repo) = to_delete {
                app.delete_model(&repo);
            }
            ui.separator();
            ui.label("Add from Hugging Face (repository id)");
            ui.add(
                egui::TextEdit::singleline(&mut app.download_repo)
                    .hint_text("owner/name, e.g. Qwen/Qwen3-VL-8B-Instruct-GGUF"),
            );
            ui.horizontal(|ui| {
                let can_download = !app.download_active && !app.download_repo.trim().is_empty();
                if ui
                    .add_enabled(can_download, egui::Button::new("Download and Add"))
                    .clicked()
                {
                    app.download_files.clear();
                    app.start_download();
                }
                if ui
                    .add_enabled(!app.download_fetching, egui::Button::new("Show repo files"))
                    .clicked()
                {
                    app.fetch_repo_files();
                }
                if app.download_fetching {
                    ui.small("Looking up the repository...");
                }
            });
            ui.small(
                "Downloads the right files automatically (a Q4_K_M or similar \
                 quantization + the mmproj projector for GGUF, model.onnx + \
                 selected_tags.csv for WD taggers). Or list files yourself:",
            );
            ui.add(egui::TextEdit::singleline(&mut app.download_files));
            ui.horizontal(|ui| {
                if ui
                    .add_enabled(
                        !app.download_active,
                        egui::Button::new("Download listed files"),
                    )
                    .clicked()
                {
                    app.start_download();
                }
                if app.download_active && ui.button("Cancel download").clicked() {
                    app.cancel_download();
                }
            });
            for line in &app.download_progress {
                ui.label(line);
            }
        });
}

/// Bottom panel: the captioning log (the Python app's console dock).
pub fn log_panel(ctx: &egui::Context, app: &mut TagGuiApp) {
    egui::TopBottomPanel::bottom("log")
        .default_height(110.0)
        .min_height(60.0)
        .resizable(true)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.heading("Console");
                if ui.small_button("Clear").clicked() {
                    app.log.clear();
                }
                if ui.small_button("Copy").clicked() {
                    ui.ctx()
                        .copy_text(app.log.iter().cloned().collect::<Vec<_>>().join("\n"));
                }
            });
            egui::ScrollArea::vertical()
                .stick_to_bottom(true)
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    for line in &app.log {
                        let lower = line.to_lowercase();
                        if lower.contains("failed") || lower.contains("error") {
                            ui.colored_label(ui.visuals().error_fg_color, line);
                        } else {
                            ui.label(line);
                        }
                    }
                });
        });
}

#[cfg(test)]
mod template_tests {
    use super::*;

    #[test]
    fn every_target_has_every_purpose() {
        for model in TEMPLATE_MODELS {
            for purpose in tg_caption::prompt_templates::PURPOSES {
                assert!(build_template_prompt(model, purpose, "(none)").is_some());
            }
        }
        let with_suffix = build_template_prompt("SDXL", "General", "JoyCaption").unwrap();
        assert!(with_suffix.ends_with("do not moralize, refuse, or add disclaimers."));
    }
}

#[cfg(test)]
mod viewer_tests {
    use super::*;

    #[test]
    fn zoom_about_cursor_keeps_that_point_fixed() {
        // Image point under the cursor: (cursor - pan) / zoom is invariant.
        let pan = Vec2::new(10.0, -5.0);
        let cursor = Vec2::new(100.0, 40.0);
        let (old_zoom, new_zoom) = (1.0f32, 2.5f32);
        let new_pan = zoom_pan(pan, cursor, new_zoom / old_zoom);
        let before = (cursor - pan) / old_zoom;
        let after = (cursor - new_pan) / new_zoom;
        assert!((before - after).length() < 1e-4);
        // Zooming at the centre with no pan changes nothing.
        assert_eq!(zoom_pan(Vec2::ZERO, Vec2::ZERO, 3.0), Vec2::ZERO);
    }
}

#[cfg(test)]
mod tests {
    use super::grid_columns;

    #[test]
    fn grid_columns_fit_width() {
        // One 96 px cell plus its 4 px gap is 100 px of width per column.
        assert_eq!(grid_columns(0.0), 1);
        assert_eq!(grid_columns(95.0), 1);
        assert_eq!(grid_columns(196.0), 2);
        assert_eq!(grid_columns(396.0), 4);
    }
}
