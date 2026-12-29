//! Settings window, port of `dialogs/settings_dialog.py`. Changes apply
//! immediately (font size / UI scale are egui-side, so no restart needed,
//! unlike Qt) and persist to `config.toml` on exit and on close.

use crate::app::TagGuiApp;
use crate::layout::{effective_zoom, requested_zoom};

/// Apply the persisted font size and UI scale to the egui context. Cheap
/// no-op when nothing changed since the last call.
pub fn apply_appearance(ctx: &egui::Context, app: &mut TagGuiApp) {
    // The app owns the zoom (Ctrl+=/-/0 are handled in `handle_shortcuts`),
    // so egui's built-in browser-style keyboard zoom must stay off.
    ctx.options_mut(|options| options.zoom_with_keyboard = false);
    let mode = app.settings.resolved_scale_mode();
    let monitor = ctx
        .input(|input| input.viewport().monitor_size)
        .map(|size| [size.x, size.y]);
    let requested = requested_zoom(mode, app.settings.ui_scale_percent, monitor);
    // The content width at zoom 1 does not depend on the current zoom, so
    // the soft cap cannot feed back into itself and oscillate.
    let content_width = ctx.content_rect().width();
    let width_at_1 = if content_width > 0.0 {
        content_width * ctx.zoom_factor()
    } else {
        f32::NAN
    };
    let effective = effective_zoom(requested, width_at_1);
    // Only the rounded percent matters: small window resizes must not
    // touch the zoom or the style every frame.
    let effective_percent = (effective * 100.0).round() as u32;
    let key = (
        app.settings.font_size,
        effective_percent,
        app.settings.theme.clone(),
        app.settings.high_contrast,
        mode.to_owned(),
    );
    app.requested_zoom = requested;
    app.effective_zoom = effective_percent as f32 / 100.0;
    if app.applied_appearance.as_ref() == Some(&key) {
        return;
    }
    app.applied_appearance = Some(key);
    ctx.set_theme(match app.settings.theme.as_str() {
        "light" => egui::ThemePreference::Light,
        "dark" => egui::ThemePreference::Dark,
        _ => egui::ThemePreference::System,
    });
    ctx.set_zoom_factor(app.effective_zoom);
    // Python's default is 16 pt; egui's default body is 12.5 px.
    let body = app.settings.font_size.clamp(8, 48) as f32 * (12.5 / 16.0);
    // Both themes get the font sizes, so switching never resets them.
    let high_contrast = app.settings.high_contrast;
    ctx.all_styles_mut(|style| {
        use egui::TextStyle::*;
        // Start from the stock visuals so turning the option off fully undoes it.
        style.visuals = if style.visuals.dark_mode {
            egui::Visuals::dark()
        } else {
            egui::Visuals::light()
        };
        style.visuals.override_text_color = high_contrast.then_some({
            if style.visuals.dark_mode {
                egui::Color32::WHITE
            } else {
                egui::Color32::BLACK
            }
        });
        if high_contrast {
            style.visuals.selection.stroke = egui::Stroke::new(2.0_f32, style.visuals.text_color());
            style.visuals.widgets.inactive.bg_stroke =
                egui::Stroke::new(1.0_f32, style.visuals.text_color());
        }
        for (text_style, scale) in [
            (Small, 0.75),
            (Body, 1.0),
            (Button, 1.0),
            (Monospace, 1.0),
            (Heading, 1.5),
        ] {
            if let Some(font) = style.text_styles.get_mut(&text_style) {
                font.size = body * scale;
            }
        }
    });
}

pub fn settings_window(ctx: &egui::Context, app: &mut TagGuiApp) {
    if !app.settings_open {
        return;
    }
    let mut open = true;
    let mut csv_changed = false;
    let effective = app.effective_zoom;
    let requested = app.requested_zoom;
    egui::Window::new("Settings")
        .open(&mut open)
        .collapsible(false)
        .resizable(true)
        .max_height(ctx.content_rect().height() * 0.85)
        .show(ctx, |ui| {
            egui::ScrollArea::vertical()
                .auto_shrink([true, true])
                .show(ui, |ui| {
                    egui::Grid::new("settings_grid")
                        .num_columns(2)
                        .spacing([12.0, 6.0])
                        .show(ui, |ui| {
                            let settings = &mut app.settings;
                            ui.label("Font size (pt)");
                            ui.add(egui::Slider::new(&mut settings.font_size, 8..=32));
                            ui.end_row();
                            ui.label("Theme");
                            egui::ComboBox::from_id_salt("theme")
                                .selected_text(match settings.theme.as_str() {
                                    "light" => "Light",
                                    "dark" => "Dark",
                                    _ => "System",
                                })
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(
                                        &mut settings.theme,
                                        "system".to_owned(),
                                        "System",
                                    );
                                    ui.selectable_value(
                                        &mut settings.theme,
                                        "dark".to_owned(),
                                        "Dark",
                                    );
                                    ui.selectable_value(
                                        &mut settings.theme,
                                        "light".to_owned(),
                                        "Light",
                                    );
                                });
                            ui.end_row();
                            ui.label("Accessibility");
                            ui.checkbox(
                                &mut settings.high_contrast,
                                "High contrast text and outlines",
                            )
                            .on_hover_text("Pure black or white text and visible widget outlines.");
                            ui.end_row();
                            ui.label("Startup");
                            ui.checkbox(&mut settings.reopen_last_folder, "Reopen the last folder");
                            ui.end_row();
                            ui.label("Captions");
                            ui.checkbox(
                                &mut settings.backup_before_caption_run,
                                "Back up captions before each captioning run",
                            )
                            .on_hover_text(
                                "Copies every existing caption (.txt) file into a .taggui-backup \
                         folder inside the dataset folder before a captioning run starts. \
                         The newest 5 backups are kept.",
                            );
                            ui.end_row();
                            ui.label("");
                            ui.checkbox(
                                &mut settings.keep_awake_during_run,
                                "Keep the PC awake while captioning",
                            )
                            .on_hover_text(
                                "Stops Windows from sleeping while a captioning or model \
                                 chain run is busy.",
                            );
                            ui.end_row();
                            ui.label("");
                            ui.checkbox(
                                &mut settings.shutdown_after_run,
                                "Turn off the PC when a run finishes",
                            )
                            .on_hover_text(
                                "Windows only. Starts a shutdown 60 seconds after a run \
                                 finishes without being canceled. Run `shutdown /a` in a \
                                 terminal to cancel it.",
                            );
                            ui.end_row();
                            ui.label("UI scale");
                            let was_manual = settings.resolved_scale_mode() == "manual";
                            let mut manual = was_manual;
                            ui.horizontal(|ui| {
                                ui.radio_value(&mut manual, false, "Auto").on_hover_text(
                                    "Sized from the monitor and reduced for small windows.",
                                );
                                ui.radio_value(&mut manual, true, "Manual");
                            });
                            if manual && !was_manual {
                                // Start from the scale on screen, so switching does not jump.
                                settings.ui_scale_percent =
                                    (effective * 100.0).round().clamp(50.0, 300.0) as u32;
                            }
                            settings.ui_scale_mode =
                                if manual { "manual" } else { "auto" }.to_owned();
                            ui.end_row();
                            ui.label("Scale (%)");
                            ui.add_enabled(
                                manual,
                                egui::Slider::new(&mut settings.ui_scale_percent, 50..=250)
                                    .suffix("%"),
                            )
                            .on_hover_text(
                                "Ctrl+= / Ctrl+- change it by 10%. Ctrl+0 returns to Auto.",
                            );
                            ui.end_row();
                            if (effective - requested).abs() > 0.02 {
                                ui.label("");
                                ui.small(format!(
                                    "Reduced to {:.0}% to fit this window",
                                    effective * 100.0
                                ));
                                ui.end_row();
                            }
                            ui.label("File types to show in image list");
                            ui.text_edit_singleline(&mut settings.image_list_file_formats);
                            ui.end_row();
                            ui.label("Image width in image list (px)");
                            ui.add(
                                egui::DragValue::new(&mut settings.image_list_image_width)
                                    .range(16..=2000),
                            );
                            ui.end_row();
                            ui.label("Tag separator (\\n for newline)");
                            ui.text_edit_singleline(&mut settings.tag_separator);
                            ui.end_row();
                            ui.label("Insert space after tag separator");
                            ui.checkbox(&mut settings.insert_space_after_tag_separator, "");
                            ui.end_row();
                            ui.label("Show tag autocomplete suggestions");
                            ui.checkbox(&mut settings.autocomplete_tags, "");
                            ui.end_row();
                            ui.label("Auto-captioning models directory");
                            ui.horizontal(|ui| {
                                ui.text_edit_singleline(&mut settings.models_directory_path);
                                if ui.button("Browse...").clicked() {
                                    if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                                        settings.models_directory_path = dir.display().to_string();
                                    }
                                }
                            });
                            ui.end_row();
                            ui.label("Log files");
                            ui.horizontal(|ui| {
                                ui.small(crate::logging::log_dir().display().to_string());
                                if ui.button("Open folder").clicked() {
                                    crate::logging::open_log_dir();
                                }
                            });
                            ui.end_row();
                            ui.label("Danbooru tag autocomplete CSV");
                            ui.horizontal(|ui| {
                                csv_changed |= ui
                                    .text_edit_singleline(&mut settings.danbooru_tags_csv_path)
                                    .changed();
                                if ui.button("Browse...").clicked() {
                                    if let Some(file) = rfd::FileDialog::new()
                                        .add_filter("CSV", &["csv"])
                                        .pick_file()
                                    {
                                        settings.danbooru_tags_csv_path =
                                            file.display().to_string();
                                        csv_changed = true;
                                    }
                                }
                            });
                            ui.end_row();
                        });
                    ui.horizontal(|ui| {
                        if ui
                            .button("Reset Window Layout")
                            .on_hover_text("Restore the default panel sizes and window positions.")
                            .clicked()
                        {
                            ctx.memory_mut(|memory| memory.reset_areas());
                        }
                        if ui
                            .button("Reset appearance")
                            .on_hover_text("Font size 16 pt, UI scale 100% and Auto scale mode.")
                            .clicked()
                        {
                            let settings = &mut app.settings;
                            settings.font_size = 16;
                            settings.ui_scale_percent = 100;
                            settings.ui_scale_mode = "auto".to_owned();
                        }
                    });
                    ui.small(
                        "The tag separator and image-list file types apply the next \
                 time a folder is opened.",
                    );
                });
        });
    if csv_changed {
        app.extras.autocomplete_loaded = false;
        app.extras.autocomplete = None;
    }
    if !open {
        app.settings_open = false;
        let _ = app.settings.save(&tg_core::settings::default_config_path());
    }
}
