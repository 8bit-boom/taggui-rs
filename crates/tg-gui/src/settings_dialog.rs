//! Settings window, port of `dialogs/settings_dialog.py`. Changes apply
//! immediately (font size / UI scale are egui-side, so no restart needed,
//! unlike Qt) and persist to `config.toml` on exit and on close.

use crate::app::TagGuiApp;

/// Apply the persisted font size and UI scale to the egui context. Cheap
/// no-op when nothing changed since the last call.
pub fn apply_appearance(ctx: &egui::Context, app: &mut TagGuiApp) {
    let key = (
        app.settings.font_size,
        app.settings.ui_scale_percent,
        app.settings.theme.clone(),
        app.settings.high_contrast,
    );
    if app.applied_appearance.as_ref() == Some(&key) {
        return;
    }
    app.applied_appearance = Some(key);
    ctx.set_theme(match app.settings.theme.as_str() {
        "light" => egui::ThemePreference::Light,
        "dark" => egui::ThemePreference::Dark,
        _ => egui::ThemePreference::System,
    });
    ctx.set_zoom_factor(app.settings.ui_scale_percent.clamp(50, 300) as f32 / 100.0);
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
    egui::Window::new("Settings")
        .open(&mut open)
        .collapsible(false)
        .resizable(false)
        .show(ctx, |ui| {
            egui::Grid::new("settings_grid")
                .num_columns(2)
                .spacing([12.0, 6.0])
                .show(ui, |ui| {
                    let settings = &mut app.settings;
                    ui.label("Font size (pt)");
                    ui.add(egui::DragValue::new(&mut settings.font_size).range(8..=48));
                    ui.end_row();
                    ui.label("Theme");
                    egui::ComboBox::from_id_salt("theme")
                        .selected_text(match settings.theme.as_str() {
                            "light" => "Light",
                            "dark" => "Dark",
                            _ => "System",
                        })
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut settings.theme, "system".to_owned(), "System");
                            ui.selectable_value(&mut settings.theme, "dark".to_owned(), "Dark");
                            ui.selectable_value(&mut settings.theme, "light".to_owned(), "Light");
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
                    ui.label("UI scale (%)");
                    ui.add(egui::DragValue::new(&mut settings.ui_scale_percent).range(50..=300));
                    ui.end_row();
                    ui.label("File types to show in image list");
                    ui.text_edit_singleline(&mut settings.image_list_file_formats);
                    ui.end_row();
                    ui.label("Image width in image list (px)");
                    ui.add(
                        egui::DragValue::new(&mut settings.image_list_image_width).range(16..=2000),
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
                                settings.danbooru_tags_csv_path = file.display().to_string();
                                csv_changed = true;
                            }
                        }
                    });
                    ui.end_row();
                });
            if ui
                .button("Reset Window Layout")
                .on_hover_text("Restore the default panel sizes and window positions.")
                .clicked()
            {
                ctx.memory_mut(|memory| memory.reset_areas());
            }
            ui.small(
                "The tag separator and image-list file types apply the next \
                 time a folder is opened.",
            );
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
