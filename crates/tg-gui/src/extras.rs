//! The remaining Python-app parity surfaces: dataset statistics, the
//! All-Tags editor (rename/delete across the dataset), find & replace,
//! batch reorder, export, saved filters, tag presets, Danbooru
//! autocomplete, and EXIF orientation.

use tg_core::export::{self, ExportFormat};
use tg_core::settings::Settings;
use tg_core::sidecar;
use tg_core::stats;
use tg_core::tags::{
    delete_tags_in_image, find_and_replace_in_caption_mut, rename_tags_in_image,
    reverse_tags_keeping_first, sort_tags_keeping_first,
};

/// A parsed Danbooru tags CSV for autocomplete: `(tag, count)`, sorted by
/// count descending.
pub struct AutocompleteList {
    pub entries: Vec<(String, u64)>,
}

impl AutocompleteList {
    /// Danbooru CSVs are `name,count,category,...`.
    pub fn load(path: &std::path::Path) -> Option<Self> {
        let mut reader = match csv::ReaderBuilder::new().has_headers(false).from_path(path) {
            Ok(reader) => reader,
            Err(_) => return None,
        };
        let mut entries = Vec::new();
        for record in reader.records().flatten() {
            let Some(tag) = record.get(0) else {
                continue;
            };
            let count = record
                .get(1)
                .and_then(|count| count.parse().ok())
                .unwrap_or(0);
            entries.push((tag.to_string(), count));
        }
        entries.sort_unstable_by_key(|entry| std::cmp::Reverse(entry.1));
        Some(Self { entries })
    }
}

/// Read the EXIF orientation of an image file (1-8), defaulting to 1.
pub fn exif_orientation(path: &std::path::Path) -> u32 {
    let Ok(file) = std::fs::File::open(path) else {
        return 1;
    };
    let mut buffered = std::io::BufReader::new(file);
    let Ok(exif) = exif::Reader::new().read_from_container(&mut buffered) else {
        return 1;
    };
    exif.get_field(exif::Tag::Orientation, exif::In::PRIMARY)
        .and_then(|field| field.value.get_uint(0))
        .unwrap_or(1)
}

/// Apply an EXIF orientation (1-8) to an RGBA image in place.
pub fn apply_orientation(image: &mut image::RgbaImage, orientation: u32) {
    *image = match orientation {
        2 => image::imageops::flip_horizontal(image),
        3 => image::imageops::rotate180(image),
        4 => image::imageops::flip_vertical(image),
        5 => image::imageops::flip_horizontal(&image::imageops::rotate90(image)),
        6 => image::imageops::rotate90(image),
        7 => image::imageops::flip_horizontal(&image::imageops::rotate270(image)),
        8 => image::imageops::rotate270(image),
        _ => return,
    };
}

/// Panel state for the extras (inputs etc.), kept on the app.
#[derive(Default)]
pub struct ExtrasState {
    pub find_text: String,
    pub replace_text: String,
    pub find_whole_tags: bool,
    pub find_use_regex: bool,
    pub rename_old: String,
    pub rename_new: String,
    pub delete_tags: String,
    pub saved_filter_name: String,
    pub autocomplete: Option<AutocompleteList>,
    pub autocomplete_loaded: bool,
    pub export_message: String,
    /// 0 = all images, 1 = filtered images, 2 = selected images.
    pub export_scope: usize,
    pub export_format: usize,
    /// Detailed statistics snapshot (refreshed on demand: it tokenizes
    /// every caption).
    pub detailed: Option<tg_core::stats::DetailedStats>,
    /// 0 means "not set yet" (default 512).
    pub min_side: u32,
}

impl ExtrasState {
    /// Lazily load the Danbooru CSV for autocomplete when the path in
    /// settings is set.
    pub fn ensure_autocomplete(&mut self, settings: &Settings) {
        if self.autocomplete_loaded {
            return;
        }
        self.autocomplete_loaded = true;
        let path = &settings.danbooru_tags_csv_path;
        if !path.trim().is_empty() {
            self.autocomplete = AutocompleteList::load(std::path::Path::new(path.trim()));
        }
    }
}

/// The All-Tags editor + statistics + find/replace + reorder + export,
/// as a bottom panel. Port of the All Tags pane, Dataset Statistics
/// dock, Find and Replace dialog, batch reorder, and export dialogs'
/// core workflows.
pub fn extras_panel(
    ctx: &egui::Context,
    app: &mut crate::app::TagGuiApp,
    extras: &mut ExtrasState,
) {
    egui::TopBottomPanel::bottom("extras")
        .default_height(180.0)
        .resizable(true)
        .show(ctx, |ui| {
            let stats = stats::compute(&app.images, 8);
            ui.horizontal(|ui| {
                ui.heading("Dataset");
                ui.label(format!(
                    "{} images - {} tagged, {} untagged - {} tags total \
                     ({:.1}/image), {} unique",
                    stats.total_images,
                    stats.tagged_images,
                    stats.untagged_images,
                    stats.total_tags,
                    stats.average_tags_per_image,
                    stats.unique_tags
                ));
                if stats.total_images > 0 {
                    ui.label(format!(
                        "landscape/square/portrait: {}/{} /{}/{} /{}/{}",
                        stats.ratio_summary.0,
                        stats.total_images,
                        stats.ratio_summary.1,
                        stats.total_images,
                        stats.ratio_summary.2,
                        stats.total_images
                    ));
                }
            });
            ui.separator();
            let stats_clone = stats.clone();
            ui.columns(3, |columns| {
                let stats = &stats_clone;
                // Column 0: statistics summary + top tags.
                columns[0].vertical(|ui| {
                    detailed_stats_ui(ui, app, extras);
                    ui.strong("Tag frequency (top)");
                    for (tag, count) in &stats.top_tags {
                        ui.horizontal(|ui| {
                            if ui
                                .selectable_label(false, format!("{tag} ({count})"))
                                .clicked()
                            {
                                app.filter_text = format!("tag:\"{tag}\"");
                                app.apply_filter();
                            }
                        });
                    }
                });
                // Column 1: all-tags rename/delete.
                columns[1].vertical(|ui| {
                    ui.strong("All tags");
                    egui::Grid::new("all_tags_grid").show(ui, |ui| {
                        ui.label("Rename");
                        ui.add(egui::TextEdit::singleline(&mut extras.rename_old));
                        ui.label("to");
                        ui.add(egui::TextEdit::singleline(&mut extras.rename_new));
                        if ui.button("Apply").clicked() && !extras.rename_old.trim().is_empty() {
                            rename_everywhere(app, &extras.rename_old, &extras.rename_new);
                        }
                        ui.end_row();
                        ui.label("Delete");
                        ui.add(egui::TextEdit::singleline(&mut extras.delete_tags));
                        if ui.button("Delete everywhere").clicked()
                            && !extras.delete_tags.trim().is_empty()
                        {
                            delete_everywhere(app, &extras.delete_tags);
                        }
                        ui.end_row();
                    });
                    ui.strong("Batch reorder (visible images)");
                    ui.horizontal(|ui| {
                        if ui.button("Sort A-Z (keep first)").clicked() {
                            reorder_visible(app, false);
                        }
                        if ui.button("Reverse (keep first)").clicked() {
                            reorder_visible(app, true);
                        }
                    });
                });
                // Column 2: find & replace + export + presets.
                columns[2].vertical(|ui| {
                    ui.strong("Find and replace (visible images)");
                    egui::Grid::new("find_replace_grid").show(ui, |ui| {
                        ui.label("Find");
                        ui.add(egui::TextEdit::singleline(&mut extras.find_text));
                        ui.label("Replace with");
                        ui.add(egui::TextEdit::singleline(&mut extras.replace_text));
                        ui.end_row();
                        ui.checkbox(&mut extras.find_whole_tags, "Whole tags only");
                        ui.checkbox(&mut extras.find_use_regex, "Use regex");
                        if ui.button("Replace").clicked() && !extras.find_text.trim().is_empty() {
                            find_replace_visible(app, extras);
                        }
                        ui.end_row();
                    });
                    ui.strong("Export");
                    ui.horizontal(|ui| {
                        egui::ComboBox::from_id_salt("export_scope")
                            .selected_text(EXPORT_SCOPES[extras.export_scope])
                            .show_ui(ui, |ui| {
                                for (i, name) in EXPORT_SCOPES.iter().enumerate() {
                                    ui.selectable_value(&mut extras.export_scope, i, *name);
                                }
                            });
                        egui::ComboBox::from_id_salt("export_format")
                            .selected_text(ExportFormat::ALL[extras.export_format].label())
                            .show_ui(ui, |ui| {
                                for (i, format) in ExportFormat::ALL.iter().enumerate() {
                                    ui.selectable_value(
                                        &mut extras.export_format,
                                        i,
                                        format.label(),
                                    );
                                }
                            });
                        if ui.button("Export...").clicked() {
                            extras.export_message = run_export(
                                app,
                                extras.export_scope,
                                ExportFormat::ALL[extras.export_format],
                            );
                        }
                    });
                    if !extras.export_message.is_empty() {
                        ui.label(&extras.export_message);
                    }
                });
            });
        });
}

/// Dataset Statistics details (token distribution, duplicate captions,
/// aspect-ratio and format breakdown, ...).
fn detailed_stats_ui(ui: &mut egui::Ui, app: &crate::app::TagGuiApp, extras: &mut ExtrasState) {
    if extras.min_side == 0 {
        extras.min_side = 512;
    }
    egui::CollapsingHeader::new("Detailed statistics").show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label("Small image below (px)");
            ui.add(egui::DragValue::new(&mut extras.min_side).range(1..=100_000));
            if ui.button("Refresh").clicked() {
                let counter = tg_core::filter::TokenCounter::bundled().ok();
                let count = |caption: &str| counter.as_ref().map_or(0, |c| c.token_count(caption));
                extras.detailed = Some(stats::compute_detailed(
                    &app.images,
                    &app.settings.effective_tag_separator(),
                    &count,
                    extras.min_side,
                ));
            }
            if let Some(detailed) = &extras.detailed {
                if ui.button("Copy report").clicked() {
                    ui.ctx().copy_text(detailed.report(extras.min_side));
                }
            }
        });
        match &extras.detailed {
            Some(detailed) => {
                for line in detailed.report(extras.min_side).lines() {
                    ui.label(line);
                }
            }
            None => {
                ui.label("Press Refresh to compute.");
            }
        }
    });
}

const EXPORT_SCOPES: [&str; 3] = ["All images", "Filtered images", "Selected images"];

/// Export dialog workflow (`ExportDatasetDialog.export`): pick a
/// destination, render the chosen format for the images in scope.
fn run_export(app: &mut crate::app::TagGuiApp, scope: usize, format: ExportFormat) -> String {
    let indices: Vec<usize> = match scope {
        0 => (0..app.images.len()).collect(),
        1 => app.visible_indices.clone(),
        _ => app.selection_targets(),
    };
    let images: Vec<&tg_core::image_entry::ImageEntry> =
        indices.iter().map(|&i| &app.images[i]).collect();
    let mut dialog = rfd::FileDialog::new()
        .set_title("Export dataset to")
        .add_filter(format.label(), &[format.extension()]);
    if let Some(folder) = &app.folder {
        dialog = dialog.set_directory(folder);
    }
    let Some(mut destination) = dialog.save_file() else {
        return String::new();
    };
    let wanted = format.extension();
    let has_ext = destination
        .extension()
        .is_some_and(|e| e.to_string_lossy().eq_ignore_ascii_case(wanted));
    if !has_ext {
        destination.set_extension(wanted);
    }
    let separator = app.settings.effective_tag_separator();
    let content = match format {
        ExportFormat::Csv => {
            let counter = tg_core::filter::TokenCounter::bundled().ok();
            let count = |caption: &str| counter.as_ref().map_or(0, |c| c.token_count(caption));
            export::csv(&images, &separator, &count)
        }
        ExportFormat::Json => export::json(&images, &separator),
        ExportFormat::Jsonl => export::jsonl(
            &images,
            &separator,
            destination.parent().unwrap_or(std::path::Path::new("")),
        ),
        ExportFormat::TagFrequencyCsv => export::tag_frequency_csv(&images),
        ExportFormat::FileList => export::file_list(&images),
    };
    let message = match std::fs::write(&destination, content) {
        Ok(()) => format!(
            "Exported {} images to {}.",
            images.len(),
            destination.display()
        ),
        Err(error) => format!("Failed to export to {}: {error}", destination.display()),
    };
    app.log(message.clone());
    message
}

fn rename_everywhere(app: &mut crate::app::TagGuiApp, old: &str, new: &str) {
    let use_regex = old.contains('*') || old.contains('(');
    app.push_undo();
    let old_tags = vec![old.to_owned()];
    let separator = app.settings.effective_tag_separator();
    let mut changed = 0;
    for image in &mut app.images {
        let mut tags = image.tags.clone();
        if rename_tags_in_image(&mut tags, &old_tags, new, use_regex)
            && sidecar::write_tags(&image.path, &tags, &separator).is_ok()
        {
            image.tags = tags;
            changed += 1;
        }
    }
    app.log(format!("Renamed tags in {changed} images"));
    app.apply_filter();
    app.sync_tag_edit();
}

fn delete_everywhere(app: &mut crate::app::TagGuiApp, tags_text: &str) {
    let use_regex = tags_text.contains('*') || tags_text.contains('(');
    app.push_undo();
    let old_tags = vec![tags_text.trim().to_owned()];
    let separator = app.settings.effective_tag_separator();
    let mut changed = 0;
    for image in &mut app.images {
        let mut tags = image.tags.clone();
        if delete_tags_in_image(&mut tags, &old_tags, use_regex)
            && sidecar::write_tags(&image.path, &tags, &separator).is_ok()
        {
            image.tags = tags;
            changed += 1;
        }
    }
    app.log(format!("Deleted tags in {changed} images"));
    app.apply_filter();
    app.sync_tag_edit();
}

fn find_replace_visible(app: &mut crate::app::TagGuiApp, extras: &ExtrasState) {
    app.push_undo();
    let separator = app.settings.effective_tag_separator();
    let visible: Vec<usize> = app.visible_indices.clone();
    let mut changed = 0;
    for index in visible {
        let mut tags = app.images[index].tags.clone();
        let modified = if extras.find_whole_tags {
            let old = vec![extras.find_text.clone()];
            let was = tags.clone();
            if !extras.replace_text.trim().is_empty() {
                rename_tags_in_image(&mut tags, &old, &extras.replace_text, extras.find_use_regex);
            } else {
                delete_tags_in_image(&mut tags, &old, extras.find_use_regex);
            }
            tags != was
        } else {
            find_and_replace_in_caption_mut(
                &mut tags,
                &extras.find_text,
                &extras.replace_text,
                extras.find_use_regex,
                &separator,
            )
        };
        if modified && sidecar::write_tags(&app.images[index].path, &tags, &separator).is_ok() {
            app.images[index].tags = tags;
            changed += 1;
        }
    }
    app.log(format!("Find and replace changed {changed} images"));
    app.apply_filter();
    app.sync_tag_edit();
}

fn reorder_visible(app: &mut crate::app::TagGuiApp, descending: bool) {
    app.push_undo();
    let separator = app.settings.effective_tag_separator();
    let visible: Vec<usize> = app.visible_indices.clone();
    let mut changed = 0;
    for index in visible {
        let tags = std::mem::take(&mut app.images[index].tags);
        let reordered = if descending {
            reverse_tags_keeping_first(&tags)
        } else {
            sort_tags_keeping_first(&tags, false)
        };
        if reordered != tags {
            if sidecar::write_tags(&app.images[index].path, &reordered, &separator).is_ok() {
                app.images[index].tags = reordered;
                changed += 1;
            } else {
                app.images[index].tags = tags;
            }
        } else {
            app.images[index].tags = tags;
        }
    }
    app.log(format!("Reordered tags in {changed} images"));
    app.sync_tag_edit();
}

/// Saved filters + presets UI, shown in the top bar.
pub fn saved_filters_ui(
    ctx: &egui::Context,
    app: &mut crate::app::TagGuiApp,
    extras: &mut ExtrasState,
) {
    egui::TopBottomPanel::top("saved_filters_bar").show(ctx, |ui| {
        ui.horizontal(|ui| {
            ui.label("Saved filters:");
            let names: Vec<String> = app.settings.saved_filters.keys().cloned().collect();
            egui::ComboBox::from_id_salt("saved_filter")
                .selected_text(extras.saved_filter_name.as_str())
                .show_ui(ui, |ui| {
                    for name in &names {
                        let _ = ui.selectable_label(*name == extras.saved_filter_name, name);
                        if ui.selectable_label(false, name).clicked() {
                            extras.saved_filter_name = name.clone();
                            if let Some(text) = app.settings.saved_filters.get(name) {
                                app.filter_text = text.clone();
                                app.apply_filter();
                            }
                        }
                    }
                });
            if !names.is_empty()
                && ui.small_button("Delete").clicked()
                && !extras.saved_filter_name.is_empty()
            {
                app.settings.saved_filters.remove(&extras.saved_filter_name);
                extras.saved_filter_name.clear();
                let _ = app.settings.save(&tg_core::settings::default_config_path());
            }
        });
    });
}

/// Autocomplete suggestions `(tag, count)` for the tag editor's current
/// last token: dataset tags first, then the Danbooru CSV; `None` when
/// there is nothing to suggest.
pub fn autocomplete_suggestions(
    app: &mut crate::app::TagGuiApp,
    extras: &mut ExtrasState,
) -> Option<Vec<(String, u64)>> {
    if !app.settings.autocomplete_tags {
        return None;
    }
    extras.ensure_autocomplete(&app.settings);
    let separator = &app.settings.effective_tag_separator();
    let prefix = app
        .tag_edit_text
        .rsplit(separator.as_str())
        .next()
        .unwrap_or("")
        .trim()
        .to_string();
    if prefix.chars().count() < 2 {
        return None;
    }
    let external: &[(String, u64)] = extras
        .autocomplete
        .as_ref()
        .map_or(&[], |list| list.entries.as_slice());
    let suggestions = tg_core::stats::merged_suggestions(&app.images, external, &prefix, 8);
    // Don't offer the exact text the user already typed.
    let suggestions: Vec<_> = suggestions
        .into_iter()
        .filter(|(tag, _)| *tag != prefix)
        .collect();
    (!suggestions.is_empty()).then_some(suggestions)
}

fn apply_suggestion(app: &mut crate::app::TagGuiApp, extras: &ExtrasState, suggestion: &str) {
    let separator = app.settings.effective_tag_separator();
    let text = app.tag_edit_text.clone();
    let Some(last_start) = text.rfind(separator.as_str()) else {
        app.tag_edit_text = suggestion.to_string();
        return;
    };
    let head = &text[..last_start + separator.len()];
    app.tag_edit_text = format!("{head}{suggestion}");
    let _ = extras;
}

/// Render the autocomplete popup; returns true if a suggestion was
/// clicked (the caller should commit the tag edit).
pub fn autocomplete_popup(
    ui: &mut egui::Ui,
    app: &mut crate::app::TagGuiApp,
    extras: &mut ExtrasState,
) -> bool {
    let Some(suggestions) = autocomplete_suggestions(app, extras) else {
        return false;
    };
    let mut clicked = false;
    ui.horizontal_wrapped(|ui| {
        for (suggestion, count) in &suggestions {
            let button = egui::Button::new(format!("{suggestion} ({count})")).small();
            if ui.add(button).clicked() {
                apply_suggestion(app, extras, suggestion);
                clicked = true;
            }
        }
    });
    clicked
}
