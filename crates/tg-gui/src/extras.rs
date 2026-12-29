//! The remaining Python-app parity surfaces: dataset statistics, the
//! All-Tags editor (rename/delete across the dataset), find & replace,
//! batch reorder, export, saved filters, tag presets, Danbooru
//! autocomplete, and EXIF orientation.

use tg_core::export::{self, ExportFormat};
use tg_core::settings::Settings;
use tg_core::sidecar;
use tg_core::stats;
use tg_core::tags::{
    add_tag_to_tags, delete_tags_in_image, find_and_replace_in_caption_mut, normalize_tags,
    remove_tag_from_tags, rename_tags_in_image, reverse_tags_keeping_first,
    sort_tags_keeping_first, NormalizeOptions,
};

/// A parsed Danbooru tags CSV for autocomplete: `(tag, post_count)`,
/// sorted by post count descending (stable, like Python's sort).
pub struct AutocompleteList {
    pub entries: Vec<(String, u64)>,
}

/// Provenance of a suggestion's count, mirroring how Python shows dataset
/// tags first and CSV tags after.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TagCount {
    /// Times the tag is used across the open dataset.
    Dataset(usize),
    /// Danbooru post count from the CSV.
    Posts(u64),
}

impl AutocompleteList {
    /// Port of Python `load_danbooru_tags_csv`: if the header row contains
    /// `name`, take `name`/`post_count` by column; otherwise treat the
    /// file as headerless `name, category, post_count, aliases` and skip
    /// rows with fewer than 3 columns or a non-numeric post count.
    pub fn load(path: &std::path::Path) -> Option<Self> {
        let mut entries = Vec::new();
        let mut reader = match csv::ReaderBuilder::new().from_path(path) {
            Ok(reader) => reader,
            Err(_) => return None,
        };
        let headers = reader.headers().ok()?.clone();
        let name_index = headers.iter().position(|field| field == "name");
        if let Some(name_index) = name_index {
            let count_index = headers.iter().position(|field| field == "post_count");
            for record in reader.records().flatten() {
                let Some(tag) = record.get(name_index) else {
                    continue;
                };
                let count = count_index
                    .and_then(|index| record.get(index))
                    .and_then(|value| value.trim().parse::<u64>().ok())
                    .unwrap_or(0);
                entries.push((tag.to_string(), count));
            }
        } else {
            // Headerless fallback: the header row (if any) fails the
            // integer parse and is skipped, like Python's ValueError path.
            for record in csv::ReaderBuilder::new()
                .has_headers(false)
                .from_path(path)
                .ok()?
                .records()
                .flatten()
            {
                if record.len() < 3 {
                    continue;
                }
                let Ok(count) = record.get(2).unwrap_or("").trim().parse::<u64>() else {
                    continue;
                };
                let Some(tag) = record.get(0) else {
                    continue;
                };
                entries.push((tag.to_string(), count));
            }
        }
        // Stable, count-descending (Python's `sort(reverse=True)`).
        entries.sort_by_key(|entry| std::cmp::Reverse(entry.1));
        Some(Self { entries })
    }
}

/// Port of `DanbooruTagCompletionModel.update_combined_tags`: dataset
/// tags (count-descending) first, then CSV tags not already used in the
/// dataset.
pub fn merge_lists(dataset: &[(String, usize)], csv: &[(String, u64)]) -> Vec<(String, TagCount)> {
    let in_dataset: std::collections::HashSet<&str> =
        dataset.iter().map(|(tag, _)| tag.as_str()).collect();
    let mut combined: Vec<(String, TagCount)> = dataset
        .iter()
        .map(|(tag, count)| (tag.clone(), TagCount::Dataset(*count)))
        .collect();
    combined.extend(
        csv.iter()
            .filter(|(tag, _)| !in_dataset.contains(tag.as_str()))
            .map(|(tag, count)| (tag.clone(), TagCount::Posts(*count))),
    );
    combined
}

/// Up to `limit` suggestions for a prefix (case-insensitive), preserving
/// the combined order so dataset-used tags rank above CSV-only tags.
pub fn suggest_from(combined: &[(String, TagCount)], prefix: &str, limit: usize) -> Vec<usize> {
    if prefix.is_empty() {
        return Vec::new();
    }
    let prefix = prefix.to_lowercase();
    let mut matches = Vec::new();
    for (index, (tag, _)) in combined.iter().enumerate() {
        if tag.to_lowercase().starts_with(&prefix) {
            matches.push(index);
            if matches.len() >= limit {
                break;
            }
        }
    }
    matches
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
    /// Options for the "Normalize tags (visible images)" action. The
    /// derived default enables trim/collapse/dedupe/remove-empty only.
    pub normalize: NormalizeOptions,
    /// Tag typed into the "Add / remove a tag (visible images)" row.
    pub add_tag_text: String,
    /// Whether "Add to all" inserts the tag at the start of the list.
    pub add_tag_at_start: bool,
    pub saved_filter_name: String,
    pub autocomplete: Option<AutocompleteList>,
    pub autocomplete_loaded: bool,
    pub export_message: String,
    /// 0 = all images, 1 = filtered images, 2 = selected images.
    pub export_scope: usize,
    pub export_format: usize,
    /// The question each training example asks about its image.
    pub training_instruction: String,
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
    let max_height = crate::layout::bottom_panel_max_height(ctx.content_rect().height(), 0.35);
    egui::TopBottomPanel::bottom("extras")
        .default_height(180.0_f32.min(max_height))
        .max_height(max_height)
        .resizable(true)
        .show(ctx, |ui| {
            let stats = stats::compute(&app.images, 8);
            let mut subfolders_changed = false;
            ui.horizontal_wrapped(|ui| {
                ui.heading("Dataset");
                let idle = !app.caption_running && !app.chain.running;
                subfolders_changed |= ui
                    .add_enabled(
                        idle,
                        egui::Checkbox::new(
                            &mut app.settings.include_subfolders,
                            "Include subfolders",
                        ),
                    )
                    .on_hover_text(
                        "List images in subfolders of the opened folder. Hidden folders are skipped.",
                    )
                    .changed();
                let depth_changed = ui
                    .add_enabled(
                        idle && app.settings.include_subfolders,
                        egui::DragValue::new(&mut app.settings.subfolder_depth)
                            .range(0..=20)
                            .prefix("depth "),
                    )
                    .on_hover_text("How many levels of subfolders to include. 0 = no limit.")
                    .changed();
                subfolders_changed |= depth_changed;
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
            if subfolders_changed && app.folder.is_some() {
                // Rescan so the new setting shows at once; unsaved edits are flushed.
                app.refresh_folder_images_after_convert();
            }
            ui.separator();
            let stats_clone = stats.clone();
            // Narrow panels stack the three sections instead of clipping them.
            let body_width = ui.available_width();
            let wide = body_width >= crate::layout::EXTRAS_COLUMNS_MIN_WIDTH;
            let column = |index: usize| if wide { index } else { 0 };
            // Scroll both ways so nothing is cut off at the panel edge; the
            // content keeps the panel's width so the columns still fit.
            egui::ScrollArea::both()
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.set_width(body_width);
                    ui.columns(if wide { 3 } else { 1 }, |columns| {
                        let stats = &stats_clone;
                        // Column 0: statistics summary + top tags.
                        columns[column(0)].vertical(|ui| {
                            detailed_stats_ui(ui, app, extras);
                            ui.strong("Tag frequency (top)");
                            for (tag, count) in &stats.top_tags {
                                ui.horizontal(|ui| {
                                    // Long tags (whole captions) are cut with "..."
                                    // so they can never spill into the next column.
                                    if ui
                                        .add(
                                            egui::Button::selectable(
                                                false,
                                                format!("{tag} ({count})"),
                                            )
                                            .truncate(),
                                        )
                                        .on_hover_text(tag)
                                        .clicked()
                                    {
                                        app.filter_text = format!("tag:\"{tag}\"");
                                        app.apply_filter();
                                    }
                                });
                            }
                        });
                        // Column 1: all-tags rename/delete.
                        columns[column(1)].vertical(|ui| {
                            ui.strong("All tags");
                            egui::Grid::new("all_tags_grid").show(ui, |ui| {
                                ui.label("Rename");
                                ui.add(egui::TextEdit::singleline(&mut extras.rename_old));
                                ui.label("to");
                                ui.add(egui::TextEdit::singleline(&mut extras.rename_new));
                                if ui.button("Apply").clicked()
                                    && !extras.rename_old.trim().is_empty()
                                {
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
                            ui.horizontal_wrapped(|ui| {
                                if ui.button("Sort A-Z (keep first)").clicked() {
                                    reorder_visible(app, false);
                                }
                                if ui.button("Reverse (keep first)").clicked() {
                                    reorder_visible(app, true);
                                }
                            });
                            ui.strong("Normalize tags (visible images)");
                            ui.horizontal_wrapped(|ui| {
                                ui.checkbox(&mut extras.normalize.trim, "Trim");
                                ui.checkbox(&mut extras.normalize.lowercase, "Lowercase");
                                ui.checkbox(
                                    &mut extras.normalize.underscores_to_spaces,
                                    "Underscores to spaces",
                                );
                                ui.checkbox(
                                    &mut extras.normalize.collapse_spaces,
                                    "Collapse spaces",
                                );
                                ui.checkbox(
                                    &mut extras.normalize.remove_duplicates,
                                    "Remove duplicates",
                                );
                                ui.checkbox(&mut extras.normalize.remove_empty, "Remove empty");
                            });
                            if ui.button("Normalize").clicked() {
                                normalize_visible(app, &extras.normalize);
                            }
                            ui.strong("Add / remove a tag (visible images)");
                            ui.horizontal_wrapped(|ui| {
                                ui.add(
                                    egui::TextEdit::singleline(&mut extras.add_tag_text)
                                        .desired_width(160.0),
                                );
                                ui.checkbox(&mut extras.add_tag_at_start, "At start");
                            });
                            ui.horizontal_wrapped(|ui| {
                                if ui.button("Add to all").clicked() {
                                    add_remove_visible(
                                        app,
                                        &extras.add_tag_text,
                                        extras.add_tag_at_start,
                                        false,
                                    );
                                }
                                if ui.button("Remove from all").clicked() {
                                    add_remove_visible(
                                        app,
                                        &extras.add_tag_text,
                                        extras.add_tag_at_start,
                                        true,
                                    );
                                }
                            });
                        });
                        // Column 2: find & replace + export + presets.
                        columns[column(2)].vertical(|ui| {
                            ui.strong("Find and replace (visible images)");
                            egui::Grid::new("find_replace_grid").show(ui, |ui| {
                                ui.label("Find");
                                ui.add(egui::TextEdit::singleline(&mut extras.find_text));
                                ui.label("Replace with");
                                ui.add(egui::TextEdit::singleline(&mut extras.replace_text));
                                ui.end_row();
                                ui.checkbox(&mut extras.find_whole_tags, "Whole tags only");
                                ui.checkbox(&mut extras.find_use_regex, "Use regex");
                                if ui.button("Replace").clicked()
                                    && !extras.find_text.trim().is_empty()
                                {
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
                            ui.horizontal(|ui| {
                                if extras.training_instruction.is_empty() {
                                    extras.training_instruction =
                                        String::from("Describe this image.");
                                }
                                if ui
                                    .button("Export training dataset...")
                                    .on_hover_text(
                                        "For fine-tuning a vision model with Unsloth: copies \
                                         the captioned images in the scope above into a folder, \
                                         with dataset.jsonl and a loader script.",
                                    )
                                    .clicked()
                                {
                                    extras.export_message = run_training_export(
                                        app,
                                        extras.export_scope,
                                        &extras.training_instruction,
                                    );
                                }
                                ui.label("Instruction");
                                ui.add(egui::TextEdit::singleline(
                                    &mut extras.training_instruction,
                                ));
                            });
                            if !extras.export_message.is_empty() {
                                ui.label(&extras.export_message);
                            }
                        });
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
fn scope_indices(app: &crate::app::TagGuiApp, scope: usize) -> Vec<usize> {
    match scope {
        0 => (0..app.images.len()).collect(),
        1 => app.visible_indices.clone(),
        _ => app.selection_targets(),
    }
}

fn run_training_export(app: &mut crate::app::TagGuiApp, scope: usize, instruction: &str) -> String {
    let Some(root) = app.folder.clone() else {
        return String::from("Open a folder first.");
    };
    let Some(destination) = rfd::FileDialog::new()
        .set_title("Choose an empty folder for the training dataset")
        .pick_folder()
    else {
        return String::new();
    };
    // Copies inside the open folder would show up as more images.
    if destination.starts_with(&root) {
        return String::from("Choose a folder outside the one that is open.");
    }
    let indices = scope_indices(app, scope);
    let images: Vec<&tg_core::image_entry::ImageEntry> =
        indices.iter().map(|&i| &app.images[i]).collect();
    let separator = app.settings.effective_tag_separator();
    let message =
        match export::unsloth(&images, &separator, instruction.trim(), &root, &destination) {
            Ok(done) => format!(
                "Exported {} images to {} ({} without a caption left out).",
                done.written,
                destination.display(),
                done.uncaptioned
            ),
            Err(error) => format!("Training export failed: {error}"),
        };
    app.log(message.clone());
    message
}

fn run_export(app: &mut crate::app::TagGuiApp, scope: usize, format: ExportFormat) -> String {
    let indices = scope_indices(app, scope);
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

/// Normalise the tags of every visible image in one undo step. Only
/// images whose tags actually change are written and marked.
fn normalize_visible(app: &mut crate::app::TagGuiApp, options: &NormalizeOptions) {
    app.push_undo();
    let separator = app.settings.effective_tag_separator();
    let visible: Vec<usize> = app.visible_indices.clone();
    let mut changed = 0;
    for index in visible {
        let tags = app.images[index].tags.clone();
        let normalized = normalize_tags(&tags, options);
        if normalized != tags
            && sidecar::write_tags(&app.images[index].path, &normalized, &separator).is_ok()
        {
            app.images[index].tags = normalized;
            changed += 1;
        }
    }
    app.log(format!("Normalized tags in {changed} images"));
    app.apply_filter();
    app.sync_tag_edit();
}

/// Add (or, with `remove`, remove) one whole tag on every visible image
/// in one undo step. Only images whose tags actually change are written.
fn add_remove_visible(app: &mut crate::app::TagGuiApp, tag: &str, at_start: bool, remove: bool) {
    let tag = tag.trim();
    if tag.is_empty() {
        return;
    }
    app.push_undo();
    let separator = app.settings.effective_tag_separator();
    let visible: Vec<usize> = app.visible_indices.clone();
    let mut changed = 0;
    for index in visible {
        let mut tags = app.images[index].tags.clone();
        let modified = if remove {
            remove_tag_from_tags(&mut tags, tag)
        } else {
            add_tag_to_tags(&mut tags, tag, at_start)
        };
        if modified && sidecar::write_tags(&app.images[index].path, &tags, &separator).is_ok() {
            app.images[index].tags = tags;
            changed += 1;
        }
    }
    if remove {
        app.log(format!("Removed tag from {changed} images"));
    } else {
        app.log(format!("Added tag to {changed} images"));
    }
    app.apply_filter();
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

/// Autocomplete suggestions for the tag editor's current last token:
/// dataset tag frequencies merged over the Danbooru CSV (Python
/// `DanbooruTagCompletionModel`). `None` when there is nothing to suggest.
///
/// Documented divergence from Python: count ties are broken alphabetically
/// (deterministic) instead of by first-seen order.
pub fn autocomplete_suggestions(
    app: &mut crate::app::TagGuiApp,
    extras: &mut ExtrasState,
) -> Option<Vec<(String, TagCount)>> {
    if !app.settings.autocomplete_tags {
        return None;
    }
    extras.ensure_autocomplete(&app.settings);
    let separator = app.settings.effective_tag_separator();
    let text = app.tag_edit_text.clone();
    let prefix = text
        .rsplit(separator.as_str())
        .next()
        .unwrap_or("")
        .trim()
        .to_string();
    if prefix.chars().count() < 2 {
        return None;
    }
    // Python recomputes the whole-dataset Counter on every edit; doing it
    // per popup frame (only while a prefix is active) matches that cost.
    let dataset = stats::compute(&app.images, usize::MAX).top_tags;
    let combined = match extras.autocomplete.as_ref() {
        Some(list) => merge_lists(&dataset, &list.entries),
        None => dataset
            .into_iter()
            .map(|(tag, count)| (tag, TagCount::Dataset(count)))
            .collect(),
    };
    let has_csv = extras.autocomplete.is_some();
    if combined.is_empty() && !has_csv {
        return None;
    }
    Some(
        suggest_from(&combined, &prefix, 8)
            .into_iter()
            .map(|index| combined[index].clone())
            .collect(),
    )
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
        for (tag, count) in &suggestions {
            // Parity: the completer shows bare tags; counts ride along as
            // hover text (Python shows counts only in the All-Tags dock).
            let hover = match count {
                TagCount::Dataset(n) => format!("used on {n} images in this dataset"),
                TagCount::Posts(n) => format!("{n} posts on Danbooru"),
            };
            let button = egui::Button::new(tag.clone())
                .small()
                .sense(egui::Sense::click());
            let response = ui.add(button).on_hover_text(hover);
            if response.clicked() {
                apply_suggestion(app, extras, tag);
                clicked = true;
            }
        }
    });
    clicked
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_temp_csv(content: &str) -> tempfile::NamedTempFile {
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), content).unwrap();
        file
    }

    #[test]
    fn loads_danbooru_header_format() {
        let file = write_temp_csv(
            "tag,category,post_count,aliases\nz99s,4,40,\n1girl,0,30,\nblue_eyes,0,30,\n",
        );
        let list = AutocompleteList::load(file.path()).unwrap();
        assert_eq!(
            list.entries,
            vec![
                ("z99s".to_string(), 40),
                ("1girl".to_string(), 30),
                ("blue_eyes".to_string(), 30),
            ]
        );
    }

    #[test]
    fn loads_name_header_with_reordered_columns() {
        let file = write_temp_csv(
            "post_count,aliases,name\n500,,cat ears\nnotanumber,,unparseable\n,4,\n",
        );
        let list = AutocompleteList::load(file.path()).unwrap();
        // Unparseable counts fall back to 0 (kept), like Python's int()
        // ValueError branch inside the DictReader path.
        assert_eq!(list.entries[0], ("cat ears".to_string(), 500));
        assert!(list
            .entries
            .iter()
            .any(|(tag, count)| tag == "unparseable" && *count == 0));
    }

    #[test]
    fn headerless_fallback_skips_bad_rows() {
        // No `name` header -> positional columns
        // `name, category, post_count, aliases`.
        let file = write_temp_csv(
            "tag,category,count,aliases\nsolo,1,9000,\nbroken,x,notanumber,\ntooshort,2\n",
        );
        let list = AutocompleteList::load(file.path()).unwrap();
        // Header row: count not an int -> skipped; broken/tooshort skipped.
        assert_eq!(list.entries, vec![("solo".to_string(), 9000)]);
    }

    #[test]
    fn merge_puts_dataset_first_and_dedupes() {
        let dataset = vec![("1girl".to_string(), 12), ("solo".to_string(), 5)];
        let csv = vec![
            ("1girl".to_string(), 5_000_000),
            ("long_hair".to_string(), 900),
            ("solo".to_string(), 1000),
        ];
        let merged = merge_lists(&dataset, &csv);
        let tags: Vec<&str> = merged.iter().map(|(t, _)| t.as_str()).collect();
        assert_eq!(tags, vec!["1girl", "solo", "long_hair"]);
        assert_eq!(merged[0].1, TagCount::Dataset(12));
        assert_eq!(merged[2].1, TagCount::Posts(900));
    }

    #[test]
    fn suggestions_respect_order_and_limit() {
        let merged = vec![
            ("1girl".to_string(), TagCount::Dataset(12)),
            ("1boy".to_string(), TagCount::Posts(50)),
            ("1other".to_string(), TagCount::Posts(40)),
            ("other".to_string(), TagCount::Dataset(1)),
        ];
        let picks = suggest_from(&merged, "1", 2);
        assert_eq!(picks, vec![0, 1]);
        assert!(suggest_from(&merged, "", 8).is_empty());
        assert_eq!(suggest_from(&merged, "O", 8), vec![3]);
    }

    /// Build an app whose images are real files in `dir`, one per entry of
    /// `tags`, with the given tags already loaded. Returns the app.
    fn app_with_tags(dir: &std::path::Path, tags: &[&[&str]]) -> crate::app::TagGuiApp {
        let mut app = crate::app::TagGuiApp::new(Settings::default());
        app.images = tags
            .iter()
            .enumerate()
            .map(|(i, tags)| {
                let path = dir.join(format!("{i}.png"));
                std::fs::write(&path, b"dummy").unwrap();
                let tags: Vec<String> = tags.iter().map(|tag| tag.to_string()).collect();
                tg_core::image_entry::ImageEntry {
                    path,
                    dimensions: None,
                    tags,
                    file_size: None,
                    has_caption_file: false,
                    thumbnail: None,
                }
            })
            .collect();
        app.visible_indices = (0..tags.len()).collect();
        app
    }

    #[test]
    fn normalize_visible_is_one_undo_step_and_skips_hidden() {
        let dir = tempfile::tempdir().unwrap();
        let mut app = app_with_tags(dir.path(), &[&[" Hat ", "hat", "a"], &["clean"], &[" x "]]);
        // Image 2 is hidden by the filter and must not be touched.
        app.visible_indices = vec![0, 1];
        let options = NormalizeOptions::default();
        normalize_visible(&mut app, &options);
        assert_eq!(app.images[0].tags, vec!["Hat", "hat", "a"]);
        assert_eq!(app.images[1].tags, vec!["clean"]);
        assert_eq!(app.images[2].tags, vec![" x "]);
        assert_eq!(app.undo_stack.len(), 1);
        // The changed image was written to its sidecar.
        let on_disk = tg_core::sidecar::read_tags(&app.images[0].path, ", ").unwrap();
        assert_eq!(on_disk, vec!["Hat", "hat", "a"]);
        app.undo();
        assert_eq!(app.images[0].tags, vec![" Hat ", "hat", "a"]);
    }

    #[test]
    fn add_and_remove_visible_only_touch_changed_images() {
        let dir = tempfile::tempdir().unwrap();
        let mut app = app_with_tags(dir.path(), &[&["a"], &["a", "b"], &["c"]]);
        app.visible_indices = vec![0, 1];
        add_remove_visible(&mut app, "  z ", true, false);
        assert_eq!(app.images[0].tags, vec!["z", "a"]);
        assert_eq!(app.images[1].tags, vec!["z", "a", "b"]);
        assert_eq!(app.images[2].tags, vec!["c"]);
        assert_eq!(app.undo_stack.len(), 1);

        add_remove_visible(&mut app, "a", false, true);
        assert_eq!(app.images[0].tags, vec!["z"]);
        assert_eq!(app.images[1].tags, vec!["z", "b"]);
        assert_eq!(app.images[2].tags, vec!["c"]);
        assert_eq!(app.undo_stack.len(), 2);

        // Empty tag is ignored entirely: no undo step is pushed.
        add_remove_visible(&mut app, "   ", false, false);
        assert_eq!(app.undo_stack.len(), 2);
    }
}
