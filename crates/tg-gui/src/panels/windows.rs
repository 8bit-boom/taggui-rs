use super::*;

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
    crate::layout::constrain(
        egui::Window::new("Near-duplicate images"),
        ctx,
        560.0,
    )
        .id(egui::Id::new("near_duplicates"))
        .open(&mut is_open)
        .show(ctx, |ui| {
            egui::ScrollArea::both()
                .auto_shrink([false, true])
                .show(ui, |ui| {
            ui.label("Finding duplicates changes nothing.");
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
            ui.separator();
            ui.horizontal(|ui| {
                if ui
                    .add_enabled(
                        !running && !app.dupes_groups.is_empty(),
                        egui::Button::new(format!(
                            "Move extra copies to '{}' folder...",
                            tg_core::dupemove::DUPLICATES_DIR_NAME
                        )),
                    )
                    .on_hover_text(
                        "The first image of each group stays. The others move, with their caption files.",
                    )
                    .clicked()
                {
                    app.dupes_confirm_move = true;
                }
            });
            ui.label("Nothing is ever deleted.");
            });
        });
    if !is_open {
        app.dupes_confirm_move = false;
    }
    app.dupes_open = is_open;
    let mut move_confirmed = false;
    if app.dupes_open && app.dupes_confirm_move {
        let paths: Vec<std::path::PathBuf> =
            app.images.iter().map(|image| image.path.clone()).collect();
        let planned = tg_core::dupemove::plan_moves(&app.dupes_groups, &paths).len();
        let destination = app
            .folder
            .as_ref()
            .map(|folder| {
                folder
                    .join(tg_core::dupemove::DUPLICATES_DIR_NAME)
                    .display()
                    .to_string()
            })
            .unwrap_or_default();
        let mut decision = None;
        crate::layout::constrain(egui::Window::new("Move duplicate images?"), ctx, 360.0)
            .id(egui::Id::new("move_duplicates_confirm"))
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                ui.label(format!(
                    "{planned} images will be moved (with their caption files) into {destination}. \
                     The first image of each group stays. Nothing is deleted."
                ));
                ui.horizontal(|ui| {
                    if ui.button("Move").clicked() {
                        decision = Some(true);
                    }
                    if ui.button("Cancel").clicked() {
                        decision = Some(false);
                    }
                });
            });
        match decision {
            Some(true) => move_confirmed = true,
            Some(false) => app.dupes_confirm_move = false,
            None => {}
        }
    }
    if move_confirmed {
        move_duplicates(app);
    }
    if start {
        start_dupe_scan(ctx, app);
    }
    if let Some(index) = clicked {
        if index < app.images.len() {
            app.select(index);
        }
    }
}

/// Move every extra member of each duplicate group into the `duplicates`
/// subfolder of the dataset folder (the first member of each group stays).
/// Unsaved tags are flushed and the folder rescanned first, so the caption
/// files are current before they move. Nothing is deleted or overwritten.
fn move_duplicates(app: &mut TagGuiApp) {
    app.dupes_confirm_move = false;
    let Some(folder) = app.folder.clone() else {
        app.log("No folder is open.");
        return;
    };
    let paths: Vec<std::path::PathBuf> =
        app.images.iter().map(|image| image.path.clone()).collect();
    let plan = tg_core::dupemove::plan_moves(&app.dupes_groups, &paths);
    // Flushes tags and rescans; this also clears the duplicate results. The
    // plan holds paths, so it stays valid after the indices change.
    app.refresh_folder_images_after_convert();
    let destination = folder.join(tg_core::dupemove::DUPLICATES_DIR_NAME);
    let mut moved = 0usize;
    for (_, from) in &plan {
        match tg_core::dupemove::move_aside(from, &destination) {
            Ok(_) => moved += 1,
            Err(error) => app.log(format!("Could not move {}: {error}", from.display())),
        }
    }
    app.log(format!(
        "Moved {moved} duplicate images to {}",
        destination.display()
    ));
    // Reload without flushing: the moved images no longer exist at their
    // old paths, so writing their tags there would recreate caption files.
    app.open_folder(folder);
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
    crate::layout::constrain(egui::Window::new("Dataset health"), ctx, 560.0)
        .id(egui::Id::new("dataset_health"))
        .open(&mut is_open)
        .show(ctx, |ui| {
            egui::ScrollArea::both()
                .auto_shrink([false, true])
                .show(ui, |ui| {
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
                                egui::DragValue::new(&mut options.max_caption_chars)
                                    .range(0..=1_000_000),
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
                                let text =
                                    format!("{name} - {} - {}", issue.kind.label(), issue.detail);
                                if ui
                                    .selectable_label(app.selected == Some(issue.index), text)
                                    .clicked()
                                {
                                    clicked = Some(issue.index);
                                }
                            }
                        });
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
    crate::layout::constrain(egui::Window::new("Review captions"), ctx, 460.0)
        .id(egui::Id::new("review_captions"))
        .open(&mut is_open)
        .show(ctx, |ui| {
            egui::ScrollArea::both()
                .auto_shrink([false, true])
                .show(ui, |ui| {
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
                            .on_hover_text(
                                "Jump to the next image that is neither approved nor flagged.",
                            )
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
                                let clear_button = ui.add_enabled(
                                    flagged_count > 0,
                                    egui::Button::new("Clear flags"),
                                );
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
    crate::layout::constrain(egui::Window::new("Generate Captions"), ctx, 360.0)
        .collapsible(false)
        .resizable(false)
        .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
        .show(ctx, |ui| {
            let count = if app.caption_confirm_runs_chain {
                crate::chains::chain_targets(app).len()
            } else {
                app.caption_run_target_count()
            };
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
