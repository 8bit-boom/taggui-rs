use super::*;

/// Caption backup folders kept per dataset; older ones are pruned after
/// each backup.
const CAPTION_BACKUPS_KEPT: usize = 5;
/// Smallest gap between two writes of the run manifest during a run. The
/// final write when the run ends is never throttled.
const RUN_MANIFEST_WRITE_INTERVAL: std::time::Duration = std::time::Duration::from_secs(2);

/// File name of a path as a string ("" when there is none).
fn file_name_string(path: &std::path::Path) -> String {
    path.file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}

/// Indices of the images (in `names` order) that an unfinished run still
/// has to caption, matched by file name.
pub(crate) fn remaining_indices(manifest: &RunManifest, names: &[String]) -> Vec<usize> {
    let remaining: HashSet<String> = manifest.remaining().into_iter().collect();
    names
        .iter()
        .enumerate()
        .filter(|(_, name)| remaining.contains(name.as_str()))
        .map(|(index, _)| index)
        .collect()
}

impl TagGuiApp {
    pub fn start_captioning(&mut self) {
        if self.caption_running {
            return;
        }
        let continued = self.continued_manifest.take();
        let settings = crate::presets::capture_caption_settings(self);
        let target_count = self.caption_run_target_count();
        let retrying = self.retry_targets.is_some();
        if target_count == 0 {
            // Clear the one-run override so a retry that found nothing
            // cannot leak into the next run.
            self.retry_targets = None;
            self.log("Select at least one image first.");
            return;
        }
        let targets: Vec<(usize, PathBuf)> = self
            .caption_targets()
            .into_iter()
            .take(target_count)
            .map(|index| (index, self.images[index].path.clone()))
            .collect();
        // The override applies to this run only.
        self.retry_targets = None;
        let target_indices: Vec<usize> = targets.iter().map(|(index, _)| *index).collect();
        let target_names: Vec<String> = targets
            .iter()
            .map(|(_, path)| self.manifest_name(path))
            .collect();
        let (sender, receiver) = mpsc::channel();
        self.caption_results = receiver;
        self.caption_cancel = Arc::new(AtomicBool::new(false));
        let separator = self.settings.effective_tag_separator();
        let started = match crate::runner::spawn_caption_run(
            crate::runner::RunOptions {
                settings: &settings,
                prompt: None,
                tag_separator: &separator,
                targets,
                keep_models_loaded: false,
                step_outputs: None,
                vllm: &self.settings.vllm,
            },
            self.caption_cancel.clone(),
            sender,
        ) {
            Ok(started) => started,
            Err(message) => {
                self.log(message);
                return;
            }
        };
        for line in started.log_lines {
            self.log(line);
        }
        if self.test_run_count > 0 && !retrying {
            self.log(format!(
                "Test run: captioning the first {target_count} images"
            ));
        }
        // Remember this model's settings now that a run really used them.
        crate::presets::remember_model_settings(self);
        self.caption_workers = started.workers;
        self.caption_running = true;
        // The run is real now: a manifest lets it resume if it is interrupted.
        self.resumable_run = None;
        let started_unix = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|elapsed| elapsed.as_secs())
            .unwrap_or(0);
        self.run_manifest =
            Some(continued.unwrap_or_else(|| {
                RunManifest::new(started_unix, &settings.backend, target_names)
            }));
        self.write_run_manifest();
        if self.settings.backup_before_caption_run {
            self.backup_captions_before_run(&target_indices);
        }
        // One undo entry for the whole run, pushed before any caption lands.
        if self.caption_position != CaptionPosition::DoNotAdd {
            self.push_undo();
            self.undo_grouped = true;
        }
        self.caption_started_at = Some(std::time::Instant::now());
        self.caption_failures.clear();
        self.caption_done_count = 0;
        self.caption_target_count = target_count;
    }

    /// Opt-in safety copy: copies the existing caption files of the run's
    /// target images into a `.taggui-backup` folder. A failure is logged and
    /// never stops the run.
    pub(crate) fn backup_captions_before_run(&mut self, targets: &[usize]) {
        let folder = self.folder.clone().or_else(|| {
            targets
                .first()
                .and_then(|&index| self.images[index].path.parent().map(PathBuf::from))
        });
        let Some(folder) = folder else {
            return;
        };
        let paths: Vec<PathBuf> = targets
            .iter()
            .map(|&index| self.images[index].path.clone())
            .collect();
        match sidecar::backup_all(&paths, &folder) {
            Ok((_, 0)) => self.log("No caption files to back up."),
            Ok((backup_dir, count)) => self.log(format!(
                "Backed up {count} caption files to {}",
                backup_dir.display()
            )),
            Err(error) => self.log(format!("Could not back up captions: {error}")),
        }
        match sidecar::prune_backups(&folder, CAPTION_BACKUPS_KEPT) {
            Ok(0) => {}
            Ok(removed) => self.log(format!(
                "Removed {removed} old caption backups (keeping the newest {CAPTION_BACKUPS_KEPT})"
            )),
            Err(error) => self.log(format!("Could not clean up old caption backups: {error}")),
        }
    }

    /// Images a captioning run covers: the multi-selection if there is
    /// one, otherwise the visible (filtered) images; optionally without
    /// those that already have tags.
    pub fn caption_targets(&self) -> Vec<usize> {
        if let Some(retry) = &self.retry_targets {
            return retry
                .iter()
                .copied()
                .filter(|&index| index < self.images.len())
                .collect();
        }
        let base: Vec<usize> = if self.multi_selected.len() > 1 {
            self.visible_indices
                .iter()
                .copied()
                .filter(|index| self.multi_selected.contains(index))
                .collect()
        } else {
            self.visible_indices.clone()
        };
        if self.skip_already_captioned {
            base.into_iter()
                .filter(|&index| self.images[index].tags.is_empty())
                .collect()
        } else {
            base
        }
    }

    /// How many images the next run would target (test-run truncation
    /// included), mirroring Python's `selected_image_count` gate for the
    /// caption confirmation dialog.
    pub fn caption_run_target_count(&self) -> usize {
        let base = self.caption_targets().len();
        if self.retry_targets.is_none() && self.test_run_count > 0 {
            base.min(self.test_run_count)
        } else {
            base
        }
    }

    pub(super) fn ingest_caption_result(&mut self, result: CaptionResult) {
        if result.index >= self.images.len() {
            // Run-level failure (e.g. the model could not be loaded).
            if let Some(error) = result.error {
                self.caption_failures.push(CaptionFailure {
                    index: None,
                    name: String::from("(model load)"),
                    error,
                });
            }
            return;
        }
        self.caption_done_count += 1;
        match (result.caption, result.error) {
            (Some(caption), _) => {
                let name = self.images[result.index]
                    .path
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned();
                let elapsed = result.elapsed_seconds;
                self.log(format!("{name} ({elapsed:.1} s): {caption}"));
                self.apply_caption(result.index, &caption);
                self.record_run_progress(result.index);
            }
            (None, Some(error)) => {
                let path = &self.images[result.index].path;
                tracing::warn!(image = %path.display(), error = %error, "caption failed");
                let name = path
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned();
                self.caption_failures.push(CaptionFailure {
                    index: Some(result.index),
                    name,
                    error,
                });
            }
            (None, None) => {}
        }
    }

    /// Re-runs captioning for the images whose captions failed in the last
    /// run. Skips the "are you sure" confirmation on purpose.
    pub fn retry_failed_captions(&mut self) {
        if self.caption_running {
            return;
        }
        let mut indices: Vec<usize> = Vec::new();
        for failure in &self.caption_failures {
            if let Some(index) = failure.index {
                if !indices.contains(&index) {
                    indices.push(index);
                }
            }
        }
        if indices.is_empty() {
            self.log("No failed images to retry.");
            return;
        }
        self.retry_targets = Some(indices);
        self.start_captioning();
    }

    /// Starts the "turn the PC off after a run" shutdown and logs the outcome.
    pub(crate) fn request_shutdown_after_run(&mut self) {
        match crate::power::shutdown_after_delay() {
            Ok(()) => self.log(format!(
                "Turning the PC off in {} s. Run `shutdown /a` in a terminal to cancel.",
                crate::power::SHUTDOWN_DELAY_SECONDS
            )),
            Err(error) => self.log(format!("Could not turn the PC off: {error}")),
        }
    }

    /// Ends the current run: joins workers, logs the summary, and emits
    /// the Python finish alert (log-only, skipped on cancel).
    pub(super) fn finish_caption_run(&mut self, completed: bool) {
        self.undo_grouped = false;
        for handle in self.caption_workers.drain(..) {
            let _ = handle.join();
        }
        self.caption_running = false;
        let elapsed = self
            .caption_started_at
            .map(|started| started.elapsed().as_secs_f64())
            .unwrap_or(0.0);
        let per_image = if self.caption_done_count > 0 {
            elapsed / self.caption_done_count as f64
        } else {
            0.0
        };
        let canceled = self.caption_cancel.load(Ordering::Relaxed);
        self.finish_run_manifest(completed && !canceled);
        if completed {
            // Only the run's own finish-alert choice decides whether the OS
            // is asked for attention; `update()` checks window focus.
            self.pending_attention_request = self.caption_show_alert;
            self.log(format!(
                "Finished captioning {} images in {elapsed:.1} s \
                ({per_image:.1} s/image); {} failed",
                self.caption_done_count,
                self.caption_failures.len()
            ));
            if self.caption_done_count > 0 {
                self.log("Press Ctrl+Z to undo the whole captioning run.");
            }
            if self.caption_show_alert {
                if self.caption_done_count > 0
                    && self.caption_failures.len() >= self.caption_done_count
                {
                    self.log(
                        "An error occurred during captioning. \
                        See the console for more information.",
                    );
                } else {
                    self.log("Captioning has finished.");
                }
            }
            if !canceled && self.settings.shutdown_after_run {
                self.request_shutdown_after_run();
            }
        } else if canceled {
            match &self.resumable_run {
                Some((done, total, _)) => {
                    let line = format!(
                        "Captioning stopped: {done} of {total} images done. \
                        Use 'Continue captioning' to do the rest."
                    );
                    self.log(line);
                }
                None => self.log("Captioning stopped."),
            }
        } else {
            self.log(format!(
                "Captioning stopped after {} images (run-level error)",
                self.caption_done_count
            ));
        }
        self.caption_show_alert = false;
    }

    /// Resumes an interrupted run: captions the images it still has to do,
    /// with the current Auto-Captioner settings. Skips the confirmation, like
    /// "Retry failed".
    pub fn resume_interrupted_run(&mut self) {
        if self.caption_running {
            return;
        }
        // Kept until the run really starts, so a failed start can be retried.
        let Some((_, _, remaining)) = self.resumable_run.clone() else {
            return;
        };
        self.continued_manifest = self
            .folder
            .as_deref()
            .and_then(RunManifest::load)
            .or_else(|| self.run_manifest.clone());
        self.retry_targets = Some(remaining);
        self.start_captioning();
    }

    /// Looks for an unfinished run in `folder` (its `.taggui-run` file) and
    /// offers to resume it. Called after the folder's images are loaded.
    pub(super) fn detect_resumable_run(&mut self, folder: &std::path::Path) {
        self.resumable_run = None;
        let Some(manifest) = RunManifest::load(folder) else {
            return;
        };
        if manifest.remaining().is_empty() {
            if let Err(error) = RunManifest::clear(folder) {
                tracing::warn!(error = %error, "could not remove the finished run manifest");
            }
            return;
        }
        self.offer_resume(&manifest);
        if let Some((done, total, _)) = self.resumable_run {
            self.log(format!(
                "An interrupted captioning run was found ({done} of {total} images done). \
                Use 'Continue captioning' in the Auto-Captioner."
            ));
        }
    }

    /// Sets `resumable_run` from `manifest` when some of its images are still
    /// in the image list; clears it otherwise.
    fn offer_resume(&mut self, manifest: &RunManifest) {
        let names: Vec<String> = self
            .images
            .iter()
            .map(|image| self.manifest_name(&image.path))
            .collect();
        let remaining = remaining_indices(manifest, &names);
        self.resumable_run = if remaining.is_empty() {
            None
        } else {
            Some((manifest.done.len(), manifest.targets.len(), remaining))
        };
    }

    /// Notes that the image at `index` was captioned, and writes the manifest
    /// unless a write happened less than `RUN_MANIFEST_WRITE_INTERVAL` ago
    /// (the end of the run writes the rest).
    fn record_run_progress(&mut self, index: usize) {
        let Some(image) = self.images.get(index) else {
            return;
        };
        let name = self.manifest_name(&image.path);
        let Some(manifest) = self.run_manifest.as_mut() else {
            return;
        };
        manifest.mark_done(&name);
        let due = match self.run_manifest_written_at {
            None => true,
            Some(written) => written.elapsed() >= RUN_MANIFEST_WRITE_INTERVAL,
        };
        if due {
            self.write_run_manifest();
        }
    }

    /// Writes the in-memory manifest to the folder. A failure is logged and
    /// never stops the run (for example a read-only folder).
    fn write_run_manifest(&mut self) {
        self.run_manifest_written_at = Some(std::time::Instant::now());
        let (Some(manifest), Some(folder)) = (self.run_manifest.as_ref(), self.folder.as_ref())
        else {
            return;
        };
        if let Err(error) = manifest.save(folder) {
            tracing::warn!(
                folder = %folder.display(),
                error = %error,
                "could not save the captioning run manifest"
            );
        }
    }

    /// End-of-run bookkeeping for the manifest. A run that reported every
    /// target is finished: its manifest is removed. Otherwise the final state
    /// is written and the run is offered for resuming.
    fn finish_run_manifest(&mut self, all_done: bool) {
        if all_done {
            self.run_manifest = None;
            if let Some(folder) = self.folder.as_ref() {
                if let Err(error) = RunManifest::clear(folder) {
                    tracing::warn!(error = %error, "could not remove the finished run manifest");
                }
            }
            return;
        }
        if let Some(manifest) = self.run_manifest.clone() {
            self.write_run_manifest();
            self.offer_resume(&manifest);
        }
    }

    /// The name an image has in the run manifest: its path inside the folder
    /// (`/` separators), so equal file names in subfolders stay apart.
    fn manifest_name(&self, path: &std::path::Path) -> String {
        match self
            .folder
            .as_deref()
            .and_then(|folder| path.strip_prefix(folder).ok())
        {
            Some(relative) => relative
                .components()
                .map(|part| part.as_os_str().to_string_lossy())
                .collect::<Vec<_>>()
                .join("/"),
            None => file_name_string(path),
        }
    }

    /// Takes in the results that have arrived and ends the run when it is over.
    pub(super) fn poll_caption_run(&mut self) {
        if !self.caption_running {
            return;
        }
        // Checked before draining, so the last result cannot be missed.
        let workers_done = self
            .caption_workers
            .iter()
            .all(|handle| handle.is_finished());
        self.ingest_arrived_results();
        let all_reported = self.caption_done_count >= self.caption_target_count;
        if all_reported || workers_done {
            self.finish_caption_run(all_reported);
        }
    }

    fn ingest_arrived_results(&mut self) {
        while let Ok(result) = self.caption_results.try_recv() {
            self.ingest_caption_result(result);
        }
    }

    /// Stops the run at once, keeping its progress. Waits for the workers.
    pub(super) fn abort_caption_run(&mut self) {
        if !self.caption_running {
            return;
        }
        self.caption_cancel.store(true, Ordering::Relaxed);
        self.ingest_arrived_results();
        self.finish_caption_run(false);
    }

    /// Saves a running job's progress when the app closes, without waiting
    /// for the images still being captioned.
    pub(super) fn save_caption_progress_on_exit(&mut self) {
        if !self.caption_running {
            return;
        }
        self.caption_cancel.store(true, Ordering::Relaxed);
        self.ingest_arrived_results();
        self.write_run_manifest();
    }

    pub fn stop_captioning(&mut self) {
        if self.caption_running {
            self.caption_cancel.store(true, Ordering::Relaxed);
            self.log("Canceling captioning...");
        }
    }
}

#[cfg(test)]
mod run_manifest_tests {
    use super::*;

    #[test]
    fn remaining_indices_match_by_file_name() {
        let mut manifest = RunManifest::new(
            1,
            "remote",
            vec!["b.png".into(), "missing.png".into(), "d.png".into()],
        );
        manifest.mark_done("b.png");
        let names: Vec<String> = ["a.png", "b.png", "c.png", "d.png"]
            .iter()
            .map(|name| name.to_string())
            .collect();
        // "b.png" is done, "missing.png" is not in the folder, "a.png" and
        // "c.png" were never targets.
        assert_eq!(remaining_indices(&manifest, &names), vec![3]);
        manifest.mark_done("d.png");
        assert_eq!(remaining_indices(&manifest, &names), Vec::<usize>::new());
    }
}

#[cfg(test)]
mod resume_tests {
    use super::*;

    /// A fake chat-completions server that answers after a short delay.
    fn fake_server() -> String {
        use std::io::{BufRead, BufReader, Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { return };
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut length = 0;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 {
                        break;
                    }
                    let line = line.to_ascii_lowercase();
                    if let Some(value) = line.strip_prefix("content-length:") {
                        length = value.trim().parse().unwrap();
                    }
                    if line == "\r\n" {
                        break;
                    }
                }
                let mut body = vec![0; length];
                if reader.read_exact(&mut body).is_err() {
                    continue;
                }
                std::thread::sleep(std::time::Duration::from_millis(150));
                let reply = r#"{"choices":[{"message":{"content":"a caption"}}]}"#;
                let _ = write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
                     Content-Length: {}\r\nConnection: close\r\n\r\n{reply}",
                    reply.len()
                );
            }
        });
        url
    }

    fn open_app(folder: &std::path::Path, url: &str) -> TagGuiApp {
        let settings = tg_core::settings::Settings {
            include_subfolders: true,
            ..Default::default()
        };
        let mut app = TagGuiApp::new(settings);
        app.backend = CaptionBackend::RemoteApi;
        app.api_base_url = url.to_string();
        app.api_model_name = "fake".to_string();
        app.batch_size = 1;
        app.open_folder(folder.to_path_buf());
        app.selected = None;
        app
    }

    fn poll_until(app: &mut TagGuiApp, reached: impl Fn(&TagGuiApp) -> bool) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        while !reached(app) {
            assert!(
                std::time::Instant::now() < deadline,
                "caption run timed out"
            );
            std::thread::sleep(std::time::Duration::from_millis(5));
            app.poll_caption_run();
        }
    }

    #[test]
    fn a_stopped_job_continues_and_keeps_its_count() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("sub")).unwrap();
        // The same file names at two levels.
        for name in [
            "a.png",
            "b.png",
            "c.png",
            "d.png",
            "sub/a.png",
            "sub/b.png",
            "sub/c.png",
            "sub/d.png",
        ] {
            image::RgbImage::new(4, 4)
                .save(dir.path().join(name))
                .unwrap();
        }
        let url = fake_server();
        let mut app = open_app(dir.path(), &url);
        app.start_captioning();
        poll_until(&mut app, |app| app.caption_done_count == 1);
        app.stop_captioning();
        poll_until(&mut app, |app| !app.caption_running);
        let (first, total, _) = app.resumable_run.clone().unwrap();
        assert_eq!(total, 8);
        assert!((1..8).contains(&first), "{first}");

        // A second stop keeps counting the whole job.
        app.resume_interrupted_run();
        poll_until(&mut app, |app| app.caption_done_count == 1);
        app.stop_captioning();
        poll_until(&mut app, |app| !app.caption_running);
        let (second, total, _) = app.resumable_run.clone().unwrap();
        assert_eq!(total, 8);
        assert!(second > first, "{first} then {second}");

        // As after a restart.
        let mut app = open_app(dir.path(), &url);
        assert_eq!(app.resumable_run.as_ref().unwrap().0, second);
        app.resume_interrupted_run();
        poll_until(&mut app, |app| !app.caption_running);
        for image in &app.images {
            assert_eq!(image.tags.len(), 1, "{:?}", image.path);
        }
        assert!(app.resumable_run.is_none());
        assert!(RunManifest::load(dir.path()).is_none());
    }
}
