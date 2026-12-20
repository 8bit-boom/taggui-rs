use super::*;

impl TagGuiApp {
    /// Fetch the Hub file list for the repo and pre-fill the files
    /// field with everything the local engine can use (GGUF shards,
    /// mmproj projectors, ONNX models, tag CSVs) - the auto-install
    /// path: one click per repo instead of hunting filenames.
    pub fn fetch_repo_files(&mut self) {
        if self.download_fetching {
            return;
        }
        let repo = self.download_repo.trim().to_owned();
        if repo.is_empty() {
            self.log("Enter a repository id first.");
            return;
        }
        self.download_fetching = true;
        self.download_repo_files.clear();
        let sender = repo_files_sender();
        thread::spawn(move || {
            if let Ok(files) = hf::list_files(&repo, None) {
                let _ = sender.send((repo, files));
            }
        });
    }

    pub fn poll_repo_files(&mut self) {
        for (repo, files) in take_repo_files() {
            self.download_fetching = false;
            self.download_repo_files = files.clone();
            // Auto-pick: GGUF files (model shards + projectors), ONNX
            // models, and the WD tag CSV.
            let wanted: Vec<String> = files
                .into_iter()
                .filter(|file| {
                    let lower = file.to_lowercase();
                    lower.ends_with(".gguf")
                        || lower.ends_with(".onnx")
                        || lower.ends_with("selected_tags.csv")
                })
                .collect();
            self.log(format!(
                "{repo}: {} downloadable model files found",
                wanted.len()
            ));
            if !wanted.is_empty() {
                self.download_files = wanted.join(", ");
            }
        }
    }

    /// A download finished: remember the repo and select it.
    pub(super) fn finish_download(&mut self, repo: &str) {
        if let Some(model_repo) = self.projector_for.take() {
            // The model's separate projector just finished downloading.
            self.select_model(&model_repo);
            self.log(format!(
                "{repo}: projector downloaded; {model_repo} selected."
            ));
            return;
        }
        if self.local_model(repo).is_none() {
            self.log(format!("{repo}: download incomplete - see progress above."));
            return;
        }
        let built_in = tg_caption::catalog::CATALOG.iter().any(|e| e.repo == repo);
        if !built_in && !self.settings.user_models.iter().any(|m| m == repo) {
            self.settings.user_models.push(repo.to_owned());
            let _ = self
                .settings
                .save(&tg_core::settings::default_config_path());
        }
        self.select_model_with_projector(repo);
        self.log(format!("{repo}: downloaded and selected."));
    }

    /// Launch a background download of the Model Manager's repo/files.
    /// The worker locks the shared slot only briefly per progress update;
    /// the UI copies the slot every frame in `poll_background`.
    pub fn start_download(&mut self) {
        if self.download_active {
            return;
        }
        let repo = self.download_repo.trim().to_owned();
        let files: Vec<String> = self
            .download_files
            .split(',')
            .map(|file| file.trim().to_owned())
            .filter(|file| !file.is_empty())
            .collect();
        if repo.is_empty() {
            self.log("Enter a repository id first.");
            return;
        }
        // No explicit file list: the worker lists the repo and picks the
        // right quantization / projector / tagger files itself.
        let models_dir = tg_caption::catalog::repo_dir(&self.models_dir(), &repo);
        self.download_pending = Some(repo.clone());
        self.download_active = true;
        self.download_progress.clear();
        self.download_cancel.store(false, Ordering::Relaxed);
        let cancel = Arc::clone(&self.download_cancel);
        let slot = download_progress_slot();
        let slot_for_worker = Arc::clone(&slot);
        let done = Arc::new(AtomicBool::new(false));
        download_done_flags()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clear();
        download_done_flags()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(Arc::clone(&done));
        thread::spawn(move || {
            let slot = slot_for_worker;
            let mut files = files;
            if files.is_empty() {
                match hf::list_files(&repo, None) {
                    Ok(listing) => {
                        let kind = tg_caption::catalog::detect_kind(&listing)
                            .unwrap_or_else(|| tg_caption::catalog::kind_of_repo(&repo));
                        files = tg_caption::catalog::pick_files(kind, &listing);
                    }
                    Err(error) => {
                        slot.lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner())
                            .push(format!("{repo}: FAILED - {error}"));
                    }
                }
                if files.is_empty() {
                    slot.lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .push(format!("{repo}: no usable model files found"));
                }
            }
            for file in &files {
                {
                    let mut slot_lock =
                        slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                    slot_lock.push(format!("{file}: downloading..."));
                }
                let file_name = file.clone();
                let result = hf::download_file_cancellable(
                    &repo,
                    file,
                    None,
                    &models_dir,
                    &mut |done_bytes, total| {
                        let mut slot_lock =
                            slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                        if let Some(line) = slot_lock.last_mut() {
                            if total > 0 {
                                *line = format!(
                                    "{file_name}: {done_bytes} / {total}                                      bytes");
                            } else {
                                *line = format!("{file_name}: {done_bytes} bytes");
                            }
                        }
                    },
                    &cancel,
                );
                let mut slot_lock = slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                match result {
                    Ok(path) => {
                        if let Some(line) = slot_lock.last_mut() {
                            *line = format!("{file}: saved to {}", path.display());
                        }
                    }
                    Err(hf::HfError::Cancelled { .. }) => {
                        if let Some(line) = slot_lock.last_mut() {
                            *line = format!("{file}: cancelled (partial file kept)");
                        }
                        slot_lock.push("Download cancelled.".to_owned());
                        break;
                    }
                    Err(error) => {
                        if let Some(line) = slot_lock.last_mut() {
                            *line = format!("{file}: FAILED - {error}");
                        }
                    }
                }
            }
            done.store(true, Ordering::Relaxed);
        });
        self.download_progress = slot
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
    }

    /// Ask the running model download to stop. The partial `.part` file is
    /// kept, so starting the same download again resumes it.
    pub fn cancel_download(&mut self) {
        if self.download_active {
            self.download_cancel.store(true, Ordering::Relaxed);
            self.log("Canceling download...");
        }
    }
}

/// Shared slot the download worker writes progress lines into; the UI
/// copies it every frame.
static DOWNLOAD_PROGRESS: std::sync::OnceLock<Arc<Mutex<Vec<String>>>> = std::sync::OnceLock::new();

pub(super) fn download_progress_slot() -> Arc<Mutex<Vec<String>>> {
    DOWNLOAD_PROGRESS
        .get_or_init(|| Arc::new(Mutex::new(Vec::new())))
        .clone()
}

/// Completion flags for each download run.
static DOWNLOAD_DONE: std::sync::OnceLock<Mutex<Vec<Arc<AtomicBool>>>> = std::sync::OnceLock::new();

pub(super) fn download_done_flags() -> &'static Mutex<Vec<Arc<AtomicBool>>> {
    DOWNLOAD_DONE.get_or_init(|| Mutex::new(Vec::new()))
}

/// A fetched Hub file list: (repo id, file names).
type RepoFiles = (String, Vec<String>);

/// Channel delivering Hub file lists fetched on worker threads.
static REPO_FILES_CHANNEL: std::sync::OnceLock<mpsc::SyncSender<RepoFiles>> =
    std::sync::OnceLock::new();

static REPO_FILES_RECEIVER: std::sync::OnceLock<Mutex<mpsc::Receiver<RepoFiles>>> =
    std::sync::OnceLock::new();

fn repo_files_sender() -> mpsc::SyncSender<(String, Vec<String>)> {
    REPO_FILES_CHANNEL
        .get_or_init(|| {
            let (sender, receiver) = mpsc::sync_channel(8);
            REPO_FILES_RECEIVER
                .set(Mutex::new(receiver))
                .expect("repo files receiver set once");
            sender
        })
        .clone()
}

fn take_repo_files() -> Vec<(String, Vec<String>)> {
    // Ensure the sender side exists (it installs the receiver).
    let _ = repo_files_sender();
    let mut taken = Vec::new();
    if let Some(receiver) = REPO_FILES_RECEIVER.get() {
        let receiver = receiver
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while let Ok(item) = receiver.try_recv() {
            taken.push(item);
        }
    }
    taken
}
