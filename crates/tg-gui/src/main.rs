//! taggui-rs entry point: loads settings and starts the eframe app.

mod ai_compare;
mod app;
mod chains;
mod compare;
mod convert;
#[cfg(not(test))]
mod crashlog;
mod extras;
mod logging;
mod panels;
mod presets;
mod runner;
mod settings_dialog;
mod tag_list;
mod vllm_server;

#[cfg(not(test))]
use tg_core::settings::{default_config_path, Settings};

// `cargo test` on a binary crate builds main.rs as a test harness, which
// fails with "multiple definition of main" once unit tests live in the same
// modules; provide an empty test-mode main.
#[cfg(test)]
fn main() {}

#[cfg(not(test))]
fn main() -> Result<(), eframe::Error> {
    if let Some(code) = crashlog::supervise() {
        std::process::exit(code);
    }
    logging::init();
    crashlog::install();
    let previous_crashed = logging::mark_session_start();
    if previous_crashed {
        tracing::warn!("the previous session did not exit cleanly (crashed or was killed)");
    }
    tracing::info!(
        version = env!("CARGO_PKG_VERSION"),
        gpu_backend = tg_caption::gpu::gpu_backend(),
        log_dir = %logging::log_dir().display(),
        "taggui-rs starting"
    );
    let (settings, settings_warning) = Settings::load_or_backup(&default_config_path());
    if let Some(warning) = &settings_warning {
        tracing::warn!("{warning}");
    }
    let window_size = settings.window_size.unwrap_or([1400.0, 900.0]);
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("TagGUI-rs")
            .with_inner_size(window_size)
            .with_maximized(settings.window_maximized),
        ..Default::default()
    };
    let result = eframe::run_native(
        "taggui-rs",
        options,
        Box::new(move |_creation_context| {
            let mut app = app::TagGuiApp::new(settings);
            presets::restore_startup_form(&mut app);
            app.log(format!(
                "Log files are in: {}  (toolbar > Open logs)",
                logging::log_dir().display()
            ));
            if let Some(warning) = settings_warning {
                app.log(warning);
            }
            if previous_crashed {
                app.log(format!(
                    "The previous session ended unexpectedly. Details (if any) are in {} - \
                     look at the newest taggui.*.log and crash.log.",
                    logging::log_dir().display()
                ));
            }
            // `tag-gui <folder>` opens that folder straight away.
            if let Some(folder) = std::env::args_os()
                .skip(1)
                .map(std::path::PathBuf::from)
                .find(|path| path.is_dir())
            {
                app.open_folder(folder);
            } else if app.settings.reopen_last_folder {
                // No folder given: pick up where the last session left off.
                if let Some(last) = app
                    .settings
                    .recent_folders
                    .first()
                    .map(std::path::PathBuf::from)
                    .filter(|path| path.is_dir())
                {
                    app.open_folder(last);
                }
            }
            Ok(Box::new(app))
        }),
    );
    match &result {
        Ok(()) => {
            logging::mark_clean_exit();
            tracing::info!("taggui-rs exited normally");
        }
        Err(error) => {
            logging::mark_clean_exit();
            tracing::error!(%error, "the window/event loop failed");
        }
    }
    result
}
