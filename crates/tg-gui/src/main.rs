//! taggui-rs entry point: loads settings and starts the eframe app.

mod ai_compare;
mod app;
mod chains;
mod compare;
mod convert;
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
    let _log_guard = logging::init();
    tracing::info!(
        version = env!("CARGO_PKG_VERSION"),
        gpu_backend = tg_caption::gpu::gpu_backend(),
        log_dir = %logging::log_dir().display(),
        "taggui-rs starting"
    );
    let settings = match Settings::load(&default_config_path()) {
        Ok(settings) => settings,
        Err(error) => {
            tracing::warn!(%error, "settings could not be loaded; using defaults");
            Settings::default()
        }
    };
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("TagGUI-rs")
            .with_inner_size([1400.0, 900.0]),
        ..Default::default()
    };
    let result = eframe::run_native(
        "taggui-rs",
        options,
        Box::new(|_creation_context| Ok(Box::new(app::TagGuiApp::new(settings)))),
    );
    match &result {
        Ok(()) => tracing::info!("taggui-rs exited normally"),
        Err(error) => tracing::error!(%error, "the window/event loop failed"),
    }
    result
}
