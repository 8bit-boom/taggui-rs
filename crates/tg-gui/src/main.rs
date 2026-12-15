//! taggui-rs entry point: loads settings and starts the eframe app.

mod ai_compare;
mod app;
mod chains;
mod compare;
mod convert;
mod extras;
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
    let settings = Settings::load(&default_config_path()).unwrap_or_default();
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("TagGUI-rs")
            .with_inner_size([1400.0, 900.0]),
        ..Default::default()
    };
    eframe::run_native(
        "taggui-rs",
        options,
        Box::new(|_creation_context| Ok(Box::new(app::TagGuiApp::new(settings)))),
    )
}
