//! taggui-rs entry point: loads settings and starts the eframe app.

use tg_core::settings::{default_config_path, Settings};
use tg_gui::{app, crashlog, layout, logging, presets};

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
    // `TAGGUI_WINDOW_SIZE=WxH` overrides the saved size (and is not saved back).
    let override_size = std::env::var("TAGGUI_WINDOW_SIZE").ok().and_then(|text| {
        match layout::parse_window_size(&text) {
            Some(size) => Some(size),
            None => {
                tracing::warn!(value = %text, "ignoring invalid TAGGUI_WINDOW_SIZE");
                None
            }
        }
    });
    let window_size = match override_size {
        Some(size) => {
            layout::set_window_size_overridden();
            let size = layout::clamp_window_size(size);
            tracing::info!(
                ?size,
                "using TAGGUI_WINDOW_SIZE override for the window size"
            );
            size
        }
        None => layout::clamp_window_size(settings.window_size.unwrap_or([1400.0, 900.0])),
    };
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("TagGUI-rs")
            .with_inner_size(window_size)
            .with_min_inner_size(layout::MIN_WINDOW_SIZE)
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
