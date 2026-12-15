//! Application logging: structured `tracing` events written to a daily
//! rolling file (`<config>/taggui-rs/logs/taggui.<date>.log`, last 7 days
//! kept) and to stderr. Panics (including those on worker threads) are
//! logged with a backtrace before the default hook runs.
//!
//! Verbosity: set `TAGGUI_LOG` (or `RUST_LOG`) using the usual filter
//! syntax, e.g. `TAGGUI_LOG=debug` or `TAGGUI_LOG=info,tg_caption=trace`.
//! The default is `info` with the chatty GUI/network crates at `warn`.

use std::path::PathBuf;

/// Where the log files live.
pub fn log_dir() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("taggui-rs")
        .join("logs")
}

/// Open the log folder in the system file manager (best effort).
pub fn open_log_dir() {
    let dir = log_dir();
    let _ = std::fs::create_dir_all(&dir);
    #[cfg(target_os = "windows")]
    let program = "explorer";
    #[cfg(target_os = "macos")]
    let program = "open";
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    let program = "xdg-open";
    if let Err(error) = std::process::Command::new(program).arg(&dir).spawn() {
        tracing::warn!(%error, "could not open the log folder");
    }
}

/// Install the global subscriber and panic hook. Keep the returned guard
/// alive for the whole run: dropping it flushes the file writer.
#[cfg(not(test))]
pub fn init() -> Option<tracing_appender::non_blocking::WorkerGuard> {
    use tracing_subscriber::layer::SubscriberExt;
    use tracing_subscriber::util::SubscriberInitExt;
    use tracing_subscriber::{fmt, EnvFilter};

    let filter = EnvFilter::try_from_env("TAGGUI_LOG")
        .or_else(|_| EnvFilter::try_from_default_env())
        .unwrap_or_else(|_| {
            EnvFilter::new(
                "info,wgpu=warn,naga=warn,winit=warn,eframe=warn,egui=warn,\
                 reqwest=warn,hyper=warn,hyper_util=warn,rustls=warn",
            )
        });

    let dir = log_dir();
    let _ = std::fs::create_dir_all(&dir);
    let appender = tracing_appender::rolling::Builder::new()
        .rotation(tracing_appender::rolling::Rotation::DAILY)
        .filename_prefix("taggui")
        .filename_suffix("log")
        .max_log_files(7)
        .build(&dir);
    let (file_layer, guard) = match appender {
        Ok(appender) => {
            let (writer, guard) = tracing_appender::non_blocking(appender);
            (
                Some(fmt::layer().with_ansi(false).with_writer(writer)),
                Some(guard),
            )
        }
        Err(error) => {
            eprintln!("could not open the log file in {}: {error}", dir.display());
            (None, None)
        }
    };
    let _ = tracing_subscriber::registry()
        .with(filter)
        .with(file_layer)
        .with(fmt::layer().with_writer(std::io::stderr))
        .try_init();

    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        tracing::error!(
            panic = %info,
            backtrace = %std::backtrace::Backtrace::force_capture(),
            "panic"
        );
        default_hook(info);
    }));
    guard
}

#[cfg(test)]
mod tests {
    #[test]
    fn log_dir_is_under_the_app_config_folder() {
        let dir = super::log_dir();
        assert!(dir.ends_with("taggui-rs/logs"), "{}", dir.display());
    }
}
