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
///
/// Preferably a `logs` folder in the project folder (or next to the executable) (easy to find and to
/// send along with a bug report); if that cannot be created or written
/// (e.g. installed under Program Files) the per-user config folder is used.
pub fn log_dir() -> PathBuf {
    #[cfg(not(test))]
    if let Some(dir) = std::env::current_exe().ok().and_then(|exe| {
        let exe_dir = exe.parent()?;
        // Running from a source checkout (target/release/tag-gui.exe):
        // use the project folder's `logs`, the obvious place to look.
        let root = exe_dir
            .ancestors()
            .find(|dir| dir.join("Cargo.toml").is_file() && dir.join("crates").is_dir());
        Some(root.unwrap_or(exe_dir).join("logs"))
    }) {
        if std::fs::create_dir_all(&dir).is_ok() {
            let probe = dir.join(".write-test");
            if std::fs::write(&probe, b"").is_ok() {
                let _ = std::fs::remove_file(&probe);
                return dir;
            }
        }
    }
    config_log_dir()
}

fn config_log_dir() -> PathBuf {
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

/// Marker file: present while the app is running, removed on a clean
/// exit. Finding it at startup means the previous run died abruptly
/// (native crash, killed process) without being able to say why.
#[cfg(not(test))]
fn running_marker() -> PathBuf {
    log_dir().join("running.lock")
}

/// Record that a session started. Returns `true` if the previous one did
/// not exit cleanly.
#[cfg(not(test))]
pub fn mark_session_start() -> bool {
    let marker = running_marker();
    let crashed = marker.exists();
    let _ = std::fs::write(&marker, std::process::id().to_string());
    crashed
}

/// Record a clean shutdown.
#[cfg(not(test))]
pub fn mark_clean_exit() {
    let _ = std::fs::remove_file(running_marker());
}

/// Install the global subscriber and panic hook.
///
/// File writes are synchronous (no background thread): a native crash
/// kills the process instantly, and a buffered writer would lose exactly
/// the last lines that explain it.
#[cfg(not(test))]
pub fn init() {
    use tracing_subscriber::layer::SubscriberExt;
    use tracing_subscriber::util::SubscriberInitExt;
    use tracing_subscriber::{fmt, EnvFilter};

    let filter = EnvFilter::try_from_env("TAGGUI_LOG")
        .or_else(|_| EnvFilter::try_from_default_env())
        .unwrap_or_else(|_| {
            EnvFilter::new(
                "info,ort=warn,wgpu=warn,naga=warn,winit=warn,eframe=warn,egui=warn,\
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
    let file_layer = match appender {
        Ok(appender) => Some(fmt::layer().with_ansi(false).with_writer(appender)),
        Err(error) => {
            eprintln!("could not open the log file in {}: {error}", dir.display());
            None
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
}

#[cfg(test)]
mod tests {
    #[test]
    fn log_dir_is_under_the_app_config_folder() {
        let dir = super::config_log_dir();
        assert!(dir.ends_with("taggui-rs/logs"), "{}", dir.display());
    }
}
