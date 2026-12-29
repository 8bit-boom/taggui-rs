//! Power control for long caption runs: keep the PC awake while a run is
//! busy, and turn the PC off when a run finishes. Windows only; on other
//! systems the keep-awake call does nothing and the shutdown is refused.

use std::sync::atomic::{AtomicBool, Ordering};

/// Seconds `shutdown /s` waits before the PC turns off, so the user can
/// cancel with `shutdown /a`.
pub const SHUTDOWN_DELAY_SECONDS: u32 = 60;

/// Last state sent to the OS, so the call is only made when it changes.
static KEEP_AWAKE: AtomicBool = AtomicBool::new(false);

#[cfg(windows)]
mod sys {
    pub const ES_CONTINUOUS: u32 = 0x8000_0000;
    pub const ES_SYSTEM_REQUIRED: u32 = 0x0000_0001;

    extern "system" {
        pub fn SetThreadExecutionState(flags: u32) -> u32;
    }
}

/// Keep the system from sleeping while `keep` is true. Call it from the UI
/// thread every frame: the request applies to the calling thread, and it
/// is only sent when the state changes.
pub fn set_keep_awake(keep: bool) {
    let previous = KEEP_AWAKE.swap(keep, Ordering::Relaxed);
    #[cfg(windows)]
    if previous != keep {
        let flags = if keep {
            sys::ES_CONTINUOUS | sys::ES_SYSTEM_REQUIRED
        } else {
            sys::ES_CONTINUOUS
        };
        // SAFETY: a plain flag call with no pointers; it has no memory
        // safety requirements.
        unsafe {
            sys::SetThreadExecutionState(flags);
        }
    }
    #[cfg(not(windows))]
    let _ = previous;
}

/// Start a shutdown of this PC in [`SHUTDOWN_DELAY_SECONDS`]. Returns an
/// error message when it could not be started.
pub fn shutdown_after_delay() -> Result<(), String> {
    #[cfg(windows)]
    {
        let delay = SHUTDOWN_DELAY_SECONDS.to_string();
        let status = std::process::Command::new("shutdown")
            .args(["/s", "/t", &delay])
            .status()
            .map_err(|error| format!("could not run shutdown: {error}"))?;
        if status.success() {
            Ok(())
        } else {
            Err(format!("shutdown exited with {status}"))
        }
    }
    #[cfg(not(windows))]
    {
        Err("turning the PC off after a run only works on Windows".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shutdown_is_refused_off_windows() {
        #[cfg(not(windows))]
        assert!(shutdown_after_delay().is_err());
    }

    #[test]
    fn keep_awake_tracks_requested_state() {
        set_keep_awake(true);
        assert!(KEEP_AWAKE.load(Ordering::Relaxed));
        set_keep_awake(false);
        assert!(!KEEP_AWAKE.load(Ordering::Relaxed));
    }
}
