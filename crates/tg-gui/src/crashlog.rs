//! Native crash reporting. Rust's panic hook never runs for a crash inside
//! C/C++ code (llama.cpp, CUDA, ONNX Runtime): an access violation, an
//! `abort()` from a failed GGML assertion, or an uncaught C++ exception
//! just ends the process. These handlers append a line to `crash.log`
//! (and the normal log) saying what happened - on Windows including the
//! exception code and the DLL it occurred in - before the process dies.
//!
//! `TAGGUI_TEST_CRASH=segv|abort` triggers a deliberate crash at startup
//! to verify the reporting works on a given machine.

use std::io::Write;

fn crash_log_path() -> std::path::PathBuf {
    crate::logging::log_dir().join("crash.log")
}

/// Append one line to `crash.log` and the regular log.
fn record(message: &str) {
    if let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(crash_log_path())
    {
        let _ = writeln!(file, "{message}");
        let _ = file.flush();
    }
    tracing::error!("{message}");
}

#[cfg(windows)]
const SIGNALS: &[(i32, &str)] = &[
    (4, "SIGILL (illegal instruction)"),
    (8, "SIGFPE (arithmetic error)"),
    (11, "SIGSEGV (invalid memory access)"),
    (
        22,
        "SIGABRT (abort() - a native assertion or std::terminate; the lines \
          just above in the log are usually the reason)",
    ),
];
#[cfg(not(windows))]
const SIGNALS: &[(i32, &str)] = &[
    (4, "SIGILL (illegal instruction)"),
    (
        6,
        "SIGABRT (abort() - a native assertion or std::terminate; the lines \
         just above in the log are usually the reason)",
    ),
    (7, "SIGBUS (bus error)"),
    (8, "SIGFPE (arithmetic error)"),
    (11, "SIGSEGV (invalid memory access)"),
];

extern "C" {
    fn signal(signum: i32, handler: usize) -> usize;
    fn raise(signum: i32) -> i32;
}

extern "C" fn on_signal(signum: i32) {
    let name = SIGNALS
        .iter()
        .find(|(number, _)| *number == signum)
        .map(|(_, name)| *name)
        .unwrap_or("unknown signal");
    record(&format!(
        "NATIVE CRASH: signal {signum} {name} (thread {:?})",
        std::thread::current().name().unwrap_or("unnamed")
    ));
    // Restore the default action and re-raise so the OS still sees the crash.
    unsafe {
        signal(signum, 0);
        raise(signum);
    }
}

/// Install the handlers (idempotent) and run the optional crash self-test.
pub fn install() {
    unsafe {
        for (number, _) in SIGNALS {
            signal(*number, on_signal as *const () as usize);
        }
    }
    #[cfg(windows)]
    windows::install();

    match std::env::var("TAGGUI_TEST_CRASH").as_deref() {
        Ok("segv") => {
            tracing::warn!("TAGGUI_TEST_CRASH=segv: crashing on purpose");
            unsafe { std::ptr::null_mut::<u8>().write_volatile(1) };
        }
        Ok("abort") => {
            tracing::warn!("TAGGUI_TEST_CRASH=abort: aborting on purpose");
            std::process::abort();
        }
        _ => {}
    }
}

#[cfg(windows)]
mod windows {
    //! Structured-exception filter: access violations, illegal
    //! instructions, uncaught C++ exceptions (CUDA out-of-memory surfaces
    //! as one) - with the module (DLL) that crashed.

    use std::ffi::c_void;

    #[repr(C)]
    struct ExceptionRecord {
        code: u32,
        flags: u32,
        record: *mut ExceptionRecord,
        address: *mut c_void,
        number_parameters: u32,
        information: [usize; 15],
    }

    #[repr(C)]
    struct ExceptionPointers {
        exception_record: *mut ExceptionRecord,
        context_record: *mut c_void,
    }

    type Filter = unsafe extern "system" fn(*const ExceptionPointers) -> i32;

    #[link(name = "kernel32")]
    extern "system" {
        fn SetUnhandledExceptionFilter(filter: Option<Filter>) -> Option<Filter>;
        fn GetModuleHandleExW(flags: u32, address: *const c_void, module: *mut *mut c_void) -> i32;
        fn GetModuleFileNameW(module: *mut c_void, buffer: *mut u16, size: u32) -> u32;
    }

    const FROM_ADDRESS: u32 = 0x4;
    const UNCHANGED_REFCOUNT: u32 = 0x2;
    const CONTINUE_SEARCH: i32 = 0;

    fn describe(code: u32) -> &'static str {
        match code {
            0xC000_0005 => "access violation",
            0xC000_001D => "illegal instruction",
            0xC000_0094 => "integer divide by zero",
            0xC000_00FD => "stack overflow",
            0xC000_0409 => "fast-fail / stack buffer overrun (often abort)",
            0xE06D_7363 => "uncaught C++ exception (e.g. out of memory)",
            0xC000_0374 => "heap corruption",
            _ => "exception",
        }
    }

    unsafe extern "system" fn filter(info: *const ExceptionPointers) -> i32 {
        if info.is_null() || (*info).exception_record.is_null() {
            return CONTINUE_SEARCH;
        }
        let record = &*(*info).exception_record;
        let mut module = std::ptr::null_mut();
        let mut path = String::from("unknown module");
        if GetModuleHandleExW(
            FROM_ADDRESS | UNCHANGED_REFCOUNT,
            record.address,
            &mut module,
        ) != 0
        {
            let mut buffer = [0u16; 520];
            let length = GetModuleFileNameW(module, buffer.as_mut_ptr(), buffer.len() as u32);
            if length > 0 {
                path = String::from_utf16_lossy(&buffer[..length as usize]);
            }
        }
        super::record(&format!(
            "NATIVE CRASH: exception 0x{:08X} ({}) at {:p} in {} (thread {:?})",
            record.code,
            describe(record.code),
            record.address,
            path,
            std::thread::current().name().unwrap_or("unnamed")
        ));
        CONTINUE_SEARCH
    }

    pub fn install() {
        unsafe {
            SetUnhandledExceptionFilter(Some(filter));
        }
    }
}

/// Crash supervisor. Some crashes (stack overflow, `__fastfail`, a killed
/// process, a driver taking the whole process down) bypass every in-process
/// handler, so the app relaunches itself as a child and, if the child dies
/// abnormally, the parent writes the exit status plus the tail of the newest
/// log into `crash.log`. Returns `Some(exit_code)` when this process was the
/// supervisor and has finished; `None` when it should run the app itself.
pub fn supervise() -> Option<i32> {
    if std::env::var_os("TAGGUI_SUPERVISED").is_some()
        || std::env::var_os("TAGGUI_NO_SUPERVISOR").is_some()
    {
        return None;
    }
    let exe = std::env::current_exe().ok()?;
    let mut child = match std::process::Command::new(exe)
        .args(std::env::args_os().skip(1))
        .env("TAGGUI_SUPERVISED", "1")
        .spawn()
    {
        Ok(child) => child,
        Err(_) => return None, // cannot relaunch: just run in-process
    };
    let status = child.wait().ok()?;
    if status.success() {
        return Some(0);
    }
    let description = describe_exit(&status);
    let dir = crate::logging::log_dir();
    let _ = std::fs::create_dir_all(&dir);
    let tail = newest_log_tail(&dir, 40);
    let report = format!(
        "[{}] taggui-rs exited abnormally: {description}\n\
         --- last log lines ---\n{tail}\n\n",
        chrono_like_now()
    );
    if let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join("crash.log"))
    {
        let _ = file.write_all(report.as_bytes());
    }
    eprintln!(
        "{report}Crash details saved to {}",
        dir.join("crash.log").display()
    );
    Some(status.code().unwrap_or(1))
}

fn describe_exit(status: &std::process::ExitStatus) -> String {
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(signal) = status.signal() {
            return format!("killed by signal {signal}");
        }
    }
    match status.code() {
        Some(code) => {
            let hint = match code as u32 {
                0xC000_0005 => {
                    " (access violation - invalid memory access, often a GPU/driver/library crash)"
                }
                0xC000_00FD => " (stack overflow)",
                0xC000_0409 => " (fast-fail / abort)",
                0xC000_0374 => " (heap corruption)",
                0xE06D_7363 => " (uncaught C++ exception)",
                0xC000_013A => " (terminated with Ctrl+C)",
                0xC000_0142 | 0xC000_0135 => " (a required DLL is missing or failed to load)",
                1 => " (the app reported an error and exited)",
                _ => "",
            };
            format!("exit code {code} (0x{:08X}){hint}", code as u32)
        }
        None => "terminated without an exit code".to_string(),
    }
}

fn newest_log_tail(dir: &std::path::Path, lines: usize) -> String {
    let newest = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|entry| {
            let name = entry.file_name().to_string_lossy().into_owned();
            name.starts_with("taggui.") && name.ends_with(".log")
        })
        .max_by_key(|entry| entry.metadata().and_then(|m| m.modified()).ok());
    let Some(entry) = newest else {
        return "(no log file found)".into();
    };
    let text = std::fs::read(entry.path())
        .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
        .unwrap_or_default();
    let all: Vec<&str> = text.lines().collect();
    all[all.len().saturating_sub(lines)..].join("\n")
}

fn chrono_like_now() -> String {
    let seconds = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format!("unix {seconds}")
}
