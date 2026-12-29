//! The "vLLM (this PC)" backend: start `vllm serve` for a caption run, wait
//! until it answers, and stop it again, with no server URL to fill in. One
//! server is kept at a time, so model-chain steps that use the same model do
//! not load it again.

use std::collections::VecDeque;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;
use std::time::Duration;

use tg_caption::client::EndpointConfig;
use tg_core::vllm::VllmSettings;

use crate::vllm_server::pipe_to_log;

struct Running {
    /// Program and arguments, to tell whether the next run needs another.
    command: (String, Vec<String>),
    child: Child,
    /// Ends the server inside WSL, where killing `wsl.exe` does not.
    wsl_stop: Option<(String, Vec<String>)>,
    log: Arc<Mutex<VecDeque<String>>>,
    ready: bool,
}

static SERVER: Mutex<Option<Running>> = Mutex::new(None);

fn server() -> MutexGuard<'static, Option<Running>> {
    SERVER.lock().unwrap_or_else(|p| p.into_inner())
}

/// What to show while the server is starting; `None` otherwise.
pub fn starting_status() -> Option<String> {
    let guard = server();
    let running = guard.as_ref().filter(|running| !running.ready)?;
    let log = running.log.lock().unwrap_or_else(|p| p.into_inner());
    let last = log.back().map(String::as_str).unwrap_or("");
    Some(format!(
        "Starting vLLM: loading the model can take several minutes (longer on first download).\n{last}"
    ))
}

/// Runs using the server right now.
static IN_USE: AtomicUsize = AtomicUsize::new(0);

/// Held by a run for as long as it needs the server.
pub struct Lease(());

pub fn lease() -> Lease {
    IN_USE.fetch_add(1, Ordering::SeqCst);
    Lease(())
}

impl Drop for Lease {
    fn drop(&mut self) {
        IN_USE.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Stop the server unless a run is using it: for when another backend needs
/// the GPU, or a chain that kept the server loaded has ended.
pub fn release_idle() {
    if IN_USE.load(Ordering::SeqCst) == 0 {
        release();
    }
}

/// Stop the server, if one is running.
pub fn release() {
    let Some(mut running) = server().take() else {
        return;
    };
    tracing::info!("stopping vLLM");
    if let Some((program, args)) = &running.wsl_stop {
        run_quietly(program, args);
    }
    let _ = running.child.kill();
    let _ = running.child.wait();
}

fn run_quietly(program: &str, args: &[String]) {
    let result = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    if let Err(error) = result {
        tracing::warn!(%error, "could not stop the server inside WSL");
    }
}

/// Make sure vLLM is serving `model` and return where to send requests.
/// Blocks while the model loads; `cancel` gives up and stops the server.
pub fn ensure(
    settings: &VllmSettings,
    model: &str,
    cancel: &AtomicBool,
) -> Result<EndpointConfig, String> {
    let command = settings.managed_command(model, cfg!(windows))?;
    let mut endpoint = EndpointConfig {
        base_url: settings.base_url(),
        api_key: Some(settings.api_key.clone()),
        model_name: None,
    };
    let reuse = server().as_mut().is_some_and(|running| {
        running.ready && running.command == command && matches!(running.child.try_wait(), Ok(None))
    });
    if !reuse {
        release();
        start(settings, command, &endpoint)?;
    }
    loop {
        if cancel.load(Ordering::Relaxed) {
            release();
            return Err("Stopped while vLLM was starting.".into());
        }
        match endpoint.resolve_model_name() {
            Ok(name) => {
                if let Some(running) = server().as_mut() {
                    running.ready = true;
                }
                endpoint.model_name = Some(name);
                return Ok(endpoint);
            }
            Err(error) => {
                if let Some(message) = exit_message() {
                    release();
                    return Err(message);
                }
                tracing::debug!(%error, "vLLM is not ready yet");
            }
        }
        for _ in 0..20 {
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            thread::sleep(Duration::from_millis(100));
        }
    }
}

fn start(
    settings: &VllmSettings,
    command: (String, Vec<String>),
    endpoint: &EndpointConfig,
) -> Result<(), String> {
    let wsl_stop = settings.managed_stop_command(cfg!(windows));
    // A server left inside WSL by an earlier crash would be taken for ours.
    if let Some((program, args)) = &wsl_stop {
        run_quietly(program, args);
    }
    if endpoint.resolve_model_name().is_ok() {
        return Err(format!(
            "Something is already answering on port {}. Stop it (or the server under \
             \"Launch local server\"), or change the port under \"vLLM setup\".",
            settings.port
        ));
    }
    let (program, args) = &command;
    tracing::info!(%program, ?args, "starting vLLM");
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|error| {
            format!("Could not start `{program}`: {error}. Is WSL (or vLLM) installed?")
        })?;
    let log = Arc::new(Mutex::new(VecDeque::new()));
    if let Some(out) = child.stdout.take() {
        pipe_to_log(out, log.clone());
    }
    if let Some(err) = child.stderr.take() {
        pipe_to_log(err, log.clone());
    }
    *server() = Some(Running {
        command,
        child,
        wsl_stop,
        log,
        ready: false,
    });
    Ok(())
}

/// Why the server process ended, with the end of its log; `None` while it
/// is still running.
fn exit_message() -> Option<String> {
    let mut guard = server();
    let Some(running) = guard.as_mut() else {
        return Some("vLLM was stopped.".into());
    };
    let status = match running.child.try_wait() {
        Ok(Some(status)) => status,
        _ => return None,
    };
    // Let the reader threads drain what is left in the pipes.
    thread::sleep(Duration::from_millis(200));
    let log = running.log.lock().unwrap_or_else(|p| p.into_inner());
    let tail: Vec<&str> = log
        .iter()
        .skip(log.len().saturating_sub(8))
        .map(String::as_str)
        .collect();
    for line in log.iter() {
        tracing::info!(target: "vllm", "{line}");
    }
    Some(format!(
        "vLLM exited ({status}). Last output:\n{}",
        tail.join("\n")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fake vLLM: `/v1/models` and chat completions on `--port`.
    const FAKE: &str = "import sys,http.server,json\n\
        port=int(sys.argv[sys.argv.index('--port')+1])\n\
        class H(http.server.BaseHTTPRequestHandler):\n\
        \x20   def reply(self,d):\n\
        \x20       b=json.dumps(d).encode()\n\
        \x20       self.send_response(200);self.send_header('Content-Type','application/json')\n\
        \x20       self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)\n\
        \x20   def do_GET(self): self.reply({'data':[{'id':'fake'}]})\n\
        \x20   def do_POST(self):\n\
        \x20       self.rfile.read(int(self.headers['Content-Length']))\n\
        \x20       self.reply({'choices':[{'message':{'content':'a cat'}}]})\n\
        \x20   def log_message(self,*a): pass\n\
        http.server.HTTPServer(('127.0.0.1',port),H).serve_forever()\n";

    // One test, because there is only one server per process.
    #[test]
    fn starts_reuses_and_stops_the_server() {
        if Command::new("python3").arg("--version").output().is_err() {
            return; // no python to fake a server with
        }
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let settings = VllmSettings {
            command: format!("python3 -c \"{FAKE}\""),
            port,
            ..VllmSettings::default()
        };
        let cancel = AtomicBool::new(false);

        // A run through the normal entry point captions and then stops it.
        let dir = tempfile::tempdir().unwrap();
        let image = dir.path().join("a.png");
        image::RgbImage::new(2, 2).save(&image).unwrap();
        let caption_settings = tg_core::settings::CaptionSettings {
            backend: "vllm".into(),
            vllm_model: "org/model".into(),
            ..Default::default()
        };
        let (sender, receiver) = std::sync::mpsc::channel();
        let run = crate::runner::spawn_caption_run(
            crate::runner::RunOptions {
                settings: &caption_settings,
                prompt: None,
                tag_separator: ", ",
                targets: vec![(0, image)],
                keep_models_loaded: false,
                step_outputs: None,
                vllm: &settings,
            },
            Arc::new(AtomicBool::new(false)),
            sender,
        )
        .unwrap();
        for worker in run.workers {
            worker.join().unwrap();
        }
        let result = receiver.recv().unwrap();
        assert_eq!(result.error, None);
        assert_eq!(result.caption.as_deref(), Some("a cat"));
        assert!(server().is_none(), "stopped after the run");

        // The same model is not started twice.
        let _lease = lease(); // keeps other tests' chains from stopping it
        ensure(&settings, "org/model", &cancel).unwrap();
        let first = server().as_ref().unwrap().child.id();
        ensure(&settings, "org/model", &cancel).unwrap();
        assert_eq!(server().as_ref().unwrap().child.id(), first);
        release();

        // A launcher that dies reports why.
        let broken = VllmSettings {
            command: "sh -c 'echo out of memory >&2; exit 1'".into(),
            port,
            ..VllmSettings::default()
        };
        let error = ensure(&broken, "org/model", &cancel).unwrap_err();
        assert!(error.contains("out of memory"), "{error}");
        assert!(server().is_none());
    }
}
