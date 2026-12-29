//! Launch and supervise a local `vllm serve` process from the
//! Auto-Captioner panel. vLLM itself is not bundled: it must be installed
//! (Linux, WSL2 or Docker - e.g. launcher `wsl vllm`). Once the server
//! answers on `/v1/models`, the Remote API fields are filled in.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use tg_caption::client::EndpointConfig;
use tg_core::vllm::ServerKind;

use crate::app::TagGuiApp;

const LOG_LINES: usize = 300;

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum Status {
    #[default]
    Stopped,
    Starting,
    Ready,
    Failed(String),
}

#[derive(Default)]
pub struct VllmServer {
    child: Option<Child>,
    pub status: Status,
    log: Arc<Mutex<VecDeque<String>>>,
    ready_rx: Option<Receiver<()>>,
    probe_cancel: Arc<AtomicBool>,
    /// Ends the server inside WSL (see `VllmSettings::wsl_stop_command`).
    wsl_stop: Option<(String, Vec<String>)>,
}

impl VllmServer {
    pub fn is_running(&self) -> bool {
        self.child.is_some()
    }

    /// Kill the process (if any) and stop probing.
    pub fn stop(&mut self) {
        self.probe_cancel.store(true, Ordering::Relaxed);
        self.ready_rx = None;
        // Also after a launcher that exited by itself: the Linux side may live on.
        if let Some((program, args)) = self.wsl_stop.take() {
            let stopped = Command::new(program)
                .args(args)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
            if let Err(error) = stopped {
                tracing::warn!(%error, "could not stop the server inside WSL");
            }
        }
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        if !matches!(self.status, Status::Failed(_)) {
            self.status = Status::Stopped;
        }
    }

    fn push_log(&self, line: impl Into<String>) {
        push_line(&self.log, line.into());
    }
}

impl Drop for VllmServer {
    fn drop(&mut self) {
        self.stop();
    }
}

fn push_line(log: &Arc<Mutex<VecDeque<String>>>, line: String) {
    let mut log = log.lock().unwrap_or_else(|p| p.into_inner());
    if log.len() >= LOG_LINES {
        log.pop_front();
    }
    log.push_back(line);
}

pub(crate) fn pipe_to_log<R: std::io::Read + Send + 'static>(
    reader: R,
    log: Arc<Mutex<VecDeque<String>>>,
) {
    thread::spawn(move || {
        for line in BufReader::new(reader).lines().map_while(Result::ok) {
            push_line(&log, line);
        }
    });
}

pub fn start(app: &mut TagGuiApp) {
    if app.vllm.is_running() {
        return;
    }
    let settings = app.settings.vllm.clone();
    let (program, args) = match settings.build_command() {
        Ok(command) => command,
        Err(message) => {
            app.vllm.status = Status::Failed(message);
            return;
        }
    };
    app.vllm
        .log
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clear();
    app.vllm.push_log(format!("$ {program} {}", args.join(" ")));
    let mut command = Command::new(&program);
    command
        .args(&args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    tracing::info!(%program, ?args, kind = settings.kind.short(), "starting server");
    match command.spawn() {
        Ok(mut child) => {
            if let Some(out) = child.stdout.take() {
                pipe_to_log(out, app.vllm.log.clone());
            }
            if let Some(err) = child.stderr.take() {
                pipe_to_log(err, app.vllm.log.clone());
            }
            app.vllm.child = Some(child);
            app.vllm.wsl_stop = settings.wsl_stop_command();
            app.vllm.status = Status::Starting;
            // Probe /v1/models until the server answers.
            let cancel = Arc::new(AtomicBool::new(false));
            app.vllm.probe_cancel = cancel.clone();
            let (sender, receiver) = mpsc::channel();
            app.vllm.ready_rx = Some(receiver);
            let config = EndpointConfig {
                base_url: settings.base_url(),
                api_key: Some(settings.api_key.clone()),
                model_name: None,
            };
            thread::spawn(move || {
                while !cancel.load(Ordering::Relaxed) {
                    if config.resolve_model_name().is_ok() {
                        let _ = sender.send(());
                        return;
                    }
                    thread::sleep(Duration::from_secs(2));
                }
            });
        }
        Err(error) => {
            tracing::error!(%program, %error, "could not start the server");
            let hint = match settings.kind {
                tg_core::vllm::ServerKind::Vllm => "Is vLLM installed (Linux/WSL2/Docker)?",
                tg_core::vllm::ServerKind::Llama => {
                    "Is llama.cpp installed (download llama-server from the llama.cpp \
                     releases and put it on PATH, or enter its full path as the launcher)?"
                }
            };
            app.vllm.status =
                Status::Failed(format!("Could not start `{program}`: {error}. {hint}"));
        }
    }
}

/// Per-frame supervision: detect exit and readiness.
pub fn poll(app: &mut TagGuiApp) {
    if let Some(child) = app.vllm.child.as_mut() {
        if let Ok(Some(status)) = child.try_wait() {
            app.vllm.child = None;
            app.vllm.probe_cancel.store(true, Ordering::Relaxed);
            app.vllm.ready_rx = None;
            app.vllm.status = Status::Failed(format!(
                "{} exited ({status}). See the log.",
                app.settings.vllm.kind.short()
            ));
        }
    }
    let ready = app
        .vllm
        .ready_rx
        .as_ref()
        .is_some_and(|rx| rx.try_recv().is_ok());
    if ready {
        app.vllm.ready_rx = None;
        app.vllm.status = Status::Ready;
        let settings = app.settings.vllm.clone();
        app.api_base_url = settings.base_url();
        app.api_key = settings.api_key.clone();
        app.api_model_name = if settings.served_model_name.trim().is_empty() {
            String::new() // auto-detect from /models
        } else {
            settings.served_model_name.trim().to_owned()
        };
        app.log(format!(
            "{} is ready; Remote API settings filled in.",
            settings.kind.short()
        ));
    }
}

/// UI: collapsible launcher under the Remote API settings.
pub fn panel(ui: &mut egui::Ui, app: &mut TagGuiApp) {
    egui::CollapsingHeader::new("Launch local server (vLLM / llama-server)")
        .default_open(false)
        .show(ui, |ui| {
            let running = app.vllm.is_running();
            let local_model = app.local_model_path.clone();
            let local_mmproj = app.local_mmproj_path.clone();
            ui.add_enabled_ui(!running, |ui| {
                let v = &mut app.settings.vllm;
                ui.horizontal(|ui| {
                    ui.label("Server");
                    egui::ComboBox::from_id_salt("server_kind")
                        .selected_text(v.kind.label())
                        .show_ui(ui, |ui| {
                            for kind in [ServerKind::Vllm, ServerKind::Llama] {
                                ui.selectable_value(&mut v.kind, kind, kind.label());
                            }
                        });
                });
                if v.kind == ServerKind::Llama {
                    llama_settings(ui, v, &local_model, &local_mmproj);
                } else {
                    vllm_settings(ui, v);
                }
            });
            ui.horizontal(|ui| {
                if running {
                    if ui.button("Stop server").clicked() {
                        app.vllm.stop();
                    }
                } else if ui.button("Start server").clicked() {
                    start(app);
                }
                match &app.vllm.status {
                    Status::Stopped => ui.label("Stopped"),
                    Status::Starting => {
                        ui.spinner();
                        ui.label("Starting (loading the model can take minutes)...")
                    }
                    Status::Ready => {
                        ui.colored_label(egui::Color32::from_rgb(60, 170, 90), "Ready")
                    }
                    Status::Failed(message) => {
                        ui.colored_label(egui::Color32::from_rgb(220, 80, 60), message)
                    }
                };
            });
            ui.small(match app.settings.vllm.kind {
                ServerKind::Vllm => {
                    "vLLM is not bundled: install it (Linux, WSL2 or Docker) or use a \
                     launcher such as `wsl vllm`. When the server is ready the Remote API \
                     URL, key and model are filled in."
                }
                ServerKind::Llama => {
                    "llama-server is not bundled: get it from the llama.cpp releases \
                     (mainline b12611+ for Inkling 2 with the ggml-org files; Unsloth's \
                     own build for the unsloth/ files). \
                     A Hugging Face model is downloaded by llama-server on first start. \
                     When it is ready the Remote API URL, key and model are filled in."
                }
            });
            let lines: Vec<String> = app
                .vllm
                .log
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .iter()
                .cloned()
                .collect();
            if !lines.is_empty() {
                egui::ScrollArea::vertical()
                    .id_salt("vllm_log")
                    .max_height(140.0)
                    .stick_to_bottom(true)
                    .show(ui, |ui| {
                        for line in &lines {
                            ui.add(
                                egui::Label::new(egui::RichText::new(line).monospace().small())
                                    .wrap(),
                            );
                        }
                    });
            }
        });
}

/// vLLM launcher fields.
fn vllm_settings(ui: &mut egui::Ui, v: &mut tg_core::vllm::VllmSettings) {
    egui::Grid::new("vllm_settings")
        .num_columns(2)
        .show(ui, |ui| {
            ui.label("Launcher");
            ui.add(egui::TextEdit::singleline(&mut v.command).hint_text("vllm  (or: wsl vllm)"));
            ui.end_row();
            ui.label("Model");
            ui.add(
                egui::TextEdit::singleline(&mut v.model)
                    .hint_text("Qwen/Qwen3-VL-8B-Instruct or a path"),
            );
            ui.end_row();
            ui.label("Port");
            ui.add(egui::DragValue::new(&mut v.port).range(1..=65535));
            ui.end_row();
            ui.label("GPU memory use");
            ui.add(
                egui::DragValue::new(&mut v.gpu_memory_utilization)
                    .range(0.1..=1.0)
                    .speed(0.01),
            );
            ui.end_row();
            ui.label("Max model length (0 = auto)");
            ui.add(egui::DragValue::new(&mut v.max_model_len).range(0..=1_000_000));
            ui.end_row();
            ui.label("Tensor parallel size");
            ui.add(egui::DragValue::new(&mut v.tensor_parallel_size).range(1..=16));
            ui.end_row();
            ui.label("Served model name");
            ui.text_edit_singleline(&mut v.served_model_name);
            ui.end_row();
            ui.label("API key (optional)");
            ui.add(egui::TextEdit::singleline(&mut v.api_key).password(true));
            ui.end_row();
            ui.label("Extra arguments");
            ui.add(
                egui::TextEdit::singleline(&mut v.extra_args)
                    .hint_text("--dtype bfloat16 --enforce-eager"),
            );
            ui.end_row();
        });
}

/// llama-server launcher fields.
fn llama_settings(
    ui: &mut egui::Ui,
    v: &mut tg_core::vllm::VllmSettings,
    local_model: &str,
    local_mmproj: &str,
) {
    egui::Grid::new("llama_settings")
        .num_columns(2)
        .show(ui, |ui| {
            ui.label("Launcher");
            ui.add(
                egui::TextEdit::singleline(&mut v.llama_command)
                    .hint_text("llama-server  (or: wsl llama-server, or a full path)"),
            );
            ui.end_row();
            ui.label("Model");
            ui.add(
                egui::TextEdit::singleline(&mut v.llama_model)
                    .hint_text("ggml-org/Inkling-2-Mini-GGUF:IQ4_NL or a .gguf path"),
            );
            ui.end_row();
            ui.label("mmproj (.gguf path)");
            ui.add(
                egui::TextEdit::singleline(&mut v.llama_mmproj)
                    .hint_text("only with a .gguf path model"),
            );
            ui.end_row();
            ui.label("Port");
            ui.add(egui::DragValue::new(&mut v.port).range(1..=65535));
            ui.end_row();
            ui.label("GPU layers");
            ui.add(egui::DragValue::new(&mut v.llama_gpu_layers).range(0..=999));
            ui.end_row();
            ui.label("Context size (0 = model default)");
            ui.add(egui::DragValue::new(&mut v.llama_ctx).range(0..=1_048_576));
            ui.end_row();
            ui.label("Served model name");
            ui.text_edit_singleline(&mut v.served_model_name);
            ui.end_row();
            ui.label("API key (optional)");
            ui.add(egui::TextEdit::singleline(&mut v.api_key).password(true));
            ui.end_row();
            ui.label("Extra arguments");
            ui.add(egui::TextEdit::singleline(&mut v.extra_args).hint_text("--jinja -fa on"));
            ui.end_row();
        });
    ui.horizontal_wrapped(|ui| {
        if ui
            .add_enabled(
                !local_model.trim().is_empty(),
                egui::Button::new("Use the selected local model"),
            )
            .on_hover_text("Fill Model and mmproj from the Local GGUF panel")
            .clicked()
        {
            v.llama_model = local_model.to_owned();
            v.llama_mmproj = local_mmproj.to_owned();
        }
        if ui
            .button("Inkling 2 Mini")
            .on_hover_text(
                "ggml-org/Inkling-2-Mini-GGUF:IQ4_NL - needs a mainline llama-server \
                 build b12611 or newer",
            )
            .clicked()
        {
            v.llama_model = "ggml-org/Inkling-2-Mini-GGUF:IQ4_NL".to_owned();
            v.llama_mmproj.clear();
        }
        if ui
            .button("Inkling 2 Mini (Unsloth)")
            .on_hover_text(
                "unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M - Unsloth's files use their own \
                 layout and need Unsloth's llama-server build (from Unsloth Studio / \
                 Desktop or their llama.cpp prebuilts): set Launcher to its path",
            )
            .clicked()
        {
            v.llama_model = "unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M".to_owned();
            v.llama_mmproj.clear();
        }
        if ui
            .button("Gemma 4 12B")
            .on_hover_text("ggml-org/gemma-4-12B-it-GGUF:Q4_0 (downloaded by llama-server)")
            .clicked()
        {
            v.llama_model = "ggml-org/gemma-4-12B-it-GGUF:Q4_0".to_owned();
            v.llama_mmproj.clear();
        }
        if ui
            .button("Qwen3.8 27B")
            .on_hover_text("ggml-org/Qwen3.8-27B-GGUF:Q4_K_M (downloaded by llama-server)")
            .clicked()
        {
            v.llama_model = "ggml-org/Qwen3.8-27B-GGUF:Q4_K_M".to_owned();
            v.llama_mmproj.clear();
        }
    });
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use tg_core::settings::Settings;

    fn app_with_command(command: &str, model: &str) -> TagGuiApp {
        let mut app = TagGuiApp::new(Settings::default());
        app.settings.vllm.command = command.into();
        app.settings.vllm.model = model.into();
        app
    }

    #[test]
    fn missing_binary_and_model_report_failure() {
        let mut app = app_with_command("definitely-not-a-real-binary-xyz", "m");
        start(&mut app);
        assert!(matches!(app.vllm.status, Status::Failed(_)));
        assert!(!app.vllm.is_running());

        let mut app = app_with_command("vllm", "");
        start(&mut app);
        assert!(matches!(app.vllm.status, Status::Failed(_)));
    }

    #[test]
    fn llama_kind_reports_a_llama_specific_failure() {
        let mut app = TagGuiApp::new(Settings::default());
        app.settings.vllm.kind = ServerKind::Llama;
        app.settings.vllm.llama_command = "definitely-not-a-real-binary-xyz".into();
        app.settings.vllm.llama_model = "ggml-org/Inkling-2-Mini-GGUF:IQ4_NL".into();
        start(&mut app);
        match &app.vllm.status {
            Status::Failed(message) => assert!(message.contains("llama.cpp"), "{message}"),
            other => panic!("expected failure, got {other:?}"),
        }
        let log = app.vllm.log.lock().unwrap();
        assert!(
            log[0].contains("-hf ggml-org/Inkling-2-Mini-GGUF:IQ4_NL"),
            "{:?}",
            log[0]
        );
    }

    #[test]
    fn early_exit_is_detected_and_logged() {
        // `sh serve m ...` exits immediately (no such script).
        let mut app = app_with_command("sh", "m");
        start(&mut app);
        assert_eq!(app.vllm.status, Status::Starting);
        for _ in 0..100 {
            poll(&mut app);
            if matches!(app.vllm.status, Status::Failed(_)) {
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(matches!(app.vllm.status, Status::Failed(_)));
        assert!(!app.vllm.is_running());
        std::thread::sleep(Duration::from_millis(100));
        let log = app.vllm.log.lock().unwrap();
        assert!(log[0].starts_with("$ sh serve m"));
        assert!(log.len() > 1, "stderr of the failed launch is captured");
    }

    #[test]
    fn stop_kills_a_running_process() {
        // `sleep serve ...` fails fast too; use `sh -c` via the launcher
        // so the process stays alive: `sh -c 'sleep 30' serve m ...`.
        let mut app = app_with_command("sh -c 'sleep 30'", "m");
        start(&mut app);
        assert!(app.vllm.is_running());
        app.vllm.stop();
        assert!(!app.vllm.is_running());
        assert_eq!(app.vllm.status, Status::Stopped);
    }

    #[test]
    fn becomes_ready_and_fills_remote_settings() {
        if Command::new("python3").arg("--version").output().is_err() {
            return; // no python to fake a server with
        }
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        // A fake vLLM: serves /v1/models on --port.
        let script = "import sys,http.server,json\n\
            port=int(sys.argv[sys.argv.index('--port')+1])\n\
            class H(http.server.BaseHTTPRequestHandler):\n\
            \x20   def do_GET(self):\n\
            \x20       b=json.dumps({'data':[{'id':'fake'}]}).encode()\n\
            \x20       self.send_response(200);self.send_header('Content-Type','application/json')\n\
            \x20       self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)\n\
            \x20   def log_message(self,*a): pass\n\
            http.server.HTTPServer(('127.0.0.1',port),H).serve_forever()\n";
        let mut app = app_with_command("python3 -c", "m");
        // The script is the `-c` argument: embed it in the launcher with quoting.
        app.settings.vllm.command = format!("python3 -c \"{script}\"");
        app.settings.vllm.port = port;
        app.settings.vllm.api_key = "secret".into();
        start(&mut app);
        assert_eq!(app.vllm.status, Status::Starting);
        for _ in 0..200 {
            poll(&mut app);
            if app.vllm.status == Status::Ready {
                break;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        assert_eq!(app.vllm.status, Status::Ready);
        assert_eq!(app.api_base_url, format!("http://127.0.0.1:{port}/v1"));
        assert_eq!(app.api_key, "secret");
        app.vllm.stop();
    }
}
