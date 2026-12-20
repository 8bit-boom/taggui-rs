//! Convert Images dialog, ported from
//! `taggui/dialogs/convert_images_dialog.py`. Converts the visible images
//! to another format keeping their original stem (so sidecar `.txt`
//! captions still match), optionally deleting the originals.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc, Mutex};

use image::{DynamicImage, ImageFormat};

use crate::app::TagGuiApp;
use crate::presets::pluralize;

/// Formats offered in the combo box, mirroring Python's
/// `FORMAT_EXTENSIONS` order.
pub const FORMATS: [&str; 7] = ["PNG", "JPEG", "WEBP", "AVIF", "BMP", "TIFF", "GIF"];

/// `LOSSY_FORMATS` from the Python dialog: quality slider applies only to
/// these.
pub const LOSSY_FORMATS: [&str; 3] = ["JPEG", "WEBP", "AVIF"];

/// `FORMAT_EXTENSIONS` from the Python dialog.
pub fn format_extension(format: &str) -> &'static str {
    match format {
        "PNG" => ".png",
        "JPEG" => ".jpg",
        "WEBP" => ".webp",
        "AVIF" => ".avif",
        "BMP" => ".bmp",
        "TIFF" => ".tiff",
        _ => ".gif",
    }
}

fn is_lossy(format: &str) -> bool {
    LOSSY_FORMATS.contains(&format)
}

/// Result summary of a conversion run (the message box text).
#[derive(Default)]
pub struct ConvertSummary {
    pub converted: usize,
    pub skipped: usize,
    pub failed: usize,
    pub format: String,
}

impl ConvertSummary {
    /// The exact message the Python dialog shows in its QMessageBox.
    pub fn message(&self) -> String {
        let mut message = format!(
            "Converted {} {} to {}.",
            self.converted,
            pluralize("image", self.converted),
            self.format
        );
        if self.skipped > 0 {
            message += &format!(
                "\nSkipped {} {} because a file already existed at the target path.",
                self.skipped,
                pluralize("image", self.skipped)
            );
        }
        if self.failed > 0 {
            message += &format!(
                "\nFailed to convert {} {}.",
                self.failed,
                pluralize("image", self.failed)
            );
        }
        message
    }
}

/// A conversion job handed to the worker thread.
struct ConvertJob {
    paths: Vec<PathBuf>,
    format: String,
    quality: u8,
    delete_originals: bool,
}

/// Dialog state.
pub struct ConvertState {
    pub open: bool,
    pub format_index: usize,
    pub quality: i32,
    pub delete_originals: bool,
    /// Set while a run is executing on the worker thread.
    pub running: bool,
    pub summary: Option<ConvertSummary>,
    tx: Option<mpsc::Sender<ConvertJob>>,
    done_rx: Option<mpsc::Receiver<Option<ConvertSummary>>>,
    progress: Arc<Mutex<Vec<String>>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Default for ConvertState {
    fn default() -> Self {
        Self {
            open: false,
            format_index: 0,
            quality: 95,
            delete_originals: false,
            running: false,
            summary: None,
            tx: None,
            done_rx: None,
            progress: Arc::new(Mutex::new(Vec::new())),
            thread: None,
        }
    }
}

impl Drop for ConvertState {
    fn drop(&mut self) {
        // Dropping the sender ends the worker loop; join so shutdown is
        // deterministic.
        self.tx = None;
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

/// Open the dialog like Python's menu action does; spawns the worker
/// thread once per session.
pub fn open(app: &mut TagGuiApp) {
    if app.images.is_empty() {
        app.log("Convert Images: no images to convert.");
        return;
    }
    let state = &mut app.convert;
    state.open = true;
    state.summary = None;
    state.delete_originals = app.settings.convert_images_delete_originals;
    if state.thread.is_none() {
        let (tx, rx) = mpsc::channel::<ConvertJob>();
        let (done_tx, done_rx) = mpsc::channel::<Option<ConvertSummary>>();
        let progress = state.progress.clone();
        state.tx = Some(tx);
        state.done_rx = Some(done_rx);
        state.thread = Some(std::thread::spawn(move || {
            while let Ok(job) = rx.recv() {
                let summary = run_conversion(
                    &job.paths,
                    &job.format,
                    job.quality,
                    job.delete_originals,
                    &progress,
                );
                if done_tx.send(Some(summary)).is_err() {
                    return;
                }
            }
        }));
    }
}

/// The pure conversion loop - direct port of
/// `ConvertImagesDialog.convert_images` (minus the Qt message box).
pub fn run_conversion(
    paths: &[PathBuf],
    format: &str,
    quality: u8,
    delete_originals: bool,
    log_slot: &Arc<Mutex<Vec<String>>>,
) -> ConvertSummary {
    let extension = format_extension(format).trim_start_matches('.');
    let mut summary = ConvertSummary {
        format: format.to_owned(),
        ..Default::default()
    };
    for path in paths {
        let output_path = path.with_extension(extension);
        if output_path == *path || output_path.exists() {
            summary.skipped += 1;
            continue;
        }
        match save_converted(path, &output_path, format, quality) {
            Ok(()) => {
                summary.converted += 1;
                if delete_originals {
                    if let Err(error) = fs::remove_file(path) {
                        log_slot
                            .lock()
                            .unwrap()
                            .push(format!("Failed to delete {}: {error}", path.display()));
                    }
                    // The sidecar .txt is keyed by stem, which is unchanged
                    // by the conversion, so it keeps matching automatically
                    // (same as Python).
                }
            }
            Err(message) => {
                summary.failed += 1;
                log_slot.lock().unwrap().push(format!(
                    "Failed to convert {} to {format}: {message}",
                    path.display()
                ));
            }
        }
    }
    summary
}

fn save_converted(
    path: &Path,
    output_path: &Path,
    format: &str,
    quality: u8,
) -> Result<(), String> {
    let decoded = tg_core::imageio::open_image(path).map_err(|error| error.to_string())?;
    // JPEG/BMP have no alpha channel in PIL's default conversion.
    let prepared = match format {
        "JPEG" | "BMP" => DynamicImage::ImageRgb8(decoded.to_rgb8()),
        _ => decoded,
    };
    let file = fs::File::create(output_path).map_err(|error| error.to_string())?;
    let mut writer = std::io::BufWriter::new(file);
    let result = match format {
        "PNG" => prepared.write_to(&mut writer, ImageFormat::Png),
        "JPEG" => {
            let mut encoder =
                image::codecs::jpeg::JpegEncoder::new_with_quality(&mut writer, quality);
            encoder.encode_image(&prepared)
        }
        "WEBP" | "AVIF" => prepared.write_to(
            &mut writer,
            ImageFormat::from_path(output_path).unwrap_or(ImageFormat::WebP),
        ),
        "BMP" => prepared.write_to(&mut writer, ImageFormat::Bmp),
        "TIFF" => prepared.write_to(&mut writer, ImageFormat::Tiff),
        "GIF" => prepared.write_to(&mut writer, ImageFormat::Gif),
        other => return Err(format!("unsupported format {other}")),
    };
    use std::io::Write;
    let flushed = writer.flush().map_err(|error| error.to_string());
    result.map_err(|error| error.to_string()).and(flushed)
}

/// Modal "Convert Images" window + background worker polling.
pub fn convert_window(ctx: &egui::Context, app: &mut TagGuiApp) {
    // Poll for completion.
    if app.convert.running {
        if let Some(summary) = app
            .convert
            .done_rx
            .as_ref()
            .and_then(|rx| rx.try_recv().ok())
            .flatten()
        {
            app.convert.running = false;
            app.convert.summary = Some(summary);
        }
    }
    if !app.convert.open {
        return;
    }
    let count = app.visible_indices.len();
    let mut close = false;
    crate::layout::constrain(egui::Window::new("Convert Images"), ctx, 420.0)
        .collapsible(false)
        .resizable(false)
        .open(&mut close)
        .show(ctx, |ui| {
            egui::ScrollArea::both()
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    let state = &mut app.convert;
                    ui.label(format!(
                        "Convert {count} selected {} to another format. The converted \
                 files keep their original names, so existing captions will \
                 still match them.",
                        pluralize("image", count)
                    ));
                    ui.separator();
                    ui.horizontal(|ui| {
                        ui.label("Convert to");
                        egui::ComboBox::from_id_salt("convert_format")
                            .selected_text(FORMATS[state.format_index])
                            .show_ui(ui, |ui| {
                                for (index, format) in FORMATS.iter().enumerate() {
                                    ui.selectable_value(&mut state.format_index, index, *format);
                                }
                            });
                    });
                    let format = FORMATS[state.format_index];
                    if is_lossy(format) {
                        ui.horizontal(|ui| {
                            ui.label("Quality");
                            ui.add(egui::Slider::new(&mut state.quality, 1..=100));
                        });
                    }
                    ui.checkbox(&mut state.delete_originals, "Delete original files");
                    let busy = state.running;
                    ui.add_enabled_ui(!busy && count > 0, |ui| {
                        let label = format!("Convert {}", pluralize("Image", count));
                        if ui
                            .add_sized([ui.available_width(), 32.0], egui::Button::new(label))
                            .clicked()
                        {
                            app.settings.convert_images_delete_originals = state.delete_originals;
                            let targets: Vec<PathBuf> = app
                                .visible_indices
                                .iter()
                                .map(|&index| app.images[index].path.clone())
                                .collect();
                            if let Some(tx) = state.tx.clone() {
                                let _ = tx.send(ConvertJob {
                                    paths: targets,
                                    format: format.to_owned(),
                                    quality: state.quality.clamp(1, 100) as u8,
                                    delete_originals: state.delete_originals,
                                });
                                state.running = true;
                                state.summary = None;
                            }
                        }
                    });
                    if busy {
                        ui.spinner();
                        ui.label("Converting...");
                    }
                    let progress = state.progress.lock().unwrap();
                    for line in progress.iter().rev().take(5) {
                        ui.label(egui::RichText::from(line.as_str()).small());
                    }
                });
        });
    if close {
        app.convert.open = false;
    }
}

/// Summary message box shown after a run finishes.
pub fn summary_window(ctx: &egui::Context, app: &mut TagGuiApp) {
    let Some(summary) = app.convert.summary.as_ref() else {
        return;
    };
    let text = summary.message();
    let mut ok = false;
    crate::layout::constrain(egui::Window::new("Convert Images"), ctx, 320.0)
        .collapsible(false)
        .resizable(false)
        .show(ctx, |ui| {
            ui.label(text);
            if ui.button("OK").clicked() {
                ok = true;
            }
        });
    if ok {
        app.convert.summary = None;
        app.refresh_folder_images_after_convert();
    }
}
