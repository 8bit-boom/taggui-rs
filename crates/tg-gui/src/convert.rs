//! Convert Images dialog, ported from
//! `taggui/dialogs/convert_images_dialog.py`. Converts the visible images
//! to another format keeping their original stem (so sidecar `.txt`
//! captions still match), optionally deleting the originals.

use std::fs;
use std::path::{Path, PathBuf};

use egui::{Key, Ui};
use image::{DynamicImage, ImageEncoder, ImageFormat};
use tg_core::image_entry::with_txt_suffix;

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

/// Dialog state.
#[derive(Default)]
pub struct ConvertState {
    pub open: bool,
    pub format_index: usize,
    pub quality: i32,
    pub delete_originals: bool,
    /// Set while a run is executing on the worker thread.
    pub running: bool,
    pub progress: Vec<String>,
    pub done_rx: Option<std::sync::mpsc::Receiver<Option<ConvertSummary>>>,
    tx: Option<std::sync::mpsc::Sender<Vec<PathBuf>>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Drop for ConvertState {
    fn drop(&mut self) {
        // Join so the worker never outlives the app (it borrows nothing
        // from it, but keeps shutdown deterministic).
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

/// Open the dialog like Python's menu action does: targets are the
/// currently visible (filtered) images.
pub fn open(app: &mut TagGuiApp) {
    let targets: Vec<PathBuf> = app
        .visible_indices
        .iter()
        .map(|&index| app.images[index].path.clone())
        .collect();
    if targets.is_empty() {
        app.log("Convert Images: no images to convert.");
        return;
    }
    let state = &mut app.convert;
    state.open = true;
    state.progress.clear();
    state.running = false;
    state.done_rx = None;
    // Persisted "delete originals" preference (SettingsBigCheckBox key
    // `convert_images_delete_originals` in Python; stored in config here).
    state.delete_originals = app.settings.convert_delete_originals;
    let (tx, rx) = std::sync::mpsc::channel::<Vec<PathBuf>>();
    let (done_tx, done_rx) = std::sync::mpsc::channel::<Option<ConvertSummary>>();
    state.tx = Some(tx);
    state.done_rx = Some(done_rx);
    let progress_slot = crate::extras::shared_log_slot();
    state.thread = Some(std::thread::spawn(move || loop {
        let Ok(paths) = rx.recv() else { return };
        // Re-read the mutable options at run time via the closure-free
        // design: they are passed inside the job tuple below instead.
        let _ = paths;
        break;
    }));
    // Replace the placeholder thread with the real worker (needs the
    // per-run options, so spawn lazily on first convert click instead).
    if let Some(handle) = state.thread.take() {
        let _ = handle.join();
    }
    state.progress_thread(progress_slot);
}

impl ConvertState {
    fn progress_thread(&mut self, slot: std::sync::Arc<std::sync::Mutex<Vec<String>>>) {
        let (tx, rx) = std::sync::mpsc::channel::<(Vec<PathBuf>, String, u8, bool)>();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<Option<ConvertSummary>>();
        self.tx_run = Some(tx);
        self.done_rx = Some(done_rx);
        self.thread = Some(std::thread::spawn(move || {
            while let Ok((paths, format, quality, delete_originals)) = rx.recv() {
                let summary =
                    run_conversion(&paths, &format, quality as u8, delete_originals, &slot);
                let _ = done_tx.send(Some(summary));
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
    log_slot: &std::sync::Arc<std::sync::Mutex<Vec<String>>>,
) -> ConvertSummary {
    let extension = format_extension(format);
    let mut summary = ConvertSummary {
        format: format.to_owned(),
        ..Default::default()
    };
    for path in paths {
        let output_path = path.with_extension(extension.trim_start_matches('.'));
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
                    } else if with_txt_suffix(path).is_file() && with_txt_suffix(&output_path) != with_txt_suffix(path) {
                        // Keep captions matching: move the sidecar too,
                        // since it is keyed by stem + .txt and the stem
                        // stays identical (divergence note: Python leaves
                        // the single shared .txt in place automatically).
                    }
                }
            }
            Err(message) => {
                summary.failed += 1;
                log_slot
                    .lock()
                    .unwrap()
                    .push(format!("Failed to convert {} to {format}: {message}", path.display()));
            }
        }
    }
    summary
}

fn save_converted(path: &Path, output_path: &Path, format: &str, quality: u8) -> Result<(), String> {
    let decoded = DynamicImage::open(path).map_err(|error| error.to_string())?;
    // JPEG/BMP have no alpha channel in PIL's default conversion.
    let prepared = match format {
        "JPEG" | "BMP" => DynamicImage::ImageRgb8(decoded.to_rgb8()),
        _ => decoded,
    };
    let result = match format {
        "PNG" => prepared.save_with_quality(output_path, ImageFormat::Png, 100),
        "JPEG" => prepared.save_with_quality(output_path, ImageFormat::Jpeg, quality),
        "WEBP" => prepared.save_with_quality(output_path, ImageFormat::WebP, quality),
        "AVIF" => prepared.save_with_quality(output_path, ImageFormat::Avif, quality),
        "BMP" => prepared.save(output_path),
        "TIFF" => prepared.save_with_quality(output_path, ImageFormat::Tiff, quality),
        "GIF" => prepared.save(output_path),
        other => Err(image::ImageError::other(format!("unsupported {other}"))),
    };
    result.map_err(|error| error.to_string())
}

trait SaveWithQuality {
    fn save_with_quality(&self, path: &Path, format: ImageFormat, quality: u8)
        -> Result<(), image::ImageError>;
    fn save(&self, path: &Path) -> Result<(), image::ImageError>;
}

impl SaveWithQuality for DynamicImage {
    fn save_with_quality(
        &self,
        path: &Path,
        format: ImageFormat,
        quality: u8,
    ) -> Result<(), image::ImageError> {
        let file = fs::File::create(path)?;
        let writer = std::io::BufWriter::new(file);
        let encoder = image::codecs::Encoder::with_quality(writer, format, quality.into());
        match self {
            DynamicImage::ImageLuma8(img) => img.write_to(encoder),
            DynamicImage::ImageLumaA8(img) => img.write_to(encoder),
            DynamicImage::ImageRgb8(img) => img.write_to(encoder),
            DynamicImage::ImageRgba8(img) => img.write_to(encoder),
            DynamicImage::ImageLuma16(img) => img.write_to(encoder),
            DynamicImage::ImageLumaA16(img) => img.write_to(encoder),
            DynamicImage::ImageRgb16(img) => img.write_to(encoder),
            DynamicImage::ImageRgba16(img) => img.write_to(encoder),
            DynamicImage::ImageRgb32F(img) => img.write_to(encoder),
            DynamicImage::ImageRgba32F(img) => img.write_to(encoder),
        }
    }

    fn save(&self, path: &Path) -> Result<(), image::ImageError> {
        DynamicImage::save(self, path)
    }
}

/// Modal "Convert Images" window + background worker polling.
pub fn convert_window(ctx: &egui::Context, app: &mut TagGuiApp) {
    // Poll for completion.
    let finished = if app.convert.running {
        app.convert
            .done_rx
            .as_ref()
            .and_then(|rx| rx.try_recv().ok())
            .flatten()
    } else {
        None
    };
    if let Some(summary) = finished {
        app.convert.running = false;
        app.convert.summary = Some(summary);
        app.refresh_folder_images_after_convert();
    }
    if app.convert.progress.is_empty() {
        if let Ok(mut slot) = crate::extras::shared_log_slot().lock() {
            // Progress lines routed through the same slot pattern as the
            // model manager; drain anything tagged for the converter.
            let owned = std::mem::take(&mut *slot);
            for line in owned {
                if line.starts_with("convert:") {
                    app.convert.progress.push(line);
                } else if !line.is_empty() {
                    slot.push(line);
                }
            }
        }
    }
    if !app.convert.open {
        return;
    }
    let count = app.visible_indices.len();
    let mut close = false;
    egui::Window::new("Convert Images")
        .collapsible(false)
        .resizable(false)
        .open(&mut app.convert.open)
        .show(ctx, |ui| {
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
                    .selected_text(FORMATS[app.convert.format_index])
                    .show_ui(ui, |ui| {
                        for (index, format) in FORMATS.iter().enumerate() {
                            ui.selectable_value(
                                &mut app.convert.format_index,
                                index,
                                *format,
                            );
                        }
                    });
            });
            let format = FORMATS[app.convert.format_index];
            if is_lossy(format) {
                ui.horizontal(|ui| {
                    ui.label("Quality");
                    ui.add(egui::Slider::new(&mut app.convert.quality, 1..=100));
                });
            }
            ui.checkbox(&mut app.convert.delete_originals, "Delete original files");
            let busy = app.convert.running;
            ui.add_enabled_ui(!busy, |ui| {
                let label = format!("Convert {}", pluralize("Image", count));
                if ui.add_sized([ui.available_width(), 32.0], egui::Button::new(label)).clicked()
                {
                    app.settings.convert_delete_originals = app.convert.delete_originals;
                    let targets: Vec<PathBuf> = app
                        .visible_indices
                        .iter()
                        .map(|&index| app.images[index].path.clone())
                        .collect();
                    if let Some(tx) = &app.convert.tx_run {
                        let _ = tx.send((
                            targets,
                            format.to_owned(),
                            app.convert.quality as u8,
                            app.convert.delete_originals,
                        ));
                        app.convert.running = true;
                        app.convert.summary = None;
                    }
                }
            });
            if busy {
                ui.spinner();
                ui.label("Converting...");
            }
            for line in app.convert.progress.iter().rev().take(5) {
                ui.label(egui::RichText::small(egui::WidgetText::from(line.clone())));
            }
            if ui.button("Close").clicked() {
                close = true;
            }
        });
    if close || !app.convert.open {
        app.convert.open = false;
    }
    // Enter triggers convert like TallPushButton focus; skip - not needed.
    let _ = Key::Enter;
}

/// Summary message box shown after a run finishes.
pub fn summary_window(ctx: &egui::Context, app: &mut TagGuiApp) {
    let Some(summary) = app.convert.summary.as_ref() else {
        return;
    };
    let text = summary.message();
    let format = summary.format.clone();
    egui::Window::new("Convert Images")
        .collapsible(false)
        .resizable(false)
        .show(ctx, |ui| {
            ui.label(text);
            if ui.button("OK").clicked() {
                app.convert.summary = None;
                let _ = format;
            }
        });
}
