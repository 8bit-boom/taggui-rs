use super::*;

/// Center panel: the image viewer with scroll-zoom and drag-pan.
pub fn viewer(ctx: &egui::Context, app: &mut TagGuiApp) {
    egui::CentralPanel::default().show(ctx, |ui| viewer_body(ui, app));
}

/// The viewer's contents: the selected image fitted (or zoomed) to the space.
pub fn viewer_body(ui: &mut egui::Ui, app: &mut TagGuiApp) {
    let ctx = ui.ctx().clone();
    let ctx = &ctx;
    {
        let Some(selected) = app.selected else {
            if app.images.is_empty() {
                empty_state(ui, app);
            } else {
                ui.centered_and_justified(|ui| {
                    ui.label("Select an image");
                });
            }
            return;
        };
        let available = ui.available_size();
        let Some((loaded_index, handle)) = &app.viewer_image else {
            ui.centered_and_justified(|ui| {
                ui.spinner();
                ui.label("Loading image...");
            });
            return;
        };
        if *loaded_index != selected {
            ui.centered_and_justified(|ui| {
                ui.spinner();
                ui.label("Loading image...");
            });
            return;
        }
        if available.x < crate::layout::VIEWER_MIN_WIDTH
            || available.y < crate::layout::VIEWER_MIN_HEIGHT
        {
            ui.centered_and_justified(|ui| {
                ui.label(
                    "Window too small to show the image - enlarge the window \
                     or hide panels (View menu)",
                );
            });
            return;
        }
        let image_size = handle.size_vec2();
        let fit_scale = (available.x / image_size.x.max(1.0))
            .min(available.y / image_size.y.max(1.0))
            .min(1.0);
        let scale = fit_scale * app.zoom;
        let target_size = Vec2::new(image_size.x * scale, image_size.y * scale);
        let (rect, response) =
            ui.allocate_exact_size(ui.available_size(), egui::Sense::click_and_drag());
        // Zoom with the scroll wheel, keeping the point under the cursor fixed.
        let scroll = ctx.input(|input| input.raw_scroll_delta.y);
        if response.hovered() && scroll != 0.0 {
            let old_zoom = app.zoom;
            let new_zoom = (old_zoom * (1.0 + scroll / 600.0)).clamp(0.05, 20.0);
            if let Some(pointer) = response.hover_pos() {
                app.pan = zoom_pan(app.pan, pointer - rect.center(), new_zoom / old_zoom);
            }
            app.zoom = new_zoom;
        }
        // Pan with dragging.
        if response.dragged() {
            app.pan += response.drag_delta();
        }
        // Double-click or `F`: fit to the window. `1`: actual size (100%).
        let typing = ctx.wants_keyboard_input();
        let (fit_key, actual_key) = ctx.input(|input| {
            (
                input.key_pressed(egui::Key::F) && !input.modifiers.any(),
                input.key_pressed(egui::Key::Num1) && !input.modifiers.any(),
            )
        });
        if response.double_clicked() || (fit_key && !typing) {
            app.zoom = 1.0;
            app.pan = Vec2::ZERO;
        } else if actual_key && !typing {
            app.zoom = (1.0 / fit_scale.max(f32::EPSILON)).clamp(0.05, 20.0);
            app.pan = Vec2::ZERO;
        }
        let center = rect.center() + app.pan;
        let draw_rect = egui::Rect::from_center_size(center, target_size);
        let uv = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
        ui.painter_at(rect)
            .image(handle.id(), draw_rect, uv, Color32::WHITE);
        // Status overlay: size and zoom, so the view state is never a guess.
        let name = app.images[selected]
            .path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        let hint = if rect.width() >= 520.0 {
            "   (double-click or F: fit, 1: 100%)"
        } else {
            ""
        };
        let overlay = format!(
            "{name}  {}x{}  {:.0}%{hint}",
            image_size.x as u32,
            image_size.y as u32,
            scale * 100.0
        );
        // Clipped to the viewer, on a translucent backdrop so it stays
        // readable over any image.
        let painter = ui.painter_at(rect);
        let galley = painter.layout(
            overlay,
            egui::FontId::proportional(12.0),
            ui.visuals().text_color(),
            (rect.width() - 16.0).max(40.0),
        );
        let pos = rect.left_bottom() + Vec2::new(8.0, -8.0 - galley.size().y);
        painter.rect_filled(
            egui::Rect::from_min_size(pos, galley.size()).expand(3.0),
            3.0,
            Color32::from_black_alpha(150),
        );
        painter.galley(pos, galley, Color32::WHITE);
    }
}

/// Shown when no folder is open: how to open one, and up to five recent ones.
fn empty_state(ui: &mut egui::Ui, app: &mut TagGuiApp) {
    let recent: Vec<String> = app
        .settings
        .recent_folders
        .iter()
        .take(5)
        .cloned()
        .collect();
    let mut pick = false;
    let mut open: Option<std::path::PathBuf> = None;
    ui.vertical_centered(|ui| {
        ui.add_space((ui.available_height() * 0.25).max(0.0));
        ui.heading("Open a folder to start");
        ui.add_space(6.0);
        if ui
            .button("Open Folder...")
            .on_hover_text("Open a folder of images (you can also drop a folder onto the window).")
            .clicked()
        {
            pick = true;
        }
        ui.add_space(6.0);
        ui.label("You can also drop a folder onto this window.");
        if !recent.is_empty() {
            ui.add_space(12.0);
            ui.label("Recent folders");
            for folder in &recent {
                let name = std::path::Path::new(folder)
                    .file_name()
                    .map(|name| name.to_string_lossy().into_owned())
                    .unwrap_or_else(|| folder.clone());
                if ui.button(name).on_hover_text(folder).clicked() {
                    open = Some(std::path::PathBuf::from(folder));
                }
            }
        }
    });
    if pick {
        if let Some(folder) = rfd::FileDialog::new().pick_folder() {
            app.open_folder(folder);
        }
    }
    if let Some(folder) = open {
        app.open_folder(folder);
    }
}

/// New pan after zooming by `ratio` about `cursor` (relative to the view
/// centre), so the image point under the cursor stays put.
pub fn zoom_pan(pan: Vec2, cursor: Vec2, ratio: f32) -> Vec2 {
    cursor - (cursor - pan) * ratio
}

#[cfg(test)]
mod viewer_tests {
    use super::*;

    #[test]
    fn zoom_about_cursor_keeps_that_point_fixed() {
        // Image point under the cursor: (cursor - pan) / zoom is invariant.
        let pan = Vec2::new(10.0, -5.0);
        let cursor = Vec2::new(100.0, 40.0);
        let (old_zoom, new_zoom) = (1.0f32, 2.5f32);
        let new_pan = zoom_pan(pan, cursor, new_zoom / old_zoom);
        let before = (cursor - pan) / old_zoom;
        let after = (cursor - new_pan) / new_zoom;
        assert!((before - after).length() < 1e-4);
        // Zooming at the centre with no pan changes nothing.
        assert_eq!(zoom_pan(Vec2::ZERO, Vec2::ZERO, 3.0), Vec2::ZERO);
    }
}
