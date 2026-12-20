use super::*;

/// Side of a grid cell (a square thumbnail box).
const GRID_CELL: f32 = 96.0;
/// Side of a grid cell in a panel narrower than two full cells.
const GRID_CELL_NARROW: f32 = 80.0;
/// Gap between list rows and grid cells.
const GAP: f32 = 4.0;
/// Height of one list row, gap included. The thumbnail box is 100 high,
/// the name label sits below it.
const LIST_ROW_H: f32 = 132.0;
/// Height of a list thumbnail box.
const LIST_THUMB_H: f32 = 100.0;

/// Side of a grid cell for a panel `width` wide: [`GRID_CELL`], shrinking to
/// [`GRID_CELL_NARROW`] when the panel is narrower than two full cells.
pub fn grid_cell_size(width: f32) -> f32 {
    if width.is_finite() && width < 2.0 * GRID_CELL + GAP {
        GRID_CELL_NARROW
    } else {
        GRID_CELL
    }
}

/// Grid columns that fit `width`: `floor((width + GAP) / (cell + GAP))` for
/// the cell size [`grid_cell_size`] gives, never fewer than one.
pub fn grid_columns(width: f32) -> usize {
    let cell = grid_cell_size(width);
    (((width + GAP) / (cell + GAP)).floor() as usize).max(1)
}

/// Left panel: the image list with thumbnails, like the Python app's
/// image list dock.
pub fn image_list(ctx: &egui::Context, app: &mut TagGuiApp) {
    let others_min = beside_min_total(ctx, app, "image_list", crate::layout::IMAGE_LIST_MIN_WIDTH);
    let max_width = crate::layout::side_panel_max_width(ctx.content_rect().width(), others_min);
    egui::SidePanel::left("image_list")
        .resizable(true)
        .default_width((if app.grid_view { 420.0_f32 } else { 230.0 }).min(max_width))
        .min_width(crate::layout::IMAGE_LIST_MIN_WIDTH.min(max_width))
        .max_width(max_width)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.selectable_value(&mut app.grid_view, false, "List");
                ui.selectable_value(&mut app.grid_view, true, "Grid");
                if app.multi_selected.len() > 1 {
                    ui.label(format!("{} selected", app.multi_selected.len()));
                }
            });
            ui.separator();
            image_list_body(ui, app);
        });
}

/// The virtualised rows of the image list. Only the rows on screen (plus
/// a prefetch margin) are laid out, and their thumbnails are requested.
pub fn image_list_body(ui: &mut egui::Ui, app: &mut TagGuiApp) {
    ui.spacing_mut().item_spacing = Vec2::splat(GAP);
    let grid = app.grid_view;
    let total = app.visible_indices.len();
    // Grid columns, measured without the scrollbar's share of the width.
    let width = ui.available_width() - ui.spacing().scroll.allocated_width();
    let columns = if grid { grid_columns(width) } else { 1 };
    let cell = grid_cell_size(width);
    let rows = total.div_ceil(columns);
    // Row height without the gap (ScrollArea::show_rows adds the gap).
    let (row_height, row_pitch) = if grid {
        (cell, cell + GAP)
    } else {
        (LIST_ROW_H - GAP, LIST_ROW_H)
    };

    let mut scroll = egui::ScrollArea::vertical();
    if std::mem::take(&mut app.scroll_to_selected) {
        let selected_pos = app
            .selected
            .and_then(|selected| app.visible_indices.iter().position(|&i| i == selected));
        if let Some(pos) = selected_pos {
            let row = pos / columns;
            let shown = app.list_shown_rows.clone();
            if row < shown.start {
                scroll = scroll.vertical_scroll_offset(row as f32 * row_pitch);
            } else if row >= shown.end {
                // Bring the row to the bottom edge of the viewport.
                let offset = (row + 1) as f32 * row_pitch - ui.available_height();
                scroll = scroll.vertical_scroll_offset(offset.max(0.0));
            }
        }
    }

    scroll.show_rows(ui, row_height, rows, |ui, range| {
        app.list_shown_rows = range.clone();
        // Image positions (into `visible_indices`) for a row range.
        let to_positions =
            |rows: Range<usize>| (rows.start * columns).min(total)..(rows.end * columns).min(total);
        // Thumbnails for the shown rows plus one screenful on each side,
        // the shown rows first so they decode first.
        let margin = range.len().max(1);
        let below = range.end..(range.end + margin).min(rows);
        let above = range.start.saturating_sub(margin)..range.start;
        let wanted: Vec<usize> = to_positions(range.clone())
            .chain(to_positions(below))
            .chain(to_positions(above))
            .map(|pos| app.visible_indices[pos])
            .collect();
        if let Some(&first) = app.visible_indices.get(to_positions(range.clone()).start) {
            app.thumb_focus = first;
        }
        app.request_thumbnails(wanted.into_iter());

        if grid {
            for row in range {
                ui.horizontal(|ui| {
                    for pos in to_positions(row..row + 1) {
                        let index = app.visible_indices[pos];
                        grid_cell(ui, app, index, cell);
                    }
                });
            }
        } else {
            for pos in range {
                let index = app.visible_indices[pos];
                list_row(ui, app, index);
            }
        }
    });
}

fn is_highlighted(app: &TagGuiApp, index: usize) -> bool {
    app.selected == Some(index) || app.multi_selected.contains(&index)
}

fn draw_selection(ui: &egui::Ui, app: &TagGuiApp, index: usize, rect: egui::Rect) {
    if is_highlighted(app, index) {
        let primary = app.selected == Some(index);
        let color = if primary {
            Color32::from_rgb(0, 120, 215)
        } else {
            Color32::from_rgb(100, 160, 220)
        };
        // Width differs too, so primary vs. secondary is not colour-only.
        let width = if primary { 3.0_f32 } else { 1.5_f32 };
        ui.painter().rect_stroke(
            rect,
            2.0,
            egui::Stroke::new(width, color),
            egui::StrokeKind::Inside,
        );
    }
}

fn handle_click(ui: &egui::Ui, app: &mut TagGuiApp, index: usize, response: &egui::Response) {
    if response.clicked() {
        let (ctrl, shift) = ui.input(|i| (i.modifiers.command, i.modifiers.shift));
        app.click_image(index, ctrl, shift);
    }
}

fn grid_cell(ui: &mut egui::Ui, app: &mut TagGuiApp, index: usize, cell: f32) {
    let (rect, response) = ui.allocate_exact_size(Vec2::splat(cell), egui::Sense::click());
    ui.painter()
        .rect_filled(rect, 2.0, ui.visuals().faint_bg_color);
    if let Some(handle) = app.thumbnails.get(&index) {
        let size = handle.size_vec2();
        let scale = (cell / size.x.max(1.0)).min(cell / size.y.max(1.0));
        let fitted = size * scale;
        let image_rect = egui::Rect::from_center_size(rect.center(), fitted);
        egui::Image::new(handle).paint_at(ui, image_rect);
    }
    let name = app.images[index]
        .path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    let response = response.on_hover_text(name);
    draw_selection(ui, app, index, rect);
    handle_click(ui, app, index, &response);
}

fn list_row(ui: &mut egui::Ui, app: &mut TagGuiApp, index: usize) {
    let name = app.images[index]
        .path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    // Thumbnail on top, one-line name below: long hash-style file names no
    // longer wrap into a ragged column beside the picture. Every row takes
    // the same height so the virtualised list can skip off-screen rows.
    let tag_count = app.images[index].tags.len();
    let width = ui.available_width().clamp(60.0, 220.0);
    let (rect, response) =
        ui.allocate_exact_size(Vec2::new(width, LIST_ROW_H - GAP), egui::Sense::click());
    let thumb_rect = egui::Rect::from_min_size(rect.min, Vec2::new(width, LIST_THUMB_H));
    ui.painter()
        .rect_filled(thumb_rect, 2.0, ui.visuals().faint_bg_color);
    if let Some(handle) = app.thumbnails.get(&index) {
        let size = handle.size_vec2();
        let scale = (width / size.x.max(1.0))
            .min(LIST_THUMB_H / size.y.max(1.0))
            .min(1.0);
        let fitted = size * scale;
        let image_rect = egui::Rect::from_center_size(thumb_rect.center(), fitted);
        egui::Image::new(handle).paint_at(ui, image_rect);
    }
    // A child UI does not advance the row's cursor, so the label stays
    // inside the row's fixed height.
    let label_rect = egui::Rect::from_min_max(
        egui::pos2(rect.left(), thumb_rect.bottom() + GAP),
        rect.right_bottom(),
    );
    let mut label_ui = ui.new_child(egui::UiBuilder::new().max_rect(label_rect));
    label_ui
        .add(egui::Label::new(&name).truncate())
        .on_hover_text(format!("{name}\n{tag_count} tags"));
    let response = response.on_hover_text(format!("{name}\n{tag_count} tags"));
    draw_selection(ui, app, index, rect);
    handle_click(ui, app, index, &response);
}
