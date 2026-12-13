//! Tag list under the text editor: per-tag selection, delete, reorder and
//! the precise-insertion control (mode + index). Port of the relevant parts
//! of `widgets/image_tags_editor.py` (Python uses drag-and-drop to reorder;
//! egui gets Up/Down buttons). Every action is one undo step and writes the
//! sidecar immediately.

use tg_core::insertion::{insert_tags, TagInsertMode};
use tg_core::sidecar;

use crate::app::TagGuiApp;
use crate::presets::{pluralize, write_image_tags};

/// Persistent widget state.
pub struct TagListState {
    /// Selected rows in the selected image's tag list.
    pub selected_rows: std::collections::BTreeSet<usize>,
    pub new_tag: String,
    pub mode: TagInsertMode,
    pub index: isize,
}

impl Default for TagListState {
    fn default() -> Self {
        Self {
            selected_rows: Default::default(),
            new_tag: String::new(),
            mode: TagInsertMode::Bottom,
            index: 0,
        }
    }
}

/// Add `new_tags` to every target image with the chosen mode. A single
/// image honors selection-relative modes; with several images those
/// modes fall back to appending (there is no per-image selection).
pub fn insert_into(
    existing: &[Vec<String>],
    new_tags: &[String],
    mode: TagInsertMode,
    index: isize,
    selected_rows: Option<&[usize]>,
) -> Vec<Vec<String>> {
    existing
        .iter()
        .map(|tags| insert_tags(tags, new_tags, mode, index, selected_rows))
        .collect()
}

fn add_new_tags(app: &mut TagGuiApp, state: &mut TagListState) {
    let separator = app.settings.effective_tag_separator();
    let new_tags = sidecar::parse_tags(&state.new_tag, &separator);
    if new_tags.is_empty() {
        return;
    }
    let targets = app.selection_targets();
    if targets.is_empty() {
        return;
    }
    let rows: Vec<usize> = state.selected_rows.iter().copied().collect();
    let selected_rows = (targets.len() == 1).then_some(rows.as_slice());
    let before: Vec<Vec<String>> = targets
        .iter()
        .map(|&i| app.images[i].tags.clone())
        .collect();
    let after = insert_into(&before, &new_tags, state.mode, state.index, selected_rows);
    app.push_undo();
    for (&image, tags) in targets.iter().zip(after) {
        write_image_tags(app, image, tags);
    }
    state.new_tag.clear();
    state.selected_rows.clear();
    app.sync_tag_edit();
    app.apply_filter();
    app.log(format!(
        "Added {} {} to {} {}.",
        new_tags.len(),
        pluralize("tag", new_tags.len()),
        targets.len(),
        pluralize("image", targets.len())
    ));
}

fn replace_tags(app: &mut TagGuiApp, tags: Vec<String>) {
    let Some(selected) = app.selected else {
        return;
    };
    app.push_undo();
    write_image_tags(app, selected, tags);
    app.sync_tag_edit();
    app.apply_filter();
}

/// Draw the list + insertion controls into the tag editor panel.
pub fn tag_list_ui(ui: &mut egui::Ui, app: &mut TagGuiApp) {
    let Some(selected) = app.selected else {
        return;
    };
    let mut state = std::mem::take(&mut app.tag_list);
    let tags = app.images[selected].tags.clone();
    state.selected_rows.retain(|&row| row < tags.len());

    // Insertion control: add tag(s) to the whole selection.
    ui.horizontal(|ui| {
        let response = ui.add(
            egui::TextEdit::singleline(&mut state.new_tag)
                .hint_text("Add tag(s)")
                .desired_width(140.0),
        );
        let enter = response.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
        if ui.button("Add").clicked() || enter {
            add_new_tags(app, &mut state);
        }
    });
    ui.horizontal(|ui| {
        egui::ComboBox::from_id_salt("tag_insert_mode")
            .selected_text(state.mode.as_str())
            .show_ui(ui, |ui| {
                for mode in TagInsertMode::all() {
                    ui.selectable_value(&mut state.mode, mode, mode.as_str());
                }
            });
        ui.add_enabled(
            state.mode == TagInsertMode::AtIndex,
            egui::DragValue::new(&mut state.index).range(0..=10_000),
        );
    });
    if app.multi_selected.len() > 1 {
        ui.small(format!(
            "Adds to {} images (selection-relative modes append).",
            app.multi_selected.len()
        ));
    }

    ui.horizontal(|ui| {
        let has_selection = !state.selected_rows.is_empty();
        if ui
            .add_enabled(has_selection, egui::Button::new("Delete"))
            .clicked()
        {
            let kept: Vec<String> = tags
                .iter()
                .enumerate()
                .filter(|(row, _)| !state.selected_rows.contains(row))
                .map(|(_, tag)| tag.clone())
                .collect();
            state.selected_rows.clear();
            replace_tags(app, kept);
        }
        let up = ui
            .add_enabled(has_selection, egui::Button::new("Up"))
            .clicked();
        let down = ui
            .add_enabled(has_selection, egui::Button::new("Down"))
            .clicked();
        if up || down {
            let (moved, rows) = move_rows(&tags, &state.selected_rows, up);
            state.selected_rows = rows;
            replace_tags(app, moved);
        }
        if ui.small_button("Select none").clicked() {
            state.selected_rows.clear();
        }
    });

    egui::ScrollArea::vertical()
        .id_salt("tag_list_scroll")
        .max_height(220.0)
        .show(ui, |ui| {
            for (row, tag) in tags.iter().enumerate() {
                let is_selected = state.selected_rows.contains(&row);
                if ui.selectable_label(is_selected, tag).clicked() {
                    let (ctrl, shift) = ui.input(|i| (i.modifiers.command, i.modifiers.shift));
                    if shift {
                        let anchor = state.selected_rows.iter().next().copied().unwrap_or(row);
                        let (lo, hi) = (anchor.min(row), anchor.max(row));
                        state.selected_rows = (lo..=hi).collect();
                    } else if ctrl {
                        if !state.selected_rows.remove(&row) {
                            state.selected_rows.insert(row);
                        }
                    } else {
                        state.selected_rows = std::iter::once(row).collect();
                    }
                }
            }
        });
    app.tag_list = state;
}

/// Move the selected rows one step up or down as a block-preserving
/// shift; returns the new tag order and the new selected rows.
pub fn move_rows(
    tags: &[String],
    selected: &std::collections::BTreeSet<usize>,
    up: bool,
) -> (Vec<String>, std::collections::BTreeSet<usize>) {
    let mut order: Vec<usize> = (0..tags.len()).collect();
    let mut rows = selected.clone();
    if up {
        if rows.iter().next().copied().unwrap_or(0) == 0 {
            return (tags.to_vec(), rows);
        }
        for &row in selected {
            order.swap(row, row - 1);
        }
        rows = selected.iter().map(|r| r - 1).collect();
    } else {
        if rows.iter().next_back().copied().unwrap_or(0) + 1 >= tags.len() {
            return (tags.to_vec(), rows);
        }
        for &row in selected.iter().rev() {
            order.swap(row, row + 1);
        }
        rows = selected.iter().map(|r| r + 1).collect();
    }
    (order.into_iter().map(|i| tags[i].clone()).collect(), rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn moves_blocks_and_stops_at_edges() {
        let tags = v(&["a", "b", "c", "d"]);
        let sel: std::collections::BTreeSet<usize> = [1, 2].into_iter().collect();
        let (up, rows) = move_rows(&tags, &sel, true);
        assert_eq!(up, v(&["b", "c", "a", "d"]));
        assert_eq!(rows.into_iter().collect::<Vec<_>>(), vec![0, 1]);
        let (down, rows) = move_rows(&tags, &sel, false);
        assert_eq!(down, v(&["a", "d", "b", "c"]));
        assert_eq!(rows.into_iter().collect::<Vec<_>>(), vec![2, 3]);
        let edge: std::collections::BTreeSet<usize> = [0].into_iter().collect();
        assert_eq!(move_rows(&tags, &edge, true).0, tags);
    }

    #[test]
    fn insertion_modes_per_image() {
        let existing = vec![v(&["a", "b"]), v(&["c"])];
        let out = insert_into(&existing, &v(&["x"]), TagInsertMode::Top, 0, None);
        assert_eq!(out, vec![v(&["x", "a", "b"]), v(&["x", "c"])]);
        let out = insert_into(
            &existing[..1],
            &v(&["x"]),
            TagInsertMode::AfterSelected,
            0,
            Some(&[0]),
        );
        assert_eq!(out, vec![v(&["a", "x", "b"])]);
    }
}
