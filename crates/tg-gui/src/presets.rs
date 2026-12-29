//! Tag presets pane + edit dialog, ported from
//! `taggui/widgets/tag_presets.py` and `dialogs/edit_tag_preset_dialog.py`,
//! plus the captioning-profile storage from
//! `auto_captioning/caption_profiles.py`.
//!
//! Documented divergence: Python persists profiles as a JSON string in
//! QSettings; here they are a TOML map inside `config.toml`
//! (`settings.caption_profiles`).

use egui::{Key, Ui};
use tg_core::settings::{CaptionSettings, TagPreset};

/// `utils/utils.py::pluralize`.
pub fn pluralize(word: &str, count: usize) -> String {
    if count == 1 {
        word.to_owned()
    } else {
        format!("{word}s")
    }
}

/// State for the tag-presets dock and its new/edit/delete dialogs.
#[derive(Default)]
pub struct PresetsState {
    pub edit_open: bool,
    /// `None` = new preset, `Some(i)` = editing `settings.tag_presets[i]`.
    pub editing_index: Option<usize>,
    pub name: String,
    pub tags_text: String,
    pub delete_confirm_index: Option<usize>,
}

/// Left dock: named tag groups applicable/removable on the selected
/// image, with Alt+1..Alt+9 toggle shortcuts (Python applies presets to
/// the multi-selection via the list; this port targets the selected
/// image - documented simplification).
pub fn presets_panel(ctx: &egui::Context, app: &mut crate::app::TagGuiApp) {
    let mut state = std::mem::take(&mut app.presets);
    let others_min =
        crate::panels::beside_min_total(ctx, app, "tag_presets", crate::layout::PRESETS_MIN_WIDTH);
    let max_width = crate::layout::side_panel_max_width(ctx.content_rect().width(), others_min);
    egui::SidePanel::left("tag_presets")
        .resizable(true)
        .min_width(crate::layout::PRESETS_MIN_WIDTH.min(max_width))
        .max_width(max_width)
        .default_width(150.0_f32.min(max_width))
        .show(ctx, |ui| {
            ui.heading("Tag Presets");

            // Alt+1..Alt+9: toggle the corresponding preset
            // (main_window.py wires these to `toggle_preset`).
            let typing = ctx.wants_keyboard_input();
            let alt_digit: Option<usize> = if !crate::app::shortcut_actions_allowed(typing) {
                None
            } else {
                ctx.input(|input| {
                    for (digit, key) in [
                        (0usize, Key::Num1),
                        (1, Key::Num2),
                        (2, Key::Num3),
                        (3, Key::Num4),
                        (4, Key::Num5),
                        (5, Key::Num6),
                        (6, Key::Num7),
                        (7, Key::Num8),
                        (8, Key::Num9),
                    ] {
                        if input.modifiers.alt && input.key_pressed(key) {
                            return Some(digit);
                        }
                    }
                    None
                })
            };
            if let Some(digit) = alt_digit {
                if digit < app.settings.tag_presets.len() {
                    queue_toggle(app, digit);
                }
            }

            let mut clicked_apply: Option<usize> = None;
            let mut clicked_edit: Option<usize> = None;
            let mut clicked_delete: Option<usize> = None;
            egui::ScrollArea::vertical().show(ui, |ui| {
                for (index, preset) in app.settings.tag_presets.iter().enumerate() {
                    let row = ui.horizontal(|ui| {
                        let label = format!("{} ({} tags)", preset.name, preset.tags.len());
                        let text = ui.add(egui::Label::new(label).wrap());
                        let edit = ui.small_button("✎").on_hover_text("Edit preset");
                        let delete = ui.small_button("✕").on_hover_text("Delete preset");
                        (text.clicked(), edit.clicked(), delete.clicked())
                    });
                    if row.inner.1 {
                        clicked_edit = Some(index);
                    } else if row.inner.0 {
                        clicked_apply = Some(index);
                    }
                    if row.inner.2 {
                        clicked_delete = Some(index);
                    }
                }
            });
            if let Some(index) = clicked_edit {
                state.editing_index = Some(index);
                state.name = app.settings.tag_presets[index].name.clone();
                state.tags_text = app.settings.tag_presets[index].tags.join(", ");
                state.edit_open = true;
            } else if let Some(index) = clicked_apply {
                queue_toggle(app, index);
            }
            if let Some(index) = clicked_delete {
                state.delete_confirm_index = Some(index);
            }
            if ui.button("New Preset...").clicked() {
                state.editing_index = None;
                state.name.clear();
                state.tags_text.clear();
                state.edit_open = true;
            }
            ui.separator();
            ui.small(
                "Click a preset to add/remove its tags on the selected image(s). \
                 Alt+1…Alt+9 toggles.",
            );
        });

    edit_dialog_ui(ctx, app, &mut state);
    confirmations_ui(ctx, app, &mut state);

    app.presets = state;
}

/// Python `TagPresetsPane.toggle_preset`: remove the preset's tags if the
/// current image already has all of them, otherwise add them.
fn queue_toggle(app: &mut crate::app::TagGuiApp, index: usize) {
    let targets = app.selection_targets();
    if targets.is_empty() {
        app.log("Select an image first.");
        return;
    }
    let tags = app.settings.tag_presets[index].tags.clone();
    let already_applied = targets.iter().all(|&image| {
        tags.iter()
            .all(|tag| app.images[image].tags.iter().any(|t| t == tag))
    });
    if already_applied {
        remove_preset_tags(app, &tags, targets);
    } else {
        add_preset_tags(app, &tags, targets);
    }
}

/// Port of `ImageListModel.add_tags` with `TagInsertMode::Bottom`
/// (undo snapshot + sidecar write per image + filter refresh).
pub fn add_preset_tags(app: &mut crate::app::TagGuiApp, tags: &[String], targets: Vec<usize>) {
    if tags.is_empty() || targets.is_empty() {
        return;
    }
    app.push_undo();
    for &index in &targets {
        let existing = app.images[index].tags.clone();
        let updated = tg_core::insertion::insert_tags(
            &existing,
            tags,
            tg_core::insertion::TagInsertMode::Bottom,
            0,
            None,
        );
        write_image_tags(app, index, updated);
    }
    app.sync_tag_edit();
    app.apply_filter();
    app.log(format!(
        "Added {} {} to {} {}.",
        tags.len(),
        pluralize("tag", tags.len()),
        targets.len(),
        pluralize("image", targets.len())
    ));
}

/// Port of `ImageListModel.remove_tags`.
pub fn remove_preset_tags(app: &mut crate::app::TagGuiApp, tags: &[String], targets: Vec<usize>) {
    if tags.is_empty() || targets.is_empty() {
        return;
    }
    app.push_undo();
    for &index in &targets {
        let updated: Vec<String> = app.images[index]
            .tags
            .iter()
            .filter(|tag| !tags.iter().any(|removed| removed == *tag))
            .cloned()
            .collect();
        write_image_tags(app, index, updated);
    }
    app.sync_tag_edit();
    app.apply_filter();
    app.log(format!(
        "Removed {} {} from {} {}.",
        tags.len(),
        pluralize("tag", tags.len()),
        targets.len(),
        pluralize("image", targets.len())
    ));
}

pub fn write_image_tags(app: &mut crate::app::TagGuiApp, index: usize, tags: Vec<String>) {
    let separator = app.settings.effective_tag_separator();
    if tags != app.images[index].tags {
        let _ = tg_core::sidecar::write_tags(&app.images[index].path, &tags, &separator);
        app.images[index].tags = tags;
    }
}

/// `EditTagPresetDialog` as an egui modal window.
fn edit_dialog_ui(ctx: &egui::Context, app: &mut crate::app::TagGuiApp, state: &mut PresetsState) {
    if !state.edit_open {
        return;
    }
    let mut close = false;
    let title = if state.editing_index.is_some() {
        "Edit Tag Preset"
    } else {
        "New Tag Preset"
    };
    crate::layout::constrain(egui::Window::new(title), ctx, 420.0)
        .collapsible(false)
        .resizable(false)
        .open(&mut close)
        .show(ctx, |ui| {
        egui::ScrollArea::both()
            .auto_shrink([false, true])
            .show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label("Name");
            ui.add(egui::TextEdit::singleline(&mut state.name).desired_width(200.0));
        });
        ui.horizontal(|ui| {
            ui.label("Tags");
            ui.add(
                egui::TextEdit::multiline(&mut state.tags_text)
                    .desired_rows(4)
                    .desired_width(ui.available_width().min(260.0)),
            );
        });
        ui.small("Separate tags with commas or newlines. Escape a comma inside a tag with a backslash (\\,).");
        ui.horizontal(|ui| {
            if ui.button("Save").clicked() {
                let name = state.name.trim().to_string();
                let tags = tg_core::insertion::split_preset_tags(&state.tags_text);
                if !name.is_empty() && !tags.is_empty() {
                    let preset = TagPreset { name, tags };
                    match state.editing_index {
                        Some(index) => app.settings.tag_presets[index] = preset,
                        None => app.settings.tag_presets.push(preset),
                    }
                    persist(app);
                }
                state.edit_open = false;
            }
            if ui.button("Cancel").clicked() {
                state.edit_open = false;
            }
        });
            });
    });
    if close {
        state.edit_open = false;
    }
}

fn confirmations_ui(
    ctx: &egui::Context,
    app: &mut crate::app::TagGuiApp,
    state: &mut PresetsState,
) {
    if let Some(index) = state.delete_confirm_index {
        let name = app
            .settings
            .tag_presets
            .get(index)
            .map(|preset| preset.name.clone())
            .unwrap_or_default();
        crate::layout::constrain(egui::Window::new("Delete Tag Preset"), ctx, 320.0)
            .collapsible(false)
            .resizable(false)
            .show(ctx, |ui| {
                ui.label(format!("Delete the tag preset \"{name}\"?"));
                ui.horizontal(|ui| {
                    if ui.button("Yes").clicked() {
                        app.settings.tag_presets.remove(index);
                        persist(app);
                        state.delete_confirm_index = None;
                    }
                    if ui.button("No").clicked() {
                        state.delete_confirm_index = None;
                    }
                });
            });
    }
}

pub fn persist(app: &mut crate::app::TagGuiApp) {
    let _ = app.settings.save(&tg_core::settings::default_config_path());
}

/// Captioning-profile dropdown row for the Auto-Captioner panel
/// (Python: profile combo + Save/Delete buttons in the captioner dock,
/// `auto_captioner.py::reload_profiles/save_profile/load_profile/delete_profile`).
pub fn profiles_row(ui: &mut Ui, app: &mut crate::app::TagGuiApp) {
    let names: Vec<String> = app.settings.caption_profiles.keys().cloned().collect();
    let mut selected = app.active_profile.clone();
    egui::ComboBox::from_id_salt("caption_profile")
        .selected_text(if selected.is_empty() {
            "(no profile)".to_string()
        } else {
            selected.clone()
        })
        .show_ui(ui, |ui| {
            ui.selectable_value(&mut selected, String::new(), "(none)");
            for name in &names {
                ui.selectable_value(&mut selected, name.clone(), name);
            }
        });
    if selected != app.active_profile {
        if !selected.is_empty() {
            if let Some(profile) = app.settings.caption_profiles.get(&selected).cloned() {
                apply_caption_settings(app, &profile);
                app.log(format!("Loaded captioning profile \"{selected}\"."));
            }
        }
        app.active_profile = selected;
    }
    if ui.button("Save Profile").clicked() {
        app.profile_name_input = app.active_profile.clone();
        app.profile_overwrite_ok = false;
        app.profile_save_prompt_open = true;
    }
    if !app.active_profile.is_empty() && ui.button("Delete").clicked() {
        app.profile_delete_confirm = true;
    }

    if app.profile_save_prompt_open {
        ui.push_id("profile_save", |ui| {
            ui.horizontal(|ui| {
                ui.label("Profile name");
                ui.add(
                    egui::TextEdit::singleline(&mut app.profile_name_input).desired_width(120.0),
                );
                if ui.button("OK").clicked() {
                    let name = app.profile_name_input.trim().to_string();
                    if !name.is_empty() {
                        let exists = app.settings.caption_profiles.contains_key(&name);
                        if !exists || app.profile_overwrite_ok {
                            app.settings
                                .caption_profiles
                                .insert(name.clone(), capture_caption_settings(app));
                            persist(app);
                            app.active_profile = name.clone();
                            app.log(format!("Saved captioning profile \"{name}\"."));
                            app.profile_save_prompt_open = false;
                            app.profile_overwrite_ok = false;
                        } else {
                            app.profile_overwrite_ok = true;
                            app.log(format!(
                                "Profile \"{name}\" exists - press OK again to overwrite."
                            ));
                        }
                    }
                }
                if ui.button("Cancel").clicked() {
                    app.profile_save_prompt_open = false;
                    app.profile_overwrite_ok = false;
                }
            });
        });
    }

    if app.profile_delete_confirm {
        let name = app.active_profile.clone();
        ui.push_id("profile_delete", |ui| {
            ui.horizontal(|ui| {
                ui.label(format!("Delete profile \"{name}\"?"));
                if ui.button("Yes").clicked() {
                    app.settings.caption_profiles.remove(&name);
                    persist(app);
                    app.active_profile.clear();
                    app.profile_delete_confirm = false;
                }
                if ui.button("No").clicked() {
                    app.profile_delete_confirm = false;
                }
            });
        });
    }
}

/// The full current captioner form state, captured/restored by profiles
/// (Python: `get_caption_settings` / `apply_caption_settings`).
pub fn capture_caption_settings(app: &crate::app::TagGuiApp) -> CaptionSettings {
    use crate::app::CaptionBackend;
    CaptionSettings {
        backend: match app.backend {
            CaptionBackend::RemoteApi => "remote".to_string(),
            CaptionBackend::LocalGguf => "local".to_string(),
            CaptionBackend::Vllm => "vllm".to_string(),
            CaptionBackend::WdTagger => "wd_tagger".to_string(),
        },
        api_base_url: app.api_base_url.clone(),
        api_key: app.api_key.clone(),
        api_model_name: app.api_model_name.clone(),
        vllm_model: app.vllm_model.clone(),
        prompt: app.caption_prompt.clone(),
        batch_size: app.batch_size,
        max_tokens: app.max_tokens,
        do_sample: app.do_sample,
        temperature: app.temperature,
        test_run_count: app.test_run_count,
        skip_already_captioned: app.skip_already_captioned,
        caption_position: app.caption_position.as_str().to_string(),
        top_k: app.top_k,
        top_p: app.top_p,
        repetition_penalty: app.repetition_penalty,
        min_new_tokens: app.min_new_tokens,
        disable_thinking: app.disable_thinking,
        keep_thinking: app.keep_thinking,
        local_model_path: app.local_model_path.clone(),
        local_mmproj_path: app.local_mmproj_path.clone(),
        local_gpu_layers: app.local_gpu_layers,
        local_kv_cache_8bit: app.local_kv_cache_8bit,
        image_min_tokens: app.image_min_tokens,
        image_max_tokens: app.image_max_tokens,
        remote_max_side: app.remote_max_side,
        wd_model_path: app.wd_model_path.clone(),
        wd_min_probability: app.wd_min_probability,
        wd_max_tags: app.wd_max_tags,
        wd_tags_to_exclude: app.wd_tags_to_exclude.clone(),
        strip_markdown: app.strip_markdown,
        strip_preamble: app.strip_preamble,
        collapse_whitespace: app.collapse_whitespace,
        join_paragraphs: app.join_paragraphs,
        trigger_word: app.trigger_word.clone(),
        trigger_prepend: app.trigger_prepend,
        validate_captions: app.validate_captions,
        // The Auto-Captioner form has no step picks; chains set them per step.
        input_steps: Vec::new(),
        input_trust: Vec::new(),
    }
}

fn backend_key(backend: crate::app::CaptionBackend) -> &'static str {
    match backend {
        crate::app::CaptionBackend::RemoteApi => "remote",
        crate::app::CaptionBackend::LocalGguf => "local",
        crate::app::CaptionBackend::Vllm => "vllm",
        crate::app::CaptionBackend::WdTagger => "wd_tagger",
    }
}

/// Per-model settings (`CaptionSettingsForm.on_model_changed`): the form
/// already shows the new backend; save the outgoing backend's snapshot
/// (taken with its backend field) and restore the incoming backend's own
/// saved settings, if it has any.
pub fn switch_backend_settings(
    app: &mut crate::app::TagGuiApp,
    previous: crate::app::CaptionBackend,
) {
    let incoming = app.backend;
    app.backend = previous;
    let outgoing = capture_caption_settings(app);
    remember_model_settings(app);
    app.backend = incoming;
    app.settings
        .backend_settings
        .insert(backend_key(previous).to_owned(), outgoing);
    if let Some(saved) = app
        .settings
        .backend_settings
        .get(backend_key(incoming))
        .cloned()
    {
        apply_caption_settings(app, &saved);
    }
}

/// Identify the model the form currently points at: backend plus the
/// model path (local, WD) or server and model name (remote). `None` while
/// no model is chosen yet.
pub fn model_key(app: &crate::app::TagGuiApp) -> Option<String> {
    use crate::app::CaptionBackend;
    let key = match app.backend {
        CaptionBackend::LocalGguf => format!("local:{}", app.local_model_path.trim()),
        CaptionBackend::WdTagger => format!("wd:{}", app.wd_model_path.trim()),
        CaptionBackend::Vllm => format!("vllm:{}", app.vllm_model.trim()),
        CaptionBackend::RemoteApi => format!(
            "remote:{}|{}",
            app.api_base_url.trim().trim_end_matches('/'),
            app.api_model_name.trim()
        ),
    };
    let identity = key.split_once(':').map(|(_, rest)| rest).unwrap_or("");
    (!identity.is_empty() && identity != "|").then_some(key)
}

/// Store the form under the current model's key.
pub fn remember_model_settings(app: &mut crate::app::TagGuiApp) {
    if let Some(key) = model_key(app) {
        let snapshot = capture_caption_settings(app);
        app.settings.model_settings.insert(key, snapshot);
    }
}

/// Apply a model's remembered settings, but keep what identifies the model
/// and what belongs to a single run (backend, server, paths, caption
/// position, skip and test-run options).
fn apply_model_snapshot(app: &mut crate::app::TagGuiApp, saved: &CaptionSettings) {
    let current = capture_caption_settings(app);
    let merged = CaptionSettings {
        backend: current.backend,
        api_base_url: current.api_base_url,
        api_key: current.api_key,
        api_model_name: current.api_model_name,
        vllm_model: current.vllm_model,
        local_model_path: current.local_model_path,
        local_mmproj_path: current.local_mmproj_path,
        wd_model_path: current.wd_model_path,
        caption_position: current.caption_position,
        skip_already_captioned: current.skip_already_captioned,
        test_run_count: current.test_run_count,
        ..saved.clone()
    };
    apply_caption_settings(app, &merged);
}

/// Called every frame: when the chosen model changes, remember the outgoing
/// model's settings and restore the incoming model's, if it has any.
pub fn sync_model_settings(app: &mut crate::app::TagGuiApp) {
    let Some(key) = model_key(app) else {
        return;
    };
    if key == app.model_key {
        return;
    }
    // Only keep the outgoing snapshot when it is a model that really exists
    // (a path to a file, or one that already has saved settings): typing a
    // model name letter by letter must not litter the list with fragments.
    let outgoing = std::mem::replace(&mut app.model_key, key.clone());
    if !outgoing.is_empty() {
        let is_real = app.settings.model_settings.contains_key(&outgoing)
            || outgoing.split_once(':').is_some_and(|(kind, rest)| {
                kind != "remote" && std::path::Path::new(rest).is_file()
            });
        if is_real {
            let snapshot = capture_caption_settings(app);
            app.settings.model_settings.insert(outgoing, snapshot);
        }
    }
    if let Some(saved) = app.settings.model_settings.get(&key).cloned() {
        apply_model_snapshot(app, &saved);
        app.log("Restored the saved settings for this model.");
    }
    persist(app);
}

/// Startup: bring back the form as it was when the app last closed, then
/// the settings remembered for that model.
pub fn restore_startup_form(app: &mut crate::app::TagGuiApp) {
    if let Some(form) = app.settings.last_caption_form.clone() {
        apply_caption_settings(app, &form);
    }
    if let Some(key) = model_key(app) {
        if let Some(saved) = app.settings.model_settings.get(&key).cloned() {
            apply_model_snapshot(app, &saved);
        }
        app.model_key = key;
    }
}

/// Apply a saved profile to the form widgets.
pub fn apply_caption_settings(app: &mut crate::app::TagGuiApp, saved: &CaptionSettings) {
    use crate::app::CaptionBackend;
    app.backend = match saved.backend.as_str() {
        "local" => CaptionBackend::LocalGguf,
        "vllm" => CaptionBackend::Vllm,
        "wd_tagger" => CaptionBackend::WdTagger,
        _ => CaptionBackend::RemoteApi,
    };
    app.api_base_url = saved.api_base_url.clone();
    app.api_key = saved.api_key.clone();
    app.api_model_name = saved.api_model_name.clone();
    app.vllm_model = saved.vllm_model.clone();
    app.caption_prompt = saved.prompt.clone();
    app.batch_size = saved.batch_size;
    app.max_tokens = saved.max_tokens;
    app.do_sample = saved.do_sample;
    app.temperature = saved.temperature;
    app.test_run_count = saved.test_run_count;
    app.skip_already_captioned = saved.skip_already_captioned;
    app.caption_position = tg_core::tags::CaptionPosition::from_str_opt(&saved.caption_position)
        .unwrap_or(app.caption_position);
    app.top_k = saved.top_k;
    app.top_p = saved.top_p;
    app.repetition_penalty = saved.repetition_penalty;
    app.min_new_tokens = saved.min_new_tokens;
    app.disable_thinking = saved.disable_thinking;
    app.keep_thinking = saved.keep_thinking;
    app.local_model_path = saved.local_model_path.clone();
    app.local_mmproj_path = saved.local_mmproj_path.clone();
    app.local_gpu_layers = saved.local_gpu_layers;
    app.local_kv_cache_8bit = saved.local_kv_cache_8bit;
    app.image_min_tokens = saved.image_min_tokens;
    app.image_max_tokens = saved.image_max_tokens;
    app.remote_max_side = saved.remote_max_side;
    app.wd_model_path = saved.wd_model_path.clone();
    app.wd_min_probability = saved.wd_min_probability;
    app.wd_max_tags = saved.wd_max_tags;
    app.wd_tags_to_exclude = saved.wd_tags_to_exclude.clone();
    app.strip_markdown = saved.strip_markdown;
    app.strip_preamble = saved.strip_preamble;
    app.collapse_whitespace = saved.collapse_whitespace;
    app.join_paragraphs = saved.join_paragraphs;
    app.trigger_word = saved.trigger_word.clone();
    app.trigger_prepend = saved.trigger_prepend;
    app.validate_captions = saved.validate_captions;
    // The form now refers to this model on purpose (a profile, a chain step,
    // a backend switch): not a change that should swap in other settings.
    app.model_key = model_key(app).unwrap_or_default();
}

/// Python `auto_captioner.py::apply_generation_preset`: copy the preset's
/// sampling values onto the form. `num_beams`/`length_penalty`/
/// `no_repeat_ngram_size` have no llama.cpp sampler equivalent (documented
/// divergence) and are skipped.
pub fn apply_generation_preset(
    app: &mut crate::app::TagGuiApp,
    preset: &tg_caption::presets::GenerationPreset,
) {
    app.min_new_tokens = preset.min_new_tokens;
    app.max_tokens = preset.max_new_tokens;
    app.do_sample = preset.do_sample;
    app.temperature = preset.temperature;
    app.top_k = preset.top_k;
    app.top_p = preset.top_p;
    app.repetition_penalty = preset.repetition_penalty;
    app.log(format!("Applied generation preset \"{}\".", preset.name));
}

/// Python `auto_captioner.py::apply_load_preset`, restricted to keys the
/// GGUF stack honors: batch size, thinking toggle, and cpu-offload ->
/// zero GPU layers. Quantization/attention knobs are transformers-only
/// (GGUF quant choice lives in the file the user picked).
pub fn apply_load_preset(
    app: &mut crate::app::TagGuiApp,
    preset: &tg_caption::presets::LoadPreset,
) {
    if let Some(batch_size) = preset.batch_size {
        app.batch_size = batch_size;
    }
    if let Some(disable_thinking) = preset.disable_thinking {
        app.disable_thinking = disable_thinking;
    }
    if preset.cpu_offload == Some(true) {
        app.local_gpu_layers = 0;
    }
    app.log(format!("Applied load preset \"{}\".", preset.name));
}

#[cfg(test)]
mod model_memory_tests {
    use super::*;
    use crate::app::{CaptionBackend, TagGuiApp};
    use tg_core::settings::Settings;

    fn local_app(model: &std::path::Path) -> TagGuiApp {
        let mut app = TagGuiApp::new(Settings::default());
        app.backend = CaptionBackend::LocalGguf;
        app.local_model_path = model.to_string_lossy().into_owned();
        app
    }

    #[test]
    fn a_model_gets_its_own_settings_back() {
        let dir = std::env::temp_dir().join(format!("tg-mem-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (a, b) = (dir.join("a.gguf"), dir.join("b.gguf"));
        std::fs::write(&a, b"x").unwrap();
        std::fs::write(&b, b"x").unwrap();
        let mut app = local_app(&a);
        sync_model_settings(&mut app);
        app.caption_prompt = "prompt for A".into();
        app.image_max_tokens = 3000;
        // Switch to model B: A's settings are stored, B starts as it was.
        app.local_model_path = b.to_string_lossy().into_owned();
        sync_model_settings(&mut app);
        assert_eq!(app.caption_prompt, "prompt for A");
        app.caption_prompt = "prompt for B".into();
        app.image_max_tokens = 4096;
        // Back to A: its own values return, paths stay as chosen.
        app.local_model_path = a.to_string_lossy().into_owned();
        sync_model_settings(&mut app);
        assert_eq!(app.caption_prompt, "prompt for A");
        assert_eq!(app.image_max_tokens, 3000);
        assert!(app.local_model_path.ends_with("a.gguf"));
        app.local_model_path = b.to_string_lossy().into_owned();
        sync_model_settings(&mut app);
        assert_eq!(app.caption_prompt, "prompt for B");
        assert_eq!(app.image_max_tokens, 4096);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn output_cleanup_settings_round_trip() {
        let mut app = TagGuiApp::new(Settings::default());
        app.strip_markdown = false;
        app.strip_preamble = false;
        app.collapse_whitespace = false;
        app.join_paragraphs = true;
        app.trigger_word = "ohwx".into();
        app.trigger_prepend = false;
        app.validate_captions = false;
        let snapshot = capture_caption_settings(&app);
        assert!(!snapshot.strip_markdown);
        assert!(snapshot.join_paragraphs);
        assert_eq!(snapshot.trigger_word, "ohwx");
        assert!(!snapshot.validate_captions);
        let mut fresh = TagGuiApp::new(Settings::default());
        apply_caption_settings(&mut fresh, &snapshot);
        assert!(!fresh.strip_markdown);
        assert!(!fresh.strip_preamble);
        assert!(!fresh.collapse_whitespace);
        assert!(fresh.join_paragraphs);
        assert_eq!(fresh.trigger_word, "ohwx");
        assert!(!fresh.trigger_prepend);
        assert!(!fresh.validate_captions);
    }

    #[test]
    fn model_key_needs_a_chosen_model() {
        let mut app = TagGuiApp::new(Settings::default());
        app.backend = CaptionBackend::LocalGguf;
        assert_eq!(model_key(&app), None);
        app.backend = CaptionBackend::RemoteApi;
        // A server with the model left blank ("detect") is still one model.
        app.api_model_name = String::new();
        assert!(model_key(&app).unwrap().ends_with('|'));
        app.api_base_url = String::new();
        assert_eq!(model_key(&app), None);
        app.api_base_url = "http://127.0.0.1:8000/v1/".into();
        app.api_model_name = "qwen".into();
        assert_eq!(
            model_key(&app).unwrap(),
            "remote:http://127.0.0.1:8000/v1|qwen"
        );
    }
}
