//! Panel layout, mirroring the Python app's docks: image list (left),
//! image viewer (center), tag editor + Auto-Captioner (right).

use std::ops::Range;

use egui::{Color32, Vec2};

use crate::app::TagGuiApp;
use crate::layout::{SideTab, TinyTab};

mod image_list;
mod viewer;
mod windows;

pub use self::image_list::*;
pub use self::viewer::*;
pub use self::windows::*;

/// A settings label that explains itself on hover.
fn hint_label(ui: &mut egui::Ui, text: &str, tip: &str) {
    ui.add(egui::Label::new(text).sense(egui::Sense::hover()))
        .on_hover_text(tip);
}

/// The secondary top-bar actions. They sit inline on wide windows and go
/// into one "Tools" menu on narrow ones; both use [`run_tool`].
#[derive(Clone, Copy)]
enum ToolAction {
    Convert,
    Logs,
    Health,
    Duplicates,
    Review,
    Compare,
}

const TOOL_ACTIONS: [ToolAction; 6] = [
    ToolAction::Convert,
    ToolAction::Logs,
    ToolAction::Health,
    ToolAction::Duplicates,
    ToolAction::Review,
    ToolAction::Compare,
];

impl ToolAction {
    fn label(self) -> &'static str {
        match self {
            Self::Convert => "Convert Images...",
            Self::Logs => "Open logs",
            Self::Health => "Health...",
            Self::Duplicates => "Duplicates...",
            Self::Review => "Review...",
            Self::Compare => "Compare Prompts...",
        }
    }

    fn hover(self) -> String {
        match self {
            Self::Convert => "Batch-convert images to another format.".to_owned(),
            Self::Logs => crate::logging::log_dir().display().to_string(),
            Self::Health => "Report possible dataset problems (missing captions, tag counts, small or odd-shaped images). Changes nothing.".to_owned(),
            Self::Duplicates => "Find near-duplicate images by comparing their appearance. Changes nothing.".to_owned(),
            Self::Review => "Step through the images one by one, approving or flagging their captions. Changes nothing.".to_owned(),
            Self::Compare => "Caption the same images with two prompts and compare the results.".to_owned(),
        }
    }
}

/// Runs a secondary top-bar action.
fn run_tool(app: &mut TagGuiApp, action: ToolAction) {
    match action {
        ToolAction::Convert => crate::convert::open(app),
        ToolAction::Logs => crate::logging::open_log_dir(),
        ToolAction::Health => app.health_open = true,
        ToolAction::Duplicates => app.dupes_open = true,
        ToolAction::Review => app.review_open = true,
        ToolAction::Compare => crate::compare::open(app),
    }
}

/// The width a side panel had at the end of the last frame, if it has been
/// shown before.
fn last_panel_width(ctx: &egui::Context, id: &str) -> Option<f32> {
    egui::containers::panel::PanelState::load(ctx, egui::Id::new(id))
        .map(|state| state.rect.width())
}

/// The central panel's frame takes 8 points on each side, which the viewer's
/// minimum width does not count; the compact layout reserves it.
const CENTRAL_FRAME_MARGINS: f32 = 16.0;

/// The minimum total width of the side panels other than `own` (the panel
/// with id `own_id` and minimum `own_min`). In the compact layout the image
/// list and the tabbed panel count at the width they had last frame, since
/// either may have been dragged wider; the wide layout uses the minimums.
pub fn beside_min_total(ctx: &egui::Context, app: &TagGuiApp, own_id: &str, own_min: f32) -> f32 {
    let plan = &app.panel_plan;
    let mut total = crate::layout::plan_side_min_total(plan) - own_min;
    if plan.tabbed_right {
        let (other, other_min) = match own_id {
            "image_list" => ("right_tabs", crate::layout::CAPTIONER_MIN_WIDTH),
            "right_tabs" => ("image_list", crate::layout::IMAGE_LIST_MIN_WIDTH),
            _ => return total,
        };
        let actual = last_panel_width(ctx, other).unwrap_or(other_min);
        total += actual.max(other_min) - other_min + CENTRAL_FRAME_MARGINS;
    }
    total
}

/// Makes `tab` the visible tab when a right-hand panel is switched on in
/// the compact or tiny layout, so the panel just turned on is the one shown.
fn focus_side_tab(app: &mut TagGuiApp, tab: SideTab) {
    use crate::layout::LayoutMode;
    match app.layout_mode {
        LayoutMode::Wide => {}
        LayoutMode::Compact => app.side_tab = tab,
        LayoutMode::Tiny => {
            app.tiny_tab = match tab {
                SideTab::Tags => TinyTab::Tags,
                SideTab::Caption => TinyTab::Caption,
            };
        }
    }
}

/// Top bar: folder opening, the filter input, and counters. Narrow windows
/// move the secondary tools into a "Tools" menu and drop the folder path.
pub fn top_bar(ctx: &egui::Context, app: &mut TagGuiApp) {
    let width = ctx.content_rect().width();
    let inline_tools = crate::layout::tools_inline(width);
    let full_width = width >= crate::layout::TOP_BAR_FULL_MIN_WIDTH;
    egui::TopBottomPanel::top("top_bar").show(ctx, |ui| {
        ui.horizontal(|ui| {
            if ui
                .button("Open Folder...")
                .on_hover_text(
                    "Open a folder of images (you can also drop a folder onto the window).",
                )
                .clicked()
            {
                if let Some(folder) = rfd::FileDialog::new().pick_folder() {
                    app.open_folder(folder);
                }
            }
            let recent = app.settings.recent_folders.clone();
            ui.add_enabled_ui(!recent.is_empty(), |ui| {
                ui.menu_button("Recent", |ui| {
                    for folder in &recent {
                        if ui.button(folder).clicked() {
                            app.open_folder(std::path::PathBuf::from(folder));
                            ui.close();
                        }
                    }
                });
            });
            ui.menu_button("View", |ui| {
                if app.layout_mode != crate::layout::LayoutMode::Wide {
                    ui.weak("Compact layout: panels share space; tabs switch between them");
                    ui.separator();
                }
                // Labels note panels that are switched on but hidden by the
                // responsive layout. Tiny mode reaches every panel via tabs.
                let plan = app.panel_plan;
                let tiny = app.layout_mode == crate::layout::LayoutMode::Tiny;
                let note = |visible: bool, on: bool| {
                    if tiny {
                        ""
                    } else {
                        crate::layout::hidden_note(visible, on)
                    }
                };
                let presets_note = note(plan.presets, app.show_presets);
                ui.checkbox(&mut app.show_presets, format!("Tag presets{presets_note}"));
                let tags_note = note(plan.tags_panel || plan.tabbed_right, app.show_tags);
                let tags = ui.checkbox(&mut app.show_tags, format!("Tag editor{tags_note}"));
                if tags.changed() && app.show_tags {
                    focus_side_tab(app, SideTab::Tags);
                }
                let captioner_note = note(
                    plan.captioner_panel || plan.tabbed_right,
                    app.show_captioner,
                );
                let captioner = ui.checkbox(
                    &mut app.show_captioner,
                    format!("Auto-captioner{captioner_note}"),
                );
                if captioner.changed() && app.show_captioner {
                    focus_side_tab(app, SideTab::Caption);
                }
                let dataset_note = note(plan.extras, app.show_dataset);
                ui.checkbox(
                    &mut app.show_dataset,
                    format!("Dataset statistics{dataset_note}"),
                );
                ui.separator();
                if ui.button("Show all panels").clicked() {
                    app.show_presets = true;
                    app.show_tags = true;
                    app.show_captioner = true;
                    app.show_dataset = true;
                    ui.close();
                }
                ui.separator();
                if ui
                    .button("Reset layout")
                    .on_hover_text(
                        "Show all panels again, and forget the remembered panel sizes and window positions.",
                    )
                    .clicked()
                {
                    app.show_presets = true;
                    app.show_tags = true;
                    app.show_captioner = true;
                    app.show_dataset = true;
                    ui.ctx().memory_mut(|memory| memory.reset_areas());
                    // Forget the remembered size of each resizable panel, by
                    // its id. Other stored data is left alone.
                    const RESIZABLE_PANELS: [&str; 7] = [
                        "tag_presets",
                        "image_list",
                        "tag_editor",
                        "auto_captioner",
                        "right_tabs",
                        "extras",
                        "log",
                    ];
                    ui.ctx().data_mut(|data| {
                        for name in RESIZABLE_PANELS {
                            data.remove::<egui::containers::panel::PanelState>(egui::Id::new(
                                name,
                            ));
                        }
                    });
                    app.side_tab = SideTab::default();
                    app.tiny_tab = TinyTab::default();
                    app.log("Layout reset.");
                    ui.close();
                }
            });
            if ui
                .button("Settings...")
                .on_hover_text("Application settings.")
                .clicked()
            {
                app.settings_open = true;
            }
            if inline_tools {
                for action in TOOL_ACTIONS {
                    if ui
                        .button(action.label())
                        .on_hover_text(action.hover())
                        .clicked()
                    {
                        run_tool(app, action);
                    }
                }
            } else {
                ui.menu_button("Tools", |ui| {
                    for action in TOOL_ACTIONS {
                        if ui
                            .button(action.label())
                            .on_hover_text(action.hover())
                            .clicked()
                        {
                            run_tool(app, action);
                            ui.close();
                        }
                    }
                });
            }
            let filter_response = ui.add(
                egui::TextEdit::singleline(&mut app.filter_text)
                    .hint_text("Filter images (e.g. tags:>3 AND ext:png)")
                    .desired_width(crate::layout::filter_width(width)),
            );
            if std::mem::take(&mut app.focus_filter) {
                filter_response.request_focus();
            }
            if filter_response.changed() {
                app.apply_filter();
            }
            if !app.filter_text.is_empty() && ui.small_button("Clear").clicked() {
                app.filter_text.clear();
                app.apply_filter();
            }
            ui.separator();
            let total = app.images.len();
            let visible = app.visible_indices.len();
            let counter = if full_width {
                format!("{visible} / {total} images")
            } else {
                format!("{visible} / {total}")
            };
            let folder_text = app
                .folder
                .as_ref()
                .map(|folder| folder.display().to_string());
            let counter_response = ui.add(egui::Label::new(counter).sense(egui::Sense::hover()));
            if let Some(full) = &folder_text {
                counter_response.on_hover_text(full);
            }
            if let (true, Some(full)) = (full_width, folder_text) {
                ui.add(
                    egui::Label::new(full.as_str())
                        .truncate()
                        .sense(egui::Sense::hover()),
                )
                .on_hover_text(full);
            }
        });
    });
}

/// Right panel: the tag editor for the selected image.
pub fn tag_editor(ctx: &egui::Context, app: &mut TagGuiApp) {
    let others_min = beside_min_total(ctx, app, "tag_editor", crate::layout::TAG_EDITOR_MIN_WIDTH);
    let max_width = crate::layout::side_panel_max_width(ctx.content_rect().width(), others_min);
    egui::SidePanel::right("tag_editor")
        .resizable(true)
        .default_width(300.0_f32.min(max_width))
        .min_width(crate::layout::TAG_EDITOR_MIN_WIDTH.min(max_width))
        .max_width(max_width)
        .show(ctx, |ui| tag_editor_body(ui, app));
}

/// The tag editor's contents, shared by the side panel and the tabs.
pub fn tag_editor_body(ui: &mut egui::Ui, app: &mut TagGuiApp) {
    ui.heading("Tags");
    if app.selected.is_none() {
        ui.label("No image selected.");
        return;
    }
    // The whole editor scrolls, so a long caption can never push the tag
    // list, token counter or hints out of reach.
    egui::ScrollArea::vertical()
        .id_salt("tag_editor_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| tag_editor_inner(ui, app));
}

fn tag_editor_inner(ui: &mut egui::Ui, app: &mut TagGuiApp) {
    // Commit on change (the Python app writes on every change);
    // the parse handles separator splitting and trimming.
    // The caption box scrolls on its own beyond ~45% of the panel height
    // so the tag list below it stays visible.
    let box_height = (ui.available_height() * 0.45).max(120.0);
    let changed = egui::ScrollArea::vertical()
        .id_salt("caption_text_scroll")
        .max_height(box_height)
        .auto_shrink([false, true])
        .show(ui, |ui| {
            ui.add(
                egui::TextEdit::multiline(&mut app.tag_edit_text)
                    .desired_rows(6)
                    .desired_width(f32::INFINITY),
            )
            .changed()
        })
        .inner;
    if changed {
        app.commit_tag_edit();
    }
    // Danbooru autocomplete (Python app's tag autocomplete).
    let mut extras = std::mem::take(&mut app.extras);
    let clicked = crate::extras::autocomplete_popup(ui, app, &mut extras);
    app.extras = extras;
    if clicked {
        app.commit_tag_edit();
    }
    ui.separator();
    crate::tag_list::tag_list_ui(ui, app);
    ui.separator();
    let tag_count = app
        .selected
        .and_then(|index| app.images.get(index))
        .map(|image| image.tags.len())
        .unwrap_or(0);
    if app.token_counter.is_none() {
        app.token_counter = tg_core::filter::TokenCounter::bundled().ok();
    }
    if let (Some(counter), Some(index)) = (&app.token_counter, app.selected) {
        let caption = app.images[index]
            .tags
            .join(&app.settings.effective_tag_separator());
        let tokens = counter.token_count(&caption);
        let text = format!("{tokens} / {} tokens", tg_core::stats::MAX_TOKEN_COUNT);
        if tokens > tg_core::stats::MAX_TOKEN_COUNT {
            ui.colored_label(ui.visuals().error_fg_color, text);
        } else {
            ui.label(text);
        }
    }
    ui.label(format!(
        "{tag_count} tags - saved to the .txt sidecar \
                on every change. Up/Down switches images, Ctrl+Z undoes."
    ));
}

/// The failed captions of the last run: retry, copy, and a scrollable list
/// where clicking a row selects its image.
fn failures_list(ui: &mut egui::Ui, app: &mut TagGuiApp) {
    let mut retry = false;
    let mut select: Option<usize> = None;
    egui::CollapsingHeader::new(format!("{} failed", app.caption_failures.len()))
        .default_open(true)
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                let retry_button =
                    ui.add_enabled(!app.caption_running, egui::Button::new("Retry failed"));
                retry = retry_button.clicked();
                if ui.button("Copy errors").clicked() {
                    let text = app
                        .caption_failures
                        .iter()
                        .map(|failure| format!("{}: {}", failure.name, failure.error))
                        .collect::<Vec<_>>()
                        .join("\n");
                    ui.ctx().copy_text(text);
                }
            });
            egui::ScrollArea::vertical()
                .max_height(160.0)
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    for failure in &app.caption_failures {
                        let text = egui::RichText::new(format!(
                            "Error: {}: {}",
                            failure.name, failure.error
                        ))
                        .color(ui.visuals().error_fg_color);
                        let response = ui
                            .add(egui::Button::selectable(false, text))
                            .on_hover_text(failure.error.as_str());
                        if let (true, Some(index)) = (response.clicked(), failure.index) {
                            select = Some(index);
                        }
                    }
                });
        });
    if retry {
        app.retry_failed_captions();
    }
    if let Some(index) = select {
        app.select(index);
    }
}

/// Right panel (below tags): the Auto-Captioner with backend selection,
/// per-backend settings, and a model downloader.
pub fn captioner(ctx: &egui::Context, app: &mut TagGuiApp) {
    let others_min = beside_min_total(
        ctx,
        app,
        "auto_captioner",
        crate::layout::CAPTIONER_MIN_WIDTH,
    );
    let max_width = crate::layout::side_panel_max_width(ctx.content_rect().width(), others_min);
    egui::SidePanel::right("auto_captioner")
        .resizable(true)
        .default_width(320.0_f32.min(max_width))
        .min_width(crate::layout::CAPTIONER_MIN_WIDTH.min(max_width))
        .max_width(max_width)
        .show(ctx, |ui| captioner_body(ui, app));
}

/// The Auto-Captioner's contents, shared by the side panel and the tabs.
pub fn captioner_body(ui: &mut egui::Ui, app: &mut TagGuiApp) {
    // Start/Stop and progress stay pinned at the bottom so they are
    // always reachable however long the settings above get.
    egui::TopBottomPanel::bottom("caption_run").show_inside(ui, |ui| {
        ui.add_space(4.0);
        run_controls(ui, app);
        if !app.caption_failures.is_empty() {
            ui.separator();
            failures_list(ui, app);
        }
        ui.add_space(4.0);
    });
    egui::ScrollArea::vertical()
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.heading("Auto-Captioner");
            crate::presets::profiles_row(ui, app);
            ui.horizontal(|ui| {
                // Python refuses to open the chain dialog while a normal
                // captioning run shares the model cache.
                let response =
                    ui.add_enabled(!app.caption_running, egui::Button::new("Model Chains..."));
                if response.clicked() {
                    crate::chains::open(app);
                }
                let ai_response = ui.add_enabled(
                    !app.caption_running && !app.chain.running,
                    egui::Button::new("AI Compare..."),
                );
                if ai_response.clicked() {
                    crate::ai_compare::open(app);
                }
            });
            // GPU status line.
            let build_backend = tg_caption::gpu::gpu_backend();
            let nvidia_count = app.gpus.iter().filter(|gpu| gpu.is_nvidia).count();
            let status = if nvidia_count > 0 && build_backend == "cuda" {
                format!(
                    "GPU: {} - build: CUDA (offloaded)",
                    app.gpus
                        .iter()
                        .filter(|gpu| gpu.is_nvidia)
                        .map(|gpu| match gpu.vram_mb {
                            Some(vram) => {
                                format!("{} ({} MiB)", gpu.name, vram)
                            }
                            None => gpu.name.clone(),
                        })
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            } else if nvidia_count > 0 {
                "GPU detected, but this build is CPU-only. Re-run \
                 install.bat for a CUDA build."
                    .to_string()
            } else if !app.gpus.is_empty() {
                format!(
                    "GPUs: {} - build: {build_backend}",
                    app.gpus
                        .iter()
                        .map(|gpu| gpu.name.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            } else {
                format!("No GPU detected - build: {build_backend}")
            };
            ui.small(status);
            let previous_backend = app.backend;
            egui::ComboBox::from_id_salt("backend")
                .selected_text(app.backend.as_str())
                .show_ui(ui, |ui| {
                    for backend in [
                        crate::app::CaptionBackend::RemoteApi,
                        crate::app::CaptionBackend::LocalGguf,
                        crate::app::CaptionBackend::Vllm,
                        crate::app::CaptionBackend::WdTagger,
                    ] {
                        ui.selectable_value(&mut app.backend, backend, backend.as_str());
                    }
                });
            if app.backend != previous_backend {
                crate::presets::switch_backend_settings(app, previous_backend);
            }
            ui.separator();
            match app.backend {
                crate::app::CaptionBackend::RemoteApi => {
                    remote_api_settings(ui, app);
                    crate::vllm_server::panel(ui, app);
                }
                crate::app::CaptionBackend::Vllm => {
                    vllm_settings(ui, app);
                }
                crate::app::CaptionBackend::LocalGguf => {
                    local_gguf_settings(ui, app);
                }
                crate::app::CaptionBackend::WdTagger => {
                    wd_tagger_settings(ui, app);
                }
            }
            ui.separator();
            model_manager(ui, app);
        });
}

/// Compact layout: one right-hand panel holding the tag editor and the
/// Auto-Captioner as tabs, so both fit beside the image list and viewer.
pub fn tabbed_right_panel(ctx: &egui::Context, app: &mut TagGuiApp) {
    let others_min = beside_min_total(ctx, app, "right_tabs", crate::layout::CAPTIONER_MIN_WIDTH);
    let max_width = crate::layout::side_panel_max_width(ctx.content_rect().width(), others_min);
    egui::SidePanel::right("right_tabs")
        .resizable(true)
        .default_width(340.0_f32.min(max_width))
        .min_width(260.0_f32.min(max_width))
        .max_width(max_width)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.selectable_value(&mut app.side_tab, SideTab::Tags, "Tags");
                ui.selectable_value(&mut app.side_tab, SideTab::Caption, "Auto-Captioner");
            });
            ui.separator();
            match app.side_tab {
                SideTab::Tags => tag_editor_body(ui, app),
                // The captioner scrolls its own settings and pins its run
                // controls, so it is not wrapped in a scroll area.
                SideTab::Caption => captioner_body(ui, app),
            }
        });
}

/// Tiny layout: a tab strip above one page at a time, filling the window.
pub fn tiny_layout(ctx: &egui::Context, app: &mut TagGuiApp) {
    egui::TopBottomPanel::top("tiny_tabs").show(ctx, |ui| {
        ui.horizontal(|ui| {
            let tabs = [
                (TinyTab::Viewer, "Viewer", "The selected image."),
                (TinyTab::Images, "Images", "The image list."),
                (
                    TinyTab::Tags,
                    "Tags",
                    "The tag editor for the selected image.",
                ),
                (TinyTab::Caption, "Caption", "The Auto-Captioner."),
            ];
            for (tab, label, tip) in tabs {
                ui.selectable_value(&mut app.tiny_tab, tab, label)
                    .on_hover_text(tip);
            }
        });
    });
    egui::CentralPanel::default().show(ctx, |ui| match app.tiny_tab {
        // The viewer and the image list manage their own sizing and scrolling.
        TinyTab::Viewer => viewer_body(ui, app),
        TinyTab::Images => image_list_body(ui, app),
        TinyTab::Tags => tag_editor_body(ui, app),
        TinyTab::Caption => captioner_body(ui, app),
    });
}

fn remote_api_settings(ui: &mut egui::Ui, app: &mut TagGuiApp) {
    egui::Grid::new("remote_settings").show(ui, |ui| {
        hint_label(ui, "Server URL", "Base URL of an OpenAI-compatible server (vLLM, SGLang, llama-server...), e.g. http://127.0.0.1:8000/v1.");
        ui.add(egui::TextEdit::singleline(&mut app.api_base_url));
        ui.end_row();
        hint_label(ui, "API key", "Only needed if the server requires one. Stored in your settings file.");
        ui.add(egui::TextEdit::singleline(&mut app.api_key).password(true));
        ui.end_row();
        hint_label(ui, "Model (blank = detect)", "Model name sent to the server. Leave blank to use the first model the server reports.");
        ui.add(egui::TextEdit::singleline(&mut app.api_model_name));
        ui.end_row();
        server_request_rows(ui, app);
        generation_grid(ui, app);
    });
    sampling_section(ui, app);
    output_cleanup_section(ui, app);
}

fn server_request_rows(ui: &mut egui::Ui, app: &mut TagGuiApp) {
    hint_label(
        ui,
        "Parallel requests",
        "How many images are sent to the server at once. vLLM and llama-server with several slots get faster with more (try 8 or 16); lower it if the server runs out of memory.",
    );
    ui.add(egui::DragValue::new(&mut app.batch_size).range(1..=64));
    ui.end_row();
    hint_label(
        ui,
        "Max image side (px)",
        "Shrink the longest side of each image to this many pixels before sending it to the server (0 = send the original). Lowers upload size; the server still applies its own limits.",
    );
    ui.add(
        egui::DragValue::new(&mut app.remote_max_side)
            .range(0..=8192)
            .speed(16),
    );
    ui.end_row();
}

/// The "vLLM (this PC)" backend: just a model; the app runs the server.
fn vllm_settings(ui: &mut egui::Ui, app: &mut TagGuiApp) {
    if let Some(status) = crate::vllm_managed::starting_status() {
        ui.colored_label(egui::Color32::YELLOW, status);
    }
    egui::Grid::new("vllm_backend_settings").show(ui, |ui| {
        hint_label(
            ui,
            "Model",
            "A Hugging Face model in its normal (not GGUF) format. vLLM downloads it on first use.",
        );
        ui.add(
            egui::TextEdit::singleline(&mut app.vllm_model).hint_text("Qwen/Qwen3-VL-4B-Instruct"),
        );
        ui.end_row();
        server_request_rows(ui, app);
        generation_grid(ui, app);
    });
    egui::CollapsingHeader::new("vLLM setup")
        .default_open(false)
        .show(ui, |ui| {
            let v = &mut app.settings.vllm;
            egui::Grid::new("vllm_backend_setup").show(ui, |ui| {
                hint_label(ui, "Launcher", "Leave as `vllm`: on Windows the app then finds vLLM inside WSL (~/vllm or ~/.ndforge/vllm). Or give the full command, e.g. wsl -d Ubuntu /home/you/env/bin/vllm");
                ui.add(egui::TextEdit::singleline(&mut v.command));
                ui.end_row();
                hint_label(ui, "Port", "Local port the server uses.");
                ui.add(egui::DragValue::new(&mut v.port).range(1..=65535));
                ui.end_row();
                hint_label(ui, "GPU memory use", "Share of the card's memory vLLM may take. Lower it if it fails to start.");
                ui.add(egui::Slider::new(&mut v.gpu_memory_utilization, 0.1..=1.0));
                ui.end_row();
                hint_label(ui, "Max model length", "0 = the model's own. Lower it (e.g. 8192) if the model does not fit in memory.");
                ui.add(egui::DragValue::new(&mut v.max_model_len).speed(256));
                ui.end_row();
                hint_label(ui, "Extra arguments", "Added to `vllm serve`.");
                ui.add(egui::TextEdit::singleline(&mut v.extra_args));
                ui.end_row();
            });
        });
    sampling_section(ui, app);
    output_cleanup_section(ui, app);
}

/// Collapsible advanced generation parameters.
fn sampling_section(ui: &mut egui::Ui, app: &mut TagGuiApp) {
    egui::CollapsingHeader::new("Generation parameters")
        .default_open(false)
        .show(ui, |ui| {
            egui::Grid::new("sampling_settings").show(ui, |ui| sampling_grid(ui, app));
        });
}

/// Collapsible cleanup of the model's reply before it is saved as a caption
/// (language-model backends only; the WD tagger never shows it).
fn output_cleanup_section(ui: &mut egui::Ui, app: &mut TagGuiApp) {
    egui::CollapsingHeader::new("Output cleanup")
        .default_open(false)
        .show(ui, |ui| {
            egui::Grid::new("output_cleanup_settings").show(ui, |ui| {
                hint_label(
                    ui,
                    "Markdown",
                    "Models often wrap captions in markdown. Removes **bold**, __underline__, # headings, - and * bullets and ``` fences; the words are kept.",
                );
                ui.checkbox(&mut app.strip_markdown, "Strip markdown (bold, headings, bullets)");
                ui.end_row();
                hint_label(
                    ui,
                    "Preamble",
                    "Drops a chatty first line such as \"Here is the caption:\" when a caption follows it.",
                );
                ui.checkbox(&mut app.strip_preamble, "Strip 'Here is the caption:' preambles");
                ui.end_row();
                hint_label(
                    ui,
                    "Whitespace",
                    "Removes trailing spaces, squeezes repeated spaces and extra blank lines, and trims the caption's ends.",
                );
                ui.checkbox(&mut app.collapse_whitespace, "Tidy whitespace");
                ui.end_row();
                hint_label(
                    ui,
                    "Join paragraphs",
                    "Detailed templates answer in several paragraphs. This saves them as a single line instead. Off by default so files stay identical to the Python TagGUI.",
                );
                ui.checkbox(&mut app.join_paragraphs, "Join paragraphs into one line");
                ui.end_row();
                hint_label(
                    ui,
                    "Trigger word",
                    "A word every caption should start or end with, such as a LoRA trigger word. Added only if the caption does not already have it. Empty captions get no trigger word.",
                );
                ui.add(
                    egui::TextEdit::singleline(&mut app.trigger_word)
                        .hint_text("optional, e.g. a LoRA trigger"),
                );
                ui.end_row();
                hint_label(
                    ui,
                    "Trigger position",
                    "Where the trigger word goes. Needs a trigger word.",
                );
                let has_trigger = !app.trigger_word.trim().is_empty();
                ui.add_enabled_ui(has_trigger, |ui| {
                    ui.checkbox(
                        &mut app.trigger_prepend,
                        "Put trigger word first (otherwise last)",
                    );
                });
                ui.end_row();
                hint_label(
                    ui,
                    "Refusals",
                    "Model replies such as \"I'm sorry, I cannot...\" and empty or very short captions.",
                );
                ui.checkbox(
                    &mut app.validate_captions,
                    "Skip captions that look like refusals or are empty",
                )
                .on_hover_text(
                    "Such captions are reported as failures and not saved, so they never overwrite a good caption. Use Retry failed afterwards.",
                );
                ui.end_row();
            });
        });
}

/// Target image-generation models of the prompt template library
/// (`PROMPT_TEMPLATE_MODELS`, in Python's order).
pub const TEMPLATE_MODELS: [&str; 6] = [
    "SDXL",
    "Flux.1",
    "Flux.2",
    "Z-Image",
    "Krea 2 Turbo",
    "Anima",
];

/// `insert_prompt_template`: template for model + purpose, plus the
/// captioning-model suffix when one is chosen.
pub fn build_template_prompt(model: &str, purpose: &str, captioner: &str) -> Option<String> {
    let template = tg_caption::prompt_templates::prompt_template(model, purpose)?;
    Some(
        match tg_caption::prompt_templates::captioner_suffix(captioner) {
            Some(suffix) => format!("{template} {suffix}"),
            None => template.to_owned(),
        },
    )
}

fn index_of(list: &[&str], name: &str) -> usize {
    list.iter().position(|item| *item == name).unwrap_or(0)
}

/// The saved picker choices as list indexes (unknown or empty names fall back
/// to the first entry).
pub fn template_pick_from_settings(
    settings: &tg_core::settings::Settings,
) -> (usize, usize, usize) {
    use tg_caption::prompt_templates::{CAPTIONERS, PURPOSES};
    (
        index_of(&TEMPLATE_MODELS, &settings.template_model),
        index_of(&PURPOSES, &settings.template_purpose),
        index_of(&CAPTIONERS, &settings.template_captioner),
    )
}

/// Remember the picker choices (shared by the Auto-Captioner and the chain
/// editor) and save them when they changed.
pub fn store_template_pick(app: &mut TagGuiApp, pick: (usize, usize, usize)) {
    use tg_caption::prompt_templates::{CAPTIONERS, PURPOSES};
    app.template_pick = pick;
    let names = (
        TEMPLATE_MODELS[pick.0].to_string(),
        PURPOSES[pick.1].to_string(),
        CAPTIONERS[pick.2].to_string(),
    );
    let saved = (
        app.settings.template_model.clone(),
        app.settings.template_purpose.clone(),
        app.settings.template_captioner.clone(),
    );
    if names != saved {
        (
            app.settings.template_model,
            app.settings.template_purpose,
            app.settings.template_captioner,
        ) = names;
        crate::presets::persist(app);
    }
}

fn prompt_template_picker(ui: &mut egui::Ui, app: &mut TagGuiApp) {
    use tg_caption::prompt_templates::{CAPTIONERS, PURPOSES};
    let (mut model, mut purpose, mut captioner) = app.template_pick;
    egui::ComboBox::from_id_salt("tpl_model")
        .selected_text(TEMPLATE_MODELS[model])
        .show_ui(ui, |ui| {
            for (i, name) in TEMPLATE_MODELS.iter().enumerate() {
                ui.selectable_value(&mut model, i, *name);
            }
        });
    egui::ComboBox::from_id_salt("tpl_purpose")
        .selected_text(PURPOSES[purpose])
        .show_ui(ui, |ui| {
            // Two groups: the short everyday purposes, then the long-form
            // "Detailed ..." ones.
            for (heading, detailed) in [("Basic", false), ("Detailed", true)] {
                ui.label(egui::RichText::new(heading).weak().small());
                for (i, name) in PURPOSES.iter().enumerate() {
                    if name.starts_with("Detailed") == detailed {
                        ui.selectable_value(&mut purpose, i, *name);
                    }
                }
                if !detailed {
                    ui.separator();
                }
            }
        });
    egui::ComboBox::from_id_salt("tpl_captioner")
        .selected_text(CAPTIONERS[captioner])
        .show_ui(ui, |ui| {
            for (i, name) in CAPTIONERS.iter().enumerate() {
                ui.selectable_value(&mut captioner, i, *name);
            }
        });
    store_template_pick(app, (model, purpose, captioner));
    if ui.button("Insert prompt template").clicked() {
        if let Some(prompt) = build_template_prompt(
            TEMPLATE_MODELS[model],
            PURPOSES[purpose],
            CAPTIONERS[captioner],
        ) {
            app.caption_prompt = prompt;
            // The long-form templates write several paragraphs; the usual
            // 300-token limit would cut them off mid-sentence.
            if PURPOSES[purpose].starts_with("Detailed") && app.max_tokens < 1024 {
                app.max_tokens = 1024;
                app.log("Max tokens raised to 1024 for a detailed template.");
            }
        }
    }
}

fn generation_grid(ui: &mut egui::Ui, app: &mut TagGuiApp) {
    hint_label(
        ui,
        "Prompt",
        "The instruction sent to the model together with each image.",
    );
    ui.add(egui::TextEdit::multiline(&mut app.caption_prompt).desired_rows(3));
    ui.end_row();
    hint_label(
        ui,
        "Prompt template",
        "Pick a ready-made prompt for a target image model and purpose, then press Insert.",
    );
    ui.vertical(|ui| prompt_template_picker(ui, app));
    ui.end_row();
    hint_label(
        ui,
        "Max tokens",
        "Longest caption to generate, in tokens (about 0.75 words each).",
    );
    ui.add(egui::DragValue::new(&mut app.max_tokens).range(1..=2000));
    ui.end_row();
    hint_label(
        ui,
        "Thinking",
        "For reasoning models (Qwen3.x and similar) that emit <think>…</think> before the answer.",
    );
    ui.vertical(|ui| {
        ui.checkbox(&mut app.disable_thinking, "Disable thinking")
            .on_hover_text("Ask the model to skip its reasoning: faster, and nothing to clean up.");
        ui.add_enabled_ui(!app.disable_thinking, |ui| {
            ui.checkbox(&mut app.keep_thinking, "Save reasoning to .think.txt")
                .on_hover_text(
                    "Write the model's <think> reasoning to <image>.think.txt next to each image. The caption itself stays clean.",
                );
        });
    });
    ui.end_row();
    hint_label(
        ui,
        "Skip tagged images",
        "Leave images that already have tags untouched.",
    );
    ui.checkbox(
        &mut app.skip_already_captioned,
        "Skip images that already have tags",
    );
    ui.end_row();
    hint_label(ui, "Test run (0 = off)", "Caption only the first N images to check settings before a full run. 0 captions everything selected.");
    ui.add(egui::DragValue::new(&mut app.test_run_count).range(0..=1000));
    ui.end_row();
    hint_label(
        ui,
        "Caption position",
        "Where the new caption goes among the image's existing tags.",
    );
    egui::ComboBox::from_id_salt("caption_position")
        .selected_text(app.caption_position.as_str())
        .show_ui(ui, |ui| {
            for position in [
                tg_core::tags::CaptionPosition::AfterLastTag,
                tg_core::tags::CaptionPosition::BeforeFirstTag,
                tg_core::tags::CaptionPosition::OverwriteFirstTag,
                tg_core::tags::CaptionPosition::OverwriteAllTags,
                tg_core::tags::CaptionPosition::DoNotAdd,
            ] {
                ui.selectable_value(&mut app.caption_position, position, position.as_str());
            }
        });
    ui.end_row();
}

/// Advanced sampling knobs and preset pickers (collapsed by default).
fn sampling_grid(ui: &mut egui::Ui, app: &mut TagGuiApp) {
    hint_label(ui, "Sampling", "On: randomised output using temperature/top-k/top-p. Off: always the most likely token (repeatable).");
    ui.checkbox(&mut app.do_sample, "");
    ui.end_row();
    hint_label(
        ui,
        "Temperature",
        "Higher = more varied captions, lower = more predictable. Only used with Sampling on.",
    );
    ui.add(
        egui::DragValue::new(&mut app.temperature)
            .range(0.0..=2.0)
            .speed(0.01),
    );
    ui.end_row();
    hint_label(
        ui,
        "Top-k",
        "Only choose among the k most likely next tokens (0 = no limit).",
    );
    ui.add(egui::DragValue::new(&mut app.settings.top_k).range(0..=1000));
    ui.end_row();
    hint_label(
        ui,
        "Top-p",
        "Only choose among the most likely tokens whose probabilities add up to p.",
    );
    ui.add(
        egui::DragValue::new(&mut app.settings.top_p)
            .range(0.0..=1.0)
            .speed(0.01),
    );
    ui.end_row();
    hint_label(
        ui,
        "Repetition penalty",
        "Above 1.0 discourages repeating the same words.",
    );
    ui.add(
        egui::DragValue::new(&mut app.settings.repetition_penalty)
            .range(0.5..=2.0)
            .speed(0.01),
    );
    ui.end_row();
    // Python: "Apply Preset" / "Apply" next to the preset pickers.
    hint_label(
        ui,
        "Generation preset",
        "Recommended sampling values for a model family. Press Apply to use them.",
    );
    ui.horizontal(|ui| {
        let names: Vec<&str> = tg_caption::presets::GENERATION_PRESETS
            .iter()
            .map(|preset| preset.name)
            .collect();
        let index = app
            .generation_preset_index
            .min(names.len().saturating_sub(1));
        egui::ComboBox::from_id_salt("generation_preset")
            .selected_text(names[index])
            .show_ui(ui, |ui| {
                for (i, name) in names.iter().enumerate() {
                    ui.selectable_value(&mut app.generation_preset_index, i, *name);
                }
            });
        if ui.button("Apply").clicked() {
            let preset = tg_caption::presets::GENERATION_PRESETS[index];
            crate::presets::apply_generation_preset(app, &preset);
        }
    });
    ui.end_row();
    hint_label(ui, "Load preset", "Recommended local-model settings (GPU layers etc.) for a model class. Press Apply to use them.");
    ui.horizontal(|ui| {
        let names: Vec<&str> = tg_caption::presets::LOAD_PRESETS
            .iter()
            .map(|preset| preset.name)
            .collect();
        let index = app.load_preset_index.min(names.len().saturating_sub(1));
        egui::ComboBox::from_id_salt("load_preset")
            .selected_text(names[index])
            .show_ui(ui, |ui| {
                for (i, name) in names.iter().enumerate() {
                    ui.selectable_value(&mut app.load_preset_index, i, *name);
                }
            });
        if ui.button("Apply").clicked() {
            let preset = tg_caption::presets::LOAD_PRESETS[index];
            crate::presets::apply_load_preset(app, &preset);
        }
    });
    ui.end_row();
}

/// Repo id of the model whose files `path` points into (cheap: a prefix
/// check against the models directory, no disk access).
fn repo_of_path(app: &TagGuiApp, path: &str) -> Option<String> {
    let relative = std::path::Path::new(path.trim())
        .strip_prefix(app.models_dir())
        .ok()?;
    let mut parts = relative.components();
    let owner = parts.next()?.as_os_str().to_string_lossy().into_owned();
    let name = parts.next()?.as_os_str().to_string_lossy().into_owned();
    Some(format!("{owner}/{name}"))
}

/// The model list (user models + built-in catalog). Choosing a downloaded
/// model fills the path fields; choosing a missing one downloads it.
fn model_picker(ui: &mut egui::Ui, app: &mut TagGuiApp, kind: tg_caption::catalog::ModelKind) {
    let current_path = match kind {
        tg_caption::catalog::ModelKind::Gguf => app.local_model_path.clone(),
        tg_caption::catalog::ModelKind::WdTagger => app.wd_model_path.clone(),
    };
    let selected_text = match repo_of_path(app, &current_path) {
        Some(repo) => repo,
        None if current_path.trim().is_empty() => "Choose a model...".to_owned(),
        None => "(custom path)".to_owned(),
    };
    let mut chosen: Option<(String, bool)> = None;
    ui.horizontal(|ui| {
        ui.label("Model");
        egui::ComboBox::from_id_salt(("model_picker", kind as u8))
            .width(250.0)
            .selected_text(selected_text)
            .show_ui(ui, |ui| {
                for (repo, label, downloaded) in app.model_choices(kind) {
                    if ui.selectable_label(false, label).clicked() {
                        chosen = Some((repo, downloaded));
                    }
                }
            });
    });
    if let Some((repo, downloaded)) = chosen {
        if downloaded {
            app.select_model_with_projector(&repo);
        } else if !app.download_active {
            app.download_repo = repo;
            app.download_files.clear();
            app.start_download();
        }
    }
    if app.download_active {
        ui.horizontal(|ui| {
            ui.spinner();
            ui.small(
                app.download_pending
                    .as_deref()
                    .map(|repo| format!("Downloading {repo}..."))
                    .unwrap_or_default(),
            );
        });
        for line in &app.download_progress {
            ui.small(line);
        }
    }
}

fn local_gguf_settings(ui: &mut egui::Ui, app: &mut TagGuiApp) {
    model_picker(ui, app, tg_caption::catalog::ModelKind::Gguf);
    egui::Grid::new("local_settings").show(ui, |ui| {
        hint_label(ui, "Model GGUF", "Path to the model weights (.gguf).");
        ui.add(egui::TextEdit::singleline(&mut app.local_model_path));
        ui.end_row();
        hint_label(ui, "mmproj GGUF", "Path to the image projector (mmproj .gguf). Vision models cannot see images without it.");
        ui.add(egui::TextEdit::singleline(&mut app.local_mmproj_path));
        ui.end_row();
        hint_label(ui, "GPU layers", "How many model layers to put on the GPU. 0 = CPU only, 999 = everything that fits.");
        ui.add(egui::DragValue::new(&mut app.local_gpu_layers).range(0..=999));
        ui.end_row();
        hint_label(
            ui,
            "KV cache",
            "8-bit halves the memory of the model's attention cache, which helps a model fit on the card. It is not a speed-up, and it can change captions slightly.",
        );
        ui.checkbox(&mut app.local_kv_cache_8bit, "8-bit (saves GPU memory)");
        ui.end_row();
        hint_label(
            ui,
            "Image tokens (min / max)",
            "Detail the model sees per image. Qwen-VL style models scale each image to between these token counts (about 1000 tokens is 1 megapixel): higher = finer detail but slower and more memory. Fixed-resolution models (JoyCaption, LLaVA) ignore this.",
        );
        ui.horizontal(|ui| {
            ui.add(
                egui::DragValue::new(&mut app.image_min_tokens)
                    .range(64..=8192)
                    .speed(16),
            );
            ui.label("-");
            ui.add(
                egui::DragValue::new(&mut app.image_max_tokens)
                    .range(64..=8192)
                    .speed(16),
            );
        });
        app.image_max_tokens = app.image_max_tokens.max(app.image_min_tokens);
        ui.end_row();
        generation_grid(ui, app);
    });
    sampling_section(ui, app);
    output_cleanup_section(ui, app);
    ui.small("0 GPU layers = CPU-only; higher values offload more to the         GPU (needs a CUDA/Vulkan build of the binary). Local captioning         runs one image at a time.");
}

fn wd_tagger_settings(ui: &mut egui::Ui, app: &mut TagGuiApp) {
    model_picker(ui, app, tg_caption::catalog::ModelKind::WdTagger);
    egui::Grid::new("wd_settings").show(ui, |ui| {
        hint_label(
            ui,
            "model.onnx path",
            "Path to the WD tagger model.onnx. selected_tags.csv must sit next to it.",
        );
        ui.add(egui::TextEdit::singleline(&mut app.wd_model_path));
        ui.end_row();
        hint_label(
            ui,
            "Min probability",
            "Only keep tags the tagger is at least this sure about (0.35 is a common choice).",
        );
        ui.add(
            egui::DragValue::new(&mut app.wd_min_probability)
                .range(0.01..=1.0)
                .speed(0.01),
        );
        ui.end_row();
        hint_label(
            ui,
            "Max tags",
            "Keep at most this many tags per image, most likely first.",
        );
        ui.add(egui::DragValue::new(&mut app.wd_max_tags).range(1..=999));
        ui.end_row();
        hint_label(ui, "Tags to exclude", "Comma-separated tags to never add.");
        ui.add(egui::TextEdit::singleline(&mut app.wd_tags_to_exclude));
        ui.end_row();
        hint_label(
            ui,
            "Caption position",
            "Where the new caption goes among the image's existing tags.",
        );
        egui::ComboBox::from_id_salt("wd_caption_position")
            .selected_text(app.caption_position.as_str())
            .show_ui(ui, |ui| {
                for position in [
                    tg_core::tags::CaptionPosition::AfterLastTag,
                    tg_core::tags::CaptionPosition::BeforeFirstTag,
                    tg_core::tags::CaptionPosition::OverwriteFirstTag,
                    tg_core::tags::CaptionPosition::OverwriteAllTags,
                    tg_core::tags::CaptionPosition::DoNotAdd,
                ] {
                    ui.selectable_value(&mut app.caption_position, position, position.as_str());
                }
            });
        ui.end_row();
    });
}

fn run_controls(ui: &mut egui::Ui, app: &mut TagGuiApp) {
    ui.horizontal(|ui| {
        if app.caption_running {
            if ui.button("Stop Captioning").clicked() {
                app.stop_captioning();
            }
        } else if ui
            .add_enabled(
                !app.chain.running && !app.ai_compare.running,
                egui::Button::new("Start Captioning"),
            )
            .clicked()
        {
            // Python `generate_captions`: more than one image -> confirm
            // first; a single image starts without the dialog or alert.
            if app.caption_run_target_count() > 1 {
                app.caption_confirm_show_alert = app.settings.show_alert_when_captioning_finished;
                app.caption_confirm_open = true;
            } else {
                app.caption_show_alert = false;
                app.start_captioning();
            }
        }
        if !app.caption_running {
            let progress = app
                .resumable_run
                .as_ref()
                .map(|(done, total, rest)| (*done, *total, rest.len()));
            if let Some((done, total, remaining_count)) = progress {
                let enabled = !app.chain.running && !app.ai_compare.running;
                let clicked = ui
                    .add_enabled(
                        enabled,
                        egui::Button::new(format!(
                            "Continue captioning ({done} of {total} done, \
                             {remaining_count} left)"
                        )),
                    )
                    .on_hover_text(
                        "Captions the images the last run did not finish. \
                        Uses the current Auto-Captioner settings.",
                    )
                    .clicked();
                if clicked {
                    app.resume_interrupted_run();
                }
            }
        }
        if app.caption_running {
            let done = app.caption_done_count;
            let total = app.caption_target_count;
            let eta = app
                .caption_started_at
                .map(|started| {
                    let elapsed = started.elapsed().as_secs_f64();
                    if done > 0 {
                        elapsed / done as f64 * (total - done) as f64
                    } else {
                        0.0
                    }
                })
                .unwrap_or(0.0);
            let fraction = if total > 0 {
                done as f32 / total as f32
            } else {
                0.0
            };
            ui.add(
                egui::ProgressBar::new(fraction)
                    .desired_width(180.0)
                    .text(format!("{done} / {total} - ETA {eta:.0} s")),
            );
        }
    });
}

/// Model Manager (Python's dialog): your downloaded/added models with
/// delete, plus "add from Hugging Face" - enter any repo id and it
/// downloads the right files into the models directory.
fn model_manager(ui: &mut egui::Ui, app: &mut TagGuiApp) {
    egui::CollapsingHeader::new("Model Manager")
        .default_open(false)
        .show(ui, |ui| {
            ui.small(format!("Models directory: {}", app.models_dir().display()));
            ui.label("Your models");
            let mut to_delete: Option<String> = None;
            if app.settings.user_models.is_empty() {
                ui.small("None yet - downloads below are added here.");
            }
            for repo in app.settings.user_models.clone() {
                ui.horizontal(|ui| {
                    let downloaded = app.local_model(&repo).is_some();
                    ui.label(format!(
                        "{repo} {}",
                        if downloaded {
                            "[downloaded]"
                        } else {
                            "[missing]"
                        }
                    ));
                    if ui.small_button("Delete").clicked() {
                        to_delete = Some(repo.clone());
                    }
                });
            }
            if let Some(repo) = to_delete {
                app.delete_model(&repo);
            }
            ui.separator();
            ui.label("Add from Hugging Face (repository id)");
            ui.add(
                egui::TextEdit::singleline(&mut app.download_repo)
                    .hint_text("owner/name, e.g. Qwen/Qwen3-VL-8B-Instruct-GGUF"),
            );
            ui.horizontal(|ui| {
                let can_download = !app.download_active && !app.download_repo.trim().is_empty();
                if ui
                    .add_enabled(can_download, egui::Button::new("Download and Add"))
                    .clicked()
                {
                    app.download_files.clear();
                    app.start_download();
                }
                if ui
                    .add_enabled(!app.download_fetching, egui::Button::new("Show repo files"))
                    .clicked()
                {
                    app.fetch_repo_files();
                }
                if app.download_fetching {
                    ui.small("Looking up the repository...");
                }
            });
            ui.small(
                "Downloads the right files automatically (a Q4_K_M or similar \
                 quantization + the mmproj projector for GGUF, model.onnx + \
                 selected_tags.csv for WD taggers). Or list files yourself:",
            );
            ui.add(egui::TextEdit::singleline(&mut app.download_files));
            ui.horizontal(|ui| {
                if ui
                    .add_enabled(
                        !app.download_active,
                        egui::Button::new("Download listed files"),
                    )
                    .clicked()
                {
                    app.start_download();
                }
                if app.download_active && ui.button("Cancel download").clicked() {
                    app.cancel_download();
                }
            });
            for line in &app.download_progress {
                ui.label(line);
            }
        });
}

/// Bottom panel: the captioning log (the Python app's console dock).
pub fn log_panel(ctx: &egui::Context, app: &mut TagGuiApp) {
    let screen_height = ctx.content_rect().height();
    // The tiny layout gives the console only a sliver of the window.
    let tiny = app.layout_mode == crate::layout::LayoutMode::Tiny;
    let (fraction, default_height): (f32, f32) = if tiny { (0.15, 40.0) } else { (0.25, 110.0) };
    let max_height = crate::layout::bottom_panel_max_height(screen_height, fraction);
    egui::TopBottomPanel::bottom("log")
        .default_height(default_height.min(max_height))
        .min_height(60.0_f32.min(max_height))
        .max_height(max_height)
        .resizable(true)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.heading("Console");
                if ui.small_button("Clear").clicked() {
                    app.log.clear();
                }
                if ui.small_button("Copy").clicked() {
                    ui.ctx()
                        .copy_text(app.log.iter().cloned().collect::<Vec<_>>().join("\n"));
                }
            });
            egui::ScrollArea::vertical()
                .stick_to_bottom(true)
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    for line in &app.log {
                        let lower = line.to_lowercase();
                        if lower.contains("failed") || lower.contains("error") {
                            ui.colored_label(ui.visuals().error_fg_color, line);
                        } else {
                            ui.label(line);
                        }
                    }
                });
        });
}

#[cfg(test)]
mod template_tests {
    use super::*;

    #[test]
    fn every_target_has_every_purpose() {
        for model in TEMPLATE_MODELS {
            for purpose in tg_caption::prompt_templates::PURPOSES {
                assert!(build_template_prompt(model, purpose, "(none)").is_some());
            }
        }
        let with_suffix = build_template_prompt("SDXL", "General", "JoyCaption").unwrap();
        assert!(with_suffix.ends_with("do not moralize, refuse, or add disclaimers."));
    }
}
#[cfg(test)]
mod tests {
    #[test]
    fn saved_template_choices_map_to_indexes_with_fallback() {
        let mut settings = tg_core::settings::Settings::default();
        assert_eq!(super::template_pick_from_settings(&settings), (0, 0, 0));
        settings.template_model = "Flux.2".into();
        settings.template_purpose = "Cosmic horror".into();
        settings.template_captioner = "Gemma 4".into();
        let (model, purpose, captioner) = super::template_pick_from_settings(&settings);
        assert_eq!(super::TEMPLATE_MODELS[model], "Flux.2");
        assert_eq!(
            tg_caption::prompt_templates::PURPOSES[purpose],
            "Cosmic horror"
        );
        assert_eq!(
            tg_caption::prompt_templates::CAPTIONERS[captioner],
            "Gemma 4"
        );
        settings.template_model = "Removed model".into();
        assert_eq!(super::template_pick_from_settings(&settings).0, 0);
    }

    use super::grid_columns;

    #[test]
    fn grid_columns_fit_width() {
        // One 96 px cell plus its 4 px gap is 100 px of width per column.
        assert_eq!(grid_columns(0.0), 1);
        assert_eq!(grid_columns(95.0), 1);
        assert_eq!(grid_columns(196.0), 2);
        assert_eq!(grid_columns(396.0), 4);
        // A narrow panel (under two 96 px cells) shrinks the cell to 80 px
        // and still shows at least one column.
        assert_eq!(grid_columns(60.0), 1);
        assert_eq!(grid_columns(0.0), 1);
        assert_eq!(super::image_list::grid_cell_size(60.0), 80.0);
        assert_eq!(super::image_list::grid_cell_size(195.0), 80.0);
        assert_eq!(super::image_list::grid_cell_size(196.0), 96.0);
    }
}
