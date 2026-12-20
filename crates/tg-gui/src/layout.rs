//! Window-size helpers: the minimum window size, parsing of the
//! `TAGGUI_WINDOW_SIZE` override, and clamping of remembered sizes.

use std::sync::OnceLock;

/// The smallest inner window size the app allows, in points.
pub const MIN_WINDOW_SIZE: [f32; 2] = [560.0, 400.0];

/// Set once at startup when `TAGGUI_WINDOW_SIZE` supplies the window size.
/// While it is set, the window size is not written back to the settings.
static WINDOW_SIZE_OVERRIDDEN: OnceLock<bool> = OnceLock::new();

/// Marks the window size as overridden for the rest of the process.
pub fn set_window_size_overridden() {
    let _ = WINDOW_SIZE_OVERRIDDEN.set(true);
}

/// Whether the window size comes from an override (and must not be saved).
pub fn window_size_overridden() -> bool {
    WINDOW_SIZE_OVERRIDDEN.get().copied().unwrap_or(false)
}

/// Parses a `WxH` size (`x` or `X` or `,` as separator, surrounding
/// whitespace allowed). Both sides must be finite numbers of at least 1.
pub fn parse_window_size(text: &str) -> Option<[f32; 2]> {
    let mut parts = text.split(['x', 'X', ',']);
    let width = parse_side(parts.next()?)?;
    let height = parse_side(parts.next()?)?;
    if parts.next().is_some() {
        return None;
    }
    Some([width, height])
}

fn parse_side(text: &str) -> Option<f32> {
    let value: f32 = text.trim().parse().ok()?;
    (value.is_finite() && value >= 1.0).then_some(value)
}

/// Raises each side of `size` to at least [`MIN_WINDOW_SIZE`].
pub fn clamp_window_size(size: [f32; 2]) -> [f32; 2] {
    [
        size[0].max(MIN_WINDOW_SIZE[0]),
        size[1].max(MIN_WINDOW_SIZE[1]),
    ]
}

/// The window width from which the secondary tool buttons sit inline in the
/// top bar; narrower windows put them in one "Tools" menu instead.
pub const TOOLS_INLINE_MIN_WIDTH: f32 = 1250.0;

/// Whether the top bar's secondary tool buttons fit inline for a window of
/// `available_width` points. Non-finite widths count as wide enough.
pub fn tools_inline(available_width: f32) -> bool {
    !available_width.is_finite() || available_width >= TOOLS_INLINE_MIN_WIDTH
}

/// Width of the top bar's filter box: a quarter of the window, kept between
/// 120 and 320 points. Non-finite widths give 240.
pub fn filter_width(available_width: f32) -> f32 {
    if !available_width.is_finite() {
        return 240.0;
    }
    (available_width * 0.25).clamp(120.0, 320.0)
}

/// Zoom for automatic UI scaling, from the monitor's height in points:
/// small screens get a smaller UI, large ones a bigger one. Missing or
/// non-finite sizes give 1.0.
pub fn auto_zoom(monitor_points: Option<[f32; 2]>) -> f32 {
    let Some([_, height]) = monitor_points else {
        return 1.0;
    };
    if !height.is_finite() {
        1.0
    } else if height < 700.0 {
        0.85
    } else if height < 1500.0 {
        1.0
    } else if height < 1900.0 {
        1.25
    } else {
        1.5
    }
}

/// The zoom the settings ask for, before the window-size soft cap: the
/// manual percent (clamped to 50..=300) when `mode` is "manual", otherwise
/// the automatic zoom for the monitor.
pub fn requested_zoom(mode: &str, manual_percent: u32, monitor_points: Option<[f32; 2]>) -> f32 {
    if mode == "manual" {
        manual_percent.clamp(50, 300) as f32 / 100.0
    } else {
        auto_zoom(monitor_points)
    }
}

/// Largest size a dialog window may take on a screen of `screen` points:
/// 92% of each side, but at least 240 on each side. Non-finite sizes give
/// [800, 600].
pub fn window_max_size(screen: [f32; 2]) -> [f32; 2] {
    if !screen[0].is_finite() || !screen[1].is_finite() {
        return [800.0, 600.0];
    }
    [(screen[0] * 0.92).max(240.0), (screen[1] * 0.92).max(240.0)]
}

/// Default width of a dialog: `default`, but never wider than the window
/// may be on a screen `screen_width` points wide.
pub fn fit_default_width(default: f32, screen_width: f32) -> f32 {
    default.min(window_max_size([screen_width, screen_width])[0])
}

/// Makes a dialog fit the screen: it gets the maximum size from
/// [`window_max_size`] for the content rect, a default width that fits, and
/// can be resized. The caller keeps its own `collapsible` and `resizable`
/// settings after this call, when it sets them.
pub fn constrain<'a>(
    window: egui::Window<'a>,
    ctx: &egui::Context,
    default_width: f32,
) -> egui::Window<'a> {
    let rect = ctx.content_rect();
    let max = window_max_size([rect.width(), rect.height()]);
    window
        .max_size(max)
        .default_width(fit_default_width(default_width, rect.width()))
        .resizable(true)
}

/// The narrowest logical width the soft cap keeps the UI at, in points.
pub const MIN_COMPACT_POINTS: f32 = 640.0;

/// Limits `requested` so that the window's logical width does not drop below
/// [`MIN_COMPACT_POINTS`] when it is big enough in pixels. `window_width_at_zoom_1`
/// is the window width in pixels divided by the zoom factor (points at 100%).
/// The result stays within 0.6..=3.0. Non-finite inputs give the clamped
/// request.
pub fn effective_zoom(requested: f32, window_width_at_zoom_1: f32) -> f32 {
    if !requested.is_finite() || !window_width_at_zoom_1.is_finite() {
        return if requested.is_finite() {
            requested.clamp(0.6, 3.0)
        } else {
            1.0
        };
    }
    let cap = window_width_at_zoom_1 / MIN_COMPACT_POINTS;
    requested.min(cap).clamp(0.6, 3.0)
}

/// Moves a scale percent by `delta` steps, kept within 50..=300.
pub fn step_scale(percent: u32, delta: i32) -> u32 {
    (percent as i32 + delta).clamp(50, 300) as u32
}

#[cfg(test)]
mod zoom_tests {
    use super::*;

    #[test]
    fn auto_zoom_follows_monitor_height() {
        assert_eq!(auto_zoom(None), 1.0);
        assert_eq!(auto_zoom(Some([f32::NAN, 1080.0])), 1.0);
        assert_eq!(auto_zoom(Some([1280.0, 600.0])), 0.85);
        assert_eq!(auto_zoom(Some([1920.0, 1080.0])), 1.0);
        assert_eq!(auto_zoom(Some([2560.0, 1499.0])), 1.0);
        assert_eq!(auto_zoom(Some([2560.0, 1500.0])), 1.25);
        assert_eq!(auto_zoom(Some([3840.0, 1900.0])), 1.5);
    }

    #[test]
    fn requested_zoom_uses_mode() {
        assert_eq!(requested_zoom("manual", 150, Some([1920.0, 600.0])), 1.5);
        assert_eq!(requested_zoom("manual", 10, None), 0.5);
        assert_eq!(requested_zoom("manual", 999, None), 3.0);
        assert_eq!(requested_zoom("auto", 150, Some([1920.0, 600.0])), 0.85);
        assert_eq!(requested_zoom("auto", 150, None), 1.0);
    }

    #[test]
    fn effective_zoom_normal_window_keeps_request() {
        // 1600 points wide: the cap is 2.5, above the request.
        assert_eq!(effective_zoom(1.25, 1600.0), 1.25);
    }

    #[test]
    fn effective_zoom_is_capped_for_small_windows() {
        // 800 points wide at 100%: the cap is 1.25, so a 1.5 request is cut.
        assert_eq!(effective_zoom(1.5, 800.0), 1.25);
    }

    #[test]
    fn effective_zoom_has_a_floor_and_ceiling() {
        // A tiny window would cap below the floor.
        assert_eq!(effective_zoom(1.0, 100.0), 0.6);
        assert_eq!(effective_zoom(4.0, 10_000.0), 3.0);
    }

    #[test]
    fn effective_zoom_non_finite_inputs() {
        assert_eq!(effective_zoom(f32::NAN, 800.0), 1.0);
        assert_eq!(effective_zoom(1.5, f32::NAN), 1.5);
        assert_eq!(effective_zoom(f32::INFINITY, f32::NAN), 1.0);
        assert_eq!(effective_zoom(9.0, f32::NAN), 3.0);
    }

    #[test]
    fn step_scale_stays_within_limits() {
        assert_eq!(step_scale(100, 10), 110);
        assert_eq!(step_scale(100, -10), 90);
        assert_eq!(step_scale(295, 10), 300);
        assert_eq!(step_scale(300, 10), 300);
        assert_eq!(step_scale(55, -10), 50);
        assert_eq!(step_scale(50, -10), 50);
    }
}

/// The narrowest window at which the top bar still shows the folder path and
/// the counter's trailing "images" word.
pub const TOP_BAR_FULL_MIN_WIDTH: f32 = 700.0;

/// The narrowest the central image viewer may get before it shows a hint
/// instead of the image, in points.
/// The Dataset panel lays its three sections side by side only when it is at
/// least this wide; narrower panels stack them (each section needs ~400pt).
pub const EXTRAS_COLUMNS_MIN_WIDTH: f32 = 1250.0;

pub const VIEWER_MIN_WIDTH: f32 = 260.0;
/// The shortest the central image viewer may get before it shows a hint
/// instead of the image, in points.
pub const VIEWER_MIN_HEIGHT: f32 = 160.0;

/// Minimum widths of the side panels, in points.
pub const PRESETS_MIN_WIDTH: f32 = 110.0;
pub const IMAGE_LIST_MIN_WIDTH: f32 = 150.0;
pub const TAG_EDITOR_MIN_WIDTH: f32 = 220.0;
pub const CAPTIONER_MIN_WIDTH: f32 = 260.0;

/// The smallest a side panel's maximum width is allowed to be.
const SIDE_PANEL_FLOOR: f32 = 150.0;

/// Fallback used when a size input is not finite.
const FALLBACK_SIDE_WIDTH: f32 = 300.0;
const FALLBACK_BOTTOM_HEIGHT: f32 = 120.0;

/// The sum of the minimum widths of the side panels that are shown,
/// the image list always being one of them.
pub fn visible_side_min_total(show_presets: bool, show_tags: bool, show_captioner: bool) -> f32 {
    IMAGE_LIST_MIN_WIDTH
        + if show_presets { PRESETS_MIN_WIDTH } else { 0.0 }
        + if show_tags { TAG_EDITOR_MIN_WIDTH } else { 0.0 }
        + if show_captioner {
            CAPTIONER_MIN_WIDTH
        } else {
            0.0
        }
}

/// The most a single side panel may take: whatever is left of the window
/// after the viewer's minimum width and the other panels' minimum widths,
/// but never less than [`SIDE_PANEL_FLOOR`] and never more than half the
/// window. Non-finite inputs give [`FALLBACK_SIDE_WIDTH`].
pub fn side_panel_max_width(screen_width: f32, other_panels_min_total: f32) -> f32 {
    if !screen_width.is_finite() || !other_panels_min_total.is_finite() {
        return FALLBACK_SIDE_WIDTH;
    }
    let left_over = screen_width - VIEWER_MIN_WIDTH - other_panels_min_total;
    let wanted = left_over.max(SIDE_PANEL_FLOOR);
    wanted.min(0.5 * screen_width.max(0.0))
}

/// The most a bottom panel may take: `fraction` of the window height, but
/// never less than 60 points. Non-finite inputs give
/// [`FALLBACK_BOTTOM_HEIGHT`].
pub fn bottom_panel_max_height(screen_height: f32, fraction: f32) -> f32 {
    if !screen_height.is_finite() || !fraction.is_finite() {
        return FALLBACK_BOTTOM_HEIGHT;
    }
    (screen_height * fraction).max(60.0)
}

/// Shrinks the side panels' `widths` so that together they leave
/// [`VIEWER_MIN_WIDTH`] of the window for the viewer. The widest panels
/// shrink first (water-filling), and no panel goes below its entry in
/// `mins`. When even the minimums do not fit, every panel is left at its
/// minimum. Widths that already fit are not touched.
pub fn shrink_for_viewer(screen_width: f32, widths: &mut [f32], mins: &[f32]) {
    let budget = screen_width - VIEWER_MIN_WIDTH;
    let min_of = |i: usize| mins.get(i).copied().unwrap_or(0.0);
    let total: f32 = widths.iter().sum();
    if total <= budget {
        return;
    }
    // A panel never grows here, so the floor for each one is the smaller of
    // its preferred width and its minimum.
    let floors: Vec<f32> = (0..widths.len())
        .map(|i| widths[i].min(min_of(i)))
        .collect();
    let fitted = |level: f32| -> f32 {
        widths
            .iter()
            .enumerate()
            .map(|(i, &w)| w.min(min_of(i).max(level)))
            .sum()
    };
    if floors.iter().sum::<f32>() >= budget {
        widths.copy_from_slice(&floors);
        return;
    }
    // Find the highest level at which the panels fit the budget.
    let widest = widths.iter().copied().fold(0.0_f32, f32::max);
    let (mut low, mut high) = (0.0_f32, widest);
    for _ in 0..64 {
        let mid = 0.5 * (low + high);
        if fitted(mid) <= budget {
            low = mid;
        } else {
            high = mid;
        }
    }
    for (i, width) in widths.iter_mut().enumerate() {
        *width = (*width).min(min_of(i).max(low));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_max_size_is_92_percent_with_floor() {
        assert_eq!(window_max_size([1000.0, 500.0]), [920.0, 460.0]);
        assert_eq!(window_max_size([800.0, 600.0]), [736.0, 552.0]);
        assert_eq!(window_max_size([100.0, 200.0]), [240.0, 240.0]);
        assert_eq!(window_max_size([f32::NAN, 600.0]), [800.0, 600.0]);
        assert_eq!(window_max_size([800.0, f32::INFINITY]), [800.0, 600.0]);
    }

    #[test]
    fn fit_default_width_never_exceeds_screen() {
        assert_eq!(fit_default_width(820.0, 1920.0), 820.0);
        assert_eq!(fit_default_width(820.0, 800.0), 736.0);
        assert_eq!(fit_default_width(520.0, 300.0), 276.0);
    }

    #[test]
    fn parse_accepts_valid_sizes() {
        assert_eq!(parse_window_size("1100x700"), Some([1100.0, 700.0]));
        assert_eq!(parse_window_size(" 800X600 "), Some([800.0, 600.0]));
        assert_eq!(parse_window_size("640,480"), Some([640.0, 480.0]));
    }

    #[test]
    fn parse_rejects_invalid_sizes() {
        for text in [
            "", "abc", "0x100", "-5x10", "100", "100x", "NaNx5", "1e999x5",
        ] {
            assert_eq!(parse_window_size(text), None, "{text:?} should be rejected");
        }
    }

    #[test]
    fn clamp_raises_small_sides_only() {
        assert_eq!(clamp_window_size([300.0, 200.0]), MIN_WINDOW_SIZE);
        assert_eq!(clamp_window_size([300.0, 900.0]), [560.0, 900.0]);
        assert_eq!(clamp_window_size([1400.0, 100.0]), [1400.0, 400.0]);
        assert_eq!(clamp_window_size([1400.0, 900.0]), [1400.0, 900.0]);
    }

    #[test]
    fn side_max_width_leaves_room_for_viewer() {
        // Plenty of room: the viewer minimum is the only deduction.
        assert_eq!(side_panel_max_width(2000.0, 0.0), 1000.0);
        assert_eq!(side_panel_max_width(2000.0, 600.0), 1000.0);
        // 1400 - 260 - 500 = 640, capped at half the window (700) is not hit.
        assert_eq!(side_panel_max_width(1400.0, 500.0), 640.0);
        // Nothing left over: the sensible floor still applies (capped at half).
        assert_eq!(side_panel_max_width(800.0, 740.0), 150.0);
        // Tiny window: the half-window cap wins over the floor.
        assert_eq!(side_panel_max_width(200.0, 0.0), 100.0);
    }

    #[test]
    fn side_max_width_is_finite_for_bad_inputs() {
        assert_eq!(side_panel_max_width(f32::NAN, 0.0), 300.0);
        assert_eq!(side_panel_max_width(1000.0, f32::INFINITY), 300.0);
        assert_eq!(side_panel_max_width(f32::NEG_INFINITY, 10.0), 300.0);
        assert!(!side_panel_max_width(-50.0, 0.0).is_nan());
    }

    #[test]
    fn bottom_max_height_is_fraction_with_floor() {
        assert_eq!(bottom_panel_max_height(1000.0, 0.35), 350.0);
        assert_eq!(bottom_panel_max_height(1000.0, 0.25), 250.0);
        assert_eq!(bottom_panel_max_height(100.0, 0.25), 60.0);
        assert_eq!(bottom_panel_max_height(f32::NAN, 0.25), 120.0);
        assert_eq!(bottom_panel_max_height(1000.0, f32::NAN), 120.0);
    }

    #[test]
    fn shrink_leaves_fitting_panels_alone() {
        let mut widths = [150.0, 200.0];
        shrink_for_viewer(1000.0, &mut widths, &[110.0, 150.0]);
        assert_eq!(widths, [150.0, 200.0]);
    }

    #[test]
    fn shrink_takes_from_the_widest_first() {
        // Budget 800 - 260 = 540; total 600. The widest (300) comes down
        // to the level of the other (200 -> 200 kept), so it becomes 240.
        let mut widths = [300.0, 200.0, 100.0];
        shrink_for_viewer(800.0, &mut widths, &[0.0, 0.0, 0.0]);
        let total: f32 = widths.iter().sum();
        assert!(total <= 540.0 + 1e-3, "total {total}");
        assert!((widths[0] - 240.0).abs() < 1e-2, "{widths:?}");
        assert_eq!(widths[1], 200.0);
        assert_eq!(widths[2], 100.0);
    }

    #[test]
    fn shrink_respects_minimums() {
        let mut widths = [400.0, 400.0];
        shrink_for_viewer(700.0, &mut widths, &[150.0, 150.0]);
        // Budget 440, equal shrink to 220 each.
        assert!((widths[0] - 220.0).abs() < 1e-2, "{widths:?}");
        assert!((widths[1] - 220.0).abs() < 1e-2, "{widths:?}");
    }

    #[test]
    fn shrink_impossible_puts_all_at_min() {
        let mut widths = [300.0, 300.0];
        shrink_for_viewer(400.0, &mut widths, &[150.0, 150.0]);
        assert_eq!(widths, [150.0, 150.0]);
    }

    #[test]
    fn shrink_empty_slice_is_noop() {
        let mut widths: [f32; 0] = [];
        shrink_for_viewer(100.0, &mut widths, &[]);
        assert!(widths.is_empty());
    }

    #[test]
    fn shrink_equal_widths_shrink_evenly() {
        let mut widths = [200.0, 200.0];
        shrink_for_viewer(500.0, &mut widths, &[0.0, 0.0]);
        assert!((widths[0] - 120.0).abs() < 1e-2, "{widths:?}");
        assert!((widths[1] - 120.0).abs() < 1e-2, "{widths:?}");
    }

    #[test]
    fn visible_min_total_counts_only_shown_panels() {
        assert_eq!(visible_side_min_total(false, false, false), 150.0);
        assert_eq!(visible_side_min_total(true, true, true), 740.0);
        assert_eq!(visible_side_min_total(false, true, false), 370.0);
    }

    #[test]
    fn tools_inline_threshold() {
        assert!(!tools_inline(1249.9));
        assert!(tools_inline(1250.0));
        assert!(tools_inline(f32::NAN));
        assert!(tools_inline(f32::INFINITY));
        assert!(!tools_inline(800.0));
    }

    #[test]
    fn filter_width_clamps() {
        assert_eq!(filter_width(0.0), 120.0);
        assert_eq!(filter_width(-100.0), 120.0);
        assert_eq!(filter_width(800.0), 200.0);
        assert_eq!(filter_width(4000.0), 320.0);
        assert_eq!(filter_width(f32::NAN), 240.0);
        assert_eq!(filter_width(f32::INFINITY), 240.0);
    }
}

/// Window width from which the layout is wide enough for every panel.
pub const WIDE_MIN_WIDTH: f32 = 1200.0;
/// Window width from which the layout is compact (side panels share the
/// space, the right-hand tag editor and captioner become tabs). Narrower
/// windows get the tiny layout, where one panel at a time fills the window.
pub const COMPACT_MIN_WIDTH: f32 = 700.0;
/// Extra width a window needs before it switches back up to a bigger mode,
/// so that a window being resized slowly does not flicker between modes.
pub const LAYOUT_HYSTERESIS: f32 = 40.0;
/// Window height from which the Dataset statistics panel is shown in the
/// compact layout.
pub const COMPACT_EXTRAS_MIN_HEIGHT: f32 = 600.0;

/// How the window's panels are arranged for its width.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum LayoutMode {
    #[default]
    Wide,
    Compact,
    Tiny,
}

/// The layout mode for a window `width` points wide, given the mode of the
/// previous frame. Going to a bigger mode needs the threshold plus
/// [`LAYOUT_HYSTERESIS`]; going to a smaller one happens below the threshold.
/// Non-finite widths count as wide.
pub fn layout_mode(width: f32, prev: LayoutMode) -> LayoutMode {
    if !width.is_finite() {
        return LayoutMode::Wide;
    }
    let wide_needed = if prev == LayoutMode::Wide {
        WIDE_MIN_WIDTH
    } else {
        WIDE_MIN_WIDTH + LAYOUT_HYSTERESIS
    };
    let compact_needed = if prev == LayoutMode::Tiny {
        COMPACT_MIN_WIDTH + LAYOUT_HYSTERESIS
    } else {
        COMPACT_MIN_WIDTH
    };
    if width >= wide_needed {
        LayoutMode::Wide
    } else if width >= compact_needed {
        LayoutMode::Compact
    } else {
        LayoutMode::Tiny
    }
}

/// Which panels the layout shows this frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct PanelPlan {
    pub presets: bool,
    pub image_list: bool,
    /// The tag editor as its own right-hand panel.
    pub tags_panel: bool,
    /// The Auto-Captioner as its own right-hand panel.
    pub captioner_panel: bool,
    /// One right-hand panel with Tags and Auto-Captioner tabs.
    pub tabbed_right: bool,
    pub extras: bool,
    /// Tab strip switching between viewer, images, tags and captioner.
    pub tiny_tabs: bool,
}

/// Which right-hand tab the compact layout shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SideTab {
    #[default]
    Tags,
    Caption,
}

/// Which page the tiny layout shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum TinyTab {
    #[default]
    Viewer,
    Images,
    Tags,
    Caption,
}

/// The panels to show for a layout mode. In the wide mode they are exactly
/// the View menu's toggles; the compact mode drops the presets panel and
/// merges the two right-hand panels into tabs when both are on; the tiny
/// mode shows one page at a time instead of any side panel.
pub fn plan_panels(
    mode: LayoutMode,
    show_presets: bool,
    show_tags: bool,
    show_captioner: bool,
    show_dataset: bool,
    screen_height: f32,
) -> PanelPlan {
    match mode {
        LayoutMode::Wide => PanelPlan {
            presets: show_presets,
            image_list: true,
            tags_panel: show_tags,
            captioner_panel: show_captioner,
            tabbed_right: false,
            extras: show_dataset,
            tiny_tabs: false,
        },
        LayoutMode::Compact => {
            let tabbed_right = show_tags && show_captioner;
            PanelPlan {
                presets: false,
                image_list: true,
                tags_panel: show_tags && !tabbed_right,
                captioner_panel: show_captioner && !tabbed_right,
                tabbed_right,
                extras: show_dataset && screen_height >= COMPACT_EXTRAS_MIN_HEIGHT,
                tiny_tabs: false,
            }
        }
        LayoutMode::Tiny => PanelPlan {
            presets: false,
            image_list: false,
            tags_panel: false,
            captioner_panel: false,
            tabbed_right: false,
            extras: false,
            tiny_tabs: true,
        },
    }
}

/// The note added to a View menu label whose panel is switched on but hidden
/// by the responsive layout at this window size; empty otherwise.
pub fn hidden_note(plan_visible: bool, toggled_on: bool) -> &'static str {
    if toggled_on && !plan_visible {
        " (hidden at this window size)"
    } else {
        ""
    }
}

/// The sum of the minimum widths of the side panels a plan shows.
pub fn plan_side_min_total(plan: &PanelPlan) -> f32 {
    let base = visible_side_min_total(plan.presets, plan.tags_panel, plan.captioner_panel);
    let base = if plan.image_list {
        base
    } else {
        base - IMAGE_LIST_MIN_WIDTH
    };
    if plan.tabbed_right {
        base + CAPTIONER_MIN_WIDTH
    } else {
        base
    }
}

#[cfg(test)]
mod layout_mode_tests {
    use super::*;
    use LayoutMode::{Compact, Tiny, Wide};

    fn all_flags() -> [[bool; 4]; 16] {
        let mut out = [[false; 4]; 16];
        for (i, flags) in out.iter_mut().enumerate() {
            for (bit, flag) in flags.iter_mut().enumerate() {
                *flag = i & (1 << bit) != 0;
            }
        }
        out
    }

    #[test]
    fn mode_boundaries_going_down() {
        assert_eq!(layout_mode(1199.9, Wide), Compact);
        assert_eq!(layout_mode(1200.0, Wide), Wide);
        assert_eq!(layout_mode(699.9, Compact), Tiny);
        assert_eq!(layout_mode(700.0, Compact), Compact);
    }

    #[test]
    fn mode_hysteresis_going_up() {
        // Compact -> Wide needs 1240.
        assert_eq!(layout_mode(1230.0, Compact), Compact);
        assert_eq!(layout_mode(1239.9, Compact), Compact);
        assert_eq!(layout_mode(1240.0, Compact), Wide);
        // Tiny -> Compact needs 740; Tiny -> Wide needs 1240.
        assert_eq!(layout_mode(730.0, Tiny), Tiny);
        assert_eq!(layout_mode(740.0, Tiny), Compact);
        assert_eq!(layout_mode(1230.0, Tiny), Compact);
        assert_eq!(layout_mode(1240.0, Tiny), Wide);
    }

    #[test]
    fn mode_is_stable_inside_the_band() {
        for width in [700.0, 720.0, 1000.0, 1199.0] {
            assert_eq!(layout_mode(width, Compact), Compact, "{width}");
        }
        for width in [1200.0, 1220.0, 1239.0] {
            assert_eq!(layout_mode(width, Wide), Wide, "{width}");
        }
    }

    #[test]
    fn mode_non_finite_is_wide() {
        for prev in [Wide, Compact, Tiny] {
            assert_eq!(layout_mode(f32::NAN, prev), Wide);
            assert_eq!(layout_mode(f32::INFINITY, prev), Wide);
            assert_eq!(layout_mode(f32::NEG_INFINITY, prev), Wide);
        }
        assert_eq!(LayoutMode::default(), Wide);
    }

    #[test]
    fn wide_plan_is_the_toggles() {
        for flags in all_flags() {
            let [presets, tags, captioner, dataset] = flags;
            let plan = plan_panels(Wide, presets, tags, captioner, dataset, 1000.0);
            assert_eq!(
                plan,
                PanelPlan {
                    presets,
                    image_list: true,
                    tags_panel: tags,
                    captioner_panel: captioner,
                    tabbed_right: false,
                    extras: dataset,
                    tiny_tabs: false,
                }
            );
        }
    }

    #[test]
    fn compact_plan_tabs_when_both_right_panels_are_on() {
        for flags in all_flags() {
            let [presets, tags, captioner, dataset] = flags;
            let plan = plan_panels(Compact, presets, tags, captioner, dataset, 900.0);
            assert!(!plan.presets);
            assert!(plan.image_list);
            assert!(!plan.tiny_tabs);
            let both = tags && captioner;
            assert_eq!(plan.tabbed_right, both);
            assert_eq!(plan.tags_panel, tags && !both);
            assert_eq!(plan.captioner_panel, captioner && !both);
            assert_eq!(plan.extras, dataset);
        }
    }

    #[test]
    fn compact_plan_single_right_panel_stays_separate() {
        let tags_only = plan_panels(Compact, false, true, false, false, 900.0);
        assert!(tags_only.tags_panel && !tags_only.captioner_panel && !tags_only.tabbed_right);
        let caption_only = plan_panels(Compact, false, false, true, false, 900.0);
        assert!(caption_only.captioner_panel && !caption_only.tags_panel);
        assert!(!caption_only.tabbed_right);
    }

    #[test]
    fn compact_extras_need_height() {
        assert!(!plan_panels(Compact, false, false, false, true, 599.9).extras);
        assert!(plan_panels(Compact, false, false, false, true, 600.0).extras);
        assert!(!plan_panels(Compact, false, false, false, false, 1000.0).extras);
    }

    #[test]
    fn tiny_plan_shows_no_side_panels() {
        for flags in all_flags() {
            let [presets, tags, captioner, dataset] = flags;
            let plan = plan_panels(Tiny, presets, tags, captioner, dataset, 2000.0);
            assert_eq!(
                plan,
                PanelPlan {
                    tiny_tabs: true,
                    ..PanelPlan::default()
                }
            );
        }
    }

    #[test]
    fn hidden_note_only_when_on_but_not_shown() {
        assert_eq!(hidden_note(true, true), "");
        assert_eq!(hidden_note(false, false), "");
        assert_eq!(hidden_note(true, false), "");
        assert_eq!(hidden_note(false, true), " (hidden at this window size)");
    }

    #[test]
    fn plan_min_total_counts_shown_panels() {
        let wide = plan_panels(Wide, true, true, true, false, 1000.0);
        assert_eq!(plan_side_min_total(&wide), 740.0);
        let compact = plan_panels(Compact, true, true, true, false, 1000.0);
        assert_eq!(plan_side_min_total(&compact), 150.0 + CAPTIONER_MIN_WIDTH);
        let tiny = plan_panels(Tiny, true, true, true, false, 1000.0);
        assert_eq!(plan_side_min_total(&tiny), 0.0);
    }
}
