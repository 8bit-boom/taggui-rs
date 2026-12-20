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

/// The narrowest window at which the top bar still shows the folder path and
/// the counter's trailing "images" word.
pub const TOP_BAR_FULL_MIN_WIDTH: f32 = 700.0;

/// The narrowest the central image viewer may get before it shows a hint
/// instead of the image, in points.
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
