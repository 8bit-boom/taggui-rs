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
}
