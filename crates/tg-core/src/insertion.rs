//! Precise tag insertion, ported from `taggui/utils/tag_insertion.py`
//! (`TagInsertMode` + `insert_tags`). Shared by manual tag entry and the
//! tag presets pane. Inputs are never mutated; a new list is returned.

/// Mirrors `TagInsertMode`; `as_str` returns the Python app's exact
/// combo-box strings so user habits transfer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TagInsertMode {
    Bottom,
    Top,
    AtIndex,
    BeforeSelected,
    AfterSelected,
    ReplaceSelected,
}

impl TagInsertMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Bottom => "At bottom (after last tag)",
            Self::Top => "At top (before first tag)",
            Self::AtIndex => "At position (between tags)",
            Self::BeforeSelected => "Before selected tag",
            Self::AfterSelected => "After selected tag",
            Self::ReplaceSelected => "Replace selected tag",
        }
    }

    /// All modes in the Python combo-box order (`[mode.value for mode in
    /// TagInsertMode]`, i.e. enum definition order).
    pub fn all() -> [Self; 6] {
        [
            Self::Bottom,
            Self::Top,
            Self::AtIndex,
            Self::BeforeSelected,
            Self::AfterSelected,
            Self::ReplaceSelected,
        ]
    }
}

impl std::str::FromStr for TagInsertMode {
    type Err = ();

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Ok(match s {
            "At bottom (after last tag)" => Self::Bottom,
            "At top (before first tag)" => Self::Top,
            "At position (between tags)" => Self::AtIndex,
            "Before selected tag" => Self::BeforeSelected,
            "After selected tag" => Self::AfterSelected,
            "Replace selected tag" => Self::ReplaceSelected,
            _ => return Err(()),
        })
    }
}

/// `_clamp_index`: clamp an insertion index into `[0, length]`.
fn clamp_index(index: isize, length: usize) -> usize {
    if index < 0 {
        0
    } else {
        (index as usize).min(length)
    }
}

/// Python's `insert_tags(existing, new_tags, mode, index, selected_rows)`.
/// `selected_rows` are row indices into `existing`; out-of-range rows are
/// ignored. Selection-relative modes fall back to appending when there is
/// no usable anchor.
pub fn insert_tags(
    existing: &[String],
    new_tags: &[String],
    mode: TagInsertMode,
    index: isize,
    selected_rows: Option<&[usize]>,
) -> Vec<String> {
    if new_tags.is_empty() {
        return existing.to_vec();
    }
    let length = existing.len();
    match mode {
        TagInsertMode::Top => new_tags
            .iter()
            .cloned()
            .chain(existing.iter().cloned())
            .collect(),
        TagInsertMode::Bottom => existing
            .iter()
            .cloned()
            .chain(new_tags.iter().cloned())
            .collect(),
        TagInsertMode::AtIndex => {
            let position = clamp_index(index, length);
            let mut result = existing[..position].to_vec();
            result.extend_from_slice(new_tags);
            result.extend_from_slice(&existing[position..]);
            result
        }
        TagInsertMode::BeforeSelected
        | TagInsertMode::AfterSelected
        | TagInsertMode::ReplaceSelected => {
            // sorted set of in-range rows, like Python's
            // `sorted({row for row in rows if 0 <= row < length})`
            let mut rows: Vec<usize> = selected_rows
                .unwrap_or(&[])
                .iter()
                .copied()
                .filter(|&row| row < length)
                .collect();
            rows.sort_unstable();
            rows.dedup();
            let Some(&first) = rows.first() else {
                // No usable anchor: append rather than guess a position.
                return existing
                    .iter()
                    .cloned()
                    .chain(new_tags.iter().cloned())
                    .collect();
            };
            let last = *rows.last().unwrap();
            match mode {
                TagInsertMode::BeforeSelected => {
                    let mut result = existing[..first].to_vec();
                    result.extend_from_slice(new_tags);
                    result.extend_from_slice(&existing[first..]);
                    result
                }
                TagInsertMode::AfterSelected => {
                    let mut result = existing[..last + 1].to_vec();
                    result.extend_from_slice(new_tags);
                    result.extend_from_slice(&existing[last + 1..]);
                    result
                }
                _ => {
                    let row_set: std::collections::HashSet<usize> = rows.iter().copied().collect();
                    let kept: Vec<String> = existing
                        .iter()
                        .enumerate()
                        .filter(|(row, _)| !row_set.contains(row))
                        .map(|(_, tag)| tag.clone())
                        .collect();
                    // Rows before `first` are all kept, so the insertion
                    // position within `kept` is `first`.
                    let mut result = kept[..first.min(kept.len())].to_vec();
                    result.extend_from_slice(new_tags);
                    result.extend_from_slice(&kept[first.min(kept.len())..]);
                    result
                }
            }
        }
    }
}

/// The preset-dialog tag splitter, ported from
/// `dialogs/edit_tag_preset_dialog.py::split_tags`: split on `,` or `\n`
/// that is not preceded by a backslash, trim each piece, unescape `\,`
/// to `,`, drop empties.
pub fn split_preset_tags(tags_text: &str) -> Vec<String> {
    let mut pieces: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut chars = tags_text.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.peek() {
                Some(',') | Some('\n') => {
                    // Keep the escape; it is stripped after splitting
                    // (Python splits with a lookbehind, then replaces
                    // the literal `\,` with `,`).
                    current.push('\\');
                    current.push(chars.next().unwrap());
                }
                _ => current.push(ch),
            }
        } else if ch == ',' || ch == '\n' {
            pieces.push(std::mem::take(&mut current));
        } else {
            current.push(ch);
        }
    }
    pieces.push(current);
    pieces
        .iter()
        .map(|piece| piece.trim().replace("\\,", ","))
        .filter(|piece| !piece.is_empty())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tags(list: &[&str]) -> Vec<String> {
        list.iter().map(|tag| tag.to_string()).collect()
    }

    #[test]
    fn top_and_bottom() {
        let existing = tags(&["a", "b"]);
        let added = tags(&["x"]);
        assert_eq!(
            insert_tags(&existing, &added, TagInsertMode::Top, 0, None),
            tags(&["x", "a", "b"])
        );
        assert_eq!(
            insert_tags(&existing, &added, TagInsertMode::Bottom, 0, None),
            tags(&["a", "b", "x"])
        );
    }

    #[test]
    fn at_index_clamps() {
        let existing = tags(&["a", "b", "c"]);
        let added = tags(&["x"]);
        assert_eq!(
            insert_tags(&existing, &added, TagInsertMode::AtIndex, -5, None),
            tags(&["x", "a", "b", "c"])
        );
        assert_eq!(
            insert_tags(&existing, &added, TagInsertMode::AtIndex, 1, None),
            tags(&["a", "x", "b", "c"])
        );
        assert_eq!(
            insert_tags(&existing, &added, TagInsertMode::AtIndex, 99, None),
            tags(&["a", "b", "c", "x"])
        );
    }

    #[test]
    fn selection_relative_modes() {
        let existing = tags(&["a", "b", "c", "d"]);
        let added = tags(&["x"]);
        assert_eq!(
            insert_tags(
                &existing,
                &added,
                TagInsertMode::BeforeSelected,
                0,
                Some(&[2])
            ),
            tags(&["a", "b", "x", "c", "d"])
        );
        assert_eq!(
            insert_tags(
                &existing,
                &added,
                TagInsertMode::AfterSelected,
                0,
                Some(&[2])
            ),
            tags(&["a", "b", "c", "x", "d"])
        );
        assert_eq!(
            insert_tags(
                &existing,
                &added,
                TagInsertMode::ReplaceSelected,
                0,
                Some(&[1, 3])
            ),
            tags(&["a", "x", "c"])
        );
        // Out-of-range rows ignored; empty selection falls back to bottom.
        assert_eq!(
            insert_tags(
                &existing,
                &added,
                TagInsertMode::BeforeSelected,
                0,
                Some(&[99])
            ),
            tags(&["a", "b", "c", "d", "x"])
        );
    }

    #[test]
    fn empty_new_tags_returns_existing() {
        let existing = tags(&["a"]);
        assert_eq!(
            insert_tags(&existing, &[], TagInsertMode::Top, 0, None),
            existing
        );
    }

    #[test]
    fn split_preset_tags_matches_python() {
        assert_eq!(split_preset_tags("a, b\nc"), tags(&["a", "b", "c"]));
        assert_eq!(split_preset_tags(r"a\,b, c"), tags(&["a,b", "c"]));
        assert_eq!(split_preset_tags(" , ,, "), Vec::<String>::new());
    }
}
