//! Dataset health check: a read-only pass over the loaded images that
//! reports likely problems (missing or odd tag counts, duplicate or blank
//! tags, over-long captions, small or extreme-aspect images). Nothing is
//! modified; the GUI shows the results and lets the user jump to an image.

use std::collections::{BTreeMap, BTreeSet};

use crate::image_entry::ImageEntry;

/// Thresholds for [`check`]. The defaults match the GUI's initial values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HealthOptions {
    /// Images whose shorter side is below this many pixels are reported.
    pub min_side: u32,
    /// Images with fewer (but non-zero) tags than this are reported.
    pub min_tags: usize,
    /// Images with more tags than this are reported.
    pub max_tags: usize,
    /// Captions (tags joined with the separator) longer than this many
    /// characters are reported.
    pub max_caption_chars: usize,
}

impl Default for HealthOptions {
    fn default() -> Self {
        Self {
            min_side: 512,
            min_tags: 3,
            max_tags: 200,
            max_caption_chars: 1500,
        }
    }
}

/// Kinds of issue, in display order (the derived `Ord` follows declaration
/// order).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum IssueKind {
    NoCaption,
    TooFewTags,
    TooManyTags,
    DuplicateTag,
    EmptyTag,
    TooLong,
    SmallImage,
    ExtremeAspect,
    UnreadableSize,
}

impl IssueKind {
    pub fn label(&self) -> &'static str {
        match self {
            Self::NoCaption => "no caption",
            Self::TooFewTags => "too few tags",
            Self::TooManyTags => "too many tags",
            Self::DuplicateTag => "duplicate tag",
            Self::EmptyTag => "empty tag",
            Self::TooLong => "caption too long",
            Self::SmallImage => "small image",
            Self::ExtremeAspect => "extreme aspect ratio",
            Self::UnreadableSize => "unreadable size",
        }
    }
}

/// One problem found on one image. `index` is the position in the slice
/// passed to [`check`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Issue {
    pub index: usize,
    pub kind: IssueKind,
    pub detail: String,
}

/// Aspect ratios above this (longer side / shorter side) are reported.
const MAX_ASPECT_RATIO: u64 = 3;

/// Run every check over `images`. Issues come ordered by image index, then
/// by kind (and, for repeated kinds such as duplicate tags, by tag order).
pub fn check(images: &[ImageEntry], options: &HealthOptions, separator: &str) -> Vec<Issue> {
    let mut issues = Vec::new();
    for (index, image) in images.iter().enumerate() {
        let mut push = |kind: IssueKind, detail: String| {
            issues.push(Issue {
                index,
                kind,
                detail,
            });
        };
        let tag_count = image.tags.len();
        if tag_count == 0 {
            push(IssueKind::NoCaption, "no tags".to_owned());
        } else {
            if tag_count < options.min_tags {
                push(
                    IssueKind::TooFewTags,
                    format!("{tag_count} tags (min {})", options.min_tags),
                );
            }
            if tag_count > options.max_tags {
                push(
                    IssueKind::TooManyTags,
                    format!("{tag_count} tags (max {})", options.max_tags),
                );
            }
        }

        let mut seen: BTreeSet<String> = BTreeSet::new();
        for (position, tag) in image.tags.iter().enumerate() {
            let trimmed = tag.trim();
            if trimmed.is_empty() {
                push(
                    IssueKind::EmptyTag,
                    format!("blank tag at position {}", position + 1),
                );
                continue;
            }
            if !seen.insert(trimmed.to_lowercase()) {
                push(IssueKind::DuplicateTag, format!("\"{trimmed}\""));
            }
        }

        let caption_chars = image.tags.join(separator).chars().count();
        if caption_chars > options.max_caption_chars {
            push(
                IssueKind::TooLong,
                format!("{caption_chars} chars (max {})", options.max_caption_chars),
            );
        }

        match image.dimensions {
            None => push(
                IssueKind::UnreadableSize,
                "dimensions could not be read".to_owned(),
            ),
            Some((width, height)) => {
                let (short, long) = (width.min(height), width.max(height));
                if short < options.min_side {
                    push(IssueKind::SmallImage, format!("{width}x{height}"));
                }
                // Integer form of `long / short > 3.0`; a zero side has no
                // meaningful ratio and is already covered by SmallImage.
                if short > 0 && u64::from(long) > MAX_ASPECT_RATIO * u64::from(short) {
                    push(IssueKind::ExtremeAspect, format!("{width}x{height}"));
                }
            }
        }
    }
    issues
}

/// Number of distinct images affected by each kind, only for kinds that
/// occur, in enum order. Several issues of one kind on the same image (for
/// example two duplicate tags) count once.
pub fn summarize(issues: &[Issue]) -> Vec<(IssueKind, usize)> {
    let mut images_by_kind: BTreeMap<IssueKind, BTreeSet<usize>> = BTreeMap::new();
    for issue in issues {
        images_by_kind
            .entry(issue.kind)
            .or_default()
            .insert(issue.index);
    }
    images_by_kind
        .into_iter()
        .map(|(kind, indices)| (kind, indices.len()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn entry(tags: &[&str], dimensions: Option<(u32, u32)>) -> ImageEntry {
        entry_owned(tags.iter().map(|tag| tag.to_string()).collect(), dimensions)
    }

    fn entry_owned(tags: Vec<String>, dimensions: Option<(u32, u32)>) -> ImageEntry {
        ImageEntry {
            path: PathBuf::from("/ds/img.png"),
            dimensions,
            tags,
            file_size: None,
            has_caption_file: true,
            thumbnail: None,
        }
    }

    fn numbered_tags(count: usize) -> Vec<String> {
        (0..count).map(|i| format!("t{i}")).collect()
    }

    /// Dimensions that trigger no size-related check.
    const GOOD: Option<(u32, u32)> = Some((1024, 1024));

    fn kinds(images: &[ImageEntry], options: &HealthOptions) -> Vec<(usize, IssueKind)> {
        check(images, options, ", ")
            .into_iter()
            .map(|issue| (issue.index, issue.kind))
            .collect()
    }

    #[test]
    fn clean_image_has_no_issues() {
        let images = [entry(&["1girl", "solo", "smile"], GOOD)];
        assert!(check(&images, &HealthOptions::default(), ", ").is_empty());
    }

    #[test]
    fn table_of_single_issue_cases() {
        let options = HealthOptions::default();
        let long_tag = "x".repeat(1501);
        let cases: Vec<(ImageEntry, IssueKind)> = vec![
            (entry(&[], GOOD), IssueKind::NoCaption),
            (entry(&["a", "b"], GOOD), IssueKind::TooFewTags),
            (
                entry_owned(numbered_tags(201), GOOD),
                IssueKind::TooManyTags,
            ),
            (entry(&["cat", "Cat", "dog"], GOOD), IssueKind::DuplicateTag),
            (
                entry(&["cat", "  ", "dog", "bird"], GOOD),
                IssueKind::EmptyTag,
            ),
            (entry(&["a", "b", "c", &long_tag], GOOD), IssueKind::TooLong),
            (
                entry(&["a", "b", "c"], Some((400, 600))),
                IssueKind::SmallImage,
            ),
            (
                entry(&["a", "b", "c"], Some((1900, 600))),
                IssueKind::ExtremeAspect,
            ),
            (entry(&["a", "b", "c"], None), IssueKind::UnreadableSize),
        ];
        for (image, expected) in cases {
            let found = kinds(std::slice::from_ref(&image), &options);
            assert_eq!(found, vec![(0, expected)], "tags {:?}", image.tags);
        }
    }

    #[test]
    fn boundaries_are_inclusive_where_expected() {
        let options = HealthOptions::default();
        // Exactly min_tags, max_tags, min_side and a 3:1 aspect are fine.
        let three = entry(&["a", "b", "c"], Some((512, 512 * 3)));
        assert!(check(&[three], &options, ", ").is_empty());
        let wide = entry(&["a", "b", "c"], Some((1536, 512)));
        assert!(check(&[wide], &options, ", ").is_empty());
        let max_tags = entry_owned(numbered_tags(200), GOOD);
        assert!(check(&[max_tags], &options, ", ").is_empty());
    }

    #[test]
    fn zero_side_is_small_not_extreme() {
        let images = [entry(&["a", "b", "c"], Some((0, 1000)))];
        assert_eq!(
            kinds(&images, &HealthOptions::default()),
            vec![(0, IssueKind::SmallImage)]
        );
    }

    #[test]
    fn caption_length_uses_separator_and_chars() {
        let options = HealthOptions {
            max_caption_chars: 10,
            ..HealthOptions::default()
        };
        // Five distinct two-byte letters joined with ", " is 5 + 4*2 = 13
        // chars (but 5*2 + 4*2 = 18 bytes).
        let tags = ["é", "ü", "ö", "ä", "ß"];
        let images = [entry(&tags, GOOD)];
        let issues = check(&images, &options, ", ");
        assert_eq!(issues.len(), 1);
        assert_eq!(issues[0].kind, IssueKind::TooLong);
        assert_eq!(issues[0].detail, "13 chars (max 10)");
        assert!(check(&images, &options, "")
            .iter()
            .all(|i| i.kind != IssueKind::TooLong));
    }

    #[test]
    fn duplicates_are_case_insensitive_and_named() {
        let images = [entry(&["Cat", "dog", "CAT", "cat"], GOOD)];
        let issues = check(&images, &HealthOptions::default(), ", ");
        let dups: Vec<&Issue> = issues
            .iter()
            .filter(|issue| issue.kind == IssueKind::DuplicateTag)
            .collect();
        assert_eq!(dups.len(), 2);
        assert_eq!(dups[0].detail, "\"CAT\"");
        assert_eq!(dups[1].detail, "\"cat\"");
    }

    #[test]
    fn unicode_tags_are_handled() {
        let images = [entry(&["猫", "ÉCOLE", "école", "日本語", "🌸"], GOOD)];
        let issues = check(&images, &HealthOptions::default(), ", ");
        assert_eq!(issues.len(), 1);
        assert_eq!(issues[0].kind, IssueKind::DuplicateTag);
        assert_eq!(issues[0].detail, "\"école\"");
    }

    #[test]
    fn issues_ordered_by_image_then_kind() {
        let images = [entry(&["a", "b", "A"], Some((100, 100))), entry(&[], None)];
        let found = kinds(&images, &HealthOptions::default());
        assert_eq!(
            found,
            vec![
                (0, IssueKind::DuplicateTag),
                (0, IssueKind::SmallImage),
                (1, IssueKind::NoCaption),
                (1, IssueKind::UnreadableSize),
            ]
        );
    }

    #[test]
    fn summarize_counts_images_in_enum_order() {
        let issues = vec![
            Issue {
                index: 3,
                kind: IssueKind::UnreadableSize,
                detail: String::new(),
            },
            Issue {
                index: 1,
                kind: IssueKind::DuplicateTag,
                detail: String::new(),
            },
            Issue {
                index: 1,
                kind: IssueKind::DuplicateTag,
                detail: String::new(),
            },
            Issue {
                index: 2,
                kind: IssueKind::DuplicateTag,
                detail: String::new(),
            },
            Issue {
                index: 0,
                kind: IssueKind::NoCaption,
                detail: String::new(),
            },
        ];
        assert_eq!(
            summarize(&issues),
            vec![
                (IssueKind::NoCaption, 1),
                (IssueKind::DuplicateTag, 2),
                (IssueKind::UnreadableSize, 1),
            ]
        );
        assert!(summarize(&[]).is_empty());
    }

    #[test]
    fn labels_are_distinct() {
        let all = [
            IssueKind::NoCaption,
            IssueKind::TooFewTags,
            IssueKind::TooManyTags,
            IssueKind::DuplicateTag,
            IssueKind::EmptyTag,
            IssueKind::TooLong,
            IssueKind::SmallImage,
            IssueKind::ExtremeAspect,
            IssueKind::UnreadableSize,
        ];
        let labels: BTreeSet<&str> = all.iter().map(IssueKind::label).collect();
        assert_eq!(labels.len(), all.len());
    }
}
