//! Dataset statistics, port of the Python app's Dataset Statistics dock
//! essentials: tagged/untagged counts, tag frequency, token/dimension
//! coverage, aspect-ratio buckets.

use std::collections::HashMap;

use crate::image_entry::ImageEntry;

#[derive(Debug, Clone, Default)]
pub struct DatasetStats {
    pub total_images: usize,
    pub tagged_images: usize,
    pub untagged_images: usize,
    pub total_tags: usize,
    pub average_tags_per_image: f64,
    pub unique_tags: usize,
    pub dimensions_known: usize,
    /// Most common tags, descending by count, up to `top_n`.
    pub top_tags: Vec<(String, usize)>,
    /// Aspect-ratio buckets: `(min_ratio_exclusive, max_ratio_inclusive,
    /// count)`; landscape/square/portrait summary in `ratio_summary`.
    pub ratio_summary: (usize, usize, usize),
}

pub fn compute(images: &[ImageEntry], top_n: usize) -> DatasetStats {
    let mut stats = DatasetStats {
        total_images: images.len(),
        ..Default::default()
    };
    let mut frequency: HashMap<&str, usize> = HashMap::new();
    for image in images {
        if image.tags.is_empty() {
            stats.untagged_images += 1;
        } else {
            stats.tagged_images += 1;
        }
        stats.total_tags += image.tags.len();
        if image.dimensions.is_some() {
            stats.dimensions_known += 1;
        }
        if let Some((width, height)) = image.dimensions {
            if height > 0 {
                let ratio = width as f64 / height as f64;
                if ratio > 1.05 {
                    stats.ratio_summary.0 += 1; // landscape
                } else if ratio < 0.95 {
                    stats.ratio_summary.2 += 1; // portrait
                } else {
                    stats.ratio_summary.1 += 1; // square-ish
                }
            }
        }
        for tag in &image.tags {
            *frequency.entry(tag.as_str()).or_insert(0) += 1;
        }
    }
    stats.average_tags_per_image = if images.is_empty() {
        0.0
    } else {
        stats.total_tags as f64 / images.len() as f64
    };
    stats.unique_tags = frequency.len();
    let mut counts: Vec<(&str, usize)> = frequency.into_iter().collect();
    counts.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
    stats.top_tags = counts
        .into_iter()
        .take(top_n)
        .map(|(tag, count)| (tag.to_owned(), count))
        .collect();
    stats
}

/// Autocomplete candidates for `prefix` (case-insensitive prefix match),
/// mirroring the Python `DanbooruTagCompletionModel`: tags already used in
/// the dataset come first (most used first), then external-list tags not
/// in the dataset, in the list's own order (post count). `(tag, count)`;
/// `count` is the dataset usage for dataset tags, the external post count
/// otherwise. `external` must be sorted by count descending.
pub fn merged_suggestions(
    images: &[ImageEntry],
    external: &[(String, u64)],
    prefix: &str,
    limit: usize,
) -> Vec<(String, u64)> {
    let prefix = prefix.to_lowercase();
    if prefix.is_empty() || limit == 0 {
        return Vec::new();
    }
    let mut frequency: HashMap<&str, u64> = HashMap::new();
    for image in images {
        for tag in &image.tags {
            *frequency.entry(tag.as_str()).or_insert(0) += 1;
        }
    }
    let mut dataset: Vec<(&str, u64)> = frequency
        .iter()
        .filter(|(tag, _)| tag.to_lowercase().starts_with(&prefix))
        .map(|(tag, count)| (*tag, *count))
        .collect();
    dataset.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
    let mut out: Vec<(String, u64)> = dataset
        .into_iter()
        .take(limit)
        .map(|(tag, count)| (tag.to_owned(), count))
        .collect();
    for (tag, count) in external {
        if out.len() >= limit {
            break;
        }
        if tag.to_lowercase().starts_with(&prefix) && !frequency.contains_key(tag.as_str()) {
            out.push((tag.clone(), *count));
        }
    }
    out
}

/// `ImageTagsEditor.MAX_TOKEN_COUNT` (CLIP's 77 minus start/end tokens).
pub const MAX_TOKEN_COUNT: usize = 75;
const ASPECT_RATIO_TOLERANCE: f64 = 0.08;

/// `(mean, median, min, max)`; all zeros for an empty list.
pub type Summary = (f64, f64, f64, f64);

/// `get_stats` from the Python statistics pane.
pub fn summarize(values: &[f64]) -> Summary {
    if values.is_empty() {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = sorted.len();
    let median = if n % 2 == 1 {
        sorted[n / 2]
    } else {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
    };
    let mean = values.iter().sum::<f64>() / n as f64;
    (mean, median, sorted[0], sorted[n - 1])
}

/// `get_aspect_ratio_bucket`.
pub fn aspect_ratio_bucket(width: u32, height: u32) -> &'static str {
    if height == 0 {
        return "other";
    }
    let ratio = width as f64 / height as f64;
    for (name, bucket) in [
        ("1:1", 1.0),
        ("4:3", 4.0 / 3.0),
        ("3:4", 3.0 / 4.0),
        ("16:9", 16.0 / 9.0),
        ("9:16", 9.0 / 16.0),
    ] {
        if (ratio - bucket).abs() < ASPECT_RATIO_TOLERANCE {
            return name;
        }
    }
    "other"
}

/// The full Dataset Statistics pane (`compute_statistics`).
#[derive(Debug, Clone, Default)]
pub struct DetailedStats {
    pub image_count: usize,
    pub tagged_image_count: usize,
    pub untagged_image_count: usize,
    pub missing_caption_file_count: usize,
    pub tag_instance_count: usize,
    pub unique_tag_count: usize,
    pub singleton_tag_count: usize,
    pub tags_per_image: Summary,
    pub caption_chars: Summary,
    pub token_counts: Summary,
    pub over_token_limit_count: usize,
    pub duplicate_caption_groups: usize,
    /// Most common first (ties in first-seen order).
    pub aspect_ratio_buckets: Vec<(String, usize)>,
    pub megapixels: Summary,
    pub small_image_count: usize,
    pub format_counts: Vec<(String, usize)>,
    pub total_bytes: u64,
}

fn most_common(order: Vec<String>, counts: HashMap<String, usize>) -> Vec<(String, usize)> {
    let mut ranked: Vec<(String, usize)> = order
        .into_iter()
        .map(|key| {
            let count = counts[&key];
            (key, count)
        })
        .collect();
    ranked.sort_by_key(|entry| std::cmp::Reverse(entry.1));
    ranked
}

pub fn compute_detailed(
    images: &[ImageEntry],
    separator: &str,
    token_count: &dyn Fn(&str) -> usize,
    min_side: u32,
) -> DetailedStats {
    let mut stats = DetailedStats {
        image_count: images.len(),
        ..Default::default()
    };
    stats.tagged_image_count = images.iter().filter(|i| !i.tags.is_empty()).count();
    stats.untagged_image_count = stats.image_count - stats.tagged_image_count;
    stats.missing_caption_file_count = images.iter().filter(|i| !i.has_caption_file).count();
    let mut tag_counter: HashMap<&str, usize> = HashMap::new();
    for tag in images.iter().flat_map(|i| i.tags.iter()) {
        *tag_counter.entry(tag.as_str()).or_insert(0) += 1;
    }
    stats.tag_instance_count = tag_counter.values().sum();
    stats.unique_tag_count = tag_counter.len();
    stats.singleton_tag_count = tag_counter.values().filter(|&&c| c == 1).count();
    let tag_lengths: Vec<f64> = images.iter().map(|i| i.tags.len() as f64).collect();
    stats.tags_per_image = summarize(&tag_lengths);
    let captions: Vec<String> = images.iter().map(|i| i.tags.join(separator)).collect();
    let chars: Vec<f64> = captions.iter().map(|c| c.chars().count() as f64).collect();
    stats.caption_chars = summarize(&chars);
    let tokens: Vec<usize> = captions.iter().map(|c| token_count(c)).collect();
    stats.over_token_limit_count = tokens.iter().filter(|&&t| t > MAX_TOKEN_COUNT).count();
    stats.token_counts = summarize(&tokens.iter().map(|&t| t as f64).collect::<Vec<_>>());
    let mut caption_counter: HashMap<&str, usize> = HashMap::new();
    for caption in captions.iter().filter(|c| !c.is_empty()) {
        *caption_counter.entry(caption.as_str()).or_insert(0) += 1;
    }
    stats.duplicate_caption_groups = caption_counter.values().filter(|&&c| c > 1).count();
    let mut mp = Vec::new();
    let (mut bucket_order, mut buckets) = (Vec::new(), HashMap::new());
    for (width, height) in images.iter().filter_map(|i| i.dimensions) {
        let name = aspect_ratio_bucket(width, height).to_owned();
        if !buckets.contains_key(&name) {
            bucket_order.push(name.clone());
        }
        *buckets.entry(name).or_insert(0usize) += 1;
        mp.push(width as f64 * height as f64 / 1_000_000.0);
        if width.min(height) < min_side {
            stats.small_image_count += 1;
        }
    }
    stats.aspect_ratio_buckets = most_common(bucket_order, buckets);
    stats.megapixels = summarize(&mp);
    let (mut format_order, mut formats) = (Vec::new(), HashMap::new());
    for image in images {
        let ext = image
            .path
            .extension()
            .map(|e| e.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        if !formats.contains_key(&ext) {
            format_order.push(ext.clone());
        }
        *formats.entry(ext).or_insert(0usize) += 1;
    }
    stats.format_counts = most_common(format_order, formats);
    stats.total_bytes = images.iter().filter_map(|i| i.file_size).sum();
    stats
}

fn fmt_summary(v: Summary) -> String {
    format!("{:.1} / {:.1} / {:.1} / {:.1}", v.0, v.1, v.2, v.3)
}

/// `format_bytes` from the statistics pane.
pub fn format_bytes(total: u64) -> String {
    let mut size = total as f64;
    for unit in ["B", "KB", "MB", "GB"] {
        if size < 1024.0 {
            return format!("{size:.1} {unit}");
        }
        size /= 1024.0;
    }
    format!("{size:.1} TB")
}

fn join_counts(counts: &[(String, usize)]) -> String {
    counts
        .iter()
        .map(|(k, c)| format!("{k}: {c}"))
        .collect::<Vec<_>>()
        .join(", ")
}

impl DetailedStats {
    /// The text of the pane's "Copy report" button.
    pub fn report(&self, min_side: u32) -> String {
        [
            format!(
                "Images: {} ({} tagged, {} untagged, {} missing caption file)",
                self.image_count,
                self.tagged_image_count,
                self.untagged_image_count,
                self.missing_caption_file_count
            ),
            format!(
                "Unique tags: {} ({} instances, {} used once)",
                self.unique_tag_count, self.tag_instance_count, self.singleton_tag_count
            ),
            format!(
                "Tags per image (mean/median/min/max): {}",
                fmt_summary(self.tags_per_image)
            ),
            format!(
                "Caption chars (mean/median/min/max): {}",
                fmt_summary(self.caption_chars)
            ),
            format!(
                "Tokens (mean/median/min/max): {} ({} over {})",
                fmt_summary(self.token_counts),
                self.over_token_limit_count,
                MAX_TOKEN_COUNT
            ),
            format!(
                "Duplicate caption groups: {}",
                self.duplicate_caption_groups
            ),
            format!(
                "Megapixels (mean/median/min/max): {}",
                fmt_summary(self.megapixels)
            ),
            format!("Small images (< {min_side}px): {}", self.small_image_count),
            format!("Total size on disk: {}", format_bytes(self.total_bytes)),
            format!("Aspect ratios: {}", join_counts(&self.aspect_ratio_buckets)),
            format!("Formats: {}", join_counts(&self.format_counts)),
        ]
        .join("\n")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image_entry::ImageEntry;
    use std::path::PathBuf;

    fn entry(tags: &[&str], dimensions: Option<(u32, u32)>) -> ImageEntry {
        ImageEntry {
            path: PathBuf::from("/x.png"),
            dimensions,
            tags: tags.iter().map(|tag| tag.to_string()).collect(),
            file_size: None,
            has_caption_file: true,
            thumbnail: None,
        }
    }

    #[test]
    fn computes_counts_and_frequencies() {
        let images = vec![
            entry(&["1girl", "blue eyes"], Some((800, 600))),
            entry(&["1girl"], Some((600, 800))),
            entry(&[], Some((500, 500))),
        ];
        let stats = compute(&images, 5);
        assert_eq!(stats.total_images, 3);
        assert_eq!(stats.tagged_images, 2);
        assert_eq!(stats.untagged_images, 1);
        assert_eq!(stats.total_tags, 3);
        assert!((stats.average_tags_per_image - 1.0).abs() < 1e-9);
        assert_eq!(stats.unique_tags, 2);
        assert_eq!(stats.top_tags[0], ("1girl".to_string(), 2));
        assert_eq!(stats.top_tags[1], ("blue eyes".to_string(), 1));
        assert_eq!(stats.dimensions_known, 3);
        // landscape, square-ish, portrait
        assert_eq!(stats.ratio_summary, (1, 1, 1));
    }

    #[test]
    fn merged_suggestions_put_dataset_tags_first() {
        let images = vec![
            entry(&["blue eyes", "blush"], None),
            entry(&["blue eyes"], None),
        ];
        let external = vec![
            ("blue hair".to_string(), 900),
            ("blue eyes".to_string(), 800),
            ("blush".to_string(), 700),
        ];
        let got = merged_suggestions(&images, &external, "BLUE", 10);
        assert_eq!(
            got,
            vec![("blue eyes".to_string(), 2), ("blue hair".to_string(), 900)]
        );
        assert!(merged_suggestions(&images, &external, "", 10).is_empty());
        assert_eq!(merged_suggestions(&images, &external, "bl", 1).len(), 1);
    }

    #[test]
    fn detailed_stats() {
        let mut a = entry(&["x", "y"], Some((1000, 1000)));
        a.path = PathBuf::from("/a.PNG");
        let mut b = entry(&["x", "y"], Some((1920, 1080)));
        b.path = PathBuf::from("/b.jpg");
        b.file_size = Some(2048);
        let c = entry(&[], Some((100, 300)));
        let stats = compute_detailed(&[a, b, c], ", ", &|caption| caption.len(), 512);
        assert_eq!(stats.duplicate_caption_groups, 1);
        assert_eq!(stats.singleton_tag_count, 0);
        assert_eq!(stats.small_image_count, 1);
        assert_eq!(stats.tags_per_image, (4.0 / 3.0, 2.0, 0.0, 2.0));
        assert_eq!(stats.total_bytes, 2048);
        assert_eq!(stats.aspect_ratio_buckets[0], ("1:1".to_string(), 1));
        assert_eq!(stats.format_counts[0], ("png".to_string(), 2));
        assert_eq!(summarize(&[1.0, 2.0, 3.0, 10.0]).1, 2.5);
        assert_eq!(format_bytes(2048), "2.0 KB");
        assert_eq!(aspect_ratio_bucket(100, 300), "other");
    }
}
