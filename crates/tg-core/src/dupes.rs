//! Near-duplicate image finder (report only).
//!
//! Each image is reduced to a 64-bit difference hash (dHash): the image is
//! shrunk to 9x8 grayscale pixels and every pixel is compared with its right
//! neighbour. Visually similar images (resized, re-encoded, brightness
//! shifted) produce hashes that differ in only a few bits, so grouping by
//! Hamming distance finds them. Nothing here touches the files themselves.

use std::collections::BTreeMap;
use std::path::Path;

use image::imageops::FilterType;

use crate::imageio::open_image;

/// Width of the grayscale grid the hash is computed from (one extra column
/// so each of the 8 columns has a right-hand neighbour).
const HASH_WIDTH: usize = 9;
/// Height of the grayscale grid (8 rows, giving 8 * 8 = 64 comparisons).
const HASH_HEIGHT: usize = 8;

/// Difference hash of a 9x8 grayscale grid given in row-major order.
///
/// Bit `y * 8 + x` is set when `pixel(x, y) > pixel(x + 1, y)`. Returns 0
/// (rather than panicking) when the grid is smaller than 9x8 or `pixels`
/// holds fewer than `width * height` values. Only the leftmost 9 columns and
/// top 8 rows are read when the grid is larger.
pub fn dhash_from_gray(pixels: &[u8], width: usize, height: usize) -> u64 {
    if width < HASH_WIDTH || height < HASH_HEIGHT || pixels.len() < width * height {
        return 0;
    }
    let mut hash = 0u64;
    for y in 0..HASH_HEIGHT {
        for x in 0..HASH_WIDTH - 1 {
            let left = pixels[y * width + x];
            let right = pixels[y * width + x + 1];
            if left > right {
                hash |= 1u64 << (y * (HASH_WIDTH - 1) + x);
            }
        }
    }
    hash
}

/// Decode an image file (sniffing its real format, like the rest of the
/// app) and return its difference hash. `None` if the file cannot be read or
/// decoded.
pub fn dhash_file(path: &Path) -> Option<u64> {
    let image = open_image(path).ok()?;
    let gray = image
        .grayscale()
        .resize_exact(HASH_WIDTH as u32, HASH_HEIGHT as u32, FilterType::Triangle)
        .to_luma8();
    Some(dhash_from_gray(gray.as_raw(), HASH_WIDTH, HASH_HEIGHT))
}

/// Number of differing bits between two hashes.
pub fn hamming(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

/// Group `(id, hash)` pairs whose hashes are within `max_distance` bits of
/// each other. Grouping is transitive: if A is close to B and B is close to
/// C, all three form one group even when A and C are farther apart.
///
/// Only groups with at least two members are returned. Each group lists its
/// ids in ascending order, and the groups are sorted by their first id.
///
/// Compares every pair, so it runs in O(n^2) time: fine for the few thousand
/// images a dataset usually holds.
pub fn group_similar(hashes: &[(usize, u64)], max_distance: u32) -> Vec<Vec<usize>> {
    let mut parent: Vec<usize> = (0..hashes.len()).collect();

    fn find(parent: &mut [usize], mut node: usize) -> usize {
        while parent[node] != node {
            parent[node] = parent[parent[node]];
            node = parent[node];
        }
        node
    }

    for i in 0..hashes.len() {
        for j in (i + 1)..hashes.len() {
            if hamming(hashes[i].1, hashes[j].1) <= max_distance {
                let root_i = find(&mut parent, i);
                let root_j = find(&mut parent, j);
                if root_i != root_j {
                    parent[root_j] = root_i;
                }
            }
        }
    }

    let mut members: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (position, (id, _)) in hashes.iter().enumerate() {
        let root = find(&mut parent, position);
        members.entry(root).or_default().push(*id);
    }

    let mut groups: Vec<Vec<usize>> = members
        .into_values()
        .filter(|group| group.len() >= 2)
        .map(|mut group| {
            group.sort_unstable();
            group
        })
        .collect();
    groups.sort_by_key(|group| group[0]);
    groups
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn flat_image_hashes_to_zero() {
        let pixels = vec![0u8; 72];
        assert_eq!(dhash_from_gray(&pixels, 9, 8), 0);
        let pixels = vec![200u8; 72];
        assert_eq!(dhash_from_gray(&pixels, 9, 8), 0);
    }

    #[test]
    fn short_or_small_grid_returns_zero() {
        assert_eq!(dhash_from_gray(&[1, 2, 3], 9, 8), 0);
        assert_eq!(dhash_from_gray(&[0u8; 72], 8, 8), 0);
        assert_eq!(dhash_from_gray(&[0u8; 72], 9, 7), 0);
    }

    #[test]
    fn left_to_right_gradient_has_known_patterns() {
        // Brightness falls left to right: every left pixel is brighter than
        // its right neighbour, so all 64 bits are set.
        let falling: Vec<u8> = (0..8 * 9).map(|i| 255 - ((i % 9) as u8) * 30).collect();
        assert_eq!(dhash_from_gray(&falling, 9, 8), u64::MAX);
        // Brightness rises left to right: no bit is set.
        let rising: Vec<u8> = (0..8 * 9).map(|i| ((i % 9) as u8) * 30).collect();
        assert_eq!(dhash_from_gray(&rising, 9, 8), 0);
    }

    #[test]
    fn single_comparisons_map_to_expected_bits() {
        // Only pixel (1, 0) is bright: bit 1 (pixel 1 > pixel 2) is set.
        let mut pixels = vec![0u8; 72];
        pixels[1] = 100;
        assert_eq!(dhash_from_gray(&pixels, 9, 8), 0b10);
        // Only pixel (0, 1) is bright: bit 8 (row 1, column 0) is set.
        let mut pixels = vec![0u8; 72];
        pixels[9] = 100;
        assert_eq!(dhash_from_gray(&pixels, 9, 8), 1 << 8);
    }

    #[test]
    fn hamming_counts_differing_bits() {
        assert_eq!(hamming(0, 0), 0);
        assert_eq!(hamming(0b1011, 0b0001), 2);
        assert_eq!(hamming(u64::MAX, 0), 64);
    }

    #[test]
    fn grouping_is_transitive_and_respects_threshold() {
        // A and B differ by 3 bits, B and C by 3 bits, A and C by 6.
        let a = 0b0u64;
        let b = 0b111u64;
        let c = 0b111_111u64;
        let hashes = [(10, a), (11, b), (12, c)];
        // Threshold 3 links A-B and B-C, so all three chain together.
        assert_eq!(group_similar(&hashes, 3), vec![vec![10, 11, 12]]);
        // Threshold 0 links nothing: every image is a singleton and dropped.
        assert!(group_similar(&hashes, 0).is_empty());
        // Threshold 2 links nothing either (all pairs are 3 or more apart).
        assert!(group_similar(&hashes, 2).is_empty());
        // Threshold 6 links everything.
        assert_eq!(group_similar(&hashes, 6), vec![vec![10, 11, 12]]);
    }

    #[test]
    fn singletons_dropped_and_groups_ordered() {
        let far = u64::MAX;
        let hashes = [
            (7, 0b1u64),
            (3, far),
            (5, 0b11u64),
            (9, far),
            (2, 0b1u64),
            (4, u64::MAX / 2 + 1),
        ];
        // 7 and 5 and 2 are close: 2-7 (distance 0) and 5-7 (distance 1).
        // 3 and 9 are identical, so they group. 4 stands alone.
        let groups = group_similar(&hashes, 1);
        assert_eq!(groups, vec![vec![2, 5, 7], vec![3, 9]]);
    }

    #[test]
    fn empty_input_gives_no_groups() {
        assert!(group_similar(&[], 4).is_empty());
        assert!(group_similar(&[(0, 0)], 4).is_empty());
    }

    fn temp_dir_unique(label: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let dir =
            std::env::temp_dir().join(format!("tg-dupes-{label}-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn dhash_file_matches_identical_and_brightness_shifted_copies() {
        let dir = temp_dir_unique("file");
        let base = image::RgbImage::from_fn(40, 40, |x, y| {
            image::Rgb([(x * 6) as u8, (y * 6) as u8, 128])
        });
        let shifted = image::RgbImage::from_fn(40, 40, |x, y| {
            image::Rgb([(x * 6 + 10) as u8, (y * 6 + 10) as u8, 138])
        });
        let first = dir.join("first.png");
        let copy = dir.join("copy.png");
        let brighter = dir.join("brighter.png");
        base.save(&first).unwrap();
        std::fs::copy(&first, &copy).unwrap();
        shifted.save(&brighter).unwrap();

        let hash_first = dhash_file(&first).expect("decodes");
        let hash_copy = dhash_file(&copy).expect("decodes");
        let hash_brighter = dhash_file(&brighter).expect("decodes");
        assert_eq!(hamming(hash_first, hash_copy), 0);
        assert!(hamming(hash_first, hash_brighter) <= 4);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dhash_file_none_for_missing_or_non_image() {
        let dir = temp_dir_unique("missing");
        assert_eq!(dhash_file(&dir.join("absent.png")), None);
        let text = dir.join("notes.png");
        std::fs::write(&text, "not an image at all").unwrap();
        assert_eq!(dhash_file(&text), None);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
