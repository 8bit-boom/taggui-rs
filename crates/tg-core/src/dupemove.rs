//! Move extra copies of near-duplicate images aside. Nothing here deletes a
//! file: a duplicate is relocated into a `duplicates` subfolder together
//! with its caption files, and an existing file is never overwritten.

use std::io;
use std::path::{Path, PathBuf};

use crate::image_entry::with_txt_suffix;

/// Name of the subfolder of the dataset folder that receives moved
/// duplicates.
pub const DUPLICATES_DIR_NAME: &str = "duplicates";

/// For each duplicate group, plan a move for every member except the first
/// one (the lowest index), which is kept. Returns `(index, path)` pairs in
/// group order. Indices that do not exist in `images` are ignored.
pub fn plan_moves(groups: &[Vec<usize>], images: &[PathBuf]) -> Vec<(usize, PathBuf)> {
    let mut moves = Vec::new();
    for group in groups {
        let mut members: Vec<usize> = group
            .iter()
            .copied()
            .filter(|&index| index < images.len())
            .collect();
        members.sort_unstable();
        members.dedup();
        for &index in members.iter().skip(1) {
            moves.push((index, images[index].clone()));
        }
    }
    moves
}

/// Move the image at `from` into `dest_dir` (created if missing), along with
/// its sidecar `<stem>.txt` and `<stem>.think.txt` when they exist.
///
/// Never overwrites: if the target name is taken, `_1`, `_2`, ... is added to
/// the stem (before the extension) until the image and its sidecars all have
/// free names. Returns the new image path.
///
/// Uses `rename`, falling back to copy-then-remove when rename fails (for
/// example across devices). If a sidecar move fails, the image has already
/// moved and the error is returned; the caller should treat that as a failure.
pub fn move_aside(from: &Path, dest_dir: &Path) -> io::Result<PathBuf> {
    std::fs::create_dir_all(dest_dir)?;
    let stem = from
        .file_stem()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "image path has no file name"))?
        .to_string_lossy()
        .into_owned();
    let extension = from
        .extension()
        .map(|ext| ext.to_string_lossy().into_owned());
    let caption_from = with_txt_suffix(from);
    let think_from = from.with_extension("think.txt");
    let has_caption = caption_from.is_file();
    let has_think = think_from.is_file();

    let mut attempt = 0usize;
    let (target, caption_target, think_target) = loop {
        let name = if attempt == 0 {
            stem.clone()
        } else {
            format!("{stem}_{attempt}")
        };
        let image_name = match &extension {
            Some(ext) => format!("{name}.{ext}"),
            None => name.clone(),
        };
        let image_target = dest_dir.join(image_name);
        let caption_target = dest_dir.join(format!("{name}.txt"));
        let think_target = dest_dir.join(format!("{name}.think.txt"));
        let taken = is_taken(&image_target)
            || (has_caption && is_taken(&caption_target))
            || (has_think && is_taken(&think_target));
        if !taken {
            break (image_target, caption_target, think_target);
        }
        attempt += 1;
    };

    move_file(from, &target)?;
    if has_caption {
        move_file(&caption_from, &caption_target)?;
    }
    if has_think {
        move_file(&think_from, &think_target)?;
    }
    Ok(target)
}

/// Whether anything (file, folder or broken symlink) already sits at `path`.
fn is_taken(path: &Path) -> bool {
    std::fs::symlink_metadata(path).is_ok()
}

/// Rename `from` to `to`, or copy and remove when rename fails. `to` must be
/// free: `rename` would silently replace it on Unix.
fn move_file(from: &Path, to: &Path) -> io::Result<()> {
    match std::fs::rename(from, to) {
        Ok(()) => Ok(()),
        Err(_) => {
            std::fs::copy(from, to)?;
            std::fs::remove_file(from)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn write(path: &Path, text: &str) {
        fs::write(path, text).unwrap();
    }

    #[test]
    fn plan_moves_keeps_first_of_each_group() {
        let images: Vec<PathBuf> = (0..6)
            .map(|i| PathBuf::from(format!("img_{i}.png")))
            .collect();
        let groups = vec![vec![0, 2, 4], vec![1, 3]];
        let moves = plan_moves(&groups, &images);
        assert_eq!(
            moves,
            vec![
                (2, PathBuf::from("img_2.png")),
                (4, PathBuf::from("img_4.png")),
                (3, PathBuf::from("img_3.png")),
            ]
        );
    }

    #[test]
    fn plan_moves_empty_and_out_of_range_indices() {
        let images = vec![PathBuf::from("a.png"), PathBuf::from("b.png")];
        assert!(plan_moves(&[], &images).is_empty());
        // Index 9 does not exist, so the kept member is 0 and only 1 moves.
        let moves = plan_moves(&[vec![0, 1, 9]], &images);
        assert_eq!(moves, vec![(1, PathBuf::from("b.png"))]);
        // A group that only has one valid member plans nothing.
        assert!(plan_moves(&[vec![1, 7]], &images).is_empty());
    }

    #[test]
    fn move_aside_moves_image_and_sidecars() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let image = root.join("a.png");
        write(&image, "pixels");
        write(&root.join("a.txt"), "1girl");
        write(&root.join("a.think.txt"), "reasoning");

        let dest = root.join(DUPLICATES_DIR_NAME);
        let target = move_aside(&image, &dest).unwrap();

        assert_eq!(target, dest.join("a.png"));
        assert_eq!(fs::read_to_string(dest.join("a.png")).unwrap(), "pixels");
        assert_eq!(fs::read_to_string(dest.join("a.txt")).unwrap(), "1girl");
        assert_eq!(
            fs::read_to_string(dest.join("a.think.txt")).unwrap(),
            "reasoning"
        );
        assert!(!image.exists());
        assert!(!root.join("a.txt").exists());
        assert!(!root.join("a.think.txt").exists());
    }

    #[test]
    fn move_aside_handles_name_collision_without_overwriting() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let dest = root.join(DUPLICATES_DIR_NAME);
        fs::create_dir_all(&dest).unwrap();
        write(&dest.join("a.png"), "older");
        write(&dest.join("a.txt"), "older caption");
        let image = root.join("a.png");
        write(&image, "newer");
        write(&root.join("a.txt"), "newer caption");

        let target = move_aside(&image, &dest).unwrap();

        assert_eq!(target, dest.join("a_1.png"));
        assert_eq!(fs::read_to_string(dest.join("a.png")).unwrap(), "older");
        assert_eq!(
            fs::read_to_string(dest.join("a.txt")).unwrap(),
            "older caption"
        );
        assert_eq!(fs::read_to_string(dest.join("a_1.png")).unwrap(), "newer");
        assert_eq!(
            fs::read_to_string(dest.join("a_1.txt")).unwrap(),
            "newer caption"
        );
    }

    #[test]
    fn move_aside_collision_only_on_sidecar_still_renames_pair() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let dest = root.join(DUPLICATES_DIR_NAME);
        fs::create_dir_all(&dest).unwrap();
        // Only the caption name is taken in the destination.
        write(&dest.join("b.txt"), "unrelated");
        let image = root.join("b.jpg");
        write(&image, "jpg");
        write(&root.join("b.txt"), "mine");

        let target = move_aside(&image, &dest).unwrap();

        assert_eq!(target, dest.join("b_1.jpg"));
        assert_eq!(fs::read_to_string(dest.join("b.txt")).unwrap(), "unrelated");
        assert_eq!(fs::read_to_string(dest.join("b_1.txt")).unwrap(), "mine");
    }

    #[test]
    fn move_aside_missing_sidecar_moves_only_image() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let image = root.join("solo.webp");
        write(&image, "webp");
        let dest = root.join(DUPLICATES_DIR_NAME);

        let target = move_aside(&image, &dest).unwrap();

        assert_eq!(target, dest.join("solo.webp"));
        assert!(target.exists());
        assert!(!dest.join("solo.txt").exists());
        assert!(!dest.join("solo.think.txt").exists());
        assert!(!image.exists());
    }

    #[test]
    fn move_aside_creates_nested_destination() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let image = root.join("n.png");
        write(&image, "n");
        let dest = root.join("x").join("y").join(DUPLICATES_DIR_NAME);

        let target = move_aside(&image, &dest).unwrap();

        assert!(dest.is_dir());
        assert_eq!(target, dest.join("n.png"));
        assert!(target.exists());
    }
}
