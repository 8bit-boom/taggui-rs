use super::*;

#[test]
fn jump_and_page_selection() {
    let mut app = app_with(30);
    app.jump_selection(true);
    assert_eq!(app.selected, Some(29));
    app.jump_selection(false);
    assert_eq!(app.selected, Some(0));
    app.move_selection(10);
    assert_eq!(app.selected, Some(10));
    app.move_selection(-100);
    assert_eq!(app.selected, Some(0));
    app.visible_indices = vec![3, 5, 7];
    app.jump_selection(true);
    assert_eq!(app.selected, Some(7));
}

fn app_with(n: usize) -> TagGuiApp {
    let mut app = TagGuiApp::new(Settings::default());
    app.images = (0..n)
        .map(|i| ImageEntry {
            path: PathBuf::from(format!("/nonexistent/{i}.png")),
            dimensions: None,
            tags: Vec::new(),
            file_size: None,
            has_caption_file: false,
            thumbnail: None,
        })
        .collect();
    app.visible_indices = (0..n).collect();
    app
}

/// Like `app_with`, but each image points at a real file in `dir` so
/// `apply_caption_at` can write its sidecar.
fn app_with_files(dir: &std::path::Path, n: usize) -> TagGuiApp {
    let mut app = app_with(n);
    for (i, image) in app.images.iter_mut().enumerate() {
        let path = dir.join(format!("{i}.png"));
        std::fs::write(&path, b"dummy").unwrap();
        image.path = path;
    }
    app
}

#[test]
fn grouped_caption_run_is_one_undo_step() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = app_with_files(dir.path(), 3);
    app.push_undo();
    app.undo_grouped = true;
    for i in 0..3 {
        app.apply_caption_at(i, "a cat", CaptionPosition::AfterLastTag);
    }
    assert_eq!(app.undo_stack.len(), 1);
    for image in &app.images {
        assert!(!image.tags.is_empty());
    }
    app.undo();
    for image in &app.images {
        assert!(image.tags.is_empty());
    }
}

#[test]
fn ungrouped_captions_push_one_undo_step_each() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = app_with_files(dir.path(), 3);
    assert!(!app.undo_grouped);
    for i in 0..3 {
        app.apply_caption_at(i, "a cat", CaptionPosition::AfterLastTag);
    }
    assert_eq!(app.undo_stack.len(), 3);
}

#[test]
fn ctrl_and_shift_selection() {
    let mut app = app_with(6);
    app.click_image(1, false, false);
    app.click_image(3, true, false);
    assert_eq!(app.selection_targets(), vec![1, 3]);
    app.click_image(1, true, false); // toggle off
    assert_eq!(app.selection_targets(), vec![3]);
    assert_eq!(app.selected, Some(3));
    app.click_image(2, false, false);
    app.click_image(5, false, true);
    assert_eq!(app.selection_targets(), vec![2, 3, 4, 5]);
    app.click_image(0, false, false);
    assert_eq!(app.selection_targets(), vec![0]);
}

#[test]
fn shortcuts_are_suppressed_while_typing() {
    assert!(shortcut_actions_allowed(false));
    assert!(!shortcut_actions_allowed(true));
}

#[test]
fn caption_failures_record_image_and_run_level_errors() {
    let mut app = app_with(3);
    app.ingest_caption_result(CaptionResult {
        index: 1,
        caption: None,
        error: Some(String::from("bad image")),
        elapsed_seconds: 0.0,
    });
    app.ingest_caption_result(CaptionResult {
        index: 99,
        caption: None,
        error: Some(String::from("no model")),
        elapsed_seconds: 0.0,
    });
    assert_eq!(
        app.caption_failures,
        vec![
            CaptionFailure {
                index: Some(1),
                name: String::from("1.png"),
                error: String::from("bad image"),
            },
            CaptionFailure {
                index: None,
                name: String::from("(model load)"),
                error: String::from("no model"),
            },
        ]
    );
}

#[test]
fn retry_targets_override_targets_and_count() {
    let mut app = app_with(3);
    app.visible_indices = vec![1];
    app.test_run_count = 1;
    app.retry_targets = Some(vec![2, 0]);
    assert_eq!(app.caption_targets(), vec![2, 0]);
    assert_eq!(app.caption_run_target_count(), 2);
}

#[test]
fn next_unreviewed_finds_next_undecided_visible_image() {
    let visible = [0, 1, 2, 3];
    let reviewed: HashSet<usize> = [2].into_iter().collect();
    let flagged = HashSet::new();
    assert_eq!(
        next_unreviewed(&visible, Some(0), &reviewed, &flagged),
        Some(1)
    );
    assert_eq!(
        next_unreviewed(&visible, Some(1), &reviewed, &flagged),
        Some(3)
    );
}

#[test]
fn next_unreviewed_wraps_and_skips_flagged() {
    let visible = [0, 1, 2, 3];
    let reviewed: HashSet<usize> = [0].into_iter().collect();
    let flagged: HashSet<usize> = [1].into_iter().collect();
    assert_eq!(
        next_unreviewed(&visible, Some(3), &reviewed, &flagged),
        Some(2)
    );
    assert_eq!(
        next_unreviewed(&visible, Some(2), &HashSet::new(), &flagged),
        Some(3)
    );
}

#[test]
fn next_unreviewed_returns_none_when_nothing_is_left() {
    let visible = [4, 5];
    let reviewed: HashSet<usize> = [4].into_iter().collect();
    let flagged: HashSet<usize> = [5].into_iter().collect();
    assert_eq!(
        next_unreviewed(&visible, Some(4), &reviewed, &flagged),
        None
    );
    assert_eq!(
        next_unreviewed(&[], None, &HashSet::new(), &HashSet::new()),
        None
    );
}

#[test]
fn next_unreviewed_with_current_not_visible_uses_next_larger_index() {
    let visible = [3, 5, 7];
    let empty = HashSet::new();
    assert_eq!(next_unreviewed(&visible, Some(4), &empty, &empty), Some(5));
    // Past the last visible index: wrap to the start.
    assert_eq!(next_unreviewed(&visible, Some(9), &empty, &empty), Some(3));
    assert_eq!(next_unreviewed(&visible, None, &empty, &empty), Some(3));
}

#[test]
fn review_approve_and_flag_update_sets_and_advance() {
    let mut app = app_with(4);
    app.selected = Some(0);
    app.review_approve();
    assert!(app.reviewed.contains(&0));
    assert_eq!(app.selected, Some(1));

    app.review_flag();
    assert!(app.flagged.contains(&1));
    assert!(!app.reviewed.contains(&1));
    assert_eq!(app.selected, Some(2));

    // Flagging an approved image drops its approval; approving drops a flag.
    app.reviewed.insert(2);
    app.selected = Some(2);
    app.review_flag();
    assert!(app.flagged.contains(&2));
    assert!(!app.reviewed.contains(&2));
    app.selected = Some(1);
    app.review_approve();
    assert!(app.reviewed.contains(&1));
    assert!(!app.flagged.contains(&1));
}

#[test]
fn review_without_selection_changes_nothing() {
    let mut app = app_with(2);
    app.review_approve();
    app.review_flag();
    assert!(app.reviewed.is_empty());
    assert!(app.flagged.is_empty());
    assert_eq!(app.selected, None);
}

#[test]
fn clear_review_results_empties_both_sets() {
    let mut app = app_with(3);
    app.reviewed.insert(0);
    app.flagged.insert(1);
    app.clear_review_results();
    assert!(app.reviewed.is_empty());
    assert!(app.flagged.is_empty());
}

#[test]
fn retry_failed_captions_without_failures_does_nothing() {
    let mut app = app_with(2);
    app.retry_failed_captions();
    assert_eq!(app.retry_targets, None);
    assert!(!app.caption_running);
}

#[test]
fn chain_runs_one_selected_image_not_all_visible() {
    let mut app = app_with(5);
    // One image selected: only that image, not every visible one.
    app.selected = Some(2);
    assert_eq!(crate::chains::chain_targets(&app), vec![2]);
    // A multi-selection of two or more is used as is.
    app.multi_selected = [1usize, 3].into_iter().collect();
    assert_eq!(crate::chains::chain_targets(&app), vec![1, 3]);
    // Nothing selected: every visible image.
    app.multi_selected.clear();
    app.selected = None;
    assert_eq!(crate::chains::chain_targets(&app), vec![0, 1, 2, 3, 4]);
    // A selected image that is filtered out is not a target.
    app.visible_indices = vec![0, 1];
    app.selected = Some(4);
    assert_eq!(crate::chains::chain_targets(&app), vec![0, 1]);
}
