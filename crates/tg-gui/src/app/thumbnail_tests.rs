use super::*;

#[test]
fn nothing_evicted_at_or_under_cap() {
    let cached: Vec<usize> = (0..5).collect();
    assert!(indices_to_evict(&cached, 0, 5).is_empty());
    assert!(indices_to_evict(&cached, 0, 10).is_empty());
    assert!(indices_to_evict(&[], 0, 0).is_empty());
}

#[test]
fn evicts_farthest_from_focus() {
    // Focus 10. Distances: 0->10, 8->2, 9->1, 10->0, 11->1, 12->2.
    // Keeping the three nearest (10, 9, 11) evicts 0, 8 and 12.
    let cached = [0, 8, 9, 10, 11, 12];
    let mut evicted = indices_to_evict(&cached, 10, 3);
    evicted.sort_unstable();
    assert_eq!(evicted, vec![0, 8, 12]);
}

#[test]
fn eviction_ties_are_deterministic() {
    // Focus 2: indices 1 and 3 are both at distance 1. Keeping one
    // evicts the higher index, every time.
    let cached = [3, 1];
    assert_eq!(indices_to_evict(&cached, 2, 1), vec![3]);
    assert_eq!(indices_to_evict(&cached, 2, 1), vec![3]);
}

#[test]
fn stale_results_are_rejected() {
    assert!(accept_thumbnail(3, 3));
    assert!(!accept_thumbnail(3, 2));
    assert!(!accept_thumbnail(3, 4));
    assert!(is_stale_request(2, 3));
    assert!(!is_stale_request(3, 3));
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

fn queued(app: &TagGuiApp) -> Vec<usize> {
    app.thumbnail_requests
        .lock()
        .unwrap()
        .iter()
        .map(|request| request.1)
        .collect()
}

#[test]
fn requests_are_queued_front_first() {
    let mut app = app_with(10);
    app.request_thumbnails([4, 5, 6].into_iter());
    assert_eq!(queued(&app), vec![4, 5, 6]);
    assert!(app.thumb_pending.contains(&4));
    assert!(app.thumb_pending.contains(&6));
}

#[test]
fn requests_skip_pending_and_out_of_range() {
    let mut app = app_with(10);
    app.request_thumbnails([1, 2].into_iter());
    // 1 and 2 are pending (not cached), 42 is out of range.
    app.request_thumbnails([1, 2, 3, 42].into_iter());
    assert_eq!(queued(&app), vec![1, 2, 3]);
    assert_eq!(app.thumb_pending.len(), 3);
}

#[test]
fn requests_skip_cached() {
    let mut app = app_with(4);
    let ctx = egui::Context::default();
    let texture = ctx.load_texture("t", ColorImage::example(), TextureOptions::default());
    app.thumbnails.insert(0, texture);
    app.request_thumbnails([0, 1].into_iter());
    assert_eq!(queued(&app), vec![1]);
}

#[test]
fn new_wanted_set_drops_stale_queue_entries() {
    let mut app = app_with(10);
    app.request_thumbnails([0, 1, 2, 3].into_iter());
    assert_eq!(queued(&app), vec![0, 1, 2, 3]);
    // Scrolled away: only 7 and 8 are wanted now.
    app.request_thumbnails([7, 8].into_iter());
    assert_eq!(queued(&app), vec![7, 8]);
    assert!(!app.thumb_pending.contains(&0));
    assert!(app.thumb_pending.contains(&7));
    assert_eq!(app.thumb_pending.len(), 2);
}

#[test]
fn folder_change_clears_queue_and_pending() {
    let mut app = app_with(5);
    app.request_thumbnails([0, 1].into_iter());
    let before = app.thumb_generation;
    app.reset_thumbnails();
    assert_eq!(app.thumb_generation, before + 1);
    assert!(queued(&app).is_empty());
    assert!(app.thumb_pending.is_empty());
}
