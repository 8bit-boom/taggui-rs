//! Prepare the next items on a second thread while the current one is being
//! processed (image decoding ahead of inference).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::sync_channel;

/// Run `prepare` for each item on one producer thread and `consume` the
/// results, in order, on the calling thread. At most `ahead` prepared items
/// wait in the queue (plus the one the producer is holding). Setting
/// `cancel` stops both sides before their next item.
pub fn run_prefetched<I: Send, T: Send>(
    items: impl IntoIterator<Item = I> + Send,
    ahead: usize,
    cancel: &AtomicBool,
    prepare: impl Fn(&I) -> T + Send,
    mut consume: impl FnMut(I, T),
) {
    std::thread::scope(|scope| {
        // The receiver lives in this closure: leaving the loop below drops
        // it, which unblocks a producer waiting on a full queue.
        let (sender, receiver) = sync_channel(ahead);
        scope.spawn(move || {
            for item in items {
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                let prepared = prepare(&item);
                if sender.send((item, prepared)).is_err() {
                    break;
                }
            }
        });
        for (item, prepared) in receiver {
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            consume(item, prepared);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn results_arrive_in_order() {
        let mut seen = Vec::new();
        run_prefetched(
            0..20,
            2,
            &AtomicBool::new(false),
            |item| item * 10,
            |item, prepared| seen.push((item, prepared)),
        );
        assert_eq!(seen, (0..20).map(|i| (i, i * 10)).collect::<Vec<_>>());
    }

    #[test]
    fn cancel_mid_run_returns() {
        let cancel = AtomicBool::new(false);
        let mut seen = Vec::new();
        run_prefetched(
            0..1000,
            2,
            &cancel,
            |_| (),
            |item, ()| {
                seen.push(item);
                if item == 3 {
                    // Give the producer time to fill the queue and block.
                    std::thread::sleep(std::time::Duration::from_millis(20));
                    cancel.store(true, Ordering::Relaxed);
                }
            },
        );
        assert_eq!(seen, [0, 1, 2, 3]);
    }

    #[test]
    fn slow_consumer_gets_every_item() {
        let mut seen = Vec::new();
        run_prefetched(
            0..5,
            1,
            &AtomicBool::new(false),
            |item| *item,
            |_, prepared| {
                std::thread::sleep(std::time::Duration::from_millis(5));
                seen.push(prepared);
            },
        );
        assert_eq!(seen, [0, 1, 2, 3, 4]);
    }

    #[test]
    fn no_items_is_fine() {
        run_prefetched(
            Vec::<u32>::new(),
            2,
            &AtomicBool::new(false),
            |_| (),
            |_, ()| panic!("nothing to consume"),
        );
    }

    #[test]
    fn a_failing_item_does_not_stop_the_rest() {
        let mut seen = Vec::new();
        run_prefetched(
            0..4,
            2,
            &AtomicBool::new(false),
            |item| {
                if *item == 1 {
                    Err("bad file")
                } else {
                    Ok(*item)
                }
            },
            |_, prepared| seen.push(prepared),
        );
        assert_eq!(seen, [Ok(0), Err("bad file"), Ok(2), Ok(3)]);
    }
}
