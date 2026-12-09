//! The waker bookkeeping shared by ComboBee's hand-written futures.

use std::sync::Mutex;
use std::task::Waker;

/// Wakers of tasks waiting for one event. Every [`WakerSet::wake_all`] drains the set, so a task
/// registers again each time it is polled and finds the event still pending.
#[derive(Default)]
pub(crate) struct WakerSet {
    wakers: Mutex<Vec<Waker>>,
}

impl WakerSet {
    pub(crate) fn register(&self, waker: &Waker) {
        let mut wakers = self.wakers.lock().expect("waker set lock poisoned");
        // `will_wake` dedupes repeated polls by the same task so the set does not grow per poll.
        if wakers.iter().all(|known| !known.will_wake(waker)) {
            wakers.push(waker.clone());
        }
    }

    pub(crate) fn wake_all(&self) {
        // Take the wakers out first and wake them with the lock released, because waking can run
        // arbitrary executor code that may poll and re-register right away.
        let wakers = self
            .wakers
            .lock()
            .map(|mut wakers| std::mem::take(&mut *wakers))
            .unwrap_or_default();
        for waker in wakers {
            waker.wake();
        }
    }
}
