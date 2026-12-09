//! The host event queue: where the broker hands published requests and cancellation signals to the
//! host.
//!
//! The queue is shared by every session of the runtime and has one logical consumer, so several
//! readers compete for its events. A host that drains slower than turns publish receives
//! [`PublishError::QueueFull`](crate::broker::PublishError::QueueFull); cancellation signals are
//! never refused.

use std::collections::VecDeque;
use std::fmt;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::task::{Context, Poll};
use std::time::Duration;

use crate::broker::{CancelReason, CapabilityRequest, RequestKey};
use crate::event::WakeCallback;
use crate::wake::WakerSet;

/// What the host receives from [`HostEventQueue`].
#[derive(Clone, Debug)]
pub enum HostEvent {
    /// A new request to execute (or reject).
    Request(Box<CapabilityRequest>),
    /// ComboBee wants the host to stop a request it has already received. Sent when the request
    /// moves to `CancelRequested` or `TimedOut`; the host still reports the outcome.
    CancelRequested {
        key: RequestKey,
        reason: CancelReason,
    },
}

/// Where the host consumes published requests and cancellation signals, in whichever style fits
/// its architecture; see the [module documentation](self) for the styles. Cloning yields
/// another handle to the same queue.
#[derive(Clone)]
pub struct HostEventQueue {
    inner: Arc<Inner>,
}

/// Why [`HostEventQueue::recv_timeout`] returned without an event.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RecvTimeoutError {
    /// The timeout elapsed with the queue still open and empty.
    Timeout,
    /// The queue is closed and drained.
    Closed,
}

impl fmt::Display for RecvTimeoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Timeout => write!(f, "timed out waiting for a queued event"),
            Self::Closed => write!(f, "queue is closed"),
        }
    }
}

impl std::error::Error for RecvTimeoutError {}

struct Inner {
    state: Mutex<State>,
    condvar: Condvar,
    capacity: usize,
    /// Tasks waiting in [`HostEventQueue::poll_recv`].
    wakers: WakerSet,
}

struct State {
    events: VecDeque<HostEvent>,
    closed: bool,
    wake: Option<WakeCallback>,
    /// Changes whenever a turn settles; see [`HostEventQueue::wait_epoch`].
    epoch: u64,
}

impl HostEventQueue {
    pub(crate) fn new(capacity: usize) -> Self {
        Self {
            inner: Arc::new(Inner {
                state: Mutex::new(State {
                    events: VecDeque::new(),
                    closed: false,
                    wake: None,
                    epoch: 0,
                }),
                condvar: Condvar::new(),
                capacity,
                wakers: WakerSet::default(),
            }),
        }
    }

    /// Returns the next event without blocking, or `None` if the queue is empty.
    pub fn try_recv(&self) -> Option<HostEvent> {
        self.lock().events.pop_front()
    }

    /// Polls for the next event without blocking.
    ///
    /// Returns `Poll::Pending` while the queue is empty and open, and `Poll::Ready(None)` once the
    /// runtime has shut down and the queue is drained. The waker is notified when an event arrives
    /// or the queue closes.
    pub fn poll_recv(&self, cx: &mut Context<'_>) -> Poll<Option<HostEvent>> {
        let mut state = self.lock();
        if let Some(event) = state.events.pop_front() {
            return Poll::Ready(Some(event));
        }
        if state.closed {
            return Poll::Ready(None);
        }
        self.inner.wakers.register(cx.waker());
        Poll::Pending
    }

    /// Returns an iterator that pops at most `max` events, oldest first.
    ///
    /// Each step takes the queue lock only for that pop and releases it before the caller handles
    /// the event, so a host loop may bound its work per iteration without blocking publishers.
    pub fn drain(&self, max: usize) -> impl Iterator<Item = HostEvent> + '_ {
        std::iter::from_fn(|| self.try_recv()).take(max)
    }

    /// Blocks until an event arrives, or returns `None` once the runtime has shut down and the
    /// queue is drained.
    pub fn recv(&self) -> Option<HostEvent> {
        let mut state = self
            .inner
            .condvar
            .wait_while(self.lock(), |state| {
                state.events.is_empty() && !state.closed
            })
            .unwrap_or_else(PoisonError::into_inner);
        state.events.pop_front()
    }

    /// Blocks up to `timeout`, distinguishing a timeout from a closed and drained queue. The
    /// timeout is real time, whatever clock the runtime uses.
    pub fn recv_timeout(&self, timeout: Duration) -> Result<HostEvent, RecvTimeoutError> {
        let (mut state, _) = self
            .inner
            .condvar
            .wait_timeout_while(self.lock(), timeout, |state| {
                state.events.is_empty() && !state.closed
            })
            .unwrap_or_else(PoisonError::into_inner);
        match state.events.pop_front() {
            Some(event) => Ok(event),
            None if state.closed => Err(RecvTimeoutError::Closed),
            None => Err(RecvTimeoutError::Timeout),
        }
    }
    /// The callback runs without ComboBee locks held, for example to wake a UI event loop.
    ///
    /// A burst of events may run the callback once per event, so it should be cheap and
    /// idempotent; posting one user event or requesting one redraw is enough.
    pub fn set_wake(&self, wake: Option<WakeCallback>) {
        self.lock().wake = wake;
    }

    /// The number of events waiting for the host.
    pub fn len(&self) -> usize {
        self.lock().events.len()
    }

    /// Whether no events are waiting for the host.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether another request fits under the capacity. Callers must serialize producers, because
    /// the answer is stale as soon as someone else pushes.
    pub(crate) fn has_room(&self) -> bool {
        self.len() < self.inner.capacity
    }

    /// Queues an event without a capacity check, even after the queue closed, so urgent signals
    /// such as cancellations are never refused. Returns the wake callback for the caller to run
    /// once its own locks are released.
    pub(crate) fn push(&self, event: HostEvent) -> Option<WakeCallback> {
        let mut state = self.lock();
        state.events.push_back(event);
        let wake = state.wake.clone();
        drop(state);
        self.inner.condvar.notify_all();
        self.inner.wakers.wake_all();
        wake
    }

    /// Removes the queued events for which `keep` returns false.
    pub(crate) fn retain(&self, keep: impl FnMut(&HostEvent) -> bool) {
        self.lock().events.retain(keep);
    }

    /// Queued events are still handed out; receivers then see the end of the queue.
    pub(crate) fn close(&self) {
        self.lock().closed = true;
        self.inner.condvar.notify_all();
        self.inner.wakers.wake_all();
    }

    // `TurnHandle::next_step` waits for either an event or a turn settling. The epoch changes
    // whenever a turn settles, and it is read under the same lock as the event pop, so a
    // settlement between `poll_or_epoch` and `wait_epoch` is never missed.
    pub(crate) fn bump_epoch(&self) {
        let mut state = self.lock();
        state.epoch = state.epoch.wrapping_add(1);
        drop(state);
        self.inner.condvar.notify_all();
    }

    pub(crate) fn poll_or_epoch(&self) -> (Option<HostEvent>, u64) {
        let mut state = self.lock();
        (state.events.pop_front(), state.epoch)
    }

    /// Blocks until an event is queued or the epoch moved past `seen_epoch`. Returns `false` only
    /// when `timeout` ran out first.
    pub(crate) fn wait_epoch(&self, seen_epoch: u64, timeout: Option<Duration>) -> bool {
        let waiting = |state: &mut State| state.events.is_empty() && state.epoch == seen_epoch;
        let state = self.lock();
        match timeout {
            None => {
                let _state = self
                    .inner
                    .condvar
                    .wait_while(state, waiting)
                    .unwrap_or_else(PoisonError::into_inner);
                true
            }
            Some(timeout) => {
                let (_state, result) = self
                    .inner
                    .condvar
                    .wait_timeout_while(state, timeout, waiting)
                    .unwrap_or_else(PoisonError::into_inner);
                !result.timed_out()
            }
        }
    }

    // Every critical section is a short `VecDeque` operation that cannot leave the state
    // half-updated, so a poisoned lock is still consistent and is used as is.
    fn lock(&self) -> MutexGuard<'_, State> {
        self.inner
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::{Wake, Waker};

    use super::*;

    fn queue(capacity: usize) -> HostEventQueue {
        HostEventQueue::new(capacity)
    }

    fn event(number: u32) -> HostEvent {
        HostEvent::CancelRequested {
            key: RequestKey::new("session", format!("request_{number}")),
            reason: CancelReason::Shutdown,
        }
    }

    fn number(event: HostEvent) -> String {
        match event {
            HostEvent::CancelRequested { key, .. } => key.request_id,
            HostEvent::Request(_) => unreachable!("tests queue only cancellations"),
        }
    }

    #[derive(Default)]
    struct WakeCounter(AtomicUsize);

    impl Wake for WakeCounter {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn drain_stops_at_the_limit_and_keeps_the_rest() {
        let queue = queue(8);
        queue.push(event(1));
        queue.push(event(2));
        assert_eq!(queue.len(), 2);
        let mut one = queue.drain(1);
        assert_eq!(one.next().map(number).as_deref(), Some("request_1"));
        assert!(one.next().is_none());
        assert_eq!(queue.len(), 1);
        assert_eq!(queue.drain(0).count(), 0);
        assert_eq!(queue.drain(8).count(), 1);
        assert!(queue.is_empty());
    }

    #[test]
    fn poll_recv_pends_until_an_event_arrives_or_the_queue_closes() {
        let queue = queue(8);
        let counter = Arc::new(WakeCounter::default());
        let waker = Waker::from(counter.clone());
        let mut cx = Context::from_waker(&waker);
        assert!(queue.poll_recv(&mut cx).is_pending());
        assert_eq!(counter.0.load(Ordering::SeqCst), 0);
        queue.push(event(7));
        assert_eq!(counter.0.load(Ordering::SeqCst), 1);
        assert!(matches!(queue.poll_recv(&mut cx), Poll::Ready(Some(_))));
        assert!(queue.poll_recv(&mut cx).is_pending());
        queue.close();
        assert_eq!(counter.0.load(Ordering::SeqCst), 2);
        assert!(matches!(queue.poll_recv(&mut cx), Poll::Ready(None)));
    }

    #[test]
    fn close_keeps_queued_events_and_never_refuses_signals() {
        let queue = queue(1);
        queue.push(event(1));
        queue.close();
        queue.push(event(2));
        let drained: Vec<_> = queue.drain(8).map(number).collect();
        assert_eq!(drained, ["request_1", "request_2"]);
        assert!(queue.recv().is_none());
        assert_eq!(
            queue.recv_timeout(Duration::from_millis(10)).unwrap_err(),
            RecvTimeoutError::Closed
        );
    }

    #[test]
    fn room_follows_the_capacity_and_frees_up_as_events_are_taken() {
        let queue = queue(1);
        assert!(queue.has_room());
        queue.push(event(1));
        assert!(!queue.has_room());
        queue.push(event(2));
        assert_eq!(queue.len(), 2);
        assert!(queue.try_recv().is_some());
        assert!(!queue.has_room());
        assert!(queue.try_recv().is_some());
        assert!(queue.has_room());
    }

    #[test]
    fn retain_removes_matching_events() {
        let queue = queue(8);
        queue.push(event(1));
        queue.push(event(2));
        queue.retain(|event| matches!(event, HostEvent::CancelRequested { key, .. } if key.request_id == "request_2"));
        assert_eq!(queue.len(), 1);
    }

    #[test]
    fn recv_timeout_times_out_on_an_open_empty_queue() {
        assert_eq!(
            queue(1)
                .recv_timeout(Duration::from_millis(10))
                .unwrap_err(),
            RecvTimeoutError::Timeout
        );
    }
}
