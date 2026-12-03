//! Filtered, bounded subscriptions with snapshot-based resynchronization.
//!
//! [`EventHub::subscribe`] captures the snapshot and the live queue at the same sequence atomically,
//! so a subscriber misses or duplicates no event. Queues are bounded: under pressure the
//! subscription reports [`Delivery::Lagged`] until the caller calls `resync`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::sync::{Arc, Condvar, Mutex};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::time::{Clock, SystemClock};
use crate::wake::WakerSet;

/// Category of an event. Subscriptions and retention are configured per topic.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub enum Topic {
    /// Conversation history changes.
    Conversation,
    /// Model call activity, such as streamed output.
    Model,
    /// Agent lifecycle and status changes.
    Agent,
    /// Lifecycle of requests brokered to the host.
    Request,
}

/// Identifies what an event belongs to, so subscriptions can filter by [`Scope`].
///
/// A `None` field means the event is not tied to a session or request. Such events reach only
/// runtime-wide subscriptions.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct EventScope {
    pub session: Option<String>,
    /// Only meaningful together with `session`, because request IDs are numbered per session.
    pub request: Option<String>,
}

/// Selects which events a subscription or snapshot covers.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Scope {
    /// Every event, regardless of its [`EventScope`].
    Runtime,
    /// Events whose session matches the given ID.
    Session(String),
    /// Request IDs are numbered per session.
    Request { session: String, request: String },
}

impl Scope {
    fn matches(&self, event: &EventScope) -> bool {
        match self {
            Self::Runtime => true,
            Self::Session(id) => event.session.as_ref() == Some(id),
            Self::Request { session, request } => {
                event.session.as_ref() == Some(session) && event.request.as_ref() == Some(request)
            }
        }
    }
}

/// How much payload a subscriber or retained history keeps per event.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Detail {
    /// Drops [`Event::full`] to keep queues small.
    Summary,
    /// Keeps [`Event::full`] when the publisher supplied it.
    Full,
}

/// Payload of an [`Event`]. The variant decides how queues may merge it under pressure.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum EventData {
    /// A state transition. Never merged with other events.
    Lifecycle { name: String, summary: Value },
    /// A periodic status value. While rate limited by [`SubscriptionSpec::progress_interval`] or
    /// when a queue is full, a newer event with the same `key` replaces an older queued one.
    Progress { key: String, value: Value },
    /// A chunk of streamed text for `message`. Consecutive chunks of the same message can be
    /// concatenated when a queue is full.
    TextDelta { message: String, text: String },
}

/// An event published by the hub.
///
/// It covers the sequence numbers `first_seq..=seq`. The two are equal unless a subscriber's queue
/// merged several events into this one.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Event {
    /// Sequence number of the oldest event merged into this one.
    pub first_seq: u64,
    /// Hub-wide sequence number of the newest event merged into this one.
    pub seq: u64,
    pub topic: Topic,
    pub scope: EventScope,
    pub data: EventData,
    /// Optional detailed payload. Removed for [`Detail::Summary`] subscribers.
    pub full: Option<Value>,
}

/// One item returned by a [`Subscription`] receive call.
#[derive(Clone, Debug)]
pub enum Delivery {
    Event(Event),
    /// The queue overflowed and dropped events. No further events arrive until the subscriber calls
    /// [`Subscription::resync`](Subscription::resync). The range is inclusive and uses hub
    /// sequence numbers.
    Lagged {
        first_missed: u64,
        last_missed: u64,
    },
}

/// Errors returned by the event hub and its subscriptions.
#[derive(Debug, Eq, PartialEq)]
pub enum EventError {
    /// A limit is zero, no topic is selected, or `progress_interval` is zero or overflows.
    InvalidSubscription,
    /// `max_events` or `max_bytes` of a retention spec is zero.
    InvalidRetention,
    /// The topic already has retention configured.
    AlreadyRetained,
    /// No history is kept for the requested topic.
    NotRetained,
    /// The subscription is no longer registered with the hub.
    Closed,
    /// A sequence number, subscription ID, or byte counter would overflow.
    LimitExceeded,
    /// An event could not be serialized to JSON, which is how its size is measured.
    Serialization(String),
    /// An internal invariant failed, such as a poisoned lock.
    Internal(&'static str),
}

impl fmt::Display for EventError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for EventError {}

/// State owned by an [`EventHub`] that can be captured as a point-in-time view.
///
/// The hub keeps the state in an `Arc` and clones it on write while a snapshot holds it, so
/// `Clone` should be cheap, for example by sharing large data.
pub trait SnapshotState: Clone + Send + Sync + 'static {
    /// The view of the state handed to subscribers.
    type Snapshot;
    /// Builds the view for `scope`. Runs outside the hub lock.
    fn snapshot(&self, scope: &Scope) -> Self::Snapshot;
    /// Like [`snapshot`](Self::snapshot) but honors the subscriber's `detail`. Defaults to
    /// ignoring it.
    fn snapshot_with_detail(&self, scope: &Scope, _detail: Detail) -> Self::Snapshot {
        self.snapshot(scope)
    }
}

/// A state view tagged with the sequence number it reflects.
///
/// Live events with a greater sequence number continue where the snapshot ends.
pub struct Snapshot<T> {
    /// Sequence number of the last event already reflected in `value`.
    pub as_of_seq: u64,
    pub value: T,
}

/// Callback invoked when a subscription becomes readable. It runs outside hub locks on the
/// publishing thread (or the clock's timer thread), so it should return quickly.
pub type WakeCallback = Arc<dyn Fn() + Send + Sync>;

/// Parameters for [`EventHub::subscribe`](EventHub::subscribe).
pub struct SubscriptionSpec {
    /// Must not be empty.
    pub topics: BTreeSet<Topic>,
    pub scope: Scope,
    pub detail: Detail,
    /// Queue capacity in events. Must be non-zero.
    pub max_events: usize,
    /// Queue capacity in bytes of serialized JSON. Must be non-zero.
    pub max_bytes: usize,
    /// Minimum time between delivered progress events. `None` delivers them without delay.
    pub progress_interval: Option<Duration>,
    /// Called when the queue goes from empty to non-empty, becomes lagged, or a rate-limited
    /// progress event becomes due.
    pub wake: Option<WakeCallback>,
}

/// Parameters for [`EventHub::configure_retention`](EventHub::configure_retention).
pub struct RetentionSpec {
    pub topic: Topic,
    pub detail: Detail,
    /// Maximum number of retained events. Must be non-zero.
    pub max_events: usize,
    /// Maximum retained size in bytes of serialized JSON. Must be non-zero.
    pub max_bytes: usize,
}

/// Past events of a retained topic, oldest first.
pub struct RetainedHistory {
    pub events: Vec<Event>,
    /// `true` once older events have been discarded to stay within the retention limits.
    pub truncated: bool,
}

/// Shared state plus an ordered event stream over it.
///
/// Every mutation updates the state and publishes its event under one lock, which gives events a
/// total order and lets subscribers pair a snapshot with the events that follow it. Cloning the
/// hub yields another handle to the same state.
pub struct EventHub<S: SnapshotState> {
    inner: Arc<Mutex<Inner<S>>>,
    clock: Arc<dyn Clock>,
}

impl<S: SnapshotState> EventHub<S> {
    /// Creates a hub around `state` that uses the system clock.
    pub fn new(state: S) -> Self {
        Self::with_clock(state, Arc::new(SystemClock::new()))
    }

    /// Creates a hub with a custom [`Clock`], which drives progress rate limiting and receive
    /// timeouts. Tests use this to control time.
    pub fn with_clock(state: S, clock: Arc<dyn Clock>) -> Self {
        Self {
            inner: Arc::new(Mutex::new(Inner {
                state: Arc::new(state),
                seq: 0,
                next_id: 1,
                subscriptions: BTreeMap::new(),
                retention: BTreeMap::new(),
            })),
            clock,
        }
    }

    /// Captures the current state for `scope` together with the sequence number it reflects.
    ///
    /// Fails with [`EventError::Internal`] if the hub lock is poisoned.
    pub fn snapshot(&self, scope: &Scope) -> Result<Snapshot<S::Snapshot>, EventError> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| EventError::Internal("event lock poisoned"))?;
        let state = inner.state.clone();
        let seq = inner.seq;
        // Building the view can be slow, so publishers must not wait for it.
        drop(inner);
        Ok(Snapshot {
            as_of_seq: seq,
            value: state.snapshot(scope),
        })
    }

    pub(crate) fn read_state(&self) -> Result<(u64, Arc<S>), EventError> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| EventError::Internal("event lock poisoned"))?;
        Ok((inner.seq, inner.state.clone()))
    }

    /// Registers a bounded live queue and returns it with a snapshot taken at the same instant.
    ///
    /// The queue receives every matching event with a sequence greater than the snapshot's
    /// `as_of_seq`. Fails with [`EventError::InvalidSubscription`] for zero limits, an empty topic
    /// set, or an invalid `progress_interval`. Dropping the [`Subscription`] unregisters it.
    pub fn subscribe(
        &self,
        spec: SubscriptionSpec,
    ) -> Result<(Subscription<S>, Snapshot<S::Snapshot>), EventError> {
        if spec.max_events == 0 || spec.max_bytes == 0 || spec.topics.is_empty() {
            return Err(EventError::InvalidSubscription);
        }
        if let Some(interval) = spec.progress_interval
            && (interval.is_zero() || self.clock.now().checked_add(interval).is_none())
        {
            return Err(EventError::InvalidSubscription);
        }
        let scope = spec.scope.clone();
        let detail = spec.detail;
        let notify = Arc::new(Signal::default());
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| EventError::Internal("event lock poisoned"))?;
        let id = inner.next_id;
        inner.next_id = id.checked_add(1).ok_or(EventError::LimitExceeded)?;
        // Registering the queue and reading `seq` under one lock is what makes the snapshot and
        // the live tail line up: later events are queued, earlier ones are in `state`.
        let state = inner.state.clone();
        let seq = inner.seq;
        inner.subscriptions.insert(
            id,
            Queue {
                spec,
                events: VecDeque::new(),
                bytes: 0,
                lagged: None,
                notify: notify.clone(),
                last_progress_delivery: None,
                timer_due: None,
            },
        );
        drop(inner);
        let snapshot = Snapshot {
            as_of_seq: seq,
            value: state.snapshot_with_detail(&scope, detail),
        };
        Ok((
            Subscription {
                hub: self.clone(),
                id,
                notify,
                scope,
            },
            snapshot,
        ))
    }

    /// Applies `change` to the state and publishes one event describing it.
    ///
    /// Both happen atomically under the hub lock, so `change` and `build` must not call back into
    /// the hub. `build` sees the updated state and only runs if a subscription or retention wants
    /// the event. Wake callbacks fire after the lock is released.
    pub fn update(
        &self,
        topic: Topic,
        scope: EventScope,
        change: impl FnOnce(&mut S),
        build: impl FnOnce(&S) -> (EventData, Option<Value>),
    ) -> Result<(), EventError> {
        self.try_update(
            topic,
            scope,
            move |state| {
                change(state);
                true
            },
            build,
        )
        .map(|_| ())
    }

    pub(crate) fn try_update(
        &self,
        topic: Topic,
        scope: EventScope,
        change: impl FnOnce(&mut S) -> bool,
        build: impl FnOnce(&S) -> (EventData, Option<Value>),
    ) -> Result<bool, EventError> {
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| EventError::Internal("event lock poisoned"))?;
        let interested = inner.retention.contains_key(&topic)
            || inner.subscriptions.values().any(|queue| {
                queue.spec.topics.contains(&topic) && queue.spec.scope.matches(&scope)
            });
        // Reserve the sequence number up front but only commit it once `change` accepts, so a
        // rejected change leaves no gap.
        let seq = if interested {
            Some(inner.seq.checked_add(1).ok_or(EventError::LimitExceeded)?)
        } else {
            None
        };
        if !change(Arc::make_mut(&mut inner.state)) {
            return Ok(false);
        }
        let Some(seq) = seq else {
            return Ok(true);
        };
        let (data, full) = build(&inner.state);
        let event = Event {
            first_seq: seq,
            seq,
            topic,
            scope,
            data,
            full,
        };
        // Check serialization before changing any queue.
        event_size(&event)?;
        inner.seq = seq;
        let now = self.clock.now();
        let mut notifications = PendingNotifications::default();
        dispatch_event(&mut inner, event, now, &mut notifications)?;
        drop(inner);
        notifications.notify();
        Ok(true)
    }

    pub(crate) fn update_batch_deferred(
        &self,
        change: impl FnOnce(&mut S),
        pending: Vec<BatchEvent>,
    ) -> Result<PendingNotifications, EventError> {
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| EventError::Internal("event lock poisoned"))?;
        // Build and measure every event before touching the state, so a serialization or overflow
        // error rejects the whole batch. `seq` is only committed together with the state change.
        let mut seq = inner.seq;
        let mut events = Vec::new();
        for item in pending {
            // Skipping uninteresting events avoids running `build` and burning sequence numbers.
            let interested = inner.retention.contains_key(&item.topic)
                || inner.subscriptions.values().any(|queue| {
                    queue.spec.topics.contains(&item.topic) && queue.spec.scope.matches(&item.scope)
                });
            if interested {
                seq = seq.checked_add(1).ok_or(EventError::LimitExceeded)?;
                let (data, full) = (item.build)();
                let event = Event {
                    first_seq: seq,
                    seq,
                    topic: item.topic,
                    scope: item.scope,
                    data,
                    full,
                };
                event_size(&event)?;
                events.push(event);
            }
        }
        change(Arc::make_mut(&mut inner.state));
        inner.seq = seq;
        let now = self.clock.now();
        let mut notifications = PendingNotifications::default();
        for event in events {
            dispatch_event(&mut inner, event, now, &mut notifications)?;
        }
        Ok(notifications)
    }

    /// Starts keeping past events of `spec.topic`, within the spec's event and byte limits.
    ///
    /// Only events published after this call are retained. Fails with
    /// [`EventError::InvalidRetention`] for zero limits and [`EventError::AlreadyRetained`] if the
    /// topic is already configured; call [`disable_retention`](Self::disable_retention) first to
    /// change it.
    pub fn configure_retention(&self, spec: RetentionSpec) -> Result<(), EventError> {
        if spec.max_events == 0 || spec.max_bytes == 0 {
            return Err(EventError::InvalidRetention);
        }
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| EventError::Internal("event lock poisoned"))?;
        if inner.retention.contains_key(&spec.topic) {
            return Err(EventError::AlreadyRetained);
        }
        inner.retention.insert(
            spec.topic,
            History {
                spec,
                events: VecDeque::new(),
                bytes: 0,
                truncated: false,
            },
        );
        Ok(())
    }

    /// Stops retaining `topic` and discards its history. Does nothing if it was not retained.
    pub fn disable_retention(&self, topic: Topic) -> Result<(), EventError> {
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| EventError::Internal("event lock poisoned"))?;
        inner.retention.remove(&topic);
        Ok(())
    }

    /// Returns the retained events of `topic`, oldest first.
    ///
    /// Fails with [`EventError::NotRetained`] if retention was never configured for the topic.
    pub fn history(&self, topic: Topic) -> Result<RetainedHistory, EventError> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| EventError::Internal("event lock poisoned"))?;
        let history = inner.retention.get(&topic).ok_or(EventError::NotRetained)?;
        Ok(RetainedHistory {
            events: history
                .events
                .iter()
                .map(|(event, _)| event.clone())
                .collect(),
            truncated: history.truncated,
        })
    }
}

impl<S: SnapshotState> Clone for EventHub<S> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            clock: self.clock.clone(),
        }
    }
}

/// Receiving end of a bounded live event queue created by [`EventHub::subscribe`].
///
/// Dropping it unregisters the queue from the hub.
pub struct Subscription<S: SnapshotState> {
    hub: EventHub<S>,
    id: u64,
    notify: Arc<Signal>,
    scope: Scope,
}

impl<S: SnapshotState> Subscription<S> {
    /// Returns the next delivery without blocking.
    ///
    /// `Ok(None)` means nothing is ready: the queue is empty, the next progress event is held back
    /// by the rate limit, or the [`Delivery::Lagged`] notice was already reported and the caller
    /// has not yet called [`resync`](Self::resync).
    pub fn try_recv(&mut self) -> Result<Option<Delivery>, EventError> {
        let now = self.hub.clock.now();
        let mut inner = self
            .hub
            .inner
            .lock()
            .map_err(|_| EventError::Internal("event lock poisoned"))?;
        let queue = inner
            .subscriptions
            .get_mut(&self.id)
            .ok_or(EventError::Closed)?;
        if let Some(lagged) = &mut queue.lagged {
            if !lagged.delivered {
                lagged.delivered = true;
                return Ok(Some(Delivery::Lagged {
                    first_missed: lagged.first_missed,
                    last_missed: lagged.last_missed,
                }));
            }
            return Ok(None);
        }
        // Only the head matters: delivery is ordered, so a throttled progress event at the head
        // holds back everything behind it until its window ends.
        let progress_wait = queue.events.front().and_then(|(event, _)| {
            if matches!(event.data, EventData::Progress { .. }) {
                queue
                    .last_progress_delivery
                    .zip(queue.spec.progress_interval)
                    .and_then(|(last, interval)| last.checked_add(interval))
                    .filter(|due| *due > now)
            } else {
                None
            }
        });
        if let Some(due) = progress_wait {
            let schedule = queue.timer_due != Some(due);
            if schedule {
                queue.timer_due = Some(due);
            }
            // `schedule` may run the wake task inline, and that task locks the hub.
            drop(inner);
            if schedule {
                schedule_wake(&self.hub, self.id, due);
            }
            return Ok(None);
        }
        queue.timer_due = None;
        Ok(queue.events.pop_front().map(|(event, size)| {
            queue.bytes -= size;
            if matches!(event.data, EventData::Progress { .. }) {
                queue.last_progress_delivery = Some(now);
            }
            Delivery::Event(event)
        }))
    }

    /// Polls for the next delivery without blocking.
    ///
    /// `Poll::Pending` covers the same cases as `Ok(None)` from [`try_recv`](Self::try_recv): the
    /// queue is empty, the next progress event is held back by the rate limit, or a
    /// [`Delivery::Lagged`] notice awaits [`resync`](Self::resync). The waker is notified when the
    /// subscription may have a delivery.
    pub fn poll_recv(&mut self, cx: &mut Context<'_>) -> Poll<Result<Delivery, EventError>> {
        loop {
            let seen = match self.notify.snapshot() {
                Ok(seen) => seen,
                Err(error) => return Poll::Ready(Err(error)),
            };
            match self.try_recv() {
                Ok(Some(delivery)) => return Poll::Ready(Ok(delivery)),
                Ok(None) => {}
                Err(error) => return Poll::Ready(Err(error)),
            }
            match self.notify.poll(seen, cx) {
                Ok(true) => continue,
                Ok(false) => return Poll::Pending,
                Err(error) => return Poll::Ready(Err(error)),
            }
        }
    }

    /// Blocks until the next delivery, or returns `Err(EventError::Closed)`.
    pub fn recv(&mut self) -> Result<Delivery, EventError> {
        loop {
            let seen = self.notify.snapshot()?;
            if let Some(event) = self.try_recv()? {
                return Ok(event);
            }
            self.notify.wait(seen)?;
        }
    }

    /// Blocks up to `timeout`; returns `Ok(None)` if the timeout elapses before a delivery.
    pub fn recv_timeout(&mut self, timeout: Duration) -> Result<Option<Delivery>, EventError> {
        let Some(deadline) = self.hub.clock.now().checked_add(timeout) else {
            return self.recv().map(Some);
        };
        loop {
            let seen = self.notify.snapshot()?;
            if let Some(event) = self.try_recv()? {
                return Ok(Some(event));
            }
            if !self.notify.wait_until(seen, deadline, &*self.hub.clock)? {
                return self.try_recv();
            }
        }
    }

    /// Discards queued events and any lag state, then returns a fresh snapshot.
    ///
    /// Events with a greater sequence number than the snapshot's `as_of_seq` keep arriving, so
    /// this is how a lagged subscriber recovers without missing or repeating anything.
    pub fn resync(&mut self) -> Result<Snapshot<S::Snapshot>, EventError> {
        let mut inner = self
            .hub
            .inner
            .lock()
            .map_err(|_| EventError::Internal("event lock poisoned"))?;
        let seq = inner.seq;
        let state = inner.state.clone();
        let queue = inner
            .subscriptions
            .get_mut(&self.id)
            .ok_or(EventError::Closed)?;
        // Clearing the queue and reading `seq` under the same lock keeps the snapshot aligned
        // with the events that follow it, as in `subscribe`.
        queue.events.clear();
        queue.bytes = 0;
        queue.lagged = None;
        queue.timer_due = None;
        let detail = queue.spec.detail;
        drop(inner);
        Ok(Snapshot {
            as_of_seq: seq,
            value: state.snapshot_with_detail(&self.scope, detail),
        })
    }
}

impl<S: SnapshotState> Drop for Subscription<S> {
    fn drop(&mut self) {
        // A poisoned hub delivers nothing more, so a subscription left behind is harmless.
        if let Ok(mut inner) = self.hub.inner.lock() {
            inner.subscriptions.remove(&self.id);
        }
    }
}

/// One event queued for publication inside [`EventHub::update_batch_deferred`].
pub(crate) struct BatchEvent {
    pub topic: Topic,
    pub scope: EventScope,
    pub build: Box<dyn FnOnce() -> (EventData, Option<Value>) + Send>,
}

/// Wake-ups collected during a hub operation, to fire after the hub lock is released.
#[derive(Default)]
pub(crate) struct PendingNotifications {
    wakes: Vec<WakeSignal>,
}

impl PendingNotifications {
    // Callers must drop the hub lock first: wake callbacks are user code and may re-enter the hub.
    pub fn notify(self) {
        for (notify, callback) in self.wakes {
            notify.notify();
            if let Some(callback) = callback {
                callback();
            }
        }
    }
}

// Wakes a blocked receiver. The epoch counter avoids lost wake-ups: a receiver reads the epoch
// before checking its queue and only sleeps while the epoch is unchanged, so a notification that
// lands between the check and the wait is still seen.
#[derive(Default)]
struct Signal {
    epoch: Mutex<u64>,
    condvar: Condvar,
    wakers: WakerSet,
}

impl Signal {
    fn snapshot(&self) -> Result<u64, EventError> {
        self.epoch
            .lock()
            .map(|epoch| *epoch)
            .map_err(|_| EventError::Internal("event signal poisoned"))
    }

    fn notify(&self) {
        if let Ok(mut epoch) = self.epoch.lock() {
            *epoch = epoch.wrapping_add(1);
            self.condvar.notify_all();
        }
        self.wakers.wake_all();
    }

    /// Returns `true` if the signal changed since `seen`, otherwise registers `cx` and returns
    /// `false`. The epoch is read under the same lock `notify` updates, so no wake-up is lost.
    fn poll(&self, seen: u64, cx: &mut Context<'_>) -> Result<bool, EventError> {
        let epoch = self
            .epoch
            .lock()
            .map_err(|_| EventError::Internal("event signal poisoned"))?;
        if *epoch != seen {
            return Ok(true);
        }
        self.wakers.register(cx.waker());
        Ok(false)
    }

    fn wait(&self, seen: u64) -> Result<(), EventError> {
        let mut epoch = self
            .epoch
            .lock()
            .map_err(|_| EventError::Internal("event signal poisoned"))?;
        while *epoch == seen {
            epoch = self
                .condvar
                .wait(epoch)
                .map_err(|_| EventError::Internal("event signal poisoned"))?;
        }
        Ok(())
    }

    fn wait_until(
        self: &Arc<Self>,
        seen: u64,
        deadline: Instant,
        clock: &dyn Clock,
    ) -> Result<bool, EventError> {
        if clock.now() >= deadline {
            return Ok(false);
        }
        // The timer outlives this call and cannot be cancelled, so it must not keep the signal alive.
        // The clock (not a condvar timeout) fires it, which keeps waits deterministic under a mock
        // clock.
        let weak = Arc::downgrade(self);
        clock.schedule(
            deadline,
            Box::new(move || {
                if let Some(signal) = weak.upgrade() {
                    signal.notify();
                }
            }),
        );
        let mut epoch = self
            .epoch
            .lock()
            .map_err(|_| EventError::Internal("event signal poisoned"))?;
        while *epoch == seen && clock.now() < deadline {
            epoch = self
                .condvar
                .wait(epoch)
                .map_err(|_| EventError::Internal("event signal poisoned"))?;
        }
        // True only if notified before the deadline; a notification racing with the deadline
        // counts as a timeout and the caller's final `try_recv` picks up any event.
        Ok(*epoch != seen && clock.now() < deadline)
    }
}

type WakeSignal = (Arc<Signal>, Option<WakeCallback>);

/// Why a subscription's queue went silent, reported once as [`Delivery::Lagged`].
struct LagState {
    first_missed: u64,
    last_missed: u64,
    // The `Lagged` delivery is reported once; the queue then stays silent until `resync`.
    delivered: bool,
}

/// One subscriber's bounded queue with its wake signal and rate-limit state.
struct Queue {
    spec: SubscriptionSpec,
    // Each event is stored with its serialized size; `bytes` is the sum of those sizes.
    events: VecDeque<(Event, usize)>,
    bytes: usize,
    lagged: Option<LagState>,
    notify: Arc<Signal>,
    last_progress_delivery: Option<Instant>,
    // Deadline of the already scheduled wake-up for a throttled progress event, so repeated
    // `try_recv` calls do not schedule duplicates.
    timer_due: Option<Instant>,
}

/// Retained past events of one topic.
struct History {
    spec: RetentionSpec,
    // Each event is stored with its serialized size so eviction can keep `bytes` exact.
    events: VecDeque<(Event, usize)>,
    bytes: usize,
    truncated: bool,
}

/// The mutable state guarded by the hub lock.
struct Inner<S> {
    // Copy-on-write: writers use `Arc::make_mut`, so an `Arc` cloned under the lock stays an
    // immutable view of the state at `seq` and can be snapshotted after the lock is released.
    state: Arc<S>,
    // Sequence of the last published event. Only advances for events that some subscription or
    // retention wants, so a single subscriber can observe gaps.
    seq: u64,
    next_id: u64,
    subscriptions: BTreeMap<u64, Queue>,
    retention: BTreeMap<Topic, History>,
}

// Size is measured as serialized JSON so limits match what a remote viewer would receive.
fn event_size(event: &Event) -> Result<usize, EventError> {
    serde_json::to_vec(event)
        .map(|bytes| bytes.len())
        .map_err(|error| EventError::Serialization(error.to_string()))
}

fn enqueue(queue: &mut Queue, mut event: Event, now: Instant) -> Result<(), EventError> {
    // Once lagged, only the missed range grows; events flow again after the consumer resyncs.
    if let Some(lagged) = &mut queue.lagged {
        lagged.last_missed = event.seq;
        return Ok(());
    }
    let mut size = event_size(&event)?;
    // Within the rate-limit window a progress event supersedes the previous queued one with the
    // same key (trailing edge), so only the latest value is delivered when the window ends.
    // `first_seq` keeps the range of events that were folded together.
    let throttled = queue
        .last_progress_delivery
        .zip(queue.spec.progress_interval)
        .and_then(|(last, interval)| last.checked_add(interval))
        .is_some_and(|due| now < due);
    if throttled
        && let EventData::Progress { key, .. } = &event.data
        && let Some((last, _)) = queue.events.back()
        && last.topic == event.topic
        && last.scope == event.scope
        && matches!(&last.data, EventData::Progress { key: old, .. } if old == key)
        && let Some((previous, old_size)) = queue.events.pop_back()
    {
        queue.bytes -= old_size;
        event.first_seq = previous.first_seq;
        size = event_size(&event)?;
    }
    // Under pressure, try to make room by merging before giving up and lagging. Lifecycle events
    // are never merged, so a flood of them can still overflow the queue.
    if queue.events.len() >= queue.spec.max_events
        || queue.bytes.saturating_add(size) > queue.spec.max_bytes
    {
        if let EventData::Progress { key, .. } = &event.data {
            if let Some(index) = queue.events.iter().position(|(existing, _)| {
                existing.topic == event.topic
                    && existing.scope == event.scope
                    && matches!(&existing.data, EventData::Progress { key: old, .. } if old == key)
            }) && let Some((old, old_size)) = queue.events.remove(index)
            {
                queue.bytes -= old_size;
                event.first_seq = old.first_seq;
                size = event_size(&event)?;
            }
        } else if let EventData::TextDelta { message, text } = &mut event.data
            && let Some((last, _)) = queue.events.back()
            && last.topic == event.topic
            && last.scope == event.scope
            && let EventData::TextDelta {
                message: previous_message,
                text: previous_text,
            } = &last.data
            && previous_message == message
            && last.full.is_none()
            && event.full.is_none()
        {
            // Only the tail can be extended: merging across other events would reorder text
            // relative to them. Events with a full payload are kept apart to not lose it.
            let mut combined = previous_text.clone();
            combined.push_str(text);
            *text = combined;
            event.first_seq = last.first_seq;
            if let Some((_, old_size)) = queue.events.pop_back() {
                queue.bytes -= old_size;
            }
            size = event_size(&event)?;
        }
    }
    if queue.events.len() >= queue.spec.max_events
        || queue.bytes.saturating_add(size) > queue.spec.max_bytes
    {
        // Merging was not enough: discard the queue and report the whole missed range, starting
        // from the oldest event dropped (which may itself be a merged range).
        let first = queue
            .events
            .iter()
            .map(|(item, _)| item.first_seq)
            .fold(event.first_seq, u64::min);
        queue.events.clear();
        queue.bytes = 0;
        queue.timer_due = None;
        queue.lagged = Some(LagState {
            first_missed: first,
            last_missed: event.seq,
            delivered: false,
        });
    } else {
        queue.bytes = queue
            .bytes
            .checked_add(size)
            .ok_or(EventError::LimitExceeded)?;
        queue.events.push_back((event, size));
    }
    Ok(())
}

fn retain_event(history: &mut History, mut event: Event) -> Result<(), EventError> {
    if history.spec.detail == Detail::Summary {
        event.full = None;
    }
    let size = event_size(&event)?;
    // An event larger than the whole budget cannot be stored. Clearing the older events as well
    // keeps the history contiguous; `truncated` records that something was lost.
    if size > history.spec.max_bytes {
        history.events.clear();
        history.bytes = 0;
        history.truncated = true;
        return Ok(());
    }
    while history.events.len() >= history.spec.max_events
        || history.bytes.saturating_add(size) > history.spec.max_bytes
    {
        if let Some((_, old_size)) = history.events.pop_front() {
            history.bytes -= old_size;
            history.truncated = true;
        } else {
            return Err(EventError::Internal("retention accounting inconsistent"));
        }
    }
    history.bytes = history
        .bytes
        .checked_add(size)
        .ok_or(EventError::LimitExceeded)?;
    history.events.push_back((event, size));
    Ok(())
}

fn dispatch_event<S>(
    inner: &mut Inner<S>,
    event: Event,
    now: Instant,
    notifications: &mut PendingNotifications,
) -> Result<(), EventError> {
    // Each consumer gets its own clone because `Detail` may strip the payload per consumer.
    if let Some(history) = inner.retention.get_mut(&event.topic) {
        retain_event(history, event.clone())?;
    }
    for queue in inner.subscriptions.values_mut() {
        if !queue.spec.topics.contains(&event.topic) || !queue.spec.scope.matches(&event.scope) {
            continue;
        }
        // Consumers drain until empty before waiting, so a wake is only needed when the queue
        // becomes readable (or lagged); events queued behind existing ones are already covered.
        let was_empty = queue.events.is_empty() && queue.lagged.is_none();
        let was_lagged = queue.lagged.is_some();
        let mut item = event.clone();
        if queue.spec.detail == Detail::Summary {
            item.full = None;
        }
        enqueue(queue, item, now)?;
        if was_empty || (!was_lagged && queue.lagged.is_some()) {
            notifications
                .wakes
                .push((queue.notify.clone(), queue.spec.wake.clone()));
        }
    }
    Ok(())
}

// Wakes the consumer when a throttled progress event becomes due, since nothing else would
// notify it: the event was queued earlier and the original wake already fired.
fn schedule_wake<S: SnapshotState>(hub: &EventHub<S>, id: u64, due: Instant) {
    let inner = Arc::downgrade(&hub.inner);
    hub.clock.schedule(
        due,
        Box::new(move || {
            // Weak reference: a pending timer must not keep a dropped hub alive.
            let Some(inner) = inner.upgrade() else {
                return;
            };
            let wake = match inner.lock() {
                Ok(mut state) => {
                    let Some(queue) = state.subscriptions.get_mut(&id) else {
                        return;
                    };
                    // Stale timers (superseded, drained, or lagged in the meantime) must not wake.
                    if queue.timer_due != Some(due)
                        || queue.events.is_empty()
                        || queue.lagged.is_some()
                    {
                        return;
                    }
                    queue.timer_due = None;
                    Some((queue.notify.clone(), queue.spec.wake.clone()))
                }
                // The subscriber's next receive reports the poisoned lock.
                Err(_) => None,
            };
            // Notify after the hub lock guard is gone (end of the `match` above).
            if let Some((notify, callback)) = wake {
                notify.notify();
                if let Some(callback) = callback {
                    callback();
                }
            }
        }),
    );
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use serde_json::Value;
    use serde_json::json;

    use super::*;

    #[derive(Clone, Default)]
    struct State {
        count: u64,
        text: String,
    }

    impl SnapshotState for State {
        type Snapshot = State;
        fn snapshot(&self, _scope: &Scope) -> Self::Snapshot {
            self.clone()
        }
    }

    fn spec(max_events: usize, max_bytes: usize) -> SubscriptionSpec {
        SubscriptionSpec {
            topics: BTreeSet::from([Topic::Conversation]),
            scope: Scope::Runtime,
            detail: Detail::Summary,
            max_events,
            max_bytes,
            progress_interval: None,
            wake: None,
        }
    }

    fn publish(hub: &EventHub<State>, topic: Topic, scope: EventScope, full: Option<Value>) {
        hub.update(
            topic,
            scope,
            |state| state.count += 1,
            |_| {
                (
                    EventData::Lifecycle {
                        name: "changed".into(),
                        summary: json!(null),
                    },
                    full,
                )
            },
        )
        .unwrap();
    }

    fn lifecycle(hub: &EventHub<State>) {
        publish(hub, Topic::Conversation, EventScope::default(), None);
    }

    fn session(id: &str) -> EventScope {
        EventScope {
            session: Some(id.into()),
            ..EventScope::default()
        }
    }

    #[test]
    fn skips_event_construction_without_interest() {
        let hub = EventHub::new(State::default());
        let built = AtomicUsize::new(0);
        hub.update(
            Topic::Conversation,
            EventScope::default(),
            |state| state.count += 1,
            |_| {
                built.fetch_add(1, Ordering::SeqCst);
                (
                    EventData::Lifecycle {
                        name: "changed".into(),
                        summary: json!(null),
                    },
                    None,
                )
            },
        )
        .unwrap();
        let (_sub, snapshot) = hub.subscribe(spec(1, 1000)).unwrap();
        assert_eq!(snapshot.value.count, 1);
        assert_eq!(snapshot.as_of_seq, 0);
        assert_eq!(built.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn retention_is_bounded_and_creates_interest_without_subscribers() {
        let hub = EventHub::new(State::default());
        assert!(matches!(
            hub.history(Topic::Conversation),
            Err(EventError::NotRetained)
        ));
        hub.configure_retention(RetentionSpec {
            topic: Topic::Conversation,
            detail: Detail::Summary,
            max_events: 2,
            max_bytes: 1000,
        })
        .unwrap();
        lifecycle(&hub);
        lifecycle(&hub);
        lifecycle(&hub);
        let history = hub.history(Topic::Conversation).unwrap();
        assert!(history.truncated);
        assert_eq!(
            history
                .events
                .iter()
                .map(|event| event.seq)
                .collect::<Vec<_>>(),
            [2, 3]
        );
        hub.disable_retention(Topic::Conversation).unwrap();
        assert!(matches!(
            hub.history(Topic::Conversation),
            Err(EventError::NotRetained)
        ));
    }

    #[test]
    fn oversized_retained_event_reports_truncation() {
        let hub = EventHub::new(State::default());
        hub.configure_retention(RetentionSpec {
            topic: Topic::Conversation,
            detail: Detail::Full,
            max_events: 10,
            max_bytes: 10,
        })
        .unwrap();
        lifecycle(&hub);
        let history = hub.history(Topic::Conversation).unwrap();
        assert!(history.truncated);
        assert!(history.events.is_empty());
    }

    #[test]
    fn lagged_subscription_resyncs_then_receives_only_new_events() {
        let hub = EventHub::new(State::default());
        let (mut sub, snapshot) = hub.subscribe(spec(1, 1000)).unwrap();
        assert_eq!(snapshot.as_of_seq, 0);
        lifecycle(&hub);
        lifecycle(&hub);
        lifecycle(&hub);
        assert!(matches!(
            sub.try_recv().unwrap(),
            Some(Delivery::Lagged {
                first_missed: 1,
                last_missed: 3
            })
        ));
        assert!(sub.try_recv().unwrap().is_none());
        let snapshot = sub.resync().unwrap();
        assert_eq!(snapshot.value.count, 3);
        assert_eq!(snapshot.as_of_seq, 3);
        lifecycle(&hub);
        assert!(matches!(
            sub.try_recv().unwrap(),
            Some(Delivery::Event(Event { seq: 4, .. }))
        ));
    }

    #[test]
    fn coalesces_text_but_lags_if_the_byte_limit_is_exceeded() {
        let hub = EventHub::new(State::default());
        let (mut sub, _) = hub.subscribe(spec(1, 500)).unwrap();
        for text in ["a", "b"] {
            hub.update(
                Topic::Conversation,
                EventScope::default(),
                |state| state.text.push_str(text),
                |_| {
                    (
                        EventData::TextDelta {
                            message: "one".into(),
                            text: text.into(),
                        },
                        None,
                    )
                },
            )
            .unwrap();
        }
        let Some(Delivery::Event(event)) = sub.try_recv().unwrap() else {
            panic!("expected event")
        };
        assert_eq!((event.first_seq, event.seq), (1, 2));
        assert!(matches!(event.data, EventData::TextDelta { text, .. } if text == "ab"));
        let long = "x".repeat(1000);
        hub.update(
            Topic::Conversation,
            EventScope::default(),
            |state| state.text.push_str(&long),
            |_| {
                (
                    EventData::TextDelta {
                        message: "one".into(),
                        text: long.clone(),
                    },
                    None,
                )
            },
        )
        .unwrap();
        assert!(matches!(
            sub.try_recv().unwrap(),
            Some(Delivery::Lagged {
                first_missed: 3,
                last_missed: 3
            })
        ));
        assert_eq!(sub.resync().unwrap().value.text, format!("ab{long}"));
    }

    #[test]
    fn filters_topics_and_scope_and_removes_full_detail() {
        let hub = EventHub::new(State::default());
        let mut selected = spec(3, 1000);
        selected.scope = Scope::Session("one".into());
        let (mut sub, _) = hub.subscribe(selected).unwrap();
        // Without interest, events are never dispatched, so this keeps the filter under test.
        let mut everything = spec(3, 1000);
        everything.topics = BTreeSet::from([Topic::Conversation, Topic::Model]);
        let (_everything, _) = hub.subscribe(everything).unwrap();
        let private = || Some(json!("private"));
        publish(&hub, Topic::Conversation, session("two"), private());
        publish(&hub, Topic::Model, session("one"), private());
        publish(&hub, Topic::Conversation, session("one"), private());
        let Some(Delivery::Event(event)) = sub.try_recv().unwrap() else {
            panic!("expected event")
        };
        assert_eq!(event.seq, 3);
        assert_eq!(event.topic, Topic::Conversation);
        assert!(event.full.is_none());
        assert!(sub.try_recv().unwrap().is_none());
    }

    #[test]
    fn batch_delivery_preserves_filters_detail_retention_and_deferred_wakes() {
        let hub = EventHub::new(State::default());
        hub.configure_retention(RetentionSpec {
            topic: Topic::Conversation,
            detail: Detail::Full,
            max_events: 4,
            max_bytes: 4096,
        })
        .unwrap();
        let called = Arc::new(AtomicUsize::new(0));
        let callback_called = called.clone();
        let callback_hub = hub.clone();
        let mut options = spec(4, 4096);
        options.scope = Scope::Session("one".into());
        options.wake = Some(Arc::new(move || {
            assert_eq!(
                callback_hub
                    .history(Topic::Conversation)
                    .unwrap()
                    .events
                    .len(),
                3
            );
            callback_called.fetch_add(1, Ordering::SeqCst);
        }));
        let (mut sub, _) = hub.subscribe(options).unwrap();
        let events = ["two", "one", "one"]
            .into_iter()
            .map(|session| BatchEvent {
                topic: Topic::Conversation,
                scope: EventScope {
                    session: Some(session.into()),
                    ..EventScope::default()
                },
                build: Box::new(|| {
                    (
                        EventData::Lifecycle {
                            name: "changed".into(),
                            summary: json!(null),
                        },
                        Some(json!("full detail")),
                    )
                }),
            })
            .collect();
        let notifications = hub
            .update_batch_deferred(|state| state.count += 3, events)
            .unwrap();
        assert_eq!(called.load(Ordering::SeqCst), 0);
        notifications.notify();
        assert_eq!(called.load(Ordering::SeqCst), 1);
        for seq in [2, 3] {
            let Some(Delivery::Event(event)) = sub.try_recv().unwrap() else {
                panic!("expected event")
            };
            assert_eq!(event.seq, seq);
            assert!(event.full.is_none());
        }
        assert!(sub.try_recv().unwrap().is_none());
        let snapshot = sub.resync().unwrap();
        assert_eq!(snapshot.as_of_seq, 3);
        assert_eq!(snapshot.value.count, 3);
        let history = hub.history(Topic::Conversation).unwrap();
        assert!(!history.truncated);
        assert!(
            history
                .events
                .iter()
                .all(|event| event.full == Some(json!("full detail")))
        );
    }

    #[test]
    fn snapshot_and_concurrent_tail_cover_each_change_once() {
        let hub = EventHub::new(State::default());
        let producer = hub.clone();
        let worker = std::thread::spawn(move || {
            for _ in 0..500 {
                producer
                    .update(
                        Topic::Conversation,
                        EventScope::default(),
                        |state| state.count += 1,
                        |state| {
                            (
                                EventData::Lifecycle {
                                    name: "count".into(),
                                    summary: json!(state.count),
                                },
                                None,
                            )
                        },
                    )
                    .unwrap();
            }
        });
        let (mut sub, snapshot) = hub.subscribe(spec(501, 1_000_000)).unwrap();
        worker.join().unwrap();
        let mut count = snapshot.value.count;
        let mut seq = snapshot.as_of_seq;
        while let Some(delivery) = sub.try_recv().unwrap() {
            let Delivery::Event(event) = delivery else {
                panic!("unexpected lag")
            };
            seq += 1;
            count += 1;
            assert_eq!(event.seq, seq);
            assert!(
                matches!(event.data, EventData::Lifecycle { summary, .. } if summary == json!(count))
            );
        }
        assert_eq!(count, 500);
    }

    #[test]
    fn wake_callback_can_call_back_after_lock_is_released() {
        let hub = EventHub::new(State::default());
        let callback_hub = hub.clone();
        let called = Arc::new(AtomicUsize::new(0));
        let called_by_callback = called.clone();
        let mut subscription = spec(4, 1000);
        subscription.wake = Some(Arc::new(move || {
            let (_temporary, _) = callback_hub.subscribe(spec(1, 1000)).unwrap();
            called_by_callback.fetch_add(1, Ordering::SeqCst);
        }));
        let (mut sub, _) = hub.subscribe(subscription).unwrap();
        lifecycle(&hub);
        lifecycle(&hub);
        assert_eq!(called.load(Ordering::SeqCst), 1);
        assert!(sub.try_recv().unwrap().is_some());
        assert!(sub.try_recv().unwrap().is_some());
        lifecycle(&hub);
        assert_eq!(called.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn blocking_receive_wakes_on_publication() {
        let hub = EventHub::new(State::default());
        let (mut sub, _) = hub.subscribe(spec(2, 1000)).unwrap();
        let (ready_tx, ready_rx) = std::sync::mpsc::channel();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            ready_tx.send(()).unwrap();
            done_tx.send(sub.recv().unwrap()).unwrap();
        });
        ready_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(done_rx.recv_timeout(Duration::from_millis(15)).is_err());
        lifecycle(&hub);
        let delivery = done_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("publication wakes the receiver");
        assert!(matches!(delivery, Delivery::Event(Event { seq: 1, .. })));
    }

    #[test]
    fn rate_limited_progress_delivers_latest_on_trailing_edge_in_order() {
        let clock = Arc::new(crate::time::ManualClock::new());
        let hub = EventHub::with_clock(State::default(), clock.clone());
        let mut options = spec(10, 4096);
        options.progress_interval = Some(Duration::from_millis(80));
        let (mut sub, _) = hub.subscribe(options).unwrap();
        let progress = |value: u64| {
            hub.update(
                Topic::Conversation,
                EventScope::default(),
                |state| state.count = value,
                |_| {
                    (
                        EventData::Progress {
                            key: "work".into(),
                            value: json!(value),
                        },
                        None,
                    )
                },
            )
            .unwrap();
        };
        progress(1);
        assert!(matches!(
            sub.recv().unwrap(),
            Delivery::Event(Event { seq: 1, .. })
        ));
        progress(2);
        progress(3);
        lifecycle(&hub);
        assert!(sub.try_recv().unwrap().is_none());

        clock.advance(Duration::from_millis(79));
        assert!(sub.try_recv().unwrap().is_none());

        clock.advance(Duration::from_millis(1));
        let result = sub.recv().unwrap();
        assert!(matches!(result, Delivery::Event(Event {
            first_seq: 2,
            seq: 3,
            data: EventData::Progress { value, .. },
            ..
        }) if value == json!(3)));
        assert!(matches!(
            sub.recv().unwrap(),
            Delivery::Event(Event { seq: 4, .. })
        ));
    }

    #[test]
    fn recv_timeout_returns_none_until_event_arrives() {
        let hub = EventHub::new(State::default());
        let (mut sub, _) = hub.subscribe(spec(4, 4096)).unwrap();
        assert!(
            sub.recv_timeout(Duration::from_millis(10))
                .unwrap()
                .is_none()
        );
        lifecycle(&hub);
        assert!(matches!(
            sub.recv_timeout(Duration::from_secs(1)).unwrap(),
            Some(Delivery::Event(Event { seq: 1, .. }))
        ));
    }
}
