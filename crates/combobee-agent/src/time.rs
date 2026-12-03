//! Wall-clock timestamps and an injectable clock with deadline scheduling.
//!
//! Subsystems take an `Arc<dyn Clock>` instead of reading the system time, so tests drive deadlines
//! with [`ManualClock`] and never sleep.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::collections::binary_heap::PeekMut;
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex, OnceLock};
use std::task::{Context, Poll, Waker};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use time::{
    OffsetDateTime, PrimitiveDateTime, format_description::FormatItem, macros::format_description,
};

use crate::wake::WakerSet;

// Custom descriptions rather than well_known::Rfc3339, which accepts a leap second and changes its
// value. Two descriptions are needed because the fraction form rejects whole seconds.
const TIMESTAMP_WITH_FRACTION: &[FormatItem] =
    format_description!("[year]-[month]-[day]T[hour]:[minute]:[second].[subsecond digits:3]Z");
const TIMESTAMP_WITHOUT_FRACTION: &[FormatItem] =
    format_description!("[year]-[month]-[day]T[hour]:[minute]:[second]Z");
// Milliseconds since the epoch of `PrimitiveDateTime::MAX` (9999-12-31T23:59:59.999999999Z),
// truncated to milliseconds, so the last representable millisecond formats exactly.
const MAX_UNIX_MS: u64 = 253_402_300_799_999;

/// A UTC wall-clock time with millisecond precision, stored as milliseconds since the Unix epoch.
///
/// It displays and serializes as RFC 3339 text such as `2026-11-19T08:30:00.000Z`. The representable
/// range runs from 1970-01-01T00:00:00.000Z through 9999-12-31T23:59:59.999Z; values beyond it
/// display as the upper bound.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Timestamp {
    unix_ms: u64,
}

impl Timestamp {
    /// The current system time. A system clock set before 1970 yields the epoch itself.
    pub fn now() -> Self {
        let unix_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |elapsed| {
                u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX)
            });
        Self { unix_ms }
    }

    /// Creates a timestamp from milliseconds since the Unix epoch.
    pub fn from_unix_ms(unix_ms: u64) -> Self {
        Self { unix_ms }
    }

    /// Milliseconds since the Unix epoch.
    pub fn unix_ms(self) -> u64 {
        self.unix_ms
    }

    /// Adds `ms` milliseconds, clamping at the largest representable time instead of overflowing.
    pub fn saturating_add_ms(self, ms: u64) -> Self {
        Self {
            unix_ms: self.unix_ms.saturating_add(ms),
        }
    }

    /// Parses `YYYY-MM-DDTHH:MM:SSZ` or `YYYY-MM-DDTHH:MM:SS.mmmZ`.
    ///
    /// Returns `None` for anything else: offsets other than `Z`, fractions that are not exactly
    /// three digits, invalid calendar dates, leap seconds, dates before 1970, and dates after
    /// 9999-12-31T23:59:59.999Z.
    pub fn parse(text: &str) -> Option<Self> {
        let timestamp = PrimitiveDateTime::parse(text, &TIMESTAMP_WITH_FRACTION)
            .or_else(|_| PrimitiveDateTime::parse(text, &TIMESTAMP_WITHOUT_FRACTION))
            .ok()?
            .assume_utc();
        // A negative value is a pre-1970 date, which this type cannot represent.
        let unix_ms = u64::try_from(timestamp.unix_timestamp_nanos() / 1_000_000).ok()?;
        Some(Self { unix_ms })
    }
}

impl fmt::Display for Timestamp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // The strict description keeps all three fractional digits, which a default `Display`
        // would omit for a zero fraction. `unix_ms` is a `u64` while `time` represents at most
        // year 9999, so values past the maximum clamp to it.
        let nanos = i128::from(self.unix_ms.min(MAX_UNIX_MS)) * 1_000_000;
        let timestamp = OffsetDateTime::from_unix_timestamp_nanos(nanos)
            .expect("a clamped timestamp is within the supported range");
        let text = timestamp
            .format(&TIMESTAMP_WITH_FRACTION)
            .expect("a timestamp in range formats with the fixed description");
        f.write_str(&text)
    }
}

impl Serialize for Timestamp {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for Timestamp {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = String::deserialize(deserializer)?;
        Self::parse(&text)
            .ok_or_else(|| serde::de::Error::custom("expected an RFC 3339 UTC timestamp"))
    }
}

/// Time source and deadline scheduler injected into runtime subsystems.
///
/// Keeping time behind an object-safe trait lets tests advance deadlines deterministically without
/// sleeping, while keeping public handles free of generic type parameters for C ABI compatibility.
pub trait Clock: Send + Sync {
    /// Monotonic time, used for deadlines and durations. Not related to the wall clock.
    fn now(&self) -> Instant;
    /// Wall-clock time for human-facing timestamps. It may jump, so use `now()` for deadlines.
    fn wall_now(&self) -> Timestamp;
    /// Runs `task` once `now()` reaches `deadline`. Callbacks must be quick and non-blocking.
    ///
    /// If the deadline has already passed, implementations run `task` immediately on the calling
    /// thread, so callers must not hold locks that `task` needs. Otherwise `task` runs on a
    /// clock-owned thread or inside [`ManualClock::advance`]. There is no cancellation: a task
    /// that is no longer wanted should turn itself into a no-op.
    fn schedule(&self, deadline: Instant, task: Box<dyn FnOnce() + Send>);
}

struct QueuedTask {
    deadline: Instant,
    // Insertion counter that makes tasks with equal deadlines run in scheduling order.
    order: u64,
    task: Box<dyn FnOnce() + Send>,
}

impl PartialEq for QueuedTask {
    fn eq(&self, other: &Self) -> bool {
        self.deadline == other.deadline && self.order == other.order
    }
}

impl Eq for QueuedTask {}

impl PartialOrd for QueuedTask {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for QueuedTask {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        (self.deadline, self.order).cmp(&(other.deadline, other.order))
    }
}

// Request sent to the timer worker over the channel. The worker assigns the heap order when it
// dequeues the request, so the channel's FIFO order keeps equal-deadline tasks in scheduling order.
struct ScheduleRequest {
    deadline: Instant,
    task: Box<dyn FnOnce() + Send>,
}

// A min-heap of queued tasks ordered by `(deadline, order)`, shared by ManualClock and the
// SystemClock timer worker. It assigns insertion orders on push, so callers need no shared
// counter.
struct DeadlineQueue {
    // Min-heap on (deadline, order) via `Reverse`.
    tasks: BinaryHeap<Reverse<QueuedTask>>,
    next_order: u64,
}

impl DeadlineQueue {
    fn new() -> Self {
        Self {
            tasks: BinaryHeap::new(),
            next_order: 1,
        }
    }

    fn push(&mut self, deadline: Instant, task: Box<dyn FnOnce() + Send>) {
        let order = self.next_order;
        self.next_order += 1;
        self.tasks.push(Reverse(QueuedTask {
            deadline,
            order,
            task,
        }));
    }

    // Pops the earliest task only once its deadline has been reached, returning it detached from
    // the heap so it can run outside any lock and schedule more work safely.
    fn pop_due(&mut self, now: Instant) -> Option<Box<dyn FnOnce() + Send>> {
        let top = self.tasks.peek_mut()?;
        if top.0.deadline > now {
            return None;
        }
        Some(PeekMut::pop(top).0.task)
    }
}

/// Real operating-system clock with a lazy single-thread deadline scheduler.
///
/// Clones share one timer thread, which starts on the first future-dated task. A task whose
/// deadline has already passed runs inline on the caller instead, and a panicking task is caught.
/// Dropping the last clone releases the thread asynchronously, discarding tasks still queued.
#[derive(Clone)]
pub struct SystemClock {
    // Shared by clones; dropping the last clone drops the sender and stops the worker.
    sender: Arc<OnceLock<mpsc::Sender<ScheduleRequest>>>,
}

impl SystemClock {
    /// Creates a clock whose timer thread has not started yet.
    pub fn new() -> Self {
        Self {
            sender: Arc::new(OnceLock::new()),
        }
    }
}

impl Default for SystemClock {
    fn default() -> Self {
        Self::new()
    }
}

impl Clock for SystemClock {
    fn now(&self) -> Instant {
        Instant::now()
    }

    fn wall_now(&self) -> Timestamp {
        Timestamp::now()
    }

    fn schedule(&self, deadline: Instant, task: Box<dyn FnOnce() + Send>) {
        if deadline <= Instant::now() {
            task();
            return;
        }
        // Starts the worker on first use, so clocks that never schedule cost no thread or channel.
        let sender = self.sender.get_or_init(|| {
            let (sender, receiver) = mpsc::channel();
            let _ = std::thread::Builder::new()
                .name("combobee-timer".into())
                .spawn(move || run_timer_worker(receiver));
            sender
        });
        // Send fails only if the worker could not be spawned; the task is then dropped unrun, as
        // at shutdown.
        let _ = sender.send(ScheduleRequest { deadline, task });
    }
}

fn run_timer_worker(receiver: mpsc::Receiver<ScheduleRequest>) {
    // The worker owns the queue, so no lock is needed.
    let mut queue = DeadlineQueue::new();
    loop {
        // Checking the channel before every task, even with a zero timeout for a due head, is what
        // stops the worker before the next due task once the clock is dropped.
        let message = match queue.tasks.peek() {
            Some(earliest) => receiver.recv_timeout(
                earliest
                    .0
                    .deadline
                    .saturating_duration_since(Instant::now()),
            ),
            None => receiver.recv().map_err(|_| RecvTimeoutError::Disconnected),
        };
        match message {
            Ok(request) => queue.push(request.deadline, request.task),
            Err(RecvTimeoutError::Timeout) => {
                if let Some(task) = queue.pop_due(Instant::now()) {
                    // A panicking task must not kill the shared timer thread.
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(task));
                }
            }
            // The last clock handle is gone; dropping the queue discards its pending tasks unrun.
            Err(RecvTimeoutError::Disconnected) => return,
        }
    }
}

struct ManualState {
    now: Instant,
    wall: Timestamp,
    queue: DeadlineQueue,
}

/// Deterministic clock controlled explicitly by tests.
#[derive(Clone)]
pub struct ManualClock {
    state: Arc<Mutex<ManualState>>,
}

impl ManualClock {
    /// Creates a clock frozen at a fixed, arbitrary wall-clock time.
    pub fn new() -> Self {
        Self::at(Timestamp::from_unix_ms(1_794_306_600_000))
    }

    /// Creates a clock frozen at the given wall-clock time. Its monotonic time starts at the
    /// real current `Instant` and only moves via [`advance`](Self::advance).
    pub fn at(wall: Timestamp) -> Self {
        Self {
            state: Arc::new(Mutex::new(ManualState {
                now: Instant::now(),
                wall,
                queue: DeadlineQueue::new(),
            })),
        }
    }

    /// Advances monotonic and wall time by `duration`, firing all due scheduled tasks in order.
    pub fn advance(&self, duration: Duration) {
        {
            let mut state = self.state.lock().expect("manual clock lock poisoned");
            state.now += duration;
            let ms = u64::try_from(duration.as_millis()).unwrap_or(u64::MAX);
            state.wall = state.wall.saturating_add_ms(ms);
        }
        // Pop one task at a time and run it with the lock released, so tasks may read the clock or
        // schedule new ones (which fire in this same loop if already due).
        loop {
            let mut guard = self.state.lock().expect("manual clock lock poisoned");
            // Reborrow the state out of the guard, so the disjoint field accesses in `pop_due`
            // do not conflict with the guard's deref.
            let state = &mut *guard;
            let Some(task) = state.queue.pop_due(state.now) else {
                break;
            };
            drop(guard);
            task();
        }
    }
}

impl Default for ManualClock {
    fn default() -> Self {
        Self::new()
    }
}

impl Clock for ManualClock {
    fn now(&self) -> Instant {
        self.state.lock().expect("manual clock lock poisoned").now
    }

    fn wall_now(&self) -> Timestamp {
        self.state.lock().expect("manual clock lock poisoned").wall
    }

    fn schedule(&self, deadline: Instant, task: Box<dyn FnOnce() + Send>) {
        {
            let mut state = self.state.lock().expect("manual clock lock poisoned");
            if deadline > state.now {
                state.queue.push(deadline, task);
                return;
            }
        }
        task();
    }
}

/// Schedules a one-shot waker on the shared system timer. Used by test and offline streams whose
/// delays are measured in real time.
pub(crate) fn wake_after(delay: Duration, waker: Waker) {
    static CLOCK: OnceLock<Arc<dyn Clock>> = OnceLock::new();
    let clock = CLOCK.get_or_init(|| Arc::new(SystemClock::new()) as Arc<dyn Clock>);
    clock.schedule(clock.now() + delay, Box::new(move || waker.wake()));
}

/// Resolves once the injected clock reaches `deadline`. Sleeping goes through
/// [`Clock::schedule`], so [`ManualClock::advance`] wakes sleepers deterministically and
/// [`SystemClock`] wakes them from its timer worker. Dropping the future turns the scheduled wake
/// into a no-op.
pub struct Sleep {
    clock: Arc<dyn Clock>,
    deadline: Instant,
    wakers: Arc<WakerSet>,
    scheduled: bool,
}

impl Sleep {
    /// Creates a future that completes when `clock.now()` reaches `deadline`. A deadline in the
    /// past completes on the first poll. Nothing is scheduled until the first poll.
    pub fn new(clock: Arc<dyn Clock>, deadline: Instant) -> Self {
        Self {
            clock,
            deadline,
            wakers: Arc::new(WakerSet::default()),
            scheduled: false,
        }
    }
}

impl Future for Sleep {
    type Output = ();

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        let this = self.get_mut();
        if this.clock.now() >= this.deadline {
            return Poll::Ready(());
        }
        // Register before scheduling: the clock may fire the task inline when the deadline passed
        // in the meantime, and it must find this waker.
        this.wakers.register(cx.waker());
        // The wake task wakes whatever is registered when it fires, so scheduling once is enough
        // even if the polling task changes afterwards. It holds the set weakly so a dropped
        // `Sleep` does not stay alive until the deadline.
        if !std::mem::replace(&mut this.scheduled, true) {
            let wakers = Arc::downgrade(&this.wakers);
            this.clock.schedule(
                this.deadline,
                Box::new(move || {
                    if let Some(wakers) = wakers.upgrade() {
                        wakers.wake_all();
                    }
                }),
            );
        }
        Poll::Pending
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex, mpsc};
    use std::time::Duration;

    use super::*;

    #[test]
    fn formats_and_parses_round_trip() {
        for unix_ms in [
            0,
            951_782_400_123,
            1_794_306_600_000,
            4_102_444_799_999,
            MAX_UNIX_MS,
        ] {
            let timestamp = Timestamp::from_unix_ms(unix_ms);
            assert_eq!(Timestamp::parse(&timestamp.to_string()), Some(timestamp));
        }
        assert_eq!(
            Timestamp::from_unix_ms(1_794_306_600_000).to_string(),
            "2026-11-10T10:30:00.000Z"
        );
        assert_eq!(
            Timestamp::parse("2026-11-10T10:30:00Z"),
            Some(Timestamp::from_unix_ms(1_794_306_600_000))
        );
        assert_eq!(
            Timestamp::from_unix_ms(0).to_string(),
            "1970-01-01T00:00:00.000Z"
        );
    }

    #[test]
    fn rejects_malformed_timestamps() {
        for text in [
            "2026-02-30T00:00:00Z",
            "2026-11-10 10:30:00Z",
            "2026-11-10T24:00:00Z",
            "2026-11-10T10:30:00.1Z",
            "2026-11-10T10:30:00.1234Z",
            "2026-11-10T10:30:00+01:00",
            "2026-11-10T10:30:00.000+00:00",
            "2016-12-31T23:59:60Z",
            "2026-11-10t10:30:00z",
            "2026-04-31T00:00:00Z",
            "2026-13-01T00:00:00Z",
            "2026-11-10T10:30Z",
            "2026-11-10T10:30:00.0éZ",
            "10000-01-01T00:00:00.000Z",
            "1969-12-31T23:59:59Z",
            "2026-1-10T10:30:00Z",
            "2026-11-10T10:30:00Z junk",
            "1969-12-31T23:59:59.999Z",
        ] {
            assert_eq!(Timestamp::parse(text), None, "{text}");
        }
    }

    #[test]
    fn accepts_representable_timestamps() {
        assert_eq!(
            Timestamp::parse("2024-02-29T00:00:00Z"),
            Some(Timestamp::from_unix_ms(1_709_164_800_000))
        );
        assert_eq!(
            Timestamp::parse("2026-11-10T10:30:00.000Z"),
            Some(Timestamp::from_unix_ms(1_794_306_600_000))
        );
        assert_eq!(
            Timestamp::parse("9999-12-31T23:59:59.999Z"),
            Some(Timestamp::from_unix_ms(MAX_UNIX_MS))
        );
        assert_eq!(
            Timestamp::parse("9999-12-31T23:59:59Z"),
            Some(Timestamp::from_unix_ms(253_402_300_799_000))
        );
    }

    #[test]
    fn displays_the_upper_bound_and_clamps_beyond_it() {
        assert_eq!(
            Timestamp::from_unix_ms(u64::MAX).to_string(),
            "9999-12-31T23:59:59.999Z"
        );
    }

    #[test]
    fn manual_clock_fires_due_callbacks_in_deadline_order() {
        let clock = ManualClock::at(Timestamp::from_unix_ms(1_000));
        let log = Arc::new(Mutex::new(Vec::new()));
        let start = clock.now();
        for (delay_ms, label) in [(30, "third"), (10, "first"), (10, "second")] {
            let log = log.clone();
            clock.schedule(
                start + Duration::from_millis(delay_ms),
                Box::new(move || log.lock().unwrap().push(label)),
            );
        }
        clock.advance(Duration::from_millis(9));
        assert!(log.lock().unwrap().is_empty());

        clock.advance(Duration::from_millis(1));
        assert_eq!(log.lock().unwrap().as_slice(), ["first", "second"]);
        assert_eq!(clock.wall_now().unix_ms(), 1_010);

        clock.advance(Duration::from_millis(20));
        assert_eq!(log.lock().unwrap().as_slice(), ["first", "second", "third"]);
    }

    #[test]
    fn system_clock_fires_scheduled_tasks() {
        let clock = SystemClock::new();
        let (tx, rx) = mpsc::channel();
        clock.schedule(
            clock.now() + Duration::from_millis(15),
            Box::new(move || {
                let _ = tx.send(());
            }),
        );
        rx.recv_timeout(Duration::from_secs(2))
            .expect("scheduled task should fire");
    }

    #[test]
    fn dropping_the_clock_releases_pending_tasks_without_running_them() {
        let clock = SystemClock::new();
        let token = Arc::new(());
        let released = Arc::downgrade(&token);
        let ran = Arc::new(AtomicBool::new(false));
        let flag = ran.clone();
        clock.schedule(
            clock.now() + Duration::from_secs(3600),
            Box::new(move || {
                flag.store(true, Ordering::SeqCst);
                drop(token);
            }),
        );
        drop(clock);
        let deadline = Instant::now() + Duration::from_secs(2);
        while released.upgrade().is_some() {
            assert!(
                Instant::now() < deadline,
                "timer thread should release the pending task"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            !ran.load(Ordering::SeqCst),
            "released pending task must not have run"
        );
    }

    #[test]
    fn dropping_the_clock_stops_due_tasks_queued_behind_a_running_task() {
        let clock = SystemClock::new();
        let (started_tx, started_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let ran = Arc::new(AtomicBool::new(false));
        let deadline = clock.now() + Duration::from_millis(200);
        clock.schedule(
            deadline,
            Box::new(move || {
                let _ = started_tx.send(());
                let _ = release_rx.recv();
            }),
        );
        let token = Arc::new(());
        let released = Arc::downgrade(&token);
        let flag = ran.clone();
        clock.schedule(
            deadline,
            Box::new(move || {
                let _keep = token;
                flag.store(true, Ordering::SeqCst);
            }),
        );
        started_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("first task should start");
        drop(clock);
        release_tx
            .send(())
            .expect("first task should still be waiting");
        let until = Instant::now() + Duration::from_secs(5);
        while released.upgrade().is_some() {
            assert!(
                Instant::now() < until,
                "timer thread should discard its queue"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(
            !ran.load(Ordering::SeqCst),
            "queued due task must be discarded"
        );
    }

    #[test]
    fn a_panicking_task_does_not_stop_later_tasks() {
        let clock = SystemClock::new();
        let (tx, rx) = mpsc::channel();
        clock.schedule(
            clock.now() + Duration::from_millis(50),
            Box::new(|| panic!("timer task panic")),
        );
        clock.schedule(
            clock.now() + Duration::from_millis(100),
            Box::new(move || {
                let _ = tx.send(());
            }),
        );
        rx.recv_timeout(Duration::from_secs(2))
            .expect("task after a panicking task should still fire");
    }
}
