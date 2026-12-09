//! Host-mediated capability requests: publication, lifecycle, outcomes, deadlines, and cancellation.
//!
//! A request carries its ID, session and turn, capability ID and version, validated input,
//! correlation and causation IDs, creation time, deadline, and a cancellation token. Requests are
//! never retried, so the [`RequestKey`] is a safe idempotency key. Hosts report through
//! [`Runtime::report`](crate::runtime::Runtime::report) or the [`Responder`]; reports apply at once
//! on the calling thread and must follow the lifecycle, so a running request cannot be rejected —
//! it has to fail.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::task::{Context, Poll};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{Value as Json, json};

use crate::cancellation::Cancellation;
use crate::capability::{CapabilityError, CapabilityErrorKind, Catalogue};
use crate::event::{
    BatchEvent, EventData, EventHub, EventScope, PendingNotifications, Topic, WakeCallback,
};
use crate::runtime::RuntimeState;
use crate::session::{EventDraft, SessionError, SessionEvent, SessionEventType, SessionJournal};
use crate::time::{Clock, Timestamp};
use crate::wake::WakerSet;

use crate::queue::{HostEvent, HostEventQueue};

// A progress report is bounded tighter than general host text because it is delivered repeatedly.
const MAX_PROGRESS_BYTES: usize = 4096;
const MAX_HOST_TEXT_BYTES: usize = 16 * 1024;

/// Where a request is in its lifecycle. `Completed`, `Rejected`, `Failed`, and `Cancelled` are
/// final; `TimedOut` and `Indeterminate` are neither final nor outstanding (see
/// [`is_final`](Self::is_final) and [`is_outstanding`](Self::is_outstanding)).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RequestStatus {
    /// Queued for the host, which has not reported on it yet.
    Published,
    /// The host took responsibility; work has not necessarily started.
    Accepted,
    /// The host is waiting for a user or policy decision.
    AwaitingApproval,
    /// The host started executing the operation.
    Running,
    /// ComboBee asked the host to stop (turn or session cancelled, shutdown). The host must still
    /// report the final outcome.
    CancelRequested,
    /// The host succeeded and the output was within the size limit.
    Completed,
    /// The host declined to execute the request.
    Rejected,
    /// The operation failed, or its completion exceeded the output size limit (`protocol_error`).
    Failed,
    /// The host confirmed that the operation stopped.
    Cancelled,
    /// A deadline elapsed. This does not prove that the host performed no side effect.
    TimedOut,
    /// The host reported that it cannot establish what happened.
    Indeterminate,
}

impl RequestStatus {
    /// No host report can change a final status.
    pub fn is_final(self) -> bool {
        matches!(
            self,
            Self::Completed | Self::Rejected | Self::Failed | Self::Cancelled
        )
    }

    /// The host still owns the request and ComboBee is waiting for its outcome.
    pub fn is_outstanding(self) -> bool {
        matches!(
            self,
            Self::Published
                | Self::Accepted
                | Self::AwaitingApproval
                | Self::Running
                | Self::CancelRequested
        )
    }

    /// The snake_case name used in serialized records and model-facing results.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Published => "published",
            Self::Accepted => "accepted",
            Self::AwaitingApproval => "awaiting_approval",
            Self::Running => "running",
            Self::CancelRequested => "cancel_requested",
            Self::Completed => "completed",
            Self::Rejected => "rejected",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
            Self::TimedOut => "timed_out",
            Self::Indeterminate => "indeterminate",
        }
    }
}

/// Request IDs are numbered per session, so a request is identified by both IDs.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct RequestKey {
    pub session_id: String,
    pub request_id: String,
}

impl RequestKey {
    /// Builds a key from a session ID and a request ID such as `request_1`.
    pub fn new(session_id: impl Into<String>, request_id: impl Into<String>) -> Self {
        Self {
            session_id: session_id.into(),
            request_id: request_id.into(),
        }
    }
}

impl fmt::Display for RequestKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.session_id, self.request_id)
    }
}

/// A structured failure or rejection supplied by the host.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HostError {
    /// A short machine-readable code. Reports with a blank code are refused.
    pub code: String,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub details: Option<Json>,
}

impl HostError {
    /// Creates an error without `details`.
    pub fn new(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            details: None,
        }
    }
}

/// A progress update. A report must carry a fraction, a message, or both.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Progress {
    /// Completion between 0.0 and 1.0 inclusive; other values are refused.
    pub fraction: Option<f64>,
    pub message: Option<String>,
}

/// A lifecycle change reported by the host.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "report", rename_all = "snake_case")]
pub enum HostReport {
    /// The host took responsibility; work has not necessarily started.
    Accepted {
        /// The host's own identifier for the operation, if it has one. Must be nonempty.
        host_operation_id: Option<String>,
    },
    /// The host is waiting for a user or policy decision.
    AwaitingApproval { message: Option<String> },
    /// Execution started.
    Running,
    /// A non-terminal update; it also moves a request that was not yet running to `Running`.
    Progress(Progress),
    /// Success. The output must be within the size limit, otherwise the request fails with a
    /// `protocol_error`.
    Completed { output: Json },
    /// The host declined to execute the request.
    Rejected(HostError),
    /// The operation started but failed.
    Failed(HostError),
    /// The host confirmed that the operation stopped.
    Cancelled,
    /// The host cannot establish whether or how the operation ran.
    Indeterminate { message: String },
}

impl HostReport {
    /// A `Completed` report whose output is the serialized value.
    pub fn completed(output: &impl Serialize) -> Result<Self, serde_json::Error> {
        Ok(Self::Completed {
            output: serde_json::to_value(output)?,
        })
    }

    fn name(&self) -> &'static str {
        match self {
            Self::Accepted { .. } => "accepted",
            Self::AwaitingApproval { .. } => "awaiting_approval",
            Self::Running => "running",
            Self::Progress(_) => "progress",
            Self::Completed { .. } => "completed",
            Self::Rejected(_) => "rejected",
            Self::Failed(_) => "failed",
            Self::Cancelled => "cancelled",
            Self::Indeterminate { .. } => "indeterminate",
        }
    }

    /// Reports that do not settle a request are recorded as host decisions even when they arrive
    /// after ComboBee stopped waiting and the status therefore stays unchanged.
    fn decision_event(&self) -> Option<SessionEventType> {
        match self {
            Self::Accepted { .. } => Some(SessionEventType::HostRequestAccepted),
            Self::AwaitingApproval { .. } => Some(SessionEventType::HostRequestAwaitingApproval),
            Self::Running => Some(SessionEventType::HostRequestRunning),
            Self::Progress(_) => Some(SessionEventType::HostRequestProgress),
            _ => None,
        }
    }
}

/// Why ComboBee asked the host to stop a request.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CancelReason {
    /// The turn that proposed the request was cancelled.
    TurnCancelled,
    /// The request deadline passed; the request becomes `TimedOut` rather than `CancelRequested`.
    DeadlineExceeded,
    /// The session was cancelled or closed.
    SessionClosed,
    /// The runtime is shutting down.
    Shutdown,
}

/// A validated request published to the host. Requests are never retried, so the request key is a
/// safe idempotency key.
#[derive(Clone, Debug, Serialize)]
pub struct CapabilityRequest {
    /// Numbered per session (`request_1`, ...); use [`key`](Self::key) for a unique identity.
    pub request_id: String,
    pub session_id: String,
    pub turn_id: Option<String>,
    pub capability_id: String,
    pub capability_version: String,
    /// Already validated against the capability's input schema and size limit.
    pub input: Json,
    /// Groups the records caused by one user turn.
    pub correlation_id: String,
    /// The proposal that caused this request.
    pub causation_id: Option<String>,
    pub created_at: Timestamp,
    /// When ComboBee stops waiting and marks the request `TimedOut`.
    pub deadline: Timestamp,
    /// Signalled when ComboBee asks the host to stop; the host still reports the final outcome.
    #[serde(skip)]
    pub cancellation: Cancellation,
    #[serde(skip)]
    responder: Responder,
}

impl CapabilityRequest {
    /// The session-qualified identity that reports about this request carry.
    pub fn key(&self) -> RequestKey {
        RequestKey::new(&self.session_id, &self.request_id)
    }

    /// A handle for reporting on this request from wherever it is executed, without the runtime
    /// or the key. Clones can be moved to other threads.
    pub fn responder(&self) -> Responder {
        self.responder.clone()
    }

    /// Reads the input as the type the capability's schema was built from. ComboBee has already
    /// validated it, so an error here means the schema and the type disagree; report it as a
    /// rejection.
    pub fn input_as<T: serde::de::DeserializeOwned>(&self) -> Result<T, HostError> {
        T::deserialize(&self.input)
            .map_err(|error| HostError::new("invalid_input", error.to_string()))
    }
}

/// A [`CapabilityRequest`] bound to its key, so the code that executes it needs neither the
/// runtime nor the key. Obtained from [`CapabilityRequest::responder`], and cheap to clone and
/// move to the thread that does the work.
///
/// Every method applies its report the way [`Runtime::report`](crate::runtime::Runtime::report)
/// does and fails the same way, except that it also fails with [`ReportError::Closed`] once the
/// runtime was dropped, because the handle does not keep the runtime alive.
#[derive(Clone)]
pub struct Responder {
    key: RequestKey,
    broker: Weak<BrokerInner>,
}

impl Responder {
    fn new(key: RequestKey, broker: &Arc<BrokerInner>) -> Self {
        Self {
            key,
            broker: Arc::downgrade(broker),
        }
    }

    pub fn key(&self) -> &RequestKey {
        &self.key
    }

    /// Applies any report; the shorthands below cover the common ones.
    pub fn report(&self, report: HostReport) -> Result<(), ReportError> {
        let broker = self.broker.upgrade().ok_or(ReportError::Closed)?;
        Broker { inner: broker }.report(&self.key, report)
    }

    pub fn accepted(&self, host_operation_id: Option<String>) -> Result<(), ReportError> {
        self.report(HostReport::Accepted { host_operation_id })
    }

    pub fn awaiting_approval(&self, message: Option<String>) -> Result<(), ReportError> {
        self.report(HostReport::AwaitingApproval { message })
    }

    pub fn running(&self) -> Result<(), ReportError> {
        self.report(HostReport::Running)
    }

    /// `fraction` must lie in [0, 1]; a report with neither a fraction nor a message is refused.
    pub fn progress(
        &self,
        fraction: Option<f64>,
        message: Option<String>,
    ) -> Result<(), ReportError> {
        self.report(HostReport::Progress(Progress { fraction, message }))
    }

    pub fn completed(&self, output: Json) -> Result<(), ReportError> {
        self.report(HostReport::Completed { output })
    }

    pub fn rejected(&self, error: HostError) -> Result<(), ReportError> {
        self.report(HostReport::Rejected(error))
    }

    pub fn failed(&self, error: HostError) -> Result<(), ReportError> {
        self.report(HostReport::Failed(error))
    }

    pub fn cancelled(&self) -> Result<(), ReportError> {
        self.report(HostReport::Cancelled)
    }
}

impl fmt::Debug for Responder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Responder").field("key", &self.key).finish()
    }
}

/// A snapshot of a request as ComboBee knows it, available through inspection.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RequestRecord {
    pub request_id: String,
    pub session_id: String,
    pub turn_id: Option<String>,
    pub capability_id: String,
    pub capability_version: String,
    pub input: Json,
    pub correlation_id: String,
    pub causation_id: Option<String>,
    pub status: RequestStatus,
    /// Set by an `Accepted` report that carried the host's own operation ID.
    pub host_operation_id: Option<String>,
    /// The message of the latest `AwaitingApproval` report.
    pub approval_message: Option<String>,
    /// The latest progress update.
    pub progress: Option<Progress>,
    /// Set only when the request completed successfully.
    pub output: Option<Json>,
    /// Set for rejection, failure, and indeterminate outcomes, and when ComboBee itself settles
    /// the request (`protocol_error`).
    pub error: Option<HostError>,
    /// The first reason ComboBee asked the host to stop; later reasons do not replace it.
    pub cancel_reason: Option<CancelReason>,
    /// The host reported after ComboBee stopped waiting.
    pub late: bool,
    pub created_at: Timestamp,
    pub deadline: Timestamp,
    pub updated_at: Timestamp,
}

impl RequestRecord {
    /// The session-qualified identity of this request.
    pub fn key(&self) -> RequestKey {
        RequestKey::new(&self.session_id, &self.request_id)
    }

    fn published(request: &CapabilityRequest) -> Self {
        Self {
            request_id: request.request_id.clone(),
            session_id: request.session_id.clone(),
            turn_id: request.turn_id.clone(),
            capability_id: request.capability_id.clone(),
            capability_version: request.capability_version.clone(),
            input: request.input.clone(),
            correlation_id: request.correlation_id.clone(),
            causation_id: request.causation_id.clone(),
            status: RequestStatus::Published,
            host_operation_id: None,
            approval_message: None,
            progress: None,
            output: None,
            error: None,
            cancel_reason: None,
            late: false,
            created_at: request.created_at,
            deadline: request.deadline,
            updated_at: request.created_at,
        }
    }
}

/// Size and retention bounds for the request broker.
#[derive(Clone, Debug)]
pub struct RequestLimits {
    /// Largest accepted request input, measured as serialized JSON bytes.
    pub max_input_bytes: usize,
    /// Largest accepted completion output, measured as serialized JSON bytes.
    pub max_output_bytes: usize,
    /// Admission stops when the queue holds this many events, including queued cancellation
    /// signals. Cancellation signals themselves are never refused, so the queue may exceed this
    /// bound.
    pub queue_capacity: usize,
    /// Settled request records kept per session for inspection; outstanding records are never
    /// removed.
    pub recent_per_session: usize,
}

impl Default for RequestLimits {
    fn default() -> Self {
        Self {
            max_input_bytes: 64 * 1024,
            max_output_bytes: 64 * 1024,
            queue_capacity: 1024,
            recent_per_session: 1_000,
        }
    }
}

/// Why the agent side refused a host report. Returned by
/// [`Runtime::report`](crate::runtime::Runtime::report) and the [`Responder`].
#[derive(Clone, Debug)]
pub enum ReportError {
    /// No request with that key exists in this runtime (or its session was closed).
    UnknownRequest,
    /// The request already reached a final status, so no further report can change it.
    AlreadyFinal(RequestStatus),
    /// The report does not follow the lifecycle from the request's current status.
    InvalidTransition {
        from: RequestStatus,
        /// The name of the refused report, such as `"rejected"`.
        report: &'static str,
    },
    /// The report is malformed or too large.
    InvalidReport(String),
    /// The output exceeded the size limit; the request was marked failed.
    InvalidOutput(CapabilityError),
    /// The session history could not record the report, so the request is unchanged.
    Session(SessionError),
    /// The runtime was dropped, so nothing will apply the report. Only a [`Responder`] can return
    /// this, because it does not keep the runtime alive.
    Closed,
    /// The inspection state was unavailable.
    Internal(&'static str),
}

impl fmt::Display for ReportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownRequest => write!(f, "unknown request"),
            Self::AlreadyFinal(status) => write!(f, "request is already {status:?}"),
            Self::InvalidTransition { from, report } => {
                write!(f, "cannot report {report} for a request that is {from:?}")
            }
            Self::InvalidReport(message) => write!(f, "invalid report: {message}"),
            Self::InvalidOutput(error) => write!(f, "invalid output: {error}"),
            Self::Session(error) => write!(f, "{error}"),
            Self::Closed => write!(f, "the runtime was dropped before the report"),
            Self::Internal(message) => write!(f, "request broker: {message}"),
        }
    }
}

impl std::error::Error for ReportError {}

/// Why a request could not be published to the host, or why cancelling one could not be recorded.
#[derive(Debug)]
pub enum PublishError {
    /// The proposal failed schema validation or the input size limit; it never reached the host.
    Invalid(CapabilityError),
    /// The host queue is at capacity.
    QueueFull,
    /// The runtime is shutting down and accepts no new requests.
    Closed,
    /// The turn was cancelled before the request was published.
    Cancelled,
    /// The deadline had already passed when the request was to be published.
    TimedOut,
    /// The session history could not record the event.
    Session(SessionError),
    /// The inspection state was unavailable.
    Internal(&'static str),
}

impl fmt::Display for PublishError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(error) => write!(f, "{error}"),
            Self::QueueFull => write!(f, "host request queue is full"),
            Self::Closed => write!(f, "runtime is shutting down"),
            Self::Cancelled => write!(f, "turn cancelled before the request was published"),
            Self::TimedOut => write!(f, "request deadline elapsed before publication"),
            Self::Session(error) => write!(f, "{error}"),
            Self::Internal(message) => write!(f, "request broker: {message}"),
        }
    }
}

impl std::error::Error for PublishError {}

/// One published request's shared settlement state.
struct RequestSlot {
    record: Mutex<RequestRecord>,
    /// Tasks waiting for settlement, woken by every record change.
    wakers: WakerSet,
}

impl RequestSlot {
    fn new(record: RequestRecord) -> Arc<Self> {
        Arc::new(Self {
            record: Mutex::new(record),
            wakers: WakerSet::default(),
        })
    }

    fn get(&self) -> RequestRecord {
        self.lock().clone()
    }

    fn replace(&self, record: RequestRecord) {
        *self.lock() = record;
        // Wakers run after the record lock is released, so a woken task can poll immediately.
        self.wakers.wake_all();
    }

    /// Reports whether the request settled, registering the context's waker for the next record
    /// change while it stays outstanding. Settled means no longer outstanding, so `TimedOut` and
    /// `Indeterminate` count even though a late report may still follow.
    fn poll_settled(&self, cx: &mut Context<'_>) -> Poll<RequestRecord> {
        let record = self.get();
        if !record.status.is_outstanding() {
            return Poll::Ready(record);
        }
        self.wakers.register(cx.waker());
        // Check again after registering: a change between the first read and the registration
        // would otherwise wake nobody and leave the task pending forever.
        let record = self.get();
        if !record.status.is_outstanding() {
            return Poll::Ready(record);
        }
        Poll::Pending
    }

    // A record is replaced as a whole, so a poisoned lock still holds a consistent record.
    fn lock(&self) -> MutexGuard<'_, RequestRecord> {
        self.record.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Observes one published request. Dropping it does not cancel the request.
pub(crate) struct RequestHandle {
    pub key: RequestKey,
    slot: Arc<RequestSlot>,
}

impl RequestHandle {
    pub(crate) fn poll_settled(&self, cx: &mut Context<'_>) -> Poll<RequestRecord> {
        self.slot.poll_settled(cx)
    }

    /// Waits until the host settles the request or ComboBee stops waiting for it.
    #[cfg(test)]
    pub fn settled(&self) -> RequestRecord {
        struct Unpark(std::thread::Thread);
        impl std::task::Wake for Unpark {
            fn wake(self: Arc<Self>) {
                self.0.unpark();
            }
        }
        let waker = std::task::Waker::from(Arc::new(Unpark(std::thread::current())));
        let mut cx = Context::from_waker(&waker);
        loop {
            if let Poll::Ready(record) = self.slot.poll_settled(&mut cx) {
                return record;
            }
            std::thread::park();
        }
    }
}

/// A validated proposal awaiting publication by the [`Broker`].
pub(crate) struct Publication {
    pub session_id: String,
    pub turn_id: String,
    pub causation_id: Option<String>,
    pub capability_id: String,
    pub capability_version: String,
    pub input: Json,
    pub timeout: Duration,
    pub catalogue: Arc<Catalogue>,
    pub turn_cancellation: Cancellation,
}

/// One broker-tracked request: its cancellation and record.
struct Entry {
    cancellation: Cancellation,
    record: Arc<RequestSlot>,
}

type Entries = BTreeMap<RequestKey, Entry>;

// Lock order: `entries` first, then the queue, the session journal, the event hub, and finally a
// slot's record. Nothing takes `entries` while holding any of those. Inspection notifications and
// host wake callbacks may run user code, so they are collected in `Deferred` and run only after
// `entries` is released.
//
// Final requests are removed from `entries`; the event hub's inspection state keeps their records.
struct BrokerInner {
    queue: HostEventQueue,
    entries: Mutex<Entries>,
    events: EventHub<RuntimeState>,
    journal: SessionJournal,
    clock: Arc<dyn Clock>,
    closed: AtomicBool,
    /// Set when the runtime is dropped; see [`Broker::close_reports`].
    reports_closed: AtomicBool,
    limits: RequestLimits,
}

/// Wake callbacks and inspection notifications collected while locks are held.
#[derive(Default)]
struct Deferred {
    notifications: Vec<PendingNotifications>,
    wakes: Vec<WakeCallback>,
}

impl Deferred {
    fn run(self) {
        for notifications in self.notifications {
            notifications.notify();
        }
        for wake in self.wakes {
            wake();
        }
    }
}

/// Records, delivers, and settles the requests the agent proposes to the host.
#[derive(Clone)]
pub(crate) struct Broker {
    inner: Arc<BrokerInner>,
}

impl Broker {
    pub fn with_clock(
        events: EventHub<RuntimeState>,
        limits: RequestLimits,
        journal: SessionJournal,
        clock: Arc<dyn Clock>,
    ) -> Self {
        Self {
            inner: Arc::new(BrokerInner {
                queue: HostEventQueue::new(limits.queue_capacity),
                entries: Mutex::new(BTreeMap::new()),
                events,
                journal,
                clock,
                closed: AtomicBool::new(false),
                reports_closed: AtomicBool::new(false),
                limits,
            }),
        }
    }

    pub(crate) fn queue(&self) -> HostEventQueue {
        self.inner.queue.clone()
    }

    /// Records the request in memory, then queues it for the host.
    pub fn publish(&self, publication: Publication) -> Result<RequestHandle, PublishError> {
        publication
            .catalogue
            .validate_input(
                &publication.capability_id,
                &publication.capability_version,
                &publication.input,
            )
            .map_err(PublishError::Invalid)?;
        if json_size(&publication.input) > self.inner.limits.max_input_bytes {
            return Err(PublishError::Invalid(CapabilityError::new(
                CapabilityErrorKind::InvalidInput,
                format!(
                    "input exceeds {} serialized bytes",
                    self.inner.limits.max_input_bytes
                ),
            )));
        }
        let deadline = self
            .inner
            .clock
            .now()
            .checked_add(publication.timeout)
            .ok_or(PublishError::Internal("request deadline overflow"))?;
        let mut deferred = Deferred::default();
        let published = {
            let mut entries = self.lock_entries();
            // Checked under the entries lock: `close` sets the flag and then cancels under the
            // same lock, so a request published here is always seen by that cancellation.
            if self.inner.closed.load(Ordering::Acquire) {
                return Err(PublishError::Closed);
            }
            // Every producer holds the entries lock, so the room found here is still there when
            // the request is queued.
            if !self.inner.queue.has_room() {
                return Err(PublishError::QueueFull);
            }
            if self.inner.clock.now() >= deadline {
                return Err(PublishError::TimedOut);
            }
            if publication.turn_cancellation.is_cancelled() {
                return Err(PublishError::Cancelled);
            }
            self.register(&mut entries, publication, &mut deferred)
        };
        deferred.run();
        let (key, slot) = published?;
        // The timer holds a weak reference so a pending deadline does not keep the broker alive.
        let broker = Arc::downgrade(&self.inner);
        let timer_key = key.clone();
        self.inner
            .clock
            .schedule(deadline, Box::new(move || expire(broker, &timer_key)));
        Ok(RequestHandle { key, slot })
    }
    /// Validates and applies a host report; see [`ReportError`] for how it can be refused.
    pub(crate) fn report(&self, key: &RequestKey, report: HostReport) -> Result<(), ReportError> {
        if self.inner.reports_closed.load(Ordering::Acquire) {
            return Err(ReportError::Closed);
        }
        validate_report(&report)?;
        let mut deferred = Deferred::default();
        let result = self.apply_report(key, report, &mut deferred);
        deferred.run();
        result
    }

    /// Asks the host to stop one request. A request that is unknown or no longer outstanding is
    /// left alone. The signal is sent even when the history write fails; that failure is returned.
    pub fn cancel(&self, key: &RequestKey, reason: CancelReason) -> Result<(), PublishError> {
        self.cancel_matching(reason, |candidate| candidate == key)
    }

    pub fn cancel_session(
        &self,
        session_id: &str,
        reason: CancelReason,
    ) -> Result<(), PublishError> {
        self.cancel_matching(reason, |key| key.session_id == session_id)
    }

    /// Whether the runtime has shut down and stopped accepting publications. Outstanding requests
    /// stay signalable so the host can still report their outcome.
    pub fn is_closed(&self) -> bool {
        self.inner.closed.load(Ordering::Acquire)
    }

    /// Stops applying reports, so responding handles fail with [`ReportError::Closed`]. Only the
    /// runtime's drop calls this; shutdown keeps reports open for cancellation confirmations.
    pub fn close_reports(&self) {
        self.inner.reports_closed.store(true, Ordering::Release);
    }

    /// Stops admission, signals every outstanding request, then closes the host queue.
    pub fn close(&self) -> Result<(), PublishError> {
        self.inner.closed.store(true, Ordering::Release);
        let result = self.cancel_matching(CancelReason::Shutdown, |_| true);
        // Closing last lets the host drain the cancel signals queued above before `recv` ends.
        self.inner.queue.close();
        result
    }

    /// Outstanding requests plus settled ones whose outcome is still unknown.
    pub fn pending(&self, session_id: &str) -> Result<Vec<RequestRecord>, PublishError> {
        let (_, state) = self
            .inner
            .events
            .read_state()
            .map_err(|_| PublishError::Internal("inspection state unavailable"))?;
        let mut records: Vec<_> = state
            .requests
            .values()
            .filter(|record| {
                record.session_id == session_id
                    && (record.status.is_outstanding()
                        || matches!(
                            record.status,
                            RequestStatus::Indeterminate | RequestStatus::TimedOut
                        ))
            })
            .cloned()
            .collect();
        records.sort_by_key(|record| request_ordinal(&record.request_id));
        Ok(records)
    }

    /// Discards the closed session's requests.
    pub fn forget_session(&self, session_id: &str) -> Result<(), PublishError> {
        let notifications = {
            let mut entries = self.lock_entries();
            entries.retain(|key, entry| {
                let keep = key.session_id != session_id;
                if !keep {
                    entry.cancellation.cancel();
                }
                keep
            });
            self.inner.queue.retain(|event| match event {
                HostEvent::Request(request) => request.session_id != session_id,
                HostEvent::CancelRequested { .. } => true,
            });
            let session_id = session_id.to_owned();
            self.inner
                .events
                .update_batch_deferred(
                    move |state| {
                        state.requests.retain(|key, _| key.session_id != session_id);
                        state.settled.remove(&session_id);
                    },
                    Vec::new(),
                )
                .map_err(|_| PublishError::Internal("failed to remove request inspection state"))?
        };
        notifications.notify();
        Ok(())
    }

    /// Records the request, enters it into the tracked set, and queues it for the host, all under
    /// the caller's `entries` lock. The host can neither see the request before it is journaled
    /// nor report on it before it is tracked, and its cancellation cannot be missed.
    fn register(
        &self,
        entries: &mut Entries,
        publication: Publication,
        deferred: &mut Deferred,
    ) -> Result<(RequestKey, Arc<RequestSlot>), PublishError> {
        let request_id = self
            .inner
            .journal
            .allocate_request_id(&publication.session_id)
            .map_err(PublishError::Session)?;
        let now = self.inner.clock.wall_now();
        let deadline = now
            .saturating_add_ms(u64::try_from(publication.timeout.as_millis()).unwrap_or(u64::MAX));
        let cancellation = Cancellation::new();
        let responder = Responder::new(
            RequestKey::new(&publication.session_id, &request_id),
            &self.inner,
        );
        let request = CapabilityRequest {
            request_id,
            session_id: publication.session_id,
            turn_id: Some(publication.turn_id.clone()),
            capability_id: publication.capability_id,
            capability_version: publication.capability_version,
            input: publication.input,
            correlation_id: publication.turn_id,
            causation_id: publication.causation_id,
            created_at: now,
            deadline,
            cancellation: cancellation.clone(),
            responder,
        };
        let record = RequestRecord::published(&request);
        self.journal(None, &record, SessionEventType::CapabilityRequestPublished)
            .map_err(PublishError::Session)?;
        let key = request.key();
        let slot = RequestSlot::new(record.clone());
        entries.insert(
            key.clone(),
            Entry {
                cancellation,
                record: slot.clone(),
            },
        );
        match self.update_inspection(entries, &record, "published") {
            Ok(notifications) => deferred.notifications.push(notifications),
            Err(message) => {
                entries.remove(&key);
                return Err(PublishError::Internal(message));
            }
        }
        deferred
            .wakes
            .extend(self.inner.queue.push(HostEvent::Request(Box::new(request))));
        Ok((key, slot))
    }
    fn apply_report(
        &self,
        key: &RequestKey,
        report: HostReport,
        deferred: &mut Deferred,
    ) -> Result<(), ReportError> {
        let mut entries = self.lock_entries();
        let Some(entry) = entries.get(key) else {
            return Err(self.missing(key));
        };
        let before = entry.record.get();
        let decision = report.decision_event();
        let report_name = report.name();
        let mut record = before.clone();
        let violation = transition(&mut record, report, self.inner.limits.max_output_bytes)?;
        record.updated_at = self.inner.clock.wall_now();
        let event_type = decision.unwrap_or_else(|| status_event(record.status));
        // Record first: a report the history cannot hold must not change the request.
        self.journal(Some(&before), &record, event_type)
            .map_err(ReportError::Session)?;
        entry.record.replace(record.clone());
        let notification = self
            .update_inspection(
                &entries,
                &record,
                if decision.is_some() {
                    report_name
                } else {
                    record.status.as_str()
                },
            )
            .map_err(ReportError::Internal);
        // `TimedOut` and `Indeterminate` stay registered so a late report can still arrive. A final
        // request is removed even if the inspection update failed, so it cannot be reported again.
        if record.status.is_final() {
            entries.remove(key);
        }
        deferred.notifications.push(notification?);
        // An output violation is reported after the failure was recorded, so the host sees an
        // error even though the request itself has settled.
        violation.map_or(Ok(()), Err)
    }

    /// Signals every matching request, even if recording one of them fails.
    fn cancel_matching(
        &self,
        reason: CancelReason,
        matches: impl Fn(&RequestKey) -> bool,
    ) -> Result<(), PublishError> {
        let mut deferred = Deferred::default();
        let result = {
            let entries = self.lock_entries();
            let keys: Vec<_> = entries.keys().filter(|key| matches(key)).cloned().collect();
            let mut failure = None;
            for key in keys {
                if let Err(error) = self.signal_cancel(&entries, &key, reason, &mut deferred) {
                    failure.get_or_insert(error);
                }
            }
            failure.map_or(Ok(()), |error| Err(PublishError::Session(error)))
        };
        deferred.run();
        result
    }

    /// The host is always told to stop. A history write failure is returned afterwards and is
    /// also recorded on the session.
    fn signal_cancel(
        &self,
        entries: &Entries,
        key: &RequestKey,
        reason: CancelReason,
        deferred: &mut Deferred,
    ) -> Result<(), SessionError> {
        let Some(entry) = entries.get(key) else {
            return Ok(());
        };
        let next = if reason == CancelReason::DeadlineExceeded {
            RequestStatus::TimedOut
        } else {
            RequestStatus::CancelRequested
        };
        let before = entry.record.get();
        // Idempotent: a request that already timed out, is indeterminate, or is already in the
        // target status is not signalled twice. A `CancelRequested` request can still time out.
        if !before.status.is_outstanding() || before.status == next {
            return Ok(());
        }
        entry.cancellation.cancel();
        let mut record = before.clone();
        record.status = next;
        // The first reason wins, so a timeout after a turn cancel keeps `TurnCancelled`.
        record.cancel_reason.get_or_insert(reason);
        record.updated_at = self.inner.clock.wall_now();
        let event_type = status_event(next);
        let journaled = self.journal(Some(&before), &record, event_type);
        deferred
            .wakes
            .extend(self.inner.queue.push(HostEvent::CancelRequested {
                key: key.clone(),
                reason,
            }));
        entry.record.replace(record.clone());
        deferred
            .notifications
            .extend(self.update_inspection(entries, &record, next.as_str()).ok());
        journaled
    }

    // Final requests leave `entries`, so a report for one is told apart from a report for an
    // unknown ID by looking in the inspection state, which keeps recent settled records.
    fn missing(&self, key: &RequestKey) -> ReportError {
        match self.inner.events.read_state() {
            Ok((_, state)) => state
                .requests
                .get(key)
                .map_or(ReportError::UnknownRequest, |record| {
                    ReportError::AlreadyFinal(record.status)
                }),
            Err(_) => ReportError::Internal("inspection state unavailable"),
        }
    }

    // Each critical section updates the map in single steps, so a poisoned lock is still consistent.
    fn lock_entries(&self) -> MutexGuard<'_, Entries> {
        self.inner
            .entries
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Appends a request event. A publication carries the full request; later events carry only
    /// what changed. Callers hold the entries lock, which keeps history in report order.
    fn journal(
        &self,
        before: Option<&RequestRecord>,
        record: &RequestRecord,
        event_type: SessionEventType,
    ) -> Result<(), SessionError> {
        let payload = match before {
            None => json!(PublishedPayload::from(record)),
            Some(before) => json!(RequestChange::between(before, record)),
        };
        let draft = EventDraft {
            event_type,
            payload,
            turn_id: record.turn_id.clone(),
            request_id: Some(record.request_id.clone()),
            host_operation_id: record.host_operation_id.clone(),
            correlation_id: Some(record.correlation_id.clone()),
            causation_id: record.causation_id.clone(),
        };
        self.inner.journal.append(&record.session_id, draft)
    }

    /// Updates the inspection state and queues a `request.<name>` event. The returned notifications must be
    /// sent after the caller releases its locks. Settled records beyond `recent_per_session` are
    /// evicted unless their request is still registered in `entries`.
    fn update_inspection(
        &self,
        entries: &Entries,
        record: &RequestRecord,
        name: &'static str,
    ) -> Result<PendingNotifications, &'static str> {
        let limit = self.inner.limits.recent_per_session;
        let summary = json!(record);
        let settled = record.status.is_final();
        let record = record.clone();
        let key = record.key();
        let scope = EventScope {
            session: Some(key.session_id.clone()),
            request: Some(key.request_id.clone()),
        };
        self.inner
            .events
            .update_batch_deferred(
                move |state| {
                    state.requests.insert(key.clone(), record);
                    if settled {
                        let recent = state.settled.entry(key.session_id.clone()).or_default();
                        if !recent.contains(&key.request_id) {
                            recent.push_back(key.request_id.clone());
                        }
                        while recent.len() > limit {
                            if let Some(old) = recent.pop_front() {
                                let old = RequestKey::new(&key.session_id, old);
                                if !entries.contains_key(&old) {
                                    state.requests.remove(&old);
                                }
                            }
                        }
                    }
                },
                vec![BatchEvent {
                    topic: Topic::Request,
                    scope,
                    build: Box::new(move || {
                        (
                            EventData::Lifecycle {
                                name: format!("request.{name}"),
                                summary,
                            },
                            None,
                        )
                    }),
                }],
            )
            .map_err(|_| "failed to publish request inspection state")
    }

    #[cfg(test)]
    fn events(&self) -> &EventHub<RuntimeState> {
        &self.inner.events
    }
}

// The deadline timer holds a weak reference so a pending deadline does not keep the broker alive.
fn expire(broker: Weak<BrokerInner>, key: &RequestKey) {
    if let Some(inner) = broker.upgrade() {
        // The request still times out if the history cannot record it.
        let _ = (Broker { inner }).cancel(key, CancelReason::DeadlineExceeded);
    }
}

/// Applies a report and returns the output violation, if any, that turned completion into failure.
fn transition(
    record: &mut RequestRecord,
    report: HostReport,
    max_output_bytes: usize,
) -> Result<Option<ReportError>, ReportError> {
    use RequestStatus as S;
    let from = record.status;
    let invalid = ReportError::InvalidTransition {
        from,
        report: report.name(),
    };
    // ComboBee stopped waiting, but the host may still be working. Non-terminal reports are
    // then recorded without reviving the status, and a final one is accepted and marked late.
    let ended_waiting = matches!(from, S::TimedOut | S::Indeterminate);
    let mut violation = None;
    // Final requests never get here (the broker drops them), so `Completed`, `Failed`, and
    // `Cancelled` are valid from every status this function sees.
    match report {
        HostReport::Accepted { host_operation_id } => {
            if !matches!(from, S::Published | S::AwaitingApproval) && !ended_waiting {
                return Err(invalid);
            }
            if host_operation_id.is_some() {
                record.host_operation_id = host_operation_id;
            }
            if !ended_waiting {
                record.status = S::Accepted;
            }
        }
        HostReport::AwaitingApproval { message } => {
            if !matches!(from, S::Published | S::Accepted) {
                return Err(invalid);
            }
            record.status = S::AwaitingApproval;
            record.approval_message = message;
        }
        HostReport::Running => {
            if !matches!(from, S::Published | S::Accepted | S::AwaitingApproval) && !ended_waiting {
                return Err(invalid);
            }
            if !ended_waiting {
                record.status = S::Running;
            }
        }
        HostReport::Progress(update) => {
            if !from.is_outstanding() && !ended_waiting {
                return Err(invalid);
            }
            if matches!(from, S::Published | S::Accepted | S::AwaitingApproval) {
                record.status = S::Running;
            }
            record.progress = Some(update);
        }
        // Rejection means the host never started, so a running request has to fail instead.
        // `CancelRequested` is allowed because that status no longer records whether work began.
        HostReport::Rejected(reason) => {
            if !matches!(
                from,
                S::Published | S::Accepted | S::AwaitingApproval | S::CancelRequested
            ) && !ended_waiting
            {
                return Err(invalid);
            }
            record.status = S::Rejected;
            record.error = Some(reason);
        }
        // A completion that breaks the output contract becomes a failure, never a success.
        // The violation is also returned so the host learns that its report was wrong.
        HostReport::Completed { output } => {
            if json_size(&output) > max_output_bytes {
                let error = CapabilityError::new(
                    CapabilityErrorKind::InvalidOutput,
                    format!("output exceeds {max_output_bytes} serialized bytes"),
                );
                record.status = S::Failed;
                record.error = Some(HostError::new("protocol_error", error.to_string()));
                violation = Some(ReportError::InvalidOutput(error));
            } else {
                record.status = S::Completed;
                record.output = Some(output);
            }
        }
        HostReport::Failed(failure) => {
            record.status = S::Failed;
            record.error = Some(failure);
        }
        HostReport::Cancelled => record.status = S::Cancelled,
        HostReport::Indeterminate { message } => {
            if !from.is_outstanding() && from != S::TimedOut {
                return Err(invalid);
            }
            record.status = S::Indeterminate;
            record.error = Some(HostError::new("indeterminate", message));
        }
    }
    if ended_waiting && record.status.is_final() {
        record.late = true;
    }
    Ok(violation)
}

/// Rejects malformed or oversized reports before they touch any request state.
fn validate_report(report: &HostReport) -> Result<(), ReportError> {
    let too_long = |text: &str| text.len() > MAX_HOST_TEXT_BYTES;
    match report {
        HostReport::Progress(progress) => {
            if progress.fraction.is_none() && progress.message.is_none() {
                return Err(ReportError::InvalidReport(
                    "progress needs a fraction or a message".into(),
                ));
            }
            if progress
                .fraction
                .is_some_and(|fraction| !fraction.is_finite() || !(0.0..=1.0).contains(&fraction))
            {
                return Err(ReportError::InvalidReport(
                    "progress fraction must be between zero and one".into(),
                ));
            }
            if json_size(&json!(progress)) > MAX_PROGRESS_BYTES {
                return Err(ReportError::InvalidReport(
                    "progress exceeds 4 KiB serialized".into(),
                ));
            }
        }
        HostReport::Rejected(error) | HostReport::Failed(error)
            if error.code.trim().is_empty() || json_size(&json!(error)) > MAX_HOST_TEXT_BYTES =>
        {
            return Err(ReportError::InvalidReport(
                "errors need a code and must fit in 16 KiB serialized".into(),
            ));
        }
        HostReport::Accepted {
            host_operation_id: Some(id),
        } if id.trim().is_empty() || too_long(id) => {
            return Err(ReportError::InvalidReport(
                "host operation ID must be nonempty and bounded".into(),
            ));
        }
        HostReport::AwaitingApproval {
            message: Some(message),
        }
        | HostReport::Indeterminate { message }
            if too_long(message) =>
        {
            return Err(ReportError::InvalidReport("message exceeds 16 KiB".into()));
        }
        _ => {}
    }
    Ok(())
}

/// Serialized size in bytes; a value that cannot be serialized counts as too large.
fn json_size(value: &Json) -> usize {
    serde_json::to_vec(value).map_or(usize::MAX, |bytes| bytes.len())
}

/// Orders request IDs within a session numerically rather than lexically.
pub(crate) fn request_ordinal(request_id: &str) -> Option<u64> {
    request_id.strip_prefix("request_")?.parse().ok()
}

/// Rebuilds request records from the in-memory history in publication order.
///
/// Fails with [`SessionError::InvalidHistory`] if a publication is malformed or duplicated, or a
/// lifecycle event has no earlier publication or an unreadable payload.
/// The effect of one event on a request record: its index in publication order and the status it
/// had before, or `None` when the event published the request.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RequestUpdate {
    pub index: usize,
    pub previous: Option<RequestStatus>,
}

/// Request records rebuilt one event at a time, in publication order.
#[derive(Clone, Debug)]
pub(crate) struct RequestReplay {
    session_id: String,
    records: Vec<RequestRecord>,
    positions: BTreeMap<String, usize>,
}

impl RequestReplay {
    pub fn new(session_id: &str) -> Self {
        Self {
            session_id: session_id.into(),
            records: Vec::new(),
            positions: BTreeMap::new(),
        }
    }

    pub fn records(&self) -> &[RequestRecord] {
        &self.records
    }

    pub fn into_records(self) -> Vec<RequestRecord> {
        self.records
    }

    pub fn position(&self, request_id: &str) -> Option<usize> {
        self.positions.get(request_id).copied()
    }

    /// Applies one event and reports the request record it changed, if any. Events without a
    /// request ID leave the replay unchanged.
    pub fn apply(&mut self, event: &SessionEvent) -> Result<Option<RequestUpdate>, SessionError> {
        let Some(request_id) = &event.request_id else {
            return Ok(None);
        };
        let invalid = |message: &str| {
            SessionError::InvalidHistory(format!("{} for {request_id}: {message}", event.event_id))
        };
        if event.event_type == SessionEventType::CapabilityRequestPublished {
            let payload: PublishedPayload = serde_json::from_value(event.payload.clone())
                .map_err(|error| invalid(&error.to_string()))?;
            let correlation_id = event
                .correlation_id
                .clone()
                .ok_or_else(|| invalid("missing correlation ID"))?;
            let index = self.records.len();
            if self.positions.insert(request_id.clone(), index).is_some() {
                return Err(invalid("duplicate publication"));
            }
            self.records.push(RequestRecord {
                request_id: request_id.clone(),
                session_id: self.session_id.clone(),
                turn_id: event.turn_id.clone(),
                capability_id: payload.capability_id,
                capability_version: payload.capability_version,
                input: payload.input,
                correlation_id,
                causation_id: event.causation_id.clone(),
                status: RequestStatus::Published,
                host_operation_id: None,
                approval_message: None,
                progress: None,
                output: None,
                error: None,
                cancel_reason: None,
                late: false,
                created_at: payload.created_at,
                deadline: payload.deadline,
                updated_at: event.timestamp,
            });
            Ok(Some(RequestUpdate {
                index,
                previous: None,
            }))
        } else if event.event_type.is_request_lifecycle() {
            let index = self
                .position(request_id)
                .ok_or_else(|| invalid("no publication precedes it"))?;
            let record = &mut self.records[index];
            let previous = record.status;
            let change: RequestChange = serde_json::from_value(event.payload.clone())
                .map_err(|error| invalid(&error.to_string()))?;
            change.apply(record);
            // The host operation ID is stored on the event envelope, not in the change payload.
            if event.host_operation_id.is_some() {
                record.host_operation_id = event.host_operation_id.clone();
            }
            record.updated_at = event.timestamp;
            Ok(Some(RequestUpdate {
                index,
                previous: Some(previous),
            }))
        } else {
            Ok(None)
        }
    }
}

/// The payload of a publication event. It is the only event that stores the full request; the
/// IDs live on the event envelope and every later event stores a [`RequestChange`].
#[derive(Serialize, Deserialize)]
struct PublishedPayload {
    capability_id: String,
    capability_version: String,
    input: Json,
    created_at: Timestamp,
    deadline: Timestamp,
}

impl From<&RequestRecord> for PublishedPayload {
    fn from(record: &RequestRecord) -> Self {
        Self {
            capability_id: record.capability_id.clone(),
            capability_version: record.capability_version.clone(),
            input: record.input.clone(),
            created_at: record.created_at,
            deadline: record.deadline,
        }
    }
}

/// The fields of a request record that one lifecycle event changed. An absent field is unchanged;
/// a `null` field was cleared.
#[derive(Serialize, Deserialize)]
struct RequestChange {
    status: RequestStatus,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present"
    )]
    approval_message: Option<Option<String>>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present"
    )]
    progress: Option<Option<Progress>>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present"
    )]
    output: Option<Option<Json>>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present"
    )]
    error: Option<Option<HostError>>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present"
    )]
    cancel_reason: Option<Option<CancelReason>>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    late: bool,
}

impl RequestChange {
    fn between(before: &RequestRecord, after: &RequestRecord) -> Self {
        fn changed<T: Clone + PartialEq>(
            before: &Option<T>,
            after: &Option<T>,
        ) -> Option<Option<T>> {
            (before != after).then(|| after.clone())
        }
        Self {
            status: after.status,
            approval_message: changed(&before.approval_message, &after.approval_message),
            progress: changed(&before.progress, &after.progress),
            output: changed(&before.output, &after.output),
            error: changed(&before.error, &after.error),
            cancel_reason: changed(&before.cancel_reason, &after.cancel_reason),
            // `late` only ever turns on, so it is recorded once, by the event that set it.
            late: after.late && !before.late,
        }
    }

    fn apply(self, record: &mut RequestRecord) {
        fn set<T>(field: &mut Option<T>, change: Option<Option<T>>) {
            if let Some(value) = change {
                *field = value;
            }
        }
        record.status = self.status;
        record.late |= self.late;
        set(&mut record.approval_message, self.approval_message);
        set(&mut record.progress, self.progress);
        set(&mut record.output, self.output);
        set(&mut record.error, self.error);
        set(&mut record.cancel_reason, self.cancel_reason);
    }
}

/// Distinguishes a field that is present but `null` from one that is absent.
fn present<'de, D, T>(deserializer: D) -> Result<Option<Option<T>>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer).map(Some)
}

/// The event type that records a request entering `status`.
fn status_event(status: RequestStatus) -> SessionEventType {
    match status {
        RequestStatus::Published => SessionEventType::CapabilityRequestPublished,
        RequestStatus::Accepted => SessionEventType::HostRequestAccepted,
        RequestStatus::AwaitingApproval => SessionEventType::HostRequestAwaitingApproval,
        RequestStatus::Running => SessionEventType::HostRequestRunning,
        RequestStatus::CancelRequested => SessionEventType::CapabilityRequestCancelRequested,
        RequestStatus::Completed => SessionEventType::CapabilityRequestCompleted,
        RequestStatus::Rejected => SessionEventType::HostRequestRejected,
        RequestStatus::Failed => SessionEventType::CapabilityRequestFailed,
        RequestStatus::Cancelled => SessionEventType::CapabilityRequestCancelled,
        RequestStatus::TimedOut => SessionEventType::CapabilityRequestTimedOut,
        RequestStatus::Indeterminate => SessionEventType::CapabilityRequestIndeterminate,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use serde_json::Value as Json;
    use serde_json::json;

    use super::*;
    use crate::cancellation::Cancellation;
    use crate::capability::CapabilityDescriptor;
    use crate::capability::{CapabilityErrorKind, Catalogue};
    use crate::event::EventHub;

    fn replay_requests(
        session_id: &str,
        history: &[Arc<SessionEvent>],
    ) -> Result<Vec<RequestRecord>, SessionError> {
        let mut replay = RequestReplay::new(session_id);
        for event in history {
            replay.apply(event)?;
        }
        Ok(replay.into_records())
    }
    use crate::queue::RecvTimeoutError;
    use crate::runtime::RuntimeState;
    use crate::session::{SessionError, SessionEvent, SessionEventType, SessionJournal};
    use crate::time::{SystemClock, Timestamp};

    fn catalogue() -> Arc<Catalogue> {
        let mut catalogue = Catalogue::new();
        catalogue
            .register(CapabilityDescriptor {
                id: "test.paint".into(),
                version: "1".into(),
                description: "Paint a host object".into(),
                input_schema: json!({
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["color"],
                    "properties": {"color": {"type": "string"}}
                }),
                ..CapabilityDescriptor::default()
            })
            .unwrap();
        Arc::new(catalogue)
    }

    struct Fixture {
        broker: Broker,
        sessions: SessionJournal,
        session_id: String,
    }

    impl Fixture {
        fn new(limits: RequestLimits) -> Self {
            let sessions = SessionJournal::new(Arc::new(SystemClock::new()));
            let session_id = sessions.create("test", "offline").unwrap();
            Self {
                broker: Broker::with_clock(
                    EventHub::new(RuntimeState::default()),
                    limits,
                    sessions.clone(),
                    Arc::new(SystemClock::new()),
                ),
                sessions,
                session_id,
            }
        }

        fn key(&self, request_id: &str) -> RequestKey {
            RequestKey::new(&self.session_id, request_id)
        }

        fn publication(&self, input: Json, timeout: Duration) -> Publication {
            Publication {
                session_id: self.session_id.clone(),
                turn_id: "turn_1".into(),
                causation_id: Some("turn_1_action_1".into()),
                capability_id: "test.paint".into(),
                capability_version: "1".into(),
                input,
                timeout,
                catalogue: catalogue(),
                turn_cancellation: Cancellation::new(),
            }
        }

        fn publish(&self) -> (RequestHandle, CapabilityRequest) {
            let handle = self
                .broker
                .publish(self.publication(json!({"color": "red"}), Duration::from_secs(60)))
                .unwrap();
            let Some(HostEvent::Request(request)) = self.broker.queue().try_recv() else {
                panic!("request was not queued");
            };
            (handle, *request)
        }

        fn report(&self, request_id: &str, report: HostReport) -> Result<(), ReportError> {
            self.broker.report(&self.key(request_id), report)
        }
    }

    fn status(handle: &RequestHandle) -> RequestStatus {
        handle.slot.get().status
    }

    #[test]
    fn invalid_input_is_never_published() {
        let fixture = Fixture::new(RequestLimits::default());
        let error = fixture
            .broker
            .publish(fixture.publication(json!({"color": 3}), Duration::from_secs(1)))
            .err()
            .unwrap();
        assert!(
            matches!(error, PublishError::Invalid(error) if error.kind == CapabilityErrorKind::InvalidInput)
        );
        assert!(fixture.broker.queue().is_empty());
        let small = Fixture::new(RequestLimits {
            max_input_bytes: 8,
            ..RequestLimits::default()
        });
        let error = small
            .broker
            .publish(small.publication(json!({"color": "crimson"}), Duration::from_secs(1)))
            .err()
            .unwrap();
        assert!(matches!(error, PublishError::Invalid(_)));
    }

    #[test]
    fn published_requests_carry_correlation_and_settle_through_reports() {
        let fixture = Fixture::new(RequestLimits::default());
        let (handle, request) = fixture.publish();
        assert_eq!(request.request_id, "request_1");
        assert_eq!(request.key(), fixture.key("request_1"));
        assert_eq!(request.correlation_id, "turn_1");
        assert_eq!(request.causation_id.as_deref(), Some("turn_1_action_1"));
        assert!(request.deadline > request.created_at);
        fixture
            .report(
                "request_1",
                HostReport::Accepted {
                    host_operation_id: Some("op_7".into()),
                },
            )
            .unwrap();
        assert_eq!(status(&handle), RequestStatus::Accepted);
        fixture
            .report(
                "request_1",
                HostReport::Progress(Progress {
                    fraction: Some(0.5),
                    message: None,
                }),
            )
            .unwrap();
        assert_eq!(status(&handle), RequestStatus::Running);
        fixture
            .report(
                "request_1",
                HostReport::Completed {
                    output: json!({"painted": true}),
                },
            )
            .unwrap();
        let record = handle.settled();
        assert_eq!(record.status, RequestStatus::Completed);
        assert_eq!(record.host_operation_id.as_deref(), Some("op_7"));
        assert_eq!(record.output, Some(json!({"painted": true})));
        assert!(matches!(
            fixture.report("request_1", HostReport::Cancelled),
            Err(ReportError::AlreadyFinal(RequestStatus::Completed))
        ));
        assert!(matches!(
            fixture.report("request_9", HostReport::Running),
            Err(ReportError::UnknownRequest)
        ));
        assert!(matches!(
            fixture.broker.report(
                &RequestKey::new("session_other", "request_1"),
                HostReport::Running
            ),
            Err(ReportError::UnknownRequest)
        ));
    }

    #[test]
    fn history_records_only_what_each_event_changed_and_replays_the_record() {
        let fixture = Fixture::new(RequestLimits::default());
        let (handle, _) = fixture.publish();
        for report in [
            HostReport::Accepted {
                host_operation_id: Some("op_1".into()),
            },
            HostReport::Progress(Progress {
                fraction: Some(0.5),
                message: None,
            }),
            HostReport::Completed {
                output: json!({"painted": true}),
            },
        ] {
            fixture.report("request_1", report).unwrap();
        }
        let live = handle.settled();
        let history = fixture
            .sessions
            .shared_history(&fixture.session_id, 1)
            .unwrap();
        let request_events: Vec<_> = history
            .iter()
            .filter(|event| event.request_id.is_some())
            .collect();
        assert_eq!(request_events.len(), 4);
        assert_eq!(request_events[0].payload["input"], json!({"color": "red"}));
        assert!(
            request_events[1..]
                .iter()
                .all(|event| event.payload.get("input").is_none())
        );
        assert_eq!(request_events[3].host_operation_id.as_deref(), Some("op_1"));
        let replayed = replay_requests(&fixture.session_id, &history).unwrap();
        let mut restored = replayed[0].clone();
        restored.updated_at = live.updated_at;
        assert_eq!(restored, live);
    }

    #[test]
    fn replay_applies_fields_cleared_by_a_report() {
        let fixture = Fixture::new(RequestLimits::default());
        let (handle, _) = fixture.publish();
        for report in [
            HostReport::AwaitingApproval {
                message: Some("confirm the color".into()),
            },
            HostReport::Accepted {
                host_operation_id: None,
            },
            HostReport::AwaitingApproval { message: None },
        ] {
            fixture.report("request_1", report).unwrap();
        }
        let live = handle.slot.get();
        assert_eq!(live.approval_message, None);
        let history = fixture
            .sessions
            .shared_history(&fixture.session_id, 1)
            .unwrap();
        let mut restored = replay_requests(&fixture.session_id, &history)
            .unwrap()
            .remove(0);
        restored.updated_at = live.updated_at;
        assert_eq!(restored, live);
    }

    fn replayed_event(
        sequence: u64,
        request_id: &str,
        event_type: SessionEventType,
        payload: Json,
    ) -> SessionEvent {
        SessionEvent {
            event_id: format!("event_{sequence}"),
            session_id: "session_replay".into(),
            sequence,
            timestamp: Timestamp::now(),
            event_type,
            schema_version: crate::session::EVENT_SCHEMA_VERSION,
            turn_id: Some("turn_1".into()),
            request_id: Some(request_id.into()),
            host_operation_id: None,
            correlation_id: Some("turn_1".into()),
            causation_id: None,
            payload,
        }
    }

    fn published(sequence: u64, request_id: &str) -> SessionEvent {
        let now = Timestamp::now();
        replayed_event(
            sequence,
            request_id,
            SessionEventType::CapabilityRequestPublished,
            json!(PublishedPayload {
                capability_id: "test.paint".into(),
                capability_version: "1".into(),
                input: json!({"color": "red"}),
                created_at: now,
                deadline: now,
            }),
        )
    }

    fn timed_out(sequence: u64, request_id: &str) -> SessionEvent {
        replayed_event(
            sequence,
            request_id,
            SessionEventType::CapabilityRequestTimedOut,
            json!({"status": "timed_out", "cancel_reason": "deadline_exceeded"}),
        )
    }

    #[test]
    fn replay_keeps_late_outcomes_settled_and_marked_late() {
        let history = [
            published(1, "request_1"),
            timed_out(2, "request_1"),
            replayed_event(
                3,
                "request_1",
                SessionEventType::CapabilityRequestCompleted,
                json!({"status": "completed", "output": {"painted": true}, "late": true}),
            ),
        ]
        .map(Arc::new);
        let replayed = replay_requests("session_replay", &history).unwrap();
        let record = &replayed[0];
        assert_eq!(record.status, RequestStatus::Completed);
        assert!(record.late);
        assert_eq!(record.output, Some(json!({"painted": true})));
    }

    #[test]
    fn replay_rejects_inconsistent_request_histories() {
        let mut uncorrelated = published(1, "request_1");
        uncorrelated.correlation_id = None;
        let mut malformed_publication = published(1, "request_1");
        malformed_publication.payload = json!({"capability_id": 3});
        let malformed_change = replayed_event(
            2,
            "request_1",
            SessionEventType::HostRequestRunning,
            json!({"status": "sleeping"}),
        );
        for (history, expected) in [
            (
                vec![timed_out(1, "request_1")],
                "no publication precedes it",
            ),
            (
                vec![published(1, "request_1"), published(2, "request_1")],
                "duplicate publication",
            ),
            (vec![uncorrelated], "missing correlation ID"),
            (vec![malformed_publication], "invalid type"),
            (
                vec![published(1, "request_1"), malformed_change],
                "unknown variant",
            ),
        ] {
            let history: Vec<_> = history.into_iter().map(Arc::new).collect();
            match replay_requests("session_replay", &history) {
                Err(SessionError::InvalidHistory(message)) => {
                    assert!(message.contains(expected), "{message}");
                }
                Err(error) => panic!("unexpected error: {error}"),
                Ok(_) => panic!("history was accepted: {expected}"),
            }
        }
    }

    #[test]
    fn reports_must_follow_the_lifecycle() {
        let fixture = Fixture::new(RequestLimits::default());
        let (handle, _) = fixture.publish();
        fixture.report("request_1", HostReport::Running).unwrap();
        assert!(matches!(
            fixture.report(
                "request_1",
                HostReport::Accepted {
                    host_operation_id: None
                }
            ),
            Err(ReportError::InvalidTransition {
                from: RequestStatus::Running,
                report: "accepted"
            })
        ));
        assert!(matches!(
            fixture.report(
                "request_1",
                HostReport::Rejected(HostError::new("locked", "no"))
            ),
            Err(ReportError::InvalidTransition { .. })
        ));
        assert_eq!(status(&handle), RequestStatus::Running);
    }

    #[test]
    fn malformed_reports_are_rejected_without_changing_the_request() {
        let fixture = Fixture::new(RequestLimits::default());
        let (handle, _) = fixture.publish();
        fixture.report("request_1", HostReport::Running).unwrap();
        let before = handle.slot.get();
        let recorded = fixture.sessions.history(&fixture.session_id, 1).unwrap();
        for invalid in [
            HostReport::Progress(Progress {
                fraction: None,
                message: None,
            }),
            HostReport::Progress(Progress {
                fraction: Some(1.5),
                message: None,
            }),
            HostReport::Progress(Progress {
                fraction: Some(f64::NAN),
                message: None,
            }),
            HostReport::Progress(Progress {
                fraction: None,
                message: Some("x".repeat(MAX_PROGRESS_BYTES)),
            }),
            HostReport::Failed(HostError::new(" ", "missing code")),
            HostReport::Rejected(HostError::new("locked", "x".repeat(MAX_HOST_TEXT_BYTES))),
            HostReport::Accepted {
                host_operation_id: Some(" ".into()),
            },
            HostReport::Indeterminate {
                message: "x".repeat(MAX_HOST_TEXT_BYTES + 1),
            },
        ] {
            assert!(matches!(
                fixture.report("request_1", invalid),
                Err(ReportError::InvalidReport(_))
            ));
        }
        assert_eq!(handle.slot.get(), before);
        assert_eq!(
            fixture
                .sessions
                .history(&fixture.session_id, 1)
                .unwrap()
                .events
                .len(),
            recorded.events.len()
        );
    }

    #[test]
    fn oversized_output_fails_the_request_instead_of_succeeding() {
        let fixture = Fixture::new(RequestLimits {
            max_output_bytes: 16,
            ..RequestLimits::default()
        });
        let (handle, _) = fixture.publish();
        let error = fixture
            .report(
                "request_1",
                HostReport::Completed {
                    output: json!({"painted": "a value that is far too long"}),
                },
            )
            .unwrap_err();
        assert!(matches!(error, ReportError::InvalidOutput(_)));
        let record = handle.settled();
        assert_eq!(record.status, RequestStatus::Failed);
        assert_eq!(record.error.unwrap().code, "protocol_error");
        assert_eq!(record.output, None);
    }

    #[test]
    fn host_rejection_is_a_host_decision() {
        let fixture = Fixture::new(RequestLimits::default());
        let (handle, _) = fixture.publish();
        fixture
            .report(
                "request_1",
                HostReport::Rejected(HostError::new("not_found", "object was deleted")),
            )
            .unwrap();
        let record = handle.settled();
        assert_eq!(record.status, RequestStatus::Rejected);
        assert_eq!(record.error.unwrap().code, "not_found");
    }

    #[test]
    fn cancellation_is_cooperative_until_the_host_confirms() {
        let fixture = Fixture::new(RequestLimits::default());
        let (handle, request) = fixture.publish();
        let key = fixture.key("request_1");
        fixture
            .broker
            .cancel(&key, CancelReason::TurnCancelled)
            .unwrap();
        assert!(request.cancellation.is_cancelled());
        assert_eq!(status(&handle), RequestStatus::CancelRequested);
        assert!(matches!(
            fixture.broker.queue().try_recv(),
            Some(HostEvent::CancelRequested {
                key: cancelled,
                reason: CancelReason::TurnCancelled,
            }) if cancelled == key
        ));
        fixture
            .broker
            .cancel(&key, CancelReason::TurnCancelled)
            .unwrap();
        assert!(fixture.broker.queue().is_empty());
        fixture.report("request_1", HostReport::Cancelled).unwrap();
        assert_eq!(handle.settled().status, RequestStatus::Cancelled);
    }

    #[test]
    fn deadlines_time_out_and_late_outcomes_are_marked_late() {
        let clock = Arc::new(crate::time::ManualClock::new());
        let sessions = SessionJournal::new(clock.clone());
        let session_id = sessions.create("test", "offline").unwrap();
        let fixture = Fixture {
            broker: Broker::with_clock(
                EventHub::with_clock(RuntimeState::default(), clock.clone()),
                RequestLimits::default(),
                sessions.clone(),
                clock.clone(),
            ),
            sessions,
            session_id,
        };
        let handle = fixture
            .broker
            .publish(fixture.publication(json!({"color": "red"}), Duration::from_secs(30)))
            .unwrap();
        let Some(HostEvent::Request(request)) = fixture.broker.queue().try_recv() else {
            panic!("request");
        };
        clock.advance(Duration::from_secs(30));
        let record = handle.settled();
        assert_eq!(record.status, RequestStatus::TimedOut);
        assert_eq!(record.cancel_reason, Some(CancelReason::DeadlineExceeded));
        assert!(request.cancellation.is_cancelled());
        assert!(matches!(
            fixture.broker.queue().try_recv(),
            Some(HostEvent::CancelRequested {
                reason: CancelReason::DeadlineExceeded,
                ..
            })
        ));
        fixture.report("request_1", HostReport::Running).unwrap();
        assert_eq!(status(&handle), RequestStatus::TimedOut);
        fixture
            .report(
                "request_1",
                HostReport::Completed {
                    output: json!({"painted": true}),
                },
            )
            .unwrap();
        let record = handle.slot.get();
        assert_eq!(record.status, RequestStatus::Completed);
        assert!(record.late);
    }

    #[test]
    fn queue_capacity_and_shutdown_are_enforced() {
        let fixture = Fixture::new(RequestLimits {
            queue_capacity: 1,
            ..RequestLimits::default()
        });
        let publication = || fixture.publication(json!({"color": "red"}), Duration::from_secs(60));
        let _first = fixture.broker.publish(publication()).unwrap();
        assert!(matches!(
            fixture.broker.publish(publication()),
            Err(PublishError::QueueFull)
        ));
        let queue = fixture.broker.queue();
        assert!(queue.recv().is_some());
        fixture.broker.close().unwrap();
        assert!(matches!(
            queue.recv(),
            Some(HostEvent::CancelRequested {
                reason: CancelReason::Shutdown,
                ..
            })
        ));
        assert!(queue.recv().is_none());
        assert_eq!(
            queue.recv_timeout(Duration::from_millis(10)).unwrap_err(),
            RecvTimeoutError::Closed
        );
        assert!(matches!(
            fixture.broker.publish(publication()),
            Err(PublishError::Closed)
        ));
    }

    #[test]
    fn a_request_refused_before_publication_leaves_no_trace() {
        let fixture = Fixture::new(RequestLimits::default());
        let recorded = || {
            fixture
                .sessions
                .history(&fixture.session_id, 1)
                .unwrap()
                .events
                .len()
        };
        let before = recorded();
        let cancelled = fixture.publication(json!({"color": "red"}), Duration::from_secs(60));
        cancelled.turn_cancellation.cancel();
        assert!(matches!(
            fixture.broker.publish(cancelled),
            Err(PublishError::Cancelled)
        ));
        assert!(matches!(
            fixture
                .broker
                .publish(fixture.publication(json!({"color": "red"}), Duration::ZERO)),
            Err(PublishError::TimedOut)
        ));
        assert_eq!(recorded(), before);
        assert!(fixture.broker.queue().is_empty());
        assert!(
            fixture
                .broker
                .pending(&fixture.session_id)
                .unwrap()
                .is_empty()
        );
        fixture.publish();
    }

    #[test]
    fn settled_records_are_bounded_per_session() {
        let fixture = Fixture::new(RequestLimits {
            recent_per_session: 1,
            ..RequestLimits::default()
        });
        let (_old, _) = fixture.publish();
        let (_outstanding, _) = fixture.publish();
        let (_new, _) = fixture.publish();
        for id in ["request_1", "request_3"] {
            fixture.report(id, HostReport::Cancelled).unwrap();
        }
        let (_, state) = fixture.broker.events().read_state().unwrap();
        let ids: Vec<_> = state
            .requests
            .keys()
            .map(|key| key.request_id.clone())
            .collect();
        assert_eq!(ids, ["request_2", "request_3"]);
        assert!(matches!(
            fixture.report("request_1", HostReport::Running),
            Err(ReportError::UnknownRequest)
        ));
        assert_eq!(
            fixture.broker.pending(&fixture.session_id).unwrap().len(),
            1
        );
    }

    #[test]
    fn wake_callbacks_run_without_locks_held() {
        let fixture = Fixture::new(RequestLimits::default());
        let reentrant = fixture.broker.clone();
        fixture.broker.queue().set_wake(Some(Arc::new(move || {
            while let Some(event) = reentrant.queue().try_recv() {
                if let HostEvent::Request(request) = event {
                    reentrant
                        .report(&request.key(), HostReport::Running)
                        .unwrap();
                }
            }
        })));
        let handle = fixture
            .broker
            .publish(fixture.publication(json!({"color": "red"}), Duration::from_secs(60)))
            .unwrap();
        assert_eq!(status(&handle), RequestStatus::Running);
    }

    #[test]
    fn responder_applies_reports_directly() {
        let fixture = Fixture::new(RequestLimits::default());
        let (handle, request) = fixture.publish();
        let responder = request.responder();
        assert_eq!(responder.key(), &fixture.key("request_1"));
        responder.running().unwrap();
        assert_eq!(status(&handle), RequestStatus::Running);
        drop(fixture.broker);
        assert!(matches!(
            responder.report(HostReport::Cancelled),
            Err(ReportError::Closed)
        ));
    }
}
