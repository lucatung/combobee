//! The host-facing [`Runtime`]: capability registration, the request protocol, agent sessions, and
//! inspection.
//!
//! A runtime owns the capability catalogue, the host event queue, the sessions' histories, and the
//! agent threads that all sessions share. Dropping a runtime signals cancellation without waiting,
//! so it is safe on a UI thread; [`Runtime::shutdown`] waits for turns to finish.

use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::task::{Poll, Waker};
use std::thread::JoinHandle;

use crate::agent::{AgentEngine, Conversation, SessionConfig, TurnHandle, TurnRequest};
use crate::broker::{
    Broker, CancelReason, HostReport, ReportError, RequestKey, RequestLimits, RequestRecord,
    request_ordinal,
};
use crate::capability::{CapabilityDescriptor, Catalogue, CatalogueSnapshot, SharedCatalogue};
use crate::context::{ProjectionState, SessionProjection};
use crate::event::{
    EventError, EventHub, RetainedHistory, RetentionSpec, Scope, Snapshot, SnapshotState,
    Subscription, SubscriptionSpec, Topic,
};
use crate::model::ProviderStatus;
use crate::queue::HostEventQueue;
use crate::session::{SessionError, SessionEvent, SessionHistory, SessionJournal, SessionManifest};
use crate::time::{Clock, SystemClock};

/// The settings a [`Runtime`] keeps for its whole lifetime.
#[derive(Clone, Debug)]
pub struct RuntimeConfig {
    pub request_limits: RequestLimits,
    /// Threads that run agent turns, shared by all sessions. Must be at least 1.
    ///
    /// With 1, every turn runs on a single agent thread. With more, turns are spread across a pool
    /// of that many workers, so CPU-bound work between awaits (building context, validating
    /// schemas, decoding streamed responses) in one session does not delay the others. The
    /// default is the number of available cores. Ignored when a [`Spawner`] is injected with
    /// [`RuntimeBuilder::with_spawner`].
    pub worker_threads: usize,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            request_limits: RequestLimits::default(),
            worker_threads: std::thread::available_parallelism().map_or(1, |cores| cores.get()),
        }
    }
}

/// Runs the futures that carry agent turns, so a host that already owns an async runtime can run
/// them there instead of letting the runtime start threads of its own.
///
/// Inject an implementation with [`RuntimeBuilder::with_spawner`]. Each task must be polled to
/// completion on that runtime. Shut the [`Runtime`] down before the host drops the runtime that
/// runs its tasks, because a task dropped while turns are still running is not supported.
pub trait Spawner: Send + Sync {
    /// Starts `task` on the host's runtime.
    fn spawn(&self, task: Pin<Box<dyn Future<Output = ()> + Send>>);
}

/// Builder for injecting a custom [`Clock`] or [`Spawner`] while keeping [`Runtime`] a concrete
/// handle.
pub struct RuntimeBuilder {
    config: RuntimeConfig,
    clock: Option<Arc<dyn Clock>>,
    spawner: Option<Arc<dyn Spawner>>,
}

impl RuntimeBuilder {
    /// Starts a builder with the given configuration and the system clock.
    pub fn new(config: RuntimeConfig) -> Self {
        Self {
            config,
            clock: None,
            spawner: None,
        }
    }

    /// Uses `clock` for timestamps, deadlines, and timeouts instead of the system clock, so
    /// tests can control time.
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = Some(clock);
        self
    }

    /// Runs agent turns with `spawner` on the host's runtime instead of starting threads of
    /// [`Runtime`]'s own. [`RuntimeConfig::worker_threads`] is then ignored. See [`Spawner`].
    pub fn with_spawner(mut self, spawner: Arc<dyn Spawner>) -> Self {
        self.spawner = Some(spawner);
        self
    }

    /// Validates the configuration, starts the agent threads unless a spawner is injected, and
    /// returns the runtime.
    ///
    /// Fails with [`RuntimeError::InvalidConfig`] if any request limit is zero, or if the worker
    /// thread count is zero and no spawner is injected.
    pub fn build(self) -> Result<Runtime, RuntimeError> {
        let limits = &self.config.request_limits;
        if limits.max_input_bytes == 0
            || limits.max_output_bytes == 0
            || limits.queue_capacity == 0
            || limits.recent_per_session == 0
        {
            return Err(RuntimeError::InvalidConfig(
                "request limits must be positive".into(),
            ));
        }
        if self.spawner.is_none() && self.config.worker_threads == 0 {
            return Err(RuntimeError::InvalidConfig(
                "worker_threads must be positive".into(),
            ));
        }
        let clock = self
            .clock
            .unwrap_or_else(|| Arc::new(SystemClock::new()) as Arc<dyn Clock>);
        let executor = Arc::new(match self.spawner {
            Some(spawner) => Executor::with_spawner(spawner),
            None => Executor::start(self.config.worker_threads),
        });
        let events = EventHub::with_clock(RuntimeState::default(), clock.clone());
        let capabilities = SharedCatalogue::default();
        let journal = SessionJournal::new(clock.clone());
        let broker = Broker::with_clock(
            events.clone(),
            self.config.request_limits,
            journal.clone(),
            clock.clone(),
        );
        let agents = AgentEngine::new(
            events.clone(),
            broker.clone(),
            capabilities.clone(),
            journal.clone(),
            clock,
            executor.clone(),
        );
        Ok(Runtime {
            events,
            capabilities,
            broker,
            agents,
            journal,
            executor,
        })
    }
}

/// Why a [`Runtime`] operation failed.
#[derive(Debug)]
pub enum RuntimeError {
    /// A session ID was invalid.
    InvalidSession,
    /// The runtime configuration was rejected.
    InvalidConfig(String),
    /// The inspection state could not be read or updated.
    Inspection(EventError),
    /// The runtime is shutting down or has shut down and accepts no new work.
    Closed,
    /// The session history refused the operation, for example because the session is unknown or
    /// its history could not be extended.
    Session(SessionError),
    /// A failure inside the agent, such as an invalid session configuration, an unknown or closed
    /// session, a turn limit, a provider error, or an internal fault. The text is for people.
    Agent(String),
}

impl fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSession => write!(f, "session ID must not be empty"),
            Self::InvalidConfig(message) => write!(f, "invalid configuration: {message}"),
            Self::Inspection(error) => write!(f, "inspection: {error}"),
            Self::Closed => write!(f, "runtime is shutting down"),
            Self::Session(error) => write!(f, "{error}"),
            Self::Agent(message) => write!(f, "agent: {message}"),
        }
    }
}

impl std::error::Error for RuntimeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Session(error) => Some(error),
            _ => None,
        }
    }
}

impl From<SessionError> for RuntimeError {
    fn from(error: SessionError) -> Self {
        Self::Session(error)
    }
}

/// The host-facing entry point: owns the capability catalogue, the host queue, the open sessions,
/// and the agent's internal executor threads.
///
/// All methods are synchronous and take `&self`, so a runtime can be shared between threads.
/// Methods that can block say so; the rest return after short in-memory work.
pub struct Runtime {
    events: EventHub<RuntimeState>,
    capabilities: SharedCatalogue,
    broker: Broker,
    agents: AgentEngine,
    journal: SessionJournal,
    executor: Arc<Executor>,
}

impl Runtime {
    /// Creates a runtime with the system clock and starts its agent threads.
    ///
    /// Fails with [`RuntimeError::InvalidConfig`] if a request limit or the worker thread count is
    /// zero.
    pub fn new(config: RuntimeConfig) -> Result<Self, RuntimeError> {
        RuntimeBuilder::new(config).build()
    }

    /// Starts a [`RuntimeBuilder`], for example to inject a clock.
    pub fn builder(config: RuntimeConfig) -> RuntimeBuilder {
        RuntimeBuilder::new(config)
    }

    /// Replaces the exposed capabilities and returns the new catalogue version, which increases
    /// by one on every call. Turns already running keep the catalogue they started with; turns
    /// started afterwards use the new one. Never blocks.
    pub fn set_capabilities(&self, catalogue: Catalogue) -> u64 {
        self.capabilities.replace(catalogue)
    }

    /// The current catalogue together with its version.
    pub fn capabilities(&self) -> CatalogueSnapshot {
        self.capabilities.snapshot()
    }

    /// Returns the queue on which the host receives requests and cancellation signals. Every call
    /// returns a handle to the same queue, and the handle does not keep the runtime alive: after
    /// the runtime is dropped or shut down, it delivers the events that were already queued and
    /// then `None`.
    ///
    /// The queue is shared by all sessions of the runtime, and its request capacity
    /// ([`RequestLimits::queue_capacity`]) is shared too. Each event names its session, so a host
    /// with several sessions dispatches on [`RequestKey::session_id`].
    pub fn host_event_queue(&self) -> HostEventQueue {
        self.broker.queue()
    }

    /// Applies a lifecycle change for a request the host has received.
    ///
    /// The change is recorded before the call returns, and registered inspection wake callbacks
    /// may run on the calling thread. It never waits for a turn or a model call, but can block
    /// briefly on broker and history locks, so do not call it while holding a lock a wake
    /// callback also needs.
    ///
    /// Fails, leaving the request unchanged, for any reason [`ReportError`] lists. A completion
    /// whose output exceeds the size limit also marks the request failed and returns
    /// [`ReportError::InvalidOutput`].
    pub fn report(&self, key: &RequestKey, report: HostReport) -> Result<(), ReportError> {
        self.broker.report(key, report)
    }

    /// Returns an [`Inspector`] for point-in-time queries and event subscriptions on this runtime.
    pub fn inspector(&self) -> Inspector {
        Inspector {
            events: self.events.clone(),
            capabilities: self.capabilities.clone(),
            journal: self.journal.clone(),
        }
    }

    /// Creates an independent in-memory session and returns its generated ID.
    ///
    /// A runtime hosts any number of sessions. Each has its own provider, limits, history, and
    /// turns, and none can see another's. Fails with [`RuntimeError::Agent`] if the configuration
    /// is invalid (blank model, zero limits or timeouts, or a catalogue whose tool names
    /// collide), and [`RuntimeError::Closed`] after shutdown.
    pub fn create_session(&self, config: SessionConfig) -> Result<String, RuntimeError> {
        self.agents.open_session(config)
    }

    /// Starts a turn on the agent executor and returns its handle without waiting for the model.
    /// Turns of the same or different sessions run concurrently.
    ///
    /// The turn uses the catalogue current at this call. Fails with [`RuntimeError::Agent`] if the
    /// message is blank, the catalogue's tool names collide, the session is unknown or closed, or
    /// `max_concurrent_turns` turns are already running (the turn is refused, not queued); and
    /// with [`RuntimeError::Closed`] after shutdown.
    pub fn start_turn(&self, request: TurnRequest) -> Result<TurnHandle, RuntimeError> {
        self.agents.start(request)
    }

    /// Asks the session's provider whether its backend is ready.
    ///
    /// Blocks the calling thread for as long as the provider's check takes, which can include
    /// network I/O, so avoid it on a UI thread. Returns `None` if the provider has no readiness
    /// check. Fails with [`RuntimeError::Agent`] if the session is unknown or closed or the check
    /// fails, and with [`RuntimeError::Closed`] after shutdown.
    pub fn check_provider(&self, session_id: &str) -> Result<Option<ProviderStatus>, RuntimeError> {
        self.agents.check_provider(session_id)
    }

    /// Stops agent work, asks the host to cancel outstanding requests, and discards the session.
    ///
    /// Blocks until the session's running turns have finished, which can take up to
    /// `cancellation_grace` if the host has not confirmed cancelling a request. History and
    /// request records are then dropped. Other sessions are not affected. Fails with
    /// [`RuntimeError::Agent`] if the session is unknown or already closed.
    pub fn close_session(&self, session_id: &str) -> Result<(), RuntimeError> {
        // Both steps run even if the first fails, so the host is still asked to cancel; the
        // errors are only reported afterwards.
        let closed = self.agents.close_session(session_id);
        let cancelled = self
            .broker
            .cancel_session(session_id, CancelReason::SessionClosed);
        closed?;
        cancelled.map_err(|error| RuntimeError::Agent(error.to_string()))?;
        self.journal.retire(session_id)?;
        self.broker
            .forget_session(session_id)
            .map_err(|error| RuntimeError::Agent(error.to_string()))?;
        self.agents.remove_session(session_id)
    }

    /// Cancels the session's running turns and asks the host to cancel its outstanding requests.
    ///
    /// Does not wait for either, and the session stays open for new turns. Fails with
    /// [`RuntimeError::InvalidSession`] if the ID is blank; an unknown ID cancels nothing.
    pub fn cancel_session(&self, session_id: &str) -> Result<(), RuntimeError> {
        if session_id.trim().is_empty() {
            return Err(RuntimeError::InvalidSession);
        }
        self.agents.cancel_session(session_id)?;
        self.broker
            .cancel_session(session_id, CancelReason::TurnCancelled)
            .map_err(|error| RuntimeError::Agent(error.to_string()))
    }

    /// Stops admission, signals the active turns and outstanding requests, and waits for the turns
    /// to finish. The in-memory history is still available for inspection.
    ///
    /// Blocks until the agent threads have exited, so do not call it from a UI thread; dropping the
    /// runtime is the non-blocking alternative. Afterwards `start_turn` and `create_session`
    /// fail with [`RuntimeError::Closed`].
    pub fn shutdown(&self) -> Result<(), RuntimeError> {
        // Closing the broker first makes Shutdown the reason the host sees; turns cancelled
        // afterwards find their requests already signalled.
        let cancelled = self.broker.close();
        self.agents.cancel_all();
        let finished = self.agents.shutdown();
        // The agent thread is released even when waiting or signalling failed.
        self.executor.close();
        self.executor.join();
        finished?;
        cancelled.map_err(|error| RuntimeError::Agent(error.to_string()))
    }
}

/// Dropping signals cancellation and lets the agent threads exit on their own once the turns have
/// unwound. It never waits, so it is safe on a UI thread; call [`Runtime::shutdown`] to wait.
/// Afterwards, a [`Responder`](crate::broker::Responder) fails with [`ReportError::Closed`].
impl Drop for Runtime {
    fn drop(&mut self) {
        let _ = self.broker.close();
        self.agents.cancel_all();
        self.broker.close_reports();
        self.executor.close();
    }
}

/// The runtime state that inspection snapshots are built from. The event hub holds it behind an
/// `Arc` and copies it on write, so a snapshot in progress keeps a consistent version while
/// publishers carry on.
#[derive(Clone, Default)]
pub struct RuntimeState {
    pub(crate) requests: BTreeMap<RequestKey, RequestRecord>,
    /// Settled request IDs per session, oldest first, for bounded retention. Request IDs are only
    /// unique within a session.
    pub(crate) settled: BTreeMap<String, VecDeque<String>>,
    /// Each conversation sits behind its own `Arc`, so copying the state for a snapshot is
    /// shallow and a write only copies the one conversation that changed.
    pub(crate) conversations: BTreeMap<String, Arc<Conversation>>,
}

/// The requests and conversations visible within one [`Scope`].
#[derive(Clone, Debug)]
pub struct RuntimeSnapshot {
    /// Requests in publication order.
    pub requests: Vec<RequestRecord>,
    /// Empty for a request scope, which covers no conversation.
    pub conversations: Vec<Conversation>,
}

/// One coherent inspection of canonical session history, including replayed memory and requests.
#[derive(Debug)]
pub struct SessionInspection {
    pub history: SessionHistory,
    pub projection: SessionProjection,
    pub requests: Vec<RequestRecord>,
}

impl SnapshotState for RuntimeState {
    type Snapshot = RuntimeSnapshot;

    fn snapshot(&self, scope: &Scope) -> Self::Snapshot {
        // The hub calls this on a retained version of the state, outside its lock, so the
        // filtering and cloning below do not hold up publishers.
        let mut requests: Vec<_> = self
            .requests
            .values()
            .filter(|request| match scope {
                Scope::Runtime => true,
                Scope::Session(id) => request.session_id == *id,
                Scope::Request {
                    session,
                    request: id,
                } => request.session_id == *session && request.request_id == *id,
            })
            .cloned()
            .collect();
        // The map is keyed by request ID text, which sorts `request_10` before `request_2`.
        requests.sort_by_key(|request| request_ordinal(&request.request_id));
        let conversations = self
            .conversations
            .values()
            .filter(|conversation| match scope {
                Scope::Runtime => true,
                Scope::Session(id) => &conversation.session_id == id,
                Scope::Request { .. } => false,
            })
            .map(|conversation| Conversation::clone(conversation))
            .collect();
        RuntimeSnapshot {
            requests,
            conversations,
        }
    }
}

/// Why an [`Inspector`] lookup failed.
#[derive(Debug)]
pub enum QueryError {
    /// No such session or request, including one that was closed or dropped from retention.
    NotFound,
    /// The inspection state could not be read.
    Inspection(EventError),
}

impl fmt::Display for QueryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound => write!(f, "not found"),
            Self::Inspection(error) => write!(f, "inspection: {error}"),
        }
    }
}

impl std::error::Error for QueryError {}

/// Read access to a runtime's session, requests, and conversation, plus live event
/// subscriptions. Obtained from [`Runtime::inspector`](Runtime::inspector).
///
/// Queries are synchronous point-in-time reads: they return what has been recorded so far and
/// never wait for turns or the host.
pub struct Inspector {
    events: EventHub<RuntimeState>,
    capabilities: SharedCatalogue,
    journal: SessionJournal,
}

impl Inspector {
    /// Returns the session's manifest. Fails with [`SessionError::NotFound`] if the ID is unknown
    /// or the session was closed.
    pub fn session(&self, session_id: &str) -> Result<SessionManifest, SessionError> {
        self.journal.manifest(session_id)
    }

    /// Returns in-memory events starting at the given sequence (inclusive). Sequences start at 1,
    /// so 0 or 1 returns the whole history, and a sequence past the end returns no events.
    pub fn session_history(
        &self,
        session_id: &str,
        from_sequence: u64,
    ) -> Result<SessionHistory, SessionError> {
        self.journal.history(session_id, from_sequence)
    }

    /// Rebuilds memory and all request records from the same in-memory history snapshot.
    ///
    /// Capability context policies come from the current catalogue, so a capability that is no
    /// longer registered is projected with the `Detailed` context policy. Fails with
    /// [`SessionError::NotFound`] for an unknown or closed session, or
    /// [`SessionError::InvalidHistory`] if the history cannot be replayed.
    pub fn inspect_session(&self, session_id: &str) -> Result<SessionInspection, SessionError> {
        // One shared read feeds both the projection and the request replay, so they agree.
        let events = self.journal.shared_history(session_id, 1)?;
        let policies = self
            .capabilities
            .snapshot()
            .catalogue
            .descriptors()
            .map(|descriptor| (descriptor.id.clone(), descriptor.context_policy))
            .collect();
        let mut state = ProjectionState::new(session_id);
        for event in &events {
            state.apply(event, &policies)?;
        }
        let (projection, requests) = state.into_parts();
        Ok(SessionInspection {
            history: SessionHistory {
                events: events
                    .iter()
                    .map(|event| SessionEvent::clone(event))
                    .collect(),
            },
            projection,
            requests,
        })
    }

    /// Returns the current catalogue's descriptors in ascending ID order.
    pub fn capabilities(&self) -> Vec<CapabilityDescriptor> {
        self.capabilities
            .snapshot()
            .catalogue
            .descriptors()
            .cloned()
            .collect()
    }

    /// Returns the session's conversation (turns, messages, and action cards) as of a point in
    /// the event sequence. Fails with [`QueryError::NotFound`] for an unknown or closed session.
    pub fn conversation(&self, session_id: &str) -> Result<Snapshot<Conversation>, QueryError> {
        let (as_of_seq, state) = self.events.read_state().map_err(QueryError::Inspection)?;
        let value = state
            .conversations
            .get(session_id)
            .map(|conversation| Conversation::clone(conversation))
            .ok_or(QueryError::NotFound)?;
        Ok(Snapshot { as_of_seq, value })
    }

    /// Returns the request records and conversations within `scope`, consistent with each other
    /// and tagged with the event sequence they reflect.
    pub fn snapshot(&self, scope: &Scope) -> Result<Snapshot<RuntimeSnapshot>, EventError> {
        self.events.snapshot(scope)
    }

    /// Returns request records in publication order, for one session or (with `None`) the whole
    /// runtime. Settled records beyond `RequestLimits::recent_per_session` have been dropped;
    /// outstanding ones are always present.
    pub fn requests(
        &self,
        session_id: Option<&str>,
    ) -> Result<Snapshot<Vec<RequestRecord>>, EventError> {
        let scope = session_id.map_or(Scope::Runtime, |id| Scope::Session(id.into()));
        let snapshot = self.events.snapshot(&scope)?;
        Ok(Snapshot {
            as_of_seq: snapshot.as_of_seq,
            value: snapshot.value.requests,
        })
    }

    /// Returns one request record. Fails with [`QueryError::NotFound`] if the request is unknown,
    /// its session was closed, or it was dropped from retention.
    pub fn request(&self, key: &RequestKey) -> Result<Snapshot<RequestRecord>, QueryError> {
        let (as_of_seq, state) = self.events.read_state().map_err(QueryError::Inspection)?;
        let value = state
            .requests
            .get(key)
            .cloned()
            .ok_or(QueryError::NotFound)?;
        Ok(Snapshot { as_of_seq, value })
    }

    /// Starts a live subscription and returns it with a snapshot taken at the same instant.
    ///
    /// The subscription's queue begins at the event after the snapshot's `as_of_seq`, so applying
    /// the snapshot and then the deliveries misses and repeats nothing. Fails with
    /// [`EventError::InvalidSubscription`] if the spec has no topics, a zero queue limit, or a
    /// zero or overflowing progress interval.
    pub fn subscribe(
        &self,
        spec: SubscriptionSpec,
    ) -> Result<(Subscription<RuntimeState>, Snapshot<RuntimeSnapshot>), EventError> {
        self.events.subscribe(spec)
    }

    /// Starts retaining a topic's events so [`history`](Self::history) can return them, even
    /// with no subscriber. Only events published after this call are kept, bounded by the spec.
    /// Fails with [`EventError::InvalidRetention`] for a zero limit and
    /// [`EventError::AlreadyRetained`] if the topic is already retained.
    pub fn configure_retention(&self, spec: RetentionSpec) -> Result<(), EventError> {
        self.events.configure_retention(spec)
    }

    /// Stops retaining a topic and discards what was kept. Does nothing if it was not retained.
    pub fn disable_retention(&self, topic: Topic) -> Result<(), EventError> {
        self.events.disable_retention(topic)
    }

    /// Returns the events retained for a topic. Fails with [`EventError::NotRetained`] if
    /// retention was never configured for it.
    pub fn history(&self, topic: Topic) -> Result<RetainedHistory, EventError> {
        self.events.history(topic)
    }
}

#[derive(Debug)]
pub(crate) struct Closed;

struct TrackerState {
    count: usize,
    closed: bool,
    /// Wakers of an async waiter, woken once the tracker finishes.
    waiters: Vec<Waker>,
}

/// Counts running tasks and refuses new ones once closed. Admission and closing share one lock,
/// so a task is either counted before the executor looks or rejected, never silently dropped.
/// The tracker is finished once it is closed and no task is counted.
struct TaskTracker {
    state: Mutex<TrackerState>,
    idle: Condvar,
}

impl TaskTracker {
    fn new() -> Self {
        Self {
            state: Mutex::new(TrackerState {
                count: 0,
                closed: false,
                waiters: Vec::new(),
            }),
            idle: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, TrackerState> {
        // The state is updated in whole steps, so it stays usable after a panic elsewhere.
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn enter(self: &Arc<Self>) -> Result<TaskGuard, Closed> {
        let mut state = self.lock();
        if state.closed {
            return Err(Closed);
        }
        state.count += 1;
        Ok(TaskGuard {
            tracker: Arc::clone(self),
        })
    }

    fn close(&self) {
        let mut state = self.lock();
        state.closed = true;
        self.settle(&mut state);
    }

    fn exit(&self) {
        let mut state = self.lock();
        state.count = state.count.saturating_sub(1);
        self.settle(&mut state);
    }

    /// Wakes every waiter if the tracker has just finished.
    fn settle(&self, state: &mut TrackerState) {
        if state.closed && state.count == 0 {
            for waker in state.waiters.drain(..) {
                waker.wake();
            }
            self.idle.notify_all();
        }
    }

    /// Blocks the calling thread until the tracker is closed and no task is counted.
    fn wait_finished(&self) {
        let mut state = self.lock();
        while !(state.closed && state.count == 0) {
            state = self
                .idle
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Completes once the tracker is closed and no task is counted.
    async fn finished(&self) {
        std::future::poll_fn(|cx| {
            let mut state = self.lock();
            if state.closed && state.count == 0 {
                Poll::Ready(())
            } else {
                state.waiters.push(cx.waker().clone());
                Poll::Pending
            }
        })
        .await;
    }
}

struct TaskGuard {
    tracker: Arc<TaskTracker>,
}

impl Drop for TaskGuard {
    fn drop(&mut self) {
        self.tracker.exit();
    }
}

/// Runs tasks on a tokio runtime, either the one the crate starts or the host's.
struct TokioSpawner(tokio::runtime::Handle);

impl Spawner for TokioSpawner {
    fn spawn(&self, task: Pin<Box<dyn Future<Output = ()> + Send>>) {
        drop(self.0.spawn(task));
    }
}

/// Runs every agent turn, from every session, as a task on a tokio runtime unless the host injects
/// a [`Spawner`]. Nothing in the public API exposes the runtime or its types.
pub(crate) struct Executor {
    spawner: Arc<dyn Spawner>,
    thread: Mutex<Option<JoinHandle<()>>>,
    tasks: Arc<TaskTracker>,
}

impl Executor {
    pub(crate) fn start(worker_threads: usize) -> Self {
        let runtime = if worker_threads == 1 {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
        } else {
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(worker_threads)
                .thread_name("combobee-worker")
                .enable_all()
                .build()
        }
        .expect("failed to build the agent executor");
        let spawner: Arc<dyn Spawner> = Arc::new(TokioSpawner(runtime.handle().clone()));
        let tasks = Arc::new(TaskTracker::new());
        let driven = Arc::clone(&tasks);
        let thread = std::thread::Builder::new()
            .name("combobee-agent".into())
            .spawn(move || {
                // Drive the runtime until `close()` is called and all in-flight tasks finish. A
                // current-thread runtime only makes progress while this thread drives it.
                runtime.block_on(driven.finished());
            })
            .expect("failed to spawn the agent thread");
        Self {
            spawner,
            thread: Mutex::new(Some(thread)),
            tasks,
        }
    }

    /// Runs tasks on the host's runtime through `spawner`, without starting any thread.
    pub(crate) fn with_spawner(spawner: Arc<dyn Spawner>) -> Self {
        Self {
            spawner,
            thread: Mutex::new(None),
            tasks: Arc::new(TaskTracker::new()),
        }
    }

    /// Runs `future` as a task, or reports that the executor is closed and the future was not
    /// started.
    pub(crate) fn spawn<F>(&self, future: F) -> Result<(), Closed>
    where
        F: Future + Send + 'static,
    {
        let guard = self.tasks.enter()?;
        // Moving the guard into the task makes the count drop however the task ends, including
        // when it is cancelled or panics, and also when the spawner drops it unpolled.
        self.spawner.spawn(Box::pin(async move {
            let _guard = guard;
            future.await;
        }));
        Ok(())
    }

    /// Shuts the executor down and lets the agent thread exit once its running tasks finish.
    ///
    /// Returns immediately. Tasks that are already running are not cancelled; they run to
    /// completion, while any task spawned afterwards is rejected. Calling it again has no effect.
    /// Use [`Executor::join`] to wait for the tasks to finish.
    pub(crate) fn close(&self) {
        self.tasks.close();
    }

    /// Blocks until the executor is closed and every running task has completed, then waits for
    /// the agent thread to exit, if the executor started one.
    ///
    /// [`Executor::close`] must be called first, or this call waits forever. Only the first call
    /// joins the thread, because it consumes the thread handle; later calls return once the tasks
    /// have finished.
    pub(crate) fn join(&self) {
        self.tasks.wait_finished();
        if let Some(thread) = self
            .thread
            .lock()
            .expect("agent thread lock poisoned")
            .take()
        {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;
    use std::time::Duration;

    use super::*;

    #[test]
    fn spawn_runs_tasks_and_rejects_them_once_closed() {
        let executor = Executor::start(1);
        let (done_tx, done_rx) = mpsc::channel();
        executor
            .spawn(async move { done_tx.send(()).unwrap() })
            .unwrap();
        done_rx.recv_timeout(Duration::from_secs(2)).unwrap();

        executor.close();
        assert!(executor.spawn(async {}).is_err());
        executor.join();
    }

    #[test]
    fn a_worker_pool_runs_tasks_in_parallel() {
        let executor = Executor::start(2);
        // Each task waits for the other, so both only finish if they run at the same time.
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let (done_tx, done_rx) = mpsc::channel();
        for _ in 0..2 {
            let barrier = barrier.clone();
            let done_tx = done_tx.clone();
            executor
                .spawn(async move {
                    barrier.wait();
                    done_tx.send(()).unwrap();
                })
                .unwrap();
        }
        for _ in 0..2 {
            done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        }
        executor.close();
        executor.join();
    }

    #[test]
    fn an_injected_spawner_runs_tasks_and_rejects_them_once_closed() {
        let host = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let executor = Executor::with_spawner(Arc::new(TokioSpawner(host.handle().clone())));
        let (done_tx, done_rx) = mpsc::channel();
        executor
            .spawn(async move { done_tx.send(()).unwrap() })
            .unwrap();
        done_rx.recv_timeout(Duration::from_secs(2)).unwrap();

        executor.close();
        assert!(executor.spawn(async {}).is_err());
        executor.join();
    }

    #[test]
    fn join_waits_for_an_injected_task_that_is_still_running() {
        let host = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let executor = Executor::with_spawner(Arc::new(TokioSpawner(host.handle().clone())));
        let (release_tx, release_rx) = tokio::sync::oneshot::channel::<()>();
        let (done_tx, done_rx) = mpsc::channel();
        executor
            .spawn(async move {
                release_rx.await.ok();
                done_tx.send(()).unwrap();
            })
            .unwrap();
        executor.close();
        let joiner = std::thread::spawn(move || {
            executor.join();
        });
        // The task is still running on the host runtime, so the join must not have returned.
        std::thread::sleep(Duration::from_millis(30));
        assert!(!joiner.is_finished());
        release_tx.send(()).unwrap();
        joiner.join().unwrap();
        done_rx
            .try_recv()
            .expect("the task completed before join returned");
        drop(host);
    }

    #[test]
    fn close_lets_an_admitted_task_finish_before_the_thread_exits() {
        let executor = Executor::start(1);
        let (release_tx, release_rx) = tokio::sync::oneshot::channel::<()>();
        let (done_tx, done_rx) = mpsc::channel();
        executor
            .spawn(async move {
                release_rx.await.ok();
                done_tx.send(()).unwrap();
            })
            .unwrap();
        executor.close();
        assert!(done_rx.recv_timeout(Duration::from_millis(30)).is_err());
        release_tx.send(()).unwrap();
        executor.join();
        done_rx.try_recv().expect("the task completed before exit");
    }
}
