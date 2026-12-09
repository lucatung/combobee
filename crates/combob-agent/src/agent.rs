//! Turns: one user message, repeated model calls, and one host request per complete tool call.
//!
//! ComboBee never runs host operations. A turn validates proposals, publishes requests, and waits
//! for the host's report before telling the model what happened.
//!
//! Every turn of every session runs on the runtime's shared worker pool, and its work between
//! awaits must stay short because it occupies a worker. Multi-step work is not transactional: a
//! later failure does not undo an earlier successful request. Only native tool calls become
//! requests; JSON in assistant text is ordinary text.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::future::Future;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{Value as Json, json};

use crate::broker::{
    Broker, CancelReason, Publication, PublishError, RequestHandle, RequestRecord, RequestStatus,
};
use crate::cancellation::{Cancellation, WaitCancelled};
use crate::capability::{Catalogue, ContextPolicy, SharedCatalogue};
use crate::compaction;
use crate::context::{
    CONTEXT_SCHEMA_VERSION, ContextManifest, ContextSnapshot, OperationAggregate, ProjectionState,
    SessionProjection, event_ranges, request_summary,
};
use crate::event::{BatchEvent, EventData, EventHub, EventScope, PendingNotifications, Topic};
use crate::model::{
    GenerationSettings, Message, ModelError, ModelErrorClass, ModelEvent, ModelProvider,
    ModelRequest, ModelResponse, ReasoningReplay, ToolCall, ToolDefinition, Usage,
};
use crate::queue::{HostEvent, HostEventQueue};
use crate::runtime::{Executor, RuntimeError, RuntimeState};
use crate::session::{EventDraft, SessionError, SessionEvent, SessionEventType, SessionJournal};
use crate::time::{Clock, Sleep};
use crate::wake::WakerSet;

/// Bounds that keep one turn, and the turns of one session, finite.
///
/// Counters are per turn. Exceeding a count or context limit ends the turn with
/// [`TurnStatus::BudgetExceeded`]. A session is rejected if any required duration is zero (except
/// `cancellation_grace`), `max_concurrent_turns` or `max_model_calls` or `max_context_tokens` is
/// zero, `compaction_threshold_percent` is outside `1..=100`, or a duration overflows the clock.
#[derive(Clone, Debug)]
pub struct AgentLimits {
    /// How many turns a session may run at the same time.
    pub max_concurrent_turns: usize,
    /// Model calls per turn, including repair calls.
    pub max_model_calls: usize,
    /// Consecutive repair attempts before failing with `budget`. Zero is valid and makes the first
    /// failure fatal. Resets after a successful action or clean model progress.
    pub max_repairs: usize,
    /// Deadline for a single model call, capped by any remaining turn deadline.
    pub request_timeout: Duration,
    /// Optional deadline for the whole turn, measured from when the turn is admitted. `None`
    /// imposes no overall wall-clock cutoff; per-request and host-request timeouts still apply.
    pub turn_timeout: Option<Duration>,
    /// How long ComboBee waits for the host to settle one capability request.
    pub host_request_timeout: Duration,
    /// How long a cancelled turn waits for the host to confirm cancellation of its request.
    pub cancellation_grace: Duration,
    /// Context window budget in tokens, covering messages, tool definitions, and reserved output
    /// headroom.
    pub max_context_tokens: usize,
    /// Output token headroom reserved from `max_context_tokens` when sizing input context. Capped
    /// internally to half of `max_context_tokens` for small budgets.
    pub reserved_output_tokens: usize,
    /// Percentage (`1..=100`) of the effective input budget at which rolling compaction triggers.
    pub compaction_threshold_percent: u8,
    /// Maximum automatic retries for retryable provider errors (rate limits, network errors,
    /// server errors) before failing the turn. Zero disables automatic retries.
    pub max_provider_retries: usize,
}

impl AgentLimits {
    /// Effective input token budget after reserving output headroom.
    pub fn effective_input_tokens(&self) -> usize {
        let reserve = self.reserved_output_tokens.min(self.max_context_tokens / 2);
        self.max_context_tokens.saturating_sub(reserve).max(1)
    }
}

impl Default for AgentLimits {
    fn default() -> Self {
        Self {
            max_concurrent_turns: 512,
            max_model_calls: 64,
            max_repairs: 5,
            request_timeout: Duration::from_secs(120),
            turn_timeout: None,
            host_request_timeout: Duration::from_secs(120),
            cancellation_grace: Duration::from_secs(5),
            max_context_tokens: 128_000,
            reserved_output_tokens: 8_192,
            compaction_threshold_percent: 75,
            max_provider_retries: 2,
        }
    }
}

/// Everything a session needs to talk to a model: the provider, model, prompts, and limits.
///
/// The configuration is validated when the session is created and is fixed for its lifetime.
pub struct SessionConfig {
    pub provider: Arc<dyn ModelProvider>,
    /// Model name passed to the provider. Must not be blank.
    pub model: String,
    /// Instructions describing the host application, placed at the start of the system message.
    pub host_instructions: String,
    /// Additional instructions for this session, placed after `host_instructions`.
    pub session_instructions: String,
    pub generation: GenerationSettings,
    pub limits: AgentLimits,
}

/// One user message to run as a turn in an existing session.
pub struct TurnRequest {
    pub session_id: String,
    /// The user's message. Must not be blank.
    pub text: String,
    /// Cancelling this token cancels the turn. The turn uses a child token, so cancelling the
    /// turn through its [`TurnHandle`] leaves this one untouched.
    pub cancellation: Cancellation,
}

/// How a turn ended, or `Running` while it has not.
///
/// The status follows from the [`AgentError`] code that stopped the turn: `cancelled`,
/// `turn_timeout`, and the budget codes map to their own variants and every other error is
/// `Failed`. A per-call `request_timeout` is therefore `Failed`, not `TimedOut`.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, Eq, PartialEq)]
pub enum TurnStatus {
    Running,
    Succeeded,
    Failed,
    Cancelled,
    /// The turn deadline passed.
    TimedOut,
    /// An action, model call, repair, context, or response limit was reached.
    BudgetExceeded,
}

/// What a running turn is currently doing, for progress displays.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum TurnState {
    /// Preparing context or waiting for the model's first output.
    Thinking,
    /// Receiving text or reasoning deltas from the model.
    Streaming,
    /// A proposal was published and the turn waits for the host's outcome.
    AwaitingHost,
    /// A malformed response or failed action was fed back to the model for another attempt.
    Repairing,
    Finished,
}

/// The transcript's view of one tool call the model proposed.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ActionCard {
    pub action_id: String,
    /// Tool name as the model saw it, such as `viewer__set_color`.
    pub name: String,
    /// The call's arguments, or `{"omitted": true, "serialized_bytes": n}` when they are too
    /// large to keep in the transcript.
    pub arguments_summary: Json,
    /// `proposed`, then the request status once a request exists, ending in the host's final
    /// status. Actions without a request end as `succeeded`, `failed`, or `cancelled`.
    pub state: String,
    /// Set only for capability actions, once their request has been published.
    pub request_id: Option<String>,
    /// Present once the action has settled.
    pub result: Option<Json>,
}

/// One message in a turn's transcript.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TranscriptMessage {
    pub message_id: String,
    /// `user` or `assistant`.
    pub role: String,
    pub text: String,
    /// Model reasoning text; always empty for user messages and for replayed history.
    pub reasoning: String,
    /// Tool calls proposed in this message; only assistant messages have any.
    pub actions: Vec<ActionCard>,
    /// `false` while an assistant message is streaming or if it was cut short by a failure.
    pub completed: bool,
}

/// The inspection record of one turn: its messages, counters, and result.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TurnRecord {
    pub turn_id: String,
    pub status: TurnStatus,
    pub state: TurnState,
    /// The user message first, then one assistant message per model call.
    pub messages: Vec<TranscriptMessage>,
    pub model_calls: usize,
    pub actions: usize,
    pub repairs: usize,
    /// Token usage summed over the turn's model calls.
    pub usage: Usage,
    pub error: Option<AgentError>,
}

/// A session's inspectable transcript, kept in sync with live events and rebuilt from history.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Conversation {
    pub session_id: String,
    pub closed: bool,
    /// Set once old turns were dropped from `turns` to stay within the context limits.
    pub truncated: bool,
    /// Retained turns, oldest first.
    pub turns: VecDeque<TurnRecord>,
    /// Serialized size of each entry in `turns`, kept by `record_turn` so that pruning does not
    /// serialize every retained turn on each change. Replayed conversations leave it empty and are
    /// never pruned.
    #[serde(skip)]
    turn_bytes: VecDeque<usize>,
}

impl Conversation {
    fn new(session_id: &str) -> Self {
        Self {
            session_id: session_id.into(),
            closed: false,
            truncated: false,
            turns: VecDeque::new(),
            turn_bytes: VecDeque::new(),
        }
    }

    /// Replaces the turn with the same ID, or appends it, then drops the oldest turns until the
    /// transcript fits the context limits. The newest turn is always kept.
    fn record_turn(&mut self, record: TurnRecord, limits: &AgentLimits) {
        let bytes = json!(record).to_string().len();
        match self
            .turns
            .iter()
            .position(|turn| turn.turn_id == record.turn_id)
        {
            Some(index) => {
                self.turns[index] = record;
                self.turn_bytes[index] = bytes;
            }
            None => {
                self.turns.push_back(record);
                self.turn_bytes.push_back(bytes);
            }
        }
        let mut bytes: usize = self.turn_bytes.iter().sum();
        while self.turns.len() > 1 && bytes.div_ceil(4) > limits.max_context_tokens {
            if self.turns.pop_front().is_none() {
                break;
            }
            bytes -= self.turn_bytes.pop_front().unwrap_or_default();
            self.truncated = true;
        }
    }
}

/// A structured error that ended a turn or an action.
///
/// `code` is a stable snake_case identifier meant for programmatic checks (for example
/// `cancelled`, `turn_timeout`, `request_timeout`, `budget`, `invalid_response`,
/// `host_timeout`, `session_history`); `message` is for people.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AgentError {
    pub code: String,
    pub message: String,
    /// Extra structured context, such as the serialized model error for provider failures.
    pub details: Option<Json>,
}

impl AgentError {
    fn new(code: &str, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            details: None,
        }
    }
}

impl fmt::Display for AgentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for AgentError {}

/// The final result of a turn, returned by [`TurnHandle`].
#[derive(Clone, Debug)]
pub struct TurnOutcome {
    pub turn_id: String,
    pub status: TurnStatus,
    /// The model's final reply. Empty unless the turn succeeded.
    pub text: String,
    /// Why the turn did not succeed; `None` on success.
    pub error: Option<AgentError>,
    pub model_calls: usize,
    pub actions: usize,
    pub repairs: usize,
    pub usage: Usage,
}

/// What the model sees of an outcome. Anything but completion carries an error for repair feedback.
fn request_result(record: &RequestRecord) -> Json {
    let mut result = json!({
        "request_id": record.request_id,
        "capability_id": record.capability_id,
        "status": record.status,
    });
    if let Some(id) = &record.host_operation_id {
        result["host_operation_id"] = json!(id);
    }
    match record.status {
        RequestStatus::Completed => result["output"] = json!(record.output),
        RequestStatus::TimedOut => {
            result["error"] = json!({
                "code": "timed_out",
                "message": "the host did not settle the request before its deadline; its effect is unknown"
            });
        }
        RequestStatus::Cancelled => {
            result["error"] =
                json!({"code": "cancelled", "message": "the host cancelled the request"});
        }
        _ => {
            // Rejected, failed, and indeterminate requests usually carry the host's error; fall
            // back to the bare status so the model always gets an error for a non-completed one.
            result["error"] = json!(record.error.clone().unwrap_or_else(|| {
                crate::broker::HostError::new(
                    record.status.as_str(),
                    "the request did not complete",
                )
            }));
        }
    }
    result
}

/// Keeps arguments of at most 4 KiB serialized; larger ones are replaced by their size so
/// transcripts and events stay small.
fn bounded_summary(value: &Json) -> Json {
    let bytes = value.to_string().len();
    if bytes <= 4096 {
        value.clone()
    } else {
        json!({"omitted": true, "serialized_bytes": bytes})
    }
}

/// The native tools offered to the model for one capability catalogue, plus the mapping back
/// from tool names to capability IDs.
///
/// The mapping is kept rather than reversed by string replacement: a capability ID may itself
/// contain `__`, so a valid tool name does not always identify exactly one capability.
pub struct ToolCatalogue {
    /// One definition per capability followed by the built-in discovery tools.
    pub definitions: Vec<ToolDefinition>,
    capabilities: BTreeMap<String, String>,
}

impl ToolCatalogue {
    /// Builds the tool set for `catalogue`.
    ///
    /// Fails if two capabilities map to the same tool name or one collides with a built-in tool
    /// name (`list_pending_requests`, `describe_capability`).
    pub fn new(catalogue: &Catalogue) -> Result<Self, RuntimeError> {
        let mut capabilities = BTreeMap::new();
        let mut definitions = vec![];
        for descriptor in catalogue.descriptors() {
            let name = descriptor.id.replace('.', "__");
            if capabilities
                .insert(name.clone(), descriptor.id.clone())
                .is_some()
            {
                return Err(RuntimeError::Agent(format!("ambiguous tool name: {name}")));
            }
            definitions.push(ToolDefinition {
                name,
                description: descriptor.description.clone(),
                parameters: descriptor.input_schema.clone(),
            });
        }
        for (name, description, properties, required) in [
            (
                "list_pending_requests",
                "List this session's requests that the host has not settled yet.",
                json!({}),
                json!([]),
            ),
            (
                "describe_capability",
                "Read a capability's full descriptor, including its input schema.",
                json!({"capability_id": {"type": "string"}}),
                json!(["capability_id"]),
            ),
        ] {
            if capabilities.contains_key(name) {
                return Err(RuntimeError::Agent(format!("reserved tool name: {name}")));
            }
            definitions.push(ToolDefinition {
                name: name.into(), description: description.into(),
                parameters: json!({"type": "object", "additionalProperties": false, "properties": properties, "required": required}),
            });
        }
        Ok(Self {
            definitions,
            capabilities,
        })
    }

    /// Returns the capability a tool name stands for, or `None` for built-in and unknown tools.
    pub fn capability_id(&self, tool_name: &str) -> Option<&str> {
        self.capabilities.get(tool_name).map(String::as_str)
    }
}

// Turn completion slot and the handle hosts use to follow and cancel a running turn.

struct TurnSlotState {
    outcome: Option<Result<Arc<TurnOutcome>, String>>,
    waiters: BTreeMap<u64, Box<dyn Fn() + Send>>,
}

/// Write-once completion cell shared by the turn task and every handle waiting on it.
///
/// The outcome error is kept as a string so each waiter can build its own `RuntimeError`.
struct TurnSlot {
    /// Lock-free mirror of `state.outcome.is_some()` for cheap polling.
    finished: AtomicBool,
    state: Mutex<TurnSlotState>,
    condvar: Condvar,
    /// Tasks waiting in [`TurnHandle::poll_outcome`].
    wakers: WakerSet,
    clock: Arc<dyn Clock>,
    next_waiter: AtomicU64,
}

struct SettleGuard {
    slot: Option<Weak<TurnSlot>>,
    id: u64,
}

impl Drop for SettleGuard {
    fn drop(&mut self) {
        if let Some(slot) = self.slot.take().and_then(|weak| weak.upgrade())
            && let Ok(mut state) = slot.state.lock()
        {
            state.waiters.remove(&self.id);
        }
    }
}

impl TurnSlot {
    fn new(clock: Arc<dyn Clock>) -> Arc<Self> {
        Arc::new(Self {
            finished: AtomicBool::new(false),
            state: Mutex::new(TurnSlotState {
                outcome: None,
                waiters: BTreeMap::new(),
            }),
            condvar: Condvar::new(),
            wakers: WakerSet::default(),
            clock,
            next_waiter: AtomicU64::new(1),
        })
    }

    fn set(&self, result: Result<Arc<TurnOutcome>, String>) {
        // Callbacks run after the state lock is released: they take the host queue's lock, and
        // holding both would impose a lock order on every caller of `on_settle`.
        let callbacks = {
            let Ok(mut state) = self.state.lock() else {
                return;
            };
            if state.outcome.is_some() {
                return;
            }
            state.outcome = Some(result);
            self.finished.store(true, Ordering::Release);
            let callbacks: Vec<_> = std::mem::take(&mut state.waiters).into_values().collect();
            self.condvar.notify_all();
            callbacks
        };
        self.wakers.wake_all();
        for callback in callbacks {
            callback();
        }
    }

    fn poll_outcome(&self, cx: &mut Context<'_>) -> Poll<Result<Arc<TurnOutcome>, RuntimeError>> {
        let Ok(state) = self.state.lock() else {
            return Poll::Ready(Err(RuntimeError::Agent(
                "turn outcome lock poisoned".into(),
            )));
        };
        if let Some(result) = state.outcome.clone() {
            return Poll::Ready(result.map_err(RuntimeError::Agent));
        }
        // Register under the state lock: `set` stores the outcome under the same lock, so a
        // settlement cannot slip between the check and the registration.
        self.wakers.register(cx.waker());
        Poll::Pending
    }

    fn try_get(&self) -> Option<Result<Arc<TurnOutcome>, RuntimeError>> {
        if !self.finished.load(Ordering::Acquire) {
            return None;
        }
        self.state
            .lock()
            .ok()?
            .outcome
            .clone()
            .map(|res| res.map_err(RuntimeError::Agent))
    }

    fn wait(&self) -> Result<Arc<TurnOutcome>, RuntimeError> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| RuntimeError::Agent("turn outcome lock poisoned".into()))?;
        loop {
            if let Some(result) = state.outcome.clone() {
                return result.map_err(RuntimeError::Agent);
            }
            state = self
                .condvar
                .wait(state)
                .map_err(|_| RuntimeError::Agent("turn outcome lock poisoned".into()))?;
        }
    }

    fn wait_timeout(
        self: &Arc<Self>,
        timeout: Duration,
    ) -> Result<Option<Arc<TurnOutcome>>, RuntimeError> {
        let Some(deadline) = self.clock.now().checked_add(timeout) else {
            return self.wait().map(Some);
        };
        let mut scheduled = false;
        let mut state = self
            .state
            .lock()
            .map_err(|_| RuntimeError::Agent("turn outcome lock poisoned".into()))?;
        loop {
            if let Some(result) = state.outcome.clone() {
                return result.map(Some).map_err(RuntimeError::Agent);
            }
            if self.clock.now() >= deadline {
                return Ok(None);
            }
            if !scheduled {
                scheduled = true;
                let weak = Arc::downgrade(self);
                // Taking the lock before notifying means the wake-up cannot land between the
                // deadline check above and the wait below and be lost.
                self.clock.schedule(
                    deadline,
                    Box::new(move || {
                        if let Some(slot) = weak.upgrade()
                            && let Ok(_guard) = slot.state.lock()
                        {
                            slot.condvar.notify_all();
                        }
                    }),
                );
            }
            state = self
                .condvar
                .wait(state)
                .map_err(|_| RuntimeError::Agent("turn outcome lock poisoned".into()))?;
        }
    }

    /// Runs `callback` once the turn settles, or immediately if it already has. Dropping the guard
    /// unregisters a callback that has not fired yet.
    fn on_settle(self: &Arc<Self>, callback: impl Fn() + Send + 'static) -> SettleGuard {
        let immediate = {
            let Ok(mut state) = self.state.lock() else {
                // A poisoned lock would never be notified, so wake the waiter right away.
                callback();
                return SettleGuard { slot: None, id: 0 };
            };
            if state.outcome.is_some() {
                true
            } else {
                let id = self.next_waiter.fetch_add(1, Ordering::Relaxed);
                state.waiters.insert(id, Box::new(callback));
                return SettleGuard {
                    slot: Some(Arc::downgrade(self)),
                    id,
                };
            }
        };
        if immediate {
            callback();
        }
        SettleGuard { slot: None, id: 0 }
    }
}

/// One step observed while driving a turn and its host queue on a single thread.
#[derive(Debug)]
pub enum TurnStep {
    /// The next event from the host queue; it has been removed from the queue.
    Host(HostEvent),
    /// The turn ended. An error means the turn task itself failed (for example a panic or an
    /// unrecordable result) rather than finishing with a [`TurnStatus`].
    Finished(Result<Arc<TurnOutcome>, RuntimeError>),
}

/// The host's handle to one running turn, used to wait for, poll, and cancel it.
///
/// Dropping the handle cancels the turn. Keep it alive until the turn is done if the turn should
/// keep running.
pub struct TurnHandle {
    pub turn_id: String,
    cancellation: Cancellation,
    slot: Arc<TurnSlot>,
}

impl TurnHandle {
    fn new(turn_id: String, cancellation: Cancellation, slot: Arc<TurnSlot>) -> Self {
        Self {
            turn_id,
            cancellation,
            slot,
        }
    }

    /// Requests cancellation and returns without waiting. The turn ends asynchronously, so use
    /// [`outcome`](Self::outcome) to observe the result. Calling it again has no effect.
    pub fn cancel(&self) {
        self.cancellation.cancel();
    }

    /// Whether the turn has settled. Does not block.
    pub fn is_finished(&self) -> bool {
        self.slot.finished.load(Ordering::Acquire)
    }

    /// Non-blocking poll for UI or main-loop hosts.
    pub fn try_outcome(&self) -> Option<Result<Arc<TurnOutcome>, RuntimeError>> {
        self.slot.try_get()
    }

    /// Polls for the turn outcome without blocking.
    ///
    /// Returns `Poll::Pending` while the turn is running; the waker is notified when it settles.
    pub fn poll_outcome(
        &self,
        cx: &mut Context<'_>,
    ) -> Poll<Result<Arc<TurnOutcome>, RuntimeError>> {
        self.slot.poll_outcome(cx)
    }

    /// Waits asynchronously until the turn finishes.
    pub async fn wait(&self) -> Result<Arc<TurnOutcome>, RuntimeError> {
        std::future::poll_fn(|cx| self.poll_outcome(cx)).await
    }

    /// Blocks until the turn finishes.
    pub fn outcome(&self) -> Result<Arc<TurnOutcome>, RuntimeError> {
        self.slot.wait()
    }

    /// Blocks up to `timeout`; returns `Ok(None)` if the turn is still running.
    pub fn outcome_timeout(
        &self,
        timeout: Duration,
    ) -> Result<Option<Arc<TurnOutcome>>, RuntimeError> {
        self.slot.wait_timeout(timeout)
    }

    /// Waits for either the next host queue event or this turn finishing.
    ///
    /// Blocks the calling thread and removes the returned event from `queue`, which is normally
    /// [`Runtime::host_event_queue`](crate::runtime::Runtime::host_event_queue).
    /// Queued events take priority over a finished turn. A queue serves every session it receives
    /// requests for, so an event may belong to another session's turn.
    pub fn next_step(&self, queue: &HostEventQueue) -> TurnStep {
        let notify_queue = queue.clone();
        // The queue only wakes for its own events, so the turn bumps its epoch when it settles.
        // Reading the epoch together with the poll means a settle that happens before the wait
        // starts is still noticed.
        let _guard = self.slot.on_settle(move || notify_queue.bump_epoch());
        loop {
            let (event, seen_epoch) = queue.poll_or_epoch();
            if let Some(event) = event {
                return TurnStep::Host(event);
            }
            if let Some(outcome) = self.try_outcome() {
                return TurnStep::Finished(outcome);
            }
            let _ = queue.wait_epoch(seen_epoch, None);
        }
    }

    /// Waits up to `timeout` for either the next host queue event or this turn finishing.
    ///
    /// Returns `None` if neither happened in time. See [`next_step`](Self::next_step).
    pub fn next_step_timeout(&self, queue: &HostEventQueue, timeout: Duration) -> Option<TurnStep> {
        let Some(deadline) = Instant::now().checked_add(timeout) else {
            return Some(self.next_step(queue));
        };
        let notify_queue = queue.clone();
        let _guard = self.slot.on_settle(move || notify_queue.bump_epoch());
        loop {
            let (event, seen_epoch) = queue.poll_or_epoch();
            if let Some(event) = event {
                return Some(TurnStep::Host(event));
            }
            if let Some(outcome) = self.try_outcome() {
                return Some(TurnStep::Finished(outcome));
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return None;
            }
            if !queue.wait_epoch(seen_epoch, Some(remaining)) {
                // Re-check once: an event or the outcome may have arrived as the deadline hit.
                if let Some(event) = queue.try_recv() {
                    return Some(TurnStep::Host(event));
                }
                return self.try_outcome().map(TurnStep::Finished);
            }
        }
    }
}

impl Drop for TurnHandle {
    fn drop(&mut self) {
        self.cancellation.cancel();
    }
}

struct ActiveTurn {
    cancellation: Cancellation,
    outcome: Arc<TurnSlot>,
}

/// Adaptive session-level context budget state: calibrates bytes-per-token from real provider
/// usage and remembers any reduced working cap after a provider context-length error.
struct ContextBudgetState {
    /// Moving average of serialized UTF-8 bytes per token, scaled by 100 (default 400 = 4.00).
    bytes_per_token_x100: AtomicU64,
    /// Dynamic upper bound on effective input tokens; lowered if the provider rejects a request
    /// for exceeding its context length.
    effective_input_cap: AtomicUsize,
}

impl Default for ContextBudgetState {
    fn default() -> Self {
        Self {
            bytes_per_token_x100: AtomicU64::new(400),
            effective_input_cap: AtomicUsize::new(usize::MAX),
        }
    }
}

impl ContextBudgetState {
    fn effective_input_tokens(&self, limits: &AgentLimits) -> usize {
        limits
            .effective_input_tokens()
            .min(self.effective_input_cap.load(Ordering::Relaxed))
            .max(1)
    }

    fn estimate_tokens(&self, total_bytes: usize) -> usize {
        let ratio = (self.bytes_per_token_x100.load(Ordering::Relaxed) as usize).max(1);
        total_bytes.saturating_mul(100).div_ceil(ratio)
    }

    fn record_usage(&self, input_bytes: usize, actual_input_tokens: u64) {
        if input_bytes == 0 || actual_input_tokens == 0 {
            return;
        }
        let observed =
            ((input_bytes as u64).saturating_mul(100) / actual_input_tokens).clamp(150, 600);
        let prev = self.bytes_per_token_x100.load(Ordering::Relaxed);
        let next = (prev.saturating_mul(3).saturating_add(observed)) / 4;
        self.bytes_per_token_x100
            .store(next.clamp(150, 600), Ordering::Relaxed);
    }

    fn shrink_cap(&self, failed_estimated_tokens: usize) {
        let reduced = (failed_estimated_tokens.saturating_mul(3) / 4).max(512);
        self.effective_input_cap
            .fetch_min(reduced, Ordering::Relaxed);
    }
}

struct Session {
    config: Arc<SessionConfig>,
    /// Turns currently running, keyed by turn ID.
    active: BTreeMap<String, ActiveTurn>,
    closed: bool,
    /// Whether a checkpoint is being written. At most one runs per session.
    compacting: bool,
    /// The session's projection, brought up to date before each model call.
    projection: Arc<Mutex<ProjectionState>>,
    /// Session-wide token estimator and dynamic context cap.
    budget: Arc<ContextBudgetState>,
}

/// Runs sessions and their turns: admission, scheduling on the internal executor, and shutdown.
#[derive(Clone)]
pub(crate) struct AgentEngine {
    events: EventHub<RuntimeState>,
    broker: Broker,
    capabilities: SharedCatalogue,
    journal: SessionJournal,
    clock: Arc<dyn Clock>,
    executor: Arc<Executor>,
    /// The open sessions. This lock guards admission and each session's set of active turns; do
    /// not hold it across notifications or while waiting on a turn.
    sessions: Arc<Mutex<BTreeMap<String, Session>>>,
    /// Set by `cancel_all` at shutdown; once set, no new session or turn is admitted.
    closed: Cancellation,
}

impl AgentEngine {
    pub fn new(
        events: EventHub<RuntimeState>,
        broker: Broker,
        capabilities: SharedCatalogue,
        journal: SessionJournal,
        clock: Arc<dyn Clock>,
        executor: Arc<Executor>,
    ) -> Self {
        Self {
            events,
            broker,
            capabilities,
            journal,
            clock,
            executor,
            sessions: Arc::default(),
            closed: Cancellation::new(),
        }
    }

    fn validate_config(
        &self,
        config: &SessionConfig,
        provider_id: &str,
    ) -> Result<(), RuntimeError> {
        let limits = &config.limits;
        let now = self.clock.now();
        if config.model.trim().is_empty()
            || provider_id.trim().is_empty()
            || limits.max_concurrent_turns == 0
            || limits.max_model_calls == 0
            || limits.request_timeout.is_zero()
            || limits
                .turn_timeout
                .is_some_and(|timeout| timeout.is_zero() || now.checked_add(timeout).is_none())
            || limits.host_request_timeout.is_zero()
            || limits.max_context_tokens == 0
            || limits.compaction_threshold_percent == 0
            || limits.compaction_threshold_percent > 100
            || now.checked_add(limits.request_timeout).is_none()
            || now.checked_add(limits.host_request_timeout).is_none()
            || now.checked_add(limits.cancellation_grace).is_none()
            || config
                .generation
                .temperature
                .is_some_and(|t| !t.is_finite() || t < 0.0)
            || config.generation.max_output_tokens == Some(0)
        {
            return Err(RuntimeError::Agent("invalid session configuration".into()));
        }
        ToolCatalogue::new(&self.capabilities.snapshot().catalogue)?;
        Ok(())
    }

    pub fn open_session(&self, config: SessionConfig) -> Result<String, RuntimeError> {
        let provider_id = config.provider.id();
        self.validate_config(&config, provider_id)?;
        let mut sessions = self
            .sessions
            .lock()
            .map_err(|_| RuntimeError::Agent("session lock poisoned".into()))?;
        if self.closed.is_cancelled() {
            return Err(RuntimeError::Closed);
        }
        let id = self.journal.create(provider_id, &config.model)?;
        let conversation = Arc::new(Conversation::new(&id));
        let summary = json!({"session_id": id});
        // State is updated now but subscribers are only notified after the session lock is
        // released, so waking them never runs foreign code under that lock.
        let notifications = self
            .events
            .update_batch_deferred(
                {
                    let id = id.clone();
                    move |state| {
                        state.conversations.insert(id, conversation);
                    }
                },
                vec![BatchEvent {
                    topic: Topic::Conversation,
                    scope: scope(&id),
                    build: Box::new(move || lifecycle("session.opened", summary)),
                }],
            )
            .map_err(RuntimeError::Inspection)?;
        sessions.insert(
            id.clone(),
            Session {
                config: Arc::new(config),
                active: BTreeMap::new(),
                closed: false,
                compacting: false,
                projection: Arc::new(Mutex::new(ProjectionState::new(&id))),
                budget: Arc::new(ContextBudgetState::default()),
            },
        );
        drop(sessions);
        notifications.notify();
        Ok(id)
    }

    pub fn start(&self, request: TurnRequest) -> Result<TurnHandle, RuntimeError> {
        if request.text.trim().is_empty() {
            return Err(RuntimeError::Agent("user message must not be empty".into()));
        }
        let catalogue_snapshot = self.capabilities.snapshot();
        let catalogue_version = catalogue_snapshot.version;
        let catalogue = catalogue_snapshot.catalogue;
        let tools = Arc::new(ToolCatalogue::new(&catalogue)?);
        let context_policies = catalogue
            .descriptors()
            .map(|descriptor| (descriptor.id.clone(), descriptor.context_policy))
            .collect();
        let mut sessions = self
            .sessions
            .lock()
            .map_err(|_| RuntimeError::Agent("session lock poisoned".into()))?;
        if self.closed.is_cancelled() {
            return Err(RuntimeError::Closed);
        }
        let state = sessions
            .get_mut(&request.session_id)
            .ok_or_else(|| RuntimeError::Agent("session not found".into()))?;
        if state.closed {
            return Err(RuntimeError::Agent("session is closed".into()));
        }
        if state.active.len() >= state.config.limits.max_concurrent_turns {
            return Err(RuntimeError::Agent(format!(
                "session already has {} active turns",
                state.config.limits.max_concurrent_turns
            )));
        }
        let turn_id = self
            .journal
            .allocate_turn_id(&request.session_id)
            .map_err(RuntimeError::Session)?;
        // A child token lets the caller's token cancel the turn without the handle's cancel
        // (or drop) cancelling the caller's token.
        let cancellation = request.cancellation.child();
        let slot = TurnSlot::new(self.clock.clone());
        let config = state.config.clone();
        let projection = state.projection.clone();
        let budget = state.budget.clone();
        // Registered before the task exists so cancel_session and close_session see the turn
        // from the moment it is admitted.
        state.active.insert(
            turn_id.clone(),
            ActiveTurn {
                cancellation: cancellation.clone(),
                outcome: slot.clone(),
            },
        );
        drop(sessions);
        let session_id = request.session_id.clone();
        let runner = TurnRunner {
            agents: self.clone(),
            record: TurnRecord {
                turn_id: turn_id.clone(),
                status: TurnStatus::Running,
                state: TurnState::Thinking,
                messages: vec![TranscriptMessage {
                    message_id: format!("{turn_id}_user"),
                    role: "user".into(),
                    text: request.text.clone(),
                    reasoning: String::new(),
                    actions: vec![],
                    completed: true,
                }],
                model_calls: 0,
                actions: 0,
                repairs: 0,
                usage: Usage::default(),
                error: None,
            },
            deadline: config
                .limits
                .turn_timeout
                .map(|timeout| self.clock.now() + timeout),
            cancellation: cancellation.clone(),
            config,
            catalogue,
            catalogue_version,
            context_policies,
            projection,
            budget,
            tools,
            request,
            messages: vec![],
            last_input_tokens: 0,
            last_input_bytes: 0,
            consecutive_repairs: 0,
        };
        let worker_slot = slot.clone();
        // The turn runs as a task on the internal executor; panics are caught per poll so one
        // broken turn cannot take a worker down.
        let spawned = self.executor.spawn(async move {
            let mut turn = Box::pin(runner.run());
            let mut guarded = std::future::poll_fn(move |cx| {
                catch_unwind(AssertUnwindSafe(|| turn.as_mut().poll(cx))).unwrap_or_else(|_| {
                    Poll::Ready(Err(RuntimeError::Agent("agent turn panicked".into())))
                })
            });
            let result = (&mut guarded).await;
            worker_slot.set(result.map(Arc::new).map_err(|error| error.to_string()));
        });
        if spawned.is_err() {
            // The executor shut down after admission, so the turn will never run.
            if let Ok(mut sessions) = self.sessions.lock()
                && let Some(session) = sessions.get_mut(&session_id)
            {
                session.active.remove(&turn_id);
            }
            return Err(RuntimeError::Closed);
        }
        Ok(TurnHandle::new(turn_id, cancellation, slot))
    }

    /// Writes a checkpoint for the session in the background, unless one is already being written.
    /// The turn that just ended and any turn still running are never covered.
    ///
    /// A checkpoint that cannot be recorded is dropped, and the next turn that finds compaction
    /// due tries again. A checkpoint is not recorded once the runtime is closing.
    fn start_compaction(
        &self,
        session_id: &str,
        newest_turn_id: &str,
        policies: &BTreeMap<String, ContextPolicy>,
    ) {
        let (config, projection) = {
            let Ok(mut sessions) = self.sessions.lock() else {
                return;
            };
            let Some(session) = sessions.get_mut(session_id) else {
                return;
            };
            if session.closed || session.compacting {
                return;
            }
            session.compacting = true;
            (session.config.clone(), session.projection.clone())
        };
        let plan = catch_up(&self.journal, session_id, &projection, policies)
            .ok()
            .and_then(|view| compaction::plan(&view, newest_turn_id, &config.limits));
        let Some(plan) = plan else {
            self.finish_compaction(session_id);
            return;
        };
        let engine = self.clone();
        let task_session_id = session_id.to_owned();
        let stop = self.closed.clone();
        let spawned = self.executor.spawn(async move {
            let checkpoint = compaction::summarize(
                config.provider.as_ref(),
                &config.model,
                plan,
                &config.limits,
                stop.child(),
            )
            .await;
            if !stop.is_cancelled()
                && let Ok(payload) = serde_json::to_value(&checkpoint)
            {
                let _ = engine.journal.append(
                    &task_session_id,
                    EventDraft::new(SessionEventType::ContextCompacted, payload),
                );
            }
            engine.finish_compaction(&task_session_id);
        });
        if spawned.is_err() {
            self.finish_compaction(session_id);
        }
    }

    fn finish_compaction(&self, session_id: &str) {
        if let Ok(mut sessions) = self.sessions.lock()
            && let Some(session) = sessions.get_mut(session_id)
        {
            session.compacting = false;
        }
    }

    pub fn cancel_session(&self, id: &str) -> Result<(), RuntimeError> {
        let cancellations = self
            .sessions
            .lock()
            .map_err(|_| RuntimeError::Agent("session lock poisoned".into()))?
            .get(id)
            .map(|session| {
                session
                    .active
                    .values()
                    .map(|active| active.cancellation.clone())
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        for cancellation in cancellations {
            cancellation.cancel();
        }
        Ok(())
    }

    pub fn remove_session(&self, id: &str) -> Result<(), RuntimeError> {
        self.sessions
            .lock()
            .map_err(|_| RuntimeError::Agent("session lock poisoned".into()))?
            .remove(id);
        self.events
            .update(
                Topic::Conversation,
                scope(id),
                |state| {
                    state.conversations.remove(id);
                },
                |_| lifecycle("session.removed", json!({"session_id": id})),
            )
            .map_err(RuntimeError::Inspection)
    }

    pub fn check_provider(
        &self,
        id: &str,
    ) -> Result<Option<crate::model::ProviderStatus>, RuntimeError> {
        let config = self
            .sessions
            .lock()
            .map_err(|_| RuntimeError::Agent("session lock poisoned".into()))?
            .get(id)
            .filter(|session| !session.closed)
            .ok_or_else(|| RuntimeError::Agent("session not found".into()))?
            .config
            .clone();
        if self.closed.is_cancelled() {
            return Err(RuntimeError::Closed);
        }
        // Enter the executor's Tokio context so bundled HTTP providers run on the same runtime
        // as turns and share their connection pool.
        let _guard = self.executor.enter();
        let result = guarded(|| config.provider.check(&config.model))
            .map_err(|error| RuntimeError::Agent(error.to_string()))?
            .map_err(|error| RuntimeError::Agent(error.to_string()))?;
        if let Some(status) = result {
            self.events
                .update(
                    Topic::Model,
                    scope(id),
                    |_| {},
                    |_| {
                        lifecycle(
                            "provider.status_changed",
                            json!({"provider": config.provider.id(), "status": status}),
                        )
                    },
                )
                .map_err(RuntimeError::Inspection)?;
        }
        Ok(result)
    }

    pub fn close_session(&self, id: &str) -> Result<(), RuntimeError> {
        let active = {
            let mut sessions = self
                .sessions
                .lock()
                .map_err(|_| RuntimeError::Agent("session lock poisoned".into()))?;
            let session = sessions
                .get_mut(id)
                .filter(|session| !session.closed)
                .ok_or_else(|| RuntimeError::Agent("session not found".into()))?;
            session.closed = true;
            session
                .active
                .values()
                .map(|active| (active.cancellation.clone(), active.outcome.clone()))
                .collect::<Vec<_>>()
        };
        // Waiting happens outside the session lock because each finishing turn takes it to
        // deregister itself.
        for (cancellation, slot) in active {
            cancellation.cancel();
            slot.wait()?;
        }
        self.events
            .update(
                Topic::Conversation,
                scope(id),
                |state| {
                    if let Some(conversation) = state.conversations.get_mut(id) {
                        Arc::make_mut(conversation).closed = true;
                    }
                },
                |_| lifecycle("session.closed", json!({"session_id": id})),
            )
            .map_err(RuntimeError::Inspection)
    }

    pub fn cancel_all(&self) {
        // Set before snapshotting active turns: `start` checks it under the session lock, so no
        // turn can be admitted after the snapshot below and escape cancellation.
        self.closed.cancel();
        let cancellations = self.sessions.lock().ok().map(|sessions| {
            sessions
                .values()
                .flat_map(|session| session.active.values())
                .map(|active| active.cancellation.clone())
                .collect::<Vec<_>>()
        });
        for cancellation in cancellations.unwrap_or_default() {
            cancellation.cancel();
        }
    }

    pub fn shutdown(&self) -> Result<(), RuntimeError> {
        self.cancel_all();
        let slots = self
            .sessions
            .lock()
            .map_err(|_| RuntimeError::Agent("session lock poisoned".into()))?
            .values()
            .flat_map(|session| session.active.values())
            .map(|active| active.outcome.clone())
            .collect::<Vec<_>>();
        for slot in slots {
            slot.wait()?;
        }
        Ok(())
    }
}

/// The state of one turn, owned by the task that drives it.
///
/// Two records are kept: the journal is the durable history, while `record` is the inspection
/// transcript that is republished to subscribers after each change.
struct TurnRunner {
    agents: AgentEngine,
    config: Arc<SessionConfig>,
    catalogue: Arc<Catalogue>,
    catalogue_version: u64,
    context_policies: BTreeMap<String, ContextPolicy>,
    projection: Arc<Mutex<ProjectionState>>,
    budget: Arc<ContextBudgetState>,
    tools: Arc<ToolCatalogue>,
    request: TurnRequest,
    record: TurnRecord,
    messages: Vec<Message>,
    deadline: Option<Instant>,
    cancellation: Cancellation,
    /// The estimated input of the latest model call, which decides whether compaction is due.
    last_input_tokens: usize,
    /// Serialized byte length of the latest model call's messages + tools, for usage calibration.
    last_input_bytes: usize,
    /// Consecutive repair attempts without intervening progress.
    consecutive_repairs: usize,
}

impl TurnRunner {
    async fn run(mut self) -> Result<TurnOutcome, RuntimeError> {
        // Contain provider panics without leaving a session permanently busy.
        let result = guarded_future(self.drive()).await;
        self.record.error = result.as_ref().err().cloned();
        self.record.status = match &result {
            Ok(_) => TurnStatus::Succeeded,
            Err(error) => match error.code.as_str() {
                "cancelled" => TurnStatus::Cancelled,
                "turn_timeout" => TurnStatus::TimedOut,
                "budget" | "context_budget" | "response_budget" => TurnStatus::BudgetExceeded,
                _ => TurnStatus::Failed,
            },
        };
        self.record.state = TurnState::Finished;
        // Journal first: if the completion cannot be recorded, the turn is reported as failed
        // instead of claiming a result that history will not show.
        let completion = self.record_event(
            SessionEventType::TurnCompleted,
            completion_payload(&self.record),
            None,
        );
        if let Err(error) = &completion {
            self.record.status = TurnStatus::Failed;
            self.record.error = Some(error.clone());
        }
        // Publishing the final state and releasing the turn's active slot happen under one hold of
        // the session lock, so anyone acting on `turn.finished` finds the turn no longer active.
        // Subscribers are only woken after the lock is gone.
        let published = {
            let mut sessions = self
                .agents
                .sessions
                .lock()
                .map_err(|_| RuntimeError::Agent("session lock poisoned".into()))?;
            let published = self.publish_deferred("turn.finished", json!({
                "turn_id": self.record.turn_id, "status": self.record.status, "error": self.record.error
            }));
            if let Some(session) = sessions.get_mut(&self.request.session_id) {
                session.active.remove(&self.record.turn_id);
            }
            published
        };
        published
            .map_err(|error| RuntimeError::Agent(error.to_string()))?
            .notify();
        if completion.is_ok() && compaction::is_due(self.last_input_tokens, &self.config.limits) {
            self.agents.start_compaction(
                &self.request.session_id,
                &self.record.turn_id,
                &self.context_policies,
            );
        }
        completion.map_err(|error| RuntimeError::Agent(error.to_string()))?;
        Ok(TurnOutcome {
            turn_id: self.record.turn_id,
            status: self.record.status,
            text: result.unwrap_or_default(),
            error: self.record.error,
            model_calls: self.record.model_calls,
            actions: self.record.actions,
            repairs: self.record.repairs,
            usage: self.record.usage,
        })
    }

    /// Cancellation is checked before the deadline so an explicit cancel is never reported as a
    /// timeout.
    fn check(&self) -> Result<(), AgentError> {
        if self.cancellation.is_cancelled() {
            return Err(AgentError::new("cancelled", "turn cancelled"));
        }
        if self
            .deadline
            .is_some_and(|deadline| self.agents.clock.now() >= deadline)
        {
            return Err(AgentError::new("turn_timeout", "turn deadline exceeded"));
        }
        Ok(())
    }

    fn publish(&self, name: &str, summary: Json) -> Result<(), AgentError> {
        self.publish_deferred(name, summary)?.notify();
        Ok(())
    }

    fn record_event(
        &self,
        event_type: SessionEventType,
        payload: Json,
        causation_id: Option<String>,
    ) -> Result<(), AgentError> {
        let draft = EventDraft::new(event_type, payload)
            .in_turn(&self.record.turn_id)
            .caused_by(causation_id);
        self.agents
            .journal
            .append(&self.request.session_id, draft)
            .map_err(journal_error)
    }

    /// Replaces this turn's record in the shared conversation and queues a lifecycle event.
    /// The caller must call `notify` on the result once it holds no locks.
    fn publish_deferred(
        &self,
        name: &str,
        summary: Json,
    ) -> Result<PendingNotifications, AgentError> {
        let record = self.record.clone();
        let session = &self.request.session_id;
        let name = name.to_owned();
        self.agents
            .events
            .update_batch_deferred(
                |state| {
                    if let Some(conversation) = state.conversations.get_mut(session) {
                        Arc::make_mut(conversation).record_turn(record, &self.config.limits);
                    }
                },
                vec![BatchEvent {
                    topic: Topic::Conversation,
                    scope: scope(session),
                    build: Box::new(move || lifecycle(&name, summary)),
                }],
            )
            .map_err(inspection)
    }

    fn state(&mut self, state: TurnState) -> Result<(), AgentError> {
        self.record.state = state;
        self.publish(
            "turn.state",
            json!({"turn_id": self.record.turn_id, "state": state}),
        )
    }

    /// Emits a diagnostic event only. It changes no conversation state and is not journaled.
    fn diagnostic(
        &self,
        topic: Topic,
        name: &str,
        build: impl FnOnce() -> (Json, Option<Json>),
    ) -> Result<(), AgentError> {
        self.agents
            .events
            .update(
                topic,
                scope(&self.request.session_id),
                |_| {},
                |_| {
                    let (summary, full) = build();
                    (
                        EventData::Lifecycle {
                            name: name.into(),
                            summary,
                        },
                        full,
                    )
                },
            )
            .map_err(inspection)
    }

    /// Spends one consecutive repair attempt on `error`, or fails the turn with `budget` when none
    /// are left. The caller is responsible for giving the model the feedback it needs to correct
    /// itself.
    fn repair(&mut self, error: AgentError) -> Result<(), AgentError> {
        if self.consecutive_repairs >= self.config.limits.max_repairs {
            return Err(AgentError::new(
                "budget",
                format!("repair limit reached: {error}"),
            ));
        }
        self.consecutive_repairs += 1;
        self.record.repairs += 1;
        self.state(TurnState::Repairing)?;
        self.diagnostic(Topic::Agent, "agent.repair", || {
            (
                json!({
                    "turn_id": self.record.turn_id, "attempt": self.record.repairs, "error": error
                }),
                None,
            )
        })
    }

    /// Journals whatever the model streamed before the call failed or was abandoned, marked
    /// incomplete, so history keeps text that users already saw.
    fn record_partial_assistant(&self, message_id: &str) -> Result<(), AgentError> {
        let message = self
            .record
            .messages
            .last()
            .expect("assistant message exists");
        if !message.text.is_empty() {
            self.record_event(
                SessionEventType::AssistantMessage,
                json!({
                    "message_id": message_id,
                    "content": message.text,
                    "tool_calls": [],
                    "completed": false
                }),
                None,
            )?;
        }
        Ok(())
    }

    fn current_action(&mut self) -> &mut ActionCard {
        self.record
            .messages
            .last_mut()
            .expect("assistant message exists")
            .actions
            .last_mut()
            .expect("action exists")
    }

    fn update_action(&mut self, status: &str, result: Option<Json>) -> Result<(), AgentError> {
        let card = self.current_action();
        card.state = status.into();
        card.result = result;
        let summary = json!(card);
        self.publish("action.updated", summary)
    }

    /// A capability action's outcome is already in its request events, so only actions without a
    /// request record their result.
    fn finish_action(&mut self, status: &str, result: Json) -> Result<(), AgentError> {
        let card = self.current_action();
        if card.request_id.is_none() {
            let action_id = card.action_id.clone();
            self.record_event(
                SessionEventType::ActionCompleted,
                json!({"action_id": action_id, "state": status, "result": result}),
                Some(action_id),
            )?;
        }
        self.update_action(status, Some(result))
    }
}

impl TurnRunner {
    async fn drive(&mut self) -> Result<String, AgentError> {
        self.record_event(SessionEventType::TurnStarted, json!({}), None)?;
        // The user's message must survive a crash before the model sees it.
        self.record_event(
            SessionEventType::UserMessage,
            json!({
                "message_id": self.record.messages[0].message_id,
                "content": self.request.text
            }),
            None,
        )?;
        self.publish("turn.started", json!({"turn_id": self.record.turn_id}))?;
        self.publish(
            "message.user",
            json!({
                "message_id": self.record.messages[0].message_id, "text": self.request.text
            }),
        )?;
        self.messages.push(Message::User {
            text: self.request.text.clone(),
        });
        loop {
            self.check()?;
            if self.record.model_calls >= self.config.limits.max_model_calls {
                return Err(AgentError::new("budget", "model request limit reached"));
            }
            self.state(TurnState::Thinking)?;
            let mut recovered_context = false;
            let mut messages = self.context().await?.messages();
            self.record.model_calls += 1;
            let message_id = format!(
                "{}_assistant_{}",
                self.record.turn_id, self.record.model_calls
            );
            self.record.messages.push(TranscriptMessage {
                message_id: message_id.clone(),
                role: "assistant".into(),
                text: String::new(),
                reasoning: String::new(),
                actions: vec![],
                completed: false,
            });
            let response = loop {
                match self.model(messages, &message_id).await {
                    Ok(response) => break response,
                    // A malformed response is the only model failure the model can fix: keep what
                    // was streamed, spend a repair, and tell the model what was wrong.
                    Err(error) if error.code == "invalid_response" => {
                        self.record_partial_assistant(&message_id)?;
                        self.repair(error.clone())?;
                        self.messages.push(Message::User {
                            text: format!("Repair the malformed response: {error}"),
                        });
                        // Break out to the outer turn loop for a fresh model call.
                        break ModelResponse {
                            finish_reason: "__repair__".into(),
                            ..ModelResponse::default()
                        };
                    }
                    // If the provider rejected the prompt for exceeding its context window, shrink
                    // the working budget, compact/prune, and retry once before failing the turn.
                    Err(error) if !recovered_context && is_context_overflow_error(&error) => {
                        recovered_context = true;
                        self.budget.shrink_cap(self.last_input_tokens);
                        let _ = self.compact_now().await;
                        messages = self.context().await?.messages();
                        continue;
                    }
                    Err(error) => {
                        self.record_partial_assistant(&message_id)?;
                        return Err(error);
                    }
                }
            };
            if response.finish_reason == "__repair__" {
                continue;
            }
            // A response that completes after cancellation or the deadline is not acted on, and
            // no tool call from it is proposed.
            if let Err(error) = self.check() {
                self.record_partial_assistant(&message_id)?;
                return Err(error);
            }
            {
                let message = self
                    .record
                    .messages
                    .last_mut()
                    .expect("assistant message exists");
                message.text = response.text.clone();
                message.reasoning = response.reasoning.clone();
                message.completed = true;
            }
            self.record_event(
                SessionEventType::AssistantMessage,
                json!({
                    "message_id": message_id,
                    "content": response.text,
                    "completed": true
                }),
                None,
            )?;
            self.publish(
                "assistant.message_completed",
                json!({
                    "message_id": message_id, "text": response.text, "reasoning": response.reasoning
                }),
            )?;
            // Reasoning goes back to the model only for providers that accept or require it.
            let replayed_reasoning = match self.config.provider.reasoning_replay() {
                ReasoningReplay::Never => String::new(),
                ReasoningReplay::Optional | ReasoningReplay::Required => response.reasoning.clone(),
            };
            self.messages.push(Message::Assistant {
                text: response.text.clone(),
                reasoning: replayed_reasoning,
                tool_calls: response.tool_calls.clone(),
            });
            if response.tool_calls.is_empty() {
                self.consecutive_repairs = 0;
                return Ok(response.text);
            }
            for call in response.tool_calls {
                self.check()?;
                self.record.actions += 1;
                let action_id = format!("{}_action_{}", self.record.turn_id, self.record.actions);
                self.record
                    .messages
                    .last_mut()
                    .expect("assistant message exists")
                    .actions
                    .push(ActionCard {
                        action_id: action_id.clone(),
                        name: call.name.clone(),
                        arguments_summary: bounded_summary(&call.arguments),
                        state: "proposed".into(),
                        request_id: None,
                        result: None,
                    });
                self.record_event(
                    SessionEventType::CapabilityProposed,
                    json!({
                        "message_id": message_id,
                        "action_id": action_id,
                        "call_id": call.id,
                        "name": call.name,
                        "arguments": call.arguments
                    }),
                    Some(action_id.clone()),
                )?;
                self.publish("action.proposed", json!({
                    "action_id": action_id, "name": call.name, "arguments_summary": bounded_summary(&call.arguments)
                }))?;
                self.state(TurnState::AwaitingHost)?;
                let result = self.action(&call, &action_id).await;
                let result = match result {
                    Ok(result) => result,
                    // These errors end the turn: the user or runtime stopped it, or history can no
                    // longer be recorded. Every other action error goes back to the model as the
                    // tool result so it can correct itself.
                    Err(error)
                        if matches!(
                            error.code.as_str(),
                            "cancelled" | "turn_timeout" | "session_history"
                        ) =>
                    {
                        self.finish_action("cancelled", json!({"error": error}))?;
                        return Err(error);
                    }
                    Err(error) => json!({"error": error}),
                };
                // Host outcomes carry their request status; validation and built-in tool errors
                // have none. Anything with an `error` field counts as failed and costs a repair.
                let failed = result.get("error").is_some();
                let state = match result.get("status").and_then(Json::as_str) {
                    Some(status) => status,
                    None if failed => "failed",
                    None => "succeeded",
                };
                self.finish_action(state, result.clone())?;
                self.messages.push(Message::Tool {
                    call_id: call.id,
                    result: result.clone(),
                });
                if failed {
                    self.repair(AgentError::new("action_failed", result.to_string()))?;
                } else {
                    self.consecutive_repairs = 0;
                }
            }
        }
    }
}

impl TurnRunner {
    /// Runs one synchronous compaction checkpoint over earlier completed turns if any are eligible.
    async fn compact_now(&self) -> bool {
        let Ok(view) = catch_up(
            &self.agents.journal,
            &self.request.session_id,
            &self.projection,
            &self.context_policies,
        ) else {
            return false;
        };
        let Some(plan) = compaction::plan(&view, &self.record.turn_id, &self.config.limits) else {
            return false;
        };
        let checkpoint = compaction::summarize(
            self.config.provider.as_ref(),
            &self.config.model,
            plan,
            &self.config.limits,
            self.cancellation.child(),
        )
        .await;
        if self.cancellation.is_cancelled() {
            return false;
        }
        let Ok(payload) = serde_json::to_value(&checkpoint) else {
            return false;
        };
        self.agents
            .journal
            .append(
                &self.request.session_id,
                EventDraft::new(SessionEventType::ContextCompacted, payload),
            )
            .is_ok()
    }

    /// Builds the context for the next model call and journals its manifest, so history shows
    /// exactly which events and summaries the model was given.
    async fn context(&mut self) -> Result<ContextSnapshot, AgentError> {
        let pending_requests = self
            .agents
            .broker
            .pending(&self.request.session_id)
            .map_err(publish_error)?;
        let session_memory = catch_up(
            &self.agents.journal,
            &self.request.session_id,
            &self.projection,
            &self.context_policies,
        )?;
        let snapshot = match self.build_context(session_memory, pending_requests.clone()) {
            Ok(snapshot) => snapshot,
            Err(error) if error.code == "context_budget" => {
                if self.compact_now().await {
                    let refreshed = catch_up(
                        &self.agents.journal,
                        &self.request.session_id,
                        &self.projection,
                        &self.context_policies,
                    )?;
                    self.build_context(refreshed, pending_requests)?
                } else {
                    return Err(error);
                }
            }
            Err(error) => return Err(error),
        };
        self.last_input_tokens = snapshot.manifest.estimated_input_tokens;
        self.record_event(
            SessionEventType::ContextManifestCreated,
            serde_json::to_value(&snapshot.manifest)
                .map_err(|error| AgentError::new("internal", error.to_string()))?,
            None,
        )?;
        Ok(snapshot)
    }

    /// Fits the system context, current turn, and as much earlier history as the limits allow.
    ///
    /// If the current turn's tool outputs push the mandatory context over budget, older tool
    /// results are pruned to compact stubs (preserving tool-call/result pairs) before giving up
    /// with `context_budget`. Earlier turns and operation aggregates are then added while they fit.
    fn build_context(
        &mut self,
        session_memory: Arc<SessionProjection>,
        pending_requests: Vec<RequestRecord>,
    ) -> Result<ContextSnapshot, AgentError> {
        let instructions = format!(
            "{}\n{}\nEach capability is a tool. Calling a tool proposes a request to the host application; \
             the host decides whether and how to execute it and reports the outcome, which is returned \
             as the tool result. Do not assume an effect before its outcome arrives. Requests are not \
             transactional: earlier successful operations are not rolled back, and nothing is retried \
             automatically. Identify host objects only with resource references the host returned; never \
             invent them. Inspect rejections and errors before proposing a correction.",
            self.config.host_instructions, self.config.session_instructions
        );
        let mut snapshot = ContextSnapshot {
            instructions,
            capabilities: self.catalogue.descriptors().cloned().collect(),
            session_memory,
            recent_messages: self.messages.clone(),
            relevant_operations: Vec::new(),
            pending_requests,
            manifest: ContextManifest {
                context_id: format!(
                    "context_{}_{}",
                    self.record.turn_id,
                    self.record.model_calls.saturating_add(1)
                ),
                session_id: self.request.session_id.clone(),
                included_event_ranges: Vec::new(),
                summary_ids: Vec::new(),
                capability_catalogue_version: self.catalogue_version,
                estimated_input_tokens: 0,
                context_schema_version: CONTEXT_SCHEMA_VERSION,
            },
        };
        let tools_bytes = serde_json::to_vec(&self.tools.definitions)
            .map_err(|error| AgentError::new("internal", error.to_string()))?
            .len();
        let mandatory_size = MessageSize::of(&snapshot.messages())?;
        if !mandatory_size.fits(tools_bytes, &self.config.limits, &self.budget) {
            let max_tokens = self.budget.effective_input_tokens(&self.config.limits);
            let ratio = (self.budget.bytes_per_token_x100.load(Ordering::Relaxed) as usize).max(1);
            let allowed_bytes = max_tokens.saturating_mul(ratio) / 100;
            let current_bytes = mandatory_size.array_bytes().saturating_add(tools_bytes);
            let excess_bytes = current_bytes.saturating_sub(allowed_bytes);
            if prune_tool_outputs(&mut self.messages, excess_bytes) {
                snapshot.recent_messages = self.messages.clone();
            }
            if !MessageSize::of(&snapshot.messages())?.fits(
                tools_bytes,
                &self.config.limits,
                &self.budget,
            ) {
                return Err(AgentError::new(
                    "context_budget",
                    "current turn, system context and tools exceed context limits",
                ));
            }
        }
        let (mut selected_event_ids, aggregate_summary_ids) = select_operation_context(
            &mut snapshot,
            tools_bytes,
            &self.config.limits,
            &self.budget,
            &self.context_policies,
        )?;
        let (turn_event_ids, turn_summary_ids) = select_turn_context(
            &mut snapshot,
            &self.record.turn_id,
            &self.request.text,
            &self.messages,
            tools_bytes,
            &self.config.limits,
            &self.budget,
        )?;
        selected_event_ids.extend(turn_event_ids);
        // All of the current turn is in context, so all its events are listed. The turn's summary
        // holds them, without manifests, which describe model calls rather than being read.
        selected_event_ids.extend(
            snapshot
                .session_memory
                .turns
                .iter()
                .filter(|summary| summary.turn_id == self.record.turn_id)
                .flat_map(|summary| summary.source_event_ids.iter().cloned()),
        );
        // Providers reject orphaned tool calls or results, so fail here instead of at the provider.
        let messages = snapshot.messages();
        if !tool_pairs_are_complete(&messages) {
            return Err(AgentError::new(
                "context_protocol",
                "context contains an incomplete tool-call/result pair",
            ));
        }
        snapshot.manifest.included_event_ranges = event_ranges(&selected_event_ids);
        snapshot.manifest.summary_ids = snapshot
            .session_memory
            .checkpoint
            .as_ref()
            .map(|checkpoint| checkpoint.checkpoint_id.clone())
            .into_iter()
            .chain(turn_summary_ids)
            .chain(aggregate_summary_ids)
            .collect();
        let final_size = MessageSize::of(&messages)?;
        self.last_input_bytes = final_size.array_bytes().saturating_add(tools_bytes);
        snapshot.manifest.estimated_input_tokens = final_size.tokens(tools_bytes, &self.budget);
        Ok(snapshot)
    }
}

impl TurnRunner {
    async fn action(&mut self, call: &ToolCall, action_id: &str) -> Result<Json, AgentError> {
        self.diagnostic(Topic::Agent, "agent.action", || {
            (
                json!({
                    "turn_id": self.record.turn_id, "name": call.name
                }),
                None,
            )
        })?;
        if let Some(capability_id) = self.tools.capability_id(&call.name) {
            let descriptor = self
                .catalogue
                .get(capability_id)
                .ok_or_else(|| AgentError::new("internal", "tool maps to a missing capability"))?;
            // The broker enforces this deadline and settles the request as timed out, so it never
            // outlives the turn.
            let timeout = match self.deadline {
                Some(deadline) => self
                    .config
                    .limits
                    .host_request_timeout
                    .min(deadline.saturating_duration_since(self.agents.clock.now())),
                None => self.config.limits.host_request_timeout,
            };
            let handle = self
                .agents
                .broker
                .publish(Publication {
                    session_id: self.request.session_id.clone(),
                    turn_id: self.record.turn_id.clone(),
                    causation_id: Some(action_id.into()),
                    capability_id: descriptor.id.clone(),
                    capability_version: descriptor.version.clone(),
                    input: call.arguments.clone(),
                    timeout,
                    catalogue: self.catalogue.clone(),
                    turn_cancellation: self.cancellation.clone(),
                })
                .map_err(publish_error)?;
            return self.await_request(handle).await;
        }
        match call.name.as_str() {
            "list_pending_requests" => {
                #[derive(Deserialize)]
                #[serde(deny_unknown_fields)]
                struct Args {}
                let _: Args = parse_args(&call.arguments)?;
                let pending: Vec<_> = self
                    .agents
                    .broker
                    .pending(&self.request.session_id)
                    .map_err(publish_error)?
                    .iter()
                    .map(request_summary)
                    .collect();
                Ok(json!({ "requests": pending }))
            }
            "describe_capability" => {
                #[derive(Deserialize)]
                #[serde(deny_unknown_fields)]
                struct Args {
                    capability_id: String,
                }
                let args: Args = parse_args(&call.arguments)?;
                self.catalogue
                    .get(&args.capability_id)
                    .map(|descriptor| json!(descriptor))
                    .ok_or_else(|| AgentError::new("not_found", "capability not found"))
            }
            _ => Err(AgentError::new(
                "unknown_action",
                format!("unknown action: {}", call.name),
            )),
        }
    }

    /// Waits for the host to settle a published request and returns its result for the model.
    ///
    /// If the turn is cancelled or runs out of time first, the request is cancelled with the
    /// matching reason and this fails with the error that ended the turn.
    async fn await_request(&mut self, handle: RequestHandle) -> Result<Json, AgentError> {
        self.current_action().request_id = Some(handle.key.request_id.clone());
        self.update_action(RequestStatus::Published.as_str(), None)?;
        if let Some(record) = self.settled(&handle, self.deadline).await {
            return Ok(request_result(&record));
        }
        // `settled` gave up without a record, so work out why. Shutdown outranks a turn
        // cancellation, which outranks the deadline.
        let (reason, error) = if self.agents.broker.is_closed() {
            (
                CancelReason::Shutdown,
                AgentError::new("cancelled", "runtime shut down"),
            )
        } else if self.cancellation.is_cancelled() {
            (
                CancelReason::TurnCancelled,
                AgentError::new("cancelled", "turn cancelled"),
            )
        } else {
            (
                CancelReason::DeadlineExceeded,
                AgentError::new("turn_timeout", "deadline exceeded"),
            )
        };
        self.agents
            .broker
            .cancel(&handle.key, reason)
            .map_err(publish_error)?;
        // Cancellation is cooperative: give the host a bounded chance to confirm it. The turn
        // cancellation already fired, so this wait races only the grace deadline.
        let grace_deadline = self.agents.clock.now() + self.config.limits.cancellation_grace;
        let _ = self.settled_before(&handle, grace_deadline).await;
        Err(error)
    }

    /// Awaits request settlement or the deadline, without racing the turn cancellation.
    async fn settled_before(
        &self,
        handle: &RequestHandle,
        deadline: Instant,
    ) -> Option<RequestRecord> {
        let mut deadline_sleep = Sleep::new(self.agents.clock.clone(), deadline);
        std::future::poll_fn(move |cx: &mut Context<'_>| {
            if let Poll::Ready(record) = handle.poll_settled(cx) {
                return Poll::Ready(Some(record));
            }
            if Pin::new(&mut deadline_sleep).poll(cx).is_ready() {
                return Poll::Ready(None);
            }
            Poll::Pending
        })
        .await
    }

    /// Awaits request settlement, racing the record against turn cancellation and any optional
    /// turn deadline. Returns `None` when the turn gave up waiting without the request settling.
    async fn settled(
        &self,
        handle: &RequestHandle,
        deadline: Option<Instant>,
    ) -> Option<RequestRecord> {
        let mut cancelled = self.cancellation.cancelled();
        let mut deadline_sleep = deadline.map(|d| Sleep::new(self.agents.clock.clone(), d));
        std::future::poll_fn(move |cx: &mut Context<'_>| {
            // Settlement is polled first so an outcome that arrives together with a cancellation
            // or the deadline is still delivered.
            if let Poll::Ready(record) = handle.poll_settled(cx) {
                return Poll::Ready(Some(record));
            }
            if Pin::new(&mut cancelled).poll(cx).is_ready() {
                return Poll::Ready(None);
            }
            if let Some(sleep) = deadline_sleep.as_mut()
                && Pin::new(sleep).poll(cx).is_ready()
            {
                return Poll::Ready(None);
            }
            Poll::Pending
        })
        .await
    }
}

impl TurnRunner {
    /// Performs one model call: streams into the current assistant message, accumulates usage,
    /// retries transient retryable provider failures with exponential backoff, and emits request
    /// and provider-status diagnostics for both outcomes.
    async fn model(
        &mut self,
        messages: Vec<Message>,
        message_id: &str,
    ) -> Result<ModelResponse, AgentError> {
        let mut retry_attempt = 0usize;
        loop {
            let now = self.agents.clock.now();
            let (timeout, turn_limited) = match self.deadline {
                Some(deadline) => {
                    let remaining_turn = deadline.saturating_duration_since(now);
                    let turn_limited = remaining_turn <= self.config.limits.request_timeout;
                    (
                        self.config.limits.request_timeout.min(remaining_turn),
                        turn_limited,
                    )
                }
                None => (self.config.limits.request_timeout, false),
            };
            let request = ModelRequest {
                model: self.config.model.clone(),
                messages: messages.clone(),
                tools: self.tools.definitions.clone(),
                generation: self.config.generation.clone(),
                cancellation: self.cancellation.child(),
                timeout,
            };
            self.diagnostic(Topic::Model, "model.request_started", || (json!({
                "provider": self.config.provider.id(), "model": request.model, "turn": self.record.turn_id,
                "attempt": self.record.model_calls, "retry": retry_attempt,
                "message_count": request.messages.len(), "tool_count": request.tools.len()
            }), Some(json!({"messages": request.messages, "tools": request.tools, "generation": request.generation}))))?;
            let started = self.agents.clock.now();
            let result = self.receive(request, message_id, turn_limited).await;
            let latency_ms = self
                .agents
                .clock
                .now()
                .saturating_duration_since(started)
                .as_millis();
            match &result {
                Ok(response) => {
                    if let Some(usage) = &response.usage {
                        self.budget
                            .record_usage(self.last_input_bytes, usage.input_tokens);
                        self.record.usage.input_tokens = self
                            .record
                            .usage
                            .input_tokens
                            .saturating_add(usage.input_tokens);
                        self.record.usage.output_tokens = self
                            .record
                            .usage
                            .output_tokens
                            .saturating_add(usage.output_tokens);
                    }
                    self.diagnostic(Topic::Model, "model.request_finished", || {
                        (
                            json!({
                                "turn": self.record.turn_id, "finish_reason": response.finish_reason,
                                "usage": response.usage, "latency_ms": latency_ms
                            }),
                            Some(json!(response)),
                        )
                    })?;
                    self.diagnostic(Topic::Model, "provider.status_changed", || {
                        (
                            json!({
                                "provider": self.config.provider.id(), "status": "ready"
                            }),
                            None,
                        )
                    })?;
                    return result;
                }
                Err(error) => {
                    let retryable = error
                        .details
                        .as_ref()
                        .and_then(|details| details.get("retryable"))
                        .and_then(Json::as_bool)
                        .unwrap_or(false);
                    let nothing_streamed = self.record.messages.last().is_some_and(|message| {
                        message.text.is_empty() && message.reasoning.is_empty()
                    });
                    self.diagnostic(Topic::Model, "model.request_failed", || (json!({
                        "turn": self.record.turn_id, "error": error, "error_class": error.details.as_ref().and_then(|details| details.get("class")),
                        "retryable": error.details.as_ref().and_then(|details| details.get("retryable"))
                    }), None))?;
                    // `details` is the serialized `ModelError`. Only failures that say something about
                    // the provider's availability change its reported status.
                    let status = error
                        .details
                        .as_ref()
                        .and_then(|details| details.get("class"))
                        .and_then(Json::as_str)
                        .and_then(|class| match class {
                            "Network" => Some("unreachable"),
                            "Authentication" => Some("unauthorized"),
                            "RateLimit" => Some("rate_limited"),
                            _ => None,
                        });
                    if let Some(status) = status {
                        self.diagnostic(Topic::Model, "provider.status_changed", || {
                            (
                                json!({
                                    "provider": self.config.provider.id(), "status": status
                                }),
                                None,
                            )
                        })?;
                    }
                    if retryable
                        && nothing_streamed
                        && retry_attempt < self.config.limits.max_provider_retries
                    {
                        let delay = Duration::from_millis(200u64 << retry_attempt.min(4));
                        if self.sleep_retry(delay).await.is_ok() {
                            retry_attempt += 1;
                            continue;
                        }
                    }
                    return result;
                }
            }
        }
    }

    /// Waits for `delay` before a provider retry, stopping immediately on cancellation or turn
    /// deadline.
    async fn sleep_retry(&self, delay: Duration) -> Result<(), AgentError> {
        self.check()?;
        let target = self.agents.clock.now() + delay;
        let wake_at = match self.deadline {
            Some(deadline) if deadline <= target => deadline,
            _ => target,
        };
        let mut cancelled = self.cancellation.cancelled();
        let mut sleep = Sleep::new(self.agents.clock.clone(), wake_at);
        std::future::poll_fn(move |cx: &mut Context<'_>| {
            if Pin::new(&mut cancelled).poll(cx).is_ready() {
                return Poll::Ready(Err(AgentError::new("cancelled", "turn cancelled")));
            }
            if Pin::new(&mut sleep).poll(cx).is_ready() {
                return Poll::Ready(Ok(()));
            }
            Poll::Pending
        })
        .await?;
        self.check()
    }

    /// Reads the provider's stream until its final response, forwarding deltas as they arrive.
    ///
    /// Fails with `cancelled`, a timeout code, the provider's own error, or `invalid_response`
    /// (stream ended early, or tool call IDs missing or duplicated).
    async fn receive(
        &mut self,
        request: ModelRequest,
        message_id: &str,
        turn_limited: bool,
    ) -> Result<ModelResponse, AgentError> {
        let started = self.agents.clock.now();
        let raw_deadline = started + request.timeout;
        let request_deadline = match self.deadline {
            Some(deadline) => raw_deadline.min(deadline),
            None => raw_deadline,
        };
        // The turn deadline gets the blame whenever it is the one that cuts the request short.
        let timeout_code = if turn_limited
            || self
                .deadline
                .is_some_and(|deadline| deadline <= request_deadline)
        {
            "turn_timeout"
        } else {
            "request_timeout"
        };
        let request_cancel = request.cancellation.clone();
        // Cancels the provider's token on every exit, including this future being dropped, so an
        // abandoned stream does not keep running.
        struct CancelOnDrop(Cancellation);
        impl Drop for CancelOnDrop {
            fn drop(&mut self) {
                self.0.cancel();
            }
        }
        let _cancel = CancelOnDrop(request_cancel.clone());
        // The clock cancels the request token at the deadline, which wakes every await in this
        // loop; the explicit checks below then classify the timeout.
        {
            let timer_cancel = request_cancel;
            self.agents
                .clock
                .schedule(request_deadline, Box::new(move || timer_cancel.cancel()));
        }
        let mut stream = self.config.provider.stream(request).map_err(model_error)?;
        let mut cancelled = self.cancellation.cancelled();
        let mut deadline_sleep = Sleep::new(self.agents.clock.clone(), request_deadline);
        let mut first = true;
        loop {
            let event = Self::next_event(
                &mut *stream,
                &mut cancelled,
                &mut deadline_sleep,
                timeout_code,
            )
            .await?
            .ok_or_else(|| {
                AgentError::new("invalid_response", "stream ended without final response")
            })?;
            if first {
                first = false;
                let first_latency = self
                    .agents
                    .clock
                    .now()
                    .saturating_duration_since(started)
                    .as_millis();
                self.diagnostic(Topic::Model, "model.first_token", || {
                    (
                        json!({
                            "turn": self.record.turn_id,
                            "latency_ms": first_latency
                        }),
                        None,
                    )
                })?;
            }
            match event {
                ModelEvent::Finished(response) => {
                    let mut ids = BTreeSet::new();
                    if response
                        .tool_calls
                        .iter()
                        .any(|call| call.id.is_empty() || !ids.insert(&call.id))
                    {
                        return Err(AgentError::new(
                            "invalid_response",
                            "tool call IDs must be nonempty and unique per response",
                        ));
                    }
                    return Ok(response);
                }
                ModelEvent::TextDelta(text) => self.delta(message_id, text, false)?,
                ModelEvent::ReasoningDelta(text) => self.delta(message_id, text, true)?,
                ModelEvent::ToolCallDelta { .. } => {}
            }
        }
    }

    /// Awaits the next stream event, racing the stream against turn cancellation and the request
    /// deadline so a hung provider never blocks cancellation or expiry. Cancellation and the
    /// deadline win over anything the stream reports at the same wake, matching the previous
    /// pre-poll checks.
    async fn next_event(
        stream: &mut dyn crate::model::ModelStream,
        cancelled: &mut WaitCancelled,
        deadline_sleep: &mut Sleep,
        timeout_code: &str,
    ) -> Result<Option<ModelEvent>, AgentError> {
        let mut stream_events = std::future::poll_fn(|cx| stream.poll_next(cx));
        let outcome = std::future::poll_fn(move |cx: &mut Context<'_>| {
            if Pin::new(&mut *cancelled).poll(cx).is_ready() {
                return Poll::Ready(Err(AgentError::new("cancelled", "turn cancelled")));
            }
            if Pin::new(&mut *deadline_sleep).poll(cx).is_ready() {
                return Poll::Ready(Err(AgentError::new(timeout_code, "deadline exceeded")));
            }
            if let Poll::Ready(event) = Pin::new(&mut stream_events).poll(cx) {
                return Poll::Ready(Ok(event));
            }
            Poll::Pending
        })
        .await;
        match outcome? {
            Some(result) => Ok(Some(result.map_err(model_error)?)),
            None => Ok(None),
        }
    }

    /// Appends a streamed fragment to the current assistant message and emits it. Unlike
    /// `publish`, it emits a delta event and does not prune the shared conversation.
    fn delta(&mut self, message_id: &str, text: String, reasoning: bool) -> Result<(), AgentError> {
        if self.record.state != TurnState::Streaming {
            self.state(TurnState::Streaming)?;
        }
        let message = self
            .record
            .messages
            .last_mut()
            .expect("assistant message exists");
        if reasoning {
            message.reasoning.push_str(&text);
        } else {
            message.text.push_str(&text);
        }
        let record = self.record.clone();
        self.agents
            .events
            .update(
                Topic::Conversation,
                scope(&self.request.session_id),
                |state| {
                    if let Some(conversation) =
                        state.conversations.get_mut(&self.request.session_id)
                        && let Some(turn) = Arc::make_mut(conversation)
                            .turns
                            .iter_mut()
                            .find(|turn| turn.turn_id == record.turn_id)
                    {
                        *turn = record;
                    }
                },
                |_| {
                    if reasoning {
                        lifecycle(
                            "assistant.reasoning_delta",
                            json!({"message_id": message_id, "text": text}),
                        )
                    } else {
                        (
                            EventData::TextDelta {
                                message: message_id.into(),
                                text,
                            },
                            None,
                        )
                    }
                },
            )
            .map_err(inspection)
    }
}

// Chooses which history and operation summaries fit into a model call's context budget.

/// Greedily adds operation aggregates, newest request first, as long as the context still fits.
/// Returns the source event IDs and summary IDs of the aggregates that were kept.
///
/// `Detailed` operations are skipped: they have no aggregate form to add here.
fn select_operation_context(
    snapshot: &mut ContextSnapshot,
    tools_bytes: usize,
    limits: &AgentLimits,
    budget: &ContextBudgetState,
    policies: &BTreeMap<String, ContextPolicy>,
) -> Result<(Vec<String>, Vec<String>), AgentError> {
    let mut indices: Vec<_> = (0..snapshot.session_memory.operation_aggregates.len()).collect();
    indices.sort_by_key(|&index| {
        std::cmp::Reverse(
            crate::broker::request_ordinal(
                &snapshot.session_memory.operation_aggregates[index].latest_request_id,
            )
            .unwrap_or_default(),
        )
    });
    let mut event_ids = Vec::new();
    let mut summary_ids = Vec::new();
    for index in indices {
        let aggregate = &snapshot.session_memory.operation_aggregates[index];
        // The policy comes from the catalogue this turn runs against, not from when the operation
        // was first seen.
        let policy = policies
            .get(&aggregate.capability_id)
            .copied()
            .unwrap_or(ContextPolicy::Detailed);
        if policy == ContextPolicy::Detailed {
            continue;
        }
        snapshot.relevant_operations.push(OperationAggregate {
            policy,
            ..aggregate.clone()
        });
        if MessageSize::of(&snapshot.messages())?.fits(tools_bytes, limits, budget) {
            event_ids.extend(aggregate.source_event_ids.iter().cloned());
            summary_ids.push(format!("operation_aggregate_{}", aggregate.capability_id));
        } else {
            snapshot.relevant_operations.pop();
        }
    }
    Ok((event_ids, summary_ids))
}

/// Greedily adds earlier turns to the recent messages while the context still fits, preferring
/// turns the session memory retrieves for `query`, then lexical relevance, then recency.
/// Returns the source event IDs and the IDs of summarised (non-verbatim) turns that were kept.
///
/// A turn that does not fit is skipped rather than ending the search, so a smaller, older turn
/// can still be included.
fn select_turn_context(
    snapshot: &mut ContextSnapshot,
    current_turn_id: &str,
    query: &str,
    current_messages: &[Message],
    tools_bytes: usize,
    limits: &AgentLimits,
    budget: &ContextBudgetState,
) -> Result<(Vec<String>, Vec<String>), AgentError> {
    let retrieved_turn_ids = snapshot.session_memory.retrieve_turn_ids(query);
    let covered_through = snapshot
        .session_memory
        .checkpoint
        .as_ref()
        .map(|checkpoint| checkpoint.covered_through_sequence);
    let mut indices: Vec<_> = snapshot
        .session_memory
        .turns
        .iter()
        .enumerate()
        .filter_map(|(index, summary)| {
            let covered = covered_through.is_some_and(|through| summary.source_sequence <= through);
            (summary.turn_id != current_turn_id && !covered).then_some(index)
        })
        .collect();
    indices.sort_by_key(|&index| {
        let summary = &snapshot.session_memory.turns[index];
        (
            std::cmp::Reverse(retrieved_turn_ids.contains(&summary.turn_id)),
            std::cmp::Reverse(relevance_score(query, summary)),
            std::cmp::Reverse(summary.source_sequence),
        )
    });
    let mut size =
        MessageSize::of(std::iter::once(&snapshot.system_message()).chain(current_messages))?;
    let mut selected = BTreeSet::new();
    let mut event_ids = Vec::new();
    for index in indices {
        let summary = &snapshot.session_memory.turns[index];
        let turn_size = MessageSize::of(&render_turn(summary))?;
        if !size.plus(turn_size).fits(tools_bytes, limits, budget) {
            continue;
        }
        size = size.plus(turn_size);
        selected.insert(summary.summary_id.clone());
        if summary.renders_verbatim() {
            event_ids.extend(summary.message_event_ids.iter().cloned());
        } else {
            event_ids.extend(summary.source_event_ids.iter().cloned());
        }
    }
    snapshot.recent_messages = render_selected_turns(&snapshot.session_memory, &selected)
        .into_iter()
        .chain(current_messages.iter().cloned())
        .collect();
    let summary_ids = snapshot
        .session_memory
        .turns
        .iter()
        .filter(|summary| selected.contains(&summary.summary_id) && !summary.renders_verbatim())
        .map(|summary| summary.summary_id.clone())
        .collect();
    Ok((event_ids, summary_ids))
}

fn render_selected_turns(
    projection: &SessionProjection,
    selected_ids: &BTreeSet<String>,
) -> Vec<Message> {
    projection
        .turns
        .iter()
        .filter(|summary| selected_ids.contains(&summary.summary_id))
        .flat_map(render_turn)
        .collect()
}

fn render_turn(summary: &crate::context::TurnSummary) -> [Message; 2] {
    [
        Message::User {
            text: summary.user_request.clone(),
        },
        Message::Assistant {
            reasoning: String::new(),
            text: if summary.renders_verbatim() {
                summary.assistant_replies[0].clone()
            } else {
                json!({
                    "turn_summary": {
                        "status": summary.status,
                        "assistant_replies": summary.assistant_replies,
                        "actions": summary.actions,
                    }
                })
                .to_string()
            },
            tool_calls: vec![],
        },
    ]
}

fn relevance_score(query: &str, summary: &crate::context::TurnSummary) -> usize {
    // Identifier fragments must not make an unrelated ID look like a lexical match.
    let terms: BTreeSet<_> = query
        .split(|character: char| {
            !character.is_alphanumeric() && !matches!(character, '_' | '-' | '.' | ':' | '/')
        })
        .map(|term| term.trim_matches(|character| matches!(character, '.' | ':' | '/')))
        .filter(|term| term.chars().count() >= 3 && term.chars().all(char::is_alphabetic))
        .map(str::to_lowercase)
        .collect();
    terms
        .iter()
        .filter(|term| summary.search_text.contains(term.as_str()))
        .count()
}

/// The message count and serialized size of a message list. Sizes add up, so trial selections
/// are measured without rendering the list again.
#[derive(Clone, Copy, Default)]
struct MessageSize {
    count: usize,
    /// Serialized bytes of the messages, without the array brackets or separators.
    element_bytes: usize,
}

impl MessageSize {
    fn of<'a>(messages: impl IntoIterator<Item = &'a Message>) -> Result<Self, AgentError> {
        let mut size = Self::default();
        for message in messages {
            size.count += 1;
            size.element_bytes += serde_json::to_vec(message)
                .map_err(|error| AgentError::new("internal", error.to_string()))?
                .len();
        }
        Ok(size)
    }

    fn plus(self, other: Self) -> Self {
        Self {
            count: self.count + other.count,
            element_bytes: self.element_bytes + other.element_bytes,
        }
    }

    /// Serialized bytes of the whole list, as `serde_json` writes it: brackets and a comma between
    /// elements.
    fn array_bytes(self) -> usize {
        2 + self.element_bytes + self.count.saturating_sub(1)
    }

    /// Calibrated input-token estimate counting the serialized tool definitions.
    fn tokens(self, tools_bytes: usize, budget: &ContextBudgetState) -> usize {
        budget.estimate_tokens(self.array_bytes().saturating_add(tools_bytes))
    }

    fn fits(self, tools_bytes: usize, limits: &AgentLimits, budget: &ContextBudgetState) -> bool {
        self.tokens(tools_bytes, budget) <= budget.effective_input_tokens(limits)
    }
}

/// Replaces large tool results in `messages` with compact stubs (preserving tool-call/result
/// pairing) until at least `target_reduction_bytes` have been reclaimed. Prefers pruning tool
/// results before the trailing tool-result group first, falling back to the newest group only if
/// still needed.
fn prune_tool_outputs(messages: &mut [Message], target_reduction_bytes: usize) -> bool {
    const MIN_PRUNABLE_BYTES: usize = 200;
    let mut trailing_start = messages.len();
    while trailing_start > 0 && matches!(messages[trailing_start - 1], Message::Tool { .. }) {
        trailing_start -= 1;
    }
    let mut reclaimed = 0usize;
    let mut pruned_any = false;
    let ranges = [0..trailing_start, trailing_start..messages.len()];
    for range in ranges {
        for message in &mut messages[range] {
            if reclaimed >= target_reduction_bytes {
                return pruned_any;
            }
            let Message::Tool { result, .. } = message else {
                continue;
            };
            if result.get("pruned").and_then(Json::as_bool) == Some(true) {
                continue;
            }
            let original_bytes = serde_json::to_vec(result).map_or(0, |bytes| bytes.len());
            if original_bytes <= MIN_PRUNABLE_BYTES {
                continue;
            }
            let stub = json!({
                "pruned": true,
                "original_bytes": original_bytes,
                "note": "tool output pruned to fit context budget"
            });
            let stub_bytes = serde_json::to_vec(&stub).map_or(0, |bytes| bytes.len());
            if original_bytes > stub_bytes {
                *result = stub;
                reclaimed = reclaimed.saturating_add(original_bytes - stub_bytes);
                pruned_any = true;
            }
        }
    }
    pruned_any
}

/// Whether `error` is a provider rejection caused by exceeding the model's context length.
fn is_context_overflow_error(error: &AgentError) -> bool {
    let is_invalid = error
        .details
        .as_ref()
        .and_then(|details| details.get("class"))
        .and_then(Json::as_str)
        == Some("InvalidRequest");
    if !is_invalid {
        return false;
    }
    let msg = error.message.to_lowercase();
    [
        "context length",
        "context_length",
        "maximum context",
        "too many tokens",
        "token limit",
        "prompt is too long",
        "exceeds the context",
    ]
    .iter()
    .any(|needle| msg.contains(needle))
}

/// Checks the tool-call protocol providers require: every assistant message with tool calls is
/// immediately followed by exactly one result per call ID, with nothing interleaved, and no
/// result appears without its call.
fn tool_pairs_are_complete(messages: &[Message]) -> bool {
    let mut pending = BTreeSet::new();
    for message in messages {
        match message {
            Message::Assistant { tool_calls, .. } if !tool_calls.is_empty() => {
                if !pending.is_empty() {
                    return false;
                }
                for call in tool_calls {
                    if call.id.is_empty() || !pending.insert(call.id.as_str()) {
                        return false;
                    }
                }
            }
            Message::Tool { call_id, .. } => {
                if !pending.remove(call_id.as_str()) {
                    return false;
                }
            }
            _ if !pending.is_empty() => return false,
            _ => {}
        }
    }
    pending.is_empty()
}

// Replays a session's event log into the inspection transcript.

#[derive(Deserialize)]
struct StoredTurnCompletion {
    status: TurnStatus,
    error: Option<AgentError>,
    model_calls: usize,
    actions: usize,
    repairs: usize,
    usage: Usage,
}

/// Journal payload for `TurnCompleted`; its shape must match `StoredTurnCompletion`.
fn completion_payload(turn: &TurnRecord) -> Json {
    json!({
        "status": turn.status,
        "error": turn.error,
        "model_calls": turn.model_calls,
        "actions": turn.actions,
        "repairs": turn.repairs,
        "usage": turn.usage
    })
}

#[derive(Deserialize)]
struct StoredMessage {
    message_id: String,
    content: String,
    /// Recorded for assistant messages only; user messages are always complete.
    completed: Option<bool>,
}

#[derive(Deserialize)]
struct StoredProposal {
    message_id: String,
    action_id: String,
    name: String,
    arguments: Json,
}

#[derive(Deserialize)]
struct StoredActionCompletion {
    action_id: String,
    state: String,
    result: Json,
}

/// The inspection transcript rebuilt one event at a time. Capability actions take their state and
/// result from the request records: [`link_request`](Self::link_request) applies each record's
/// current state as the record changes.
#[derive(Clone, Debug)]
pub(crate) struct ConversationReplay {
    conversation: Conversation,
    turn_positions: BTreeMap<String, usize>,
    action_turns: BTreeMap<String, usize>,
}

impl ConversationReplay {
    pub fn new(session_id: &str) -> Self {
        Self {
            conversation: Conversation::new(session_id),
            turn_positions: BTreeMap::new(),
            action_turns: BTreeMap::new(),
        }
    }

    pub fn turns(&self) -> &VecDeque<TurnRecord> {
        &self.conversation.turns
    }

    pub fn turn_position(&self, turn_id: &str) -> Option<usize> {
        self.turn_positions.get(turn_id).copied()
    }

    /// Applies one event and returns the index of the turn it changed, if any.
    pub fn apply(&mut self, event: &SessionEvent) -> Result<Option<usize>, SessionError> {
        let invalid = |message: &str| {
            SessionError::InvalidHistory(format!(
                "{} ({:?}): {message}",
                event.event_id, event.event_type
            ))
        };
        match event.event_type {
            SessionEventType::TurnStarted => {
                let turn_id = event
                    .turn_id
                    .clone()
                    .ok_or_else(|| invalid("missing turn ID"))?;
                if self.turn_positions.contains_key(&turn_id) {
                    return Err(invalid("duplicate turn ID"));
                }
                let index = self.conversation.turns.len();
                self.turn_positions.insert(turn_id.clone(), index);
                self.conversation.turns.push_back(TurnRecord {
                    turn_id,
                    status: TurnStatus::Running,
                    state: TurnState::Thinking,
                    messages: Vec::new(),
                    model_calls: 0,
                    actions: 0,
                    repairs: 0,
                    usage: Usage::default(),
                    error: None,
                });
                Ok(Some(index))
            }
            SessionEventType::UserMessage | SessionEventType::AssistantMessage => {
                let message: StoredMessage = stored_payload(event)?;
                let assistant = event.event_type == SessionEventType::AssistantMessage;
                let completed = match message.completed {
                    Some(completed) => completed,
                    None if !assistant => true,
                    None => return Err(invalid("missing completion flag")),
                };
                let index = self.turn_index(event)?;
                let turn = &mut self.conversation.turns[index];
                if turn
                    .messages
                    .iter()
                    .any(|existing| existing.message_id == message.message_id)
                {
                    return Err(invalid("duplicate message ID"));
                }
                turn.messages.push(TranscriptMessage {
                    message_id: message.message_id,
                    role: if assistant { "assistant" } else { "user" }.into(),
                    text: message.content,
                    reasoning: String::new(),
                    actions: Vec::new(),
                    completed,
                });
                Ok(Some(index))
            }
            SessionEventType::CapabilityProposed => {
                let proposal: StoredProposal = stored_payload(event)?;
                let index = self.turn_index(event)?;
                let turn = &mut self.conversation.turns[index];
                if find_action(turn, &proposal.action_id).is_some() {
                    return Err(invalid("duplicate action ID"));
                }
                let message = turn
                    .messages
                    .iter_mut()
                    .find(|message| message.message_id == proposal.message_id)
                    .ok_or_else(|| invalid("unknown assistant message"))?;
                self.action_turns
                    .entry(proposal.action_id.clone())
                    .or_insert(index);
                message.actions.push(ActionCard {
                    action_id: proposal.action_id,
                    name: proposal.name,
                    arguments_summary: bounded_summary(&proposal.arguments),
                    state: "proposed".into(),
                    request_id: None,
                    result: None,
                });
                Ok(Some(index))
            }
            SessionEventType::ActionCompleted => {
                let completion: StoredActionCompletion = stored_payload(event)?;
                let index = self.turn_index(event)?;
                let action =
                    find_action(&mut self.conversation.turns[index], &completion.action_id)
                        .ok_or_else(|| invalid("unknown action"))?;
                action.state = completion.state;
                action.result = Some(completion.result);
                Ok(Some(index))
            }
            SessionEventType::TurnCompleted => {
                let completion: StoredTurnCompletion = stored_payload(event)?;
                if completion.status == TurnStatus::Running {
                    return Err(invalid("a completed turn cannot be running"));
                }
                let index = self.turn_index(event)?;
                let turn = &mut self.conversation.turns[index];
                turn.status = completion.status;
                turn.state = TurnState::Finished;
                turn.error = completion.error;
                turn.model_calls = completion.model_calls;
                turn.actions = completion.actions;
                turn.repairs = completion.repairs;
                turn.usage = completion.usage;
                Ok(Some(index))
            }
            _ => Ok(None),
        }
    }

    /// Copies a changed request record onto the action that caused it, and returns the index of
    /// that action's turn. Requests without a causing action change nothing.
    pub fn link_request(&mut self, record: &RequestRecord) -> Result<Option<usize>, SessionError> {
        let Some(action_id) = &record.causation_id else {
            return Ok(None);
        };
        let unknown = || {
            SessionError::InvalidHistory(format!(
                "{} was caused by unknown action {action_id}",
                record.request_id
            ))
        };
        let index = self
            .action_turns
            .get(action_id)
            .copied()
            .ok_or_else(unknown)?;
        let action =
            find_action(&mut self.conversation.turns[index], action_id).ok_or_else(unknown)?;
        action.request_id = Some(record.request_id.clone());
        action.state = record.status.as_str().into();
        action.result = (!record.status.is_outstanding()).then(|| request_result(record));
        Ok(Some(index))
    }

    fn turn_index(&self, event: &SessionEvent) -> Result<usize, SessionError> {
        let turn_id = event.turn_id.as_deref().unwrap_or_default();
        self.turn_positions.get(turn_id).copied().ok_or_else(|| {
            SessionError::InvalidHistory(format!(
                "{} ({:?}) belongs to no started turn",
                event.event_id, event.event_type
            ))
        })
    }
}

fn stored_payload<T: serde::de::DeserializeOwned>(event: &SessionEvent) -> Result<T, SessionError> {
    serde_json::from_value(event.payload.clone()).map_err(|error| {
        SessionError::InvalidHistory(format!(
            "{} ({:?}) has an invalid payload: {error}",
            event.event_id, event.event_type
        ))
    })
}

fn find_action<'a>(turn: &'a mut TurnRecord, action_id: &str) -> Option<&'a mut ActionCard> {
    turn.messages
        .iter_mut()
        .flat_map(|message| &mut message.actions)
        .find(|action| action.action_id == action_id)
}

fn parse_args<T: serde::de::DeserializeOwned>(value: &Json) -> Result<T, AgentError> {
    serde_json::from_value(value.clone())
        .map_err(|error| AgentError::new("invalid_arguments", error.to_string()))
}

/// Maps broker failures to error codes. The code decides what the turn does next: `cancelled`
/// and `session_history` end it, while the others are returned to the model as action errors.
/// Applies the journal events the projection has not seen yet, and returns its current view.
fn catch_up(
    journal: &SessionJournal,
    session_id: &str,
    projection: &Mutex<ProjectionState>,
    policies: &BTreeMap<String, ContextPolicy>,
) -> Result<Arc<SessionProjection>, AgentError> {
    let mut projection = projection
        .lock()
        .map_err(|_| AgentError::new("internal", "projection lock poisoned"))?;
    let events = journal
        .shared_history(session_id, projection.last_sequence() + 1)
        .map_err(journal_error)?;
    for event in &events {
        projection.apply(event, policies).map_err(journal_error)?;
    }
    Ok(projection.view())
}

fn publish_error(error: PublishError) -> AgentError {
    let code = match &error {
        PublishError::Invalid(_) => "invalid_arguments",
        PublishError::Closed | PublishError::Cancelled => "cancelled",
        PublishError::TimedOut => "host_timeout",
        PublishError::Session(error) => return journal_error(error.clone()),
        _ => "host_unavailable",
    };
    AgentError::new(code, error.to_string())
}

/// A turn whose history cannot be recorded must stop rather than continue unrecorded.
fn journal_error(error: SessionError) -> AgentError {
    AgentError::new("session_history", error.to_string())
}

fn inspection(error: crate::event::EventError) -> AgentError {
    AgentError::new("inspection", error.to_string())
}

/// Only a malformed response (`invalid_response`) is repairable. Every other failure is `model`
/// and ends the turn; the error class stays in `details` so provider status can be derived.
fn model_error(error: ModelError) -> AgentError {
    AgentError {
        code: if error.class == ModelErrorClass::InvalidResponse {
            "invalid_response"
        } else {
            "model"
        }
        .into(),
        message: error.to_string(),
        details: Some(json!(error)),
    }
}

/// Runs a synchronous provider call and turns a panic into an `internal` error.
fn guarded<T>(operation: impl FnOnce() -> T) -> Result<T, AgentError> {
    catch_unwind(AssertUnwindSafe(operation))
        .map_err(|_| AgentError::new("internal", "agent/provider panicked"))
}

/// Polls `future` with panic containment: a panic during any poll resolves the future with an
/// internal error instead of unwinding into the event loop.
async fn guarded_future<T, F>(future: F) -> Result<T, AgentError>
where
    F: Future<Output = Result<T, AgentError>>,
{
    let mut future = Box::pin(future);
    std::future::poll_fn(move |cx| {
        catch_unwind(AssertUnwindSafe(|| future.as_mut().poll(cx))).unwrap_or_else(|_| {
            Poll::Ready(Err(AgentError::new("internal", "agent/provider panicked")))
        })
    })
    .await
}

fn scope(session: &str) -> EventScope {
    EventScope {
        session: Some(session.into()),
        ..EventScope::default()
    }
}

fn lifecycle(name: &str, summary: Json) -> (EventData, Option<Json>) {
    (
        EventData::Lifecycle {
            name: name.into(),
            summary,
        },
        None,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::broker::{RequestRecord, RequestStatus};
    use crate::capability::CapabilityDescriptor;
    use crate::context::{
        CONTEXT_SCHEMA_VERSION, ContextManifest, OperationAggregate, SessionOverview, event_ranges,
    };
    use crate::model::ToolCall;
    use crate::time::Timestamp;
    use serde_json::Value as Json;

    use crate::session::event_id_for;

    #[test]
    fn large_aggregate_keeps_provenance_without_consuming_model_budget() {
        let source_event_ids: Vec<_> = (1..=10_000).map(event_id_for).collect();
        let aggregate = OperationAggregate {
            capability_id: "test.echo".into(),
            policy: ContextPolicy::Aggregate,
            invocation_count: 5_000,
            completed_count: 4_999,
            failed_count: 1,
            other_count: 0,
            latest_request_id: "request_5000".into(),
            latest_status: RequestStatus::Completed,
            latest_result: Some(json!({"text": "last"})),
            source_event_ids: source_event_ids.clone(),
        };
        let limits = AgentLimits {
            max_context_tokens: 16_000,
            ..AgentLimits::default()
        };
        assert!(serde_json::to_vec(&aggregate).unwrap().len() > limits.max_context_tokens * 4);
        let timestamp = Timestamp::from_unix_ms(1_000);
        let pending = RequestRecord {
            request_id: "request_pending".into(),
            session_id: "session_test".into(),
            turn_id: Some("turn_2".into()),
            capability_id: "test.echo".into(),
            capability_version: "1".into(),
            input: json!({}),
            correlation_id: "turn_2".into(),
            causation_id: None,
            status: RequestStatus::Running,
            host_operation_id: None,
            approval_message: None,
            progress: None,
            output: None,
            error: None,
            cancel_reason: None,
            late: false,
            created_at: timestamp,
            deadline: timestamp,
            updated_at: timestamp,
        };
        let mut snapshot = ContextSnapshot {
            instructions: "test instructions".into(),
            capabilities: vec![CapabilityDescriptor {
                id: "test.echo".into(),
                version: "1".into(),
                description: "Echo test data".into(),
                input_schema: json!({"type": "object"}),
                ..CapabilityDescriptor::default()
            }],
            session_memory: Arc::new(SessionProjection {
                session_id: "session_test".into(),
                last_sequence: 10_000,
                overview: SessionOverview {
                    turn_count: 2,
                    completed_turn_count: 1,
                    failed_turn_count: 0,
                    active_turn_ids: vec!["turn_2".into()],
                    request_count: 5_001,
                    unresolved_request_count: 1,
                    latest_user_request: None,
                },
                turns: Vec::new(),
                operation_aggregates: vec![aggregate],
                unresolved_requests: Vec::new(),
                event_index: Vec::new(),
                checkpoint: None,
                identifier_turns: Default::default(),
            }),
            recent_messages: vec![Message::User {
                text: "current request".into(),
            }],
            relevant_operations: Vec::new(),
            pending_requests: vec![pending],
            manifest: ContextManifest {
                context_id: "context_1".into(),
                session_id: "session_test".into(),
                included_event_ranges: Vec::new(),
                summary_ids: Vec::new(),
                capability_catalogue_version: 1,
                estimated_input_tokens: 0,
                context_schema_version: CONTEXT_SCHEMA_VERSION,
            },
        };
        let policies = BTreeMap::from([("test.echo".to_owned(), ContextPolicy::Aggregate)]);
        let budget = ContextBudgetState::default();
        let (included, summary_ids) =
            select_operation_context(&mut snapshot, 256, &limits, &budget, &policies).unwrap();
        assert_eq!(included, source_event_ids);
        assert_eq!(event_ranges(&included), vec![[1, 10_000]]);
        assert_eq!(summary_ids, vec!["operation_aggregate_test.echo"]);
        let messages = snapshot.messages();
        assert!(
            MessageSize::of(&messages)
                .unwrap()
                .fits(256, &limits, &budget)
        );
        let Message::System { text } = &messages[0] else {
            panic!("system message expected");
        };
        for expected in [
            "test instructions",
            "Echo test data",
            "request_pending",
            "2 turns, 1 completed",
        ] {
            assert!(text.contains(expected), "{expected}: {text}");
        }
        let operation: Json = serde_json::from_str(
            text.split_once("\nDeterministic operation history: ")
                .unwrap()
                .1,
        )
        .unwrap();
        assert_eq!(
            operation,
            json!({
                "capability_id": "test.echo",
                "policy": "aggregate",
                "invocation_count": 5_000,
                "completed_count": 4_999,
                "failed_count": 1,
                "other_count": 0,
                "latest_request_id": "request_5000",
                "latest_status": "completed",
                "latest_result": {"text": "last"},
            })
        );
        assert!(!text.contains("source_event_ids"));
        assert!(!text.contains(&event_id_for(1)));
    }

    #[test]
    fn context_accepts_complete_tool_pairs_and_rejects_orphans() {
        let calls = vec![
            ToolCall {
                id: "call_1".into(),
                name: "test__one".into(),
                arguments: json!({}),
            },
            ToolCall {
                id: "call_2".into(),
                name: "test__two".into(),
                arguments: json!({}),
            },
        ];
        let valid = vec![
            Message::System {
                text: "instructions".into(),
            },
            Message::Assistant {
                text: String::new(),
                reasoning: String::new(),
                tool_calls: calls,
            },
            Message::Tool {
                call_id: "call_1".into(),
                result: json!({"ok": true}),
            },
            Message::Tool {
                call_id: "call_2".into(),
                result: json!({"ok": true}),
            },
            Message::Assistant {
                text: "done".into(),
                reasoning: String::new(),
                tool_calls: vec![],
            },
        ];
        assert!(tool_pairs_are_complete(&valid));
        assert!(!tool_pairs_are_complete(&valid[..3]));
    }

    #[test]
    fn message_size_matches_the_serialized_array() {
        let messages = [
            Message::System {
                text: "instructions".into(),
            },
            Message::User {
                text: "hello \"quoted\"".into(),
            },
            Message::Tool {
                call_id: "call_1".into(),
                result: json!({"ok": true}),
            },
        ];
        let budget = ContextBudgetState::default();
        for count in 0..=messages.len() {
            let serialized = serde_json::to_vec(&messages[..count]).unwrap().len();
            let size = MessageSize::of(&messages[..count]).unwrap();
            assert_eq!(size.array_bytes(), serialized);
            assert_eq!(size.tokens(7, &budget), (serialized + 7).div_ceil(4));
        }
    }

    #[test]
    fn context_budget_calibrates_ratio_from_usage_and_shrinks_cap() {
        let budget = ContextBudgetState::default();
        assert_eq!(budget.estimate_tokens(400), 100);
        // Simulate denser CJK/JSON text where 400 bytes took 200 tokens (2.0 bytes/token).
        for _ in 0..10 {
            budget.record_usage(400, 200);
        }
        assert!(budget.estimate_tokens(400) >= 180);
        budget.shrink_cap(2_000);
        let limits = AgentLimits {
            max_context_tokens: 10_000,
            reserved_output_tokens: 0,
            ..AgentLimits::default()
        };
        assert_eq!(budget.effective_input_tokens(&limits), 1_500);
    }

    #[test]
    fn prune_tool_outputs_replaces_older_large_results_before_newest_group() {
        let mut messages = vec![
            Message::User { text: "go".into() },
            Message::Tool {
                call_id: "old".into(),
                result: json!({"data": "a".repeat(2_000)}),
            },
            Message::Assistant {
                text: String::new(),
                reasoning: String::new(),
                tool_calls: vec![],
            },
            Message::Tool {
                call_id: "recent".into(),
                result: json!({"data": "b".repeat(2_000)}),
            },
        ];
        assert!(prune_tool_outputs(&mut messages, 1_500));
        let Message::Tool { result: old, .. } = &messages[1] else {
            panic!("expected tool message");
        };
        let Message::Tool { result: recent, .. } = &messages[3] else {
            panic!("expected tool message");
        };
        assert_eq!(old["pruned"], true);
        assert!(recent.get("pruned").is_none());
    }
}
