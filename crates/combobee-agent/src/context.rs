//! Rebuildable session memory and the bounded context sent with each model call.
//!
//! The history in [`crate::session`] records what happened, the [`SessionProjection`] summarizes it
//! one event at a time and can be rebuilt from it, and the [`ContextSnapshot`] is the bounded view
//! chosen for one model call. Limits bound what is sent to the model, never what is kept; a current
//! turn that cannot fit fails with `context_budget` rather than being truncated.

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet};
use std::mem;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::Value as Json;

use crate::agent::{ConversationReplay, TurnRecord, TurnStatus};
use crate::broker::{RequestRecord, RequestReplay, RequestStatus};
use crate::capability::{CapabilityDescriptor, ContextPolicy, ResourceRef};
use crate::model::{Message, Usage};
use crate::session::{SessionError, SessionEvent, SessionEventType, sequence_of_event_id};
use crate::time::Timestamp;

/// Version of the [`ContextManifest`] layout, recorded in every manifest.
pub const CONTEXT_SCHEMA_VERSION: u32 = 2;

/// A summary of a session derived from its event history.
///
/// It is never the source of truth: it can always be rebuilt from the history, so it holds
/// references back to the events (`source_event_ids`) rather than replacing them.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SessionProjection {
    pub session_id: String,
    /// Sequence of the newest event covered, or 0 when the history is empty.
    pub last_sequence: u64,
    pub overview: SessionOverview,
    /// Summaries of every turn, in the order the turns started.
    pub turns: Vec<TurnSummary>,
    /// One entry per capability that has been requested, ordered by capability ID.
    pub operation_aggregates: Vec<OperationAggregate>,
    /// Requests that still await the host, or ended timed out or indeterminate, in publication
    /// order.
    pub unresolved_requests: Vec<UnresolvedRequest>,
    /// One entry per history event, in sequence order.
    pub event_index: Vec<HistoricalEventRef>,
    /// The newest checkpoint, which stands in for the turns it covers. Its turns stay in `turns`.
    pub checkpoint: Option<CompactionCheckpoint>,
    /// Lookup from lowercased identifier to the turns that mention it, built from `event_index`
    /// as it grows. It is not serialized, so a projection read back from JSON has none.
    #[serde(skip)]
    pub(crate) identifier_turns: IdentifierIndex,
}

/// Maps each lowercased identifier, from events that belong to a turn, to those turns.
#[derive(Clone, Debug, Default)]
pub(crate) struct IdentifierIndex {
    turns: BTreeMap<String, BTreeSet<String>>,
    /// Byte length of the longest indexed identifier, which bounds how far a query is searched.
    longest: usize,
}

impl IdentifierIndex {
    fn insert(&mut self, identifier: &str, turn_id: &str) {
        if identifier.is_empty() {
            return;
        }
        let identifier = identifier.to_lowercase();
        self.longest = self.longest.max(identifier.len());
        self.turns
            .entry(identifier)
            .or_default()
            .insert(turn_id.to_owned());
    }
}

impl SessionProjection {
    /// Derives a projection by replaying `events`, which must be the complete history in sequence
    /// order. `policies` maps capability IDs to their [`ContextPolicy`]; a capability missing from it
    /// (for example one removed from the catalogue since) is treated as [`ContextPolicy::Detailed`].
    /// Fails if the history is malformed.
    pub fn from_history<E: Borrow<SessionEvent>>(
        session_id: &str,
        events: &[E],
        policies: &BTreeMap<String, ContextPolicy>,
    ) -> Result<Self, SessionError> {
        let mut state = ProjectionState::new(session_id);
        for event in events {
            state.apply(event.borrow(), policies)?;
        }
        Ok(state.into_parts().0)
    }

    /// Returns the IDs of turns whose events mention an identifier that appears in `query`.
    ///
    /// Identifiers are event, turn, request, host operation, capability, capability version,
    /// and resource reference fields. Matching is
    /// case-insensitive and only on whole identifiers (see `contains_identifier`), so
    /// `request_1` does not match a query that says `request_10`. This is exact lookup, not
    /// fuzzy search; ranking by lexical similarity happens when context is selected.
    pub fn retrieve_turn_ids(&self, query: &str) -> std::collections::BTreeSet<String> {
        let query = query.to_lowercase();
        let index = &self.identifier_turns;
        let mut turn_ids = std::collections::BTreeSet::new();
        for (start, _) in query.char_indices() {
            if identifier_continues(query[..start].chars().rev()) {
                continue;
            }
            let ends = query[start..]
                .char_indices()
                .map(|(offset, character)| start + offset + character.len_utf8())
                .take_while(|end| end - start <= index.longest);
            for end in ends {
                if let Some(turns) = index.turns.get(&query[start..end])
                    && !identifier_continues(query[end..].chars())
                {
                    turn_ids.extend(turns.iter().cloned());
                }
            }
        }
        turn_ids
    }

    /// Appends `reference` to the event index and records its identifiers for retrieval.
    pub(crate) fn push_event_ref(&mut self, reference: HistoricalEventRef) {
        if let Some(turn_id) = reference.turn_id.as_deref() {
            let identities = [
                Some(reference.event_id.as_str()),
                reference.turn_id.as_deref(),
                reference.request_id.as_deref(),
                reference.host_operation_id.as_deref(),
                reference.capability_id.as_deref(),
                reference.capability_version.as_deref(),
            ];
            for identifier in identities.into_iter().flatten() {
                self.identifier_turns.insert(identifier, turn_id);
            }
            for resource in &reference.resources {
                self.identifier_turns.insert(&resource.id, turn_id);
                self.identifier_turns.insert(&resource.kind, turn_id);
                if let Some(scope) = &resource.scope {
                    self.identifier_turns.insert(scope, turn_id);
                }
            }
        }
        self.event_index.push(reference);
    }

    /// Returns the indexed events that satisfy every set field of `query`, in sequence order.
    pub fn retrieve_events(&self, query: &EventQuery) -> Vec<&HistoricalEventRef> {
        self.event_index
            .iter()
            .filter(|reference| {
                (query.event_types.is_empty() || query.event_types.contains(&reference.event_type))
                    && query.sequence_range.is_none_or(|[start, end]| {
                        start <= reference.sequence && reference.sequence <= end
                    })
                    && query.timestamp_range.is_none_or(|[start, end]| {
                        start <= reference.timestamp && reference.timestamp <= end
                    })
                    && query
                        .turn_id
                        .as_ref()
                        .is_none_or(|turn_id| reference.turn_id.as_ref() == Some(turn_id))
                    && query
                        .request_id
                        .as_ref()
                        .is_none_or(|request_id| reference.request_id.as_ref() == Some(request_id))
                    && query.host_operation_id.as_ref().is_none_or(|operation_id| {
                        reference.host_operation_id.as_ref() == Some(operation_id)
                    })
                    && query.capability_id.as_ref().is_none_or(|capability_id| {
                        reference.capability_id.as_ref() == Some(capability_id)
                    })
                    && query.capability_version.as_ref().is_none_or(|version| {
                        reference.capability_version.as_ref() == Some(version)
                    })
                    && query
                        .resource_ref
                        .as_ref()
                        .is_none_or(|resource| reference.resources.contains(resource))
            })
            .collect()
    }
}

/// Counts and the latest user request of a session, for a compact view of its state.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SessionOverview {
    pub turn_count: usize,
    pub completed_turn_count: usize,
    /// Turns that ended failed, cancelled, timed out, or over budget.
    pub failed_turn_count: usize,
    /// Turns that are still running.
    pub active_turn_ids: Vec<String>,
    pub request_count: usize,
    pub unresolved_request_count: usize,
    pub latest_user_request: Option<ProvenancedText>,
}

/// Text together with the history events it was taken from.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProvenancedText {
    pub content: String,
    pub source_event_ids: Vec<String>,
}

/// A deterministic, rebuildable summary of one turn.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TurnSummary {
    /// Derived from the turn ID, so the same history always yields the same ID.
    pub summary_id: String,
    pub turn_id: String,
    /// Sequence of the newest event in the turn, not counting context manifests.
    pub source_sequence: u64,
    pub status: TurnStatus,
    /// Empty if the turn has no user message.
    pub user_request: String,
    pub assistant_replies: Vec<String>,
    /// One JSON object per action, with `name`, `arguments` (a bounded summary), `state`, and
    /// `result`.
    pub actions: Vec<serde_json::Value>,
    pub source_event_ids: Vec<String>,
    /// IDs of the user and assistant message events, in sequence order.
    #[serde(skip)]
    pub(crate) message_event_ids: Vec<String>,
    /// Lowercased text that lexical relevance is scored against.
    #[serde(skip)]
    pub(crate) search_text: String,
}

impl TurnSummary {
    fn from_record(turn: &TurnRecord) -> Self {
        let actions: Vec<_> = turn
            .messages
            .iter()
            .flat_map(|message| &message.actions)
            .map(|action| {
                serde_json::json!({
                    "name": action.name,
                    "arguments": action.arguments_summary,
                    "state": action.state,
                    "result": action.result,
                })
            })
            .collect();
        let user_request = turn
            .messages
            .iter()
            .find(|message| message.role == "user")
            .map_or_else(String::new, |message| message.text.clone());
        let assistant_replies: Vec<_> = turn
            .messages
            .iter()
            .filter(|message| message.role == "assistant")
            .map(|message| message.text.clone())
            .collect();
        let search_text = format!(
            "{} {} {}",
            user_request,
            assistant_replies.join(" "),
            serde_json::json!(actions)
        )
        .to_lowercase();
        Self {
            summary_id: format!("turn_summary_{}", turn.turn_id),
            turn_id: turn.turn_id.clone(),
            source_sequence: 0,
            status: turn.status,
            user_request,
            assistant_replies,
            actions,
            source_event_ids: Vec::new(),
            message_event_ids: Vec::new(),
            search_text,
        }
    }

    /// Only a plain question-and-answer turn is replayed word for word; anything involving actions
    /// or an unsuccessful end is replaced by a deterministic summary to save budget.
    pub(crate) fn renders_verbatim(&self) -> bool {
        self.status == TurnStatus::Succeeded
            && self.actions.is_empty()
            && self.assistant_replies.len() == 1
    }
}

/// What happened to the requests of one capability, used to give the model a compact view of
/// repeated operations according to the capability's [`ContextPolicy`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OperationAggregate {
    pub capability_id: String,
    pub policy: ContextPolicy,
    pub invocation_count: usize,
    pub completed_count: usize,
    /// Requests that ended failed, rejected, or cancelled.
    pub failed_count: usize,
    /// Every other request, including those still outstanding, timed out, or indeterminate.
    pub other_count: usize,
    /// The most recently published request.
    pub latest_request_id: String,
    pub latest_status: RequestStatus,
    /// The latest request's output, or its error if it has no output; `None` while neither exists.
    pub latest_result: Option<serde_json::Value>,
    pub source_event_ids: Vec<String>,
}

impl OperationAggregate {
    fn model_context(&self) -> Option<Json> {
        match self.policy {
            // No aggregate: these requests are visible only through the turns that get selected.
            ContextPolicy::Detailed => None,
            ContextPolicy::Aggregate => Some(serde_json::json!({
                "capability_id": self.capability_id,
                "policy": self.policy,
                "invocation_count": self.invocation_count,
                "completed_count": self.completed_count,
                "failed_count": self.failed_count,
                "other_count": self.other_count,
                "latest_request_id": self.latest_request_id,
                "latest_status": self.latest_status,
                "latest_result": self.latest_result,
            })),
            ContextPolicy::LatestState => Some(serde_json::json!({
                "capability_id": self.capability_id,
                "request_id": self.latest_request_id,
                "status": self.latest_status,
                "result": self.latest_result,
            })),
        }
    }
}

/// A request whose outcome is not settled for the model: it is still outstanding, timed out, or
/// indeterminate.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UnresolvedRequest {
    pub request_id: String,
    pub capability_id: String,
    pub status: RequestStatus,
    pub source_event_ids: Vec<String>,
}

/// Payload of a `ContextCompacted` event: memory that replaces the turns it covers in model
/// context. The covered events stay in the history.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompactionCheckpoint {
    /// Derived from the newest covered turn, which is unique per checkpoint.
    pub checkpoint_id: String,
    pub method: CompactionMethod,
    /// The covered turns, oldest first.
    pub covered_turn_ids: Vec<String>,
    /// Turns whose newest event is at or before this sequence are covered. Turns that are
    /// still open are never covered, so every later turn has all of its events after it.
    pub covered_through_sequence: u64,
    pub memory: CheckpointMemory,
    /// Usage the summarizer reported; `None` for deterministic checkpoints.
    pub usage: Option<Usage>,
}

/// How a checkpoint's memory was written.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CompactionMethod {
    /// Written by the session's model from the covered turns, then validated.
    Model,
    /// Written without a model, from the covered turns' own text.
    Deterministic,
}

/// The memory a checkpoint keeps in place of its turns. Its JSON form is the summarizer's reply.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct CheckpointMemory {
    pub summary: String,
    pub open_items: Vec<String>,
    /// Only references that appear in the covered turns or the previous memory.
    pub resources: Vec<ResourceRef>,
}

/// An index entry describing one history event, so events can be found without scanning payloads.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HistoricalEventRef {
    pub event_id: String,
    pub sequence: u64,
    pub timestamp: Timestamp,
    pub event_type: SessionEventType,
    pub turn_id: Option<String>,
    pub request_id: Option<String>,
    pub host_operation_id: Option<String>,
    /// Taken from the event payload, or recovered from the request's publication for lifecycle
    /// events that do not repeat it.
    pub capability_id: Option<String>,
    /// Recovered the same way as `capability_id`.
    pub capability_version: Option<String>,
    /// Resource references found anywhere in the payload, sorted and without duplicates.
    pub resources: Vec<ResourceRef>,
}

impl HistoricalEventRef {
    /// `request` supplies the capability identity that lifecycle events after publication do not
    /// repeat in their payload.
    fn from_event(event: &SessionEvent, request: Option<&RequestRecord>) -> Self {
        let mut resources = Vec::new();
        collect_resource_refs(&event.payload, &mut resources);
        resources.sort();
        resources.dedup();
        Self {
            event_id: event.event_id.clone(),
            sequence: event.sequence,
            timestamp: event.timestamp,
            event_type: event.event_type,
            turn_id: event.turn_id.clone(),
            request_id: event.request_id.clone(),
            host_operation_id: event.host_operation_id.clone(),
            capability_id: event
                .payload
                .get("capability_id")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned)
                .or_else(|| request.map(|request| request.capability_id.clone())),
            capability_version: event
                .payload
                .get("capability_version")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned)
                .or_else(|| request.map(|request| request.capability_version.clone())),
            resources,
        }
    }
}

/// Filter for [`SessionProjection::retrieve_events`]. An event must satisfy every field that is
/// set; unset fields (`None` or empty) match anything.
#[derive(Clone, Debug, Default)]
pub struct EventQuery {
    /// Matches any of the listed types.
    pub event_types: Vec<SessionEventType>,
    /// Inclusive `[start, end]` sequence numbers.
    pub sequence_range: Option<[u64; 2]>,
    /// Inclusive `[start, end]` timestamps.
    pub timestamp_range: Option<[Timestamp; 2]>,
    pub turn_id: Option<String>,
    pub request_id: Option<String>,
    pub host_operation_id: Option<String>,
    pub capability_id: Option<String>,
    pub capability_version: Option<String>,
    pub resource_ref: Option<ResourceRef>,
}

/// A record of what one model call's context was built from, saved in the session history.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ContextManifest {
    pub context_id: String,
    pub session_id: String,
    /// Inclusive `[first, last]` sequence ranges of the history events the context draws on,
    /// with adjacent sequences merged.
    pub included_event_ranges: Vec<[u64; 2]>,
    /// IDs of the summarised (not verbatim) turns and the operation aggregates that were included.
    pub summary_ids: Vec<String>,
    /// Version of the catalogue snapshot the turn runs against.
    pub capability_catalogue_version: u64,
    /// Estimated as serialized UTF-8 bytes divided by four, rounded up.
    pub estimated_input_tokens: usize,
    pub context_schema_version: u32,
}

/// Provider-neutral context for one model call, whose structured fields are rendered into
/// messages by [`messages`](ContextSnapshot::messages).
#[derive(Clone, Debug)]
pub struct ContextSnapshot {
    /// Host and session instructions plus the protocol rules.
    pub instructions: String,
    pub capabilities: Vec<CapabilityDescriptor>,
    pub session_memory: Arc<SessionProjection>,
    /// The turn history selected for this call, ending with the current turn's messages.
    pub recent_messages: Vec<Message>,
    /// Operation aggregates chosen to fit the budget. Only capabilities whose policy is not
    /// [`ContextPolicy::Detailed`] reach the model.
    pub relevant_operations: Vec<OperationAggregate>,
    pub pending_requests: Vec<RequestRecord>,
    pub manifest: ContextManifest,
}

impl ContextSnapshot {
    /// Renders the snapshot as model messages: one system message holding the instructions,
    /// catalogue, pending requests, overview, and operation aggregates, followed by
    /// [`recent_messages`](Self::recent_messages).
    pub fn messages(&self) -> Vec<Message> {
        std::iter::once(self.system_message())
            .chain(self.recent_messages.iter().cloned())
            .collect()
    }

    pub(crate) fn system_message(&self) -> Message {
        let catalogue: Vec<_> = self
            .capabilities
            .iter()
            .map(|descriptor| {
                serde_json::json!({
                    "id": descriptor.id,
                    "version": descriptor.version,
                    "description": descriptor.description,
                    "tool_name": descriptor.id.replace('.', "__"),
                })
            })
            .collect();
        let pending: Vec<_> = self.pending_requests.iter().map(request_summary).collect();
        let overview = &self.session_memory.overview;
        let mut system = format!(
            "{}\nCatalogue: {}\nPending requests: {}\n\
             Session overview: {} turns, {} completed, {} unsuccessful, {} capability requests, \
             {} unresolved requests, {} active turns.",
            self.instructions,
            serde_json::json!(catalogue),
            serde_json::json!(pending),
            overview.turn_count,
            overview.completed_turn_count,
            overview.failed_turn_count,
            overview.request_count,
            overview.unresolved_request_count,
            overview.active_turn_ids.len(),
        );
        let operations: Vec<_> = self
            .relevant_operations
            .iter()
            .filter_map(OperationAggregate::model_context)
            .map(|operation| operation.to_string())
            .collect();
        if !operations.is_empty() {
            system.push_str("\nDeterministic operation history: ");
            system.push_str(&operations.join("; "));
        }
        if let Some(checkpoint) = &self.session_memory.checkpoint {
            system.push_str(&format!(
                "\nCompacted memory of turns through sequence {}: {}",
                checkpoint.covered_through_sequence,
                serde_json::json!(checkpoint.memory),
            ));
        }
        Message::System { text: system }
    }
}

/// A session's projection, kept current one event at a time. Each new event updates only the parts
/// it touches, so catching up costs time proportional to the new events, not to the whole history.
///
/// The projection is shared as an [`Arc`]: taking a view is cheap, and an update copies the
/// projection only while an earlier view is still alive.
#[derive(Clone, Debug)]
pub(crate) struct ProjectionState {
    view: Arc<SessionProjection>,
    requests: RequestReplay,
    conversation: ConversationReplay,
    /// Every event of each request, in sequence order.
    request_sources: BTreeMap<String, Vec<String>>,
}

impl ProjectionState {
    pub fn new(session_id: &str) -> Self {
        Self {
            view: Arc::new(SessionProjection {
                session_id: session_id.into(),
                last_sequence: 0,
                overview: SessionOverview {
                    turn_count: 0,
                    completed_turn_count: 0,
                    failed_turn_count: 0,
                    active_turn_ids: Vec::new(),
                    request_count: 0,
                    unresolved_request_count: 0,
                    latest_user_request: None,
                },
                turns: Vec::new(),
                operation_aggregates: Vec::new(),
                unresolved_requests: Vec::new(),
                event_index: Vec::new(),
                checkpoint: None,
                identifier_turns: IdentifierIndex::default(),
            }),
            requests: RequestReplay::new(session_id),
            conversation: ConversationReplay::new(session_id),
            request_sources: BTreeMap::new(),
        }
    }

    pub fn last_sequence(&self) -> u64 {
        self.view.last_sequence
    }

    pub fn view(&self) -> Arc<SessionProjection> {
        Arc::clone(&self.view)
    }

    pub fn into_parts(self) -> (SessionProjection, Vec<RequestRecord>) {
        (
            Arc::unwrap_or_clone(self.view),
            self.requests.into_records(),
        )
    }

    /// Applies the next event, which must follow the last applied one in sequence order.
    /// `policies` maps capability IDs to their [`ContextPolicy`]; a capability missing from it is
    /// [`ContextPolicy::Detailed`]. An error means the history is malformed, and the projection
    /// may then be partly updated.
    pub fn apply(
        &mut self,
        event: &SessionEvent,
        policies: &BTreeMap<String, ContextPolicy>,
    ) -> Result<(), SessionError> {
        let request = self.requests.apply(event)?;
        let turn = self.conversation.apply(event)?;
        let linked = match request {
            Some(update) => self
                .conversation
                .link_request(&self.requests.records()[update.index])?,
            None => None,
        };
        let view = Arc::make_mut(&mut self.view);
        for index in [turn, linked].into_iter().flatten() {
            sync_turn(view, index, &self.conversation.turns()[index]);
        }
        if let Some(update) = request {
            let record = &self.requests.records()[update.index];
            update_aggregate(view, record, update.previous, policies);
            sync_unresolved(view, record, &self.requests, &self.request_sources);
            view.overview.request_count = self.requests.records().len();
        }
        if let Some(turn_id) = &event.turn_id
            && event.event_type != SessionEventType::ContextManifestCreated
            && let Some(index) = self.conversation.turn_position(turn_id)
            && let Some(summary) = view.turns.get_mut(index)
        {
            summary.source_event_ids.push(event.event_id.clone());
            summary.source_sequence = event.sequence;
            if matches!(
                event.event_type,
                SessionEventType::UserMessage | SessionEventType::AssistantMessage
            ) {
                summary.message_event_ids.push(event.event_id.clone());
            }
        }
        if let Some(request_id) = &event.request_id {
            self.request_sources
                .entry(request_id.clone())
                .or_default()
                .push(event.event_id.clone());
            if let Some(index) = self.requests.position(request_id) {
                let capability_id = &self.requests.records()[index].capability_id;
                aggregate_mut(view, capability_id, policies)
                    .source_event_ids
                    .push(event.event_id.clone());
            }
            if let Ok(index) = unresolved_position(view, &self.requests, request_id) {
                view.unresolved_requests[index]
                    .source_event_ids
                    .push(event.event_id.clone());
            }
        }
        let request_record = event
            .request_id
            .as_deref()
            .and_then(|request_id| self.requests.position(request_id))
            .map(|index| &self.requests.records()[index]);
        if event.event_type == SessionEventType::ContextCompacted {
            view.checkpoint = Some(
                serde_json::from_value(event.payload.clone())
                    .map_err(|error| SessionError::InvalidHistory(error.to_string()))?,
            );
        }
        view.push_event_ref(HistoricalEventRef::from_event(event, request_record));
        if event.event_type == SessionEventType::UserMessage {
            let latest = event
                .turn_id
                .as_deref()
                .and_then(|turn_id| self.conversation.turn_position(turn_id))
                .map(|index| ProvenancedText {
                    content: view.turns[index].user_request.clone(),
                    source_event_ids: vec![event.event_id.clone()],
                });
            view.overview.latest_user_request = latest;
        }
        view.last_sequence = event.sequence;
        Ok(())
    }
}

// Replaces the summary of the turn at `index`, or adds it when the turn is new. The provenance
// collected so far is kept, and the overview counts change only when the status does.
fn sync_turn(view: &mut SessionProjection, index: usize, record: &TurnRecord) {
    let mut summary = TurnSummary::from_record(record);
    let previous = view.turns.get_mut(index).map(|existing| {
        summary.source_event_ids = mem::take(&mut existing.source_event_ids);
        summary.message_event_ids = mem::take(&mut existing.message_event_ids);
        summary.source_sequence = existing.source_sequence;
        existing.status
    });
    match view.turns.get_mut(index) {
        Some(slot) => *slot = summary,
        None => view.turns.push(summary),
    }
    let overview = &mut view.overview;
    if previous.is_none() {
        overview.turn_count += 1;
    }
    if previous != Some(record.status) {
        if previous == Some(TurnStatus::Succeeded) {
            overview.completed_turn_count -= 1;
        }
        if previous.is_some_and(ended_unsuccessfully) {
            overview.failed_turn_count -= 1;
        }
        if previous == Some(TurnStatus::Running) {
            overview
                .active_turn_ids
                .retain(|turn_id| *turn_id != record.turn_id);
        }
        if record.status == TurnStatus::Succeeded {
            overview.completed_turn_count += 1;
        }
        if ended_unsuccessfully(record.status) {
            overview.failed_turn_count += 1;
        }
        if record.status == TurnStatus::Running {
            overview.active_turn_ids.push(record.turn_id.clone());
        }
    }
}

fn ended_unsuccessfully(status: TurnStatus) -> bool {
    matches!(
        status,
        TurnStatus::Failed
            | TurnStatus::Cancelled
            | TurnStatus::TimedOut
            | TurnStatus::BudgetExceeded
    )
}

fn aggregate_mut<'a>(
    view: &'a mut SessionProjection,
    capability_id: &str,
    policies: &BTreeMap<String, ContextPolicy>,
) -> &'a mut OperationAggregate {
    let index = match view
        .operation_aggregates
        .binary_search_by(|aggregate| aggregate.capability_id.as_str().cmp(capability_id))
    {
        Ok(index) => index,
        Err(index) => {
            view.operation_aggregates.insert(
                index,
                OperationAggregate {
                    capability_id: capability_id.into(),
                    policy: policies
                        .get(capability_id)
                        .copied()
                        .unwrap_or(ContextPolicy::Detailed),
                    invocation_count: 0,
                    completed_count: 0,
                    failed_count: 0,
                    other_count: 0,
                    latest_request_id: String::new(),
                    latest_status: RequestStatus::Published,
                    latest_result: None,
                    source_event_ids: Vec::new(),
                },
            );
            index
        }
    };
    &mut view.operation_aggregates[index]
}

// `previous` is the status before this change, or `None` when the record was just published.
fn update_aggregate(
    view: &mut SessionProjection,
    record: &RequestRecord,
    previous: Option<RequestStatus>,
    policies: &BTreeMap<String, ContextPolicy>,
) {
    let aggregate = aggregate_mut(view, &record.capability_id, policies);
    match previous {
        Some(previous) => *outcome_count(aggregate, previous) -= 1,
        None => {
            aggregate.invocation_count += 1;
            aggregate.latest_request_id = record.request_id.clone();
        }
    }
    *outcome_count(aggregate, record.status) += 1;
    if aggregate.latest_request_id == record.request_id {
        aggregate.latest_status = record.status;
        aggregate.latest_result = record
            .output
            .clone()
            .or_else(|| record.error.as_ref().map(|error| serde_json::json!(error)));
    }
}

fn outcome_count(aggregate: &mut OperationAggregate, status: RequestStatus) -> &mut usize {
    match status {
        RequestStatus::Completed => &mut aggregate.completed_count,
        RequestStatus::Failed | RequestStatus::Rejected | RequestStatus::Cancelled => {
            &mut aggregate.failed_count
        }
        _ => &mut aggregate.other_count,
    }
}

// Requests stay in publication order, so the unresolved list is ordered by request position.
fn unresolved_position(
    view: &SessionProjection,
    requests: &RequestReplay,
    request_id: &str,
) -> Result<usize, usize> {
    let position = requests.position(request_id).unwrap_or_default();
    view.unresolved_requests
        .binary_search_by_key(&position, |entry| {
            requests.position(&entry.request_id).unwrap_or_default()
        })
}

// Timed-out and indeterminate requests are no longer outstanding, but the model must still be told
// their outcome is unknown.
fn sync_unresolved(
    view: &mut SessionProjection,
    record: &RequestRecord,
    requests: &RequestReplay,
    request_sources: &BTreeMap<String, Vec<String>>,
) {
    let wanted = record.status.is_outstanding()
        || matches!(
            record.status,
            RequestStatus::Indeterminate | RequestStatus::TimedOut
        );
    match (
        unresolved_position(view, requests, &record.request_id),
        wanted,
    ) {
        (Ok(index), true) => view.unresolved_requests[index].status = record.status,
        (Ok(index), false) => {
            view.unresolved_requests.remove(index);
        }
        (Err(index), true) => view.unresolved_requests.insert(
            index,
            UnresolvedRequest {
                request_id: record.request_id.clone(),
                capability_id: record.capability_id.clone(),
                status: record.status,
                source_event_ids: request_sources
                    .get(&record.request_id)
                    .cloned()
                    .unwrap_or_default(),
            },
        ),
        (Err(_), false) => {}
    }
    view.overview.unresolved_request_count = view.unresolved_requests.len();
}

pub(crate) fn request_summary(record: &RequestRecord) -> Json {
    serde_json::json!({
        "request_id": record.request_id, "capability_id": record.capability_id,
        "status": record.status, "progress": record.progress,
        "approval_message": record.approval_message,
    })
}

/// Collapses the sequence numbers of the events whose IDs are in `included_ids` into inclusive
/// `[first, last]` ranges, merging runs of adjacent sequences.
pub(crate) fn event_ranges(included_ids: &[String]) -> Vec<[u64; 2]> {
    let mut sequences: Vec<u64> = included_ids
        .iter()
        .filter_map(|event_id| sequence_of_event_id(event_id))
        .collect();
    sequences.sort_unstable();
    sequences.dedup();
    let mut ranges: Vec<[u64; 2]> = Vec::new();
    for sequence in sequences {
        if let Some(last) = ranges.last_mut()
            && last[1].saturating_add(1) == sequence
        {
            last[1] = sequence;
        } else {
            ranges.push([sequence, sequence]);
        }
    }
    ranges
}

// Payloads are opaque host JSON, so a resource reference is recognised by its shape: any object
// with string `kind` and `id` fields, at any depth.
fn collect_resource_refs(value: &Json, resources: &mut Vec<ResourceRef>) {
    match value {
        Json::Object(object) => {
            if let (Some(kind), Some(id)) = (
                object.get("kind").and_then(Json::as_str),
                object.get("id").and_then(Json::as_str),
            ) {
                resources.push(ResourceRef {
                    kind: kind.to_owned(),
                    id: id.to_owned(),
                    scope: object
                        .get("scope")
                        .and_then(Json::as_str)
                        .map(str::to_owned),
                });
            }
            for value in object.values() {
                collect_resource_refs(value, resources);
            }
        }
        Json::Array(values) => {
            for value in values {
                collect_resource_refs(value, resources);
            }
        }
        _ => {}
    }
}

// Whether the text next to a match extends it into a longer identifier. `characters` starts at
// the character adjacent to the match and moves away from it.
fn identifier_continues(mut characters: impl Iterator<Item = char>) -> bool {
    let is_word = |character: char| character.is_alphanumeric() || matches!(character, '_' | '-');
    match characters.next() {
        Some(character) if is_word(character) => true,
        // A trailing separator can be sentence punctuation rather than part of an ID.
        Some('.' | ':' | '/') => characters.next().is_some_and(is_word),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn structured_event_queries_filter_by_identity_and_range() {
        let resource = ResourceRef {
            kind: "point_cloud".into(),
            id: "cloud_3".into(),
            scope: Some("project_7".into()),
        };
        let mut projection = SessionProjection {
            session_id: "session_test".into(),
            last_sequence: 12,
            overview: SessionOverview {
                turn_count: 1,
                completed_turn_count: 1,
                failed_turn_count: 0,
                active_turn_ids: Vec::new(),
                request_count: 1,
                unresolved_request_count: 0,
                latest_user_request: None,
            },
            turns: Vec::new(),
            operation_aggregates: Vec::new(),
            unresolved_requests: Vec::new(),
            event_index: Vec::new(),
            checkpoint: None,
            identifier_turns: IdentifierIndex::default(),
        };
        projection.push_event_ref(HistoricalEventRef {
            event_id: "event_12".into(),
            sequence: 12,
            timestamp: Timestamp::from_unix_ms(1_000),
            event_type: SessionEventType::CapabilityRequestPublished,
            turn_id: Some("turn_2".into()),
            request_id: Some("request_5".into()),
            host_operation_id: Some("host_op_9".into()),
            capability_id: Some("viewer.crop".into()),
            capability_version: Some("2".into()),
            resources: vec![resource.clone()],
        });
        let query = EventQuery {
            event_types: vec![SessionEventType::CapabilityRequestPublished],
            sequence_range: Some([10, 12]),
            timestamp_range: Some([Timestamp::from_unix_ms(900), Timestamp::from_unix_ms(1_100)]),
            turn_id: Some("turn_2".into()),
            request_id: Some("request_5".into()),
            host_operation_id: Some("host_op_9".into()),
            capability_id: Some("viewer.crop".into()),
            capability_version: Some("2".into()),
            resource_ref: Some(resource),
        };

        assert_eq!(projection.retrieve_events(&query).len(), 1);
        assert_eq!(
            projection.retrieve_turn_ids("request_5 from project_7"),
            std::collections::BTreeSet::from(["turn_2".into()])
        );
        for query in [
            "request_5",
            "Check REQUEST_5.",
            "(event_12)",
            "turn_2?",
            "host_op_9",
            "viewer.crop",
            "cloud_3",
        ] {
            assert_eq!(
                projection.retrieve_turn_ids(query),
                std::collections::BTreeSet::from(["turn_2".into()]),
                "{query}"
            );
        }
        for query in [
            "",
            "request_50",
            "request_5_extra",
            "event_120",
            "turn_20",
            "host_op_90",
            "viewer.crop.extra",
            "cloud_30",
            "project_70",
        ] {
            assert!(projection.retrieve_turn_ids(query).is_empty(), "{query}");
        }
        let mut outside_range = query;
        outside_range.sequence_range = Some([13, 14]);
        assert!(projection.retrieve_events(&outside_range).is_empty());
    }

    // The linear scan that the identifier index replaced. It is the reference for the index.
    fn scan_turn_ids(
        projection: &SessionProjection,
        query: &str,
    ) -> std::collections::BTreeSet<String> {
        let query = query.to_lowercase();
        projection
            .event_index
            .iter()
            .filter(|reference| {
                let identities = [
                    Some(reference.event_id.as_str()),
                    reference.turn_id.as_deref(),
                    reference.request_id.as_deref(),
                    reference.host_operation_id.as_deref(),
                    reference.capability_id.as_deref(),
                    reference.capability_version.as_deref(),
                ];
                let identity_matches = identities
                    .into_iter()
                    .flatten()
                    .any(|value| contains_identifier(&query, value));
                let resource_matches = reference.resources.iter().any(|resource| {
                    contains_identifier(&query, &resource.id)
                        || contains_identifier(&query, &resource.kind)
                        || resource
                            .scope
                            .as_ref()
                            .is_some_and(|scope| contains_identifier(&query, scope))
                });
                identity_matches || resource_matches
            })
            .filter_map(|reference| reference.turn_id.clone())
            .collect()
    }

    fn contains_identifier(query: &str, value: &str) -> bool {
        if value.is_empty() {
            return false;
        }
        let value = value.to_lowercase();
        query.match_indices(&value).any(|(start, matched)| {
            !identifier_continues(query[..start].chars().rev())
                && !identifier_continues(query[start + matched.len()..].chars())
        })
    }

    #[test]
    fn identifier_index_matches_the_linear_scan() {
        let reference = |sequence: u64, turn_id: Option<&str>, request_id: &str, resource: &str| {
            HistoricalEventRef {
                event_id: crate::session::event_id_for(sequence),
                sequence,
                timestamp: Timestamp::from_unix_ms(1_000),
                event_type: SessionEventType::CapabilityRequestPublished,
                turn_id: turn_id.map(str::to_owned),
                request_id: Some(request_id.into()),
                host_operation_id: Some("Host_Op_1".into()),
                capability_id: Some("viewer.crop".into()),
                capability_version: Some("2".into()),
                resources: vec![ResourceRef {
                    kind: "point_cloud".into(),
                    id: resource.into(),
                    scope: Some("project_7".into()),
                }],
            }
        };
        let mut projection = SessionProjection {
            session_id: "session_test".into(),
            last_sequence: 4,
            overview: SessionOverview {
                turn_count: 0,
                completed_turn_count: 0,
                failed_turn_count: 0,
                active_turn_ids: Vec::new(),
                request_count: 0,
                unresolved_request_count: 0,
                latest_user_request: None,
            },
            turns: Vec::new(),
            operation_aggregates: Vec::new(),
            unresolved_requests: Vec::new(),
            event_index: Vec::new(),
            checkpoint: None,
            identifier_turns: IdentifierIndex::default(),
        };
        projection.push_event_ref(reference(1, Some("turn_1"), "request_1", "cloud_1.ply"));
        projection.push_event_ref(reference(2, Some("turn_10"), "request_10", "cloud_1"));
        projection.push_event_ref(reference(3, None, "request_2", "cloud_2"));
        projection.push_event_ref(reference(4, Some("turn_1"), "my-request_1", "é_cloud"));

        let vocabulary = [
            "request_1",
            "request_10",
            "turn_1",
            "turn_10",
            "host_op_1",
            "viewer.crop",
            "viewer",
            "cloud_1.ply",
            "cloud_1",
            "project_7",
            "é_cloud",
            "event_1",
            "request_2",
            "rEQUEST_1",
            "my-request_1",
            "project",
            ".",
            ":",
            "/",
            " ",
            "(",
            "?",
            "é",
            "_",
        ];
        let mut queries = vec![String::new()];
        for first in vocabulary {
            queries.push(first.to_owned());
            for second in vocabulary {
                queries.push(format!("{first}{second}"));
                for third in vocabulary {
                    queries.push(format!("{first} {second}{third}"));
                }
            }
        }
        for query in &queries {
            assert_eq!(
                projection.retrieve_turn_ids(query),
                scan_turn_ids(&projection, query),
                "{query:?}"
            );
        }
    }

    use serde_json::json;

    fn turn_event(
        sequence: u64,
        event_type: SessionEventType,
        turn_id: &str,
        payload: Json,
    ) -> SessionEvent {
        SessionEvent {
            event_id: crate::session::event_id_for(sequence),
            session_id: "session_test".into(),
            sequence,
            timestamp: Timestamp::from_unix_ms(1_000),
            event_type,
            schema_version: 1,
            turn_id: Some(turn_id.into()),
            request_id: None,
            host_operation_id: None,
            correlation_id: Some(turn_id.into()),
            causation_id: None,
            payload,
        }
    }

    #[test]
    fn a_view_taken_mid_history_keeps_its_contents_as_later_events_apply() {
        let completion = json!({
            "status": TurnStatus::Succeeded,
            "error": null,
            "model_calls": 1,
            "actions": 0,
            "repairs": 0,
            "usage": crate::model::Usage::default(),
        });
        let events = [
            turn_event(1, SessionEventType::TurnStarted, "turn_1", json!({})),
            turn_event(
                2,
                SessionEventType::UserMessage,
                "turn_1",
                json!({"message_id": "turn_1_user", "content": "first question"}),
            ),
            turn_event(
                3,
                SessionEventType::AssistantMessage,
                "turn_1",
                json!({"message_id": "turn_1_assistant_1", "content": "first answer", "completed": true}),
            ),
            turn_event(4, SessionEventType::TurnCompleted, "turn_1", completion),
            turn_event(5, SessionEventType::TurnStarted, "turn_2", json!({})),
            turn_event(
                6,
                SessionEventType::UserMessage,
                "turn_2",
                json!({"message_id": "turn_2_user", "content": "second question"}),
            ),
        ];
        let policies = BTreeMap::new();
        let mut state = ProjectionState::new("session_test");
        for event in &events[..4] {
            state.apply(event, &policies).unwrap();
        }
        let early = state.view();
        for event in &events[4..] {
            state.apply(event, &policies).unwrap();
        }

        let expected_early =
            SessionProjection::from_history("session_test", &events[..4], &policies).unwrap();
        let expected_late =
            SessionProjection::from_history("session_test", &events, &policies).unwrap();
        assert_eq!(
            serde_json::to_value(&*early).unwrap(),
            serde_json::to_value(&expected_early).unwrap()
        );
        assert_eq!(
            serde_json::to_value(&*state.view()).unwrap(),
            serde_json::to_value(&expected_late).unwrap()
        );
        assert_eq!(early.turns.len(), 1);
        assert_eq!(state.view().turns.len(), 2);
        assert_eq!(state.view().overview.active_turn_ids, vec!["turn_2"]);
        assert_eq!(
            state
                .view()
                .overview
                .latest_user_request
                .as_ref()
                .map(|text| text.content.as_str()),
            Some("second question")
        );
    }
}
