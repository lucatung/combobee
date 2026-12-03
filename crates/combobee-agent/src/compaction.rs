//! Rolling compaction: a checkpoint standing in for the oldest completed turns in model context.
//!
//! Covered turns stay in the history; only what the model sees changes. A checkpoint is due when
//! the last model call's estimated input reaches
//! [`AgentLimits::compaction_threshold_percent`](crate::agent::AgentLimits::compaction_threshold_percent)
//! of [`AgentLimits::effective_input_tokens`](crate::agent::AgentLimits::effective_input_tokens).
//! A due checkpoint is always recorded: an unusable provider summary falls back to a deterministic
//! one.

use std::collections::BTreeSet;

use serde::Deserialize;
use serde_json::{Value as Json, json};

use crate::agent::{AgentLimits, TurnStatus};
use crate::cancellation::Cancellation;
use crate::capability::ResourceRef;
use crate::context::{
    CheckpointMemory, CompactionCheckpoint, CompactionMethod, SessionProjection, TurnSummary,
};
use crate::model::{GenerationSettings, Message, ModelEvent, ModelProvider, ModelRequest, Usage};
use crate::session::sequence_of_event_id;

const INSTRUCTIONS: &str = "You maintain the memory of a long-running assistant session. The input \
JSON has previous_memory (the earlier memory, or null) and turns (completed turns, oldest first). \
Write the memory that replaces the previous memory and these turns. Reply with only one JSON object \
with exactly these keys: \"summary\" (a string keeping the facts, decisions, and user goals that later \
turns may need), \"open_items\" (an array of strings for unfinished work and unanswered questions), \
and \"resources\" (an array of {\"kind\", \"id\", \"scope\"} objects copied exactly from the input; \
scope may be null). Do not invent resources.";

/// The turns one checkpoint will cover, and what the summarizer is given.
pub(crate) struct Plan {
    checkpoint_id: String,
    turns: Vec<TurnSummary>,
    covered_through_sequence: u64,
    previous: Option<CheckpointMemory>,
    resources: BTreeSet<ResourceRef>,
    input: Json,
}

/// Whether a checkpoint is due, given the estimated input of the last model call.
pub(crate) fn is_due(estimated_tokens: usize, limits: &AgentLimits) -> bool {
    let budget = limits.effective_input_tokens();
    let threshold = usize::from(limits.compaction_threshold_percent);
    estimated_tokens.saturating_mul(100) >= budget.saturating_mul(threshold)
}

/// Chooses the oldest completed turns that are not yet covered, up to the summarizer's input
/// budget. Returns `None` when no turn can be covered.
///
/// The covered run stops before a turn that is still running, before `newest_turn_id`, and
/// before any turn that has events inside the range it covers. So a checkpoint never hides
/// events of a turn that is still open.
pub(crate) fn plan(
    view: &SessionProjection,
    newest_turn_id: &str,
    limits: &AgentLimits,
) -> Option<Plan> {
    let previous = view
        .checkpoint
        .as_ref()
        .map(|checkpoint| checkpoint.memory.clone());
    let covered_before = view
        .checkpoint
        .as_ref()
        .map(|checkpoint| checkpoint.covered_through_sequence);
    let open: Vec<&TurnSummary> = view
        .turns
        .iter()
        .filter(|turn| covered_before.is_none_or(|through| turn.source_sequence > through))
        .collect();
    let budget = limits.effective_input_tokens().saturating_mul(2);
    let mut used = serde_json::to_string(&previous).map_or(0, |text| text.len());
    let mut count = 0;
    for turn in &open {
        if turn.status == TurnStatus::Running || turn.turn_id == newest_turn_id {
            break;
        }
        let size = turn_input(turn).to_string().len();
        if used + size > budget {
            break;
        }
        used += size;
        count += 1;
    }
    let covered_through_sequence = loop {
        let through = open[..count]
            .iter()
            .map(|turn| turn.source_sequence)
            .max()?;
        if open[count..]
            .iter()
            .all(|turn| first_sequence(turn) > through)
        {
            break through;
        }
        count -= 1;
    };
    let turns: Vec<TurnSummary> = open[..count].iter().map(|turn| (*turn).clone()).collect();
    let checkpoint_id = format!("checkpoint_{}", turns.last()?.turn_id);
    let covered_ids: BTreeSet<&str> = turns.iter().map(|turn| turn.turn_id.as_str()).collect();
    let mut resources: BTreeSet<ResourceRef> = previous
        .iter()
        .flat_map(|memory| memory.resources.iter().cloned())
        .collect();
    resources.extend(
        view.event_index
            .iter()
            .filter(|reference| {
                reference
                    .turn_id
                    .as_deref()
                    .is_some_and(|turn_id| covered_ids.contains(turn_id))
            })
            .flat_map(|reference| reference.resources.iter().cloned()),
    );
    let input = json!({
        "previous_memory": previous,
        "turns": turns.iter().map(turn_input).collect::<Vec<_>>(),
    });
    Some(Plan {
        checkpoint_id,
        turns,
        covered_through_sequence,
        previous,
        resources,
        input,
    })
}

/// Asks the session's provider for the memory and returns the checkpoint to record. Never fails:
/// a reply that is missing, malformed, or invalid gives a deterministic checkpoint instead.
pub(crate) async fn summarize(
    provider: &dyn ModelProvider,
    model: &str,
    plan: Plan,
    limits: &AgentLimits,
    cancellation: Cancellation,
) -> CompactionCheckpoint {
    let reply = request_summary(provider, model, &plan, limits, cancellation).await;
    let accepted = reply
        .as_ref()
        .and_then(|(text, _)| parse_reply(text, &plan, limits));
    let (method, memory, usage) = match (accepted, reply) {
        (Some(memory), Some((_, usage))) => (CompactionMethod::Model, memory, usage),
        _ => (
            CompactionMethod::Deterministic,
            deterministic(&plan, limits),
            None,
        ),
    };
    CompactionCheckpoint {
        checkpoint_id: plan.checkpoint_id,
        method,
        covered_turn_ids: plan.turns.iter().map(|turn| turn.turn_id.clone()).collect(),
        covered_through_sequence: plan.covered_through_sequence,
        memory,
        usage,
    }
}

async fn request_summary(
    provider: &dyn ModelProvider,
    model: &str,
    plan: &Plan,
    limits: &AgentLimits,
    cancellation: Cancellation,
) -> Option<(String, Option<Usage>)> {
    let request = ModelRequest {
        model: model.to_owned(),
        messages: vec![
            Message::System {
                text: INSTRUCTIONS.to_owned(),
            },
            Message::User {
                text: plan.input.to_string(),
            },
        ],
        tools: Vec::new(),
        generation: GenerationSettings {
            temperature: Some(0.0),
            max_output_tokens: None,
        },
        cancellation,
        timeout: limits.request_timeout,
    };
    let mut stream = provider.stream(request).ok()?;
    loop {
        match std::future::poll_fn(|cx| stream.poll_next(cx)).await {
            Some(Ok(ModelEvent::Finished(response))) => {
                return Some((response.text, response.usage));
            }
            Some(Ok(_)) => {}
            Some(Err(_)) | None => return None,
        }
    }
}

#[derive(Deserialize)]
struct RawMemory {
    summary: String,
    #[serde(default)]
    open_items: Vec<String>,
    #[serde(default)]
    resources: Vec<ResourceRef>,
}

fn parse_reply(text: &str, plan: &Plan, limits: &AgentLimits) -> Option<CheckpointMemory> {
    let raw: RawMemory = serde_json::from_str(strip_code_fence(text.trim())).ok()?;
    if raw.summary.trim().is_empty() {
        return None;
    }
    let resources = raw
        .resources
        .into_iter()
        .filter(|resource| plan.resources.contains(resource))
        .collect();
    let mut memory = CheckpointMemory {
        summary: raw.summary,
        open_items: raw.open_items,
        resources,
    };
    trim_to_fit(&mut memory, limits);
    (!memory.summary.trim().is_empty() && fits(&memory, limits)).then_some(memory)
}

fn trim_to_fit(memory: &mut CheckpointMemory, limits: &AgentLimits) {
    while !fits(memory, limits) {
        if memory.open_items.pop().is_some() {
            continue;
        }
        if memory.resources.pop().is_some() {
            continue;
        }
        let length = memory.summary.chars().count();
        if length == 0 {
            break;
        }
        memory.summary = memory.summary.chars().take(length * 3 / 4).collect();
    }
}

fn strip_code_fence(text: &str) -> &str {
    text.strip_prefix("```json")
        .or_else(|| text.strip_prefix("```"))
        .and_then(|inner| inner.strip_suffix("```"))
        .map_or(text, |inner| inner.trim())
}

/// Without a model: the previous summary, then one line per covered turn, shortened and trimmed
/// until the memory fits. Open items from the previous memory are not carried forward.
fn deterministic(plan: &Plan, limits: &AgentLimits) -> CheckpointMemory {
    let mut summary = plan
        .previous
        .as_ref()
        .map_or_else(String::new, |memory| memory.summary.clone());
    for turn in &plan.turns {
        if !summary.is_empty() {
            summary.push(' ');
        }
        let request: String = turn.user_request.chars().take(160).collect();
        summary.push_str(&format!(
            "Turn {} ({:?}): {request}",
            turn.turn_id, turn.status
        ));
    }
    let mut memory = CheckpointMemory {
        summary,
        open_items: Vec::new(),
        resources: plan.resources.iter().cloned().collect(),
    };
    trim_to_fit(&mut memory, limits);
    memory
}

fn fits(memory: &CheckpointMemory, limits: &AgentLimits) -> bool {
    serde_json::to_vec(memory).is_ok_and(|bytes| bytes.len() <= limits.effective_input_tokens())
}

fn turn_input(turn: &TurnSummary) -> Json {
    json!({
        "turn_id": turn.turn_id,
        "status": turn.status,
        "user_request": turn.user_request,
        "assistant_replies": turn.assistant_replies,
        "actions": turn.actions,
    })
}

/// A turn whose first event cannot be read counts as starting at zero, so it blocks the cut
/// instead of being passed over.
fn first_sequence(turn: &TurnSummary) -> u64 {
    turn.source_event_ids
        .first()
        .and_then(|event_id| sequence_of_event_id(event_id))
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn limits(max_context_tokens: usize) -> AgentLimits {
        AgentLimits {
            max_context_tokens,
            reserved_output_tokens: 0,
            ..AgentLimits::default()
        }
    }

    fn plan_with(resources: &[ResourceRef]) -> Plan {
        Plan {
            checkpoint_id: "checkpoint_turn_1".into(),
            turns: Vec::new(),
            covered_through_sequence: 0,
            previous: None,
            resources: resources.iter().cloned().collect(),
            input: Json::Null,
        }
    }

    fn cloud() -> ResourceRef {
        ResourceRef {
            kind: "point_cloud".into(),
            id: "cloud_1".into(),
            scope: None,
        }
    }

    #[test]
    fn a_valid_reply_is_accepted_and_code_fences_are_stripped() {
        let plan = plan_with(&[cloud()]);
        let reply = "```json\n{\"summary\": \"Asked about cloud_1.\", \"open_items\": [], \
            \"resources\": [{\"kind\": \"point_cloud\", \"id\": \"cloud_1\", \"scope\": null}]}\n```";

        let memory = parse_reply(reply, &plan, &limits(10_000)).unwrap();

        assert_eq!(memory.summary, "Asked about cloud_1.");
        assert_eq!(memory.resources, vec![cloud()]);
    }

    #[test]
    fn forgiving_parsing_tolerates_extra_fields_defaults_missing_arrays_and_filters_foreign_resources()
     {
        let plan = plan_with(&[cloud()]);
        let limits = limits(10_000);

        let unknown = r#"{"summary": "s", "open_items": [], "resources": [], "extra": 1}"#;
        let parsed = parse_reply(unknown, &plan, &limits).unwrap();
        assert_eq!(parsed.summary, "s");

        let missing = r#"{"summary": "s"}"#;
        let parsed = parse_reply(missing, &plan, &limits).unwrap();
        assert_eq!(parsed.summary, "s");
        assert!(parsed.open_items.is_empty());
        assert!(parsed.resources.is_empty());

        let foreign = r#"{"summary": "s", "open_items": [], "resources": [
            {"kind": "point_cloud", "id": "cloud_1", "scope": null},
            {"kind": "point_cloud", "id": "cloud_9", "scope": null}]}"#;
        let parsed = parse_reply(foreign, &plan, &limits).unwrap();
        assert_eq!(parsed.resources, vec![cloud()]);

        for invalid in [
            r#"{"summary": " ", "open_items": [], "resources": []}"#,
            "not json",
        ] {
            assert!(parse_reply(invalid, &plan, &limits).is_none(), "{invalid}");
        }
    }

    #[test]
    fn oversized_replies_are_trimmed_to_fit() {
        let plan = plan_with(&[]);
        let reply = format!(
            r#"{{"summary": "{}", "open_items": [], "resources": []}}"#,
            "x".repeat(500)
        );
        let limit = limits(100);
        let parsed = parse_reply(&reply, &plan, &limit).unwrap();
        assert!(fits(&parsed, &limit));
        assert!(!parsed.summary.is_empty());
    }

    #[test]
    fn the_deterministic_memory_fits_the_limit_however_small() {
        let mut plan = plan_with(&[cloud()]);
        plan.previous = Some(CheckpointMemory {
            summary: "earlier ".repeat(200),
            open_items: vec!["left open".into()],
            resources: vec![cloud()],
        });
        plan.turns = vec![TurnSummary {
            summary_id: "turn_summary_turn_1".into(),
            turn_id: "turn_1".into(),
            source_sequence: 4,
            status: TurnStatus::Succeeded,
            user_request: "a question ".repeat(40),
            assistant_replies: vec!["an answer".into()],
            actions: Vec::new(),
            source_event_ids: Vec::new(),
            message_event_ids: Vec::new(),
            search_text: String::new(),
        }];

        for max in [60, 120, 400] {
            let memory = deterministic(&plan, &limits(max));
            assert!(fits(&memory, &limits(max)), "limit {max}: {memory:?}");
        }
    }

    #[test]
    fn checkpoints_are_due_at_three_quarters_of_the_budget() {
        assert!(!is_due(749, &limits(1_000)));
        assert!(is_due(750, &limits(1_000)));
    }
}
