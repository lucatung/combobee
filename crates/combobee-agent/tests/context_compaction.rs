mod common;

use std::sync::{Arc, Mutex};

use combobee_agent::agent::TurnStatus;
use combobee_agent::broker::HostReport;
use combobee_agent::model::{
    Message, ModelError, ModelErrorClass, ModelProvider, ModelRequest, ModelResponse, ModelStream,
    Script, ScriptedProvider,
};
use combobee_agent::queue::HostEvent;
use combobee_agent::runtime::Runtime;
use combobee_agent::session::SessionEventType;
use common::{action, config, outcome_within, recv_within, reply, runtime, turn, wait_until};
use serde_json::{Value as Json, json};

/// Answers the summarizer's requests with `summary` and every other request with a plain reply.
struct Summarizer {
    summary: String,
    requests: Mutex<Vec<ModelRequest>>,
}

impl Summarizer {
    fn new(summary: &str) -> Arc<Self> {
        Arc::new(Self {
            summary: summary.into(),
            requests: Mutex::new(Vec::new()),
        })
    }

    fn turn_requests(&self) -> Vec<ModelRequest> {
        self.requests
            .lock()
            .unwrap()
            .iter()
            .filter(|request| !is_summary(request))
            .cloned()
            .collect()
    }

    fn summary_requests(&self) -> Vec<ModelRequest> {
        self.requests
            .lock()
            .unwrap()
            .iter()
            .filter(|request| is_summary(request))
            .cloned()
            .collect()
    }
}

fn is_summary(request: &ModelRequest) -> bool {
    matches!(request.messages.first(), Some(Message::System { text }) if text.contains("maintain the memory"))
}

impl ModelProvider for Summarizer {
    fn id(&self) -> &str {
        "summarizer"
    }

    fn stream(&self, request: ModelRequest) -> Result<Box<dyn ModelStream>, ModelError> {
        let text = if is_summary(&request) {
            self.summary.clone()
        } else {
            "reply".to_owned()
        };
        self.requests.lock().unwrap().push(request.clone());
        ScriptedProvider::new([Script::response(ModelResponse {
            text,
            finish_reason: "stop".into(),
            ..ModelResponse::default()
        })])
        .stream(request)
    }
}

fn session(runtime: &Runtime, provider: Arc<Summarizer>) -> String {
    let mut config = config(provider);
    config.limits.max_context_tokens = 2_000;
    runtime.create_session(config).unwrap()
}

fn run_turn(runtime: &Runtime, session_id: &str, text: &str) {
    let handle = runtime.start_turn(turn(session_id, text)).unwrap();
    let outcome = outcome_within(&handle).unwrap();
    assert_eq!(outcome.status, TurnStatus::Succeeded);
}

fn long_text(marker: &str) -> String {
    format!("{marker} {}", "details ".repeat(200))
}

fn checkpoints(runtime: &Runtime, session_id: &str) -> Vec<Json> {
    runtime
        .inspector()
        .session_history(session_id, 1)
        .unwrap()
        .events
        .into_iter()
        .filter(|event| event.event_type == SessionEventType::ContextCompacted)
        .map(|event| event.payload)
        .collect()
}

/// Runs enough long turns to make a checkpoint due, then one more turn whose context can be
/// inspected once the checkpoint is recorded.
fn run_until_compacted(runtime: &Runtime, session_id: &str) -> Json {
    run_turn(runtime, session_id, &long_text("FIRST_TURN"));
    for index in 2..=4 {
        run_turn(runtime, session_id, &long_text(&format!("TURN_{index}")));
    }
    wait_until(|| !checkpoints(runtime, session_id).is_empty());
    checkpoints(runtime, session_id).remove(0)
}

#[test]
fn a_due_checkpoint_replaces_the_oldest_turns_in_later_context() {
    let summarizer = Summarizer::new(
        r#"{"summary": "SUMMARY_MARKER", "open_items": ["follow up"], "resources": []}"#,
    );
    let runtime = runtime();
    let session_id = session(&runtime, summarizer.clone());

    let checkpoint = run_until_compacted(&runtime, &session_id);
    assert_eq!(checkpoint["method"], "model");
    assert_eq!(checkpoint["memory"]["summary"], "SUMMARY_MARKER");
    assert!(
        checkpoint["covered_turn_ids"]
            .as_array()
            .unwrap()
            .contains(&Json::from("turn_1")),
        "the oldest turn is covered first: {checkpoint}"
    );
    let summary = summarizer.summary_requests();
    assert!(!summary.is_empty());
    assert!(summary.iter().all(|request| request.tools.is_empty()));

    run_turn(&runtime, &session_id, "after compaction");
    let latest = summarizer.turn_requests().pop().unwrap();
    let context = serde_json::to_string(&latest.messages).unwrap();
    assert!(context.contains("SUMMARY_MARKER"), "{context}");
    assert!(context.contains("after compaction"), "{context}");
    assert!(!context.contains("FIRST_TURN"), "{context}");
}

#[test]
fn an_invalid_reply_falls_back_to_a_deterministic_checkpoint() {
    let summarizer = Summarizer::new("this is not json");
    let runtime = runtime();
    let session_id = session(&runtime, summarizer.clone());

    let checkpoint = run_until_compacted(&runtime, &session_id);
    assert_eq!(checkpoint["method"], "deterministic");
    assert!(checkpoint["usage"].is_null());
    assert!(
        checkpoint["memory"]["summary"]
            .as_str()
            .unwrap()
            .contains("Turn turn_1"),
        "{checkpoint}"
    );

    run_turn(&runtime, &session_id, "after compaction");
    let latest = summarizer.turn_requests().pop().unwrap();
    let Some(Message::System { text }) = latest.messages.first() else {
        panic!("system message expected");
    };
    assert!(
        text.contains("Compacted memory of turns through sequence"),
        "{text}"
    );
}

#[test]
fn intra_turn_tool_pruning_keeps_long_tool_turn_within_budget() {
    let runtime = runtime();
    let provider = Arc::new(ScriptedProvider::new([
        action("call_1", "test__echo", json!({"text": "step 1"})),
        action("call_2", "test__echo", json!({"text": "step 2"})),
        reply("finished both steps"),
    ]));
    let mut cfg = config(provider.clone());
    cfg.limits.max_context_tokens = 1_400;
    cfg.limits.reserved_output_tokens = 0;
    let session_id = runtime.create_session(cfg).unwrap();

    let handle = runtime
        .start_turn(turn(&session_id, "run two big tools"))
        .unwrap();
    let queue = runtime.host_event_queue();
    for step in 1..=2 {
        let HostEvent::Request(request) = recv_within(&queue).unwrap() else {
            panic!("expected request publication");
        };
        runtime
            .report(
                &request.key(),
                HostReport::Completed {
                    output: json!({"step": step, "payload": "x".repeat(3_500)}),
                },
            )
            .unwrap();
    }
    let outcome = outcome_within(&handle).unwrap();
    assert_eq!(outcome.status, TurnStatus::Succeeded);
    assert_eq!(outcome.text, "finished both steps");

    let requests = provider.requests().unwrap();
    let final_context = serde_json::to_string(&requests.last().unwrap().messages).unwrap();
    assert!(final_context.contains("\"pruned\":true"), "{final_context}");
}

#[test]
fn context_overflow_error_triggers_budget_shrink_and_retry() {
    let runtime = runtime();
    let provider = Arc::new(ScriptedProvider::new([
        action("call_1", "test__echo", json!({"text": "step 1"})),
        Script {
            events: vec![Err(ModelError::new(
                ModelErrorClass::InvalidRequest,
                "This model's maximum context length is 1024 tokens",
                false,
            ))],
            delay: std::time::Duration::ZERO,
        },
        reply("recovered after pruning"),
    ]));
    let mut cfg = config(provider.clone());
    cfg.limits.max_context_tokens = 8_000;
    cfg.limits.reserved_output_tokens = 0;
    let session_id = runtime.create_session(cfg).unwrap();

    let handle = runtime
        .start_turn(turn(&session_id, "overflow test"))
        .unwrap();
    let queue = runtime.host_event_queue();
    let HostEvent::Request(request) = recv_within(&queue).unwrap() else {
        panic!("expected request publication");
    };
    runtime
        .report(
            &request.key(),
            HostReport::Completed {
                output: json!({"payload": "y".repeat(4_000)}),
            },
        )
        .unwrap();

    let outcome = outcome_within(&handle).unwrap();
    assert_eq!(outcome.status, TurnStatus::Succeeded);
    assert_eq!(outcome.text, "recovered after pruning");
    let requests = provider.requests().unwrap();
    assert_eq!(requests.len(), 3);
    let retried_context = serde_json::to_string(&requests[2].messages).unwrap();
    assert!(
        retried_context.contains("\"pruned\":true"),
        "{retried_context}"
    );
}
