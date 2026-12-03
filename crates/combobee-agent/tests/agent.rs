mod common;

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use combobee_agent::agent::{SessionConfig, ToolCatalogue, TurnHandle, TurnOutcome, TurnStatus};
use combobee_agent::broker::{
    CancelReason, HostError, HostReport, Progress, RequestKey, RequestStatus,
};
use combobee_agent::cancellation::Cancellation;
use combobee_agent::capability::{Catalogue, ContextPolicy};
use combobee_agent::context::{EventQuery, SessionProjection};
use combobee_agent::event::{Delivery, Detail, EventData, RetentionSpec, Scope, Topic};
use combobee_agent::model::{
    Message, ModelError, ModelErrorClass, ModelEvent, ModelProvider, ModelRequest, ModelResponse,
    ModelStream, ProviderStatus, ReasoningReplay, Script, ScriptedProvider, ToolCall, Usage,
};
use combobee_agent::queue::HostEvent;
use combobee_agent::runtime::Runtime;
use combobee_agent::session::SessionEventType;
use serde_json::{Value as Json, json};

use common::{
    HOST_INSTRUCTIONS, SESSION_INSTRUCTIONS, WAIT_LIMIT, action, app, catalogue, config, echo,
    echo_descriptor, outcome_within, recv_within, reply, spec, turn, wait_until,
};

fn create_session(runtime: &Runtime, config: SessionConfig) -> String {
    runtime.create_session(config).unwrap()
}

fn run_turn(runtime: &Runtime, session_id: &str, text: &str) -> Arc<TurnOutcome> {
    let handle = runtime.start_turn(turn(session_id, text)).unwrap();
    outcome_within(&handle).unwrap()
}

fn next_request(runtime: &Runtime) -> combobee_agent::broker::CapabilityRequest {
    match recv_within(&runtime.host_event_queue()) {
        Some(HostEvent::Request(request)) => *request,
        other => panic!("expected a request, got {other:?}"),
    }
}

fn last_tool_result(request: &ModelRequest) -> Json {
    let Some(Message::Tool { result, .. }) = request.messages.last() else {
        panic!("tool result expected");
    };
    result.clone()
}

fn tool_names(request: &ModelRequest) -> Vec<String> {
    request.tools.iter().map(|tool| tool.name.clone()).collect()
}

fn request_status(runtime: &Runtime, session_id: &str, request_id: &str) -> RequestStatus {
    runtime
        .inspector()
        .request(&RequestKey::new(session_id, request_id))
        .unwrap()
        .value
        .status
}

/// Streams the given events, holding back the last one until released, so that a test can
/// observe the partial transcript deterministically.
struct GatedProvider {
    events: Mutex<Vec<ModelEvent>>,
    release: Cancellation,
}

impl ModelProvider for GatedProvider {
    fn id(&self) -> &str {
        "gated"
    }

    fn stream(&self, _: ModelRequest) -> Result<Box<dyn ModelStream>, ModelError> {
        Ok(Box::new(GatedStream {
            events: std::mem::take(&mut *self.events.lock().unwrap()).into(),
            release: self.release.clone(),
            wait: None,
        }))
    }
}

struct GatedStream {
    events: VecDeque<ModelEvent>,
    release: Cancellation,
    /// Held across polls so the release callback stays registered while parked.
    wait: Option<combobee_agent::cancellation::WaitCancelled>,
}

impl ModelStream for GatedStream {
    fn poll_next(
        &mut self,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Result<ModelEvent, ModelError>>> {
        use std::pin::Pin;
        use std::task::Poll;
        if !self.events.is_empty() && self.events.len() == 1 {
            let wait = self.wait.get_or_insert_with(|| self.release.cancelled());
            if Pin::new(wait).poll(cx).is_pending() {
                return Poll::Pending;
            }
        }
        self.events
            .pop_front()
            .map_or(Poll::Ready(None), |event| Poll::Ready(Some(Ok(event))))
    }
}

#[test]
fn streaming_reply_updates_partial_transcript_and_authoritative_final() {
    let (runtime, _) = app();
    let release = combobee_agent::cancellation::Cancellation::new();
    let provider = Arc::new(GatedProvider {
        events: Mutex::new(vec![
            ModelEvent::ReasoningDelta("checking".into()),
            ModelEvent::TextDelta("hel".into()),
            ModelEvent::TextDelta("lo".into()),
            ModelEvent::Finished(ModelResponse {
                text: "hello!".into(),
                reasoning: "checked".into(),
                finish_reason: "stop".into(),
                usage: Some(Usage {
                    input_tokens: 10,
                    output_tokens: 3,
                }),
                tool_calls: vec![],
            }),
        ]),
        release: release.clone(),
    });
    let session_id = create_session(&runtime, config(provider));
    let (mut subscription, snapshot) = runtime
        .inspector()
        .subscribe(spec(
            Scope::Session(session_id.clone()),
            &[Topic::Conversation, Topic::Model],
        ))
        .unwrap();
    assert!(snapshot.value.conversations[0].turns.is_empty());
    let handle = runtime.start_turn(turn(&session_id, "hello")).unwrap();
    assert!(!handle.is_finished());
    assert!(handle.try_outcome().is_none());
    loop {
        let delivery = subscription
            .recv_timeout(WAIT_LIMIT)
            .unwrap()
            .expect("expected text delta");
        if let Delivery::Event(event) = delivery
            && matches!(event.data, EventData::TextDelta { .. })
        {
            break;
        }
    }
    let partial = runtime
        .inspector()
        .conversation(&session_id)
        .unwrap()
        .value
        .turns[0]
        .messages
        .last()
        .unwrap()
        .clone();
    assert!(!partial.completed);
    assert_eq!(partial.reasoning, "checking");
    assert!(partial.text.starts_with("hel") && "hello".starts_with(&partial.text));

    release.cancel();
    let outcome = outcome_within(&handle).unwrap();
    assert!(handle.is_finished());
    assert!(handle.try_outcome().is_some());
    assert_eq!(outcome.status, TurnStatus::Succeeded);
    assert_eq!(outcome.text, "hello!");
    assert_eq!(outcome.usage.input_tokens, 10);
    let conversation = runtime.inspector().conversation(&session_id).unwrap().value;
    let message = conversation.turns[0].messages.last().unwrap();
    assert!(message.completed);
    assert_eq!(message.text, "hello!");
    assert_eq!(message.reasoning, "checked");
}

#[test]
fn the_model_request_includes_instructions_and_tools() {
    let (runtime, _) = app();
    let provider = Arc::new(ScriptedProvider::new([reply("hi")]));
    let session_id = create_session(&runtime, config(provider.clone()));
    run_turn(&runtime, &session_id, "hello");
    let requests = provider.requests().unwrap();
    let Message::System { text } = &requests[0].messages[0] else {
        panic!("system message")
    };
    assert!(text.contains(HOST_INSTRUCTIONS));
    assert!(text.contains(SESSION_INSTRUCTIONS));
    assert!(tool_names(&requests[0]).contains(&"test__echo".to_owned()));
    assert_eq!(
        runtime.check_provider(&session_id).unwrap(),
        Some(ProviderStatus::Ready)
    );
}

#[test]
fn instructions_are_sent_on_every_model_call_of_every_turn() {
    let (runtime, _) = app();
    // Turn 1 makes two model calls (a tool call then a reply); turn 2 makes one.
    let provider = Arc::new(ScriptedProvider::new([
        action("1", "test__echo", json!({"text": "first"})),
        reply("done first"),
        reply("done second"),
    ]));
    let session_id = create_session(&runtime, config(provider.clone()));
    run_turn(&runtime, &session_id, "echo");
    run_turn(&runtime, &session_id, "again");
    let requests = provider.requests().unwrap();
    assert_eq!(requests.len(), 3);
    for request in &requests {
        let Message::System { text } = &request.messages[0] else {
            panic!("system message expected");
        };
        assert!(
            text.contains(HOST_INSTRUCTIONS),
            "host instructions missing: {text}"
        );
        assert!(
            text.contains(SESSION_INSTRUCTIONS),
            "session instructions missing: {text}"
        );
    }
}

#[test]
fn tool_calls_publish_requests_and_return_host_outcomes() {
    let (runtime, host) = app();
    let provider = Arc::new(ScriptedProvider::new([
        action("1", "test__echo", json!({"text": "first"})),
        action("2", "test__echo", json!({"text": "second"})),
        reply("done"),
    ]));
    let session_id = create_session(&runtime, config(provider.clone()));
    let outcome = run_turn(&runtime, &session_id, "echo twice");
    assert_eq!(outcome.status, TurnStatus::Succeeded);
    assert_eq!(outcome.actions, 2);
    assert_eq!(host.count(), 2);
    let published = host.request(0);
    assert_eq!(published.capability_id, "test.echo");
    assert_eq!(published.turn_id.as_deref(), Some(outcome.turn_id.as_str()));
    assert_eq!(
        published.causation_id.as_deref(),
        Some(format!("{}_action_1", outcome.turn_id).as_str())
    );
    let records = runtime
        .inspector()
        .requests(Some(&session_id))
        .unwrap()
        .value;
    assert_eq!(records.len(), 2);
    assert!(
        records
            .iter()
            .all(|record| record.status == RequestStatus::Completed)
    );
    let requests = provider.requests().unwrap();
    let result = last_tool_result(&requests[1]);
    assert_eq!(result["output"]["text"], "first");
    assert_eq!(result["host_operation_id"], "op_request_1");
    let card = &runtime
        .inspector()
        .conversation(&session_id)
        .unwrap()
        .value
        .turns[0]
        .messages[1]
        .actions[0];
    assert_eq!(card.request_id.as_deref(), result["request_id"].as_str());
    assert_eq!(card.state, "completed");
}

/// A scripted provider that declares how much reasoning it wants replayed.
struct ReplayingProvider {
    scripted: ScriptedProvider,
    replay: ReasoningReplay,
}

impl ModelProvider for ReplayingProvider {
    fn id(&self) -> &str {
        "replaying"
    }

    fn stream(&self, request: ModelRequest) -> Result<Box<dyn ModelStream>, ModelError> {
        self.scripted.stream(request)
    }

    fn reasoning_replay(&self) -> ReasoningReplay {
        self.replay
    }
}

fn thinking(mut script: Script, reasoning: &str) -> Script {
    let Some(Ok(ModelEvent::Finished(response))) = script.events.last_mut() else {
        panic!("a finished response is expected");
    };
    response.reasoning = reasoning.into();
    script
}

fn replayed_requests(replay: ReasoningReplay) -> (Vec<ModelRequest>, String) {
    let (runtime, _) = app();
    let provider = Arc::new(ReplayingProvider {
        scripted: ScriptedProvider::new([
            thinking(echo(json!({"text": "first"})), "first thoughts"),
            thinking(reply("done"), "closing thoughts"),
            reply("second answer"),
        ]),
        replay,
    });
    let session_id = create_session(&runtime, config(provider.clone()));
    run_turn(&runtime, &session_id, "echo");
    run_turn(&runtime, &session_id, "again");
    let history = runtime
        .inspector()
        .session_history(&session_id, 1)
        .unwrap()
        .events;
    (
        provider.scripted.requests().unwrap(),
        serde_json::to_string(&history).unwrap(),
    )
}

fn assistant_reasoning(request: &ModelRequest) -> Vec<&str> {
    request
        .messages
        .iter()
        .filter_map(|message| match message {
            Message::Assistant { reasoning, .. } => Some(reasoning.as_str()),
            _ => None,
        })
        .collect()
}

#[test]
fn reasoning_is_replayed_within_a_turn_only_when_the_provider_wants_it() {
    for replay in [ReasoningReplay::Optional, ReasoningReplay::Required] {
        let (requests, history) = replayed_requests(replay);
        assert!(assistant_reasoning(&requests[0]).is_empty());
        assert_eq!(assistant_reasoning(&requests[1]), ["first thoughts"]);
        // Earlier turns are rebuilt from the session log, which never holds reasoning.
        assert!(
            assistant_reasoning(&requests[2])
                .iter()
                .all(|r| r.is_empty())
        );
        assert!(!history.contains("first thoughts"));
        assert!(!history.contains("closing thoughts"));
    }

    let (requests, _) = replayed_requests(ReasoningReplay::Never);
    assert!(
        requests
            .iter()
            .all(|request| assistant_reasoning(request).iter().all(|r| r.is_empty()))
    );
}

#[test]
fn invalid_proposals_are_repaired_without_reaching_the_host() {
    let (runtime, host) = app();
    let provider = Arc::new(ScriptedProvider::new([
        action("1", "test__echo", json!({"text": 5})),
        action("2", "test__missing", json!({"text": "unknown"})),
        reply("corrected"),
    ]));
    let session_id = create_session(&runtime, config(provider.clone()));
    let outcome = run_turn(&runtime, &session_id, "invalid");
    assert_eq!(outcome.status, TurnStatus::Succeeded);
    assert_eq!(outcome.repairs, 2);
    assert_eq!(host.count(), 0);
    let result = last_tool_result(&provider.requests().unwrap()[1]);
    assert_eq!(result["error"]["code"], "invalid_arguments");
    assert!(
        runtime
            .inspector()
            .requests(Some(&session_id))
            .unwrap()
            .value
            .is_empty()
    );
}

#[test]
fn host_rejections_reach_the_model_as_repairable_outcomes() {
    let (runtime, host) = app();
    let provider = Arc::new(ScriptedProvider::new([
        action("1", "test__echo", json!({"text": "x", "reject": true})),
        reply("the document is locked"),
    ]));
    let session_id = create_session(&runtime, config(provider.clone()));
    let outcome = run_turn(&runtime, &session_id, "edit");
    assert_eq!(outcome.status, TurnStatus::Succeeded);
    assert_eq!(outcome.repairs, 1);
    assert_eq!(host.count(), 1);
    let result = last_tool_result(&provider.requests().unwrap()[1]);
    assert_eq!(result["status"], "rejected");
    assert_eq!(result["error"]["code"], "not_applicable");
    assert_eq!(
        request_status(&runtime, &session_id, "request_1"),
        RequestStatus::Rejected
    );
}

#[test]
fn host_failures_reach_the_model_as_failed_results() {
    let runtime = common::runtime();
    let provider = Arc::new(ScriptedProvider::new([
        action("1", "test__echo", json!({"text": "a"})),
        reply("failed"),
    ]));
    let session_id = create_session(&runtime, config(provider.clone()));
    let handle = runtime.start_turn(turn(&session_id, "echo")).unwrap();
    let failed = next_request(&runtime);
    runtime
        .report(
            &failed.key(),
            HostReport::Failed(HostError::new("disk_full", "no space left")),
        )
        .unwrap();
    let outcome = outcome_within(&handle).unwrap();
    assert_eq!(outcome.status, TurnStatus::Succeeded);
    assert_eq!(outcome.actions, 1);

    let result = last_tool_result(&provider.requests().unwrap()[1]);
    assert_eq!(result["status"], "failed");
    assert_eq!(result["error"]["code"], "disk_full");
}

#[test]
fn invalid_provider_responses_are_repaired_and_text_is_streamed() {
    let (runtime, _) = app();
    let provider = Arc::new(ScriptedProvider::new([
        Script {
            events: vec![Err(ModelError::new(
                ModelErrorClass::InvalidResponse,
                "incomplete tool-call arguments",
                false,
            ))],
            delay: Duration::ZERO,
        },
        Script {
            events: vec![
                Ok(ModelEvent::TextDelta("done".into())),
                Ok(ModelEvent::Finished(ModelResponse {
                    text: "done".into(),
                    finish_reason: "stop".into(),
                    ..ModelResponse::default()
                })),
            ],
            delay: Duration::ZERO,
        },
    ]));
    let session_id = create_session(&runtime, config(provider.clone()));
    runtime
        .inspector()
        .configure_retention(RetentionSpec {
            topic: Topic::Conversation,
            detail: Detail::Full,
            max_events: 100,
            max_bytes: 1024 * 1024,
        })
        .unwrap();
    let outcome = run_turn(&runtime, &session_id, "reply");
    assert_eq!(outcome.repairs, 1);
    assert_eq!(outcome.text, "done");
    assert!(
        runtime
            .inspector()
            .history(Topic::Conversation)
            .unwrap()
            .events
            .iter()
            .any(
                |event| matches!(&event.data, EventData::TextDelta { text, .. } if text == "done")
            )
    );
    let requests = provider.requests().unwrap();
    assert!(
        matches!(requests[1].messages.last().unwrap(), Message::User { text } if text.contains("Repair"))
    );
}

#[test]
fn incomplete_tool_fragments_never_publish_requests() {
    let (runtime, host) = app();
    let provider = Arc::new(ScriptedProvider::new([
        Script {
            events: vec![Ok(ModelEvent::ToolCallDelta {
                index: 0,
                fragment: "{\"text\":".into(),
            })],
            delay: Duration::ZERO,
        },
        reply("no action"),
    ]));
    let session_id = create_session(&runtime, config(provider));
    let outcome = run_turn(&runtime, &session_id, "test");
    assert_eq!(outcome.repairs, 1);
    assert_eq!(host.count(), 0);
}

#[test]
fn model_and_repair_budgets_are_exact() {
    for (limit, expected_actions, expected_calls, expected_repairs) in
        [("model", 1, 1, 0), ("repair", 2, 2, 1)]
    {
        let (runtime, _) = app();
        let name = if limit == "repair" {
            "unknown"
        } else {
            "test__echo"
        };
        let provider = Arc::new(ScriptedProvider::new([
            action("1", name, json!({"text": "x"})),
            action("2", name, json!({"text": "x"})),
            reply("should not reach"),
        ]));
        let mut configuration = config(provider);
        match limit {
            "model" => configuration.limits.max_model_calls = 1,
            _ => configuration.limits.max_repairs = 1,
        }
        let session_id = create_session(&runtime, configuration);
        let outcome = run_turn(&runtime, &session_id, "loop");
        assert_eq!(outcome.status, TurnStatus::BudgetExceeded, "{limit}");
        assert_eq!(outcome.actions, expected_actions, "{limit}");
        assert_eq!(outcome.model_calls, expected_calls, "{limit}");
        assert_eq!(outcome.repairs, expected_repairs, "{limit}");
    }
}

#[test]
fn consecutive_repair_counter_resets_after_successful_action() {
    let (runtime, _) = app();
    let provider = Arc::new(ScriptedProvider::new([
        action("1", "unknown", json!({})),
        echo(json!({"text": "ok"})),
        action("2", "unknown", json!({})),
        reply("recovered"),
    ]));
    let mut configuration = config(provider);
    configuration.limits.max_repairs = 1;
    let session_id = create_session(&runtime, configuration);
    let outcome = run_turn(&runtime, &session_id, "recover");
    assert_eq!(outcome.status, TurnStatus::Succeeded);
    assert_eq!(outcome.repairs, 2);
}

#[test]
fn model_request_and_total_turn_timeouts_are_distinct() {
    for total in [false, true] {
        let (runtime, _) = app();
        let provider = Arc::new(ScriptedProvider::new([Script {
            events: vec![Ok(ModelEvent::Finished(ModelResponse::default()))],
            delay: Duration::from_secs(5),
        }]));
        let mut configuration = config(provider.clone());
        configuration.limits.request_timeout = Duration::from_millis(if total { 100 } else { 10 });
        configuration.limits.turn_timeout =
            Some(Duration::from_millis(if total { 10 } else { 100 }));
        let session_id = create_session(&runtime, configuration);
        let outcome = run_turn(&runtime, &session_id, "wait");
        assert_eq!(
            outcome.status,
            if total {
                TurnStatus::TimedOut
            } else {
                TurnStatus::Failed
            }
        );
        assert_eq!(
            outcome.error.as_ref().unwrap().code,
            if total {
                "turn_timeout"
            } else {
                "request_timeout"
            }
        );
        assert!(provider.requests().unwrap()[0].cancellation.is_cancelled());
    }
}

/// Starts a turn whose model call stalls, and returns once the provider has been called.
fn turn_waiting_for_the_model() -> (Arc<Runtime>, Arc<ScriptedProvider>, String, TurnHandle) {
    let (runtime, _) = app();
    let provider = Arc::new(ScriptedProvider::new([
        Script {
            events: vec![Ok(ModelEvent::Finished(ModelResponse::default()))],
            delay: Duration::from_secs(60),
        },
        reply("next"),
    ]));
    let session_id = create_session(&runtime, config(provider.clone()));
    let handle = runtime.start_turn(turn(&session_id, "wait")).unwrap();
    wait_until(|| !provider.requests().unwrap().is_empty());
    (runtime, provider, session_id, handle)
}

fn model_call_was_cancelled(provider: &ScriptedProvider) -> bool {
    provider.requests().unwrap()[0].cancellation.is_cancelled()
}

#[test]
fn cancelling_a_turn_cancels_the_model_call() {
    let (_runtime, provider, _, handle) = turn_waiting_for_the_model();
    handle.cancel();
    let outcome = outcome_within(&handle).unwrap();
    assert_eq!(outcome.status, TurnStatus::Cancelled);
    assert!(model_call_was_cancelled(&provider));
}

#[test]
fn dropping_the_turn_handle_cancels_the_turn_and_frees_the_session() {
    let (runtime, provider, session_id, handle) = turn_waiting_for_the_model();
    drop(handle);
    let status = || {
        runtime
            .inspector()
            .conversation(&session_id)
            .unwrap()
            .value
            .turns[0]
            .status
    };
    wait_until(|| status() != TurnStatus::Running);
    assert_eq!(status(), TurnStatus::Cancelled);
    assert!(model_call_was_cancelled(&provider));
    assert_eq!(run_turn(&runtime, &session_id, "again").text, "next");
}

#[test]
fn cancelling_the_session_cancels_its_running_turn() {
    let (runtime, provider, session_id, handle) = turn_waiting_for_the_model();
    runtime.cancel_session(&session_id).unwrap();
    let outcome = outcome_within(&handle).unwrap();
    assert_eq!(outcome.status, TurnStatus::Cancelled);
    assert!(model_call_was_cancelled(&provider));
}

#[test]
fn shutdown_cancels_running_turns_and_rejects_new_ones() {
    let (runtime, provider, session_id, handle) = turn_waiting_for_the_model();
    runtime.shutdown().unwrap();
    let outcome = outcome_within(&handle).unwrap();
    assert_eq!(outcome.status, TurnStatus::Cancelled);
    assert!(model_call_was_cancelled(&provider));
    assert!(runtime.start_turn(turn(&session_id, "again")).is_err());
}

#[test]
fn dropping_the_runtime_cancels_running_turns() {
    let (runtime, provider, _, handle) = turn_waiting_for_the_model();
    drop(runtime);
    let outcome = outcome_within(&handle).unwrap();
    assert_eq!(outcome.status, TurnStatus::Cancelled);
    assert!(model_call_was_cancelled(&provider));
}

#[test]
fn dropping_the_runtime_does_not_wait_for_a_silent_host() {
    let (runtime, _) = app();
    let provider = Arc::new(ScriptedProvider::new([echo(
        json!({"text": "x", "silent": true}),
    )]));
    let mut configuration = config(provider);
    configuration.limits.cancellation_grace = common::WAIT_LIMIT;
    let session_id = create_session(&runtime, configuration);
    let _handle = runtime.start_turn(turn(&session_id, "wait")).unwrap();
    wait_until(|| {
        runtime
            .inspector()
            .request(&RequestKey::new(&session_id, "request_1"))
            .is_ok()
    });
    let started = std::time::Instant::now();
    drop(runtime);
    assert!(started.elapsed() < common::WAIT_LIMIT / 2);
}

#[test]
fn turn_cancellation_waits_for_the_host_to_confirm() {
    let (runtime, host) = app();
    let provider = Arc::new(ScriptedProvider::new([echo(
        json!({"text": "x", "wait": true}),
    )]));
    let mut configuration = config(provider);
    // Long enough that only the host's confirmation, not the grace period, can end the wait.
    configuration.limits.cancellation_grace = common::WAIT_LIMIT;
    let session_id = create_session(&runtime, configuration);
    let handle = runtime.start_turn(turn(&session_id, "wait")).unwrap();
    wait_until(|| {
        runtime
            .inspector()
            .request(&RequestKey::new(&session_id, "request_1"))
            .is_ok_and(|record| record.value.status == RequestStatus::Accepted)
    });
    handle.cancel();
    let outcome = outcome_within(&handle).unwrap();
    assert_eq!(outcome.status, TurnStatus::Cancelled);
    assert_eq!(
        request_status(&runtime, &session_id, "request_1"),
        RequestStatus::Cancelled
    );
    wait_until(|| !host.cancellations.lock().unwrap().is_empty());
    assert_eq!(host.cancellations.lock().unwrap().as_slice(), ["request_1"]);
    let card = &runtime
        .inspector()
        .conversation(&session_id)
        .unwrap()
        .value
        .turns[0]
        .messages[1]
        .actions[0];
    assert_eq!(card.state, "cancelled");
}

#[test]
fn a_host_request_timeout_reaches_the_model_as_timed_out() {
    let (runtime, _) = app();
    let provider = Arc::new(ScriptedProvider::new([
        echo(json!({"text": "x", "silent": true})),
        reply("the host did not answer"),
    ]));
    let mut configuration = config(provider.clone());
    configuration.limits.host_request_timeout = Duration::from_millis(20);
    let session_id = create_session(&runtime, configuration);
    let outcome = run_turn(&runtime, &session_id, "slow");
    assert_eq!(outcome.status, TurnStatus::Succeeded);
    let result = last_tool_result(&provider.requests().unwrap()[1]);
    assert_eq!(result["status"], "timed_out");
    assert_eq!(result["error"]["code"], "timed_out");
}

#[test]
fn outstanding_requests_are_listed_in_context_and_by_action() {
    let (runtime, host) = app();
    let provider = Arc::new(ScriptedProvider::new([
        echo(json!({"text": "x", "silent": true})),
        action("2", "list_pending_requests", json!({})),
        reply("still pending"),
    ]));
    let session_id = create_session(&runtime, config(provider.clone()));
    let first = runtime.start_turn(turn(&session_id, "start")).unwrap();
    wait_until(|| host.count() == 1);
    first.cancel();
    assert_eq!(
        outcome_within(&first).unwrap().status,
        TurnStatus::Cancelled
    );
    assert_eq!(
        request_status(&runtime, &session_id, "request_1"),
        RequestStatus::CancelRequested
    );
    let outcome = run_turn(&runtime, &session_id, "status?");
    assert_eq!(outcome.text, "still pending");
    let requests = provider.requests().unwrap();
    let Message::System { text } = &requests[1].messages[0] else {
        panic!("system")
    };
    assert!(text.contains("request_1"));
    let result = last_tool_result(&requests[2]);
    assert_eq!(result["requests"][0]["request_id"], "request_1");
    assert_eq!(result["requests"][0]["status"], "cancel_requested");
}

#[test]
fn concurrent_turns_run_independently_until_the_cap() {
    let (runtime, _) = app();
    let slow = Arc::new(ScriptedProvider::new([
        Script {
            events: vec![],
            delay: Duration::from_secs(10),
        },
        Script {
            events: vec![],
            delay: Duration::from_secs(10),
        },
        reply("independent"),
    ]));
    let mut configuration = config(slow.clone());
    // The cap is observable: two concurrent turns fit, a third is rejected.
    configuration.limits.max_concurrent_turns = 2;
    let session_id = create_session(&runtime, configuration);
    let (other_runtime, _) = app();
    let other = Arc::new(ScriptedProvider::new([reply("independent")]));
    let other_id = create_session(&other_runtime, config(other));
    assert_ne!(session_id, other_id);
    let first = runtime.start_turn(turn(&session_id, "wait-1")).unwrap();
    wait_until(|| slow.requests().unwrap().len() == 1);
    let second = runtime.start_turn(turn(&session_id, "wait-2")).unwrap();
    wait_until(|| slow.requests().unwrap().len() == 2);
    assert!(runtime.start_turn(turn(&session_id, "overlap")).is_err());
    assert_eq!(
        run_turn(&other_runtime, &other_id, "go").text,
        "independent"
    );
    first.cancel();
    second.cancel();
    outcome_within(&first).unwrap();
    outcome_within(&second).unwrap();
    assert_eq!(run_turn(&runtime, &session_id, "go").text, "independent");
}

#[test]
fn tool_catalogue_maps_names_deterministically_and_rejects_collisions() {
    let tools = ToolCatalogue::new(&catalogue(&["demo.colorize"])).unwrap();
    assert_eq!(tools.capability_id("demo__colorize"), Some("demo.colorize"));
    assert!(tools.capability_id("list_pending_requests").is_none());
    assert_eq!(
        tools.definitions[0].parameters,
        echo_descriptor("demo.colorize").input_schema
    );
    assert!(tools.definitions.iter().all(|tool| {
        tool.name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
    }));
    assert!(ToolCatalogue::new(&catalogue(&["a.b__c", "a__b.c"])).is_err());
}

#[test]
fn replaced_catalogues_apply_to_the_next_turn() {
    let (runtime, _) = app();
    let provider = Arc::new(ScriptedProvider::new([reply("one"), reply("two")]));
    let session_id = create_session(&runtime, config(provider.clone()));
    run_turn(&runtime, &session_id, "a");
    let version = runtime.set_capabilities(catalogue(&["test.echo", "test.other"]));
    assert_eq!(runtime.capabilities().version, version);
    run_turn(&runtime, &session_id, "b");
    let requests = provider.requests().unwrap();
    assert!(!tool_names(&requests[0]).contains(&"test__other".to_owned()));
    assert!(tool_names(&requests[1]).contains(&"test__other".to_owned()));
    assert_eq!(runtime.inspector().capabilities().len(), 2);
}

#[test]
fn a_running_turn_keeps_its_catalogue_when_capabilities_are_replaced() {
    let runtime = common::runtime();
    let provider = Arc::new(ScriptedProvider::new([
        action("1", "test__echo", json!({"text": "a"})),
        action("2", "test__echo", json!({"text": "b"})),
        reply("done"),
        reply("next"),
    ]));
    let session_id = create_session(&runtime, config(provider.clone()));
    let handle = runtime.start_turn(turn(&session_id, "echo")).unwrap();
    for index in 0..2 {
        let request = next_request(&runtime);
        if index == 0 {
            runtime.set_capabilities(catalogue(&["test.other"]));
        }
        assert_eq!(request.capability_id, "test.echo");
        runtime
            .report(
                &request.key(),
                HostReport::Completed {
                    output: json!({"text": request.input["text"]}),
                },
            )
            .unwrap();
    }
    let outcome = outcome_within(&handle).unwrap();
    assert_eq!(outcome.status, TurnStatus::Succeeded);
    assert_eq!(outcome.actions, 2);
    run_turn(&runtime, &session_id, "again");

    let requests = provider.requests().unwrap();
    for request in &requests[..3] {
        assert!(tool_names(request).contains(&"test__echo".to_owned()));
        assert!(!tool_names(request).contains(&"test__other".to_owned()));
    }
    assert!(tool_names(&requests[3]).contains(&"test__other".to_owned()));
    assert!(!tool_names(&requests[3]).contains(&"test__echo".to_owned()));
}

#[test]
fn context_prunes_whole_old_turns_and_rejects_oversized_current_context() {
    let (runtime, _) = app();
    let pad = "p".repeat(3_000);
    let provider = Arc::new(ScriptedProvider::new([
        reply(&format!("one {pad}")),
        reply(&format!("two {pad}")),
        reply("three"),
    ]));
    let mut configuration = config(provider.clone());
    configuration.limits.max_context_tokens = 1_400;
    configuration.limits.reserved_output_tokens = 0;
    let session_id = create_session(&runtime, configuration);
    for text in ["first", "second", "third"] {
        assert_eq!(
            runtime
                .start_turn(turn(&session_id, text))
                .unwrap()
                .outcome()
                .unwrap()
                .status,
            TurnStatus::Succeeded
        );
    }
    let requests = provider.requests().unwrap();
    assert!(
        !requests[2]
            .messages
            .iter()
            .any(|message| matches!(message, Message::User { text } if text == "first"))
    );
    let history = runtime.inspector().session_history(&session_id, 1).unwrap();
    let first_user_event = history
        .events
        .iter()
        .find(|event| {
            event.event_type == SessionEventType::UserMessage && event.payload["content"] == "first"
        })
        .unwrap();
    let third_manifest = history
        .events
        .iter()
        .find(|event| {
            event.event_type == SessionEventType::ContextManifestCreated
                && event.turn_id.as_deref() == Some("turn_3")
        })
        .unwrap();
    assert!(history.events.iter().any(|event| {
        event.event_type == SessionEventType::UserMessage && event.payload["content"] == "first"
    }));
    assert!(
        !third_manifest.payload["included_event_ranges"]
            .as_array()
            .unwrap()
            .iter()
            .any(|range| {
                range[0].as_u64().unwrap() <= first_user_event.sequence
                    && first_user_event.sequence <= range[1].as_u64().unwrap()
            })
    );
    assert!(
        runtime
            .inspector()
            .conversation(&session_id)
            .unwrap()
            .value
            .truncated
    );
    let oversized = runtime
        .start_turn(turn(&session_id, &"x".repeat(100_000)))
        .unwrap()
        .outcome()
        .unwrap();
    assert_eq!(oversized.status, TurnStatus::BudgetExceeded);
    assert_eq!(oversized.error.as_ref().unwrap().code, "context_budget");
    assert_eq!(provider.requests().unwrap().len(), 3);
}

#[test]
fn context_retrieval_can_select_relevant_older_turns_over_recent_ones() {
    let runtime = common::runtime();
    let pad = "p".repeat(2_000);
    let provider = Arc::new(ScriptedProvider::new([
        reply(&format!("Export finished successfully {pad}")),
        reply(&format!("Camera adjusted {pad}")),
        reply("It finished successfully"),
    ]));
    let mut configuration = config(provider.clone());
    configuration.limits.max_context_tokens = 1_400;
    configuration.limits.reserved_output_tokens = 0;
    let session_id = create_session(&runtime, configuration);
    for text in [
        "Export the point cloud",
        "Adjust the camera",
        "How did export finish?",
    ] {
        assert_eq!(
            run_turn(&runtime, &session_id, text).status,
            TurnStatus::Succeeded
        );
    }

    let requests = provider.requests().unwrap();
    let third_context = serde_json::to_string(&requests[2].messages).unwrap();
    assert!(third_context.contains("Export the point cloud"));
    assert!(!third_context.contains("Adjust the camera"));
}

#[test]
fn context_retrieval_uses_exact_historical_request_ids() {
    let runtime = common::runtime();
    let pad = "p".repeat(2_000);
    let provider = Arc::new(ScriptedProvider::new([
        action("1", "test__echo", json!({"text": "first"})),
        reply(&format!("first request completed {pad}")),
        reply(&format!("camera changed {pad}")),
        reply(&format!("no such request {pad}")),
        reply(&format!("found the earlier request {pad}")),
        reply(&format!("found the earlier turn {pad}")),
        reply("found the earlier event"),
    ]));
    let mut configuration = config(provider.clone());
    configuration.limits.max_context_tokens = 1_400;
    configuration.limits.reserved_output_tokens = 0;
    let session_id = create_session(&runtime, configuration);

    let first_turn = runtime
        .start_turn(turn(&session_id, "Create the first record"))
        .unwrap();
    let request = next_request(&runtime);
    runtime
        .report(
            &request.key(),
            HostReport::Completed {
                output: json!({"text": "first"}),
            },
        )
        .unwrap();
    assert_eq!(
        outcome_within(&first_turn).unwrap().status,
        TurnStatus::Succeeded
    );
    let first_event_id = runtime
        .inspector()
        .session_history(&session_id, 1)
        .unwrap()
        .events
        .iter()
        .find(|event| {
            event.event_type == SessionEventType::UserMessage
                && event.turn_id.as_deref() == Some("turn_1")
        })
        .unwrap()
        .event_id
        .clone();
    assert_eq!(
        run_turn(&runtime, &session_id, "Change the camera").status,
        TurnStatus::Succeeded
    );
    for query in [
        "Check request_10".to_owned(),
        "Check request_1".to_owned(),
        "Check turn_1".to_owned(),
        format!("Check {first_event_id}"),
    ] {
        assert_eq!(
            run_turn(&runtime, &session_id, &query).status,
            TurnStatus::Succeeded
        );
    }

    let requests = provider.requests().unwrap();
    let missing_context = serde_json::to_string(&requests[3].messages).unwrap();
    assert!(!missing_context.contains("Create the first record"));
    assert!(missing_context.contains("Change the camera"));
    for request in &requests[4..7] {
        let context = serde_json::to_string(&request.messages).unwrap();
        assert!(context.contains("Create the first record"), "{context}");
        assert!(!context.contains("Change the camera"), "{context}");
    }
}

#[test]
fn context_renders_plain_text_history_verbatim_with_event_provenance() {
    let runtime = common::runtime();
    let provider = Arc::new(ScriptedProvider::new([
        reply("The exact first answer."),
        reply("The next answer."),
    ]));
    let session_id = create_session(&runtime, config(provider.clone()));
    run_turn(&runtime, &session_id, "First question");
    run_turn(&runtime, &session_id, "Next question");

    let requests = provider.requests().unwrap();
    assert!(matches!(
        &requests[1].messages[1],
        Message::User { text } if text == "First question"
    ));
    assert!(matches!(
        &requests[1].messages[2],
        Message::Assistant { text, tool_calls, .. }
            if text == "The exact first answer." && tool_calls.is_empty()
    ));
    let events = runtime
        .inspector()
        .session_history(&session_id, 1)
        .unwrap()
        .events;
    let second_manifest = events
        .iter()
        .find(|event| {
            event.event_type == SessionEventType::ContextManifestCreated
                && event.turn_id.as_deref() == Some("turn_2")
        })
        .unwrap();
    assert!(
        !second_manifest.payload["summary_ids"]
            .as_array()
            .unwrap()
            .iter()
            .any(|id| id == "turn_summary_turn_1")
    );
    let includes_sequence = |sequence| {
        second_manifest.payload["included_event_ranges"]
            .as_array()
            .unwrap()
            .iter()
            .any(|range| {
                range[0].as_u64().unwrap() <= sequence && sequence <= range[1].as_u64().unwrap()
            })
    };
    for event_type in [
        SessionEventType::UserMessage,
        SessionEventType::AssistantMessage,
    ] {
        let event = events
            .iter()
            .find(|event| {
                event.event_type == event_type && event.turn_id.as_deref() == Some("turn_1")
            })
            .unwrap();
        assert!(includes_sequence(event.sequence));
    }
    for event_type in [
        SessionEventType::TurnStarted,
        SessionEventType::TurnCompleted,
    ] {
        let event = events
            .iter()
            .find(|event| {
                event.event_type == event_type && event.turn_id.as_deref() == Some("turn_1")
            })
            .unwrap();
        assert!(!includes_sequence(event.sequence));
    }
}

#[test]
fn context_summarizes_tool_turns_without_orphaned_pairs() {
    let runtime = common::runtime();
    let provider = Arc::new(ScriptedProvider::new([
        action("1", "test__echo", json!({"text": "first"})),
        reply("first turn done"),
        reply("next turn done"),
    ]));
    let session_id = create_session(&runtime, config(provider.clone()));
    let handle = runtime.start_turn(turn(&session_id, "echo")).unwrap();
    let request = next_request(&runtime);
    runtime
        .report(
            &request.key(),
            HostReport::Completed {
                output: json!({"text": "first"}),
            },
        )
        .unwrap();
    assert_eq!(
        outcome_within(&handle).unwrap().status,
        TurnStatus::Succeeded
    );
    assert_eq!(
        run_turn(&runtime, &session_id, "next").status,
        TurnStatus::Succeeded
    );

    let requests = provider.requests().unwrap();
    let messages = &requests[2].messages;
    assert!(
        !messages
            .iter()
            .any(|message| matches!(message, Message::Tool { .. }))
    );
    let Message::Assistant {
        text, tool_calls, ..
    } = &messages[2]
    else {
        panic!("assistant summary expected");
    };
    assert!(tool_calls.is_empty());
    let summary: Json = serde_json::from_str(text).unwrap();
    assert_eq!(summary["turn_summary"]["actions"][0]["state"], "completed");
    assert_eq!(
        summary["turn_summary"]["actions"][0]["result"]["output"]["text"],
        "first"
    );
    let manifest = runtime
        .inspector()
        .session_history(&session_id, 1)
        .unwrap()
        .events
        .into_iter()
        .find(|event| {
            event.event_type == SessionEventType::ContextManifestCreated
                && event.turn_id.as_deref() == Some("turn_2")
        })
        .unwrap();
    assert!(
        manifest.payload["summary_ids"]
            .as_array()
            .unwrap()
            .iter()
            .any(|id| id == "turn_summary_turn_1")
    );
}

#[test]
fn structured_queries_find_real_request_lifecycle_events_by_capability() {
    let runtime = common::runtime();
    let provider = Arc::new(ScriptedProvider::new([
        action("1", "test__echo", json!({"text": "first"})),
        action("2", "test__echo", json!({"text": "second"})),
        reply("done"),
        action("3", "test__echo", json!({"text": "third"})),
        reply("new version done"),
    ]));
    let session_id = create_session(&runtime, config(provider));
    let handle = runtime.start_turn(turn(&session_id, "echo")).unwrap();
    let request = next_request(&runtime);
    for report in [
        HostReport::Accepted {
            host_operation_id: Some("host_op_1".into()),
        },
        HostReport::Running,
        HostReport::Progress(Progress {
            fraction: Some(0.5),
            message: Some("halfway".into()),
        }),
        HostReport::Completed {
            output: json!({"text": "first"}),
        },
    ] {
        runtime.report(&request.key(), report).unwrap();
    }
    let failed_request = next_request(&runtime);
    runtime
        .report(
            &failed_request.key(),
            HostReport::Failed(HostError::new("host_failed", "operation failed")),
        )
        .unwrap();
    assert_eq!(
        outcome_within(&handle).unwrap().status,
        TurnStatus::Succeeded
    );
    let mut descriptor = echo_descriptor("test.echo");
    descriptor.version = "2".into();
    let mut capabilities = Catalogue::new();
    capabilities.register(descriptor).unwrap();
    runtime.set_capabilities(capabilities);
    let next_turn = runtime.start_turn(turn(&session_id, "echo again")).unwrap();
    let version_two = next_request(&runtime);
    runtime
        .report(
            &version_two.key(),
            HostReport::Completed {
                output: json!({"text": "third"}),
            },
        )
        .unwrap();
    assert_eq!(
        outcome_within(&next_turn).unwrap().status,
        TurnStatus::Succeeded
    );

    let inspector = runtime.inspector();
    let events = inspector.session_history(&session_id, 1).unwrap().events;
    let projection =
        SessionProjection::from_history(&session_id, &events, &BTreeMap::new()).unwrap();
    for event_type in [
        SessionEventType::HostRequestAccepted,
        SessionEventType::HostRequestRunning,
        SessionEventType::HostRequestProgress,
        SessionEventType::CapabilityRequestCompleted,
    ] {
        let source = events
            .iter()
            .find(|event| event.event_type == event_type)
            .unwrap();
        assert!(source.payload.get("capability_id").is_none());
        let query = EventQuery {
            event_types: vec![event_type],
            request_id: Some(request.request_id.clone()),
            capability_id: Some("test.echo".into()),
            capability_version: Some("1".into()),
            host_operation_id: Some("host_op_1".into()),
            ..EventQuery::default()
        };
        let matches = projection.retrieve_events(&query);
        assert_eq!(matches.len(), 1, "{event_type:?}");
        assert_eq!(matches[0].event_id, source.event_id);
        let wrong_version = EventQuery {
            capability_version: Some("2".into()),
            ..query
        };
        assert!(projection.retrieve_events(&wrong_version).is_empty());
    }
    let failed = events
        .iter()
        .find(|event| event.event_type == SessionEventType::CapabilityRequestFailed)
        .unwrap();
    assert!(failed.payload.get("capability_id").is_none());
    let query = EventQuery {
        event_types: vec![SessionEventType::CapabilityRequestFailed],
        request_id: Some(failed_request.request_id),
        capability_id: Some("test.echo".into()),
        capability_version: Some("1".into()),
        ..EventQuery::default()
    };
    let matches = projection.retrieve_events(&query);
    assert_eq!(matches.len(), 1);
    assert_eq!(matches[0].event_id, failed.event_id);
    let wrong_capability = EventQuery {
        capability_id: Some("test.other".into()),
        ..query
    };
    assert!(projection.retrieve_events(&wrong_capability).is_empty());
    for (version, request_id) in [("1", &request.request_id), ("2", &version_two.request_id)] {
        let query = EventQuery {
            event_types: vec![SessionEventType::CapabilityRequestCompleted],
            capability_id: Some("test.echo".into()),
            capability_version: Some(version.into()),
            ..EventQuery::default()
        };
        let matches = projection.retrieve_events(&query);
        assert_eq!(matches.len(), 1);
        assert_eq!(matches[0].request_id.as_ref(), Some(request_id));
    }
}

#[test]
fn context_manifests_track_selected_history_and_aggregate_policy() {
    let runtime = common::runtime();
    let mut descriptor = echo_descriptor("test.echo");
    descriptor.context_policy = ContextPolicy::Aggregate;
    let mut capabilities = Catalogue::new();
    capabilities.register(descriptor).unwrap();
    runtime.set_capabilities(capabilities);

    let provider = Arc::new(ScriptedProvider::new([
        action("1", "test__echo", json!({"text": "first"})),
        action("2", "test__echo", json!({"text": "second"})),
        reply("done"),
    ]));
    let session_id = create_session(&runtime, config(provider.clone()));
    let handle = runtime.start_turn(turn(&session_id, "echo twice")).unwrap();
    for expected in ["first", "second"] {
        let request = next_request(&runtime);
        runtime
            .report(
                &request.key(),
                HostReport::Completed {
                    output: json!({"text": expected}),
                },
            )
            .unwrap();
    }
    assert_eq!(
        outcome_within(&handle).unwrap().status,
        TurnStatus::Succeeded
    );

    let model_requests = provider.requests().unwrap();
    let Message::System {
        text: second_context,
    } = &model_requests[1].messages[0]
    else {
        panic!("system message expected");
    };
    assert!(second_context.contains("Deterministic operation history"));
    assert!(
        second_context.contains("\"invocation_count\":1"),
        "{second_context}"
    );
    let Message::System {
        text: third_context,
    } = &model_requests[2].messages[0]
    else {
        panic!("system message expected");
    };
    for expected in [
        "\"invocation_count\":2",
        "\"completed_count\":2",
        "\"failed_count\":0",
    ] {
        assert!(third_context.contains(expected), "{third_context}");
    }
    assert!(!third_context.contains("source_event_ids"));

    let events = runtime
        .inspector()
        .session_history(&session_id, 1)
        .unwrap()
        .events;
    let manifests: Vec<_> = events
        .iter()
        .filter(|event| event.event_type == SessionEventType::ContextManifestCreated)
        .map(|event| (event.sequence, &event.payload))
        .collect();
    assert_eq!(manifests.len(), 3);
    let context_event_sequences: Vec<_> = manifests.iter().map(|(sequence, _)| *sequence).collect();
    for (_, manifest) in manifests {
        assert_eq!(manifest["session_id"], session_id);
        assert!(
            !manifest["included_event_ranges"]
                .as_array()
                .unwrap()
                .is_empty()
        );
        assert!(manifest["estimated_input_tokens"].as_u64().unwrap() <= 16_000);
        assert!(manifest["capability_catalogue_version"].as_u64().unwrap() > 0);
        for sequence in &context_event_sequences {
            assert!(
                !manifest["included_event_ranges"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|range| {
                        range[0].as_u64().unwrap() <= *sequence
                            && *sequence <= range[1].as_u64().unwrap()
                    })
            );
        }
    }
}

#[test]
fn context_policies_handle_mixed_outcomes() {
    for policy in [
        ContextPolicy::Detailed,
        ContextPolicy::Aggregate,
        ContextPolicy::LatestState,
    ] {
        let runtime = common::runtime();
        let mut descriptor = echo_descriptor("test.echo");
        descriptor.context_policy = policy;
        let mut capabilities = Catalogue::new();
        capabilities.register(descriptor).unwrap();
        runtime.set_capabilities(capabilities);
        let provider = Arc::new(ScriptedProvider::new([
            action("1", "test__echo", json!({"text": "first"})),
            action("2", "test__echo", json!({"text": "second"})),
            reply("done"),
        ]));
        let session_id = create_session(&runtime, config(provider.clone()));
        let handle = runtime.start_turn(turn(&session_id, "echo twice")).unwrap();
        let first = next_request(&runtime);
        runtime
            .report(
                &first.key(),
                HostReport::Failed(HostError::new("first_failed", "first failed")),
            )
            .unwrap();
        let second = next_request(&runtime);
        runtime
            .report(
                &second.key(),
                HostReport::Completed {
                    output: json!({"text": "second"}),
                },
            )
            .unwrap();
        assert_eq!(
            outcome_within(&handle).unwrap().status,
            TurnStatus::Succeeded
        );
        let requests = provider.requests().unwrap();
        let Message::System { text } = &requests[2].messages[0] else {
            panic!("system message expected");
        };
        match policy {
            ContextPolicy::Detailed => {
                assert!(!text.contains("Deterministic operation history"), "{text}");
            }
            ContextPolicy::Aggregate => {
                for expected in [
                    "\"invocation_count\":2",
                    "\"completed_count\":1",
                    "\"failed_count\":1",
                    "\"latest_request_id\":\"request_2\"",
                ] {
                    assert!(text.contains(expected), "{text}");
                }
                assert!(!text.contains("source_event_ids"), "{text}");
            }
            ContextPolicy::LatestState => {
                for expected in [
                    "\"request_id\":\"request_2\"",
                    "\"status\":\"completed\"",
                    "\"result\":{\"text\":\"second\"}",
                ] {
                    assert!(text.contains(expected), "{text}");
                }
                assert!(!text.contains("invocation_count"), "{text}");
            }
        }
    }
}

#[test]
fn latest_state_preserves_the_latest_failure() {
    let runtime = common::runtime();
    let mut descriptor = echo_descriptor("test.echo");
    descriptor.context_policy = ContextPolicy::LatestState;
    let mut capabilities = Catalogue::new();
    capabilities.register(descriptor).unwrap();
    runtime.set_capabilities(capabilities);
    let provider = Arc::new(ScriptedProvider::new([
        action("1", "test__echo", json!({"text": "first"})),
        action("2", "test__echo", json!({"text": "second"})),
        reply("done"),
    ]));
    let session_id = create_session(&runtime, config(provider.clone()));
    let handle = runtime.start_turn(turn(&session_id, "echo twice")).unwrap();
    let first = next_request(&runtime);
    runtime
        .report(
            &first.key(),
            HostReport::Completed {
                output: json!({"text": "first"}),
            },
        )
        .unwrap();
    let second = next_request(&runtime);
    runtime
        .report(
            &second.key(),
            HostReport::Failed(HostError::new("second_failed", "second failed")),
        )
        .unwrap();
    assert_eq!(
        outcome_within(&handle).unwrap().status,
        TurnStatus::Succeeded
    );
    let requests = provider.requests().unwrap();
    let Message::System { text } = &requests[2].messages[0] else {
        panic!("system message expected");
    };
    let latest: Json = serde_json::from_str(
        text.split_once("\nDeterministic operation history: ")
            .unwrap()
            .1,
    )
    .unwrap();
    assert_eq!(
        latest,
        json!({
            "capability_id": "test.echo",
            "request_id": "request_2",
            "status": "failed",
            "result": {"code": "second_failed", "message": "second failed"},
        })
    );
}

#[test]
fn provider_failures_are_classified_and_retried_up_to_limit() {
    let (runtime, _) = app();
    let provider = Arc::new(ScriptedProvider::new([
        Script {
            events: vec![Err(ModelError::new(
                ModelErrorClass::RateLimit,
                "slow down",
                true,
            ))],
            delay: Duration::ZERO,
        },
        reply("recovered after retry"),
    ]));
    let mut configuration = config(provider.clone());
    configuration.limits.max_provider_retries = 1;
    let session_id = create_session(&runtime, configuration);
    runtime
        .inspector()
        .configure_retention(RetentionSpec {
            topic: Topic::Model,
            detail: Detail::Full,
            max_events: 20,
            max_bytes: 1024 * 1024,
        })
        .unwrap();
    let outcome = run_turn(&runtime, &session_id, "retry");
    assert_eq!(outcome.status, TurnStatus::Succeeded);
    assert_eq!(outcome.text, "recovered after retry");
    assert_eq!(provider.requests().unwrap().len(), 2);
    let events = runtime.inspector().history(Topic::Model).unwrap().events;
    assert!(events.iter().any(
        |event| matches!(&event.data, EventData::Lifecycle { name, summary }
        if name == "provider.status_changed" && summary["status"] == "rate_limited")
    ));

    // With retries disabled, the first retryable error fails immediately.
    let provider_no_retry = Arc::new(ScriptedProvider::new([
        Script {
            events: vec![Err(ModelError::new(
                ModelErrorClass::RateLimit,
                "slow down",
                true,
            ))],
            delay: Duration::ZERO,
        },
        reply("must not retry"),
    ]));
    let mut no_retry_cfg = config(provider_no_retry.clone());
    no_retry_cfg.limits.max_provider_retries = 0;
    let no_retry_session = create_session(&runtime, no_retry_cfg);
    let outcome = run_turn(&runtime, &no_retry_session, "fail");
    assert_eq!(outcome.status, TurnStatus::Failed);
    assert_eq!(
        outcome.error.as_ref().unwrap().details.as_ref().unwrap()["retryable"],
        true
    );
    assert_eq!(provider_no_retry.requests().unwrap().len(), 1);
}

#[test]
fn malformed_completed_calls_are_repaired_before_any_request_is_published() {
    let (runtime, host) = app();
    let call = ToolCall {
        id: "duplicate".into(),
        name: "test__echo".into(),
        arguments: json!({"text": "never"}),
    };
    let provider = Arc::new(ScriptedProvider::new([
        Script::response(ModelResponse {
            tool_calls: vec![call.clone(), call],
            ..ModelResponse::default()
        }),
        reply("repaired"),
    ]));
    let session_id = create_session(&runtime, config(provider));
    let outcome = run_turn(&runtime, &session_id, "invalid");
    assert_eq!(outcome.status, TurnStatus::Succeeded);
    assert_eq!(outcome.repairs, 1);
    assert_eq!(outcome.actions, 0);
    assert_eq!(host.count(), 0);
}

#[test]
fn total_deadline_times_out_the_request_and_preserves_parent_token() {
    let (runtime, host) = app();
    // The host stays silent so that nothing but the deadline settles the request. The request
    // deadline is capped at the turn deadline; whichever timer fires first, the request times out.
    let provider = Arc::new(ScriptedProvider::new([echo(
        json!({"text": "wait", "silent": true}),
    )]));
    let mut configuration = config(provider);
    configuration.limits.turn_timeout = Some(Duration::from_millis(20));
    let session_id = create_session(&runtime, configuration);
    let input = turn(&session_id, "deadline");
    let parent = input.cancellation.clone();
    let handle = runtime.start_turn(input).unwrap();
    let outcome = outcome_within(&handle).unwrap();
    assert_eq!(outcome.status, TurnStatus::TimedOut);
    assert!(!parent.is_cancelled());
    let record = runtime
        .inspector()
        .request(&RequestKey::new(&session_id, "request_1"))
        .unwrap()
        .value;
    assert_eq!(record.status, RequestStatus::TimedOut);
    assert_eq!(record.cancel_reason, Some(CancelReason::DeadlineExceeded));
    wait_until(|| !host.cancellations.lock().unwrap().is_empty());
    assert_eq!(host.cancellations.lock().unwrap().as_slice(), ["request_1"]);
    assert!(host.request(0).cancellation.is_cancelled());
}

#[test]
fn completion_wake_can_start_next_turn_without_busy_race_or_deadlock() {
    let (runtime, _) = app();
    let session_id = create_session(
        &runtime,
        config(Arc::new(ScriptedProvider::new([
            reply("first"),
            reply("second"),
        ]))),
    );
    let next = Arc::new(Mutex::new(None));
    let once = Arc::new(AtomicUsize::new(0));
    let weak = Arc::downgrade(&runtime);
    let mut specification = spec(Scope::Session(session_id.clone()), &[Topic::Conversation]);
    let pending = next.clone();
    let queue = Arc::new(Mutex::new(
        None::<combobee_agent::event::Subscription<combobee_agent::runtime::RuntimeState>>,
    ));
    let wake_queue = queue.clone();
    let wake_session = session_id.clone();
    specification.wake = Some(Arc::new(move || {
        if let Some(subscription) = wake_queue.lock().unwrap().as_mut() {
            while subscription.try_recv().unwrap().is_some() {}
        }
        if let Some(runtime) = weak.upgrade() {
            let finished = runtime
                .inspector()
                .conversation(&wake_session)
                .unwrap()
                .value
                .turns
                .back()
                .is_some_and(|turn| turn.status == TurnStatus::Succeeded);
            if finished
                && once
                    .compare_exchange(0, 1, Ordering::SeqCst, Ordering::SeqCst)
                    .is_ok()
            {
                *pending.lock().unwrap() = Some(runtime.start_turn(turn(&wake_session, "next")));
            }
        }
    }));
    let (subscription, _) = runtime.inspector().subscribe(specification).unwrap();
    *queue.lock().unwrap() = Some(subscription);
    let first = runtime.start_turn(turn(&session_id, "start")).unwrap();
    assert_eq!(outcome_within(&first).unwrap().text, "first");
    let second = next.lock().unwrap().take().unwrap().unwrap();
    assert_eq!(outcome_within(&second).unwrap().text, "second");
    queue.lock().unwrap().take();
}

/// A provider written by the host: it answers by echoing the latest user message.
struct HostProvider;

impl ModelProvider for HostProvider {
    fn id(&self) -> &str {
        "host-owned"
    }

    fn stream(&self, request: ModelRequest) -> Result<Box<dyn ModelStream>, ModelError> {
        let question = request
            .messages
            .iter()
            .rev()
            .find_map(|message| match message {
                Message::User { text } => Some(text.as_str()),
                _ => None,
            })
            .unwrap_or_default();
        let text = format!("custom: {question}");
        Ok(Box::new(HostStream(VecDeque::from([
            ModelEvent::TextDelta(text.clone()),
            ModelEvent::Finished(ModelResponse {
                text,
                finish_reason: "stop".into(),
                ..ModelResponse::default()
            }),
        ]))))
    }
}

struct HostStream(VecDeque<ModelEvent>);

impl ModelStream for HostStream {
    fn poll_next(
        &mut self,
        _: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Result<ModelEvent, ModelError>>> {
        use std::task::Poll;
        self.0
            .pop_front()
            .map_or(Poll::Ready(None), |event| Poll::Ready(Some(Ok(event))))
    }
}

#[test]
fn host_defined_provider_runs_without_bundled_adapter_or_health_check() {
    let (runtime, _) = app();
    let provider: Arc<dyn ModelProvider> = Arc::new(HostProvider);
    assert_eq!(provider.id(), "host-owned");
    assert_eq!(provider.check("model").unwrap(), None);
    let session_id = create_session(&runtime, config(provider));
    let outcome = run_turn(&runtime, &session_id, "question");
    assert_eq!(outcome.status, TurnStatus::Succeeded);
    assert_eq!(outcome.text, "custom: question");
    assert_eq!(outcome.actions, 0);
    runtime.shutdown().unwrap();
}

struct PanickingProvider;

impl ModelProvider for PanickingProvider {
    fn id(&self) -> &str {
        "panic"
    }

    fn stream(&self, _: ModelRequest) -> Result<Box<dyn ModelStream>, ModelError> {
        panic!("test provider panic")
    }
}

#[test]
fn provider_panics_complete_turn_and_do_not_leave_session_busy() {
    let (runtime, _) = app();
    let session_id = create_session(&runtime, config(Arc::new(PanickingProvider)));
    for _ in 0..2 {
        let outcome = run_turn(&runtime, &session_id, "panic");
        assert_eq!(outcome.status, TurnStatus::Failed);
        assert_eq!(outcome.error.as_ref().unwrap().code, "internal");
    }
}

#[test]
fn lagged_chat_resynchronizes_to_authoritative_transcript() {
    let (runtime, _) = app();
    let session_id = create_session(
        &runtime,
        config(Arc::new(ScriptedProvider::new([reply("answer")]))),
    );
    let mut specification = spec(Scope::Session(session_id.clone()), &[Topic::Conversation]);
    specification.max_events = 1;
    let (mut subscription, _) = runtime.inspector().subscribe(specification).unwrap();
    run_turn(&runtime, &session_id, "question");
    let mut lagged = false;
    for _ in 0..2 {
        if matches!(
            subscription.try_recv().unwrap(),
            Some(Delivery::Lagged { .. })
        ) {
            lagged = true;
            break;
        }
    }
    assert!(lagged);
    let snapshot = subscription.resync().unwrap();
    assert_eq!(
        snapshot.value.conversations[0].turns[0]
            .messages
            .last()
            .unwrap()
            .text,
        "answer"
    );
    assert_eq!(
        snapshot.value.conversations[0].turns[0].status,
        TurnStatus::Succeeded
    );
}

#[test]
fn describe_capability_returns_the_input_schema_and_validates_arguments() {
    let (runtime, _) = app();
    let provider = Arc::new(ScriptedProvider::new([
        action(
            "1",
            "describe_capability",
            json!({"capability_id": "test.echo"}),
        ),
        action("2", "describe_capability", json!({"id": "test.echo"})),
        reply("described"),
    ]));
    let session_id = create_session(&runtime, config(provider.clone()));
    let outcome = run_turn(&runtime, &session_id, "describe");
    assert_eq!(outcome.repairs, 1);
    let requests = provider.requests().unwrap();
    let result = last_tool_result(&requests[1]);
    assert_eq!(result["input_schema"]["type"], "object");
    let result = last_tool_result(&requests[2]);
    assert_eq!(result["error"]["code"], "invalid_arguments");
}

mockall::mock! {
    Provider {}
    impl ModelProvider for Provider {
        fn id(&self) -> &str;
        fn stream(&self, request: ModelRequest) -> Result<Box<dyn ModelStream>, ModelError>;
        fn reasoning_replay(&self) -> ReasoningReplay;
        fn models(&self) -> Result<Option<Vec<String>>, ModelError>;
        fn check(&self, model: &str) -> Result<Option<ProviderStatus>, ModelError>;
    }
}

#[test]
fn next_step_drives_inline_dispatch_with_injected_mock_provider() {
    use combobee_agent::agent::TurnStep;

    let runtime = common::runtime();
    let mut mock = MockProvider::new();
    mock.expect_id().return_const("mock-provider".to_string());
    mock.expect_reasoning_replay()
        .return_const(ReasoningReplay::Never);
    mock.expect_check()
        .times(1)
        .returning(|_| Ok(Some(ProviderStatus::Ready)));
    let step = AtomicUsize::new(0);
    mock.expect_stream().times(2).returning(move |_| {
        let index = step.fetch_add(1, Ordering::SeqCst);
        let response = if index == 0 {
            ModelResponse {
                tool_calls: vec![ToolCall {
                    id: "call_1".into(),
                    name: "test__echo".into(),
                    arguments: json!({"text": "inline"}),
                }],
                finish_reason: "tool_calls".into(),
                ..ModelResponse::default()
            }
        } else {
            ModelResponse {
                text: "done inline".into(),
                finish_reason: "stop".into(),
                ..ModelResponse::default()
            }
        };
        Ok(Box::new(HostStream(VecDeque::from([
            ModelEvent::Finished(response),
        ]))))
    });

    let session_id = create_session(&runtime, config(Arc::new(mock)));
    assert_eq!(
        runtime.check_provider(&session_id).unwrap(),
        Some(ProviderStatus::Ready)
    );
    let handle = runtime.start_turn(turn(&session_id, "go")).unwrap();
    let queue = runtime.host_event_queue();
    let mut dispatched = 0usize;
    let outcome = loop {
        match handle
            .next_step_timeout(&queue, WAIT_LIMIT)
            .expect("step within limit")
        {
            TurnStep::Host(HostEvent::Request(request)) => {
                dispatched += 1;
                request
                    .responder()
                    .completed(json!({"text": request.input["text"]}))
                    .unwrap();
            }
            TurnStep::Host(HostEvent::CancelRequested { .. }) => {}
            TurnStep::Finished(outcome) => break outcome.unwrap(),
        }
    };
    assert_eq!(dispatched, 1);
    assert_eq!(outcome.status, TurnStatus::Succeeded);
    assert_eq!(outcome.text, "done inline");
}
