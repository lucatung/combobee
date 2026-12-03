mod common;

use std::collections::BTreeSet;
use std::sync::Arc;

use combobee_agent::agent::TurnStatus;
use combobee_agent::broker::{HostReport, Progress, RequestLimits};
use combobee_agent::model::ScriptedProvider;
use combobee_agent::queue::HostEvent;
use combobee_agent::runtime::{Runtime, RuntimeConfig};
use combobee_agent::session::{SessionError, SessionEventType};
use serde_json::json;

use common::{app, config, echo, outcome_within, recv_within, reply, runtime, turn, wait_until};

#[test]
fn session_history_is_recorded_and_discarded_on_close() {
    let runtime = runtime();
    let id = runtime
        .create_session(config(Arc::new(ScriptedProvider::new([reply("hello")]))))
        .unwrap();

    let handle = runtime.start_turn(turn(&id, "hi")).unwrap();
    assert_eq!(outcome_within(&handle).unwrap().text, "hello");
    let inspector = runtime.inspector();
    let history = inspector.session_history(&id, 1).unwrap();
    assert_eq!(
        history.events[0].event_type,
        SessionEventType::SessionCreated
    );
    let last = history.events.last().unwrap();
    assert_eq!(last.event_type, SessionEventType::TurnCompleted);
    assert_eq!(inspector.session(&id).unwrap().last_sequence, last.sequence);
    let tail = inspector.session_history(&id, last.sequence).unwrap();
    assert_eq!(tail.events.len(), 1);
    assert_eq!(tail.events[0].event_id, last.event_id);

    runtime.close_session(&id).unwrap();
    assert!(matches!(
        inspector.session_history(&id, 1),
        Err(SessionError::NotFound(_))
    ));
}

#[test]
fn a_runtime_hosts_many_sessions_and_can_create_more_after_a_close() {
    let runtime = runtime();
    let create = |text: &str| {
        runtime
            .create_session(config(Arc::new(ScriptedProvider::new([reply(text)]))))
            .unwrap()
    };
    let first = create("one");
    let second = create("two");
    assert_ne!(first, second);

    runtime.close_session(&first).unwrap();
    let third = create("three");
    assert_ne!(third, first);

    let inspector = runtime.inspector();
    assert!(matches!(
        inspector.session(&first),
        Err(SessionError::NotFound(_))
    ));
    assert!(inspector.session(&second).is_ok());
    assert!(inspector.session(&third).is_ok());
    assert_eq!(
        runtime
            .start_turn(turn(&second, "hi"))
            .unwrap()
            .outcome()
            .unwrap()
            .text,
        "two"
    );
    assert!(runtime.start_turn(turn(&first, "hi")).is_err());
}

#[test]
fn concurrent_creation_admits_every_session() {
    const SESSIONS: usize = 8;
    let runtime = runtime();
    let barrier = std::sync::Barrier::new(SESSIONS);
    let ids: BTreeSet<_> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..SESSIONS)
            .map(|_| {
                scope.spawn(|| {
                    barrier.wait();
                    runtime
                        .create_session(config(Arc::new(ScriptedProvider::new([]))))
                        .unwrap()
                })
            })
            .collect();
        workers
            .into_iter()
            .map(|worker| worker.join().unwrap())
            .collect()
    });
    assert_eq!(ids.len(), SESSIONS);
    for id in &ids {
        assert_eq!(
            runtime
                .inspector()
                .session_history(id, 1)
                .unwrap()
                .events
                .len(),
            1
        );
    }
}

#[test]
fn sessions_number_turns_and_requests_independently() {
    let (runtime, _log) = app();
    let create = || {
        runtime
            .create_session(config(Arc::new(ScriptedProvider::new([
                echo(json!({"text": "hello"})),
                reply("done"),
            ]))))
            .unwrap()
    };
    let (first, second) = (create(), create());
    for id in [&first, &second] {
        let handle = runtime.start_turn(turn(id, "echo")).unwrap();
        assert_eq!(handle.turn_id, "turn_1");
        assert_eq!(
            outcome_within(&handle).unwrap().status,
            TurnStatus::Succeeded
        );
    }
    let inspector = runtime.inspector();
    for id in [&first, &second] {
        let requests = inspector.requests(Some(id)).unwrap().value;
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].request_id, "request_1");
        assert_eq!(requests[0].session_id, *id);
        assert_eq!(inspector.conversation(id).unwrap().value.session_id, *id);
    }
    assert_eq!(inspector.requests(None).unwrap().value.len(), 2);
}

#[test]
fn turns_in_different_sessions_run_at_the_same_time_on_one_worker() {
    turns_in_different_sessions_run_at_the_same_time(1);
}

#[test]
fn turns_in_different_sessions_run_at_the_same_time_on_a_worker_pool() {
    turns_in_different_sessions_run_at_the_same_time(4);
}

fn turns_in_different_sessions_run_at_the_same_time(worker_threads: usize) {
    const SESSIONS: usize = 6;
    let runtime = Arc::new(
        Runtime::new(RuntimeConfig {
            worker_threads,
            ..RuntimeConfig::default()
        })
        .unwrap(),
    );
    runtime.set_capabilities(common::catalogue(&["test.echo"]));
    let log = common::spawn_echo_host(&runtime);
    let sessions: Vec<_> = (0..SESSIONS)
        .map(|_| {
            runtime
                .create_session(config(Arc::new(ScriptedProvider::new([
                    echo(json!({"text": "hold", "wait": true})),
                    reply("done"),
                ]))))
                .unwrap()
        })
        .collect();
    let handles: Vec<_> = sessions
        .iter()
        .map(|id| runtime.start_turn(turn(id, "go")).unwrap())
        .collect();

    // Every turn is waiting on the host at once; none is queued behind another.
    wait_until(|| log.count() == SESSIONS);
    let requested: BTreeSet<_> = (0..SESSIONS)
        .map(|index| log.request(index).session_id)
        .collect();
    assert_eq!(requested, sessions.iter().cloned().collect());

    // Cancelling one session leaves the others waiting.
    runtime.cancel_session(&sessions[0]).unwrap();
    assert_eq!(
        outcome_within(&handles[0]).unwrap().status,
        TurnStatus::Cancelled
    );
    assert!(handles[1..].iter().all(|handle| !handle.is_finished()));
    for id in &sessions[1..] {
        runtime.cancel_session(id).unwrap();
    }
    for handle in &handles[1..] {
        assert_eq!(
            outcome_within(handle).unwrap().status,
            TurnStatus::Cancelled
        );
    }
}

#[test]
fn closing_one_session_leaves_the_others_running() {
    let (runtime, log) = app();
    let create = || {
        runtime
            .create_session(config(Arc::new(ScriptedProvider::new([
                echo(json!({"text": "hold", "wait": true})),
                reply("done"),
            ]))))
            .unwrap()
    };
    let (closing, staying) = (create(), create());
    let closing_handle = runtime.start_turn(turn(&closing, "go")).unwrap();
    let staying_handle = runtime.start_turn(turn(&staying, "go")).unwrap();
    wait_until(|| log.count() == 2);

    runtime.close_session(&closing).unwrap();
    assert_eq!(
        outcome_within(&closing_handle).unwrap().status,
        TurnStatus::Cancelled
    );
    assert!(!staying_handle.is_finished());
    let inspector = runtime.inspector();
    assert!(inspector.conversation(&closing).is_err());
    assert!(inspector.requests(Some(&closing)).unwrap().value.is_empty());
    assert_eq!(inspector.requests(Some(&staying)).unwrap().value.len(), 1);
    assert!(inspector.conversation(&staying).is_ok());

    runtime.cancel_session(&staying).unwrap();
    assert_eq!(
        outcome_within(&staying_handle).unwrap().status,
        TurnStatus::Cancelled
    );
}

#[test]
fn settled_request_retention_is_tracked_per_session() {
    let runtime = Arc::new(
        Runtime::new(RuntimeConfig {
            request_limits: RequestLimits {
                recent_per_session: 1,
                ..RequestLimits::default()
            },
            ..RuntimeConfig::default()
        })
        .unwrap(),
    );
    runtime.set_capabilities(common::catalogue(&["test.echo"]));
    let _log = common::spawn_echo_host(&runtime);
    let create = || {
        runtime
            .create_session(config(Arc::new(ScriptedProvider::new([
                echo(json!({"text": "a"})),
                echo(json!({"text": "b"})),
                reply("done"),
            ]))))
            .unwrap()
    };
    let (first, second) = (create(), create());
    let handles = [&first, &second].map(|id| runtime.start_turn(turn(id, "go")).unwrap());
    for handle in &handles {
        outcome_within(handle).unwrap();
    }
    // Both sessions reuse the IDs `request_1` and `request_2`, and each keeps its own newest one.
    let inspector = runtime.inspector();
    for id in [&first, &second] {
        let requests = inspector.requests(Some(id)).unwrap().value;
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].request_id, "request_2");
    }
}

#[test]
fn request_lifecycle_is_recorded_before_delivery_and_correlated_in_history() {
    let runtime = runtime();
    let provider = Arc::new(ScriptedProvider::new([
        echo(json!({"text": "hello"})),
        reply("done"),
    ]));
    let id = runtime.create_session(config(provider)).unwrap();
    let handle = runtime.start_turn(turn(&id, "echo")).unwrap();
    let Some(HostEvent::Request(request)) = recv_within(&runtime.host_event_queue()) else {
        panic!("request");
    };
    let before_report = runtime.inspector().session_history(&id, 1).unwrap();
    let published = before_report
        .events
        .iter()
        .find(|event| event.event_type == SessionEventType::CapabilityRequestPublished)
        .unwrap();
    assert_eq!(published.turn_id.as_deref(), request.turn_id.as_deref());
    assert_eq!(
        published.correlation_id.as_deref(),
        Some(request.correlation_id.as_str())
    );
    assert_eq!(published.causation_id, request.causation_id);
    runtime
        .report(
            &request.key(),
            HostReport::Accepted {
                host_operation_id: Some("operation_1".into()),
            },
        )
        .unwrap();
    runtime
        .report(
            &request.key(),
            HostReport::Progress(Progress {
                fraction: Some(0.5),
                message: Some("half".into()),
            }),
        )
        .unwrap();
    runtime
        .report(
            &request.key(),
            HostReport::Completed {
                output: json!({"text": "hello"}),
            },
        )
        .unwrap();
    assert_eq!(
        outcome_within(&handle).unwrap().status,
        TurnStatus::Succeeded
    );
    let history = runtime.inspector().session_history(&id, 1).unwrap();
    let request_events: Vec<_> = history
        .events
        .iter()
        .filter(|event| event.request_id.as_deref() == Some(request.request_id.as_str()))
        .collect();
    assert_eq!(
        request_events
            .iter()
            .map(|event| event.event_type)
            .collect::<Vec<_>>(),
        [
            SessionEventType::CapabilityRequestPublished,
            SessionEventType::HostRequestAccepted,
            SessionEventType::HostRequestProgress,
            SessionEventType::CapabilityRequestCompleted,
        ]
    );
    assert_eq!(
        request_events.last().unwrap().host_operation_id.as_deref(),
        Some("operation_1")
    );
    assert!(
        request_events
            .iter()
            .all(|event| event.causation_id == request.causation_id)
    );
    let event_ids: BTreeSet<_> = history.events.iter().map(|event| &event.event_id).collect();
    assert_eq!(event_ids.len(), history.events.len());
    runtime.close_session(&id).unwrap();
}
