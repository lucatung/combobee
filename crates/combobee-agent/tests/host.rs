mod common;

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::task::{Context, Poll, Wake, Waker};
use std::thread::Thread;
use std::time::Duration;

use combobee_agent::agent::{TurnHandle, TurnStatus};
use combobee_agent::broker::{
    CancelReason, CapabilityRequest, HostError, HostReport, ReportError, RequestKey, RequestLimits,
    RequestStatus,
};
use combobee_agent::event::{Delivery, EventData, Scope, Topic};
use combobee_agent::model::{Script, ScriptedProvider};
use combobee_agent::queue::{HostEvent, HostEventQueue};
use combobee_agent::runtime::{Runtime, RuntimeConfig};
use serde_json::json;

use common::{
    WAIT_LIMIT, action, catalogue, config, echo, outcome_within, recv_within, reply, runtime, spec,
    turn,
};

fn session(runtime: &Runtime, scripts: Vec<Script>) -> String {
    runtime
        .create_session(config(Arc::new(ScriptedProvider::new(scripts))))
        .unwrap()
}

fn next_request(queue: &HostEventQueue) -> CapabilityRequest {
    match recv_within(queue) {
        Some(HostEvent::Request(request)) => *request,
        other => panic!("expected a request, got {other:?}"),
    }
}

fn status(runtime: &Runtime, key: &RequestKey) -> RequestStatus {
    runtime.inspector().request(key).unwrap().value.status
}

#[test]
fn a_ui_thread_drains_the_queue_after_a_wake_and_reports_outcomes() {
    let runtime = runtime();
    let session_id = session(
        &runtime,
        vec![echo(json!({"text": "hello"})), reply("done")],
    );
    let (wake, woken) = mpsc::channel::<()>();
    let queue = runtime.host_event_queue();
    queue.set_wake(Some(Arc::new(move || {
        let _ = wake.send(());
    })));
    let ui = std::thread::spawn(move || {
        woken.recv().unwrap();
        let Some(HostEvent::Request(request)) = queue.try_recv() else {
            panic!("a request should be queued when the wake fires");
        };
        assert_eq!(request.input, json!({"text": "hello"}));
        let responder = request.responder();
        responder.accepted(Some("command_42".into())).unwrap();
        responder.completed(json!({"text": "hello"})).unwrap();
    });
    let handle = runtime.start_turn(turn(&session_id, "go")).unwrap();
    let outcome = outcome_within(&handle).unwrap();
    assert_eq!(outcome.status, TurnStatus::Succeeded);
    ui.join().unwrap();
    let record = runtime
        .inspector()
        .request(&RequestKey::new(&session_id, "request_1"))
        .unwrap()
        .value;
    assert_eq!(record.host_operation_id.as_deref(), Some("command_42"));
}

#[derive(Default)]
struct WakeCounter(AtomicUsize);

impl Wake for WakeCounter {
    fn wake(self: Arc<Self>) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

fn counting_waker() -> (Arc<WakeCounter>, Waker) {
    let counter = Arc::new(WakeCounter::default());
    let waker = Waker::from(counter.clone());
    (counter, waker)
}

#[test]
fn a_turn_outcome_polls_with_a_waker() {
    let runtime = runtime();
    let session_id = session(
        &runtime,
        vec![echo(json!({"text": "hello"})), reply("done")],
    );
    let handle = runtime.start_turn(turn(&session_id, "go")).unwrap();
    let request = next_request(&runtime.host_event_queue());
    let (counter, waker) = counting_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(matches!(handle.poll_outcome(&mut cx), Poll::Pending));
    assert_eq!(counter.0.load(Ordering::SeqCst), 0);
    runtime
        .report(
            &request.key(),
            HostReport::Completed {
                output: json!({"text": "hello"}),
            },
        )
        .unwrap();
    // The waker is only registered while the turn is pending, so it fires when the turn settles.
    common::wait_until(|| counter.0.load(Ordering::SeqCst) >= 1);
    let Poll::Ready(outcome) = handle.poll_outcome(&mut cx) else {
        panic!("woken before the turn settled");
    };
    let outcome = outcome.unwrap();
    assert_eq!(outcome.status, TurnStatus::Succeeded);
}

#[test]
fn a_request_subscription_polls_with_a_waker() {
    let runtime = runtime();
    let _host = common::spawn_echo_host(&runtime);
    let session_id = session(&runtime, vec![echo(json!({"text": "hi"})), reply("done")]);
    let (mut subscription, _) = runtime
        .inspector()
        .subscribe(spec(Scope::Session(session_id.clone()), &[Topic::Request]))
        .unwrap();
    let (counter, waker) = counting_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(matches!(subscription.poll_recv(&mut cx), Poll::Pending));
    let handle = runtime.start_turn(turn(&session_id, "go")).unwrap();
    outcome_within(&handle).unwrap();
    let mut names = vec![];
    loop {
        match subscription.poll_recv(&mut cx) {
            Poll::Ready(Ok(Delivery::Event(event))) => {
                if let EventData::Lifecycle { name, .. } = event.data {
                    names.push(name);
                }
            }
            Poll::Ready(Ok(Delivery::Lagged { .. })) => panic!("unexpected lag"),
            Poll::Ready(Err(error)) => panic!("{error}"),
            Poll::Pending => break,
        }
    }
    assert_eq!(
        names,
        ["request.published", "request.accepted", "request.completed"]
    );
    common::wait_until(|| counter.0.load(Ordering::SeqCst) >= 1);
}

#[test]
fn request_inspection_streams_lifecycle_events_for_the_session() {
    let runtime = runtime();
    let _host = common::spawn_echo_host(&runtime);
    let session_id = session(&runtime, vec![echo(json!({"text": "hi"})), reply("done")]);
    let (mut subscription, snapshot) = runtime
        .inspector()
        .subscribe(spec(Scope::Session(session_id.clone()), &[Topic::Request]))
        .unwrap();
    assert!(snapshot.value.requests.is_empty());
    let handle = runtime.start_turn(turn(&session_id, "go")).unwrap();
    outcome_within(&handle).unwrap();
    let mut names = vec![];
    while let Some(Delivery::Event(event)) = subscription.try_recv().unwrap() {
        assert_eq!(event.scope.request.as_deref(), Some("request_1"));
        if let EventData::Lifecycle { name, .. } = event.data {
            names.push(name);
        }
    }
    assert_eq!(
        names,
        ["request.published", "request.accepted", "request.completed"]
    );
}

#[test]
fn request_keys_keep_runtimes_with_the_same_request_id_apart() {
    let runtime = common::runtime();
    let other = common::runtime();
    let queue = runtime.host_event_queue();
    let first_id = session(&runtime, vec![echo(json!({"text": "a"})), reply("done")]);
    let second_id = session(&other, vec![echo(json!({"text": "b"}))]);
    let first_turn = runtime.start_turn(turn(&first_id, "go")).unwrap();
    let second_turn = other.start_turn(turn(&second_id, "go")).unwrap();
    let other_queue = other.host_event_queue();
    let first = next_request(&queue);
    let second = next_request(&other_queue);
    assert_eq!(first.request_id, "request_1");
    assert_eq!(second.request_id, "request_1");
    assert_eq!(second.session_id, second_id);
    assert!(runtime.inspector().request(&second.key()).is_err());
    assert!(other.inspector().request(&first.key()).is_err());
    // A request the host has not received cannot be reported on, even with a matching ID.
    assert!(matches!(
        runtime.report(&second.key(), HostReport::Cancelled),
        Err(ReportError::UnknownRequest)
    ));

    runtime
        .report(
            &first.key(),
            HostReport::Completed {
                output: json!({"text": "a"}),
            },
        )
        .unwrap();
    assert_eq!(
        outcome_within(&first_turn).unwrap().status,
        TurnStatus::Succeeded
    );
    assert_eq!(status(&runtime, &first.key()), RequestStatus::Completed);
    assert_eq!(status(&other, &second.key()), RequestStatus::Published);

    second_turn.cancel();
    assert_eq!(
        outcome_within(&second_turn).unwrap().status,
        TurnStatus::Cancelled
    );
    assert!(matches!(
        recv_within(&other_queue),
        Some(HostEvent::CancelRequested { key, reason: CancelReason::TurnCancelled })
            if key == second.key()
    ));
    assert!(second.cancellation.is_cancelled());
    assert!(!first.cancellation.is_cancelled());
    assert!(matches!(
        runtime.report(&first.key(), HostReport::Cancelled),
        Err(ReportError::AlreadyFinal(RequestStatus::Completed))
    ));
    other.report(&second.key(), HostReport::Cancelled).unwrap();
    assert_eq!(status(&runtime, &first.key()), RequestStatus::Completed);
    assert_eq!(status(&other, &second.key()), RequestStatus::Cancelled);
}

#[test]
fn closing_an_in_memory_session_cancels_its_requests_and_forgets_it() {
    let runtime = runtime();
    let session_id = session(&runtime, vec![echo(json!({"text": "slow"}))]);
    let queue = runtime.host_event_queue();
    let handle = runtime.start_turn(turn(&session_id, "go")).unwrap();
    let request = next_request(&queue);
    runtime.report(&request.key(), HostReport::Running).unwrap();

    runtime.close_session(&session_id).unwrap();
    assert_eq!(
        outcome_within(&handle).unwrap().status,
        TurnStatus::Cancelled
    );
    assert!(request.cancellation.is_cancelled());
    // The session is gone, but the host still needs to hear that it should stop.
    assert!(matches!(
        recv_within(&queue),
        Some(HostEvent::CancelRequested { key, .. }) if key == request.key()
    ));
    assert!(queue.try_recv().is_none());
    assert!(runtime.inspector().request(&request.key()).is_err());
    assert!(runtime.inspector().conversation(&session_id).is_err());
    assert!(matches!(
        runtime.report(&request.key(), HostReport::Cancelled),
        Err(ReportError::UnknownRequest)
    ));
    assert!(runtime.start_turn(turn(&session_id, "again")).is_err());
}

#[test]
fn session_removal_wakes_subscribers_without_holding_the_agent_lock() {
    let runtime = runtime();
    let session_id = session(&runtime, vec![]);
    let blocked = Arc::new(AtomicBool::new(false));
    let lifecycle = Arc::new(Mutex::new(Vec::new()));
    let subscription = Arc::new(Mutex::new(
        None::<combobee_agent::event::Subscription<combobee_agent::runtime::RuntimeState>>,
    ));
    let wake = {
        let runtime = Arc::downgrade(&runtime);
        let session_id = session_id.clone();
        let blocked = blocked.clone();
        let lifecycle = lifecycle.clone();
        let subscription = subscription.clone();
        Arc::new(move || {
            if let Some(subscription) = subscription.lock().unwrap().as_mut() {
                while let Some(delivery) = subscription.try_recv().unwrap() {
                    if let Delivery::Event(event) = delivery
                        && let EventData::Lifecycle { name, .. } = &event.data
                    {
                        lifecycle.lock().unwrap().push(name.clone());
                    }
                }
            }
            let runtime = runtime.upgrade().unwrap();
            let session_id = session_id.clone();
            let (done, result) = mpsc::channel();
            let worker = std::thread::spawn(move || {
                done.send(runtime.cancel_session(&session_id)).unwrap();
            });
            if matches!(result.recv_timeout(Duration::from_secs(2)), Ok(Ok(()))) {
                worker.join().unwrap();
            } else {
                blocked.store(true, Ordering::SeqCst);
            }
        })
    };
    let mut specification = spec(Scope::Session(session_id.clone()), &[Topic::Conversation]);
    specification.wake = Some(wake);
    let (receiver, _) = runtime.inspector().subscribe(specification).unwrap();
    *subscription.lock().unwrap() = Some(receiver);

    runtime.close_session(&session_id).unwrap();
    assert_eq!(
        *lifecycle.lock().unwrap(),
        ["session.closed", "session.removed"]
    );
    assert!(!blocked.load(Ordering::SeqCst));
    subscription.lock().unwrap().take();
}

#[test]
fn shutdown_closes_the_queue_after_signalling_outstanding_work() {
    let runtime = runtime();
    let session_id = session(&runtime, vec![echo(json!({"text": "slow"}))]);
    let queue = runtime.host_event_queue();
    let handle = runtime.start_turn(turn(&session_id, "go")).unwrap();
    let request = next_request(&queue);
    runtime.shutdown().unwrap();
    assert_eq!(
        outcome_within(&handle).unwrap().status,
        TurnStatus::Cancelled
    );
    assert!(matches!(
        recv_within(&queue),
        Some(HostEvent::CancelRequested { key, reason: CancelReason::Shutdown })
            if key == request.key()
    ));
    assert!(recv_within(&queue).is_none());
}

#[test]
fn runtime_configuration_is_validated() {
    let config = RuntimeConfig {
        request_limits: RequestLimits {
            queue_capacity: 0,
            ..RequestLimits::default()
        },
        ..RuntimeConfig::default()
    };
    assert!(Runtime::new(config).is_err());

    let config = RuntimeConfig {
        worker_threads: 0,
        ..RuntimeConfig::default()
    };
    assert!(Runtime::new(config).is_err());
}

/// Starts a turn whose model proposes one call of `capability` (such as `test.echo`).
fn start_call(runtime: &Runtime, capability: &str) -> TurnHandle {
    let tool = capability.replace('.', "__");
    let session_id = session(
        runtime,
        vec![
            action("call_1", &tool, json!({"text": capability})),
            reply("done"),
        ],
    );
    runtime.start_turn(turn(&session_id, "go")).unwrap()
}

#[test]
fn refused_reports_are_returned_directly_and_leave_the_request_unchanged() {
    let runtime = runtime();
    let session_id = session(&runtime, vec![echo(json!({"text": "hi"})), reply("done")]);
    let queue = runtime.host_event_queue();
    let handle = runtime.start_turn(turn(&session_id, "go")).unwrap();
    let request = next_request(&queue);

    runtime.report(&request.key(), HostReport::Running).unwrap();
    assert_eq!(status(&runtime, &request.key()), RequestStatus::Running);
    assert!(matches!(
        runtime.report(
            &request.key(),
            HostReport::Rejected(HostError::new("late", "too late"))
        ),
        Err(ReportError::InvalidTransition {
            from: RequestStatus::Running,
            report: "rejected",
        })
    ));
    assert_eq!(status(&runtime, &request.key()), RequestStatus::Running);
    assert!(queue.is_empty(), "a refusal is returned, not queued");

    request
        .responder()
        .completed(json!({"text": "hi"}))
        .unwrap();
    assert_eq!(
        outcome_within(&handle).unwrap().status,
        TurnStatus::Succeeded
    );
}

#[test]
fn an_oversized_completion_fails_the_request_and_returns_the_violation() {
    let runtime = Arc::new(
        Runtime::new(RuntimeConfig {
            request_limits: RequestLimits {
                max_output_bytes: 16,
                ..RequestLimits::default()
            },
            ..RuntimeConfig::default()
        })
        .unwrap(),
    );
    runtime.set_capabilities(catalogue(&["test.echo"]));
    let session_id = session(&runtime, vec![echo(json!({"text": "hi"})), reply("done")]);
    let queue = runtime.host_event_queue();
    let _handle = runtime.start_turn(turn(&session_id, "go")).unwrap();
    let request = next_request(&queue);

    assert!(matches!(
        request
            .responder()
            .completed(json!({"text": "this output is far too large"})),
        Err(ReportError::InvalidOutput(_))
    ));
    assert_eq!(status(&runtime, &request.key()), RequestStatus::Failed);
    assert!(queue.is_empty(), "nothing is bounced back to the queue");
}

#[test]
fn sequential_reports_apply_in_call_order() {
    let runtime = runtime();
    let session_id = session(&runtime, vec![echo(json!({"text": "hi"})), reply("done")]);
    let queue = runtime.host_event_queue();
    let handle = runtime.start_turn(turn(&session_id, "go")).unwrap();
    let request = next_request(&queue);

    let responder = request.responder();
    responder.accepted(Some("op_7".into())).unwrap();
    responder.running().unwrap();
    responder.progress(Some(0.5), None).unwrap();
    responder.completed(json!({"text": "hi"})).unwrap();

    assert_eq!(
        outcome_within(&handle).unwrap().status,
        TurnStatus::Succeeded
    );
    let record = runtime.inspector().request(&request.key()).unwrap().value;
    assert_eq!(record.status, RequestStatus::Completed);
    assert_eq!(record.host_operation_id.as_deref(), Some("op_7"));
    assert!(queue.is_empty(), "no refusal expected");
}

#[test]
fn a_receiving_thread_forwards_events_into_the_hosts_own_channel() {
    let runtime = runtime();
    let queue = runtime.host_event_queue();
    let (sender, receiver) = mpsc::channel();
    let forwarder = std::thread::spawn(move || {
        while let Some(event) = queue.recv() {
            if sender.send(event).is_err() {
                break;
            }
        }
    });

    let handle = start_call(&runtime, "test.echo");
    let Ok(HostEvent::Request(request)) = receiver.recv_timeout(WAIT_LIMIT) else {
        panic!("the request should arrive on the channel");
    };
    request.responder().completed(json!({"text": "x"})).unwrap();
    assert_eq!(
        outcome_within(&handle).unwrap().status,
        TurnStatus::Succeeded
    );
    runtime.shutdown().unwrap();
    forwarder.join().unwrap();
    assert!(receiver.recv_timeout(WAIT_LIMIT).is_err());
}

#[test]
fn a_dispatcher_thread_ends_when_the_runtime_shuts_down() {
    let runtime = runtime();
    let handled = Arc::new(AtomicUsize::new(0));
    let counter = handled.clone();
    let queue = runtime.host_event_queue();
    let dispatcher = std::thread::spawn(move || {
        while let Some(event) = queue.recv() {
            if let HostEvent::Request(request) = event {
                counter.fetch_add(1, Ordering::SeqCst);
                request
                    .responder()
                    .completed(json!({"text": request.input["text"]}))
                    .unwrap();
            }
        }
    });

    let handle = start_call(&runtime, "test.echo");
    assert_eq!(
        outcome_within(&handle).unwrap().status,
        TurnStatus::Succeeded
    );
    assert_eq!(handled.load(Ordering::SeqCst), 1);
    runtime.shutdown().unwrap();
    dispatcher.join().unwrap();
}
#[test]
fn an_async_host_awaits_events_and_answers_through_a_responder() {
    struct Unpark(Thread);
    impl Wake for Unpark {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
    }
    fn block_on<T>(future: impl std::future::Future<Output = T>) -> T {
        let waker = Waker::from(Arc::new(Unpark(std::thread::current())));
        let mut cx = Context::from_waker(&waker);
        let mut future = std::pin::pin!(future);
        loop {
            if let Poll::Ready(value) = future.as_mut().poll(&mut cx) {
                return value;
            }
            std::thread::park();
        }
    }

    let runtime = runtime();
    let queue = runtime.host_event_queue();
    let handle = start_call(&runtime, "test.echo");
    let event = block_on(std::future::poll_fn(|cx| queue.poll_recv(cx)));
    let Some(HostEvent::Request(request)) = event else {
        panic!("expected a request");
    };
    request
        .responder()
        .completed(json!({"text": "ok"}))
        .unwrap();
    assert_eq!(
        outcome_within(&handle).unwrap().status,
        TurnStatus::Succeeded
    );
}

#[test]
fn shutdown_settles_confirmed_cancellations_and_refuses_later_reports() {
    let runtime = runtime();
    let session_id = session(&runtime, vec![echo(json!({"text": "slow"}))]);
    let queue = runtime.host_event_queue();
    let _handle = runtime.start_turn(turn(&session_id, "go")).unwrap();
    let request = next_request(&queue);

    // The host confirms the cancellation before the runtime shuts down; the turn receives the
    // cancelled outcome on its own, so this test only follows the request record.
    request.responder().cancelled().unwrap();
    assert_eq!(status(&runtime, &request.key()), RequestStatus::Cancelled);
    runtime.shutdown().unwrap();
    assert!(matches!(
        runtime.report(&request.key(), HostReport::Running),
        Err(ReportError::AlreadyFinal(RequestStatus::Cancelled))
    ));
}

#[test]
fn a_responder_outlives_the_runtime_but_only_reports_closed() {
    let runtime = runtime();
    let session_id = session(&runtime, vec![echo(json!({"text": "hi"}))]);
    let queue = runtime.host_event_queue();
    let _handle = runtime.start_turn(turn(&session_id, "go")).unwrap();
    let request = next_request(&queue);
    let responder = request.responder();
    runtime.shutdown().unwrap();
    drop(runtime);
    assert!(matches!(
        responder.report(HostReport::Running),
        Err(ReportError::Closed)
    ));
    // Shutdown's cancel signal is still delivered, but nothing is bounced back.
    assert!(matches!(
        recv_within(&queue),
        Some(HostEvent::CancelRequested { key, .. }) if key == request.key()
    ));
    assert!(queue.try_recv().is_none());
}

#[test]
fn dropping_the_runtime_closes_responders_while_turns_still_unwind() {
    let runtime = runtime();
    let session_id = session(&runtime, vec![echo(json!({"text": "hi"}))]);
    let queue = runtime.host_event_queue();
    let _handle = runtime.start_turn(turn(&session_id, "go")).unwrap();
    let request = next_request(&queue);
    let responder = request.responder();

    // The turn owns the broker while it unwinds, so a weak reference alone is not enough to
    // detect the drop.
    drop(runtime);
    assert!(matches!(
        responder.report(HostReport::Running),
        Err(ReportError::Closed)
    ));
}
