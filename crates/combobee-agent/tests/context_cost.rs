mod common;

use std::sync::Arc;
use std::time::{Duration, Instant};

use combobee_agent::agent::TurnStatus;
use combobee_agent::model::ScriptedProvider;

use common::{config, outcome_within, reply, runtime, turn};

const TEXT_BYTES: usize = 200;
const TIMED_TURNS: usize = 10;

#[test]
#[ignore = "measurement probe: run with --ignored --nocapture"]
fn context_cost_probe() {
    for history_turns in [10, 100, 400] {
        let runtime = runtime();
        let user_text = "u".repeat(TEXT_BYTES);
        let provider = Arc::new(ScriptedProvider::new(
            (0..history_turns).map(|_| reply(&"a".repeat(TEXT_BYTES))),
        ));
        let session_id = runtime.create_session(config(provider)).unwrap();
        let mut timed = Duration::ZERO;
        for index in 0..history_turns {
            let started = Instant::now();
            let handle = runtime.start_turn(turn(&session_id, &user_text)).unwrap();
            let outcome = outcome_within(&handle).unwrap();
            assert_eq!(outcome.status, TurnStatus::Succeeded);
            if index + TIMED_TURNS >= history_turns {
                timed += started.elapsed();
            }
        }
        let history = runtime.inspector().session_history(&session_id, 1).unwrap();
        let journal_bytes: usize = history
            .events
            .iter()
            .map(|event| serde_json::to_vec(event).unwrap().len())
            .sum();
        let mean_ms = timed.as_secs_f64() * 1000.0 / TIMED_TURNS as f64;
        eprintln!(
            "history_turns={history_turns} journal_events={} journal_bytes={journal_bytes} \
             mean_last_{TIMED_TURNS}_turn_ms={mean_ms:.3}",
            history.events.len()
        );
    }
}
