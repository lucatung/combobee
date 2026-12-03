//! The `combobee` binary: the ComboBee desktop application.
//!
//! `main` parses options, creates the event loop, the Tokio runtime, and the agent host, and hands
//! them to the winit [`App`]. Everything that must reach the UI thread from elsewhere goes through
//! the event-loop proxy as a [`UserEvent`], so egui, finished agent operations, the host event
//! queue, and the workflow engine share one wake callback. Command-line flags and configuration
//! lookup are documented on `Options` and `AppConfig`.
//!
//! ```text
//! cargo run -p combobee
//! ```

// Release builds hide the console window; debug builds keep it so `--smoke-test` stdout and
// `eprintln!` diagnostics are visible.
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod gui;

use std::error::Error;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use combobee::agent::host::{AgentHost, Options};
use combobee::config::AppConfig;
use combobee_agent::event::WakeCallback;
use combobee_utils::i18n::Language;
use winit::event_loop::{ControlFlow, EventLoop};

use gui::chat::Chat;
use gui::{App, UserEvent, Workspace};

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::parse(std::env::args().skip(1)).unwrap_or_else(|error| error.exit());
    let (config, settings_path) =
        AppConfig::load_with_path(options.config.as_deref(), !options.smoke)?;
    if let Some(language) = config.app.language.as_deref() {
        match language.trim().to_ascii_lowercase().as_str() {
            "zh" | "zh-cn" | "chinese" => Language::Chinese.set(),
            "en" | "english" => Language::English.set(),
            _ => {}
        }
    }
    let event_loop = EventLoop::<UserEvent>::with_user_event().build()?;
    // The loop sleeps until input, a request for a frame, or a host wake arrives.
    event_loop.set_control_flow(ControlFlow::Wait);
    let proxy = event_loop.create_proxy();
    let executor = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    // Shared by the host, the host event queue, and egui. Any of them can call it from its own
    // thread to request a new frame. The flag coalesces the calls: a live run of a workflow that
    // evaluates instantly publishes hundreds of thousands of reports a second, and posting one
    // event per report would flood the event queue and starve the UI thread. At most one repaint
    // event is in flight; the frame that handles it clears the flag, so a wake during the frame
    // still schedules the next one.
    let wake_proxy = proxy.clone();
    let repaint_pending = Arc::new(AtomicBool::new(false));
    let pending = repaint_pending.clone();
    let wake: WakeCallback = Arc::new(move || {
        if !pending.swap(true, Ordering::Release) {
            let _ = wake_proxy.send_event(UserEvent::Repaint);
        }
    });
    let host = AgentHost::with_config(executor.handle().clone(), wake.clone(), config)?;
    let mut chat = Chat::new(host);
    // The smoke test renders and exits without a chat session, so it stays fully offline.
    if !options.smoke {
        chat.load_models();
    }
    let workspace = Workspace::new(chat, wake, executor.handle().clone(), settings_path);
    let mut app = App::new(executor, proxy, workspace, repaint_pending, options.smoke);
    event_loop.run_app(&mut app)?;
    // `App::exiting` has already shut the runtime down; surface any error it recorded.
    if let Some(error) = app.into_failure() {
        return Err(error.into());
    }
    Ok(())
}
