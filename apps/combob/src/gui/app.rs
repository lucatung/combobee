//! The winit application: owns the window and the per-frame flow that ties together the egui
//! panels, the agent host, and the renderer.
//!
//! Everything here runs on the UI thread. Other threads reach it only by requesting a frame
//! through the event-loop proxy, which wakes the loop and hands over finished work; the frame then
//! drains the host queue and polls the host for completions.

use std::error::Error;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoopProxy};
use winit::window::{Window, WindowId};

use super::fonts;
use super::icon;
use super::render::Renderer;
use super::theme;
use super::workspace::Workspace;

const SMOKE_FRAMES: u32 = 120;
const SMOKE_TIMEOUT: Duration = Duration::from_secs(120);

pub(crate) enum UserEvent {
    Repaint,
    RepaintAt(Instant),
}

struct WindowState {
    window: Arc<Window>,
    renderer: Renderer,
    input: egui_winit::State,
    context: egui::Context,
}

pub(crate) struct App {
    executor: Option<tokio::runtime::Runtime>,
    proxy: EventLoopProxy<UserEvent>,
    window: Option<WindowState>,
    workspace: Workspace,
    title: String,
    repaint_pending: Arc<AtomicBool>,
    next_repaint: Option<Instant>,
    smoke: bool,
    smoke_start: Option<Instant>,
    smoke_frames: u32,
    started: Instant,
    failure: Option<String>,
}

impl App {
    pub(crate) fn new(
        executor: tokio::runtime::Runtime,
        proxy: EventLoopProxy<UserEvent>,
        workspace: Workspace,
        repaint_pending: Arc<AtomicBool>,
        smoke: bool,
    ) -> Self {
        Self {
            executor: Some(executor),
            proxy,
            window: None,
            workspace,
            title: String::new(),
            repaint_pending,
            next_repaint: None,
            smoke,
            smoke_start: None,
            smoke_frames: 0,
            started: Instant::now(),
            failure: None,
        }
    }

    pub(crate) fn into_failure(self) -> Option<String> {
        self.failure
    }

    fn fail(&mut self, event_loop: &ActiveEventLoop, error: impl ToString) {
        let message = error.to_string();
        eprintln!("{message}");
        self.failure = Some(message);
        event_loop.exit();
    }

    /// Runs one frame: apply host work, build the UI, and render.
    fn redraw(&mut self, event_loop: &ActiveEventLoop) {
        // A wake from here on schedules the next frame instead of merging into this one.
        self.repaint_pending.store(false, Ordering::Release);
        self.next_repaint = None;
        let now = Instant::now();
        let Some(state) = self.window.as_mut() else {
            return;
        };
        let WindowState {
            window,
            renderer,
            input,
            context,
        } = state;
        let size = window.inner_size();
        if size.width == 0 || size.height == 0 {
            return;
        }
        let raw = input.take_egui_input(window);
        let output = context.run_ui(raw, |ui| {
            self.workspace.update(ui, &renderer.adapter_name);
        });
        if self.workspace.close_allowed() {
            event_loop.exit();
            return;
        }
        let title = self.workspace.title();
        if title != self.title {
            window.set_title(&title);
            self.title = title;
        }
        // The loop sleeps between events, so keep requesting frames while something changes
        // without input: a streaming turn or the smoke test.
        if self.workspace.animating() || self.smoke {
            context.request_repaint();
        }
        input.handle_platform_output(window, output.platform_output.clone());
        let background = context.global_style().visuals.panel_fill;
        let rendered = match renderer.render(context, output, background) {
            Ok(rendered) => rendered,
            Err(error) => {
                self.fail(event_loop, error);
                return;
            }
        };
        // Count only frames that were actually presented.
        if self.smoke && rendered {
            let start = *self.smoke_start.get_or_insert(now);
            self.smoke_frames += 1;
            if self.smoke_frames == SMOKE_FRAMES {
                let seconds = start.elapsed().as_secs_f64();
                println!(
                    "combobee smoke: frames={} elapsed_s={seconds:.3} fps={:.1} adapter={}",
                    self.smoke_frames,
                    f64::from(self.smoke_frames - 1) / seconds,
                    renderer.adapter_name
                );
                event_loop.exit();
            }
        }
        if self.smoke && self.started.elapsed() > SMOKE_TIMEOUT {
            self.fail(event_loop, "GPU smoke test timed out");
        }
    }
}

/// The preferred window size, shrunk to fit the primary monitor so a window opened on a small or
/// a high-DPI screen is not clipped.
fn window_size(event_loop: &ActiveEventLoop) -> winit::dpi::LogicalSize<f64> {
    const PREFERRED: winit::dpi::LogicalSize<f64> = winit::dpi::LogicalSize::new(1440.0, 900.0);
    let Some(monitor) = event_loop.primary_monitor() else {
        return PREFERRED;
    };
    let size = monitor.size();
    let scale = monitor.scale_factor();
    let width = size.width as f64 / scale;
    let height = size.height as f64 / scale;
    winit::dpi::LogicalSize::new(
        PREFERRED.width.min(width * 0.9),
        PREFERRED.height.min(height * 0.9),
    )
}

impl ApplicationHandler<UserEvent> for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let result = (|| -> Result<WindowState, Box<dyn Error>> {
            let window = Arc::new(
                event_loop.create_window(
                    Window::default_attributes()
                        .with_title("ComboBee")
                        .with_window_icon(icon::window_icon())
                        .with_theme(Some(winit::window::Theme::Dark))
                        .with_inner_size(window_size(event_loop)),
                )?,
            );
            let renderer = self
                .executor
                .as_ref()
                .expect("tokio runtime active while window is running")
                .block_on(Renderer::new(window.clone()))?;
            println!("GPU: {}", renderer.adapter_name);
            self.workspace.attach_window(window.clone());
            let context = egui::Context::default();
            theme::apply(&context);
            fonts::install(&context);
            // egui may ask for a repaint from any thread, so it goes through the event loop.
            let proxy = self.proxy.clone();
            context.set_request_repaint_callback(move |info| {
                if info.delay.is_zero() {
                    let _ = proxy.send_event(UserEvent::Repaint);
                } else if let Some(when) = Instant::now().checked_add(info.delay) {
                    let _ = proxy.send_event(UserEvent::RepaintAt(when));
                }
            });
            let input = egui_winit::State::new(
                context.clone(),
                egui::ViewportId::ROOT,
                window.as_ref(),
                Some(window.scale_factor() as f32),
                window.theme(),
                None,
            );
            Ok(WindowState {
                window,
                renderer,
                input,
                context,
            })
        })();
        match result {
            Ok(state) => {
                state.window.request_redraw();
                self.window = Some(state);
            }
            Err(error) => self.fail(event_loop, error),
        }
    }

    fn user_event(&mut self, _event_loop: &ActiveEventLoop, event: UserEvent) {
        match event {
            UserEvent::Repaint => {
                self.next_repaint = None;
                if let Some(state) = &self.window {
                    state.window.request_redraw();
                }
            }
            UserEvent::RepaintAt(when) => {
                if when <= Instant::now() {
                    self.next_repaint = None;
                    if let Some(state) = &self.window {
                        state.window.request_redraw();
                    }
                } else {
                    self.next_repaint = Some(match self.next_repaint {
                        Some(existing) => existing.min(when),
                        None => when,
                    });
                }
            }
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        // Handle RedrawRequested before egui-winit, which returns `repaint: true` for it and would
        // otherwise schedule an unconditional redraw every frame.
        if matches!(event, WindowEvent::RedrawRequested) {
            self.redraw(event_loop);
            return;
        }
        let Some(state) = &mut self.window else {
            return;
        };
        let response = state.input.on_window_event(&state.window, &event);
        if response.repaint {
            state.window.request_redraw();
        }
        match event {
            WindowEvent::CloseRequested => {
                self.workspace.request_close();
                if self.workspace.close_allowed() {
                    event_loop.exit();
                } else {
                    state.window.request_redraw();
                }
            }
            WindowEvent::Resized(size) => {
                state.renderer.resize(size.width, size.height);
                state.window.request_redraw();
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        let Some(when) = self.next_repaint else {
            event_loop.set_control_flow(ControlFlow::Wait);
            return;
        };
        if Instant::now() >= when {
            self.next_repaint = None;
            if let Some(state) = &self.window {
                state.window.request_redraw();
            }
            event_loop.set_control_flow(ControlFlow::Wait);
        } else {
            event_loop.set_control_flow(ControlFlow::WaitUntil(when));
        }
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        self.workspace.shutdown();
        self.workspace.chat().host.stop_turn();
        if let Some(runtime) = self.workspace.chat().host.runtime()
            && let Err(error) = runtime.shutdown()
        {
            self.failure = Some(error.to_string());
        }
        // Bound teardown so a slow or unreachable `spawn_blocking` provider probe cannot hang exit.
        if let Some(executor) = self.executor.take() {
            executor.shutdown_timeout(Duration::from_secs(2));
        }
    }
}
