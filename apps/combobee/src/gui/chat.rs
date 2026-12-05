//! The Agent panel: the provider connection, the conversation, and the composer.
//!
//! [`Chat`] owns the chat state and the agent host, and it is the only place that drains the host
//! event queue: [`Chat::poll`] applies finished host operations and dispatches pending requests
//! once per frame.

use combobee_agent::agent::{ActionCard, Conversation, TranscriptMessage, TurnRecord, TurnState};
use combobee_agent::event::Scope;
use egui::{
    Align, CentralPanel, Frame, Layout, Margin, Panel, RichText, ScrollArea, Sense, Ui, vec2,
};

use combobee::agent::dispatch::Dispatcher;
use combobee::agent::host::{AgentHost, ProviderChoice};
use combobee_utils::i18n::{LocalizedDynamicText, localized};
use combobee_workflow::Workbench;

use super::theme;

/// The panel state, the composer text, and the glue to the agent host.
pub struct Chat {
    pub host: AgentHost,
    dispatcher: Dispatcher,
    /// The provider and model the next connection uses; the panel edits them. The model starts
    /// empty, so the panel asks for one from the provider's list.
    provider: ProviderChoice,
    model: String,
    manual_model_entry: bool,
    /// The provider and model of the open session, if any, so the panel can tell when edits wait
    /// for the next Connect.
    connected: Option<(ProviderChoice, String)>,
    /// Whether the connection card shows the provider and model pickers.
    settings_open: bool,
    /// The chat composer's text.
    input: String,
    /// A transient status message, such as the outcome of a connect.
    pub status: Option<LocalizedDynamicText>,
}

impl Chat {
    /// Creates the panel with the configured default provider and model, and no session.
    pub fn new(host: AgentHost) -> Self {
        let provider = host.config().default_provider();
        let model = host
            .config()
            .default_model(provider)
            .unwrap_or_default()
            .to_owned();
        Self {
            host,
            dispatcher: Dispatcher::new(),
            provider,
            model,
            manual_model_entry: false,
            connected: None,
            settings_open: true,
            input: String::new(),
            status: None,
        }
    }

    /// Asks the selected provider for its model list. The window calls this at startup; a provider
    /// change starts its own request.
    pub fn load_models(&mut self) {
        self.host.load_models(self.provider);
        if !self.model.is_empty() {
            self.host.discover_context(self.provider, &self.model);
        }
    }

    /// Applies everything that happened since the last frame: finished turns and checks, then
    /// every pending host request, which edits `bench`. Poll the workbench first, so a finished
    /// run is visible to the request waiting for it.
    pub fn poll(&mut self, bench: &mut Workbench) {
        self.host.poll();
        if let Some(runtime) = self.host.runtime() {
            let queue = runtime.host_event_queue();
            while let Some(event) = queue.try_recv() {
                self.dispatcher.handle(event, bench);
            }
        }
        self.dispatcher.complete_run(bench);
    }

    /// Whether the agent added or removed nodes since the last call.
    pub fn take_layout_changed(&mut self) -> bool {
        self.dispatcher.take_layout_changed()
    }

    /// Tells the chat that the workbench was swapped for another, so a run the agent is waiting
    /// for, which can no longer finish, is reported as failed.
    pub fn workbench_replaced(&mut self) {
        self.dispatcher.abandon_run();
    }

    /// Draws the panel into `ui`: the connection card, the transcript, and the composer.
    pub fn show(&mut self, ui: &mut Ui) {
        self.connection_card(ui);
        ui.add_space(8.0);
        Panel::bottom("agent-composer")
            .frame(Frame::NONE.inner_margin(Margin {
                top: 8,
                ..Margin::ZERO
            }))
            .show_separator_line(false)
            .show(ui, |ui| self.composer(ui));
        CentralPanel::no_frame().show(ui, |ui| {
            ScrollArea::vertical()
                .id_salt("transcript")
                .auto_shrink([false, false])
                .stick_to_bottom(true)
                .show(ui, |ui| match self.conversation() {
                    Some(conversation) if !conversation.turns.is_empty() => {
                        transcript(ui, &conversation)
                    }
                    _ => self.empty_state(ui),
                });
        });
    }

    /// The open session's conversation, read from the runtime's snapshot.
    ///
    /// Snapshots copy the conversation, which is bounded by the session limits, so this stays
    /// cheap enough to run every frame.
    fn conversation(&self) -> Option<Conversation> {
        let runtime = self.host.runtime()?;
        let session = self.host.session.clone()?;
        let snapshot = runtime.inspector().snapshot(&Scope::Runtime).ok()?;
        snapshot
            .value
            .conversations
            .into_iter()
            .find(|conversation| conversation.session_id == session)
    }

    /// What the transcript shows before the first message. With a session open it offers example
    /// prompts, which fill the composer when clicked.
    fn empty_state(&mut self, ui: &mut Ui) {
        const EXAMPLES: [combobee_workflow::LocalizedText; 2] = [
            combobee_workflow::LocalizedText::new(
                "What operators are available?",
                "有哪些可用的算子？",
            ),
            combobee_workflow::LocalizedText::new(
                "Blur a random image with a Gaussian filter and run it",
                "用高斯滤波模糊一张随机图像并运行",
            ),
        ];
        ui.add_space(36.0);
        ui.vertical_centered(|ui| {
            ui.label(RichText::new(localized!("No conversation yet", "还没有对话")).heading());
            if self.host.session.is_none() {
                ui.label(
                    RichText::new(localized!(
                        "Connect a model provider above to chat with the agent.",
                        "在上方连接模型服务商，即可与智能体对话。"
                    ))
                    .color(theme::TEXT_DIM),
                );
                return;
            }
            ui.label(
                RichText::new(localized!(
                    "Ask the agent to build or run a workflow.",
                    "让智能体搭建或运行工作流。"
                ))
                .color(theme::TEXT_DIM),
            );
            ui.add_space(10.0);
            for example in EXAMPLES {
                let prompt = (example).render();
                let chip = egui::Button::new(RichText::new(prompt).color(theme::TEXT_DIM)).wrap();
                if ui.add(chip).clicked() {
                    self.input = prompt.to_owned();
                }
            }
        });
    }

    /// The session summary, and the provider and model pickers when unfolded.
    fn connection_card(&mut self, ui: &mut Ui) {
        Frame::NONE
            .fill(theme::SURFACE)
            .inner_margin(Margin::same(12))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                // The card is as light as an ordinary button, so its buttons are inset darker.
                let inactive = &mut ui.visuals_mut().widgets.inactive;
                inactive.bg_fill = theme::CANVAS;
                inactive.weak_bg_fill = theme::CANVAS;
                ui.horizontal(|ui| {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let label = if self.settings_open {
                            localized!("Hide", "收起")
                        } else {
                            localized!("Expand", "展开")
                        };
                        if ui.button(label).clicked() {
                            self.settings_open = !self.settings_open;
                        }
                        ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                            let (summary, color) = match &self.connected {
                                Some((provider, model)) => {
                                    (format!("{provider} · {model}"), theme::OK)
                                }
                                None => (
                                    localized!("Not connected", "未连接").into(),
                                    theme::TEXT_FAINT,
                                ),
                            };
                            let (dot, _) = ui.allocate_exact_size(vec2(10.0, 10.0), Sense::hover());
                            ui.painter().circle_filled(dot.center(), 4.5, color);
                            ui.add(egui::Label::new(RichText::new(summary).strong()).truncate());
                        });
                    });
                });
                if self.settings_open {
                    ui.add_space(6.0);
                    self.connection_controls(ui);
                }
            });
    }

    /// The provider and model pickers and the connection buttons. Connecting only opens a
    /// session; the model list, Check, and Send are the network operations.
    fn connection_controls(&mut self, ui: &mut Ui) {
        let previous = self.provider;
        ui.add_enabled_ui(self.host.session.is_none(), |ui| {
            ui.horizontal_wrapped(|ui| {
                egui::ComboBox::from_id_salt("provider-choice")
                    .width(110.0)
                    .truncate()
                    .selected_text(previous.to_string())
                    .show_ui(ui, |ui| {
                        for provider in ProviderChoice::ALL {
                            ui.selectable_value(&mut self.provider, provider, provider.to_string());
                        }
                    });
                ui.checkbox(
                    &mut self.manual_model_entry,
                    localized!("Enter model manually", "手动输入模型"),
                );
            });
            if previous != self.provider {
                self.model = self
                    .host
                    .config()
                    .default_model(self.provider)
                    .unwrap_or_default()
                    .to_owned();
                self.host.load_models(self.provider);
            }
            if self.manual_model_entry {
                ui.add(
                    egui::TextEdit::singleline(&mut self.model)
                        .desired_width(f32::INFINITY)
                        .hint_text(localized!("Model name", "模型名称")),
                );
            } else {
                ui.horizontal(|ui| {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui
                            .add_enabled(
                                !self.host.loading_models,
                                egui::Button::new(localized!("Refresh", "刷新")),
                            )
                            .clicked()
                        {
                            self.host.load_models(self.provider);
                        }
                        egui::ComboBox::from_id_salt("model-choice")
                            .width(ui.available_width())
                            .truncate()
                            .selected_text(if self.model.is_empty() {
                                localized!("Select model", "选择模型")
                            } else {
                                &self.model
                            })
                            .show_ui(ui, |ui| {
                                if self.host.models.is_empty() {
                                    ui.label(if self.host.loading_models {
                                        localized!("Loading models...", "正在加载模型…")
                                    } else {
                                        localized!("No models listed", "没有可用模型")
                                    });
                                }
                                for model in &self.host.models {
                                    if ui
                                        .selectable_value(&mut self.model, model.clone(), model)
                                        .changed()
                                    {
                                        self.host.discover_context(self.provider, &self.model);
                                    }
                                }
                            });
                    });
                });
                if let Some(status) = &self.host.models_status {
                    ui.label(
                        RichText::new(status.render())
                            .small()
                            .color(theme::TEXT_FAINT),
                    );
                }
            }
        });
        ui.add_space(2.0);
        ui.horizontal_wrapped(|ui| {
            let idle = !self.host.busy() && !self.host.checking;
            let connect = egui::Button::new(localized!("Connect", "连接"));
            if ui
                .add_enabled(idle && self.host.session.is_none(), connect)
                .clicked()
            {
                match self.host.connect_environment(self.provider, &self.model) {
                    Ok(()) => {
                        self.connected = Some((self.provider, self.model.clone()));
                        self.status =
                            Some(LocalizedDynamicText::new("Session opened", "会话已建立"));
                        self.settings_open = false;
                    }
                    Err(error) => {
                        self.status = Some(LocalizedDynamicText::new(
                            format!("Error: {error}"),
                            format!("错误：{error}"),
                        ));
                    }
                }
            }
            if ui
                .add_enabled(
                    self.host.session.is_some() && idle,
                    egui::Button::new(localized!("Disconnect", "断开连接")),
                )
                .clicked()
            {
                match self.host.disconnect() {
                    Ok(()) => self.connected = None,
                    Err(error) => {
                        self.status = Some(LocalizedDynamicText::new(
                            format!("Error: {error}"),
                            format!("错误：{error}"),
                        ));
                    }
                }
            }
            if ui
                .add_enabled(
                    self.host.session.is_some() && !self.host.checking,
                    egui::Button::new(localized!("Check", "检测")),
                )
                .on_hover_text(localized!(
                    "Send a small request to confirm the provider answers",
                    "发送一个小请求，确认服务商可用"
                ))
                .clicked()
                && let Err(error) = self.host.check()
            {
                self.status = Some(LocalizedDynamicText::new(
                    format!("Error: {error}"),
                    format!("错误：{error}"),
                ));
            }
        });
        if self.connected.is_some() {
            ui.label(RichText::new(self.host.provider_status.render()).color(theme::TEXT_DIM));
        }
        let note = match &self.connected {
            Some((choice, _)) => (connection_warning(*choice)).render(),
            None => localized!(
                "Offline until you connect. Only the model list, Check, and Send contact the provider.",
                "连接前处于离线状态。只有模型列表、检测和发送会联系服务商。"
            ),
        };
        ui.label(RichText::new(note).small().color(theme::TEXT_FAINT));
    }

    /// The message box and the Send and Stop buttons. Enter sends and Shift+Enter adds a line.
    fn composer(&mut self, ui: &mut Ui) {
        let input_id = egui::Id::unique("chat-composer");
        let can_send = self.host.session.is_some() && !self.host.busy();
        // The Enter press must be consumed before the text edit is added below: the multiline
        // editor reads the same input events and would otherwise insert a newline. Focus is
        // checked from memory because the editor has not been shown yet this frame.
        let mut send =
            can_send && ui.memory(|memory| memory.has_focus(input_id)) && consume_submit_key(ui);
        Frame::NONE
            .fill(theme::SURFACE)
            .inner_margin(Margin::same(10))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.add(
                    egui::TextEdit::multiline(&mut self.input)
                        .id(input_id)
                        .frame(Frame::NONE)
                        .hint_text(localized!("Message the agent", "给智能体发消息"))
                        .desired_rows(2)
                        .desired_width(f32::INFINITY),
                );
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(localized!(
                            "Enter sends · Shift+Enter adds a line",
                            "Enter 发送 · Shift+Enter 换行"
                        ))
                        .small()
                        .color(theme::TEXT_FAINT),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if self.host.busy() {
                            let stop = egui::Button::new(
                                RichText::new(localized!("Stop", "停止")).color(theme::ERROR),
                            );
                            if ui.add(stop).clicked() {
                                self.host.stop_turn();
                            }
                            ui.add(egui::Spinner::new().size(18.0));
                        } else {
                            let button = egui::Button::new(localized!("Send", "发送"));
                            if ui.add_enabled(can_send, button).clicked() {
                                send = true;
                            }
                        }
                    });
                });
            });
        if send && !self.input.trim().is_empty() {
            match self.host.send(self.input.clone()) {
                Ok(()) => self.input.clear(),
                Err(error) => {
                    self.status = Some(LocalizedDynamicText::new(
                        format!("Error: {error}"),
                        format!("错误：{error}"),
                    ));
                }
            }
        }
        if let Some(status) = &self.host.status {
            ui.label(
                RichText::new(status.render())
                    .small()
                    .color(theme::TEXT_DIM),
            );
        }
    }
}

/// Consumes a plain Enter press so the composer submits instead of adding a newline.
///
/// Only a fresh press without modifiers counts, so Shift+Enter still reaches the editor and
/// holding the key does not send repeatedly. Returns whether one was consumed.
fn consume_submit_key(ui: &Ui) -> bool {
    ui.input_mut(|input| {
        let mut submit = false;
        input.events.retain(|event| {
            let matched = matches!(
                event,
                egui::Event::Key {
                    key: egui::Key::Enter,
                    pressed: true,
                    repeat: false,
                    modifiers,
                    ..
                } if modifiers.is_none()
            );
            submit |= matched;
            !matched
        });
        submit
    })
}

fn connection_warning(choice: ProviderChoice) -> combobee_workflow::LocalizedText {
    match choice {
        ProviderChoice::OpenAi => combobee_workflow::LocalizedText::new(
            "Send, Check, and refresh use the remote OpenAI API.",
            "发送、检测和刷新会使用远程 OpenAI API。",
        ),
        ProviderChoice::DeepSeek => combobee_workflow::LocalizedText::new(
            "Send, Check, and refresh use the remote DeepSeek API.",
            "发送、检测和刷新会使用远程 DeepSeek API。",
        ),
        ProviderChoice::Ollama => combobee_workflow::LocalizedText::new(
            "Send, Check, and refresh use Ollama; OLLAMA_BASE_URL may point off-machine.",
            "发送、检测和刷新会使用 Ollama；OLLAMA_BASE_URL 可能指向远程机器。",
        ),
    }
}

fn transcript(ui: &mut Ui, conversation: &Conversation) {
    if conversation.truncated {
        ui.label(
            RichText::new(localized!(
                "Earlier turns were trimmed.",
                "较早的对话已被裁剪。"
            ))
            .small()
            .color(theme::TEXT_FAINT),
        );
    }
    for turn in &conversation.turns {
        transcript_turn(ui, turn);
    }
}

fn transcript_turn(ui: &mut Ui, turn: &TurnRecord) {
    for message in &turn.messages {
        transcript_message(ui, message);
    }
    if let Some(error) = &turn.error {
        let error = error.to_string();
        Frame::NONE
            .fill(theme::ERROR_WASH)
            .inner_margin(Margin::symmetric(10, 8))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(RichText::new(error).small().color(theme::ERROR));
            });
        ui.add_space(8.0);
    } else if turn.state != TurnState::Finished {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(match turn.state {
                    TurnState::Thinking => localized!("Thinking", "思考中"),
                    TurnState::Streaming => localized!("Writing", "生成中"),
                    TurnState::AwaitingHost => {
                        localized!("Waiting for the workspace", "等待工作区")
                    }
                    TurnState::Repairing => localized!("Adjusting the proposal", "调整方案中"),
                    TurnState::Finished => "",
                })
                .small()
                .color(theme::TEXT_DIM),
            );
        });
        ui.add_space(8.0);
    }
}

fn transcript_message(ui: &mut Ui, message: &TranscriptMessage) {
    let user = message.role == "user";
    if message.text.is_empty() && message.reasoning.is_empty() && message.actions.is_empty() {
        return;
    }
    let width = ui.available_width();
    let layout = if user {
        Layout::top_down(Align::Max)
    } else {
        Layout::top_down(Align::Min)
    };
    ui.with_layout(layout, |ui| {
        ui.set_max_width(width);
        if !message.text.is_empty() {
            let fill = if user {
                theme::ACCENT_TINT
            } else {
                theme::SURFACE
            };
            Frame::NONE
                .fill(fill)
                .inner_margin(Margin::symmetric(12, 9))
                .show(ui, |ui| {
                    ui.set_max_width(width * 0.9);
                    ui.label(&message.text);
                });
        }
        if !message.reasoning.is_empty() {
            egui::CollapsingHeader::new(
                RichText::new(localized!("Reasoning", "思维过程"))
                    .small()
                    .color(theme::TEXT_DIM),
            )
            .show(ui, |ui| {
                ui.label(
                    RichText::new(&message.reasoning)
                        .small()
                        .color(theme::TEXT_DIM),
                );
            });
        }
        for action in &message.actions {
            transcript_action(ui, action);
        }
    });
    ui.add_space(8.0);
}

fn transcript_action(ui: &mut Ui, action: &ActionCard) {
    // The stable English state strings come from the agent's transcript; the interface text is
    // selected here, beside the color each state is shown in.
    let (color, state) = match action.state.as_str() {
        "proposed" => (theme::WARNING, localized!("proposed", "已提出").into()),
        "published" => (theme::WARNING, localized!("published", "已发布").into()),
        "accepted" => (theme::WARNING, localized!("accepted", "已接收").into()),
        "awaiting_approval" => (
            theme::WARNING,
            localized!("awaiting_approval", "等待批准").into(),
        ),
        "running" => (theme::WARNING, localized!("running", "运行中").into()),
        "cancel_requested" => (
            theme::WARNING,
            localized!("cancel_requested", "已请求取消").into(),
        ),
        "completed" => (theme::OK, localized!("completed", "已完成").into()),
        "succeeded" => (theme::OK, localized!("succeeded", "成功").into()),
        "failed" => (theme::ERROR, localized!("failed", "失败").into()),
        "rejected" => (theme::ERROR, localized!("rejected", "已拒绝").into()),
        "cancelled" => (theme::ERROR, localized!("cancelled", "已取消").into()),
        "timed_out" => (theme::ERROR, localized!("timed_out", "已超时").into()),
        "indeterminate" => (
            theme::WARNING,
            localized!("indeterminate", "结果待定").into(),
        ),
        other => (theme::WARNING, other.to_owned()),
    };
    Frame::NONE
        .fill(theme::CANVAS)
        .inner_margin(Margin::symmetric(10, 6))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.spacing_mut().interact_size.y = 18.0;
            ui.spacing_mut().item_spacing.y = 2.0;
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(action.name.replace("__", "."))
                        .monospace()
                        .small(),
                );
                ui.label(RichText::new(state).small().color(color));
            });
            egui::CollapsingHeader::new(
                RichText::new(localized!("Details", "详情"))
                    .small()
                    .color(theme::TEXT_DIM),
            )
            .id_salt(&action.action_id)
            .show(ui, |ui| {
                ui.label(
                    RichText::new(
                        serde_json::to_string_pretty(&action.arguments_summary)
                            .expect("JSON value"),
                    )
                    .monospace()
                    .small(),
                );
                if let Some(result) = &action.result {
                    ui.label(
                        RichText::new(serde_json::to_string_pretty(result).expect("JSON value"))
                            .monospace()
                            .small()
                            .color(theme::TEXT_RESULT),
                    );
                }
            });
        });
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    #[test]
    fn model_controls_keep_the_panel_width() {
        let executor = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let host = AgentHost::new(executor.handle().clone(), Arc::new(|| {})).unwrap();
        let mut chat = Chat::new(host);
        assert!(!chat.manual_model_entry);

        for width in [300.0, 368.0] {
            let context = egui::Context::default();
            theme::apply(&context);
            let draw = |chat: &mut Chat| {
                let mut actual_width = 0.0;
                let mut output = context.run_ui(
                    egui::RawInput {
                        screen_rect: Some(egui::Rect::from_min_size(
                            egui::Pos2::ZERO,
                            vec2(1000.0, 700.0),
                        )),
                        ..Default::default()
                    },
                    |ui| {
                        actual_width = Panel::right("side")
                            .frame(Frame::NONE.inner_margin(Margin::symmetric(14, 10)))
                            .default_size(width)
                            .size_range(300.0..=620.0)
                            .resizable(true)
                            .show(ui, |ui| chat.show(ui))
                            .response
                            .rect
                            .width();
                    },
                );
                output.textures_delta.clear();
                assert_eq!(actual_width, width);
            };

            chat.provider = ProviderChoice::DEFAULT;
            chat.model.clear();
            chat.connected = None;
            chat.manual_model_entry = false;
            chat.settings_open = true;
            draw(&mut chat);

            chat.provider = ProviderChoice::DeepSeek;
            chat.model = "deepseek-flash".into();
            draw(&mut chat);

            chat.model = "deepseek-flash-long-model-name-".repeat(12);
            draw(&mut chat);

            chat.connected = Some((chat.provider, chat.model.clone()));
            chat.settings_open = false;
            draw(&mut chat);

            chat.settings_open = true;
            chat.manual_model_entry = true;
            draw(&mut chat);
        }
    }
}
