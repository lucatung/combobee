//! The settings modal and its editable TOML representation.

use std::collections::BTreeMap;
use std::fmt::Display;
use std::path::PathBuf;
use std::str::FromStr;

use combobee::agent::host::ProviderChoice;
use combobee::config::{AppConfig, ModelSettings, ProviderSection};
use combobee_utils::i18n::localized;
use egui::{Context, Frame, Id, Layout, RichText, ScrollArea, Ui};

use super::theme;
use super::widgets;

#[derive(Clone, Copy, Eq, PartialEq)]
enum Page {
    Application,
    Agent,
    Providers,
    Models,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum LanguageChoice {
    English,
    Chinese,
}

impl LanguageChoice {
    fn name(self) -> &'static str {
        match self {
            Self::English => "English",
            Self::Chinese => "中文",
        }
    }

    fn config_name(self) -> &'static str {
        match self {
            Self::English => "en",
            Self::Chinese => "zh",
        }
    }
}

struct SettingsDraft {
    default_provider: ProviderChoice,
    language: LanguageChoice,
    max_model_calls: String,
    max_repairs: String,
    request_timeout_secs: String,
    turn_timeout_secs: String,
    host_request_timeout_secs: String,
    compaction_threshold_percent: String,
    reserved_output_tokens: String,
    max_provider_retries: String,
    session_instructions: String,
    ollama: ProviderDraft,
    deepseek: ProviderDraft,
    openai: ProviderDraft,
    models: Vec<ModelDraft>,
    provider: ProviderChoice,
}

impl SettingsDraft {
    fn from_config(config: &AppConfig) -> Self {
        Self {
            default_provider: config.default_provider(),
            language: match config.app.language.as_deref() {
                Some(language)
                    if matches!(
                        language.trim().to_ascii_lowercase().as_str(),
                        "zh" | "zh-cn" | "chinese"
                    ) =>
                {
                    LanguageChoice::Chinese
                }
                _ => LanguageChoice::English,
            },
            max_model_calls: optional_to_string(config.agent.max_model_calls),
            max_repairs: optional_to_string(config.agent.max_repairs),
            request_timeout_secs: optional_to_string(config.agent.request_timeout_secs),
            turn_timeout_secs: optional_to_string(config.agent.turn_timeout_secs),
            host_request_timeout_secs: optional_to_string(config.agent.host_request_timeout_secs),
            compaction_threshold_percent: optional_to_string(
                config.agent.compaction_threshold_percent,
            ),
            reserved_output_tokens: optional_to_string(config.agent.reserved_output_tokens),
            max_provider_retries: optional_to_string(config.agent.max_provider_retries),
            session_instructions: config
                .agent
                .session_instructions
                .clone()
                .unwrap_or_default(),
            ollama: ProviderDraft::from_config(&config.providers.ollama),
            deepseek: ProviderDraft::from_config(&config.providers.deepseek),
            openai: ProviderDraft::from_config(&config.providers.openai),
            models: config
                .models
                .iter()
                .map(|(pattern, settings)| ModelDraft::from_config(pattern, settings))
                .collect(),
            provider: config.default_provider(),
        }
    }

    fn to_config(&self) -> Result<AppConfig, String> {
        let compaction_threshold = parse_optional(
            &self.compaction_threshold_percent,
            "Compaction threshold (%)",
        )?;
        if let Some(percent) = compaction_threshold
            && !(1..=100).contains(&percent)
        {
            return Err("Compaction threshold (%) must be between 1 and 100.".into());
        }

        let mut models = BTreeMap::new();
        for model in &self.models {
            let pattern = model.pattern.trim();
            if pattern.is_empty() {
                return Err("Model pattern must not be empty.".into());
            }
            if models
                .insert(pattern.to_owned(), model.to_config()?)
                .is_some()
            {
                return Err(format!("Model pattern \"{pattern}\" is duplicated."));
            }
        }

        Ok(AppConfig {
            app: combobee::config::AppSection {
                default_provider: Some(provider_name(self.default_provider).to_owned()),
                language: Some(self.language.config_name().to_owned()),
            },
            agent: combobee::config::AgentSection {
                max_model_calls: parse_optional(&self.max_model_calls, "Maximum model calls")?,
                max_repairs: parse_optional(&self.max_repairs, "Maximum repairs")?,
                request_timeout_secs: parse_optional(
                    &self.request_timeout_secs,
                    "Request timeout (seconds)",
                )?,
                turn_timeout_secs: parse_optional(
                    &self.turn_timeout_secs,
                    "Turn timeout (seconds)",
                )?,
                host_request_timeout_secs: parse_optional(
                    &self.host_request_timeout_secs,
                    "Host request timeout (seconds)",
                )?,
                compaction_threshold_percent: compaction_threshold,
                reserved_output_tokens: parse_optional(
                    &self.reserved_output_tokens,
                    "Reserved output tokens",
                )?,
                max_provider_retries: parse_optional(
                    &self.max_provider_retries,
                    "Provider retries",
                )?,
                session_instructions: optional_text(&self.session_instructions),
            },
            providers: combobee::config::ProvidersSection {
                ollama: self.ollama.to_config()?,
                deepseek: self.deepseek.to_config()?,
                openai: self.openai.to_config()?,
            },
            models,
        })
    }

    fn provider_mut(&mut self) -> &mut ProviderDraft {
        match self.provider {
            ProviderChoice::OpenAi => &mut self.openai,
            ProviderChoice::DeepSeek => &mut self.deepseek,
            ProviderChoice::Ollama => &mut self.ollama,
        }
    }
}

struct ProviderDraft {
    base_url: String,
    api_key_env: String,
    timeout_secs: String,
    max_response_bytes: String,
    default_model: String,
    context_window: String,
    max_output_tokens: String,
    temperature: String,
}

impl ProviderDraft {
    fn from_config(config: &ProviderSection) -> Self {
        Self {
            base_url: config.base_url.clone().unwrap_or_default(),
            api_key_env: config.api_key_env.clone().unwrap_or_default(),
            timeout_secs: optional_to_string(config.timeout_secs),
            max_response_bytes: optional_to_string(config.max_response_bytes),
            default_model: config.default_model.clone().unwrap_or_default(),
            context_window: optional_to_string(config.context_window),
            max_output_tokens: optional_to_string(config.max_output_tokens),
            temperature: optional_to_string(config.temperature),
        }
    }

    fn to_config(&self) -> Result<ProviderSection, String> {
        Ok(ProviderSection {
            base_url: optional_text(&self.base_url),
            api_key_env: optional_text(&self.api_key_env),
            timeout_secs: parse_optional(&self.timeout_secs, "Provider timeout (seconds)")?,
            max_response_bytes: parse_optional(&self.max_response_bytes, "Maximum response bytes")?,
            default_model: optional_text(&self.default_model),
            context_window: parse_optional(&self.context_window, "Context window")?,
            max_output_tokens: parse_optional(&self.max_output_tokens, "Maximum output tokens")?,
            temperature: parse_optional(&self.temperature, "Temperature")?,
        })
    }
}

struct ModelDraft {
    pattern: String,
    context_window: String,
    max_output_tokens: String,
    temperature: String,
}

impl ModelDraft {
    fn from_config(pattern: &str, config: &ModelSettings) -> Self {
        Self {
            pattern: pattern.to_owned(),
            context_window: optional_to_string(config.context_window),
            max_output_tokens: optional_to_string(config.max_output_tokens),
            temperature: optional_to_string(config.temperature),
        }
    }

    fn to_config(&self) -> Result<ModelSettings, String> {
        Ok(ModelSettings {
            context_window: parse_optional(&self.context_window, "Model context window")?,
            max_output_tokens: parse_optional(
                &self.max_output_tokens,
                "Model maximum output tokens",
            )?,
            temperature: parse_optional(&self.temperature, "Model temperature")?,
        })
    }
}

enum Action {
    None,
    Cancel,
    Save,
}

pub(super) struct Settings {
    path: Option<PathBuf>,
    open: bool,
    page: Page,
    draft: Option<SettingsDraft>,
    error: Option<String>,
}

impl Settings {
    pub(super) fn new(path: Option<PathBuf>) -> Self {
        Self {
            path,
            open: false,
            page: Page::Application,
            draft: None,
            error: None,
        }
    }

    pub(super) fn open(&mut self, config: &AppConfig) {
        self.draft = Some(SettingsDraft::from_config(config));
        self.page = Page::Application;
        self.error = None;
        self.open = true;
    }

    pub(super) fn show(&mut self, ctx: &Context) -> Option<AppConfig> {
        if !self.open {
            return None;
        }

        let response = egui::Modal::new(Id::unique("settings-modal"))
            .frame(
                Frame::NONE
                    .fill(theme::PANEL)
                    .inner_margin(20.0)
                    .stroke(theme::stroke(1.0, theme::CONTROL_BORDER)),
            )
            .show(ctx, |ui| {
                ui.set_min_width(680.0);
                ui.set_max_width(720.0);
                ui.heading(localized!("Settings", "设置"));
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(localized!("Configuration file", "配置文件"))
                            .small()
                            .color(theme::TEXT_DIM),
                    );
                    let path = self
                        .path
                        .as_ref()
                        .map(|path| path.display().to_string())
                        .unwrap_or_else(|| localized!("Unavailable", "不可用").to_owned());
                    ui.add(
                        egui::Label::new(
                            RichText::new(path).small().monospace().color(theme::TEXT),
                        )
                        .wrap(),
                    );
                });
                ui.add_space(12.0);
                widgets::segmented(
                    ui,
                    ui.available_width(),
                    &mut self.page,
                    &[
                        (Page::Application, localized!("Application", "应用")),
                        (Page::Agent, localized!("Agent", "智能体")),
                        (Page::Providers, localized!("Providers", "提供商")),
                        (Page::Models, localized!("Models", "模型")),
                    ],
                );
                ui.add_space(12.0);
                let page = self.page;
                let Some(draft) = &mut self.draft else {
                    return Action::Cancel;
                };
                ScrollArea::vertical()
                    .id_salt("settings-content")
                    .max_height(500.0)
                    .auto_shrink([false, false])
                    .show(ui, |ui| Self::show_page(ui, page, draft));

                if let Some(error) = &self.error {
                    ui.add_space(8.0);
                    ui.label(RichText::new(error).color(theme::WARNING));
                }

                ui.add_space(12.0);
                ui.with_layout(Layout::right_to_left(egui::Align::Center), |ui| {
                    let save = ui.button(localized!("Save settings", "保存设置"));
                    let cancel = ui.button(localized!("Cancel", "取消"));
                    if save.clicked() {
                        Action::Save
                    } else if cancel.clicked() {
                        Action::Cancel
                    } else {
                        Action::None
                    }
                })
                .inner
            });

        if response.should_close() || matches!(response.inner, Action::Cancel) {
            self.open = false;
            return None;
        }
        if !matches!(response.inner, Action::Save) {
            return None;
        }

        let config = match self.draft.as_ref().expect("settings draft").to_config() {
            Ok(config) => config,
            Err(error) => {
                self.error = Some(error);
                return None;
            }
        };
        let Some(path) = &self.path else {
            self.error = Some("No settings file location is available.".into());
            return None;
        };
        if let Err(error) = config.save(path) {
            self.error = Some(error);
            return None;
        }
        self.open = false;
        Some(config)
    }

    fn show_page(ui: &mut Ui, page: Page, draft: &mut SettingsDraft) {
        match page {
            Page::Application => {
                egui::Grid::new("application-settings")
                    .num_columns(2)
                    .spacing([16.0, 8.0])
                    .show(ui, |ui| {
                        ui.label(localized!("Default provider", "默认提供商"));
                        egui::ComboBox::from_id_salt("settings-default-provider")
                            .selected_text(draft.default_provider.to_string())
                            .show_ui(ui, |ui| {
                                for provider in ProviderChoice::ALL {
                                    ui.selectable_value(
                                        &mut draft.default_provider,
                                        provider,
                                        provider.to_string(),
                                    );
                                }
                            });
                        ui.end_row();

                        ui.label(localized!("Language", "语言"));
                        egui::ComboBox::from_id_salt("settings-language")
                            .selected_text(draft.language.name())
                            .show_ui(ui, |ui| {
                                ui.selectable_value(
                                    &mut draft.language,
                                    LanguageChoice::English,
                                    LanguageChoice::English.name(),
                                );
                                ui.selectable_value(
                                    &mut draft.language,
                                    LanguageChoice::Chinese,
                                    LanguageChoice::Chinese.name(),
                                );
                            });
                        ui.end_row();
                    });
            }
            Page::Agent => {
                settings_grid(ui, "agent-settings", |ui| {
                    text_setting(
                        ui,
                        localized!("Maximum model calls", "最大模型调用次数"),
                        &mut draft.max_model_calls,
                    );
                    text_setting(
                        ui,
                        localized!("Maximum repairs", "最大修复次数"),
                        &mut draft.max_repairs,
                    );
                    text_setting(
                        ui,
                        localized!("Request timeout (seconds)", "请求超时（秒）"),
                        &mut draft.request_timeout_secs,
                    );
                    text_setting(
                        ui,
                        localized!("Turn timeout (seconds)", "单轮超时（秒）"),
                        &mut draft.turn_timeout_secs,
                    );
                    text_setting(
                        ui,
                        localized!("Host request timeout (seconds)", "主机请求超时（秒）"),
                        &mut draft.host_request_timeout_secs,
                    );
                    text_setting(
                        ui,
                        localized!("Compaction threshold (%)", "压缩阈值（%）"),
                        &mut draft.compaction_threshold_percent,
                    );
                    text_setting(
                        ui,
                        localized!("Reserved output tokens", "保留输出令牌数"),
                        &mut draft.reserved_output_tokens,
                    );
                    text_setting(
                        ui,
                        localized!("Provider retries", "提供商重试次数"),
                        &mut draft.max_provider_retries,
                    );
                    ui.label(localized!("Session instructions", "会话指令"));
                    ui.add(
                        egui::TextEdit::multiline(&mut draft.session_instructions)
                            .desired_rows(4)
                            .desired_width(f32::INFINITY),
                    );
                    ui.end_row();
                });
                ui.label(
                    RichText::new(localized!(
                        "Leave a numeric field blank to use the built-in default.",
                        "将数值字段留空可使用内置默认值。"
                    ))
                    .small()
                    .color(theme::TEXT_DIM),
                );
            }
            Page::Providers => {
                egui::ComboBox::from_id_salt("settings-provider")
                    .selected_text(draft.provider.to_string())
                    .show_ui(ui, |ui| {
                        for provider in ProviderChoice::ALL {
                            ui.selectable_value(
                                &mut draft.provider,
                                provider,
                                provider.to_string(),
                            );
                        }
                    });
                ui.add_space(8.0);
                let provider = draft.provider;
                let draft = draft.provider_mut();
                settings_grid(ui, ("provider-settings", provider), |ui| {
                    text_setting(ui, localized!("Base URL", "基础 URL"), &mut draft.base_url);
                    if provider != ProviderChoice::Ollama {
                        text_setting(
                            ui,
                            localized!("API key environment variable", "API 密钥环境变量"),
                            &mut draft.api_key_env,
                        );
                    }
                    text_setting(
                        ui,
                        localized!("Provider timeout (seconds)", "提供商超时（秒）"),
                        &mut draft.timeout_secs,
                    );
                    text_setting(
                        ui,
                        localized!("Maximum response bytes", "最大响应字节数"),
                        &mut draft.max_response_bytes,
                    );
                    text_setting(
                        ui,
                        localized!("Default model", "默认模型"),
                        &mut draft.default_model,
                    );
                    text_setting(
                        ui,
                        localized!("Context window", "上下文窗口"),
                        &mut draft.context_window,
                    );
                    text_setting(
                        ui,
                        localized!("Maximum output tokens", "最大输出令牌数"),
                        &mut draft.max_output_tokens,
                    );
                    text_setting(
                        ui,
                        localized!("Temperature", "温度"),
                        &mut draft.temperature,
                    );
                });
                ui.label(
                    RichText::new(localized!(
                        "Blank optional fields use the provider's built-in default.",
                        "可选字段留空时使用提供商的内置默认值。"
                    ))
                    .small()
                    .color(theme::TEXT_DIM),
                );
            }
            Page::Models => {
                let mut remove = None;
                for (index, model) in draft.models.iter_mut().enumerate() {
                    ui.push_id(index, |ui| {
                        Frame::NONE
                            .fill(theme::SURFACE)
                            .inner_margin(12.0)
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.label(localized!("Pattern", "匹配模式"));
                                    ui.text_edit_singleline(&mut model.pattern);
                                    if ui.button(localized!("Remove", "移除")).clicked() {
                                        remove = Some(index);
                                    }
                                });
                                settings_grid(ui, "model-settings", |ui| {
                                    text_setting(
                                        ui,
                                        localized!("Context window", "上下文窗口"),
                                        &mut model.context_window,
                                    );
                                    text_setting(
                                        ui,
                                        localized!("Maximum output tokens", "最大输出令牌数"),
                                        &mut model.max_output_tokens,
                                    );
                                    text_setting(
                                        ui,
                                        localized!("Temperature", "温度"),
                                        &mut model.temperature,
                                    );
                                });
                            });
                    });
                    ui.add_space(8.0);
                }
                if let Some(index) = remove {
                    draft.models.remove(index);
                }
                if ui
                    .button(localized!("Add model override", "添加模型覆盖"))
                    .clicked()
                {
                    draft.models.push(ModelDraft {
                        pattern: String::new(),
                        context_window: String::new(),
                        max_output_tokens: String::new(),
                        temperature: String::new(),
                    });
                }
            }
        }
    }
}

fn settings_grid(
    ui: &mut Ui,
    id: impl std::hash::Hash + std::fmt::Debug,
    contents: impl FnOnce(&mut Ui),
) {
    egui::Grid::new(id)
        .num_columns(2)
        .spacing([16.0, 8.0])
        .min_col_width(190.0)
        .show(ui, contents);
}

fn text_setting(ui: &mut Ui, label: &str, value: &mut String) {
    ui.label(label);
    ui.text_edit_singleline(value);
    ui.end_row();
}

fn optional_to_string<T: Display>(value: Option<T>) -> String {
    value.map(|value| value.to_string()).unwrap_or_default()
}

fn optional_text(value: &str) -> Option<String> {
    let value = value.trim();
    (!value.is_empty()).then(|| value.to_owned())
}

fn parse_optional<T>(value: &str, label: &str) -> Result<Option<T>, String>
where
    T: FromStr,
    T::Err: Display,
{
    let value = value.trim();
    if value.is_empty() {
        return Ok(None);
    }
    value
        .parse()
        .map(Some)
        .map_err(|error| format!("{label} is invalid: {error}"))
}

fn provider_name(provider: ProviderChoice) -> &'static str {
    match provider {
        ProviderChoice::OpenAi => "openai",
        ProviderChoice::DeepSeek => "deepseek",
        ProviderChoice::Ollama => "ollama",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_draft_round_trips_every_config_section() {
        let original = AppConfig::parse(
            r#"
            [app]
            default_provider = "openai"
            language = "zh"

            [agent]
            max_model_calls = 20
            turn_timeout_secs = 60
            compaction_threshold_percent = 70
            session_instructions = "Keep answers concise."

            [providers.openai]
            base_url = "https://example.test/v1"
            api_key_env = "TEST_OPENAI_KEY"
            timeout_secs = 45
            default_model = "test-model"
            temperature = 0.4

            [models."test-*"]
            context_window = 32768
            max_output_tokens = 2048
            "#,
        )
        .unwrap();

        let restored = SettingsDraft::from_config(&original).to_config().unwrap();
        assert_eq!(restored.default_provider(), ProviderChoice::OpenAi);
        assert_eq!(restored.app.language.as_deref(), Some("zh"));
        assert_eq!(restored.agent.max_model_calls, Some(20));
        assert_eq!(restored.agent.turn_timeout_secs, Some(60));
        assert_eq!(restored.agent.compaction_threshold_percent, Some(70));
        assert_eq!(
            restored.providers.openai.api_key_env.as_deref(),
            Some("TEST_OPENAI_KEY")
        );
        assert_eq!(restored.models["test-*"].max_output_tokens, Some(2048));
    }

    #[test]
    fn settings_draft_rejects_invalid_compaction_threshold() {
        let mut draft = SettingsDraft::from_config(&AppConfig::default());
        draft.compaction_threshold_percent = "101".into();

        let error = draft.to_config().unwrap_err();
        assert!(error.contains("between 1 and 100"));
    }
}
