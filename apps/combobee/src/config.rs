//! Application configuration loaded from an optional TOML file.
//!
//! Configuration is layered, so nothing is required out of the box and no model name is hard-coded:
//! built-in provider defaults, then runtime model discovery where a provider supports it, then
//! `[providers.<name>]`, then per-model `[models."<pattern>"]` overrides (an exact match wins over a
//! `*` wildcard, and a longer pattern over a shorter one), then environment variables and CLI
//! flags. A missing default config file is not an error; a missing or unparsable file named with
//! `--config` is.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use combobee_agent::agent::AgentLimits;
use combobee_agent::model::{GenerationSettings, ModelProvider};
use combobee_agent::providers::{
    DeepSeekConfig, DeepSeekProvider, OllamaConfig, OllamaProvider, OpenAiConfig, OpenAiProvider,
};
use serde::{Deserialize, Serialize};

use crate::agent::host::ProviderChoice;

/// Default configuration template shipped with the application and embedded in the binary.
pub const DEFAULT_SETTINGS_TOML: &str = include_str!("../settings.toml");

/// Default context window for cloud providers when not overridden by config.
const DEFAULT_CLOUD_CONTEXT_WINDOW: usize = 128_000;

/// Default context window for Ollama when neither runtime discovery nor config provides one.
const DEFAULT_OLLAMA_CONTEXT_WINDOW: usize = 32_768;

/// Top-level TOML configuration for ComboBee.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct AppConfig {
    pub app: AppSection,
    pub agent: AgentSection,
    pub providers: ProvidersSection,
    /// Per-model settings keyed by exact model ID or a wildcard pattern using `*`
    /// (for example `"deepseek-*"` or `"qwen*"`).
    pub models: BTreeMap<String, ModelSettings>,
}

impl AppConfig {
    /// Parses a TOML configuration document.
    ///
    /// # Errors
    ///
    /// Returns a human-readable error if the TOML syntax or field types are invalid.
    pub fn parse(toml_text: &str) -> Result<Self, String> {
        toml::from_str(toml_text).map_err(|error| format!("invalid config: {error}"))
    }

    /// Serializes this configuration as a human-readable TOML document.
    ///
    /// # Errors
    ///
    /// Returns an error if the configuration cannot be represented as TOML.
    pub fn to_toml(&self) -> Result<String, String> {
        toml::to_string_pretty(self).map_err(|error| format!("failed to serialize config: {error}"))
    }

    /// Writes this configuration to `path`, creating its parent directory when needed.
    ///
    /// # Errors
    ///
    /// Returns an error if serialization or any filesystem operation fails.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        let text = self.to_toml()?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|error| {
                format!(
                    "failed to create config directory {}: {error}",
                    parent.display()
                )
            })?;
        }
        std::fs::write(path, text)
            .map_err(|error| format!("failed to write config {}: {error}", path.display()))
    }

    /// Loads configuration in precedence order:
    ///
    /// 1. `explicit_path` (CLI `--config`)
    /// 2. `COMBOBEE_CONFIG` environment variable
    /// 3. `settings.toml` next to the current executable
    /// 4. Platform user config path (`%APPDATA%\combobee\settings.toml` on Windows,
    ///    `$XDG_CONFIG_HOME/combobee/settings.toml` or `~/.config/combobee/settings.toml` on Unix)
    ///
    /// When no explicit path is given and neither (3) nor (4) exists, writes
    /// [`DEFAULT_SETTINGS_TOML`] to the user config path if `create_default` is `true` (ignoring
    /// write errors on read-only environments) and returns the parsed template. If writing fails,
    /// built-in defaults are returned instead.
    ///
    /// # Errors
    ///
    /// Returns an error if an explicit path cannot be read or if an existing file cannot be parsed.
    pub fn load(explicit_path: Option<&Path>, create_default: bool) -> Result<Self, String> {
        Self::load_with_path(explicit_path, create_default).map(|(config, _)| config)
    }

    /// Loads configuration and returns the path to save future edits to.
    ///
    /// The returned path is present whenever a path-based config source is available. A missing
    /// explicit path or `COMBOBEE_CONFIG` path is still an error.
    ///
    /// # Errors
    ///
    /// Returns an error if an explicit path cannot be read or if an existing file cannot be parsed.
    pub fn load_with_path(
        explicit_path: Option<&Path>,
        create_default: bool,
    ) -> Result<(Self, Option<PathBuf>), String> {
        if let Some(path) = explicit_path {
            return Self::load_file(path).map(|config| (config, Some(path.to_owned())));
        }
        if let Some(env_path) = std::env::var_os("COMBOBEE_CONFIG").filter(|v| !v.is_empty()) {
            let path = PathBuf::from(env_path);
            let config = Self::load_file(&path)?;
            return Ok((config, Some(path)));
        }
        if let Some(path) = exe_settings_path()
            && path.exists()
        {
            return Self::load_file(&path).map(|config| (config, Some(path)));
        }
        if let Some(path) = legacy_exe_config_path()
            && path.exists()
        {
            return Self::load_file(&path).map(|config| (config, Some(path)));
        }
        if let Some(path) = default_settings_path() {
            if path.exists() {
                return Self::load_file(&path).map(|config| (config, Some(path)));
            }
            if let Some(legacy) = legacy_default_config_path()
                && legacy.exists()
            {
                return Self::load_file(&legacy).map(|config| (config, Some(legacy)));
            }
            if create_default {
                write_default_config(&path);
                if path.exists() {
                    return Self::load_file(&path).map(|config| (config, Some(path)));
                }
            }
            return Ok((Self::default(), Some(path)));
        }
        Ok((Self::default(), None))
    }

    fn load_file(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|error| format!("failed to read config {}: {error}", path.display()))?;
        Self::parse(&text)
    }

    /// Initial provider selected in the chat panel.
    pub fn default_provider(&self) -> ProviderChoice {
        self.app
            .default_provider
            .as_deref()
            .and_then(parse_provider_choice)
            .unwrap_or(ProviderChoice::DEFAULT)
    }

    /// Default model configured for `choice`, if any.
    pub fn default_model(&self, choice: ProviderChoice) -> Option<&str> {
        self.provider_section(choice)
            .default_model
            .as_deref()
            .map(str::trim)
            .filter(|m| !m.is_empty())
    }

    /// Provider-specific settings section for `choice`.
    pub fn provider_section(&self, choice: ProviderChoice) -> &ProviderSection {
        match choice {
            ProviderChoice::OpenAi => &self.providers.openai,
            ProviderChoice::DeepSeek => &self.providers.deepseek,
            ProviderChoice::Ollama => &self.providers.ollama,
        }
    }

    /// Resolves effective [`AgentLimits`] and [`GenerationSettings`] for `(choice, model)`.
    ///
    /// Precedence for `context_window`:
    /// built-in provider default → `discovered_context_window` → `[providers.<choice>]` →
    /// matching `[models."<pattern>"]`.
    pub fn resolve_session(
        &self,
        choice: ProviderChoice,
        model: &str,
        discovered_context_window: Option<usize>,
    ) -> (AgentLimits, GenerationSettings) {
        let provider = self.provider_section(choice);
        let model_override = self.match_model(model);

        let builtin_context = match choice {
            ProviderChoice::Ollama => DEFAULT_OLLAMA_CONTEXT_WINDOW,
            ProviderChoice::OpenAi | ProviderChoice::DeepSeek => DEFAULT_CLOUD_CONTEXT_WINDOW,
        };
        let context_window = model_override
            .and_then(|m| m.context_window)
            .or(provider.context_window)
            .or(discovered_context_window)
            .unwrap_or(builtin_context);

        let mut limits = AgentLimits {
            max_context_tokens: context_window,
            ..AgentLimits::default()
        };
        if let Some(calls) = self.agent.max_model_calls {
            limits.max_model_calls = calls;
        }
        if let Some(repairs) = self.agent.max_repairs {
            limits.max_repairs = repairs;
        }
        if let Some(secs) = self.agent.request_timeout_secs {
            limits.request_timeout = Duration::from_secs(secs);
        }
        if let Some(secs) = self.agent.turn_timeout_secs {
            limits.turn_timeout = Some(Duration::from_secs(secs));
        }
        if let Some(secs) = self.agent.host_request_timeout_secs {
            limits.host_request_timeout = Duration::from_secs(secs);
        }
        if let Some(pct) = self.agent.compaction_threshold_percent {
            limits.compaction_threshold_percent = pct;
        }
        if let Some(reserve) = self.agent.reserved_output_tokens {
            limits.reserved_output_tokens = reserve;
        }
        if let Some(retries) = self.agent.max_provider_retries {
            limits.max_provider_retries = retries;
        }

        let generation = GenerationSettings {
            temperature: model_override
                .and_then(|m| m.temperature)
                .or(provider.temperature),
            max_output_tokens: model_override
                .and_then(|m| m.max_output_tokens)
                .or(provider.max_output_tokens),
        };

        (limits, generation)
    }

    /// Builds a [`ModelProvider`] for `choice` using this config and environment variables.
    ///
    /// # Errors
    ///
    /// Returns a user-facing error if a required API key is missing or provider settings are invalid.
    pub fn build_provider(&self, choice: ProviderChoice) -> Result<Arc<dyn ModelProvider>, String> {
        let section = self.provider_section(choice);
        let provider: Arc<dyn ModelProvider> = match choice {
            ProviderChoice::OpenAi => {
                let key_env = section.api_key_env.as_deref().unwrap_or("OPENAI_API_KEY");
                let mut cfg = OpenAiConfig::new(required_env(key_env, "OpenAI")?);
                if let Some(url) = &section.base_url {
                    cfg.base_url = url.clone();
                }
                if let Some(secs) = section.timeout_secs {
                    cfg.timeout = Duration::from_secs(secs);
                }
                if let Some(bytes) = section.max_response_bytes {
                    cfg.max_response_bytes = bytes;
                }
                Arc::new(OpenAiProvider::new(cfg).map_err(|error| error.to_string())?)
            }
            ProviderChoice::DeepSeek => {
                let key_env = section.api_key_env.as_deref().unwrap_or("DEEPSEEK_API_KEY");
                let mut cfg = DeepSeekConfig::new(required_env(key_env, "DeepSeek")?);
                if let Some(url) = &section.base_url {
                    cfg.base_url = url.clone();
                }
                if let Some(secs) = section.timeout_secs {
                    cfg.timeout = Duration::from_secs(secs);
                }
                if let Some(bytes) = section.max_response_bytes {
                    cfg.max_response_bytes = bytes;
                }
                Arc::new(DeepSeekProvider::new(cfg).map_err(|error| error.to_string())?)
            }
            ProviderChoice::Ollama => {
                let mut cfg = OllamaConfig::default();
                if let Some(url) = &section.base_url {
                    cfg.base_url = url.clone();
                }
                if let Some(url) = env_var("OLLAMA_BASE_URL")? {
                    cfg.base_url = url;
                }
                if let Some(secs) = section.timeout_secs {
                    cfg.timeout = Duration::from_secs(secs);
                }
                if let Some(bytes) = section.max_response_bytes {
                    cfg.max_response_bytes = bytes;
                }
                Arc::new(OllamaProvider::new(cfg).map_err(|error| error.to_string())?)
            }
        };
        Ok(provider)
    }

    /// Finds the most specific `[models."<pattern>"]` entry matching `model`.
    /// Exact matches win over wildcards; among wildcards, more literal characters win.
    pub fn match_model(&self, model: &str) -> Option<&ModelSettings> {
        if let Some(exact) = self.models.get(model) {
            return Some(exact);
        }
        self.models
            .iter()
            .filter(|(pattern, _)| pattern.contains('*') && wildcard_matches(pattern, model))
            .max_by_key(|(pattern, _)| pattern.bytes().filter(|&b| b != b'*').count())
            .map(|(_, settings)| settings)
    }
}

/// General application preferences.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct AppSection {
    /// Initial provider (`"ollama"`, `"deepseek"`, or `"openai"`).
    pub default_provider: Option<String>,
    /// Initial UI language (`"en"` or `"zh"`).
    pub language: Option<String>,
}

/// Agent turn and compaction settings.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct AgentSection {
    pub max_model_calls: Option<usize>,
    pub max_repairs: Option<usize>,
    pub request_timeout_secs: Option<u64>,
    pub turn_timeout_secs: Option<u64>,
    pub host_request_timeout_secs: Option<u64>,
    pub compaction_threshold_percent: Option<u8>,
    pub reserved_output_tokens: Option<usize>,
    pub max_provider_retries: Option<usize>,
    pub session_instructions: Option<String>,
}

/// Per-provider configuration blocks.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct ProvidersSection {
    pub openai: ProviderSection,
    pub deepseek: ProviderSection,
    pub ollama: ProviderSection,
}

/// Settings for one provider.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct ProviderSection {
    pub base_url: Option<String>,
    /// Environment variable name holding the API key (e.g. `"OPENAI_API_KEY"`).
    pub api_key_env: Option<String>,
    pub timeout_secs: Option<u64>,
    pub max_response_bytes: Option<usize>,
    pub default_model: Option<String>,
    pub context_window: Option<usize>,
    pub max_output_tokens: Option<u32>,
    pub temperature: Option<f32>,
}

/// Per-model overrides in `[models."<pattern>"]`.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct ModelSettings {
    pub context_window: Option<usize>,
    pub max_output_tokens: Option<u32>,
    pub temperature: Option<f32>,
}

/// Settings file placed next to the running executable, if the executable path can be resolved.
pub fn exe_settings_path() -> Option<PathBuf> {
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|dir| dir.join("settings.toml")))
}

/// Platform default settings path (`%APPDATA%\combobee\settings.toml` on Windows,
/// `$XDG_CONFIG_HOME/combobee/settings.toml` or `~/.config/combobee/settings.toml` on Unix).
pub fn default_settings_path() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        std::env::var_os("APPDATA")
            .filter(|v| !v.is_empty())
            .map(|dir| PathBuf::from(dir).join("combobee").join("settings.toml"))
    }
    #[cfg(not(windows))]
    {
        if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
            return Some(PathBuf::from(xdg).join("combobee").join("settings.toml"));
        }
        std::env::var_os("HOME")
            .filter(|v| !v.is_empty())
            .map(|home| {
                PathBuf::from(home)
                    .join(".config")
                    .join("combobee")
                    .join("settings.toml")
            })
    }
}

fn legacy_exe_config_path() -> Option<PathBuf> {
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|dir| dir.join("config.toml")))
}

fn legacy_default_config_path() -> Option<PathBuf> {
    default_settings_path().map(|path| path.with_file_name("config.toml"))
}

fn write_default_config(path: &Path) {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = std::fs::write(path, DEFAULT_SETTINGS_TOML);
}

fn parse_provider_choice(value: &str) -> Option<ProviderChoice> {
    match value.trim().to_ascii_lowercase().as_str() {
        "openai" => Some(ProviderChoice::OpenAi),
        "deepseek" => Some(ProviderChoice::DeepSeek),
        "ollama" => Some(ProviderChoice::Ollama),
        _ => None,
    }
}

fn env_var(name: &str) -> Result<Option<String>, String> {
    match std::env::var(name) {
        Ok(value) => Ok(Some(value)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(std::env::VarError::NotUnicode(_)) => Err(format!("{name} is not valid UTF-8")),
    }
}

fn required_env(name: &str, provider: &str) -> Result<String, String> {
    env_var(name)?
        .filter(|key| !key.trim().is_empty())
        .ok_or_else(|| format!("Set {name} before connecting to {provider}"))
}

/// Simple `*` glob matching (case-sensitive).
fn wildcard_matches(pattern: &str, text: &str) -> bool {
    let parts: Vec<&str> = pattern.split('*').collect();
    if parts.len() == 1 {
        return pattern == text;
    }
    let mut rest = text;
    if !parts[0].is_empty() {
        let Some(after) = rest.strip_prefix(parts[0]) else {
            return false;
        };
        rest = after;
    }
    let last = parts[parts.len() - 1];
    if !last.is_empty() {
        let Some(before) = rest.strip_suffix(last) else {
            return false;
        };
        rest = before;
    }
    for middle in &parts[1..parts.len() - 1] {
        if middle.is_empty() {
            continue;
        }
        let Some(pos) = rest.find(middle) else {
            return false;
        };
        rest = &rest[pos + middle.len()..];
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_default_config_parses_cleanly() {
        let cfg = AppConfig::parse(DEFAULT_SETTINGS_TOML).unwrap();
        assert_eq!(cfg.default_provider(), ProviderChoice::Ollama);
        assert_eq!(cfg.app.language.as_deref(), Some("en"));
        let (limits, generation) = cfg.resolve_session(ProviderChoice::Ollama, "any", None);
        assert_eq!(limits.max_context_tokens, DEFAULT_OLLAMA_CONTEXT_WINDOW);
        assert_eq!(limits.max_model_calls, 64);
        assert_eq!(limits.max_repairs, 5);
        assert_eq!(limits.turn_timeout, None);
        assert_eq!(generation.max_output_tokens, None);
    }

    #[test]
    fn empty_config_uses_provider_defaults_and_discovery() {
        let cfg = AppConfig::default();
        let (ollama_limits, ollama_gen) =
            cfg.resolve_session(ProviderChoice::Ollama, "any-local", None);
        assert_eq!(
            ollama_limits.max_context_tokens,
            DEFAULT_OLLAMA_CONTEXT_WINDOW
        );
        assert_eq!(ollama_gen.max_output_tokens, None);

        let (discovered_limits, _) =
            cfg.resolve_session(ProviderChoice::Ollama, "any-local", Some(65_536));
        assert_eq!(discovered_limits.max_context_tokens, 65_536);

        let (cloud_limits, _) = cfg.resolve_session(ProviderChoice::DeepSeek, "any-cloud", None);
        assert_eq!(
            cloud_limits.max_context_tokens,
            DEFAULT_CLOUD_CONTEXT_WINDOW
        );
    }

    #[test]
    fn model_matching_prefers_exact_then_most_specific_wildcard() {
        let cfg = AppConfig::parse(
            r#"
            [providers.ollama]
            context_window = 64000

            [models."qwen*"]
            context_window = 32768
            max_output_tokens = 4096

            [models."qwen3*"]
            context_window = 131072
            temperature = 0.2

            [models."qwen3:8b"]
            context_window = 40960
            "#,
        )
        .unwrap();

        let (exact, _) = cfg.resolve_session(ProviderChoice::Ollama, "qwen3:8b", Some(8192));
        assert_eq!(exact.max_context_tokens, 40_960);

        let (specific_glob, specific_gen) =
            cfg.resolve_session(ProviderChoice::Ollama, "qwen3:32b", Some(8192));
        assert_eq!(specific_glob.max_context_tokens, 131_072);
        assert_eq!(specific_gen.temperature, Some(0.2));

        let (broad_glob, broad_gen) =
            cfg.resolve_session(ProviderChoice::Ollama, "qwen2.5:7b", None);
        assert_eq!(broad_glob.max_context_tokens, 32_768);
        assert_eq!(broad_gen.max_output_tokens, Some(4096));

        // Unmatched model falls back to provider config over discovery.
        let (provider_fallback, _) =
            cfg.resolve_session(ProviderChoice::Ollama, "llama4:latest", Some(16_384));
        assert_eq!(provider_fallback.max_context_tokens, 64_000);
    }

    #[test]
    fn agent_and_app_sections_parse_cleanly() {
        let cfg = AppConfig::parse(
            r#"
            [app]
            default_provider = "deepseek"
            language = "zh"

            [agent]
            max_model_calls = 100
            max_repairs = 4
            request_timeout_secs = 180
            turn_timeout_secs = 600
            compaction_threshold_percent = 80
            reserved_output_tokens = 4096
            max_provider_retries = 3
            session_instructions = "Be concise."
            "#,
        )
        .unwrap();

        assert_eq!(cfg.default_provider(), ProviderChoice::DeepSeek);
        assert_eq!(cfg.app.language.as_deref(), Some("zh"));
        let (limits, _) = cfg.resolve_session(ProviderChoice::DeepSeek, "chat", None);
        assert_eq!(limits.max_model_calls, 100);
        assert_eq!(limits.max_repairs, 4);
        assert_eq!(limits.request_timeout, Duration::from_secs(180));
        assert_eq!(limits.turn_timeout, Some(Duration::from_secs(600)));
        assert_eq!(limits.compaction_threshold_percent, 80);
        assert_eq!(limits.reserved_output_tokens, 4096);
        assert_eq!(limits.max_provider_retries, 3);
    }

    #[test]
    fn config_serializes_and_parses_without_losing_settings() {
        let original = AppConfig::parse(
            r#"
            [app]
            default_provider = "deepseek"
            language = "zh"

            [agent]
            max_model_calls = 12
            session_instructions = "Be concise."

            [providers.ollama]
            base_url = "http://localhost:11434/v1"
            temperature = 0.25

            [models."qwen*"]
            context_window = 65536
            max_output_tokens = 4096
            "#,
        )
        .unwrap();

        let serialized = original.to_toml().unwrap();
        let restored = AppConfig::parse(&serialized).unwrap();
        assert_eq!(restored.default_provider(), original.default_provider());
        assert_eq!(restored.app.language, original.app.language);
        assert_eq!(
            restored.agent.max_model_calls,
            original.agent.max_model_calls
        );
        assert_eq!(
            restored.agent.session_instructions,
            original.agent.session_instructions
        );
        assert_eq!(
            restored.providers.ollama.temperature,
            original.providers.ollama.temperature
        );
        assert_eq!(
            restored.models["qwen*"].context_window,
            original.models["qwen*"].context_window
        );
    }
}
