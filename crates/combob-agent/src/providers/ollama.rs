//! A local Ollama server through its OpenAI-compatible API.

use std::sync::Arc;
use std::time::Duration;

use serde_json::{Value, json};

use super::{
    DEFAULT_MAX_RESPONSE_BYTES, DEFAULT_TIMEOUT, Endpoint, HttpClient, ModelError, ModelProvider,
    ModelRequest, ModelStream, ProviderStatus, ReasoningReplay, Replay, chat_completions_body,
    default_dependencies,
};
use crate::time::{Clock, SystemClock};

/// Thinking-capable Ollama models return their reasoning in `reasoning`. It is replayed during a
/// turn's tool loop when the model produced some, but its absence is not an error.
const REPLAY: Replay = Replay::new("reasoning", ReasoningReplay::Optional);

/// Settings for [`OllamaProvider`], checked when the provider is constructed.
#[derive(Clone, Debug)]
pub struct OllamaConfig {
    /// Root URL including the `/v1` prefix, but not `chat/completions` or `models`. It must be
    /// HTTP(S) without credentials, query, or fragment.
    pub base_url: String,
    /// Upper bound for a whole stream, which the request's own timeout can only shorten, and for
    /// each `models` or `check` call. It must be positive.
    pub timeout: Duration,
    /// Most bytes read from the wire for one stream or models response. It must be positive.
    pub max_response_bytes: usize,
}

impl Default for OllamaConfig {
    fn default() -> Self {
        Self {
            base_url: "http://localhost:11434/v1".into(),
            timeout: DEFAULT_TIMEOUT,
            max_response_bytes: DEFAULT_MAX_RESPONSE_BYTES,
        }
    }
}

/// A [`ModelProvider`] for a local Ollama server's OpenAI-compatible API.
///
/// Construction validates the settings without touching the network; `models` and `check` block
/// the calling thread, and streams are driven by ComboBee's event loop. No credentials are sent;
/// picking a model is how a host picks the local weights. The model list comes from the server, so
/// nothing here assumes a name or a tag.
pub struct OllamaProvider {
    endpoint: Endpoint,
}

impl OllamaProvider {
    /// Builds a provider that uses the bundled [`ReqwestHttpClient`](super::ReqwestHttpClient) and
    /// the system clock.
    ///
    /// # Errors
    ///
    /// Fails with `InvalidRequest` for a malformed base URL or a non-positive timeout or byte
    /// limit.
    ///
    /// # Panics
    ///
    /// Panics if the HTTP client's TLS backend cannot initialize.
    pub fn new(config: OllamaConfig) -> Result<Self, ModelError> {
        let (client, clock) = default_dependencies();
        Self::with_dependencies(config, client, clock)
    }

    /// Like [`new`](Self::new), but sends requests through `client` instead of the bundled one.
    pub fn with_http_client(
        config: OllamaConfig,
        client: Arc<dyn HttpClient>,
    ) -> Result<Self, ModelError> {
        Self::with_dependencies(config, client, Arc::new(SystemClock::new()))
    }

    /// Like [`with_http_client`](Self::with_http_client), and also takes the clock that measures
    /// stream deadlines, so tests can control time.
    pub fn with_dependencies(
        config: OllamaConfig,
        client: Arc<dyn HttpClient>,
        clock: Arc<dyn Clock>,
    ) -> Result<Self, ModelError> {
        let endpoint = Endpoint::new(
            &config.base_url,
            config.timeout,
            config.max_response_bytes,
            client,
            clock,
        )?;
        Ok(Self { endpoint })
    }
}

impl ModelProvider for OllamaProvider {
    fn id(&self) -> &str {
        "ollama"
    }

    fn stream(&self, request: ModelRequest) -> Result<Box<dyn ModelStream>, ModelError> {
        let body = chat_completions_body(&request, REPLAY, "max_tokens")?;
        self.endpoint.chat_stream(request, body, vec![], REPLAY)
    }

    fn reasoning_replay(&self) -> ReasoningReplay {
        REPLAY.policy
    }

    fn models(&self) -> Result<Option<Vec<String>>, ModelError> {
        self.endpoint.model_ids(&[]).map(Some)
    }

    fn check(&self, model: &str) -> Result<Option<ProviderStatus>, ModelError> {
        self.endpoint.status(model, &[]).map(Some)
    }

    fn model_context_window(&self, model: &str) -> Result<Option<usize>, ModelError> {
        if model.trim().is_empty() {
            return Ok(None);
        }
        let mut show_url = self.endpoint.base.clone();
        let trimmed = show_url.path().trim_end_matches('/');
        let root_path = trimmed.strip_suffix("/v1").unwrap_or(trimmed);
        show_url.set_path(&format!("{root_path}/api/show"));
        let Some(info) = self
            .endpoint
            .post_json(show_url, &json!({ "model": model }))?
        else {
            return Ok(None);
        };
        Ok(parse_ollama_context_window(&info))
    }
}

/// Extracts a model's effective context window from an Ollama `/api/show` payload.
/// Prefers an explicit `num_ctx` parameter if present; otherwise reads `model_info.*.context_length`.
fn parse_ollama_context_window(info: &Value) -> Option<usize> {
    if let Some(params) = info.get("parameters").and_then(Value::as_str) {
        for line in params.lines() {
            let mut parts = line.split_whitespace();
            if parts.next() == Some("num_ctx")
                && let Some(value) = parts.next().and_then(|v| v.parse::<usize>().ok())
                && value > 0
            {
                return Some(value);
            }
        }
    }
    let model_info = info.get("model_info")?.as_object()?;
    model_info.iter().find_map(|(key, value)| {
        if key.ends_with(".context_length") {
            value
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&n| n > 0)
        } else {
            None
        }
    })
}
