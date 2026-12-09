//! DeepSeek's chat-completions API with thinking mode disabled.

use std::sync::Arc;
use std::time::Duration;

use serde_json::json;

use super::{
    DEFAULT_MAX_RESPONSE_BYTES, DEFAULT_TIMEOUT, Endpoint, HttpClient, ModelError, ModelProvider,
    ModelRequest, ModelStream, ProviderStatus, ReasoningReplay, Replay, bearer_header,
    chat_completions_body, default_dependencies,
};
use crate::time::{Clock, SystemClock};

/// DeepSeek returns its chain of thought in `reasoning_content`. Thinking is explicitly disabled
/// in requests, so nothing is replayed. The field is still read if a backend returns it, so hosts
/// can display it.
const REPLAY: Replay = Replay::new("reasoning_content", ReasoningReplay::Never);

/// Settings for [`DeepSeekProvider`], checked when the provider is constructed.
///
/// `Debug` output redacts the API key.
#[derive(Clone)]
pub struct DeepSeekConfig {
    /// Sent as a bearer `Authorization` header. Must not be blank.
    pub api_key: String,
    /// Root URL, but not `chat/completions` or `models`. It must be HTTP(S) without credentials,
    /// query, or fragment.
    pub base_url: String,
    /// Upper bound for a whole stream, which the request's own timeout can only shorten, and for
    /// each `models` or `check` call. It must be positive.
    pub timeout: Duration,
    /// Most bytes read from the wire for one stream or models response. It must be positive.
    pub max_response_bytes: usize,
}

impl std::fmt::Debug for DeepSeekConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeepSeekConfig")
            .field("api_key", &"<redacted>")
            .field("base_url", &self.base_url)
            .field("timeout", &self.timeout)
            .field("max_response_bytes", &self.max_response_bytes)
            .finish()
    }
}

impl DeepSeekConfig {
    /// Settings for `https://api.deepseek.com` with the default limits.
    pub fn new(api_key: impl Into<String>) -> Self {
        Self {
            api_key: api_key.into(),
            base_url: "https://api.deepseek.com".into(),
            timeout: DEFAULT_TIMEOUT,
            max_response_bytes: DEFAULT_MAX_RESPONSE_BYTES,
        }
    }
}

/// A [`ModelProvider`] for DeepSeek's chat-completions API.
///
/// Construction validates the settings without touching the network; `models` and `check` block
/// the calling thread, and streams are driven by ComboBee's event loop. Thinking is explicitly
/// disabled, because enabling it requires replaying `reasoning_content` from every earlier turn,
/// which the session log does not retain. If a backend still returns reasoning, it is streamed as
/// [`ModelEvent::ReasoningDelta`](crate::model::ModelEvent::ReasoningDelta) for display but never
/// replayed.
pub struct DeepSeekProvider {
    endpoint: Endpoint,
    auth: String,
}

impl DeepSeekProvider {
    /// Builds a provider that uses the bundled [`ReqwestHttpClient`](super::ReqwestHttpClient) and
    /// the system clock.
    ///
    /// # Errors
    ///
    /// Fails with `InvalidRequest` for a malformed base URL, a blank or unusable API key, or a
    /// non-positive timeout or byte limit.
    ///
    /// # Panics
    ///
    /// Panics if the HTTP client's TLS backend cannot initialize.
    pub fn new(config: DeepSeekConfig) -> Result<Self, ModelError> {
        let (client, clock) = default_dependencies();
        Self::with_dependencies(config, client, clock)
    }

    /// Like [`new`](Self::new), but sends requests through `client` instead of the bundled one.
    pub fn with_http_client(
        config: DeepSeekConfig,
        client: Arc<dyn HttpClient>,
    ) -> Result<Self, ModelError> {
        Self::with_dependencies(config, client, Arc::new(SystemClock::new()))
    }

    /// Like [`with_http_client`](Self::with_http_client), and also takes the clock that measures
    /// stream deadlines, so tests can control time.
    pub fn with_dependencies(
        config: DeepSeekConfig,
        client: Arc<dyn HttpClient>,
        clock: Arc<dyn Clock>,
    ) -> Result<Self, ModelError> {
        let auth = bearer_header(&config.api_key)?;
        let endpoint = Endpoint::new(
            &config.base_url,
            config.timeout,
            config.max_response_bytes,
            client,
            clock,
        )?;
        Ok(Self { endpoint, auth })
    }

    fn headers(&self) -> Vec<(String, String)> {
        vec![("Authorization".into(), self.auth.clone())]
    }
}

impl ModelProvider for DeepSeekProvider {
    fn id(&self) -> &str {
        "deepseek"
    }

    fn stream(&self, request: ModelRequest) -> Result<Box<dyn ModelStream>, ModelError> {
        let mut body = chat_completions_body(&request, REPLAY, "max_tokens")?;
        // Thinking is on by default in the service. Keep it off so every turn stays usable without
        // persisting and replaying reasoning across the whole session.
        body["thinking"] = json!({"type": "disabled"});
        self.endpoint
            .chat_stream(request, body, self.headers(), REPLAY)
    }

    fn reasoning_replay(&self) -> ReasoningReplay {
        REPLAY.policy
    }

    fn models(&self) -> Result<Option<Vec<String>>, ModelError> {
        self.endpoint.model_ids(&self.headers()).map(Some)
    }

    fn check(&self, model: &str) -> Result<Option<ProviderStatus>, ModelError> {
        self.endpoint.status(model, &self.headers()).map(Some)
    }
}
