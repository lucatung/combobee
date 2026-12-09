//! OpenAI's Chat Completions API.

use std::sync::Arc;
use std::time::Duration;

use super::{
    DEFAULT_MAX_RESPONSE_BYTES, DEFAULT_TIMEOUT, Endpoint, HttpClient, ModelError, ModelProvider,
    ModelRequest, ModelStream, ProviderStatus, ReasoningReplay, Replay, bearer_header,
    chat_completions_body, default_dependencies,
};
use crate::time::{Clock, SystemClock};

/// Settings for [`OpenAiProvider`], checked when the provider is constructed.
///
/// `Debug` output redacts the API key.
#[derive(Clone)]
pub struct OpenAiConfig {
    /// Sent as a bearer `Authorization` header. Must not be blank.
    pub api_key: String,
    /// Root URL including the API prefix, but not `chat/completions` or `models`. It must be
    /// HTTP(S) without credentials, query, or fragment.
    pub base_url: String,
    /// Upper bound for a whole stream, which the request's own timeout can only shorten, and for
    /// each `models` or `check` call. It must be positive.
    pub timeout: Duration,
    /// Most bytes read from the wire for one stream or models response. It must be positive.
    pub max_response_bytes: usize,
}

impl std::fmt::Debug for OpenAiConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenAiConfig")
            .field("api_key", &"<redacted>")
            .field("base_url", &self.base_url)
            .field("timeout", &self.timeout)
            .field("max_response_bytes", &self.max_response_bytes)
            .finish()
    }
}

impl OpenAiConfig {
    /// Settings for `https://api.openai.com/v1` with the default limits.
    pub fn new(api_key: impl Into<String>) -> Self {
        Self {
            api_key: api_key.into(),
            base_url: "https://api.openai.com/v1".into(),
            timeout: DEFAULT_TIMEOUT,
            max_response_bytes: DEFAULT_MAX_RESPONSE_BYTES,
        }
    }
}

/// A [`ModelProvider`] for OpenAI's Chat Completions API.
///
/// Construction validates the settings without touching the network; `models` and `check` block
/// the calling thread, and streams are driven by ComboBee's event loop. OpenAI does not return
/// chain-of-thought, so reasoning is neither read nor replayed. The model list comes from
/// `/v1/models`, which also includes models that do not serve Chat Completions; hosts should let
/// users choose instead of taking the first entry.
///
/// Requests use `max_completion_tokens`. OpenAI's reasoning models may reject a non-default
/// `temperature`, and they prefer `developer` messages over the `system` messages this adapter
/// sends for all providers. Hosts that target those models should leave
/// [`GenerationSettings::temperature`](crate::model::GenerationSettings::temperature) unset.
pub struct OpenAiProvider {
    endpoint: Endpoint,
    auth: String,
}

impl OpenAiProvider {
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
    pub fn new(config: OpenAiConfig) -> Result<Self, ModelError> {
        let (client, clock) = default_dependencies();
        Self::with_dependencies(config, client, clock)
    }

    /// Like [`new`](Self::new), but sends requests through `client` instead of the bundled one.
    pub fn with_http_client(
        config: OpenAiConfig,
        client: Arc<dyn HttpClient>,
    ) -> Result<Self, ModelError> {
        Self::with_dependencies(config, client, Arc::new(SystemClock::new()))
    }

    /// Like [`with_http_client`](Self::with_http_client), and also takes the clock that measures
    /// stream deadlines, so tests can control time.
    pub fn with_dependencies(
        config: OpenAiConfig,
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

impl ModelProvider for OpenAiProvider {
    fn id(&self) -> &str {
        "openai"
    }

    fn stream(&self, request: ModelRequest) -> Result<Box<dyn ModelStream>, ModelError> {
        let body = chat_completions_body(&request, Replay::NONE, "max_completion_tokens")?;
        // OpenAI exposes no reasoning field, so nothing is captured or replayed.
        self.endpoint
            .chat_stream(request, body, self.headers(), Replay::NONE)
    }

    fn reasoning_replay(&self) -> ReasoningReplay {
        ReasoningReplay::Never
    }

    fn models(&self) -> Result<Option<Vec<String>>, ModelError> {
        self.endpoint.model_ids(&self.headers()).map(Some)
    }

    fn check(&self, model: &str) -> Result<Option<ProviderStatus>, ModelError> {
        self.endpoint.status(model, &self.headers()).map(Some)
    }
}
