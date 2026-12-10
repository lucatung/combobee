//! A local Ollama server through its OpenAI-compatible Responses API.

use std::sync::Arc;
use std::time::Duration;

use super::{
    DEFAULT_MAX_RESPONSE_BYTES, DEFAULT_TIMEOUT, Endpoint, HttpClient, ModelError, ModelProvider,
    ModelRequest, ModelStream, ProviderStatus, default_dependencies, responses_body,
};
use crate::time::{Clock, SystemClock};

/// Settings for [`OllamaProvider`], checked when the provider is constructed.
#[derive(Clone, Debug)]
pub struct OllamaConfig {
    /// Root URL including the `/v1` prefix, but not `responses` or `models`. It must be HTTP(S)
    /// without credentials, query, or fragment.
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

/// A [`ModelProvider`] for a local Ollama server's Responses API (`POST /v1/responses`).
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
        let body = responses_body(&request)?;
        self.endpoint.responses_stream(request, body, vec![])
    }

    fn models(&self) -> Result<Option<Vec<String>>, ModelError> {
        self.endpoint.model_ids(&[]).map(Some)
    }

    fn check(&self, model: &str) -> Result<Option<ProviderStatus>, ModelError> {
        self.endpoint.status(model, &[]).map(Some)
    }
}
