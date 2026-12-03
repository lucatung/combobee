//! Bundled model provider adapters implementing the public [`crate::model`] contract.
//!
//! One adapter per service — [`OpenAiProvider`], [`DeepSeekProvider`], and [`OllamaProvider`] —
//! each owning its endpoint, credentials, and reasoning rules. There is no generic
//! "OpenAI-compatible endpoint" adapter to configure. The host reads any environment variables or
//! API keys; the library never does. The bundled transport, built on `reqwest` and `rustls`, serves
//! every connection on one shared I/O thread, so hosts need no async runtime, and [`HttpClient`]
//! lets tests inject their own transport.
//!
//! Protocol references: <https://api-docs.deepseek.com/api/create-chat-completion>,
//! <https://api-docs.deepseek.com/guides/thinking_mode>,
//! <https://platform.openai.com/docs/api-reference/chat>, and
//! <https://docs.ollama.com/api/openai-compatibility>.

mod deepseek;
mod ollama;
mod openai;

pub use deepseek::{DeepSeekConfig, DeepSeekProvider};
pub use ollama::{OllamaConfig, OllamaProvider};
pub use openai::{OpenAiConfig, OpenAiProvider};

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, OnceLock};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use reqwest::Url;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::cancellation::{Cancellation, WaitCancelled};
use crate::model::{
    Message, ModelError, ModelErrorClass, ModelEvent, ModelProvider, ModelRequest, ModelResponse,
    ModelStream, ProviderStatus, ReasoningReplay, ToolCall, ToolDefinition, Usage, block_on,
};
use crate::time::{Clock, Sleep, SystemClock};

/// The default request limit shared by the bundled adapters.
pub(crate) const DEFAULT_TIMEOUT: Duration = Duration::from_secs(120);

/// The default wire-response limit shared by the bundled adapters.
pub(crate) const DEFAULT_MAX_RESPONSE_BYTES: usize = 4 * 1024 * 1024;

/// The HTTP methods the bundled adapters use.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HttpMethod {
    Get,
    Post,
}

/// A request handed to an [`HttpClient`].
#[derive(Clone)]
pub struct HttpRequest {
    pub method: HttpMethod,
    /// An absolute URL.
    pub url: String,
    /// Header name and value pairs, sent in order.
    pub headers: Vec<(String, String)>,
    pub body: Option<Vec<u8>>,
    /// Limit for the whole exchange through the end of the response body. Clients report
    /// expiry as [`HttpTransportError::Timeout`].
    pub timeout: Duration,
    /// Clients report a fired token as [`HttpTransportError::Cancelled`] and stop the request.
    pub cancellation: Cancellation,
}

/// A transport-level failure. It deliberately carries no URL, header, or body data.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HttpTransportError {
    /// The request's cancellation token fired.
    Cancelled,
    /// The request's timeout elapsed.
    Timeout,
    /// The connection could not be established.
    Unreachable,
    /// Any other failure, including a failed read of the response body.
    Network,
}

/// A one-shot HTTP request in flight, resolved when polled by ComboBee's event loop or a
/// synchronous convenience such as [`ModelProvider::models`].
pub type HttpSendFuture =
    Pin<Box<dyn Future<Output = Result<HttpResponse, HttpTransportError>> + Send>>;

/// A response body read in chunks as the provider streams it. Returning `Pending` parks the
/// caller; the connection stays open until the body ends or the stream is dropped.
pub trait HttpBody: Send {
    /// Copies the next bytes into `buffer` and returns how many were written.
    ///
    /// `Ok(0)` means the body has ended. A chunk larger than `buffer` is delivered over several
    /// calls without loss.
    fn poll_read_chunk(
        &mut self,
        cx: &mut Context<'_>,
        buffer: &mut [u8],
    ) -> Poll<Result<usize, HttpTransportError>>;
}

/// The head of an HTTP response, with its body still to be read.
pub struct HttpResponse {
    /// The numeric HTTP status code.
    pub status: u16,
    /// The raw `Content-Type` header value, or `None` if the server sent none.
    pub content_type: Option<String>,
    pub body: Box<dyn HttpBody>,
}

/// Pluggable HTTP transport used by the bundled providers.
///
/// Keeping HTTP I/O behind an object-safe trait lets tests inject mock responses without opening
/// sockets, and lets hosts with custom network stacks supply their own transport. Implementations
/// return a future instead of blocking; ComboBee drives it on its internal event loop.
#[cfg_attr(test, mockall::automock)]
pub trait HttpClient: Send + Sync {
    /// Starts `request` and returns a future that resolves once the response head arrives.
    ///
    /// The body is read afterwards through [`HttpResponse::body`]. Dropping the future before it
    /// resolves abandons the request.
    fn send(&self, request: HttpRequest) -> HttpSendFuture;
}

/// Default [`HttpClient`] backed by `reqwest` and `rustls`, with redirects and retries disabled.
#[derive(Clone)]
pub struct ReqwestHttpClient {
    client: reqwest::Client,
}

impl ReqwestHttpClient {
    /// Builds a client with its own connection pool.
    ///
    /// # Panics
    ///
    /// Panics if the TLS backend cannot initialize.
    pub fn new() -> Self {
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .expect("reqwest TLS backend should initialize");
        Self { client }
    }
}

impl Default for ReqwestHttpClient {
    fn default() -> Self {
        Self::new()
    }
}

impl HttpClient for ReqwestHttpClient {
    fn send(&self, request: HttpRequest) -> HttpSendFuture {
        // Fail fast without touching the I/O runtime.
        if request.cancellation.is_cancelled() {
            return Box::pin(async { Err(HttpTransportError::Cancelled) });
        }
        if request.timeout.is_zero() {
            return Box::pin(async { Err(HttpTransportError::Timeout) });
        }
        let method = match request.method {
            HttpMethod::Get => reqwest::Method::GET,
            HttpMethod::Post => reqwest::Method::POST,
        };
        let mut builder = self
            .client
            .request(method, &request.url)
            .timeout(request.timeout);
        for (name, value) in &request.headers {
            builder = builder.header(name.as_str(), value.as_str());
        }
        if let Some(body) = request.body {
            builder = builder.body(body);
        }
        let cancellation = request.cancellation;
        // The task runs on the I/O thread independently of the caller's polling, so it has to
        // observe cancellation itself.
        io_runtime().spawn_request(async move {
            let mut cancelled = cancellation.cancelled();
            let mut send = Box::pin(builder.send());
            let sent = std::future::poll_fn(|cx| {
                // Checked before the send so cancellation wins when both are ready.
                if Pin::new(&mut cancelled).poll(cx).is_ready() {
                    return Poll::Ready(Err(HttpTransportError::Cancelled));
                }
                match send.as_mut().poll(cx) {
                    Poll::Ready(result) => Poll::Ready(result.map_err(classify_reqwest_error)),
                    Poll::Pending => Poll::Pending,
                }
            })
            .await;
            let response = sent?;
            let status = response.status().as_u16();
            let content_type = response
                .headers()
                .get(reqwest::header::CONTENT_TYPE)
                .and_then(|value| value.to_str().ok())
                .map(str::to_owned);
            Ok(HttpResponse {
                status,
                content_type,
                body: Box::new(ReqwestBody {
                    response,
                    pending: Vec::new(),
                    cancelled: cancellation.cancelled(),
                    cancellation,
                }),
            })
        })
    }
}

/// The one runtime that opens and drives every reqwest connection, on its own thread.
///
/// Connections are pooled across requests, so a connection must not live on a runtime that stops
/// being polled, such as a caller's `block_on` or a turn runtime that has shut down. Each request
/// is spawned here and the caller only awaits its result, from any thread.
struct IoRuntime {
    handle: tokio::runtime::Handle,
}

impl IoRuntime {
    fn start() -> Self {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("failed to build the HTTP I/O runtime");
        let handle = runtime.handle().clone();
        std::thread::Builder::new()
            .name("combobee-io".into())
            .spawn(move || runtime.block_on(std::future::pending::<()>()))
            .expect("failed to spawn the HTTP I/O thread");
        Self { handle }
    }

    fn spawn_request(
        &self,
        request: impl Future<Output = Result<HttpResponse, HttpTransportError>> + Send + 'static,
    ) -> HttpSendFuture {
        Box::pin(PendingRequest {
            task: self.handle.spawn(request),
        })
    }
}

fn io_runtime() -> &'static IoRuntime {
    static IO: OnceLock<IoRuntime> = OnceLock::new();
    IO.get_or_init(IoRuntime::start)
}

/// Awaits a request running on the I/O runtime and aborts it if the caller gives up first.
struct PendingRequest {
    task: tokio::task::JoinHandle<Result<HttpResponse, HttpTransportError>>,
}

impl Future for PendingRequest {
    type Output = Result<HttpResponse, HttpTransportError>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        Pin::new(&mut self.task)
            .poll(cx)
            // A join error means the task panicked or the I/O runtime went away.
            .map(|joined| joined.unwrap_or(Err(HttpTransportError::Network)))
    }
}

impl Drop for PendingRequest {
    fn drop(&mut self) {
        self.task.abort();
    }
}

struct ReqwestBody {
    response: reqwest::Response,
    /// Bytes from a chunk that exceeded the caller's buffer, served first on the next read.
    pending: Vec<u8>,
    cancellation: Cancellation,
    cancelled: WaitCancelled,
}

impl HttpBody for ReqwestBody {
    fn poll_read_chunk(
        &mut self,
        cx: &mut Context<'_>,
        buffer: &mut [u8],
    ) -> Poll<Result<usize, HttpTransportError>> {
        // Polling `cancelled` registers this caller's waker, so a cancel interrupts a read that is
        // pending on the network; `is_cancelled` covers a token that fired before the first poll.
        if self.cancellation.is_cancelled() || Pin::new(&mut self.cancelled).poll(cx).is_ready() {
            return Poll::Ready(Err(HttpTransportError::Cancelled));
        }
        while self.pending.is_empty() {
            // `chunk` borrows the response for its future's lifetime, so the future is created
            // and polled inline. Dropping it between polls loses nothing because reading a frame
            // is cancel-safe: the response keeps its stream position.
            let mut chunk = Box::pin(self.response.chunk());
            match chunk.as_mut().poll(cx) {
                Poll::Ready(Ok(Some(bytes))) => self.pending.extend_from_slice(&bytes),
                Poll::Ready(Ok(None)) => return Poll::Ready(Ok(0)),
                Poll::Ready(Err(error)) => return Poll::Ready(Err(classify_reqwest_error(error))),
                Poll::Pending => return Poll::Pending,
            }
            if self.cancellation.is_cancelled() {
                return Poll::Ready(Err(HttpTransportError::Cancelled));
            }
        }
        let count = self.pending.len().min(buffer.len());
        buffer[..count].copy_from_slice(&self.pending[..count]);
        self.pending.drain(..count);
        Poll::Ready(Ok(count))
    }
}

fn classify_reqwest_error(error: reqwest::Error) -> HttpTransportError {
    if error.is_timeout() {
        HttpTransportError::Timeout
    } else if error.is_connect() {
        HttpTransportError::Unreachable
    } else {
        HttpTransportError::Network
    }
}

/// The endpoint, transport, clock, and limits every bundled adapter shares.
///
/// This is private plumbing, not a provider abstraction: the adapters differ in credentials, wire
/// body, and reasoning rules, and only agree on how a chat-completions exchange is carried out.
struct Endpoint {
    client: Arc<dyn HttpClient>,
    clock: Arc<dyn Clock>,
    base: Url,
    timeout: Duration,
    max_response_bytes: usize,
}

impl Endpoint {
    /// Validates the base URL and limits without touching the network.
    fn new(
        base_url: &str,
        timeout: Duration,
        max_response_bytes: usize,
        client: Arc<dyn HttpClient>,
        clock: Arc<dyn Clock>,
    ) -> Result<Self, ModelError> {
        let base = Url::parse(&format!("{}/", base_url.trim_end_matches('/')))
            .map_err(|_| invalid_request("invalid provider base URL"))?;
        if !matches!(base.scheme(), "http" | "https")
            || base.host_str().is_none()
            || !base.username().is_empty()
            || base.password().is_some()
            || base.query().is_some()
            || base.fragment().is_some()
        {
            return Err(invalid_request(
                "provider URL must be HTTP(S), without credentials, query, or fragment",
            ));
        }
        // The deadline sum is checked here so later `now() + timeout` arithmetic cannot overflow.
        if timeout.is_zero()
            || clock.now().checked_add(timeout).is_none()
            || max_response_bytes == 0
        {
            return Err(invalid_request(
                "provider timeout and response byte limit must be positive",
            ));
        }
        Ok(Self {
            client,
            clock,
            base,
            timeout,
            max_response_bytes,
        })
    }

    fn url(&self, path: &str) -> Result<Url, ModelError> {
        self.base
            .join(path)
            .map_err(|_| invalid_request("invalid endpoint URL"))
    }

    /// Builds the streaming request for `body`; it connects lazily on the first poll.
    fn chat_stream(
        &self,
        request: ModelRequest,
        body: Value,
        mut headers: Vec<(String, String)>,
        replay: Replay,
    ) -> Result<Box<dyn ModelStream>, ModelError> {
        let body = serde_json::to_vec(&body)
            .map_err(|_| invalid_request("failed to serialize request body"))?;
        let url = self.url("chat/completions")?.to_string();
        headers.push(("Accept".into(), "text/event-stream".into()));
        headers.push(("Content-Type".into(), "application/json".into()));
        Ok(Box::new(ChatStream::new(
            self.client.clone(),
            self.clock.clone(),
            url,
            headers,
            body,
            request.cancellation,
            // The stricter of the caller's and the provider's limits wins.
            request.timeout.min(self.timeout),
            replay.field,
            self.max_response_bytes,
        )?))
    }

    /// The model IDs the endpoint serves. An unreachable, unauthorized, or rate-limited endpoint is
    /// reported as an error with the matching class rather than an empty list.
    fn model_ids(&self, headers: &[(String, String)]) -> Result<Vec<String>, ModelError> {
        match self.fetch_models(headers)? {
            FetchedModels::Models(models) => Ok(models),
            FetchedModels::Status(status) => Err(models_status_error(status)),
        }
    }

    /// Whether the endpoint serves `model`, as a health-check status.
    fn status(
        &self,
        model: &str,
        headers: &[(String, String)],
    ) -> Result<ProviderStatus, ModelError> {
        Ok(match self.fetch_models(headers)? {
            FetchedModels::Models(models) if models.iter().any(|id| id == model) => {
                ProviderStatus::Ready
            }
            FetchedModels::Models(_) => ProviderStatus::ModelMissing,
            FetchedModels::Status(status) => status,
        })
    }

    /// A model-list response, or the provider status that stopped it. The outer error is a failure
    /// to talk to the endpoint; the inner status is something `check` surfaces as a status.
    fn fetch_models(&self, headers: &[(String, String)]) -> Result<FetchedModels, ModelError> {
        let deadline = self
            .clock
            .now()
            .checked_add(self.timeout)
            .ok_or_else(|| invalid_request("provider check timeout is too large"))?;
        let mut response = match block_on(self.client.send(HttpRequest {
            method: HttpMethod::Get,
            url: self.url("models")?.to_string(),
            headers: headers.to_vec(),
            body: None,
            timeout: self.timeout,
            cancellation: Cancellation::new(),
        })) {
            Ok(response) => response,
            Err(HttpTransportError::Unreachable) => {
                return Ok(FetchedModels::Status(ProviderStatus::Unreachable));
            }
            Err(error) => return Err(transport_error(error)),
        };
        if !(200..300).contains(&response.status) {
            match status_to_provider_status(response.status) {
                Some(status) => return Ok(FetchedModels::Status(status)),
                None => return Err(status_error(response.status)),
            }
        }
        let bytes = self.read_bounded_body(
            &mut *response.body,
            deadline,
            "models response exceeds byte limit",
        )?;
        #[derive(Deserialize)]
        struct Models {
            data: Vec<Model>,
        }
        #[derive(Deserialize)]
        struct Model {
            id: String,
        }
        let models: Models = serde_json::from_slice(&bytes)
            .map_err(|_| invalid_response("invalid models response"))?;
        Ok(FetchedModels::Models(
            models.data.into_iter().map(|model| model.id).collect(),
        ))
    }

    /// Sends a JSON POST to `url` and parses the JSON response, returning `Ok(None)` for
    /// non-2xx statuses (such as 404 when a backend does not implement the endpoint).
    fn post_json(&self, url: Url, body: &Value) -> Result<Option<Value>, ModelError> {
        let deadline = self
            .clock
            .now()
            .checked_add(self.timeout)
            .ok_or_else(|| invalid_request("provider request timeout is too large"))?;
        let body = serde_json::to_vec(body)
            .map_err(|_| invalid_request("failed to serialize request body"))?;
        let mut response = block_on(self.client.send(HttpRequest {
            method: HttpMethod::Post,
            url: url.to_string(),
            headers: vec![
                ("Accept".into(), "application/json".into()),
                ("Content-Type".into(), "application/json".into()),
            ],
            body: Some(body),
            timeout: self.timeout,
            cancellation: Cancellation::new(),
        }))
        .map_err(transport_error)?;
        if !(200..300).contains(&response.status) {
            return Ok(None);
        }
        let bytes = self.read_bounded_body(
            &mut *response.body,
            deadline,
            "provider metadata response exceeds byte limit",
        )?;
        let value = serde_json::from_slice(&bytes)
            .map_err(|_| invalid_response("invalid provider metadata response"))?;
        Ok(Some(value))
    }

    fn read_bounded_body(
        &self,
        body: &mut dyn HttpBody,
        deadline: Instant,
        overflow_message: &str,
    ) -> Result<Vec<u8>, ModelError> {
        let mut bytes = Vec::new();
        let mut chunk = [0u8; 4096];
        loop {
            if self.clock.now() >= deadline {
                return Err(ModelError::new(
                    ModelErrorClass::Timeout,
                    "provider check timed out",
                    true,
                ));
            }
            let count = block_on(std::future::poll_fn(|cx| {
                body.poll_read_chunk(cx, &mut chunk)
            }))
            .map_err(|error| match error {
                HttpTransportError::Timeout => {
                    ModelError::new(ModelErrorClass::Timeout, "provider check timed out", true)
                }
                other => transport_error(other),
            })?;
            if count == 0 {
                return Ok(bytes);
            }
            if count > self.max_response_bytes.saturating_sub(bytes.len()) {
                return Err(invalid_response(overflow_message));
            }
            bytes.extend_from_slice(&chunk[..count]);
        }
    }
}

/// A model-list response, or the provider status that stopped it.
enum FetchedModels {
    Models(Vec<String>),
    Status(ProviderStatus),
}

/// Assistant-message reasoning rules, fixed per adapter rather than configurable.
#[derive(Clone, Copy)]
struct Replay {
    /// Request field that carries reasoning back to the provider.
    field: Option<&'static str>,
    policy: ReasoningReplay,
}

impl Replay {
    /// The provider exposes and accepts no reasoning.
    const NONE: Self = Self {
        field: None,
        policy: ReasoningReplay::Never,
    };

    const fn new(field: &'static str, policy: ReasoningReplay) -> Self {
        Self {
            field: Some(field),
            policy,
        }
    }

    /// Reasoning to replay on an assistant message, if any. `Required` sends the field even when
    /// it is empty once a message carries tool calls; `Optional` sends only nonempty reasoning.
    fn replayed<'a>(
        &self,
        reasoning: &'a str,
        has_tool_calls: bool,
    ) -> Option<(&'static str, &'a str)> {
        let field = self.field?;
        match self.policy {
            ReasoningReplay::Never => None,
            ReasoningReplay::Optional if !reasoning.is_empty() => Some((field, reasoning)),
            ReasoningReplay::Optional => None,
            ReasoningReplay::Required if has_tool_calls || !reasoning.is_empty() => {
                Some((field, reasoning))
            }
            ReasoningReplay::Required => None,
        }
    }
}

/// Builds the chat-completions body every bundled adapter sends.
///
/// The adapters differ in whether assistant messages replay reasoning, in the name of the output
/// token limit, and in extra control fields, which they add to the returned object themselves.
fn chat_completions_body(
    request: &ModelRequest,
    replay: Replay,
    max_tokens_field: &'static str,
) -> Result<Value, ModelError> {
    if request.model.trim().is_empty() {
        return Err(invalid_request("a model name is required"));
    }
    if request.timeout.is_zero()
        || request.generation.max_output_tokens == Some(0)
        || request
            .generation
            .temperature
            .is_some_and(|t| !t.is_finite() || !(0.0..=2.0).contains(&t))
    {
        return Err(invalid_request(
            "invalid request timeout or generation settings",
        ));
    }
    if request.messages.is_empty() {
        return Err(invalid_request("at least one message is required"));
    }
    let messages: Vec<_> = request
        .messages
        .iter()
        .map(|message| message_json(message, replay))
        .collect();
    // `include_usage` makes the server append a final usage chunk; the stream waits for it.
    let mut body = json!({
        "model": request.model,
        "messages": messages,
        "stream": true,
        "stream_options": {"include_usage": true},
    });
    if !request.tools.is_empty() {
        body["tools"] = tools_json(&request.tools);
    }
    if let Some(temperature) = request.generation.temperature {
        body["temperature"] = json!(temperature);
    }
    if let Some(max_tokens) = request.generation.max_output_tokens {
        body[max_tokens_field] = json!(max_tokens);
    }
    Ok(body)
}

/// Assistant `content` is always sent, even when empty, because a tool-call message may have no
/// text. Tool arguments and results are JSON-encoded strings, as the wire format expects.
fn message_json(message: &Message, replay: Replay) -> Value {
    match message {
        Message::System { text } => json!({"role": "system", "content": text}),
        Message::User { text } => json!({"role": "user", "content": text}),
        Message::Assistant {
            text,
            reasoning,
            tool_calls,
        } => {
            let mut value = json!({"role": "assistant", "content": text});
            if let Some((field, reasoning)) = replay.replayed(reasoning, !tool_calls.is_empty()) {
                value[field] = json!(reasoning);
            }
            if !tool_calls.is_empty() {
                value["tool_calls"] =
                    json!(tool_calls.iter().map(|call| json!({
                    "id": call.id, "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments.to_string()}
                })).collect::<Vec<_>>());
            }
            value
        }
        Message::Tool { call_id, result } => json!({
            "role": "tool", "tool_call_id": call_id, "content": result.to_string()
        }),
    }
}

fn tools_json(tools: &[ToolDefinition]) -> Value {
    json!(
        tools
            .iter()
            .map(|tool| json!({
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters
                }
            }))
            .collect::<Vec<_>>()
    )
}

/// Validates an API key and builds the bearer header value, so a key with control characters
/// fails at construction instead of on every request.
fn bearer_header(api_key: &str) -> Result<String, ModelError> {
    if api_key.trim().is_empty() {
        return Err(invalid_request("API key must not be empty"));
    }
    let bearer = format!("Bearer {api_key}");
    reqwest::header::HeaderValue::from_str(&bearer)
        .map_err(|_| invalid_request("invalid API key header"))?;
    Ok(bearer)
}

/// The shared transport and clock a bundled adapter's public constructors use when the host does
/// not inject its own.
fn default_dependencies() -> (Arc<dyn HttpClient>, Arc<dyn Clock>) {
    (
        Arc::new(ReqwestHttpClient::new()),
        Arc::new(SystemClock::new()),
    )
}

#[derive(Default)]
struct PendingCall {
    id: String,
    name: String,
    arguments: String,
}

#[derive(Deserialize)]
struct Chunk {
    choices: Vec<Choice>,
    usage: Option<WireUsage>,
}

#[derive(Deserialize)]
struct Choice {
    index: usize,
    delta: Value,
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct WireUsage {
    prompt_tokens: u64,
    completion_tokens: u64,
}

#[derive(Deserialize)]
struct CallDelta {
    index: usize,
    id: Option<String>,
    #[serde(rename = "type")]
    kind: Option<String>,
    function: Option<FunctionDelta>,
}

#[derive(Deserialize)]
struct FunctionDelta {
    name: Option<String>,
    arguments: Option<String>,
}

struct PendingSend {
    client: Arc<dyn HttpClient>,
    request: HttpRequest,
    exchange: Option<HttpSendFuture>,
}

/// The [`ModelStream`](crate::model::ModelStream) that reads one chat-completions SSE response.
struct ChatStream {
    pending: Option<PendingSend>,
    body: Option<Box<dyn HttpBody>>,
    clock: Arc<dyn Clock>,
    cancellation: Cancellation,
    cancelled: WaitCancelled,
    deadline: Instant,
    deadline_timer: Sleep,
    reasoning_field: Option<&'static str>,
    max_bytes: usize,
    received: usize,
    /// Raw bytes not yet split into lines. Lines are decoded as UTF-8 only once complete, so a
    /// multibyte character split across chunks is never misread.
    buffer: Vec<u8>,
    /// Set after a line ended in `\r`, so the `\n` of a CRLF pair is dropped instead of being
    /// read as a blank line that would end the event early.
    skip_lf: bool,
    /// A byte-order mark is only legal at the very start of the stream.
    first_line: bool,
    /// The `data:` lines of the event being assembled, each terminated by `\n`.
    data: String,
    /// Deltas decoded from one chunk and not yet handed to the caller.
    events: VecDeque<ModelEvent>,
    /// The final response, built up as chunks arrive.
    result: ModelResponse,
    /// Tool calls under assembly, keyed by their index in the response.
    calls: BTreeMap<usize, PendingCall>,
    terminal: bool,
}

impl ChatStream {
    #[allow(clippy::too_many_arguments)]
    fn new(
        client: Arc<dyn HttpClient>,
        clock: Arc<dyn Clock>,
        url: String,
        headers: Vec<(String, String)>,
        body: Vec<u8>,
        cancellation: Cancellation,
        timeout: Duration,
        reasoning_field: Option<&'static str>,
        max_bytes: usize,
    ) -> Result<Self, ModelError> {
        let deadline = clock
            .now()
            .checked_add(timeout)
            .ok_or_else(|| invalid_request("request timeout is too large"))?;
        Ok(Self {
            pending: Some(PendingSend {
                client,
                request: HttpRequest {
                    method: HttpMethod::Post,
                    url,
                    headers,
                    body: Some(body),
                    timeout,
                    cancellation: cancellation.clone(),
                },
                exchange: None,
            }),
            body: None,
            deadline_timer: Sleep::new(clock.clone(), deadline),
            clock,
            cancelled: cancellation.cancelled(),
            cancellation,
            deadline,
            reasoning_field,
            max_bytes,
            received: 0,
            buffer: vec![],
            skip_lf: false,
            first_line: true,
            data: String::new(),
            events: VecDeque::new(),
            result: ModelResponse::default(),
            calls: BTreeMap::new(),
            terminal: false,
        })
    }

    fn check_interrupted(&self) -> Result<(), ModelError> {
        if self.cancellation.is_cancelled() {
            return Err(cancelled());
        }
        if self
            .deadline
            .saturating_duration_since(self.clock.now())
            .is_zero()
        {
            return Err(timed_out());
        }
        Ok(())
    }

    /// Registers the caller for cancellation and the deadline before it parks, so the stream
    /// wakes itself even when the transport cannot.
    fn park(&mut self, cx: &mut Context<'_>) -> Poll<Result<ModelEvent, ModelError>> {
        // Non-short-circuiting `|`: both futures must be polled so each one registers the waker.
        let interrupted = Pin::new(&mut self.cancelled).poll(cx).is_ready()
            | Pin::new(&mut self.deadline_timer).poll(cx).is_ready();
        if interrupted {
            cx.waker().wake_by_ref();
        }
        Poll::Pending
    }

    fn poll_event(&mut self, cx: &mut Context<'_>) -> Poll<Result<ModelEvent, ModelError>> {
        loop {
            // Interruption wins over queued events so a cancelled or expired turn ends promptly.
            self.check_interrupted()?;
            // Queued deltas are delivered before more input is read, which keeps wire order.
            if let Some(event) = self.events.pop_front() {
                return Poll::Ready(Ok(event));
            }
            if self.body.is_none() && self.poll_connect(cx)?.is_pending() {
                return self.park(cx);
            }
            if let Some(line) = self.take_line()? {
                if self.handle_line(&line)? {
                    return Poll::Ready(self.finish());
                }
                continue;
            }
            match self.poll_fill(cx)? {
                Poll::Pending => return self.park(cx),
                Poll::Ready(true) => return Poll::Ready(self.finish_at_eof()),
                Poll::Ready(false) => {}
            }
        }
    }

    /// Connects lazily on the first poll; the in-flight request parks the caller.
    fn poll_connect(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), ModelError>> {
        let Some(pending) = self.pending.as_mut() else {
            return Poll::Ready(Err(invalid_response("missing HTTP response")));
        };
        if pending.exchange.is_none() {
            let request = pending.request.clone();
            pending.exchange = Some(pending.client.send(request));
        }
        let exchange = pending.exchange.as_mut().expect("exchange created above");
        let response = match exchange.as_mut().poll(cx) {
            Poll::Ready(Ok(response)) => response,
            Poll::Ready(Err(error)) => return Poll::Ready(Err(transport_error(error))),
            Poll::Pending => return Poll::Pending,
        };
        if !(200..300).contains(&response.status) {
            return Poll::Ready(Err(status_error(response.status)));
        }
        let content_type = response.content_type.as_deref().unwrap_or("");
        if !content_type
            .split(';')
            .next()
            .is_some_and(|value| value.trim().eq_ignore_ascii_case("text/event-stream"))
        {
            return Poll::Ready(Err(invalid_response("expected text/event-stream response")));
        }
        self.body = Some(response.body);
        self.pending = None;
        Poll::Ready(Ok(()))
    }

    /// Removes the next complete line from the buffer, treating `\r`, `\n`, and `\r\n` as line
    /// endings and dropping a leading byte-order mark.
    fn take_line(&mut self) -> Result<Option<String>, ModelError> {
        // The `\n` of a CRLF pair may arrive in a later chunk, so it is dropped lazily here, once
        // there is a byte to inspect, rather than when the `\r` is consumed.
        if self.skip_lf && !self.buffer.is_empty() {
            self.skip_lf = false;
            if self.buffer[0] == b'\n' {
                self.buffer.remove(0);
            }
        }
        let Some(end) = self
            .buffer
            .iter()
            .position(|byte| matches!(byte, b'\n' | b'\r'))
        else {
            return Ok(None);
        };
        let line: Vec<_> = self.buffer.drain(..=end).collect();
        self.skip_lf = line.last() == Some(&b'\r');
        let line = std::str::from_utf8(&line[..line.len() - 1])
            .map_err(|_| invalid_response("SSE contains invalid UTF-8"))?;
        let line = if std::mem::take(&mut self.first_line) {
            line.strip_prefix('\u{feff}').unwrap_or(line)
        } else {
            line
        };
        Ok(Some(line.to_owned()))
    }

    /// Returns `true` once the server signalled the end of the stream.
    fn handle_line(&mut self, line: &str) -> Result<bool, ModelError> {
        if line.is_empty() {
            return self.dispatch();
        }
        // Comments and the `event`, `id`, and `retry` fields are ignored; only `data` matters.
        if let Some(data) = line.strip_prefix("data:") {
            self.data.push_str(data.strip_prefix(' ').unwrap_or(data));
            self.data.push('\n');
        }
        Ok(false)
    }

    /// Reads more of the body into the buffer; `Ready(true)` means the body ended.
    fn poll_fill(&mut self, cx: &mut Context<'_>) -> Poll<Result<bool, ModelError>> {
        let body = self
            .body
            .as_mut()
            .ok_or_else(|| invalid_response("missing HTTP response"))?;
        let mut chunk = [0u8; 4096];
        match body.poll_read_chunk(cx, &mut chunk) {
            Poll::Ready(Ok(0)) => Poll::Ready(Ok(true)),
            Poll::Ready(Ok(count)) => {
                if count > self.max_bytes.saturating_sub(self.received) {
                    return Poll::Ready(Err(invalid_response(
                        "stream exceeds response byte limit",
                    )));
                }
                self.received += count;
                self.buffer.extend_from_slice(&chunk[..count]);
                Poll::Ready(Ok(false))
            }
            Poll::Ready(Err(error)) => Poll::Ready(Err(transport_error(error))),
            Poll::Pending => Poll::Pending,
        }
    }

    fn finish_at_eof(&mut self) -> Result<ModelEvent, ModelError> {
        self.check_interrupted()?;
        // A final finish chunk is required even if the server omits [DONE].
        if !self.buffer.is_empty() || !self.data.is_empty() {
            return Err(invalid_response("truncated SSE event"));
        }
        self.finish()
    }

    fn dispatch(&mut self) -> Result<bool, ModelError> {
        let data = std::mem::take(&mut self.data);
        let data = data.trim();
        // Events without data, such as keep-alives, are skipped.
        if data.is_empty() {
            return Ok(false);
        }
        if data == "[DONE]" {
            return Ok(true);
        }
        let raw: Value =
            serde_json::from_str(data).map_err(|_| invalid_response("invalid SSE JSON"))?;
        if raw.get("error").is_some() {
            return Err(ModelError::new(
                ModelErrorClass::Provider,
                "provider reported a streaming error",
                false,
            ));
        }
        let chunk: Chunk = serde_json::from_value(raw)
            .map_err(|_| invalid_response("invalid completion chunk"))?;
        // Usage typically arrives in a trailing chunk with no choices, after the finish reason.
        if let Some(usage) = chunk.usage {
            self.result.usage = Some(Usage {
                input_tokens: usage.prompt_tokens,
                output_tokens: usage.completion_tokens,
            });
        }
        if chunk.choices.len() > 1 {
            return Err(invalid_response(
                "multiple completion choices are unsupported",
            ));
        }
        for choice in chunk.choices {
            if choice.index != 0 || !choice.delta.is_object() {
                return Err(invalid_response("invalid completion choice"));
            }
            // Nothing but the usage chunk may follow the finish reason.
            if !self.result.finish_reason.is_empty() {
                return Err(invalid_response("completion choice received after finish"));
            }
            if let Some(content) = string_field(&choice.delta, "content")? {
                self.result.text.push_str(content);
                if !content.is_empty() {
                    self.events.push_back(ModelEvent::TextDelta(content.into()));
                }
            }
            if let Some(field) = self.reasoning_field
                && let Some(reasoning) = string_field(&choice.delta, field)?
            {
                self.result.reasoning.push_str(reasoning);
                if !reasoning.is_empty() {
                    self.events
                        .push_back(ModelEvent::ReasoningDelta(reasoning.into()));
                }
            }
            if let Some(calls) = choice
                .delta
                .get("tool_calls")
                .filter(|value| !value.is_null())
            {
                let calls: Vec<CallDelta> = serde_json::from_value(calls.clone())
                    .map_err(|_| invalid_response("invalid tool-call delta"))?;
                for call in calls {
                    if call.kind.as_deref().is_some_and(|kind| kind != "function") {
                        return Err(invalid_response("unsupported tool-call type"));
                    }
                    // A call arrives spread over many chunks keyed by `index`, so every part is
                    // appended. The deltas sent to the caller are diagnostic; the arguments are
                    // parsed once, in `finish`, when they are complete.
                    let pending = self.calls.entry(call.index).or_default();
                    if let Some(id) = call.id {
                        pending.id.push_str(&id);
                    }
                    if let Some(function) = call.function {
                        if let Some(name) = function.name {
                            pending.name.push_str(&name);
                        }
                        if let Some(arguments) = function.arguments {
                            pending.arguments.push_str(&arguments);
                            self.events.push_back(ModelEvent::ToolCallDelta {
                                index: call.index,
                                fragment: arguments,
                            });
                        }
                    }
                }
            }
            if let Some(reason) = choice.finish_reason {
                if reason.is_empty() {
                    return Err(invalid_response("empty finish reason"));
                }
                self.result.finish_reason = reason;
            }
        }
        Ok(false)
    }

    fn finish(&mut self) -> Result<ModelEvent, ModelError> {
        if self.result.finish_reason.is_empty() {
            return Err(invalid_response("stream ended without a finish reason"));
        }
        let mut ids = BTreeSet::new();
        // The map iterates in index order, so a gap in the indices shows up as `expected != index`.
        for (expected, (index, call)) in std::mem::take(&mut self.calls).into_iter().enumerate() {
            if expected != index
                || call.id.is_empty()
                || call.name.is_empty()
                || !ids.insert(call.id.clone())
            {
                return Err(invalid_response("incomplete or duplicate tool call"));
            }
            let arguments: Value = serde_json::from_str(&call.arguments)
                .map_err(|_| invalid_response("tool-call arguments are not complete JSON"))?;
            if !arguments.is_object() {
                return Err(invalid_response("tool-call arguments must be an object"));
            }
            self.result.tool_calls.push(ToolCall {
                id: call.id,
                name: call.name,
                arguments,
            });
        }
        // Calls and finish reason must agree, so a response cut off by a limit, for example, is
        // rejected instead of having its calls acted on.
        if (!self.result.tool_calls.is_empty() && self.result.finish_reason != "tool_calls")
            || (self.result.tool_calls.is_empty() && self.result.finish_reason == "tool_calls")
        {
            return Err(invalid_response("tool calls and finish reason disagree"));
        }
        Ok(ModelEvent::Finished(std::mem::take(&mut self.result)))
    }

    fn release(&mut self) {
        self.terminal = true;
        self.pending = None;
        self.body = None;
        self.buffer.clear();
        self.data.clear();
        self.events.clear();
        self.calls.clear();
        self.result = ModelResponse::default();
    }
}

impl ModelStream for ChatStream {
    fn poll_next(&mut self, cx: &mut Context<'_>) -> Poll<Option<Result<ModelEvent, ModelError>>> {
        if self.terminal {
            return Poll::Ready(None);
        }
        let result = match self.poll_event(cx) {
            Poll::Pending => return Poll::Pending,
            Poll::Ready(result) => result,
        };
        // Free the connection as soon as the stream is over, even if the caller keeps it around.
        if result.is_err() || matches!(result, Ok(ModelEvent::Finished(_))) {
            self.release();
        }
        Poll::Ready(Some(result))
    }
}

fn string_field<'a>(value: &'a Value, field: &str) -> Result<Option<&'a str>, ModelError> {
    match value.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text)),
        _ => Err(invalid_response("completion delta field must be a string")),
    }
}

fn invalid_request(message: &str) -> ModelError {
    ModelError::new(ModelErrorClass::InvalidRequest, message, false)
}

fn invalid_response(message: &str) -> ModelError {
    ModelError::new(ModelErrorClass::InvalidResponse, message, false)
}

/// The interruption errors that both the transport and the stream itself report.
fn cancelled() -> ModelError {
    ModelError::new(
        ModelErrorClass::Cancelled,
        "provider request cancelled",
        false,
    )
}

fn timed_out() -> ModelError {
    ModelError::new(ModelErrorClass::Timeout, "provider request timed out", true)
}

fn transport_error(error: HttpTransportError) -> ModelError {
    match error {
        HttpTransportError::Cancelled => cancelled(),
        HttpTransportError::Timeout => timed_out(),
        // Only the health check tells these apart, because it reports `Unreachable` as a status.
        HttpTransportError::Unreachable | HttpTransportError::Network => ModelError::new(
            ModelErrorClass::Network,
            "provider connection or body read failed",
            true,
        ),
    }
}

fn status_error(status: u16) -> ModelError {
    // The message carries only the status code; server bodies are deliberately left out.
    let (class, retryable) = match status {
        401 | 403 => (ModelErrorClass::Authentication, false),
        408 | 504 => (ModelErrorClass::Timeout, true),
        429 => (ModelErrorClass::RateLimit, true),
        400..=499 => (ModelErrorClass::InvalidRequest, false),
        500..=599 => (ModelErrorClass::Provider, true),
        _ => (ModelErrorClass::Provider, false),
    };
    ModelError::new(class, format!("provider returned HTTP {status}"), retryable)
}

/// The endpoint status that `check` surfaces as a [`ProviderStatus`] instead of an error.
fn status_to_provider_status(status: u16) -> Option<ProviderStatus> {
    match status {
        401 | 403 => Some(ProviderStatus::Unauthorized),
        429 => Some(ProviderStatus::RateLimited),
        _ => None,
    }
}

/// The error `models` reports for a provider state that stopped a models fetch.
fn models_status_error(status: ProviderStatus) -> ModelError {
    match status {
        ProviderStatus::Unauthorized => ModelError::new(
            ModelErrorClass::Authentication,
            "provider rejected the API key",
            false,
        ),
        ProviderStatus::RateLimited => ModelError::new(
            ModelErrorClass::RateLimit,
            "provider is rate limiting requests",
            true,
        ),
        _ => ModelError::new(ModelErrorClass::Network, "provider is unreachable", true),
    }
}

#[cfg(test)]
mod tests {
    use std::io::Read;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::{Wake, Waker};
    use std::time::Duration;

    use crate::model::{GenerationSettings, ModelEvent, next_event_blocking};
    use crate::time::ManualClock;

    use super::*;

    struct NeverRespond;

    impl HttpClient for NeverRespond {
        fn send(&self, _request: HttpRequest) -> HttpSendFuture {
            Box::pin(std::future::pending())
        }
    }

    #[derive(Default)]
    struct CountWakes(AtomicUsize);

    impl Wake for CountWakes {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn stalled_stream(clock: Arc<ManualClock>, cancellation: Cancellation) -> ChatStream {
        ChatStream::new(
            Arc::new(NeverRespond),
            clock,
            "http://localhost/v1/chat/completions".into(),
            vec![],
            vec![],
            cancellation,
            Duration::from_secs(5),
            None,
            1024,
        )
        .unwrap()
    }

    #[test]
    fn a_stalled_stream_wakes_itself_at_its_deadline() {
        let clock = Arc::new(ManualClock::new());
        let mut stream = stalled_stream(clock.clone(), Cancellation::new());
        let wakes = Arc::new(CountWakes::default());
        let waker = Waker::from(wakes.clone());
        let mut cx = Context::from_waker(&waker);

        assert!(stream.poll_next(&mut cx).is_pending());
        assert_eq!(wakes.0.load(Ordering::SeqCst), 0);
        clock.advance(Duration::from_secs(5));
        assert_eq!(wakes.0.load(Ordering::SeqCst), 1);
        match stream.poll_next(&mut cx) {
            Poll::Ready(Some(Err(error))) => assert_eq!(error.class, ModelErrorClass::Timeout),
            _ => panic!("expected a timeout"),
        }
    }

    #[test]
    fn a_stalled_stream_wakes_itself_on_cancellation() {
        let clock = Arc::new(ManualClock::new());
        let cancellation = Cancellation::new();
        let mut stream = stalled_stream(clock, cancellation.clone());
        let wakes = Arc::new(CountWakes::default());
        let waker = Waker::from(wakes.clone());
        let mut cx = Context::from_waker(&waker);

        assert!(stream.poll_next(&mut cx).is_pending());
        cancellation.cancel();
        assert_eq!(wakes.0.load(Ordering::SeqCst), 1);
        match stream.poll_next(&mut cx) {
            Poll::Ready(Some(Err(error))) => assert_eq!(error.class, ModelErrorClass::Cancelled),
            _ => panic!("expected cancellation"),
        }
    }

    struct SliceBody(std::io::Cursor<Vec<u8>>);

    impl HttpBody for SliceBody {
        fn poll_read_chunk(
            &mut self,
            _cx: &mut Context<'_>,
            buffer: &mut [u8],
        ) -> Poll<Result<usize, HttpTransportError>> {
            Poll::Ready(Ok(self.0.read(buffer).unwrap()))
        }
    }

    fn respond(response: HttpResponse) -> HttpSendFuture {
        Box::pin(async move { Ok(response) })
    }

    #[test]
    fn mock_http_client_drives_sse_and_model_lists_without_sockets() {
        let mut client = MockHttpClient::new();
        client
            .expect_send()
            .times(2)
            .withf(|req| req.method == HttpMethod::Get && req.url.ends_with("/v1/models"))
            .returning(|_| {
                respond(HttpResponse {
                    status: 200,
                    content_type: Some("application/json".into()),
                    body: Box::new(SliceBody(std::io::Cursor::new(
                        br#"{"data":[{"id":"qwen3:8b"}]}"#.to_vec(),
                    ))),
                })
            });
        client
            .expect_send()
            .times(1)
            .withf(|req| req.method == HttpMethod::Post && req.url.ends_with("/v1/chat/completions"))
            .returning(|_| {
                let sse = concat!(
                    "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}]}\n\n",
                    "data: [DONE]\n\n"
                );
                respond(HttpResponse {
                    status: 200,
                    content_type: Some("text/event-stream".into()),
                    body: Box::new(SliceBody(std::io::Cursor::new(sse.as_bytes().to_vec()))),
                })
            });

        let clock = Arc::new(ManualClock::new());
        let provider =
            OllamaProvider::with_dependencies(OllamaConfig::default(), Arc::new(client), clock)
                .unwrap();
        assert_eq!(
            provider.models().unwrap(),
            Some(vec!["qwen3:8b".to_owned()])
        );
        assert_eq!(
            provider.check("qwen3:8b").unwrap(),
            Some(ProviderStatus::Ready)
        );

        let mut stream = provider
            .stream(ModelRequest {
                model: "qwen3:8b".into(),
                messages: vec![Message::User {
                    text: "hello".into(),
                }],
                tools: vec![],
                generation: GenerationSettings::default(),
                cancellation: Cancellation::new(),
                timeout: Duration::from_secs(5),
            })
            .unwrap();
        assert!(matches!(
            next_event_blocking(&mut *stream),
            Some(Ok(ModelEvent::TextDelta(text))) if text == "hi"
        ));
        assert!(matches!(
            next_event_blocking(&mut *stream),
            Some(Ok(ModelEvent::Finished(resp))) if resp.text == "hi"
        ));
        assert!(next_event_blocking(&mut *stream).is_none());
    }
}
