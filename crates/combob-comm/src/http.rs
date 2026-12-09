//! Synchronous HTTP/REST client backed by `ureq` v3.

use std::time::Duration;

use crate::CommError;

/// Result of an HTTP GET or POST request.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HttpResponse {
    pub status: u16,
    pub ok: bool,
    pub body: String,
}

/// Persistent HTTP client reusing a single `ureq::Agent` (connection pool and TLS state) across
/// requests.
pub struct HttpClient {
    agent: ureq::Agent,
}

impl HttpClient {
    /// Creates an HTTP client with a global per-request `timeout`.
    pub fn new(timeout: Duration) -> Self {
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_global(Some(timeout))
            .http_status_as_error(false)
            .build()
            .into();
        Self { agent }
    }

    /// Sends an HTTP POST with `application/json` body `json_body` and optional extra `headers`.
    pub fn post_json(
        &self,
        url: &str,
        json_body: &str,
        headers: &[(&str, &str)],
        fail_on_error: bool,
    ) -> Result<HttpResponse, CommError> {
        let url = validate_url(url)?;
        let mut req = self
            .agent
            .post(url)
            .header("content-type", "application/json");
        for &(k, v) in headers {
            req = req.header(k, v);
        }
        let mut response = req
            .send(json_body.as_bytes())
            .map_err(|e| CommError::Io(format!("HTTP POST failed: {e}")))?;
        finish_response(&mut response, fail_on_error)
    }

    /// Sends an HTTP GET request with optional extra `headers`.
    pub fn get(
        &self,
        url: &str,
        headers: &[(&str, &str)],
        fail_on_error: bool,
    ) -> Result<HttpResponse, CommError> {
        let url = validate_url(url)?;
        let mut req = self.agent.get(url);
        for &(k, v) in headers {
            req = req.header(k, v);
        }
        let mut response = req
            .call()
            .map_err(|e| CommError::Io(format!("HTTP GET failed: {e}")))?;
        finish_response(&mut response, fail_on_error)
    }
}

/// Sends a one-shot HTTP POST with `application/json` body `json_body` to `url`.
pub fn post_json(
    url: &str,
    json_body: &str,
    timeout: Duration,
    fail_on_error: bool,
) -> Result<HttpResponse, CommError> {
    HttpClient::new(timeout).post_json(url, json_body, &[], fail_on_error)
}

/// Sends a one-shot HTTP GET request to `url`.
pub fn get(url: &str, timeout: Duration, fail_on_error: bool) -> Result<HttpResponse, CommError> {
    HttpClient::new(timeout).get(url, &[], fail_on_error)
}

fn validate_url(url: &str) -> Result<&str, CommError> {
    let url = url.trim();
    if url.is_empty() {
        return Err(CommError::InvalidConfig(
            "HTTP URL must not be empty".into(),
        ));
    }
    Ok(url)
}

fn finish_response(
    response: &mut ureq::http::Response<ureq::Body>,
    fail_on_error: bool,
) -> Result<HttpResponse, CommError> {
    let status = response.status().as_u16();
    let body = response
        .body_mut()
        .read_to_string()
        .map_err(|e| CommError::Io(format!("HTTP body read failed: {e}")))?;
    if fail_on_error && status >= 400 {
        return Err(CommError::HttpStatus { status, body });
    }
    Ok(HttpResponse {
        status,
        ok: (200..300).contains(&status),
        body,
    })
}
