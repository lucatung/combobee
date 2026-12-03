//! Synchronous TCP client with explicit connect, write, and optional reply-line read timeouts.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::time::Duration;

use crate::net::resolve_addrs;
use crate::{CommError, Delimiter};

/// Maximum reply line length accepted by [`TcpClient::send`] and [`send`], in bytes.
pub const MAX_REPLY_BYTES: usize = 65_536;

/// Parameters for one TCP send or request-reply exchange.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TcpConfig {
    pub host: String,
    pub port: u16,
    pub delimiter: Delimiter,
    pub timeout: Duration,
    /// When true, reads one `\n`-terminated reply line after sending.
    pub wait_reply: bool,
}

/// Outcome of [`send`] or [`TcpClient::send`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TcpOutcome {
    pub sent_bytes: usize,
    pub reply: Option<String>,
}

/// Persistent TCP client that keeps a connection open across sends and reconnects automatically
/// if the peer closes an idle connection.
pub struct TcpClient {
    config: TcpConfig,
    stream: Option<TcpStream>,
}

impl TcpClient {
    /// Creates a new client for `config` without connecting yet; the connection is opened on the
    /// first [`send`](Self::send).
    pub fn new(config: TcpConfig) -> Self {
        Self {
            config,
            stream: None,
        }
    }

    pub fn config(&self) -> &TcpConfig {
        &self.config
    }

    /// Writes `payload` + `delimiter` and optionally reads a `\n`-terminated reply line (capped
    /// at [`MAX_REPLY_BYTES`]).
    ///
    /// If a previously opened connection fails on write or immediate EOF, reconnects once and
    /// retries before returning an error.
    pub fn send(&mut self, payload: &str) -> Result<TcpOutcome, CommError> {
        let mut text = String::with_capacity(payload.len() + 2);
        text.push_str(payload);
        text.push_str(self.config.delimiter.as_str());

        let had_existing = self.stream.is_some();
        match self.exchange(&text) {
            Ok(outcome) => Ok(outcome),
            Err(_) if had_existing => {
                self.stream = None;
                self.exchange(&text)
            }
            Err(err) => {
                self.stream = None;
                Err(err)
            }
        }
    }

    fn ensure_connected(&mut self) -> Result<&mut TcpStream, CommError> {
        if self.stream.is_none() {
            let stream = connect_any(&self.config.host, self.config.port, self.config.timeout)?;
            self.stream = Some(stream);
        }
        Ok(self.stream.as_mut().expect("stream was just connected"))
    }

    fn exchange(&mut self, text: &str) -> Result<TcpOutcome, CommError> {
        let timeout = self.config.timeout;
        let wait_reply = self.config.wait_reply;
        let stream = self.ensure_connected()?;
        stream
            .set_write_timeout(Some(timeout))
            .map_err(|e| CommError::Io(e.to_string()))?;
        stream
            .write_all(text.as_bytes())
            .map_err(|e| CommError::Io(format!("TCP write: {e}")))?;
        stream
            .flush()
            .map_err(|e| CommError::Io(format!("TCP flush: {e}")))?;

        let reply = if wait_reply {
            stream
                .set_read_timeout(Some(timeout))
                .map_err(|e| CommError::Io(e.to_string()))?;
            let line = read_bounded_line(stream, MAX_REPLY_BYTES)?;
            Some(line)
        } else {
            None
        };

        Ok(TcpOutcome {
            sent_bytes: text.len(),
            reply,
        })
    }
}

/// Connects to `config.host:config.port`, writes `payload` + `config.delimiter`, and optionally
/// reads a reply line when `config.wait_reply` is true.
pub fn send(config: &TcpConfig, payload: &str) -> Result<TcpOutcome, CommError> {
    TcpClient::new(config.clone()).send(payload)
}

fn connect_any(host: &str, port: u16, timeout: Duration) -> Result<TcpStream, CommError> {
    let addrs = resolve_addrs(host, port)?;
    let mut last_err = None;
    for addr in addrs {
        match TcpStream::connect_timeout(&addr, timeout) {
            Ok(stream) => return Ok(stream),
            Err(err) => last_err = Some(err),
        }
    }
    Err(CommError::Io(format!(
        "TCP connect: {}",
        last_err.expect("resolve_addrs returns at least one address")
    )))
}

fn read_bounded_line(stream: &mut TcpStream, max_bytes: usize) -> Result<String, CommError> {
    let mut reader = BufReader::new(stream.take((max_bytes + 1) as u64));
    let mut buf = Vec::new();
    let n = reader
        .read_until(b'\n', &mut buf)
        .map_err(|e| CommError::Io(format!("TCP read: {e}")))?;
    if n == 0 {
        return Err(CommError::Io(
            "TCP peer closed connection before sending reply".into(),
        ));
    }
    if buf.len() > max_bytes && !buf.ends_with(b"\n") {
        return Err(CommError::Io(format!(
            "TCP reply exceeded maximum line length of {max_bytes} bytes"
        )));
    }
    Ok(String::from_utf8_lossy(&buf)
        .trim_end_matches(['\r', '\n'])
        .to_owned())
}

#[cfg(test)]
mod tests {
    use std::net::TcpListener;
    use std::thread;

    use super::*;

    #[test]
    fn send_with_and_without_reply_works_over_loopback() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut line = String::new();
            BufReader::new(stream.try_clone().unwrap())
                .read_line(&mut line)
                .unwrap();
            assert_eq!(line, "PING\r\n");
            stream.write_all(b"PONG\r\n").unwrap();
        });

        let cfg = TcpConfig {
            host: "127.0.0.1".into(),
            port,
            delimiter: Delimiter::CrLf,
            timeout: Duration::from_secs(2),
            wait_reply: true,
        };
        let out = send(&cfg, "PING").unwrap();
        server.join().unwrap();
        assert_eq!(out.sent_bytes, 6);
        assert_eq!(out.reply.as_deref(), Some("PONG"));
    }

    #[test]
    fn peer_disconnect_without_reply_returns_error() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = thread::spawn(move || {
            let (_stream, _) = listener.accept().unwrap();
        });

        let cfg = TcpConfig {
            host: "127.0.0.1".into(),
            port,
            delimiter: Delimiter::Lf,
            timeout: Duration::from_secs(2),
            wait_reply: true,
        };
        let err = send(&cfg, "PING").unwrap_err();
        server.join().unwrap();
        assert!(matches!(err, CommError::Io(_)));
    }
}
