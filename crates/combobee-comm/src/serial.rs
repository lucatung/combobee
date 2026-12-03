//! Synchronous RS-232/RS-485 serial port transport backed by `serial2` v0.2.

use std::time::{Duration, Instant};

pub use serial2::{CharSize, Parity, SerialPort, StopBits};

use crate::{CommError, Delimiter};

/// Parameters for one serial port send or request-reply exchange.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SerialConfig {
    pub port: String,
    pub baud_rate: u32,
    pub data_bits: CharSize,
    pub parity: Parity,
    pub stop_bits: StopBits,
    pub delimiter: Delimiter,
    pub timeout: Duration,
    /// When true, reads one `\n`-terminated reply line after sending.
    pub wait_reply: bool,
}

/// Outcome of [`send`] or [`SerialClient::send`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SerialOutcome {
    pub sent_bytes: usize,
    pub reply: Option<String>,
}

/// Persistent serial port client that keeps the port open across sends.
pub struct SerialClient {
    config: SerialConfig,
    port: SerialPort,
}

impl SerialClient {
    /// Opens the configured serial port.
    pub fn open(config: SerialConfig) -> Result<Self, CommError> {
        let port_name = config.port.trim();
        if port_name.is_empty() {
            return Err(CommError::InvalidConfig(
                "serial port name must not be empty".into(),
            ));
        }
        let port = SerialPort::open(port_name, |mut settings: serial2::Settings| {
            settings.set_raw();
            settings
                .set_baud_rate(config.baud_rate)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?;
            settings.set_char_size(config.data_bits);
            settings.set_parity(config.parity);
            settings.set_stop_bits(config.stop_bits);
            Ok(settings)
        })
        .map_err(|e| CommError::Io(format!("failed to open serial port {port_name}: {e}")))?;
        let mut port = port;
        port.set_read_timeout(config.timeout)
            .map_err(|e| CommError::Io(format!("serial read timeout: {e}")))?;
        port.set_write_timeout(config.timeout)
            .map_err(|e| CommError::Io(format!("serial write timeout: {e}")))?;
        Ok(Self { config, port })
    }

    /// Writes `payload` + `delimiter` and optionally reads a `\n`-terminated reply line within
    /// a total deadline of `config.timeout`.
    pub fn send(&mut self, payload: &str) -> Result<SerialOutcome, CommError> {
        let mut text = String::with_capacity(payload.len() + 2);
        text.push_str(payload);
        text.push_str(self.config.delimiter.as_str());

        self.port
            .write_all(text.as_bytes())
            .map_err(|e| CommError::Io(format!("serial write: {e}")))?;
        self.port
            .flush()
            .map_err(|e| CommError::Io(format!("serial flush: {e}")))?;

        let reply = if self.config.wait_reply {
            let deadline = Instant::now() + self.config.timeout;
            let mut buf = Vec::new();
            let mut byte = [0u8; 1];
            while buf.len() < 4096 {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    if buf.is_empty() {
                        return Err(CommError::Io("serial read: timed out".into()));
                    }
                    break;
                }
                let _ = self.port.set_read_timeout(remaining);
                match self.port.read(&mut byte) {
                    Ok(0) => break,
                    Ok(_) => {
                        if byte[0] == b'\n' {
                            break;
                        }
                        buf.push(byte[0]);
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::TimedOut && !buf.is_empty() => break,
                    Err(e) => return Err(CommError::Io(format!("serial read: {e}"))),
                }
            }
            let _ = self.port.set_read_timeout(self.config.timeout);
            Some(
                String::from_utf8_lossy(&buf)
                    .trim_end_matches('\r')
                    .to_owned(),
            )
        } else {
            None
        };

        Ok(SerialOutcome {
            sent_bytes: text.len(),
            reply,
        })
    }
}

/// Returns the serial devices currently exposed by the operating system, in display order.
///
/// Fails when port enumeration is unavailable or the operating system refuses the query.
pub fn available_ports() -> std::io::Result<Vec<String>> {
    let mut ports: Vec<_> = SerialPort::available_ports()?
        .into_iter()
        .map(|path| path.display().to_string())
        .collect();
    ports.sort();
    ports.dedup();
    Ok(ports)
}

/// Opens `config.port`, writes `payload` + `config.delimiter`, and optionally reads a reply line
/// when `config.wait_reply` is true.
pub fn send(config: &SerialConfig, payload: &str) -> Result<SerialOutcome, CommError> {
    SerialClient::open(config.clone())?.send(payload)
}
