//! Industrial communication transports for ComboBee: TCP, UDP, HTTP/REST, and Serial
//! (RS-232/RS-485).
//!
//! Every transport is synchronous and enforces explicit timeouts, matching the blocking worker
//! thread model of `combobee-workflow` while remaining independent of workflows and UI code so
//! any host can reuse it directly.

pub mod http;
mod net;
pub mod serial;
pub mod tcp;
pub mod udp;

use std::error::Error;
use std::fmt;

/// Line terminator appended to text-framed TCP, UDP, or serial messages.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Delimiter {
    None,
    Lf,
    #[default]
    CrLf,
}

impl Delimiter {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "",
            Self::Lf => "\n",
            Self::CrLf => "\r\n",
        }
    }
}

/// Why a communication operation failed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CommError {
    InvalidConfig(String),
    Io(String),
    HttpStatus { status: u16, body: String },
}

impl fmt::Display for CommError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) | Self::Io(msg) => f.write_str(msg),
            Self::HttpStatus { status, body } => {
                write!(f, "HTTP returned status {status}: {body}")
            }
        }
    }
}

impl Error for CommError {}
