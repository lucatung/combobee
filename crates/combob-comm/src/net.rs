//! Shared address resolution helpers for network transports.

use std::net::{SocketAddr, ToSocketAddrs};

use crate::CommError;

/// Resolves `host:port` into one or more socket addresses.
pub(crate) fn resolve_addrs(host: &str, port: u16) -> Result<Vec<SocketAddr>, CommError> {
    let host = host.trim();
    if host.is_empty() {
        return Err(CommError::InvalidConfig("host must not be empty".into()));
    }
    let addrs: Vec<SocketAddr> = (host, port)
        .to_socket_addrs()
        .map_err(|e| CommError::Io(format!("failed to resolve {host}:{port}: {e}")))?
        .collect();
    if addrs.is_empty() {
        return Err(CommError::Io(format!(
            "no address resolved for {host}:{port}"
        )));
    }
    Ok(addrs)
}
