//! Synchronous UDP datagram send and bounded-timeout receive.

use std::net::{SocketAddr, UdpSocket};
use std::time::Duration;

use crate::net::resolve_addrs;
use crate::{CommError, Delimiter};

/// One received UDP datagram.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct UdpMessage {
    pub bytes: usize,
    pub peer: String,
    pub message: String,
}

/// Persistent UDP sender holding a bound socket matching the target address family (IPv4 or IPv6).
pub struct UdpSender {
    socket: UdpSocket,
    target: SocketAddr,
    delimiter: Delimiter,
}

impl UdpSender {
    /// Resolves `host:port`, binds a local socket of matching address family, and sets `timeout`.
    pub fn open(
        host: &str,
        port: u16,
        delimiter: Delimiter,
        timeout: Duration,
    ) -> Result<Self, CommError> {
        let addrs = resolve_addrs(host, port)?;
        let target = addrs[0];
        let bind_addr = if target.is_ipv6() {
            "[::]:0"
        } else {
            "0.0.0.0:0"
        };
        let socket =
            UdpSocket::bind(bind_addr).map_err(|e| CommError::Io(format!("UDP bind: {e}")))?;
        if !timeout.is_zero() {
            socket
                .set_write_timeout(Some(timeout))
                .map_err(|e| CommError::Io(e.to_string()))?;
        }
        Ok(Self {
            socket,
            target,
            delimiter,
        })
    }

    /// Sends `payload` + `delimiter` as one UDP datagram, returning bytes sent.
    pub fn send(&self, payload: &str) -> Result<usize, CommError> {
        let mut text = String::with_capacity(payload.len() + 2);
        text.push_str(payload);
        text.push_str(self.delimiter.as_str());
        self.socket
            .send_to(text.as_bytes(), self.target)
            .map_err(|e| CommError::Io(format!("UDP send: {e}")))
    }
}

/// Persistent UDP receiver holding a bound local socket.
pub struct UdpReceiver {
    socket: UdpSocket,
}

impl UdpReceiver {
    /// Binds `bind_host:port` with read `timeout`.
    pub fn bind(bind_host: &str, port: u16, timeout: Duration) -> Result<Self, CommError> {
        let bind_host = bind_host.trim();
        if bind_host.is_empty() {
            return Err(CommError::InvalidConfig(
                "bind_host must not be empty".into(),
            ));
        }
        let socket = UdpSocket::bind((bind_host, port))
            .map_err(|e| CommError::Io(format!("UDP bind {bind_host}:{port}: {e}")))?;
        socket
            .set_read_timeout(Some(timeout))
            .map_err(|e| CommError::Io(e.to_string()))?;
        Ok(Self { socket })
    }

    /// Receives one UDP datagram from the bound socket.
    pub fn receive(&self) -> Result<UdpMessage, CommError> {
        let mut buf = vec![0u8; 65535];
        let (bytes, peer) = self
            .socket
            .recv_from(&mut buf)
            .map_err(|e| CommError::Io(format!("UDP receive: {e}")))?;
        let message = String::from_utf8_lossy(&buf[..bytes])
            .trim_end_matches(['\r', '\n'])
            .to_owned();
        Ok(UdpMessage {
            bytes,
            peer: peer.to_string(),
            message,
        })
    }
}

/// Sends `payload` + `delimiter` as one UDP datagram to `host:port`, returning bytes sent.
pub fn send(
    host: &str,
    port: u16,
    delimiter: Delimiter,
    payload: &str,
    timeout: Duration,
) -> Result<usize, CommError> {
    UdpSender::open(host, port, delimiter, timeout)?.send(payload)
}

/// Binds `bind_host:port` and receives one UDP datagram within `timeout`.
pub fn receive(bind_host: &str, port: u16, timeout: Duration) -> Result<UdpMessage, CommError> {
    UdpReceiver::bind(bind_host, port, timeout)?.receive()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn udp_send_and_receive_round_trip_over_ipv4_and_ipv6() {
        let recv_v4 = UdpReceiver::bind("127.0.0.1", 0, Duration::from_secs(2)).unwrap();
        let port_v4 = recv_v4.socket.local_addr().unwrap().port();
        let sent = send(
            "127.0.0.1",
            port_v4,
            Delimiter::Lf,
            "HELLO",
            Duration::from_secs(2),
        )
        .unwrap();
        assert_eq!(sent, 6);
        let msg = recv_v4.receive().unwrap();
        assert_eq!(msg.message, "HELLO");

        if let Ok(recv_v6) = UdpReceiver::bind("::1", 0, Duration::from_secs(2)) {
            let port_v6 = recv_v6.socket.local_addr().unwrap().port();
            let sent = send(
                "::1",
                port_v6,
                Delimiter::None,
                "IPV6",
                Duration::from_secs(2),
            )
            .unwrap();
            assert_eq!(sent, 4);
            let msg = recv_v6.receive().unwrap();
            assert_eq!(msg.message, "IPV6");
        }
    }
}
