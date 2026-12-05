//! Workflow operator wrappers around [`combobee_comm`] with persistent session management.

use std::sync::Arc;

use combobee_utils::i18n::LocalizedText;
use std::time::Duration;

use combobee_comm::Delimiter;
use combobee_comm::http::HttpClient;
use combobee_comm::serial::{CharSize, Parity, SerialClient, SerialConfig, StopBits};
use combobee_comm::tcp::{TcpClient, TcpConfig};
use combobee_comm::udp::{UdpReceiver, UdpSender};
use serde_json::json;

use crate::data::{MetricValue, Metrics, Payload, PortDef, PortType};
use crate::operator::{
    Behavior, Category, Operator, OptionDef, ParamDef, ParamKind, Params, StatefulOp,
};

use super::ANY_IN;

const FORMATS: [OptionDef; 2] = [OptionDef::same("json"), OptionDef::new("kv", "键值文本")];
const DELIMITERS: [OptionDef; 3] = [
    OptionDef::new("lf", "LF"),
    OptionDef::new("crlf", "CRLF"),
    OptionDef::new("none", "无"),
];
const DATA_BITS: [OptionDef; 2] = [OptionDef::same("8"), OptionDef::same("7")];
const PARITIES: [OptionDef; 3] = [
    OptionDef::new("none", "无"),
    OptionDef::new("even", "偶校验"),
    OptionDef::new("odd", "奇校验"),
];
const STOP_BITS: [OptionDef; 2] = [OptionDef::same("1"), OptionDef::same("2")];

const RESULT_OUT: [PortDef; 1] = [PortDef::new("result", "Result", "结果", PortType::Metrics)];

pub(super) const OPERATORS: &[Operator] = &[
    Operator {
        id: "comm.tcp",
        title: LocalizedText::new("TCP client", "TCP 客户端"),
        category: Category::Communication,
        description: LocalizedText::new(
            "Sends formatted Metrics or Table data over a persistent TCP connection and optionally reads a reply line.",
            "通过持久 TCP 连接发送格式化的 Metrics 或 Table 数据，并可选择读取一行回复。",
        ),
        inputs: &ANY_IN,
        outputs: &RESULT_OUT,
        params: &[
            ParamDef {
                name: "host",
                label: LocalizedText::new("Host", "主机"),
                description: LocalizedText::new(
                    "Target IP address or hostname.",
                    "目标 IP 地址或主机名。",
                ),
                kind: ParamKind::Text("127.0.0.1"),
            },
            ParamDef {
                name: "port",
                label: LocalizedText::new("Port", "端口"),
                description: LocalizedText::new("Target TCP port.", "目标 TCP 端口。"),
                kind: ParamKind::Int {
                    min: 1,
                    max: 65535,
                    default: 9000,
                },
            },
            ParamDef {
                name: "format",
                label: LocalizedText::new("Format", "格式"),
                description: LocalizedText::new(
                    "Payload encoding: json or key=value text.",
                    "有效载荷编码：JSON 或键值文本。",
                ),
                kind: ParamKind::Choice(&FORMATS, "json"),
            },
            ParamDef {
                name: "delimiter",
                label: LocalizedText::new("Delimiter", "分隔符"),
                description: LocalizedText::new(
                    "Line terminator appended to each message.",
                    "附加到每条消息末尾的行终止符。",
                ),
                kind: ParamKind::Choice(&DELIMITERS, "crlf"),
            },
            ParamDef {
                name: "wait_reply",
                label: LocalizedText::new("Wait reply", "等待回复"),
                description: LocalizedText::new(
                    "Read a reply line from the peer after sending.",
                    "发送后读取对端的一行回复。",
                ),
                kind: ParamKind::Bool(false),
            },
            ParamDef {
                name: "timeout_ms",
                label: LocalizedText::new("Timeout (ms)", "超时（毫秒）"),
                description: LocalizedText::new(
                    "Connect, write, and read timeout in milliseconds.",
                    "连接、写入和读取超时，单位为毫秒。",
                ),
                kind: ParamKind::Int {
                    min: 10,
                    max: 60_000,
                    default: 2000,
                },
            },
        ],
        behavior: Behavior::Stateful(open_tcp),
    },
    Operator {
        id: "comm.udp_send",
        title: LocalizedText::new("UDP client", "UDP 客户端"),
        category: Category::Communication,
        description: LocalizedText::new(
            "Sends a formatted Metrics or Table datagram to a UDP server.",
            "将格式化的 Metrics 或 Table 数据报发送到 UDP 服务器。",
        ),
        inputs: &ANY_IN,
        outputs: &RESULT_OUT,
        params: &[
            ParamDef {
                name: "host",
                label: LocalizedText::new("Host", "主机"),
                description: LocalizedText::new(
                    "Target IP address or hostname.",
                    "目标 IP 地址或主机名。",
                ),
                kind: ParamKind::Text("127.0.0.1"),
            },
            ParamDef {
                name: "port",
                label: LocalizedText::new("Port", "端口"),
                description: LocalizedText::new("Target UDP port.", "目标 UDP 端口。"),
                kind: ParamKind::Int {
                    min: 1,
                    max: 65535,
                    default: 9001,
                },
            },
            ParamDef {
                name: "format",
                label: LocalizedText::new("Format", "格式"),
                description: LocalizedText::new(
                    "Payload encoding: json or key=value text.",
                    "有效载荷编码：JSON 或键值文本。",
                ),
                kind: ParamKind::Choice(&FORMATS, "json"),
            },
            ParamDef {
                name: "delimiter",
                label: LocalizedText::new("Delimiter", "分隔符"),
                description: LocalizedText::new(
                    "Terminator appended to the datagram.",
                    "附加到数据报末尾的终止符。",
                ),
                kind: ParamKind::Choice(&DELIMITERS, "none"),
            },
            ParamDef {
                name: "timeout_ms",
                label: LocalizedText::new("Timeout (ms)", "超时（毫秒）"),
                description: LocalizedText::new(
                    "Write timeout in milliseconds.",
                    "写入超时，单位为毫秒。",
                ),
                kind: ParamKind::Int {
                    min: 10,
                    max: 60_000,
                    default: 2000,
                },
            },
        ],
        behavior: Behavior::Stateful(open_udp_send),
    },
    Operator {
        id: "comm.udp_receive",
        title: LocalizedText::new("UDP server", "UDP 服务器"),
        category: Category::Communication,
        description: LocalizedText::new(
            "Listens on a local port and receives one UDP datagram within a timeout.",
            "在本地端口监听，并在超时内接收一个 UDP 数据报。",
        ),
        inputs: &[],
        outputs: &RESULT_OUT,
        params: &[
            ParamDef {
                name: "bind_host",
                label: LocalizedText::new("Bind host", "绑定地址"),
                description: LocalizedText::new(
                    "Local interface address to bind.",
                    "要绑定的本地接口地址。",
                ),
                kind: ParamKind::Text("0.0.0.0"),
            },
            ParamDef {
                name: "port",
                label: LocalizedText::new("Port", "端口"),
                description: LocalizedText::new(
                    "Local UDP port to listen on.",
                    "要监听的本地 UDP 端口。",
                ),
                kind: ParamKind::Int {
                    min: 1,
                    max: 65535,
                    default: 9001,
                },
            },
            ParamDef {
                name: "timeout_ms",
                label: LocalizedText::new("Timeout (ms)", "超时（毫秒）"),
                description: LocalizedText::new(
                    "Receive timeout in milliseconds.",
                    "接收超时，单位为毫秒。",
                ),
                kind: ParamKind::Int {
                    min: 10,
                    max: 60_000,
                    default: 2000,
                },
            },
        ],
        behavior: Behavior::Stateful(open_udp_receive),
    },
    Operator {
        id: "comm.http_post",
        title: LocalizedText::new("HTTP POST", "HTTP POST"),
        category: Category::Communication,
        description: LocalizedText::new(
            "Posts upstream Metrics or Table as JSON to an HTTP/REST endpoint.",
            "将上游 Metrics 或 Table 以 JSON 形式 POST 到 HTTP/REST 端点。",
        ),
        inputs: &ANY_IN,
        outputs: &RESULT_OUT,
        params: &[
            ParamDef {
                name: "url",
                label: LocalizedText::new("URL", "URL"),
                description: LocalizedText::new(
                    "Destination HTTP or HTTPS endpoint.",
                    "目标 HTTP 或 HTTPS 端点。",
                ),
                kind: ParamKind::Text("http://127.0.0.1:8080/inspect"),
            },
            ParamDef {
                name: "headers",
                label: LocalizedText::new("Headers", "请求头"),
                description: LocalizedText::new(
                    "Optional extra HTTP headers separated by ';' (e.g. Authorization: Bearer tok; X-Line: 1).",
                    "可选的额外 HTTP 请求头，以“;”分隔，例如 Authorization: Bearer tok; X-Line: 1。",
                ),
                kind: ParamKind::Text(""),
            },
            ParamDef {
                name: "timeout_ms",
                label: LocalizedText::new("Timeout (ms)", "超时（毫秒）"),
                description: LocalizedText::new(
                    "Request timeout in milliseconds.",
                    "请求超时，单位为毫秒。",
                ),
                kind: ParamKind::Int {
                    min: 10,
                    max: 60_000,
                    default: 5000,
                },
            },
            ParamDef {
                name: "fail_on_error",
                label: LocalizedText::new("Fail on 4xx/5xx", "4xx/5xx 时失败"),
                description: LocalizedText::new(
                    "Mark node failed when HTTP status is >= 400.",
                    "HTTP 状态码大于等于 400 时将节点标记为失败。",
                ),
                kind: ParamKind::Bool(true),
            },
        ],
        behavior: Behavior::Stateful(open_http_post),
    },
    Operator {
        id: "comm.http_get",
        title: LocalizedText::new("HTTP GET", "HTTP GET"),
        category: Category::Communication,
        description: LocalizedText::new(
            "Fetches a response from an HTTP/REST endpoint.",
            "从 HTTP/REST 端点获取响应。",
        ),
        inputs: &[],
        outputs: &RESULT_OUT,
        params: &[
            ParamDef {
                name: "url",
                label: LocalizedText::new("URL", "URL"),
                description: LocalizedText::new(
                    "HTTP or HTTPS endpoint URL.",
                    "HTTP 或 HTTPS 端点 URL。",
                ),
                kind: ParamKind::Text("http://127.0.0.1:8080/status"),
            },
            ParamDef {
                name: "headers",
                label: LocalizedText::new("Headers", "请求头"),
                description: LocalizedText::new(
                    "Optional extra HTTP headers separated by ';' (e.g. Authorization: Bearer tok).",
                    "可选的额外 HTTP 请求头，以“;”分隔，例如 Authorization: Bearer tok。",
                ),
                kind: ParamKind::Text(""),
            },
            ParamDef {
                name: "timeout_ms",
                label: LocalizedText::new("Timeout (ms)", "超时（毫秒）"),
                description: LocalizedText::new(
                    "Request timeout in milliseconds.",
                    "请求超时，单位为毫秒。",
                ),
                kind: ParamKind::Int {
                    min: 10,
                    max: 60_000,
                    default: 5000,
                },
            },
            ParamDef {
                name: "fail_on_error",
                label: LocalizedText::new("Fail on 4xx/5xx", "4xx/5xx 时失败"),
                description: LocalizedText::new(
                    "Mark node failed when HTTP status is >= 400.",
                    "HTTP 状态码大于等于 400 时将节点标记为失败。",
                ),
                kind: ParamKind::Bool(false),
            },
        ],
        behavior: Behavior::Stateful(open_http_get),
    },
    Operator {
        id: "comm.serial",
        title: LocalizedText::new("Serial port", "串口通信"),
        category: Category::Communication,
        description: LocalizedText::new(
            "Sends formatted Metrics or Table data over a persistent serial port and optionally reads a reply line.",
            "通过持久串口发送格式化的 Metrics 或 Table 数据，并可选择读取一行回复。",
        ),
        inputs: &ANY_IN,
        outputs: &RESULT_OUT,
        params: &[
            ParamDef {
                name: "port",
                label: LocalizedText::new("Port", "端口"),
                description: LocalizedText::new(
                    "Serial device detected by the operating system.",
                    "操作系统检测到的串口设备。",
                ),
                kind: ParamKind::SerialPort,
            },
            ParamDef {
                name: "baud_rate",
                label: LocalizedText::new("Baud rate", "波特率"),
                description: LocalizedText::new(
                    "Bits per second (e.g. 9600, 115200).",
                    "每秒传输位数，例如 9600、115200。",
                ),
                kind: ParamKind::Int {
                    min: 300,
                    max: 4_000_000,
                    default: 115_200,
                },
            },
            ParamDef {
                name: "data_bits",
                label: LocalizedText::new("Data bits", "数据位"),
                description: LocalizedText::new("Bits per byte.", "每字节的位数。"),
                kind: ParamKind::Choice(&DATA_BITS, "8"),
            },
            ParamDef {
                name: "parity",
                label: LocalizedText::new("Parity", "校验位"),
                description: LocalizedText::new("Serial parity bit.", "串口校验位。"),
                kind: ParamKind::Choice(&PARITIES, "none"),
            },
            ParamDef {
                name: "stop_bits",
                label: LocalizedText::new("Stop bits", "停止位"),
                description: LocalizedText::new("Number of stop bits.", "停止位数量。"),
                kind: ParamKind::Choice(&STOP_BITS, "1"),
            },
            ParamDef {
                name: "format",
                label: LocalizedText::new("Format", "格式"),
                description: LocalizedText::new(
                    "Payload encoding: json or key=value text.",
                    "有效载荷编码：JSON 或键值文本。",
                ),
                kind: ParamKind::Choice(&FORMATS, "kv"),
            },
            ParamDef {
                name: "delimiter",
                label: LocalizedText::new("Delimiter", "分隔符"),
                description: LocalizedText::new(
                    "Line terminator appended to each message.",
                    "附加到每条消息末尾的行终止符。",
                ),
                kind: ParamKind::Choice(&DELIMITERS, "crlf"),
            },
            ParamDef {
                name: "wait_reply",
                label: LocalizedText::new("Wait reply", "等待回复"),
                description: LocalizedText::new(
                    "Read a reply line after sending.",
                    "发送后读取一行回复。",
                ),
                kind: ParamKind::Bool(false),
            },
            ParamDef {
                name: "timeout_ms",
                label: LocalizedText::new("Timeout (ms)", "超时（毫秒）"),
                description: LocalizedText::new(
                    "Read/write timeout in milliseconds.",
                    "读写超时，单位为毫秒。",
                ),
                kind: ParamKind::Int {
                    min: 10,
                    max: 60_000,
                    default: 1000,
                },
            },
        ],
        behavior: Behavior::Stateful(open_serial),
    },
];

struct TcpState(TcpClient);

impl StatefulOp for TcpState {
    fn run(&mut self, params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
        let payload = format_payload(inputs[0], params.text("format"))?;
        let outcome = self.0.send(&payload).map_err(|e| e.to_string())?;
        let cfg = self.0.config();
        let mut out = Metrics::new();
        out.insert("host", MetricValue::Text(cfg.host.clone()));
        out.insert("port", MetricValue::Int(cfg.port as i64));
        out.insert("sent_bytes", MetricValue::Int(outcome.sent_bytes as i64));
        if let Some(reply) = outcome.reply {
            out.insert("reply_bytes", MetricValue::Int(reply.len() as i64));
            out.insert("reply", MetricValue::Text(reply));
        }
        Ok(vec![Payload::Metrics(Arc::new(out))])
    }
}

fn open_tcp(params: &Params) -> Result<Box<dyn StatefulOp>, String> {
    let cfg = TcpConfig {
        host: params.text("host").trim().to_owned(),
        port: params.int("port") as u16,
        delimiter: parse_delimiter(params.text("delimiter")),
        timeout: Duration::from_millis(params.int("timeout_ms") as u64),
        wait_reply: params.bool("wait_reply"),
    };
    Ok(Box::new(TcpState(TcpClient::new(cfg))))
}

struct UdpSendState {
    sender: UdpSender,
    host: String,
    port: u16,
}

impl StatefulOp for UdpSendState {
    fn run(&mut self, params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
        let payload = format_payload(inputs[0], params.text("format"))?;
        let sent = self.sender.send(&payload).map_err(|e| e.to_string())?;
        let mut out = Metrics::new();
        out.insert("host", MetricValue::Text(self.host.clone()));
        out.insert("port", MetricValue::Int(self.port as i64));
        out.insert("sent_bytes", MetricValue::Int(sent as i64));
        Ok(vec![Payload::Metrics(Arc::new(out))])
    }
}

fn open_udp_send(params: &Params) -> Result<Box<dyn StatefulOp>, String> {
    let host = params.text("host").trim().to_owned();
    let port = params.int("port") as u16;
    let sender = UdpSender::open(
        &host,
        port,
        parse_delimiter(params.text("delimiter")),
        Duration::from_millis(params.int("timeout_ms") as u64),
    )
    .map_err(|e| e.to_string())?;
    Ok(Box::new(UdpSendState { sender, host, port }))
}

struct UdpReceiveState(UdpReceiver);

impl StatefulOp for UdpReceiveState {
    fn run(&mut self, _: &Params, _: &[&Payload]) -> Result<Vec<Payload>, String> {
        let msg = self.0.receive().map_err(|e| e.to_string())?;
        let mut out = Metrics::new();
        out.insert("bytes", MetricValue::Int(msg.bytes as i64));
        out.insert("peer", MetricValue::Text(msg.peer));
        out.insert("message", MetricValue::Text(msg.message));
        Ok(vec![Payload::Metrics(Arc::new(out))])
    }
}

fn open_udp_receive(params: &Params) -> Result<Box<dyn StatefulOp>, String> {
    let receiver = UdpReceiver::bind(
        params.text("bind_host"),
        params.int("port") as u16,
        Duration::from_millis(params.int("timeout_ms") as u64),
    )
    .map_err(|e| e.to_string())?;
    Ok(Box::new(UdpReceiveState(receiver)))
}

struct HttpPostState {
    client: HttpClient,
    headers: Vec<(String, String)>,
}

impl StatefulOp for HttpPostState {
    fn run(&mut self, params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
        let body = format_payload(inputs[0], "json")?;
        let hdr_refs: Vec<(&str, &str)> = self
            .headers
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        let res = self
            .client
            .post_json(
                params.text("url"),
                &body,
                &hdr_refs,
                params.bool("fail_on_error"),
            )
            .map_err(|e| e.to_string())?;
        let mut out = Metrics::new();
        out.insert("status", MetricValue::Int(res.status as i64));
        out.insert("ok", MetricValue::Bool(res.ok));
        out.insert("body", MetricValue::Text(res.body));
        Ok(vec![Payload::Metrics(Arc::new(out))])
    }
}

fn open_http_post(params: &Params) -> Result<Box<dyn StatefulOp>, String> {
    let client = HttpClient::new(Duration::from_millis(params.int("timeout_ms") as u64));
    let headers = parse_headers(params.text("headers"));
    Ok(Box::new(HttpPostState { client, headers }))
}

struct HttpGetState {
    client: HttpClient,
    headers: Vec<(String, String)>,
}

impl StatefulOp for HttpGetState {
    fn run(&mut self, params: &Params, _: &[&Payload]) -> Result<Vec<Payload>, String> {
        let hdr_refs: Vec<(&str, &str)> = self
            .headers
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        let res = self
            .client
            .get(params.text("url"), &hdr_refs, params.bool("fail_on_error"))
            .map_err(|e| e.to_string())?;
        let mut out = Metrics::new();
        out.insert("status", MetricValue::Int(res.status as i64));
        out.insert("ok", MetricValue::Bool(res.ok));
        out.insert("body", MetricValue::Text(res.body));
        Ok(vec![Payload::Metrics(Arc::new(out))])
    }
}

fn open_http_get(params: &Params) -> Result<Box<dyn StatefulOp>, String> {
    let client = HttpClient::new(Duration::from_millis(params.int("timeout_ms") as u64));
    let headers = parse_headers(params.text("headers"));
    Ok(Box::new(HttpGetState { client, headers }))
}

struct SerialState {
    client: SerialClient,
    port_name: String,
}

impl StatefulOp for SerialState {
    fn run(&mut self, params: &Params, inputs: &[&Payload]) -> Result<Vec<Payload>, String> {
        let payload = format_payload(inputs[0], params.text("format"))?;
        let outcome = self.client.send(&payload).map_err(|e| e.to_string())?;
        let mut out = Metrics::new();
        out.insert("port", MetricValue::Text(self.port_name.clone()));
        out.insert("sent_bytes", MetricValue::Int(outcome.sent_bytes as i64));
        if let Some(reply) = outcome.reply {
            out.insert("reply_bytes", MetricValue::Int(reply.len() as i64));
            out.insert("reply", MetricValue::Text(reply));
        }
        Ok(vec![Payload::Metrics(Arc::new(out))])
    }
}

fn open_serial(params: &Params) -> Result<Box<dyn StatefulOp>, String> {
    let port_name = params.text("port").trim().to_owned();
    let cfg = SerialConfig {
        port: port_name.clone(),
        baud_rate: params.int("baud_rate") as u32,
        data_bits: match params.text("data_bits") {
            "7" => CharSize::Bits7,
            _ => CharSize::Bits8,
        },
        parity: match params.text("parity") {
            "even" => Parity::Even,
            "odd" => Parity::Odd,
            _ => Parity::None,
        },
        stop_bits: match params.text("stop_bits") {
            "2" => StopBits::Two,
            _ => StopBits::One,
        },
        delimiter: parse_delimiter(params.text("delimiter")),
        timeout: Duration::from_millis(params.int("timeout_ms") as u64),
        wait_reply: params.bool("wait_reply"),
    };
    let client = SerialClient::open(cfg).map_err(|e| e.to_string())?;
    Ok(Box::new(SerialState { client, port_name }))
}

fn parse_delimiter(name: &str) -> Delimiter {
    match name {
        "crlf" => Delimiter::CrLf,
        "lf" => Delimiter::Lf,
        _ => Delimiter::None,
    }
}

fn parse_headers(raw: &str) -> Vec<(String, String)> {
    raw.split(';')
        .filter_map(|part| {
            let (k, v) = part.split_once(':')?;
            let k = k.trim();
            let v = v.trim();
            if k.is_empty() {
                None
            } else {
                Some((k.to_owned(), v.to_owned()))
            }
        })
        .collect()
}

fn format_payload(payload: &Payload, format: &str) -> Result<String, String> {
    match (payload, format) {
        (Payload::Metrics(metrics), "kv") => Ok(metrics
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect::<Vec<_>>()
            .join(",")),
        (Payload::Metrics(metrics), _) => {
            serde_json::to_string(metrics.as_ref()).map_err(|e| e.to_string())
        }
        (Payload::Table(table), _) => serde_json::to_string(&json!({
            "columns": table.columns(),
            "rows": table.rows(),
        }))
        .map_err(|e| e.to_string()),
        (other, _) => serde_json::to_string(&json!({
            "type": other.kind().name(),
            "summary": other.summary(),
        }))
        .map_err(|e| e.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::thread;

    use crate::{Executor, MetricValue, NodeStatus, ParamValue, Workflow};

    #[test]
    fn tcp_client_reuses_persistent_connection_across_runs() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            for expected in ["ACK_1", "ACK_2"] {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                assert!(line.contains("width"));
                stream
                    .write_all(format!("{expected}\r\n").as_bytes())
                    .unwrap();
            }
        });

        let mut wf = Workflow::new();
        let src = wf.add_node("source.random", [0.0, 0.0]).unwrap();
        let stats = wf.add_node("stats.image", [200.0, 0.0]).unwrap();
        let tcp = wf.add_node("comm.tcp", [400.0, 0.0]).unwrap();
        wf.set_param(src, "width", ParamValue::Int(8)).unwrap();
        wf.set_param(src, "height", ParamValue::Int(8)).unwrap();
        wf.set_param(tcp, "port", ParamValue::Int(port as i64))
            .unwrap();
        wf.set_param(tcp, "wait_reply", ParamValue::Bool(true))
            .unwrap();
        wf.connect(src, stats, 0).unwrap();
        wf.connect(stats, tcp, 0).unwrap();

        let mut exec = Executor::new();
        let r1 = exec.run(&wf);
        let r2 = exec.run(&wf);
        server.join().unwrap();

        assert_eq!(r1.nodes[&tcp].status, NodeStatus::Done);
        assert_eq!(
            r1.nodes[&tcp]
                .output(0)
                .unwrap()
                .as_metrics()
                .unwrap()
                .get("reply"),
            Some(&MetricValue::Text("ACK_1".into()))
        );
        assert_eq!(r2.nodes[&tcp].status, NodeStatus::Done);
        assert_eq!(
            r2.nodes[&tcp]
                .output(0)
                .unwrap()
                .as_metrics()
                .unwrap()
                .get("reply"),
            Some(&MetricValue::Text("ACK_2".into()))
        );
    }

    #[test]
    fn http_post_delivers_json_to_local_server() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut request_line = String::new();
            reader.read_line(&mut request_line).unwrap();
            assert!(request_line.starts_with("POST /inspect "));
            let mut content_len = 0usize;
            loop {
                let mut header = String::new();
                reader.read_line(&mut header).unwrap();
                if header == "\r\n" || header.is_empty() {
                    break;
                }
                if let Some((k, v)) = header.split_once(':')
                    && k.eq_ignore_ascii_case("content-length")
                {
                    content_len = v.trim().parse().unwrap_or(0);
                }
            }
            let mut body = vec![0u8; content_len];
            std::io::Read::read_exact(&mut reader, &mut body).unwrap();
            stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Length: 11\r\nConnection: close\r\n\r\n{\"ok\":true}"
                )
                .unwrap();
        });

        let mut wf = Workflow::new();
        let src = wf.add_node("source.random", [0.0, 0.0]).unwrap();
        let stats = wf.add_node("stats.image", [200.0, 0.0]).unwrap();
        let http = wf.add_node("comm.http_post", [400.0, 0.0]).unwrap();
        wf.set_param(src, "width", ParamValue::Int(8)).unwrap();
        wf.set_param(src, "height", ParamValue::Int(8)).unwrap();
        wf.set_param(
            http,
            "url",
            ParamValue::Text(format!("http://127.0.0.1:{port}/inspect")),
        )
        .unwrap();
        wf.connect(src, stats, 0).unwrap();
        wf.connect(stats, http, 0).unwrap();

        let report = Executor::new().run(&wf);
        server.join().unwrap();
        assert_eq!(report.nodes[&http].status, NodeStatus::Done);
        let res = report.nodes[&http].output(0).unwrap().as_metrics().unwrap();
        assert_eq!(res.get("status"), Some(&MetricValue::Int(200)));
        assert_eq!(res.get("ok"), Some(&MetricValue::Bool(true)));
    }
}
