//! Minimal RFC 6455 WebSocket client over `rustls` (or plain TCP for loopback test fixtures) used solely to
//! send the one-line bootstrap launch command to a Colab Jupyter Terminal (`/terminals/websocket/{name}`).

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::time::Duration;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use rustls::pki_types::ServerName;
use rustls::{ClientConfig, ClientConnection, RootCertStore, StreamOwned};

use crate::{Error, ErrorKind, Result};

const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const IO_TIMEOUT: Duration = Duration::from_secs(15);
const MAX_HANDSHAKE_BYTES: usize = 16 * 1024;

/// Opens a Jupyter Terminal WebSocket at `{base_url}/terminals/websocket/{terminal_name}` authenticated with
/// `X-Colab-Runtime-Proxy-Token`, sends `["stdin", command]`, and cleanly closes the socket.
pub(crate) fn send_terminal_command(
    base_url: &str,
    terminal_name: &str,
    proxy_token: &str,
    command: &str,
) -> Result<()> {
    let parsed = parse_ws_target(base_url, terminal_name)?;
    let tcp = connect_tcp(&parsed.host, parsed.port, proxy_token)?;
    let _ = tcp.set_read_timeout(Some(IO_TIMEOUT));
    let _ = tcp.set_write_timeout(Some(IO_TIMEOUT));
    if parsed.tls {
        let mut roots = RootCertStore::empty();
        roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
        let cfg = Arc::new(
            ClientConfig::builder_with_provider(Arc::new(rustls::crypto::ring::default_provider()))
                .with_safe_default_protocol_versions()
                .map_err(|e| ws_err(format!("TLS config error: {e}"), proxy_token))?
                .with_root_certificates(roots)
                .with_no_client_auth(),
        );
        let server_name = ServerName::try_from(parsed.host.clone())
            .map_err(|_| ws_err(format!("invalid TLS host `{}`", parsed.host), proxy_token))?;
        let conn = ClientConnection::new(cfg, server_name)
            .map_err(|e| ws_err(format!("TLS init: {e}"), proxy_token))?;
        let mut stream = StreamOwned::new(conn, tcp);
        run_ws_session(&mut stream, &parsed, proxy_token, command)
    } else {
        let mut stream = tcp;
        run_ws_session(&mut stream, &parsed, proxy_token, command)
    }
}

struct WsTarget {
    tls: bool,
    host: String,
    port: u16,
    host_header: String,
    path: String,
}

fn parse_ws_target(base_url: &str, terminal_name: &str) -> Result<WsTarget> {
    let uri: http::Uri = base_url
        .parse()
        .map_err(|_| Error::new(ErrorKind::Unavailable, "Colab returned an invalid runtime proxy URL"))?;
    let tls = match uri.scheme_str() {
        Some(s) if s.eq_ignore_ascii_case("https") => true,
        Some(s) if s.eq_ignore_ascii_case("http") => false,
        _ => {
            return Err(Error::new(
                ErrorKind::Unavailable,
                "Colab runtime proxy URL must use https:// or http://",
            ));
        }
    };
    let host = uri
        .host()
        .filter(|h| !h.is_empty())
        .ok_or_else(|| Error::new(ErrorKind::Unavailable, "Colab runtime proxy URL has no host"))?
        .trim_matches(['[', ']'])
        .to_string();
    let default_port = if tls { 443 } else { 80 };
    let port = uri.port_u16().unwrap_or(default_port);
    let host_header = if port == default_port { host.clone() } else { format!("{host}:{port}") };
    let prefix = uri.path().trim_end_matches('/');
    let encoded_term = folo_client::encode(terminal_name);
    let path = format!("{prefix}/terminals/websocket/{encoded_term}");
    Ok(WsTarget { tls, host, port, host_header, path })
}

fn connect_tcp(host: &str, port: u16, proxy_token: &str) -> Result<TcpStream> {
    use std::net::ToSocketAddrs;
    let mut addrs = (host, port)
        .to_socket_addrs()
        .map_err(|e| ws_err(format!("resolving {host}:{port}: {e}"), proxy_token))?;
    let mut last_err = None;
    for addr in addrs.by_ref() {
        match TcpStream::connect_timeout(&addr, CONNECT_TIMEOUT) {
            Ok(s) => return Ok(s),
            Err(e) => last_err = Some(e),
        }
    }
    let detail = last_err.map_or_else(|| "no addresses resolved".into(), |e| e.to_string());
    Err(ws_err(format!("connecting to {host}:{port}: {detail}"), proxy_token))
}

fn run_ws_session<S: Read + Write>(
    stream: &mut S,
    target: &WsTarget,
    proxy_token: &str,
    command: &str,
) -> Result<()> {
    let mut key_bytes = [0u8; 16];
    getrandom::fill(&mut key_bytes)
        .map_err(|e| Error::new(ErrorKind::Unavailable, format!("generating WebSocket key: {e}")))?;
    let ws_key = STANDARD.encode(key_bytes);
    let handshake = format!(
        "GET {} HTTP/1.1\r\n\
         Host: {}\r\n\
         Upgrade: websocket\r\n\
         Connection: Upgrade\r\n\
         Sec-WebSocket-Key: {}\r\n\
         Sec-WebSocket-Version: 13\r\n\
         X-Colab-Runtime-Proxy-Token: {}\r\n\r\n",
        target.path, target.host_header, ws_key, proxy_token
    );
    stream
        .write_all(handshake.as_bytes())
        .and_then(|()| stream.flush())
        .map_err(|e| ws_err(format!("sending WebSocket handshake: {e}"), proxy_token))?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader
        .read_line(&mut status_line)
        .map_err(|e| ws_err(format!("reading WebSocket handshake: {e}"), proxy_token))?;
    let status_code = status_line.split_whitespace().nth(1).and_then(|s| s.parse::<u16>().ok()).unwrap_or(0);
    if status_code != 101 {
        let kind =
            if status_code == 401 || status_code == 403 { ErrorKind::Auth } else { ErrorKind::Unavailable };
        return Err(Error::new(
            kind,
            crate::scrub(
                &format!("Colab terminal WebSocket refused upgrade (HTTP {status_code})"),
                [proxy_token],
            ),
        ));
    }
    let mut read_bytes = status_line.len();
    loop {
        let mut hdr = String::new();
        let n = reader
            .read_line(&mut hdr)
            .map_err(|e| ws_err(format!("reading WebSocket headers: {e}"), proxy_token))?;
        read_bytes += n;
        if n == 0 || hdr == "\r\n" || hdr == "\n" {
            break;
        }
        if read_bytes > MAX_HANDSHAKE_BYTES {
            return Err(ws_err("WebSocket handshake headers exceeded limit".into(), proxy_token));
        }
    }

    let payload = serde_json::to_string(&["stdin", command]).expect("terminal payload serializes");
    let frame = encode_client_frame(0x81, payload.as_bytes())?;
    let close = encode_client_frame(0x88, &[])?;
    let inner = reader.into_inner();
    inner
        .write_all(&frame)
        .and_then(|()| inner.flush())
        .map_err(|e| ws_err(format!("sending bootstrap command to Colab terminal: {e}"), proxy_token))?;
    // Brief pause so Jupyter's terminado loop forwards stdin to the PTY before the close frame arrives.
    std::thread::sleep(Duration::from_millis(150));
    let _ = inner.write_all(&close).and_then(|()| inner.flush());
    Ok(())
}

/// Encodes one masked client-to-server RFC 6455 WebSocket frame.
pub(crate) fn encode_client_frame(first_byte: u8, payload: &[u8]) -> Result<Vec<u8>> {
    let mut mask = [0u8; 4];
    getrandom::fill(&mut mask)
        .map_err(|e| Error::new(ErrorKind::Unavailable, format!("generating WebSocket mask: {e}")))?;
    let mut out = Vec::with_capacity(14 + payload.len());
    out.push(first_byte);
    let len = payload.len();
    if len < 126 {
        out.push(0x80 | (len as u8));
    } else if len <= u16::MAX as usize {
        out.push(0x80 | 126);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        out.push(0x80 | 127);
        out.extend_from_slice(&(len as u64).to_be_bytes());
    }
    out.extend_from_slice(&mask);
    for (i, &b) in payload.iter().enumerate() {
        out.push(b ^ mask[i & 3]);
    }
    Ok(out)
}

fn ws_err(detail: String, proxy_token: &str) -> Error {
    Error::new(ErrorKind::Unavailable, crate::scrub(&detail, [proxy_token]))
}
