//! Minimal RFC 6455 WebSocket client over `rustls` (or loopback TCP in tests) used solely to send the one-line
//! bootstrap launch command to a Colab Jupyter Terminal (`/terminals/websocket/{name}`).

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{IpAddr, TcpStream};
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
const WS_GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

/// Opens a Jupyter Terminal WebSocket at `{base_url}/terminals/websocket/{terminal_name}` authenticated with
/// `X-Colab-Runtime-Proxy-Token`, verifies the RFC 6455 upgrade handshake (including `Sec-WebSocket-Accept`),
/// sends `["stdin", command]`, and cleanly closes the socket.
pub(crate) fn send_terminal_command(
    base_url: &str,
    terminal_name: &str,
    proxy_token: &str,
    command: &str,
    allow_insecure_loopback: bool,
) -> Result<()> {
    if proxy_token.is_empty() || !proxy_token.bytes().all(|b| (0x21..=0x7e).contains(&b)) {
        return Err(Error::new(ErrorKind::Unavailable, "Colab returned a malformed runtime proxy token"));
    }
    let parsed = parse_ws_target(base_url, terminal_name, allow_insecure_loopback)?;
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

fn parse_ws_target(base_url: &str, terminal_name: &str, allow_insecure_loopback: bool) -> Result<WsTarget> {
    if folo_client::check_base_url(base_url).is_err() {
        return Err(Error::new(ErrorKind::Unavailable, "Colab returned an invalid runtime proxy URL"));
    }
    let uri: http::Uri = base_url
        .parse()
        .map_err(|_| Error::new(ErrorKind::Unavailable, "Colab returned an invalid runtime proxy URL"))?;
    let host = uri
        .host()
        .filter(|h| !h.is_empty())
        .ok_or_else(|| Error::new(ErrorKind::Unavailable, "Colab runtime proxy URL has no host"))?
        .trim_matches(['[', ']'])
        .to_string();
    let tls = match uri.scheme_str() {
        Some(s) if s.eq_ignore_ascii_case("https") => true,
        Some(s) if s.eq_ignore_ascii_case("http") && allow_insecure_loopback && is_loopback(&host) => false,
        _ => {
            return Err(Error::new(ErrorKind::Unavailable, "Colab runtime proxy URL must use https://"));
        }
    };
    let default_port = if tls { 443 } else { 80 };
    let port = uri.port_u16().unwrap_or(default_port);
    let host_for_hdr = if host.contains(':') { format!("[{host}]") } else { host.clone() };
    let host_header = if port == default_port { host_for_hdr } else { format!("{host_for_hdr}:{port}") };
    let prefix = uri.path().trim_end_matches('/');
    let encoded_term = folo_client::encode(terminal_name);
    let path = format!("{prefix}/terminals/websocket/{encoded_term}");
    Ok(WsTarget { tls, host, port, host_header, path })
}

pub(crate) fn is_loopback(host: &str) -> bool {
    host.eq_ignore_ascii_case("localhost") || host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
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

fn read_bounded_line<R: BufRead>(reader: &mut R, budget: &mut usize) -> std::io::Result<String> {
    let mut buf = Vec::new();
    let mut chunk = reader.take((*budget + 1) as u64);
    let n = chunk.read_until(b'\n', &mut buf)?;
    if n > *budget {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "WebSocket handshake exceeded size limit",
        ));
    }
    *budget -= n;
    Ok(String::from_utf8_lossy(&buf).into_owned())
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
    let expected_accept = websocket_accept(&ws_key);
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
    let mut budget = MAX_HANDSHAKE_BYTES;
    let status_line = read_bounded_line(&mut reader, &mut budget)
        .map_err(|e| ws_err(format!("reading WebSocket handshake: {e}"), proxy_token))?;
    if !status_line.ends_with('\n') {
        return Err(ws_err("Colab terminal WebSocket closed before handshake completed".into(), proxy_token));
    }
    let mut parts = status_line.split_whitespace();
    let version = parts.next().unwrap_or_default();
    let status_code = parts.next().and_then(|s| s.parse::<u16>().ok()).unwrap_or(0);
    if !version.starts_with("HTTP/1.") || status_code != 101 {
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

    let (mut has_upgrade, mut has_connection, mut accept_ok, mut terminated) = (false, false, false, false);
    loop {
        let hdr = read_bounded_line(&mut reader, &mut budget)
            .map_err(|e| ws_err(format!("reading WebSocket headers: {e}"), proxy_token))?;
        if hdr.is_empty() {
            break;
        }
        if hdr == "\r\n" || hdr == "\n" {
            terminated = true;
            break;
        }
        if !hdr.ends_with('\n') {
            break;
        }
        if let Some((name, val)) = hdr.trim_end_matches(['\r', '\n']).split_once(':') {
            let name = name.trim();
            let val = val.trim();
            if name.eq_ignore_ascii_case("upgrade") && val.eq_ignore_ascii_case("websocket") {
                has_upgrade = true;
            } else if name.eq_ignore_ascii_case("connection")
                && val.split(',').any(|t| t.trim().eq_ignore_ascii_case("upgrade"))
            {
                has_connection = true;
            } else if name.eq_ignore_ascii_case("sec-websocket-accept") && val == expected_accept {
                accept_ok = true;
            }
        }
    }
    if !terminated || !has_upgrade || !has_connection || !accept_ok {
        return Err(ws_err(
            "Colab terminal WebSocket returned an invalid RFC 6455 upgrade response".into(),
            proxy_token,
        ));
    }

    let payload = serde_json::to_string(&["stdin", command]).expect("terminal payload serializes");
    let frame = encode_client_frame(0x81, payload.as_bytes())?;
    let close = encode_client_frame(0x88, &[])?;
    let inner = reader.into_inner();
    inner
        .write_all(&frame)
        .and_then(|()| inner.flush())
        .map_err(|e| ws_err(format!("sending bootstrap command to Colab terminal: {e}"), proxy_token))?;
    std::thread::sleep(Duration::from_millis(150));
    let _ = inner.write_all(&close).and_then(|()| inner.flush());
    Ok(())
}

/// Computes RFC 6455 `Sec-WebSocket-Accept = Base64(SHA-1(key || GUID))`.
pub(crate) fn websocket_accept(ws_key: &str) -> String {
    let mut input = Vec::with_capacity(ws_key.len() + WS_GUID.len());
    input.extend_from_slice(ws_key.as_bytes());
    input.extend_from_slice(WS_GUID.as_bytes());
    STANDARD.encode(sha1(&input))
}

/// FIPS 180-4 SHA-1 (used strictly for the RFC 6455 WebSocket handshake nonce).
fn sha1(data: &[u8]) -> [u8; 20] {
    let mut h: [u32; 5] = [0x6745_2301, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476, 0xc3d2_e1f0];
    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 80];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(chunk[i * 4..i * 4 + 4].try_into().unwrap());
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let [mut a, mut b, mut c, mut d, mut e] = h;
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5a82_7999),
                20..=39 => (b ^ c ^ d, 0x6ed9_eba1),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8f1b_bcdc),
                _ => (b ^ c ^ d, 0xca62_c1d6),
            };
            let temp = a.rotate_left(5).wrapping_add(f).wrapping_add(e).wrapping_add(k).wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
    }
    let mut out = [0u8; 20];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc_6455_accept_vector_matches_spec() {
        // RFC 6455 Section 1.3 example vector.
        assert_eq!(websocket_accept("dGhlIHNhbXBsZSBub25jZQ=="), "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=");
    }

    #[test]
    fn rejects_plain_http_in_production_and_non_loopback() {
        assert!(parse_ws_target("http://127.0.0.1:8080", "1", false).is_err());
        assert!(parse_ws_target("http://evil.example:8080", "1", true).is_err());
        assert!(parse_ws_target("http://127.0.0.1:8080", "1", true).is_ok());
        assert!(parse_ws_target("https://rt.prod.colab.dev", "1", false).is_ok());
    }
}
