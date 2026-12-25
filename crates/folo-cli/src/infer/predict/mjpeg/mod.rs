//! Pure-Rust HTTP/HTTPS `multipart/x-mixed-replace` MJPEG (and single-image snapshot) stream reader.

mod parser;
#[cfg(test)]
mod tests;

use std::io::{ErrorKind, Read};
use std::time::{Duration, Instant};

use ureq::ResponseExt;

use crate::bench::rt_err;
use crate::output::CliError;

use super::stream::{FrameSource, RawFrame, RawFrameData};
use parser::MjpegParser;

/// Default connect and per-read timeout for live HTTP/MJPEG streams (15 seconds).
pub(super) const DEFAULT_STREAM_TIMEOUT_MS: u64 = 15_000;
/// Optional environment variable overriding the HTTP/MJPEG connect & read timeout in milliseconds.
pub(super) const STREAM_TIMEOUT_ENV: &str = "FOLO_STREAM_TIMEOUT_MS";
/// Default maximum size of a single MJPEG frame payload (32 MiB).
pub(super) const DEFAULT_MAX_FRAME_BYTES: usize = 32 * 1024 * 1024;
/// Optional environment variable overriding the maximum MJPEG frame payload size in bytes.
pub(super) const MAX_FRAME_BYTES_ENV: &str = "FOLO_MJPEG_MAX_FRAME_BYTES";

const MAX_BOUNDARY_LEN: usize = 256;
pub(super) const READ_CHUNK_BYTES: usize = 16 * 1024;

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn percent_decode_key(key: &str) -> String {
    let bytes = key.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        out.push(if bytes[i] == b'+' { b' ' } else { bytes[i] });
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn is_sensitive_query_key(key: &str) -> bool {
    let decoded = percent_decode_key(key);
    let lower = decoded.trim().to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "password"
            | "passwd"
            | "pwd"
            | "pass"
            | "token"
            | "access_token"
            | "auth"
            | "auth_token"
            | "authorization"
            | "api_key"
            | "apikey"
            | "key"
            | "secret"
            | "sig"
            | "signature"
            | "credential"
            | "credentials"
    )
}

/// Redacts embedded credentials (`user:pass@`) and sensitive query tokens in a URL before printing or recording it.
pub(super) fn redact_url(url: &str) -> String {
    let (without_frag, frag) = match url.find('#') {
        Some(i) => (&url[..i], &url[i..]),
        None => (url, ""),
    };
    let mut out = if let Some(scheme_end) = without_frag.find("://") {
        let auth_start = scheme_end + 3;
        let rest = &without_frag[auth_start..];
        let auth_end = rest.find(['/', '?']).unwrap_or(rest.len());
        let authority = &rest[..auth_end];
        if let Some(at) = authority.rfind('@') {
            format!("{}***@{}", &without_frag[..auth_start], &rest[at + 1..])
        } else {
            without_frag.to_string()
        }
    } else {
        without_frag.to_string()
    };
    if let Some(q) = out.find('?') {
        let base = &out[..q];
        let query = &out[q + 1..];
        let mut redacted_any = false;
        let mut pairs = Vec::new();
        for pair in query.split('&') {
            if let Some((k, v)) = pair.split_once('=')
                && is_sensitive_query_key(k)
                && !v.is_empty()
            {
                pairs.push(format!("{k}=***"));
                redacted_any = true;
            } else {
                pairs.push(pair.to_string());
            }
        }
        if redacted_any {
            out = format!("{base}?{}", pairs.join("&"));
        }
    }
    if !frag.is_empty() {
        out.push_str(frag);
    }
    out
}

/// Extracts non-empty credential / sensitive query values (both raw and percent-decoded) from a URL,
/// deduplicated and sorted longest-first for secondary stderr scrubbing.
pub(super) fn extract_url_secrets(url: &str) -> Vec<String> {
    let without_frag = url.split('#').next().unwrap_or(url);
    let mut secrets = Vec::new();
    let mut push_both = |raw: &str| {
        if !raw.is_empty() {
            secrets.push(raw.to_string());
            let decoded = percent_decode_key(raw);
            if !decoded.is_empty() && decoded != raw {
                secrets.push(decoded);
            }
        }
    };
    if let Some(scheme_end) = without_frag.find("://") {
        let rest = &without_frag[scheme_end + 3..];
        let auth_end = rest.find(['/', '?']).unwrap_or(rest.len());
        let authority = &rest[..auth_end];
        if let Some(at) = authority.rfind('@') {
            let userinfo = &authority[..at];
            if let Some((_, pass)) = userinfo.split_once(':') {
                push_both(pass);
            } else {
                push_both(userinfo);
            }
        }
    }
    if let Some((_, query)) = without_frag.split_once('?') {
        for pair in query.split('&') {
            if let Some((k, v)) = pair.split_once('=')
                && is_sensitive_query_key(k)
            {
                push_both(v);
            }
        }
    }
    secrets.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    secrets.dedup();
    secrets
}

fn redact_token(tok: &str) -> String {
    let trimmed = tok
        .trim_matches(|c: char| matches!(c, '"' | '\'' | '(' | ')' | '[' | ']' | '<' | '>' | ',' | ';'))
        .trim_end_matches(':');
    if trimmed.contains("://") {
        let red = redact_url(trimmed);
        return tok.replace(trimmed, &red);
    }
    if let Some(rest) = trimmed.strip_prefix("//") {
        let red = redact_url(&format!("http://{rest}"));
        let red = red.strip_prefix("http:").unwrap_or(&red);
        return tok.replace(trimmed, red);
    }
    if let Some((k, v)) = trimmed.split_once('=')
        && is_sensitive_query_key(k)
        && !v.is_empty()
    {
        return tok.replace(trimmed, &format!("{k}=***"));
    }
    tok.to_string()
}

pub(super) fn redact_urls_in_text(text: &str) -> String {
    if !text.contains("://") && !text.contains('@') && !text.contains('?') && !text.contains('=') {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut start = None;
    for (idx, ch) in text.char_indices() {
        if ch.is_ascii_whitespace() {
            if let Some(s) = start.take() {
                out.push_str(&redact_token(&text[s..idx]));
            }
            out.push(ch);
        } else if start.is_none() {
            start = Some(idx);
        }
    }
    if let Some(s) = start {
        out.push_str(&redact_token(&text[s..]));
    }
    out
}

fn sanitize_connect_error(err: &ureq::Error, raw_url: &str, safe_url: &str) -> String {
    match err {
        ureq::Error::BadUri(_) => "invalid stream URL".into(),
        ureq::Error::Timeout(_) => "connection timed out".into(),
        _ => {
            let raw = err.to_string();
            if raw.to_ascii_lowercase().contains("location header") {
                return "malformed redirect location".into();
            }
            redact_urls_in_text(&raw.replace(raw_url, safe_url))
        }
    }
}

pub(super) fn is_timeout_io(err: &std::io::Error) -> bool {
    matches!(err.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock)
        || err
            .get_ref()
            .and_then(|inner| inner.downcast_ref::<ureq::Error>())
            .is_some_and(|u| matches!(u, ureq::Error::Timeout(_)))
}

pub(super) fn is_truncated_jpeg(bytes: &[u8]) -> bool {
    bytes.starts_with(&[0xFF, 0xD8]) && (bytes.len() < 4 || folo_data::jpeg_truncated(bytes))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum HttpStreamKind {
    Multipart { boundary: String },
    SingleImage,
    Video,
}

const HTTP_VIDEO_EXTENSIONS: &[&str] = &["mp4", "mkv", "mov", "webm", "avi", "m4v", "m3u8", "mpd", "ts"];

fn url_has_video_ext(url: &str) -> bool {
    let without_frag = url.split(['?', '#']).next().unwrap_or("");
    let path_part = match without_frag.find("://") {
        Some(idx) => {
            let rest = &without_frag[idx + 3..];
            match rest.find('/') {
                Some(slash) => &rest[slash + 1..],
                None => return false,
            }
        }
        None => without_frag,
    };
    let last_seg = path_part.rsplit('/').next().unwrap_or("");
    let Some((_, ext)) = last_seg.rsplit_once('.') else { return false };
    HTTP_VIDEO_EXTENSIONS.iter().any(|&v| ext.eq_ignore_ascii_case(v))
}

fn url_has_userinfo(url: &str) -> bool {
    let without_frag = url.split(['?', '#']).next().unwrap_or(url);
    let Some(scheme_end) = without_frag.find("://") else { return false };
    let rest = &without_frag[scheme_end + 3..];
    let auth_end = rest.find('/').unwrap_or(rest.len());
    rest[..auth_end].contains('@')
}

fn split_ct_params(raw: &str) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut escaped = false;
    for ch in raw.chars() {
        if escaped {
            cur.push(ch);
            escaped = false;
            continue;
        }
        if in_quotes {
            match ch {
                '\\' => escaped = true,
                '"' => {
                    in_quotes = false;
                    cur.push(ch);
                }
                _ => cur.push(ch),
            }
        } else {
            match ch {
                '"' => {
                    in_quotes = true;
                    cur.push(ch);
                }
                ';' => out.push(std::mem::take(&mut cur)),
                _ => cur.push(ch),
            }
        }
    }
    if in_quotes {
        return Err("unterminated quoted parameter in Content-Type header".into());
    }
    out.push(cur);
    Ok(out)
}

/// Parses an HTTP `Content-Type` header for MJPEG multipart streams or single-image HTTP snapshots.
pub(super) fn parse_content_type(raw: &str) -> Result<HttpStreamKind, String> {
    let parts = split_ct_params(raw)?;
    let media = parts.first().map_or("", String::as_str).trim().to_ascii_lowercase();
    if media == "multipart/x-mixed-replace" {
        for param in &parts[1..] {
            let Some((k, v)) = param.split_once('=') else { continue };
            if k.trim().eq_ignore_ascii_case("boundary") {
                let raw_v = v.trim();
                let b = if raw_v.len() >= 2 && raw_v.starts_with('"') && raw_v.ends_with('"') {
                    &raw_v[1..raw_v.len() - 1]
                } else {
                    raw_v
                };
                if b.is_empty() || b.len() > MAX_BOUNDARY_LEN || b.contains(['\r', '\n']) {
                    return Err("invalid multipart boundary in Content-Type header".into());
                }
                return Ok(HttpStreamKind::Multipart { boundary: b.to_string() });
            }
        }
        return Err("missing `boundary` parameter in `multipart/x-mixed-replace` Content-Type".into());
    }
    if let Some(subtype) = media.strip_prefix("image/")
        && !subtype.is_empty()
    {
        return Ok(HttpStreamKind::SingleImage);
    }
    if (media.strip_prefix("video/").is_some_and(|s| !s.is_empty()))
        || matches!(
            media.as_str(),
            "application/vnd.apple.mpegurl" | "application/x-mpegurl" | "application/dash+xml"
        )
    {
        return Ok(HttpStreamKind::Video);
    }
    if media.is_empty() {
        Err("missing Content-Type header (expected `multipart/x-mixed-replace`, `image/*`, or `video/*`)"
            .into())
    } else {
        Err(format!(
            "unsupported Content-Type `{media}` (expected `multipart/x-mixed-replace`, `image/*`, or `video/*`)"
        ))
    }
}

fn stream_timeout() -> Duration {
    let ms = std::env::var(STREAM_TIMEOUT_ENV)
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_STREAM_TIMEOUT_MS);
    Duration::from_millis(ms)
}

fn max_frame_bytes() -> usize {
    std::env::var(MAX_FRAME_BYTES_ENV)
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_MAX_FRAME_BYTES)
}

enum MjpegInner {
    Multipart(MjpegParser<Box<dyn Read + Send>>),
    SingleImage { reader: Option<Box<dyn Read + Send>>, max_frame_bytes: usize },
}

/// Live HTTP/HTTPS MJPEG (or single-image snapshot) stream source backed by `ureq` + [`MjpegParser`].
pub(super) struct MjpegSource {
    safe_url: String,
    inner: MjpegInner,
    source_frame: usize,
    started: Instant,
}

/// Result of probing an HTTP/HTTPS stream URL: handled directly in pure Rust or handed off to `ffmpeg`.
pub(super) enum HttpConnect {
    Mjpeg(Box<MjpegSource>),
    Video,
}

impl MjpegSource {
    #[cfg(test)]
    pub(super) fn connect(url: &str) -> Result<Self, CliError> {
        match Self::connect_http(url)? {
            HttpConnect::Mjpeg(src) => Ok(*src),
            HttpConnect::Video => Err(rt_err(
                "stream_error",
                format!("stream {} serves video content requiring ffmpeg", redact_url(url)),
            )),
        }
    }

    pub(super) fn connect_http(url: &str) -> Result<HttpConnect, CliError> {
        let safe_url = redact_url(url);
        let timeout = stream_timeout();
        let max_bytes = max_frame_bytes();
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .user_agent(format!("folo/{}", env!("CARGO_PKG_VERSION")))
            .timeout_resolve(Some(timeout))
            .timeout_connect(Some(timeout))
            .timeout_send_request(Some(timeout))
            .timeout_per_write(Some(timeout))
            .timeout_recv_response(Some(timeout))
            .timeout_per_read(Some(timeout))
            .build()
            .into();
        let res = agent.get(url).call().map_err(|e| {
            let detail = sanitize_connect_error(&e, url, &safe_url);
            rt_err("stream_error", format!("could not connect to stream {safe_url}: {detail}"))
                .hint("check that the URL is reachable and serves an HTTP/HTTPS MJPEG or video stream")
        })?;
        let status = res.status().as_u16();
        let final_uri = res.get_uri().to_string();
        if !res.status().is_success() {
            // `ureq` 3 does not automatically turn URL `user:pass@` into HTTP Basic/Digest auth; when an
            // authenticated video-extension URL returns 401, hand it off to `ffmpeg` which supports both.
            if status == 401
                && url_has_userinfo(url)
                && (url_has_video_ext(url) || url_has_video_ext(&final_uri))
            {
                return Ok(HttpConnect::Video);
            }
            return Err(rt_err("stream_error", format!("stream {safe_url} returned HTTP {status}"))
                .hint("verify the stream endpoint URL and credentials"));
        }
        let ct = res.headers().get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("");
        let media_only = ct.split(';').next().unwrap_or("").trim();
        let kind = if media_only.eq_ignore_ascii_case("application/octet-stream")
            && (url_has_video_ext(url) || url_has_video_ext(&final_uri))
        {
            HttpStreamKind::Video
        } else {
            parse_content_type(ct).map_err(|msg| {
                rt_err("stream_error", format!("stream {safe_url}: {msg}"))
                    .hint("expected an HTTP/HTTPS `multipart/x-mixed-replace; boundary=...`, `image/*`, or `video/*` stream")
            })?
        };
        if matches!(kind, HttpStreamKind::Video) {
            return Ok(HttpConnect::Video);
        }
        if matches!(kind, HttpStreamKind::SingleImage)
            && let Some(raw_len) = res.headers().get("content-length").and_then(|v| v.to_str().ok())
        {
            let trimmed = raw_len.trim();
            let exceeds = match trimmed.parse::<usize>() {
                Ok(len) => len > max_bytes,
                Err(_) => true,
            };
            if !trimmed.is_empty() && trimmed.bytes().all(|b| b.is_ascii_digit()) && exceeds {
                return Err(rt_err(
                    "payload_too_large",
                    format!("HTTP image from {safe_url} exceeds the {max_bytes} byte limit"),
                ));
            }
        }
        let reader: Box<dyn Read + Send> = Box::new(res.into_body().into_reader());
        let inner = match kind {
            HttpStreamKind::Multipart { boundary } => {
                MjpegInner::Multipart(MjpegParser::new(reader, &boundary, max_bytes, safe_url.clone()))
            }
            HttpStreamKind::SingleImage => {
                MjpegInner::SingleImage { reader: Some(reader), max_frame_bytes: max_bytes }
            }
            HttpStreamKind::Video => unreachable!("handled above"),
        };
        Ok(HttpConnect::Mjpeg(Box::new(Self { safe_url, inner, source_frame: 0, started: Instant::now() })))
    }
}

impl FrameSource for MjpegSource {
    fn next_frame(&mut self, skip: bool) -> Result<Option<RawFrame>, CliError> {
        let bytes = match &mut self.inner {
            MjpegInner::Multipart(parser) => match parser.next_frame_bytes()? {
                Some(b) => b,
                None => return Ok(None),
            },
            MjpegInner::SingleImage { reader, max_frame_bytes } => {
                let Some(mut r) = reader.take() else {
                    return Ok(None);
                };
                let mut buf = Vec::new();
                let mut chunk = [0u8; READ_CHUNK_BYTES];
                loop {
                    match r.read(&mut chunk) {
                        Ok(0) => break,
                        Ok(n) => {
                            if buf.len() + n > *max_frame_bytes {
                                return Err(rt_err(
                                    "payload_too_large",
                                    format!(
                                        "HTTP image from {} exceeds the {max_frame_bytes} byte limit",
                                        self.safe_url
                                    ),
                                ));
                            }
                            buf.extend_from_slice(&chunk[..n]);
                        }
                        Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                        Err(e) => {
                            let msg = if is_timeout_io(&e) {
                                format!(
                                    "stream {} timed out while waiting for image data: {e}",
                                    self.safe_url
                                )
                            } else {
                                format!("stream {} read error: {e}", self.safe_url)
                            };
                            return Err(rt_err("stream_error", msg));
                        }
                    }
                }
                if buf.is_empty() {
                    return Ok(None);
                }
                buf
            }
        };
        let idx = self.source_frame;
        self.source_frame += 1;
        let timestamp_ms = self.started.elapsed().as_secs_f64() * 1e3;
        let data = if skip { RawFrameData::Skipped } else { RawFrameData::Encoded(bytes) };
        Ok(Some(RawFrame {
            data,
            source_frame: idx,
            timestamp_ms,
            source: self.safe_url.clone(),
            reset: false,
        }))
    }
}
