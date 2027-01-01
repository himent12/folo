//! Pure-Rust HTTP/HTTPS `multipart/x-mixed-replace` MJPEG (and single-image snapshot) stream reader, and the
//! bounded download of image URLs.

mod parser;
#[cfg(test)]
mod tests;

use std::io::{ErrorKind, Read};
use std::path::Path;
use std::time::Instant;

use ureq::ResponseExt;

use crate::bench::rt_err;
use crate::output::CliError;

use super::reader::Reading;
use super::stream::{FrameSource, RawFrame, RawFrameData, frame_byte_limit, stream_timeout};
use parser::MjpegParser;

/// Default maximum size of a single MJPEG frame payload (32 MiB).
pub(super) const DEFAULT_MAX_FRAME_BYTES: usize = 32 * 1024 * 1024;
/// Optional environment variable overriding the maximum MJPEG frame payload size in bytes.
pub(super) const MAX_FRAME_BYTES_ENV: &str = "FOLO_MJPEG_MAX_FRAME_BYTES";

const MAX_BOUNDARY_LEN: usize = 256;
pub(super) const READ_CHUNK_BYTES: usize = 16 * 1024;

const SENSITIVE_QUERY_KEYS: &[&str] = &[
    "password",
    "passwd",
    "pwd",
    "pass",
    "token",
    "access_token",
    "auth",
    "auth_token",
    "authorization",
    "api_key",
    "apikey",
    "key",
    "secret",
    "sig",
    "signature",
    "credential",
    "credentials",
];

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn percent_decode_key(key: &str) -> String {
    percent_decode(key, true)
}

fn percent_decode(text: &str, plus_is_space: bool) -> String {
    let bytes = text.as_bytes();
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
        out.push(if plus_is_space && bytes[i] == b'+' { b' ' } else { bytes[i] });
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Endings of longer names, such as `X-Amz-Signature` and `X-Goog-Credential` in signed cloud storage links.
const SENSITIVE_QUERY_KEY_ENDINGS: &[&str] =
    &["signature", "credential", "token", "secret", "password", "key"];

fn is_sensitive_query_key(key: &str) -> bool {
    let key = percent_decode_key(key).trim().to_ascii_lowercase();
    SENSITIVE_QUERY_KEYS.contains(&key.as_str())
        || SENSITIVE_QUERY_KEY_ENDINGS.iter().any(|ending| key.ends_with(ending))
}

/// Replaces the values of sensitive keys in `a=1&b=2`.
fn redact_pairs(query: &str) -> String {
    let redact = |pair: &str| match pair.split_once('=') {
        Some((k, v)) if is_sensitive_query_key(k) && !v.is_empty() => format!("{k}=***"),
        _ => pair.to_string(),
    };
    query.split('&').map(redact).collect::<Vec<_>>().join("&")
}

fn url_authority_at(without_frag: &str) -> Option<(usize, usize)> {
    let auth_start = without_frag.find("://")? + 3;
    let rest = &without_frag[auth_start..];
    let auth_end = rest.find(['/', '?']).unwrap_or(rest.len());
    let at = rest[..auth_end].rfind('@')?;
    Some((auth_start, auth_start + at))
}

/// Redacts embedded credentials (`user:pass@`) and sensitive query tokens in a URL before printing or recording it.
pub(super) fn redact_url(url: &str) -> String {
    let (without_frag, frag) = match url.find('#') {
        Some(i) => (&url[..i], &url[i..]),
        None => (url, ""),
    };
    let mut out = match url_authority_at(without_frag) {
        Some((s, at)) => format!("{}***@{}", &without_frag[..s], &without_frag[at + 1..]),
        None => without_frag.to_string(),
    };
    if let Some((base, query)) = out.split_once('?') {
        out = format!("{base}?{}", redact_pairs(query));
    }
    if let Some(frag) = frag.strip_prefix('#') {
        out.push('#');
        out.push_str(&redact_pairs(frag));
    }
    out
}

/// An image URL without its credentials, query values and fragment. Image links are often signed, and the names of
/// the parameters that sign them depend on the host.
pub(super) fn redact_image_url(url: &str) -> String {
    let without_frag = url.split('#').next().unwrap_or(url);
    let Some((base, query)) = without_frag.split_once('?') else { return redact_url(without_frag) };
    let redact = |pair: &str| match pair.split_once('=') {
        Some((key, _)) => format!("{key}=***"),
        None if pair.is_empty() => String::new(),
        None => "***".to_string(),
    };
    format!("{}?{}", redact_url(base), query.split('&').map(redact).collect::<Vec<_>>().join("&"))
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
    if let Some((s, at)) = url_authority_at(without_frag) {
        let userinfo = &without_frag[s..at];
        push_both(userinfo.split_once(':').map_or(userinfo, |(_, pass)| pass));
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
        ureq::Error::BadUri(_) => "invalid URL".into(),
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
            .and_then(|i| i.downcast_ref::<ureq::Error>())
            .is_some_and(|u| matches!(u, ureq::Error::Timeout(_)))
}

/// Describe an MJPEG read failure or timeout using the redacted URL and the part being read.
pub(super) fn read_io_err(prefix: &str, safe_url: &str, noun: &str, e: std::io::Error) -> CliError {
    let detail = redact_urls_in_text(&e.to_string());
    rt_err(
        "stream_error",
        if is_timeout_io(&e) {
            format!("{prefix} {safe_url} timed out while waiting for {noun} data: {detail}")
        } else {
            format!("{prefix} {safe_url} read error: {detail}")
        },
    )
}

pub(super) fn is_truncated_jpeg(bytes: &[u8]) -> bool {
    bytes.starts_with(&[0xFF, 0xD8]) && (bytes.len() < 4 || folo_data::jpeg_truncated(bytes))
}

fn url_has_userinfo(url: &str) -> bool {
    url_authority_at(url.split(['?', '#']).next().unwrap_or(url)).is_some()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum HttpStreamKind {
    Multipart { boundary: String },
    SingleImage,
    Video,
}

const HTTP_VIDEO_EXTENSIONS: &[&str] = &["mp4", "mkv", "mov", "webm", "avi", "m4v", "m3u8", "mpd", "ts"];

/// The last segment of a URL's path, still percent-encoded. `None` when the URL has no path.
fn url_last_segment(url: &str) -> Option<&str> {
    let without_frag = url.split(['?', '#']).next().unwrap_or("");
    let path = match without_frag.find("://") {
        Some(idx) => without_frag[idx + 3..].split_once('/')?.1,
        None => without_frag,
    };
    path.rsplit('/').next()
}

/// The decoded file name of a URL. It can hold any character, so it is not safe as a path.
fn url_file_name(url: &str) -> Option<String> {
    url_last_segment(url).map(|segment| percent_decode(segment, false))
}

/// The stem and extension of the image that a URL names. The stem can still hold any character.
pub(super) fn url_image_name(url: &str) -> Option<(String, String)> {
    let name = url_file_name(url)?;
    let (stem, ext) = name.rsplit_once('.')?;
    let is_image = ext.bytes().all(|b| b.is_ascii_alphanumeric())
        && folo_data::is_image_path(Path::new(&format!("x.{ext}")));
    (is_image && !stem.is_empty()).then(|| (stem.to_string(), ext.to_string()))
}

fn url_has_video_ext(url: &str) -> bool {
    let Some((_, ext)) = url_last_segment(url).and_then(|segment| segment.rsplit_once('.')) else {
        return false;
    };
    HTTP_VIDEO_EXTENSIONS.iter().any(|&v| ext.eq_ignore_ascii_case(v))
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

fn image_too_large(safe_url: &str, max_bytes: usize) -> CliError {
    rt_err("payload_too_large", format!("HTTP image from {safe_url} exceeds the {max_bytes} byte limit"))
}

/// Refuses an image whose `Content-Length` is over the limit before reading any of it.
fn check_image_length(res: &Response, safe_url: &str, max_bytes: usize) -> Result<(), CliError> {
    let length = res.headers().get("content-length").and_then(|v| v.to_str().ok()).unwrap_or("").trim();
    if !length.is_empty()
        && length.bytes().all(|b| b.is_ascii_digit())
        && length.parse::<usize>().map_or(true, |len| len > max_bytes)
    {
        return Err(image_too_large(safe_url, max_bytes));
    }
    Ok(())
}

fn read_image_body(reader: impl Read, safe_url: &str, max_bytes: usize) -> Result<Vec<u8>, CliError> {
    let mut buf = Vec::new();
    reader
        .take((max_bytes as u64).saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| read_io_err("image", safe_url, "image", e))?;
    if buf.len() > max_bytes {
        return Err(image_too_large(safe_url, max_bytes));
    }
    Ok(buf)
}

/// A slow server that never exceeds the read timeout still has to finish within this many of them.
const IMAGE_DOWNLOAD_TIMEOUTS: u32 = 8;

/// Downloads one image, with the size limit and read timeout of a stream frame. File servers often do not know an
/// image's type, so only a type that names something else is refused.
pub(super) fn fetch_image(url: &str) -> Result<Vec<u8>, CliError> {
    let safe_url = redact_image_url(url);
    let timeout = stream_timeout();
    let max_bytes = frame_byte_limit(MAX_FRAME_BYTES_ENV, DEFAULT_MAX_FRAME_BYTES);
    let agent = crate::weights::download::http_agent(timeout, timeout);
    let request =
        agent.get(url).config().timeout_global(Some(timeout.saturating_mul(IMAGE_DOWNLOAD_TIMEOUTS))).build();
    let res = request.call().map_err(|e| {
        let detail = sanitize_connect_error(&e, url, &safe_url);
        rt_err("stream_error", format!("could not download {safe_url}: {detail}"))
    })?;
    if !res.status().is_success() {
        let status = res.status().as_u16();
        return Err(rt_err("stream_error", format!("{safe_url} returned HTTP {status}")));
    }
    let content_type = res.headers().get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("");
    let media = content_type.split(';').next().unwrap_or("").trim().to_ascii_lowercase();
    if !(media.is_empty() || media.starts_with("image/") || media.ends_with("/octet-stream")) {
        return Err(rt_err("stream_error", format!("{safe_url} sent `{media}`, not an image")));
    }
    check_image_length(&res, &safe_url, max_bytes)?;
    let bytes = read_image_body(res.into_body().into_reader(), &safe_url, max_bytes)?;
    if bytes.is_empty() {
        return Err(rt_err("stream_error", format!("{safe_url} sent no data")));
    }
    Ok(bytes)
}

type Response = ureq::http::Response<ureq::Body>;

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
        let max_bytes = frame_byte_limit(MAX_FRAME_BYTES_ENV, DEFAULT_MAX_FRAME_BYTES);
        let agent = crate::weights::download::http_agent(timeout, timeout);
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
        if matches!(kind, HttpStreamKind::SingleImage) {
            check_image_length(&res, &safe_url, max_bytes)?;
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
    fn reading(&self) -> Reading {
        match self.inner {
            MjpegInner::Multipart(_) => Reading::Newest,
            MjpegInner::SingleImage { .. } => Reading::WhenAsked,
        }
    }

    fn next_frame(&mut self, _pixels: Vec<u8>) -> Result<Option<RawFrame>, CliError> {
        let bytes = match &mut self.inner {
            MjpegInner::Multipart(parser) => match parser.next_frame_bytes()? {
                Some(b) => b,
                None => return Ok(None),
            },
            MjpegInner::SingleImage { reader, max_frame_bytes } => {
                let Some(r) = reader.take() else { return Ok(None) };
                let buf = read_image_body(r, &self.safe_url, *max_frame_bytes)?;
                if buf.is_empty() {
                    return Ok(None);
                }
                buf
            }
        };
        let idx = self.source_frame;
        self.source_frame += 1;
        let timestamp_ms = self.started.elapsed().as_secs_f64() * 1e3;
        Ok(Some(RawFrame {
            data: RawFrameData::Encoded(bytes),
            source_frame: idx,
            timestamp_ms,
            source: self.safe_url.clone(),
            reset: false,
        }))
    }
}
