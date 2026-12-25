//! Pure-Rust HTTP/HTTPS `multipart/x-mixed-replace` MJPEG (and single-image snapshot) stream reader.

use std::io::{ErrorKind, Read};
use std::time::{Duration, Instant};

use crate::bench::rt_err;
use crate::output::CliError;

use super::stream::{FrameSource, RawFrame, RawFrameData};

/// Default connect and per-read timeout for live HTTP/MJPEG streams (15 seconds).
pub(super) const DEFAULT_STREAM_TIMEOUT_MS: u64 = 15_000;
/// Optional environment variable overriding the HTTP/MJPEG connect & read timeout in milliseconds.
pub(super) const STREAM_TIMEOUT_ENV: &str = "FOLO_STREAM_TIMEOUT_MS";
/// Default maximum size of a single MJPEG frame payload (32 MiB).
pub(super) const DEFAULT_MAX_FRAME_BYTES: usize = 32 * 1024 * 1024;
/// Optional environment variable overriding the maximum MJPEG frame payload size in bytes.
pub(super) const MAX_FRAME_BYTES_ENV: &str = "FOLO_MJPEG_MAX_FRAME_BYTES";

const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_BOUNDARY_LEN: usize = 256;
const READ_CHUNK_BYTES: usize = 16 * 1024;

/// Redacts embedded credentials (`user:pass@`) in a URL before printing or recording it.
pub(super) fn redact_url(url: &str) -> String {
    let Some(scheme_end) = url.find("://") else {
        return url.to_string();
    };
    let auth_start = scheme_end + 3;
    let rest = &url[auth_start..];
    let auth_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..auth_end];
    let Some(at) = authority.rfind('@') else {
        return url.to_string();
    };
    format!("{}***@{}", &url[..auth_start], &rest[at + 1..])
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum HttpStreamKind {
    Multipart { boundary: String },
    SingleImage,
}

/// Parses an HTTP `Content-Type` header for MJPEG multipart streams or single-image HTTP snapshots.
pub(super) fn parse_content_type(raw: &str) -> Result<HttpStreamKind, String> {
    let mut parts = raw.split(';');
    let media = parts.next().unwrap_or("").trim().to_ascii_lowercase();
    if media == "multipart/x-mixed-replace" {
        for param in parts {
            let Some((k, v)) = param.split_once('=') else { continue };
            if k.trim().eq_ignore_ascii_case("boundary") {
                let mut b = v.trim();
                if b.len() >= 2 && b.starts_with('"') && b.ends_with('"') {
                    b = &b[1..b.len() - 1];
                }
                let b = b.trim();
                if b.is_empty() || b.len() > MAX_BOUNDARY_LEN || b.contains(['\r', '\n']) {
                    return Err("invalid multipart boundary in Content-Type header".into());
                }
                return Ok(HttpStreamKind::Multipart { boundary: b.to_string() });
            }
        }
        return Err("missing `boundary` parameter in `multipart/x-mixed-replace` Content-Type".into());
    }
    if media.starts_with("image/") {
        return Ok(HttpStreamKind::SingleImage);
    }
    if media.is_empty() {
        Err("missing Content-Type header (expected `multipart/x-mixed-replace` or `image/*`)".into())
    } else {
        Err(format!("unsupported Content-Type `{media}` (expected `multipart/x-mixed-replace` or `image/*`)"))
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

/// Pure-Rust incremental parser for `multipart/x-mixed-replace` MJPEG byte streams.
pub(super) struct MjpegParser<R: Read> {
    reader: R,
    buf: Vec<u8>,
    pos: usize,
    eof: bool,
    primary_delim: Vec<u8>,
    alt_delim: Option<Vec<u8>>,
    active_delim: Option<Vec<u8>>,
    at_part_headers: bool,
    finished: bool,
    max_frame_bytes: usize,
    safe_url: String,
}

impl<R: Read> MjpegParser<R> {
    pub(super) fn new(reader: R, boundary: &str, max_frame_bytes: usize, safe_url: String) -> Self {
        let primary_delim = format!("--{boundary}").into_bytes();
        // Many IP cameras send `boundary=--frame` in the HTTP header while still framing the body with `--frame`.
        let alt_delim = boundary.starts_with("--").then(|| boundary.as_bytes().to_vec());
        Self {
            reader,
            buf: Vec::with_capacity(READ_CHUNK_BYTES),
            pos: 0,
            eof: false,
            primary_delim,
            alt_delim,
            active_delim: None,
            at_part_headers: false,
            finished: false,
            max_frame_bytes,
            safe_url,
        }
    }

    #[inline]
    fn avail(&self) -> &[u8] {
        &self.buf[self.pos..]
    }

    fn consume(&mut self, n: usize) {
        self.pos += n;
        if self.pos >= self.buf.len() {
            self.buf.clear();
            self.pos = 0;
        } else if self.pos >= 32 * 1024 && self.pos * 2 >= self.buf.len() {
            self.buf.drain(..self.pos);
            self.pos = 0;
        }
    }

    fn fill(&mut self) -> Result<usize, CliError> {
        if self.eof {
            return Ok(0);
        }
        if self.pos > 0 && self.buf.len() >= 64 * 1024 {
            self.buf.drain(..self.pos);
            self.pos = 0;
        }
        let start = self.buf.len();
        self.buf.resize(start + READ_CHUNK_BYTES, 0);
        loop {
            match self.reader.read(&mut self.buf[start..]) {
                Ok(0) => {
                    self.buf.truncate(start);
                    self.eof = true;
                    return Ok(0);
                }
                Ok(n) => {
                    self.buf.truncate(start + n);
                    return Ok(n);
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => {
                    self.buf.truncate(start);
                    let msg = if matches!(e.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock) {
                        format!("MJPEG stream {} timed out while waiting for frame data: {e}", self.safe_url)
                    } else {
                        format!("MJPEG stream {} read error: {e}", self.safe_url)
                    };
                    return Err(rt_err("stream_error", msg));
                }
            }
        }
    }

    fn read_line(&mut self, remaining_budget: &mut usize) -> Result<Option<Vec<u8>>, CliError> {
        let mut line = Vec::new();
        loop {
            if let Some(nl) = self.avail().iter().position(|&b| b == b'\n') {
                let take = nl + 1;
                if take > *remaining_budget {
                    return Err(rt_err(
                        "stream_error",
                        format!("MJPEG stream {} headers exceeded {MAX_HEADER_BYTES} bytes", self.safe_url),
                    ));
                }
                *remaining_budget -= take;
                line.extend_from_slice(&self.avail()[..nl]);
                self.consume(take);
                if line.last() == Some(&b'\r') {
                    line.pop();
                }
                return Ok(Some(line));
            }
            let avail_len = self.avail().len();
            if avail_len > *remaining_budget {
                return Err(rt_err(
                    "stream_error",
                    format!("MJPEG stream {} headers exceeded {MAX_HEADER_BYTES} bytes", self.safe_url),
                ));
            }
            if avail_len > 0 {
                *remaining_budget -= avail_len;
                line.extend_from_slice(self.avail());
                self.consume(avail_len);
            }
            if self.fill()? == 0 {
                if line.is_empty() {
                    return Ok(None);
                }
                if line.last() == Some(&b'\r') {
                    line.pop();
                }
                return Ok(Some(line));
            }
        }
    }

    fn match_boundary_line(&mut self, line: &[u8]) -> Option<bool> {
        let check = |delim: &[u8]| -> Option<bool> {
            let rest = line.strip_prefix(delim)?;
            let trimmed = trim_lwsp(rest);
            if trimmed.is_empty() {
                Some(false)
            } else if trimmed == b"--" {
                Some(true)
            } else {
                None
            }
        };
        if let Some(active) = &self.active_delim {
            return check(active);
        }
        if let Some(closing) = check(&self.primary_delim) {
            self.active_delim = Some(self.primary_delim.clone());
            return Some(closing);
        }
        if let Some(alt) = &self.alt_delim
            && let Some(closing) = check(alt)
        {
            self.active_delim = Some(alt.clone());
            return Some(closing);
        }
        None
    }

    fn read_exact_frame(&mut self, len: usize) -> Result<Vec<u8>, CliError> {
        let mut out = Vec::with_capacity(len.min(1024 * 1024));
        while out.len() < len {
            let need = len - out.len();
            let avail_len = self.avail().len();
            if avail_len > 0 {
                let take = need.min(avail_len);
                out.extend_from_slice(&self.avail()[..take]);
                self.consume(take);
            } else if self.fill()? == 0 {
                return Err(rt_err(
                    "stream_error",
                    format!(
                        "truncated MJPEG frame from {}: got {} of {len} bytes before EOF",
                        self.safe_url,
                        out.len()
                    ),
                ));
            }
        }
        Ok(out)
    }

    fn read_until_boundary(&mut self) -> Result<Vec<u8>, CliError> {
        let delim = self.active_delim.clone().expect("active delimiter locked before part body");
        let mut payload = Vec::new();
        let mut scan_from = 0usize;
        loop {
            if let Some(found) = find_subslice(&self.avail()[scan_from..], &delim) {
                let m = scan_from + found;
                let line_start_ok = if m == 0 { payload.is_empty() } else { self.avail()[m - 1] == b'\n' };
                if !line_start_ok {
                    scan_from = m + 1;
                    continue;
                }
                let after = m + delim.len();
                let nl_rel = self.avail()[after..].iter().position(|&b| b == b'\n');
                if nl_rel.is_none() && !self.eof && self.avail().len() - after < 64 {
                    self.fill()?;
                    continue;
                }
                let tail_end = nl_rel.map_or(self.avail().len(), |r| after + r);
                let mut tail = &self.avail()[after..tail_end];
                if tail.last() == Some(&b'\r') {
                    tail = &tail[..tail.len() - 1];
                }
                let trimmed = trim_lwsp(tail);
                let is_closing = trimmed == b"--";
                if trimmed.is_empty() || is_closing {
                    let body_end = if m >= 2 && &self.avail()[m - 2..m] == b"\r\n" {
                        m - 2
                    } else if m >= 1 && self.avail()[m - 1] == b'\n' {
                        m - 1
                    } else {
                        m
                    };
                    if payload.len() + body_end > self.max_frame_bytes {
                        return Err(self.too_large(payload.len() + body_end));
                    }
                    payload.extend_from_slice(&self.avail()[..body_end]);
                    let consume_to = nl_rel.map_or(self.avail().len(), |r| after + r + 1);
                    self.consume(consume_to);
                    if is_closing {
                        self.finished = true;
                    } else {
                        self.at_part_headers = true;
                    }
                    return Ok(payload);
                }
                scan_from = m + 1;
                continue;
            }

            // No boundary match yet: flush safe prefix bytes while keeping enough overlap for a split delimiter.
            let keep = delim.len() + 2;
            if self.avail().len() > keep {
                let flush = self.avail().len() - keep;
                if payload.len() + flush > self.max_frame_bytes {
                    return Err(self.too_large(payload.len() + flush));
                }
                payload.extend_from_slice(&self.avail()[..flush]);
                self.consume(flush);
                scan_from = scan_from.saturating_sub(flush);
            }
            if self.fill()? == 0 {
                let rem = self.avail().len();
                if payload.len() + rem > self.max_frame_bytes {
                    return Err(self.too_large(payload.len() + rem));
                }
                payload.extend_from_slice(self.avail());
                self.consume(rem);
                self.finished = true;
                if !payload.is_empty() && folo_data::jpeg_truncated(&payload) {
                    return Err(rt_err(
                        "stream_error",
                        format!("truncated MJPEG JPEG frame from {} before EOF", self.safe_url),
                    ));
                }
                return Ok(payload);
            }
        }
    }

    fn too_large(&self, bytes: usize) -> CliError {
        rt_err(
            "payload_too_large",
            format!(
                "MJPEG frame from {} exceeds the {} byte limit (got at least {bytes} bytes)",
                self.safe_url, self.max_frame_bytes
            ),
        )
    }

    /// Reads the next raw frame payload from the multipart stream, or `Ok(None)` on clean EOF.
    pub(super) fn next_frame_bytes(&mut self) -> Result<Option<Vec<u8>>, CliError> {
        if self.finished {
            return Ok(None);
        }
        loop {
            if !self.at_part_headers {
                let mut budget = MAX_HEADER_BYTES;
                loop {
                    let Some(line) = self.read_line(&mut budget)? else {
                        self.finished = true;
                        return Ok(None);
                    };
                    if let Some(closing) = self.match_boundary_line(&line) {
                        if closing {
                            self.finished = true;
                            return Ok(None);
                        }
                        self.at_part_headers = true;
                        break;
                    }
                }
            }

            let mut budget = MAX_HEADER_BYTES;
            let mut content_length: Option<usize> = None;
            let mut saw_header = false;
            loop {
                let Some(line) = self.read_line(&mut budget)? else {
                    self.finished = true;
                    if !saw_header {
                        return Ok(None);
                    }
                    return Err(rt_err(
                        "stream_error",
                        format!("MJPEG stream {} ended unexpectedly inside part headers", self.safe_url),
                    ));
                };
                if line.is_empty() {
                    break;
                }
                saw_header = true;
                if let Some(colon) = line.iter().position(|&b| b == b':') {
                    let name = std::str::from_utf8(&line[..colon]).unwrap_or("").trim();
                    if name.eq_ignore_ascii_case("content-length") {
                        let raw_val = std::str::from_utf8(&line[colon + 1..]).unwrap_or("").trim();
                        let len = raw_val.parse::<usize>().map_err(|_| {
                            rt_err(
                                "stream_error",
                                format!(
                                    "invalid Content-Length `{raw_val}` in MJPEG stream {}",
                                    self.safe_url
                                ),
                            )
                        })?;
                        if len > self.max_frame_bytes {
                            return Err(self.too_large(len));
                        }
                        content_length = Some(len);
                    }
                }
            }
            self.at_part_headers = false;

            let payload = match content_length {
                Some(0) => continue,
                Some(len) => self.read_exact_frame(len)?,
                None => self.read_until_boundary()?,
            };
            if payload.is_empty() {
                if self.finished {
                    return Ok(None);
                }
                continue;
            }
            return Ok(Some(payload));
        }
    }
}

fn trim_lwsp(mut s: &[u8]) -> &[u8] {
    while let Some(&b) = s.last() {
        if b == b' ' || b == b'\t' {
            s = &s[..s.len() - 1];
        } else {
            break;
        }
    }
    s
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    let first = needle[0];
    let mut i = 0;
    let limit = haystack.len() - needle.len();
    while i <= limit {
        let rel = haystack[i..=limit].iter().position(|&b| b == first)?;
        let pos = i + rel;
        if &haystack[pos..pos + needle.len()] == needle {
            return Some(pos);
        }
        i = pos + 1;
    }
    None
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

impl MjpegSource {
    pub(super) fn connect(url: &str) -> Result<Self, CliError> {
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
            rt_err("stream_error", format!("could not connect to stream {safe_url}: {e}"))
                .hint("check that the URL is reachable and serves an HTTP/HTTPS MJPEG stream")
        })?;
        let status = res.status().as_u16();
        if !res.status().is_success() {
            return Err(rt_err("stream_error", format!("stream {safe_url} returned HTTP {status}"))
                .hint("verify the stream endpoint URL and credentials"));
        }
        let ct = res.headers().get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("");
        let kind = parse_content_type(ct).map_err(|msg| {
            rt_err("stream_error", format!("stream {safe_url}: {msg}"))
                .hint("expected an HTTP/HTTPS `multipart/x-mixed-replace; boundary=...` MJPEG stream")
        })?;
        let reader: Box<dyn Read + Send> = Box::new(res.into_body().into_reader());
        let inner = match kind {
            HttpStreamKind::Multipart { boundary } => {
                MjpegInner::Multipart(MjpegParser::new(reader, &boundary, max_bytes, safe_url.clone()))
            }
            HttpStreamKind::SingleImage => {
                MjpegInner::SingleImage { reader: Some(reader), max_frame_bytes: max_bytes }
            }
        };
        Ok(Self { safe_url, inner, source_frame: 0, started: Instant::now() })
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
                            return Err(rt_err(
                                "stream_error",
                                format!("stream {} read error: {e}", self.safe_url),
                            ));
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

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use folo_data::{Image, ImageFormat};

    use crate::output::ExitCode;

    use super::*;

    struct SlowReader {
        data: Vec<u8>,
        pos: usize,
        step: usize,
    }

    impl Read for SlowReader {
        fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
            if self.pos >= self.data.len() {
                return Ok(0);
            }
            let n = out.len().min(self.step).min(self.data.len() - self.pos);
            out[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }
    }

    fn sample_jpeg(rgb: [u8; 3]) -> Vec<u8> {
        folo_data::encode(&Image::new(16, 12, rgb), ImageFormat::Jpeg(90)).unwrap()
    }

    #[test]
    fn redact_url_strips_userinfo_and_preserves_host_and_query() {
        assert_eq!(redact_url("http://127.0.0.1:8080/cam.mjpeg"), "http://127.0.0.1:8080/cam.mjpeg");
        assert_eq!(
            redact_url("http://admin:s3cr@t@192.168.1.5:8080/video?fps=30"),
            "http://***@192.168.1.5:8080/video?fps=30"
        );
        assert_eq!(redact_url("https://user@example.com/live"), "https://***@example.com/live");
    }

    #[test]
    fn parse_content_type_handles_quoted_prefixed_and_invalid_headers() {
        assert_eq!(
            parse_content_type("multipart/x-mixed-replace; boundary=frame").unwrap(),
            HttpStreamKind::Multipart { boundary: "frame".into() }
        );
        assert_eq!(
            parse_content_type("Multipart/X-Mixed-Replace; charset=utf-8; Boundary=\"--my-bound\"").unwrap(),
            HttpStreamKind::Multipart { boundary: "--my-bound".into() }
        );
        assert_eq!(parse_content_type("image/jpeg").unwrap(), HttpStreamKind::SingleImage);
        assert!(parse_content_type("multipart/x-mixed-replace").is_err());
        assert!(parse_content_type("text/html; charset=utf-8").is_err());
        assert!(parse_content_type("").is_err());
    }

    #[test]
    fn parser_decodes_content_length_and_boundary_delimited_streams_across_tiny_chunks() {
        let j1 = sample_jpeg([200, 10, 10]);
        let j2 = sample_jpeg([10, 200, 10]);
        let mut wire = Vec::new();
        wire.extend_from_slice(b"preamble text\r\n");
        // Part 1: Content-Length framed.
        wire.extend_from_slice(
            format!("--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {}\r\n\r\n", j1.len()).as_bytes(),
        );
        wire.extend_from_slice(&j1);
        wire.extend_from_slice(b"\r\n");
        // Part 2: boundary-delimited without Content-Length, ending in closing boundary `--frame--`.
        wire.extend_from_slice(b"--frame  \r\nContent-Type: image/jpeg\r\n\r\n");
        wire.extend_from_slice(&j2);
        wire.extend_from_slice(b"\r\n--frame--\r\n");

        // Use 7-byte chunks to force delimiters and headers to split across read calls.
        let reader = SlowReader { data: wire, pos: 0, step: 7 };
        let mut p = MjpegParser::new(reader, "frame", 1024 * 1024, "http://test/mjpeg".into());
        assert_eq!(p.next_frame_bytes().unwrap(), Some(j1));
        assert_eq!(p.next_frame_bytes().unwrap(), Some(j2));
        assert_eq!(p.next_frame_bytes().unwrap(), None);
    }

    #[test]
    fn parser_handles_prefixed_boundary_header_and_enforces_frame_size_limit() {
        let j1 = sample_jpeg([40, 80, 120]);
        let mut wire = Vec::new();
        wire.extend_from_slice(b"--cam\r\nContent-Type: image/jpeg\r\n\r\n");
        wire.extend_from_slice(&j1);
        wire.extend_from_slice(b"\r\n--cam--\r\n");

        // Header declared `boundary=--cam`, body sends `--cam`.
        let mut p =
            MjpegParser::new(Cursor::new(wire.clone()), "--cam", 1024 * 1024, "http://cam/mjpeg".into());
        assert_eq!(p.next_frame_bytes().unwrap(), Some(j1.clone()));
        assert_eq!(p.next_frame_bytes().unwrap(), None);

        // Enforce tight frame size limit (boundary-delimited).
        let mut p_small = MjpegParser::new(Cursor::new(wire), "--cam", 32, "http://cam/mjpeg".into());
        let err = p_small.next_frame_bytes().unwrap_err();
        assert_eq!((err.exit, err.code.as_str()), (ExitCode::Runtime, "payload_too_large"));

        // Enforce tight frame size limit via Content-Length before reading body.
        let cl_wire = b"--cam\r\nContent-Length: 999999\r\n\r\nabc";
        let mut p_cl = MjpegParser::new(Cursor::new(cl_wire), "cam", 64, "http://cam/mjpeg".into());
        let err = p_cl.next_frame_bytes().unwrap_err();
        assert_eq!((err.exit, err.code.as_str()), (ExitCode::Runtime, "payload_too_large"));

        // Truncated Content-Length frame before EOF.
        let trunc = b"--cam\r\nContent-Length: 100\r\n\r\nshort";
        let mut p_tr = MjpegParser::new(Cursor::new(trunc), "cam", 1024, "http://cam/mjpeg".into());
        let err = p_tr.next_frame_bytes().unwrap_err();
        assert_eq!((err.exit, err.code.as_str()), (ExitCode::Runtime, "stream_error"));
        assert!(err.message.contains("truncated"), "{}", err.message);

        // False-positive boundary prefix inside binary data does not terminate the frame or loop.
        let mut tricky = Vec::new();
        tricky.extend_from_slice(b"--cam\r\n\r\n");
        let fake_payload = b"hello\n--camNOTABOUNDARY\nworld";
        tricky.extend_from_slice(fake_payload);
        tricky.extend_from_slice(b"\r\n--cam--");
        let mut p_fp = MjpegParser::new(
            SlowReader { data: tricky, pos: 0, step: 5 },
            "cam",
            1024,
            "http://cam/mjpeg".into(),
        );
        assert_eq!(p_fp.next_frame_bytes().unwrap(), Some(fake_payload.to_vec()));
        assert_eq!(p_fp.next_frame_bytes().unwrap(), None);
    }
}
