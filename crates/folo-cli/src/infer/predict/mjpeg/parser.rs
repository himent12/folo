//! Pure-Rust incremental parser for `multipart/x-mixed-replace` MJPEG byte streams.

use std::io::{ErrorKind, Read};

use crate::bench::rt_err;
use crate::output::CliError;

use super::{READ_CHUNK_BYTES, is_timeout_io, is_truncated_jpeg};

const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_CONSECUTIVE_SKIPPED_PARTS: usize = 256;

/// Incremental parser for `multipart/x-mixed-replace` MJPEG streams (both `Content-Length` and boundary-delimited).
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
                    let msg = if is_timeout_io(&e) {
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

    fn read_until_boundary(&mut self, expect_image: bool) -> Result<Vec<u8>, CliError> {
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
                if nl_rel.is_none() && !self.eof {
                    let tail = &self.avail()[after..];
                    if tail.len() < MAX_HEADER_BYTES && is_possible_boundary_tail(tail) {
                        self.fill()?;
                        continue;
                    }
                    scan_from = m + 1;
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
                if expect_image && is_truncated_jpeg(&payload) {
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
        let mut skipped_parts = 0usize;
        loop {
            if !self.at_part_headers {
                let mut budget = MAX_HEADER_BYTES;
                let mut saw_non_empty = false;
                loop {
                    let Some(line) = self.read_line(&mut budget)? else {
                        self.finished = true;
                        if self.active_delim.is_none() && saw_non_empty {
                            return Err(rt_err(
                                "stream_error",
                                format!(
                                    "MJPEG stream {} ended without the declared boundary `{}`",
                                    self.safe_url,
                                    String::from_utf8_lossy(&self.primary_delim)
                                ),
                            ));
                        }
                        return Ok(None);
                    };
                    if !line.is_empty() {
                        saw_non_empty = true;
                    }
                    let matched = self.match_boundary_line(&line).or_else(|| {
                        let active = self.active_delim.as_deref()?;
                        let pos = find_subslice(&line, active)?;
                        self.match_boundary_line(&line[pos..])
                    });
                    if let Some(closing) = matched {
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
            let mut part_is_image = true;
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
                    let raw_val = std::str::from_utf8(&line[colon + 1..]).unwrap_or("").trim();
                    if name.eq_ignore_ascii_case("content-length") {
                        if raw_val.is_empty() || !raw_val.bytes().all(|b| b.is_ascii_digit()) {
                            return Err(rt_err(
                                "stream_error",
                                format!(
                                    "invalid Content-Length `{raw_val}` in MJPEG stream {}",
                                    self.safe_url
                                ),
                            ));
                        }
                        let len = raw_val.parse::<usize>().map_err(|_| self.too_large(usize::MAX))?;
                        if len > self.max_frame_bytes {
                            return Err(self.too_large(len));
                        }
                        if let Some(prev) = content_length
                            && prev != len
                        {
                            return Err(rt_err(
                                "stream_error",
                                format!(
                                    "conflicting Content-Length headers in MJPEG stream {}",
                                    self.safe_url
                                ),
                            ));
                        }
                        content_length = Some(len);
                    } else if name.eq_ignore_ascii_case("content-type") {
                        let media = raw_val.split(';').next().unwrap_or("").trim().to_ascii_lowercase();
                        if !media.is_empty()
                            && !media.starts_with("image/")
                            && media != "application/octet-stream"
                        {
                            part_is_image = false;
                        }
                    }
                }
            }
            self.at_part_headers = false;

            let payload = match content_length {
                Some(0) => Vec::new(),
                Some(len) => self.read_exact_frame(len)?,
                None => self.read_until_boundary(part_is_image)?,
            };
            if !part_is_image || payload.is_empty() {
                if self.finished {
                    return Ok(None);
                }
                skipped_parts += 1;
                if skipped_parts > MAX_CONSECUTIVE_SKIPPED_PARTS {
                    return Err(rt_err(
                        "stream_error",
                        format!(
                            "MJPEG stream {} sent more than {MAX_CONSECUTIVE_SKIPPED_PARTS} consecutive empty or non-image parts",
                            self.safe_url
                        ),
                    ));
                }
                continue;
            }
            return Ok(Some(payload));
        }
    }
}

fn is_possible_boundary_tail(tail: &[u8]) -> bool {
    if tail == b"-" {
        return true;
    }
    let rest = tail.strip_prefix(b"--").unwrap_or(tail);
    let lwsp = rest.strip_suffix(b"\r").unwrap_or(rest);
    lwsp.iter().all(|&b| matches!(b, b' ' | b'\t'))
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
