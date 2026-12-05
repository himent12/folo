//! Blocking Server-Sent Events (SSE) reader over [`Client`].

use std::io::{BufRead, BufReader};
use std::ops::ControlFlow;
use std::time::Duration;

use http::header::ACCEPT;

use crate::{Client, Result};

/// One parsed Server-Sent Event frame (`event:` + joined `data:` lines).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SseMessage {
    /// Event name (`"message"` when the server omitted `event:`).
    pub event: String,
    /// Payload lines joined with `'\n'`.
    pub data: String,
}

/// How [`Client::stream_sse`] ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SseEnd {
    /// The caller's callback returned [`ControlFlow::Break`].
    Stopped,
    /// The server closed the stream cleanly (EOF).
    Eof,
    /// The configured stream window timed out before EOF.
    TimedOut,
}

/// Incrementally parses SSE lines into [`SseMessage`] frames according to the WHATWG EventSource spec.
#[derive(Default)]
struct SseParser {
    event: String,
    data: String,
    has_data: bool,
}

impl SseParser {
    fn feed_line(&mut self, raw: &str) -> Option<SseMessage> {
        let line = raw.trim_end_matches(['\r', '\n']);
        if line.is_empty() {
            return self.flush();
        }
        if line.starts_with(':') {
            return None;
        }
        let (field, val) = match line.split_once(':') {
            Some((f, v)) => (f, v.strip_prefix(' ').unwrap_or(v)),
            None => (line, ""),
        };
        match field {
            "event" => {
                self.event.clear();
                self.event.push_str(val);
            }
            "data" => {
                if self.has_data {
                    self.data.push('\n');
                }
                self.data.push_str(val);
                self.has_data = true;
            }
            _ => {}
        }
        None
    }

    fn flush(&mut self) -> Option<SseMessage> {
        let had_data = std::mem::take(&mut self.has_data);
        let event = std::mem::take(&mut self.event);
        let data = std::mem::take(&mut self.data);
        if !had_data {
            return None;
        }
        Some(SseMessage { event: if event.is_empty() { "message".into() } else { event }, data })
    }
}

impl Client {
    /// Opens `GET /api{path}` as an SSE stream (`Accept: text/event-stream`) and delivers each parsed
    /// [`SseMessage`] to `on_msg` until `on_msg` returns [`ControlFlow::Break`], the stream reaches EOF,
    /// or `window` elapses.
    pub fn stream_sse(
        &self,
        path: &str,
        window: Option<Duration>,
        mut on_msg: impl FnMut(SseMessage) -> ControlFlow<()>,
    ) -> Result<SseEnd> {
        self.check_deadline()?;
        let mut req = self.auth(self.agent.get(self.url(path))).header(ACCEPT, "text/event-stream");
        if self.deadline.is_none() {
            req = req.config().timeout_global(window).build();
        }
        let res = match req.call() {
            Ok(r) => r,
            Err(ureq::Error::Timeout(_)) => return Ok(SseEnd::TimedOut),
            Err(e) => return Err(self.transport_error(e)),
        };
        let status = res.status();
        if !status.is_success() {
            return Err(self.failure(status, &crate::read_error_body(res.into_body())));
        }
        let mut reader = BufReader::new(res.into_body().into_reader());
        let mut parser = SseParser::default();
        let mut line = String::new();
        loop {
            line.clear();
            match reader.read_line(&mut line) {
                Ok(0) => {
                    if let Some(msg) = parser.flush()
                        && on_msg(msg).is_break()
                    {
                        return Ok(SseEnd::Stopped);
                    }
                    return Ok(SseEnd::Eof);
                }
                Ok(_) => {
                    if let Some(msg) = parser.feed_line(&line)
                        && on_msg(msg).is_break()
                    {
                        return Ok(SseEnd::Stopped);
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) if is_timeout_io(&e) => return Ok(SseEnd::TimedOut),
                Err(e) => return Err(self.unreachable(e)),
            }
        }
    }
}

fn is_timeout_io(e: &std::io::Error) -> bool {
    if matches!(e.kind(), std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock) {
        return true;
    }
    e.get_ref()
        .and_then(|inner| inner.downcast_ref::<ureq::Error>())
        .is_some_and(|u| matches!(u, ureq::Error::Timeout(_)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{http_resp, serve_raw};

    #[test]
    fn parser_handles_comments_multiline_data_and_default_event() {
        let mut p = SseParser::default();
        assert_eq!(p.feed_line(": keep-alive\n"), None);
        assert_eq!(p.feed_line("event: step\n"), None);
        assert_eq!(p.feed_line("data: {\"step\":1}\n"), None);
        assert_eq!(p.feed_line("\n"), Some(SseMessage { event: "step".into(), data: "{\"step\":1}".into() }));
        assert_eq!(p.feed_line("data: line1\r\n"), None);
        assert_eq!(p.feed_line("data: line2\r\n"), None);
        assert_eq!(
            p.feed_line("\r\n"),
            Some(SseMessage { event: "message".into(), data: "line1\nline2".into() })
        );
    }

    #[test]
    fn stream_sse_reads_events_and_stops_on_break() {
        let body = b": keep-alive\n\nevent: status\ndata: {\"status\":\"running\",\"error\":null}\n\nevent: log\ndata: {\"t\":\"2026-01-01T00:00:00Z\",\"level\":\"info\",\"message\":\"hi\"}\n\n";
        let (base, srv) = serve_raw(vec![http_resp("200 OK", "Content-Type: text/event-stream", body)]);
        let mut got = Vec::new();
        let end = Client::new(&base)
            .stream_sse("/world/runs/wrun_1/events", Some(Duration::from_secs(5)), |msg| {
                let stop = msg.event == "log";
                got.push(msg);
                if stop { ControlFlow::Break(()) } else { ControlFlow::Continue(()) }
            })
            .unwrap();
        srv.join().unwrap();
        assert_eq!(end, SseEnd::Stopped);
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].event, "status");
        assert_eq!(got[1].event, "log");
    }
}
