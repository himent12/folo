//! Server-sent events reader and typed event stream subscriptions.

use std::io::{BufRead, BufReader};
use std::sync::atomic::Ordering;
use std::sync::mpsc::channel;

use crate::api::*;

use super::HttpBackend;

/// Split an SSE stream into `(event, data)` pairs; comments and unknown fields are skipped.
#[cfg(test)]
pub fn parse_sse(reader: impl BufRead, on_event: impl FnMut(&str, &str) -> bool) {
    parse_sse_while(reader, || true, on_event)
}

/// [`parse_sse`] that also stops once `go` turns false (checked on every line, including keep-alives).
pub fn parse_sse_while(
    reader: impl BufRead,
    go: impl Fn() -> bool,
    mut on_event: impl FnMut(&str, &str) -> bool,
) {
    let mut event = String::new();
    let mut data = String::new();
    for line in reader.lines() {
        let Ok(line) = line else { return };
        if !go() {
            return;
        }
        let line = line.trim_end_matches('\r');
        if line.is_empty() {
            if !data.is_empty() {
                let name = if event.is_empty() { "message" } else { event.as_str() };
                if !on_event(name, &data) {
                    return;
                }
            }
            event.clear();
            data.clear();
        } else if let Some(v) = line.strip_prefix("event:") {
            event = v.trim_start().to_string();
        } else if let Some(v) = line.strip_prefix("data:") {
            if !data.is_empty() {
                data.push('\n');
            }
            data.push_str(v.strip_prefix(' ').unwrap_or(v));
        }
    }
}

impl HttpBackend {
    /// Open an SSE endpoint and stream parsed events until cancelled, closed, or `is_final` matches.
    pub(super) fn sse_stream<E: Send + 'static>(
        &self,
        path: &str,
        parse: fn(&str, &str) -> Option<Result<E, serde_json::Error>>,
        is_final: fn(&E) -> bool,
    ) -> ApiResult<EventStream<E>> {
        let resp = self.check_status(
            self.stream_agent
                .get(&self.url(path))
                .header("Accept", "text/event-stream")
                .call()
                .map_err(|e| self.unreachable(&e))?,
        )?;
        let (tx, rx) = channel();
        let (sub, cancel) = EventStream::new(rx);
        let reader = BufReader::new(resp.into_body().into_reader());
        std::thread::spawn(move || {
            parse_sse_while(
                reader,
                || !cancel.load(Ordering::Relaxed),
                |name, data| match parse(name, data) {
                    Some(Ok(ev)) if is_final(&ev) => {
                        let _ = tx.send(ev);
                        false
                    }
                    Some(Ok(ev)) => tx.send(ev).is_ok(),
                    _ => true,
                },
            );
        });
        Ok(sub)
    }
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Write};
    use std::time::Duration;

    use super::*;

    const SSE_HEAD: &[u8] =
        b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n";

    fn chunk(data: &[u8]) -> Vec<u8> {
        [format!("{:x}\r\n", data.len()).as_bytes(), data, b"\r\n"].concat()
    }

    fn keepalive_server(prelude: &'static [u8], write_failed: std::sync::mpsc::Sender<()>) -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let mut buf = [0u8; 2048];
            let _ = sock.read(&mut buf);
            let _ = sock.write_all(SSE_HEAD);
            if !prelude.is_empty() {
                let _ = sock.write_all(&chunk(prelude));
            }
            loop {
                std::thread::sleep(Duration::from_millis(10));
                if sock.write_all(&chunk(b": keep-alive\n\n")).and_then(|_| sock.flush()).is_err() {
                    let _ = write_failed.send(());
                    return;
                }
            }
        });
        format!("http://{addr}")
    }

    #[test]
    fn dropping_a_subscription_closes_a_quiet_stream() {
        let (tx, failed) = std::sync::mpsc::channel();
        let sub = HttpBackend::new(&keepalive_server(b"", tx)).events("run_x").expect("stream opens");
        assert!(failed.recv_timeout(Duration::from_millis(60)).is_err());
        drop(sub);
        assert!(
            failed.recv_timeout(Duration::from_secs(5)).is_ok(),
            "reader thread outlived its subscription"
        );
    }

    #[test]
    fn a_finished_run_closes_its_stream() {
        let (tx, failed) = std::sync::mpsc::channel();
        let base =
            keepalive_server(b"event: status\ndata: {\"status\":\"completed\",\"error\":null}\n\n", tx);
        let sub = HttpBackend::new(&base).events("run_x").expect("stream opens");
        let first = sub.recv_timeout(Duration::from_secs(2)).expect("status delivered");
        assert!(matches!(first, RunEvent::Status(s) if s.status == RunStatus::Completed));
        assert!(failed.recv_timeout(Duration::from_secs(5)).is_ok(), "reader kept a finished stream open");
        drop(sub);
    }

    #[test]
    fn a_silent_server_cannot_hang_the_stream_handshake() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            let _held = listener.accept();
            std::thread::sleep(Duration::from_secs(10));
        });
        let t0 = std::time::Instant::now();
        let r = HttpBackend::with_stream_limits(
            &format!("http://{addr}"),
            Duration::from_millis(50),
            Duration::from_secs(45),
        )
        .events("run_x");
        assert!(r.is_err());
        assert!(t0.elapsed() < Duration::from_secs(3), "handshake took {:?}", t0.elapsed());
    }

    #[test]
    fn a_stream_that_goes_silent_ends() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let (release, held) = std::sync::mpsc::channel::<()>();
        let server = std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let mut buf = [0u8; 2048];
            let _ = sock.read(&mut buf);
            let _ = sock.write_all(SSE_HEAD);
            let _ = sock
                .write_all(&chunk(b"event: status\ndata: {\"status\":\"running\",\"error\":null}\n\n"))
                .and_then(|_| sock.flush());
            let _ = held.recv();
        });
        let sub = HttpBackend::with_stream_limits(
            &format!("http://{addr}"),
            Duration::from_secs(5),
            Duration::from_millis(300),
        )
        .events("run_x")
        .expect("stream opens");
        let first = sub.recv_timeout(Duration::from_secs(5)).expect("status delivered");
        assert!(matches!(first, RunEvent::Status(s) if s.status == RunStatus::Running));
        let t0 = std::time::Instant::now();
        let next = sub.recv_timeout(Duration::from_secs(10));
        assert!(
            matches!(next, Err(std::sync::mpsc::RecvTimeoutError::Disconnected)),
            "a silent stream stays open: {:?} after {:?}",
            next.map(|_| "an event"),
            t0.elapsed()
        );
        drop(release);
        server.join().unwrap();
    }

    #[test]
    fn sse_frames_split_into_events() {
        let stream = "event: status\ndata: {\"status\":\"running\",\"error\":null}\n\n: keep-alive\n\nevent: log\ndata: {\"t\":\"2026-11-08T07:00:00Z\",\"level\":\"info\",\"message\":\"hi\"}\n\nevent: step\ndata: {\"epoch\":12,\"step\":340,\"lr\":0.0098,\"loss\":{\"box\":1.21,\"cls\":0.83,\"dfl\":1.02,\"total\":3.06},\"imgs_per_s\":412.5,\"eta_s\":1840}\n\nevent: future\ndata: {}\n\n";
        let mut seen = Vec::new();
        parse_sse(std::io::Cursor::new(stream), |name, data| {
            seen.push((name.to_string(), RunEvent::from_sse(name, data)));
            true
        });
        let names: Vec<&str> = seen.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, ["status", "log", "step", "future"]);
        assert!(matches!(seen[0].1, Some(Ok(RunEvent::Status(_)))));
        assert!(matches!(seen[1].1, Some(Ok(RunEvent::Log(_)))));
        assert!(matches!(&seen[2].1, Some(Ok(RunEvent::Step(s))) if s.loss.box_ == 1.21));
        assert!(seen[3].1.is_none(), "an unknown event is skipped");
    }
}
