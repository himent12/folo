//! Stdio framing adapter for `folo mcp`: injects `"id":null` on JSON-RPC 2.0 error responses emitted without an
//! `id` (such as `rmcp`'s `-32600 Invalid request` for non-JSON-RPC objects), leaving all other frames untouched.

use std::io;
use std::pin::Pin;
use std::task::{Context, Poll, ready};

use serde_json::Value;
use tokio::io::AsyncWrite;

pub(crate) struct ErrorIdWriter<W> {
    inner: W,
    line: Vec<u8>,
    out: Vec<u8>,
    pos: usize,
}

impl<W> ErrorIdWriter<W> {
    pub(crate) fn new(inner: W) -> Self {
        Self { inner, line: Vec::new(), out: Vec::new(), pos: 0 }
    }

    fn normalize_line(&mut self, line: &[u8]) {
        let maybe_idless_error = !line.starts_with(b"{\"jsonrpc\":\"2.0\",\"id\":")
            && !line.starts_with(b"{\"jsonrpc\":\"2.0\",\"method\":")
            && line.windows(8).any(|w| w == b"\"error\":");
        if maybe_idless_error
            && let Ok(mut val) = serde_json::from_slice::<Value>(line)
            && let Some(obj) = val.as_object_mut()
            && obj.get("jsonrpc").and_then(Value::as_str) == Some("2.0")
            && obj.contains_key("error")
            && !obj.contains_key("id")
            && !obj.contains_key("method")
        {
            obj.insert("id".into(), Value::Null);
            if serde_json::to_writer(&mut self.out, &val).is_ok() {
                return;
            }
        }
        self.out.extend_from_slice(line);
    }

    fn flush_line(&mut self) {
        let mut line = std::mem::take(&mut self.line);
        self.normalize_line(&line);
        line.clear();
        self.line = line;
    }
}

impl<W: AsyncWrite + Unpin> ErrorIdWriter<W> {
    fn poll_drain(&mut self, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        while self.pos < self.out.len() {
            let n = ready!(Pin::new(&mut self.inner).poll_write(cx, &self.out[self.pos..]))?;
            if n == 0 {
                return Poll::Ready(Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "failed to write MCP stdio frame",
                )));
            }
            self.pos += n;
        }
        self.out.clear();
        self.pos = 0;
        Poll::Ready(Ok(()))
    }
}

impl<W: AsyncWrite + Unpin> AsyncWrite for ErrorIdWriter<W> {
    fn poll_write(mut self: Pin<&mut Self>, cx: &mut Context<'_>, buf: &[u8]) -> Poll<io::Result<usize>> {
        if self.pos < self.out.len() {
            ready!(self.poll_drain(cx))?;
        }
        if buf.is_empty() {
            return Poll::Ready(Ok(0));
        }
        let mut start = 0;
        for (i, &b) in buf.iter().enumerate() {
            if b == b'\n' {
                let chunk = &buf[start..i];
                if self.line.is_empty() {
                    self.normalize_line(chunk);
                } else {
                    self.line.extend_from_slice(chunk);
                    self.flush_line();
                }
                self.out.push(b'\n');
                start = i + 1;
            }
        }
        if start < buf.len() {
            self.line.extend_from_slice(&buf[start..]);
        }
        if let Poll::Ready(Err(e)) = self.poll_drain(cx) {
            return Poll::Ready(Err(e));
        }
        Poll::Ready(Ok(buf.len()))
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        ready!(self.poll_drain(cx))?;
        Pin::new(&mut self.inner).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        if !self.line.is_empty() {
            self.flush_line();
        }
        ready!(self.poll_drain(cx))?;
        Pin::new(&mut self.inner).poll_shutdown(cx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, DuplexStream};

    struct ChunkedSink {
        bytes: Vec<u8>,
        max_chunk: usize,
        yield_next: bool,
    }

    impl AsyncWrite for ChunkedSink {
        fn poll_write(mut self: Pin<&mut Self>, cx: &mut Context<'_>, buf: &[u8]) -> Poll<io::Result<usize>> {
            if self.yield_next {
                self.yield_next = false;
                cx.waker().wake_by_ref();
                return Poll::Pending;
            }
            self.yield_next = true;
            let n = buf.len().min(self.max_chunk);
            self.bytes.extend_from_slice(&buf[..n]);
            Poll::Ready(Ok(n))
        }
        fn poll_flush(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
            Poll::Ready(Ok(()))
        }
        fn poll_shutdown(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
            Poll::Ready(Ok(()))
        }
    }

    #[tokio::test]
    async fn injects_null_id_only_on_idless_jsonrpc_errors() {
        let mut w = ErrorIdWriter::new(ChunkedSink { bytes: Vec::new(), max_chunk: 7, yield_next: true });
        let idless = "{\"jsonrpc\":\"2.0\",\"error\":{\"code\":-32600,\"message\":\"Invalid request\"}}\n";
        let with_id = "{\"jsonrpc\":\"2.0\",\"id\":7,\"error\":{\"code\":-32601,\"message\":\"nope\"}}\n";
        let normal = "{\"jsonrpc\":\"2.0\",\"id\":8,\"result\":{\"ok\":true}}\n";
        let note = "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/progress\",\"params\":{}}\n";
        for b in format!("{idless}{with_id}{normal}{note}").as_bytes().chunks(5) {
            w.write_all(b).await.unwrap();
        }
        w.flush().await.unwrap();
        w.shutdown().await.unwrap();

        let text = String::from_utf8(w.inner.bytes).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 4, "{text}");
        let v0: Value = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(
            (&v0["jsonrpc"], v0.get("id"), &v0["error"]["code"], &v0["error"]["message"]),
            (&Value::from("2.0"), Some(&Value::Null), &Value::from(-32600), &Value::from("Invalid request"))
        );
        assert_eq!(&lines[1..], [with_id.trim_end(), normal.trim_end(), note.trim_end()]);
    }

    struct TestSession {
        w: DuplexStream,
        r: BufReader<DuplexStream>,
        serve: tokio::task::JoinHandle<()>,
    }

    impl TestSession {
        fn start(dir: &std::path::Path) -> Self {
            use rmcp::ServiceExt;
            let opts = crate::Options {
                data_dir: dir.to_path_buf(),
                read_only: false,
                confine: false,
                device: "cpu".into(),
                published_weights: None,
            };
            let server = crate::FoloMcp::new(std::sync::Arc::new(folo_server::MockStore::new()), None, opts);
            let (client_w, server_r) = tokio::io::duplex(64 * 1024);
            let (server_w, client_r) = tokio::io::duplex(64 * 1024);
            let serve = tokio::spawn(async move {
                let running = server.serve((server_r, ErrorIdWriter::new(server_w))).await.unwrap();
                let _ = running.waiting().await;
            });
            Self { w: client_w, r: BufReader::new(client_r), serve }
        }

        async fn rpc(&mut self, msg: &str) -> Value {
            self.w.write_all(msg.as_bytes()).await.unwrap();
            self.w.write_all(b"\n").await.unwrap();
            self.w.flush().await.unwrap();
            let mut line = String::new();
            self.r.read_line(&mut line).await.unwrap();
            serde_json::from_str(&line).unwrap()
        }

        async fn finish(self) {
            drop(self.w);
            self.serve.await.unwrap();
        }
    }

    #[tokio::test]
    async fn malformed_tool_params_return_invalid_params_over_real_rmcp_session() {
        let home = folo_test_support::TestDir::new("mcp-stdio-invalid-params");

        // 2025-11-25 session
        let mut s = TestSession::start(home.path());
        assert!(s.rpc(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"test","version":"1"}}}"#).await.get("result").is_some());
        s.w.write_all(b"{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n").await.unwrap();
        s.w.flush().await.unwrap();

        for (id, msg, want) in [
            (
                2,
                r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"folo_info","arguments":[]}}"#,
                -32602,
            ),
            (3, r#"{"jsonrpc":"2.0","id":3,"method":"resources/subscribe","params":{"uri":123}}"#, -32602),
            (
                4,
                r#"{"jsonrpc":"2.0","id":4,"method":"subscriptions/listen","params":{"notifications":"bad"}}"#,
                -32601,
            ),
            (5, r#"{"jsonrpc":"2.0","id":5,"method":"no/such_method","params":{}}"#, -32601),
        ] {
            let r = s.rpc(msg).await;
            assert_eq!((r["id"].as_i64(), r["error"]["code"].as_i64()), (Some(id), Some(want)), "{r}");
        }
        assert!(s.rpc(r#"{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"folo_info","arguments":{}}}"#).await.get("result").is_some());
        s.finish().await;

        // 2026-07-28 inline session
        let mut s = TestSession::start(home.path());
        let meta = r#""_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientInfo":{"name":"test","version":"1"},"io.modelcontextprotocol/clientCapabilities":{}}"#;
        assert!(s.rpc(&format!(r#"{{"jsonrpc":"2.0","id":9,"method":"tools/call","params":{{{meta},"name":"folo_info","arguments":{{}}}}}}"#)).await.get("result").is_some());
        for (msg, want) in [
            (format!(r#"{{"jsonrpc":"2.0","id":10,"method":"ping","params":{{{meta}}}}}"#), -32601),
            (
                format!(
                    r#"{{"jsonrpc":"2.0","id":11,"method":"resources/subscribe","params":{{{meta},"uri":123}}}}"#
                ),
                -32601,
            ),
            (
                format!(
                    r#"{{"jsonrpc":"2.0","id":12,"method":"tools/call","params":{{{meta},"name":"folo_info","arguments":[]}}}}"#
                ),
                -32602,
            ),
            (
                format!(
                    r#"{{"jsonrpc":"2.0","id":13,"method":"subscriptions/listen","params":{{{meta},"notifications":"bad"}}}}"#
                ),
                -32602,
            ),
            (
                format!(
                    r#"{{"jsonrpc":"2.0","id":15,"method":"resources/read","params":{{{meta},"uri":123}}}}"#
                ),
                -32602,
            ),
        ] {
            let r = s.rpc(&msg).await;
            assert_eq!(r["error"]["code"], want, "{r}");
        }
        assert!(
            s.rpc(&format!(r#"{{"jsonrpc":"2.0","id":14,"method":"server/discover","params":{{{meta}}}}}"#))
                .await
                .get("result")
                .is_some()
        );
        s.finish().await;
    }
}
