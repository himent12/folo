//! Test support: a scripted HTTP server for the providers' tests (one thread on a loopback port, the answers given
//! in order, an unscripted request answered `599`, every request recorded), shared assertion helpers, and a syntax
//! check of bash scripts.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use folo_test_support::ChildGuard;

use crate::{Error, ErrorKind, LaunchSpec, Values};

/// Builds [`Values`] from `(key, value)` pairs.
pub fn values(pairs: &[(&str, &str)]) -> Values {
    Values::from(pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect::<BTreeMap<_, _>>())
}

/// Builds an `authorized_user` ADC JSON payload for tests.
pub fn adc_json(client_id: &str, client_secret: &str, refresh: &str, extra: &str) -> String {
    format!(
        r#"{{"type":"authorized_user","client_id":"{client_id}","client_secret":"{client_secret}","refresh_token":"{refresh}"{extra}}}"#
    )
}

/// Scripted OAuth2 token response for `token`.
pub fn oauth_ok(token: &str) -> Answer {
    Answer::json(200, format!(r#"{{"access_token":"{token}","expires_in":3600}}"#))
}

/// Builds a [`LaunchSpec`] for provider unit tests.
pub fn launch_spec(name: &str, offer_id: &str, disk_gb: u32, token: &str, base_url: &str) -> LaunchSpec {
    LaunchSpec {
        name: name.into(),
        offer_id: offer_id.into(),
        disk_gb,
        token: token.into(),
        lifetime_s: 3600,
        worker_base_url: base_url.into(),
    }
}

/// Asserts `e` has `kind`, contains `part`, and leaks none of `secrets` in `message` or `{e:?}`.
pub fn assert_error(e: &Error, kind: ErrorKind, part: &str, secrets: &[&str]) {
    assert_eq!(e.kind, kind, "{e:?}");
    assert!(e.message.contains(part), "`{part}` not in: {}", e.message);
    let dbg = format!("{e:?}");
    for s in secrets {
        assert!(!e.message.contains(s) && !dbg.contains(s), "leaked secret in {dbg}");
    }
}

/// `s` with every character as a JSON `\uXXXX` escape: the same string to a JSON reader, other bytes.
pub fn escaped(s: &str) -> String {
    s.chars().map(|c| format!("\\u{:04x}", c as u32)).collect()
}

/// One scripted answer.
#[derive(Clone, Debug)]
pub struct Answer {
    status: u16,
    headers: Vec<(String, String)>,
    body: String,
}

impl Answer {
    pub fn json(status: u16, body: impl Into<String>) -> Answer {
        Answer {
            status,
            headers: vec![("Content-Type".into(), "application/json".into())],
            body: body.into(),
        }
    }

    pub fn empty(status: u16) -> Answer {
        Answer { status, headers: Vec::new(), body: String::new() }
    }

    pub fn header(mut self, name: &str, value: &str) -> Answer {
        self.headers.push((name.into(), value.into()));
        self
    }
}

/// A request the fixture got.
#[derive(Clone, Debug)]
pub struct Request {
    pub method: String,
    pub path: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Request {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(n, _)| n == name).map(|(_, v)| v.as_str())
    }

    pub fn json(&self) -> serde_json::Value {
        serde_json::from_slice(&self.body).unwrap()
    }
}

/// The server; it stops when dropped.
pub struct Fixture {
    addr: SocketAddr,
    requests: Arc<Mutex<Vec<Request>>>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Fixture {
    /// Serves `answers`, one per request, in order.
    pub fn serve(answers: Vec<Answer>) -> Fixture {
        let queue = Mutex::new(answers.into_iter());
        Self::spawn(false, move |_| {
            Some(
                queue
                    .lock()
                    .unwrap()
                    .next()
                    .unwrap_or_else(|| Answer::json(599, r#"{"detail":"no answer scripted"}"#)),
            )
        })
    }

    /// Serves requests concurrently (one thread per connection), routing each [`Request`] through `handler`.
    pub fn serve_concurrent(handler: impl Fn(&Request) -> Answer + Send + Sync + 'static) -> Fixture {
        Self::spawn(true, move |r| Some(handler(r)))
    }

    /// Reads each request and closes the connection without an answer.
    pub fn hang_up() -> Fixture {
        Self::spawn(false, |_| None)
    }

    fn spawn(
        concurrent: bool,
        handler: impl Fn(&Request) -> Option<Answer> + Send + Sync + 'static,
    ) -> Fixture {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let requests = Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let handler = Arc::new(handler);
        let thread = {
            let (requests, stop) = (requests.clone(), stop.clone());
            std::thread::spawn(move || {
                let mut workers = Vec::new();
                for stream in listener.incoming() {
                    if stop.load(Ordering::SeqCst) {
                        break;
                    }
                    let Ok(mut stream) = stream else { continue };
                    let (requests, handler) = (requests.clone(), handler.clone());
                    let mut handle = move || {
                        let Some(req) = read_request(&stream) else { return };
                        let answer = handler(&req);
                        requests.lock().unwrap().push(req);
                        if let Some(a) = answer {
                            write_answer(&mut stream, &a);
                        }
                    };
                    if concurrent {
                        workers.push(std::thread::spawn(handle));
                    } else {
                        handle();
                    }
                }
                for w in workers {
                    let _ = w.join();
                }
            })
        };
        Fixture { addr, requests, stop, thread: Some(thread) }
    }

    pub fn base(&self) -> String {
        format!("http://{}", self.addr)
    }

    pub fn url(&self, path: &str) -> String {
        format!("{}{path}", self.base())
    }

    pub fn requests(&self) -> Vec<Request> {
        self.requests.lock().unwrap().clone()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect_timeout(&self.addr, Duration::from_secs(1));
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// What `bash -n` (parse only) says of `script`: `Err` with its complaint; `None` when no GNU bash runs here.
pub fn bash_syntax(script: &str) -> Option<Result<(), String>> {
    let version = Command::new("bash").arg("--version").output().ok()?;
    if !(version.status.success() && String::from_utf8_lossy(&version.stdout).contains("GNU bash")) {
        return None;
    }
    let child = Command::new("bash")
        .arg("-n")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .ok()?;
    let mut child = ChildGuard::new(child);
    child.stdin.take().unwrap().write_all(script.as_bytes()).unwrap();
    let mut complaint = String::new();
    child.stderr.as_mut().unwrap().read_to_string(&mut complaint).unwrap();
    Some(if child.wait().unwrap().success() { Ok(()) } else { Err(complaint) })
}

fn read_request(stream: &TcpStream) -> Option<Request> {
    stream.set_read_timeout(Some(Duration::from_secs(5))).ok()?;
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    reader.read_line(&mut line).ok()?;
    let mut parts = line.split_whitespace();
    let (method, path) = (parts.next()?.to_string(), parts.next()?.to_string());
    let mut headers = Vec::new();
    loop {
        line.clear();
        reader.read_line(&mut line).ok()?;
        let trimmed = line.trim_end();
        if trimmed.is_empty() {
            break;
        }
        let (name, value) = trimmed.split_once(':')?;
        headers.push((name.trim().to_ascii_lowercase(), value.trim().to_string()));
    }
    let length = headers.iter().find(|(n, _)| n == "content-length").and_then(|(_, v)| v.parse().ok());
    let mut body = vec![0; length.unwrap_or(0)];
    reader.read_exact(&mut body).ok()?;
    Some(Request { method, path, headers, body })
}

/// Writes an HTTP/1.1 response for `answer` to `stream` and flushes it.
pub fn write_answer(stream: &mut TcpStream, answer: &Answer) {
    use std::fmt::Write as _;
    let mut head = format!("HTTP/1.1 {} Fixture\r\nConnection: close\r\n", answer.status);
    for (name, value) in &answer.headers {
        let _ = write!(head, "{name}: {value}\r\n");
    }
    let _ = write!(head, "Content-Length: {}\r\n\r\n", answer.body.len());
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(answer.body.as_bytes());
    let _ = stream.flush();
}
