//! An HTTP webhook: the records of `tracker.jsonl` as POST requests.
//!
//! This is the bridge to experiment services such as W&B, MLflow, Comet or ClearML. FOLO has none of their SDKs and
//! no credentials: a small script on the same machine receives the records and forwards them with its own login.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, TrySendError, sync_channel};
use std::time::Duration;

use serde_json::Value;

use super::{EpochInfo, RunEnd, RunInfo, TrainTracker, jsonl};
use crate::error::{Error, Result};

/// Limit for connecting, for sending and for each wait on the answer.
const TIMEOUT: Duration = Duration::from_secs(3);
/// How long the end of the run waits for records that are still queued.
const DRAIN: Duration = Duration::from_secs(10);
/// Records that wait while the receiver is slow. A run has one per epoch.
const QUEUE: usize = 256;

/// A webhook address without secrets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Address {
    host: String,
    port: u16,
    path: String,
}

impl Address {
    /// Parse `http://host[:port][/path]`. The errors do not repeat the address, which might contain a secret.
    pub(super) fn parse(url: &str) -> std::result::Result<Self, String> {
        let scheme = url.get(..7).filter(|s| s.eq_ignore_ascii_case("http://"));
        let rest = scheme.map(|s| &url[s.len()..]).ok_or(
            "webhook must be an http:// address; for https, run a local bridge that forwards the records",
        )?;
        let (host, path) = rest.find('/').map_or((rest, "/"), |i| rest.split_at(i));
        if host.contains('@') || rest.contains(['?', '#']) {
            return Err(
                "webhook must not have a user, password, query or fragment: it is saved in the run's \
                        config and checkpoints"
                    .into(),
            );
        }
        if !rest.bytes().all(|b| b.is_ascii_graphic()) {
            return Err("webhook has a space, a control character or a letter outside ASCII".into());
        }
        // An IPv6 host has colons of its own inside brackets.
        let colon = host.rfind(':').filter(|&i| host.rfind(']').is_none_or(|b| i > b));
        let (name, port) = match colon {
            Some(i) => {
                let port = host[i + 1..].parse().ok().filter(|p| *p != 0);
                (&host[..i], port.ok_or("webhook has an invalid port")?)
            }
            None => (host, 80),
        };
        let bare = name.strip_prefix('[').and_then(|n| n.strip_suffix(']')).unwrap_or(name);
        if bare.is_empty() || bare.contains(['[', ']']) {
            return Err("webhook has no valid host".into());
        }
        Ok(Self { host: bare.into(), port, path: path.into() })
    }

    /// Send `body` and check for a 2xx answer. Redirects are not followed.
    fn post(&self, body: &str) -> std::io::Result<()> {
        let mut last = std::io::Error::new(std::io::ErrorKind::NotFound, "the host has no address");
        for addr in (self.host.as_str(), self.port).to_socket_addrs()? {
            match TcpStream::connect_timeout(&addr, TIMEOUT) {
                Ok(s) => return self.exchange(s, body),
                Err(e) => last = e,
            }
        }
        Err(last)
    }

    fn exchange(&self, mut stream: TcpStream, body: &str) -> std::io::Result<()> {
        stream.set_read_timeout(Some(TIMEOUT))?;
        stream.set_write_timeout(Some(TIMEOUT))?;
        let host = if self.host.contains(':') { format!("[{}]", self.host) } else { self.host.clone() };
        let request = format!(
            "POST {} HTTP/1.1\r\nHost: {host}:{}\r\nUser-Agent: folo\r\nContent-Type: application/json\r\n\
             Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
            self.path,
            self.port,
            body.len()
        );
        stream.write_all(request.as_bytes())?;
        let mut line = String::new();
        // A status line is short. Do not read without a limit from an unknown server.
        BufReader::new(stream.take(1024)).read_line(&mut line)?;
        let status = line.strip_prefix("HTTP/1.").and_then(|l| l.split_whitespace().nth(1));
        let status = status.filter(|s| s.len() == 3 && s.bytes().all(|b| b.is_ascii_digit()));
        if status.is_some_and(|s| s.starts_with('2')) {
            return Ok(());
        }
        let answer = status.map_or("no HTTP answer".into(), |s| format!("status {s}"));
        Err(std::io::Error::other(format!("the webhook gave {answer}")))
    }
}

/// Posts every record of `tracker.jsonl` as JSON from a thread of its own, so a slow or dead receiver never holds up
/// the training. A record that cannot be delivered is dropped and reported in the run's log.
pub struct WebhookTracker {
    address: Address,
    worker: Option<Worker>,
}

struct Worker {
    queue: SyncSender<Value>,
    /// The error of each failed delivery. It closes when the queue is closed and empty.
    failures: Receiver<String>,
}

impl WebhookTracker {
    /// Post to `url`, an `http://` address without a user, password or query.
    pub fn new(url: &str) -> Result<Self> {
        let address = Address::parse(url).map_err(|e| Error::Config(format!("trackers: {e}")))?;
        Ok(Self { address, worker: None })
    }

    fn worker(&mut self) -> Result<&Worker> {
        if self.worker.is_none() {
            let (queue, records) = sync_channel::<Value>(QUEUE);
            let (report, failures) = sync_channel(QUEUE);
            let address = self.address.clone();
            std::thread::Builder::new()
                .name("folo-webhook".into())
                .spawn(move || {
                    for r in records {
                        let Err(e) = address.post(&r.to_string()) else { continue };
                        // Nobody listens once the tracker is dropped, so do not try the rest of the queue.
                        if let Err(TrySendError::Disconnected(_)) = report.try_send(e.to_string()) {
                            return;
                        }
                    }
                })
                .map_err(|e| Error::Failed(format!("the webhook thread did not start: {e}")))?;
            self.worker = Some(Worker { queue, failures });
        }
        Ok(self.worker.as_ref().expect("just made"))
    }

    fn send(&mut self, record: Value) -> Result<()> {
        let worker = self.worker()?;
        let earlier = worker.failures.try_iter().last();
        match worker.queue.try_send(record) {
            Ok(()) => earlier.map_or(Ok(()), |e| Err(Error::Failed(e))),
            Err(TrySendError::Full(_)) => {
                Err(Error::Failed("the webhook is too slow; a record was dropped".into()))
            }
            Err(TrySendError::Disconnected(_)) => Err(Error::Failed("the webhook thread ended".into())),
        }
    }
}

impl TrainTracker for WebhookTracker {
    fn name(&self) -> &str {
        "webhook"
    }

    fn run_started(&mut self, run: &RunInfo) -> Result<()> {
        self.send(jsonl::started(run))
    }

    fn epoch_ended(&mut self, epoch: &EpochInfo<'_>) -> Result<()> {
        self.send(jsonl::epoch(epoch))
    }

    /// Waits until the last record is delivered, at most [`DRAIN`].
    fn run_ended(&mut self, end: &RunEnd<'_>) -> Result<()> {
        let sent = self.send(jsonl::ended(end));
        let Some(Worker { queue, failures }) = self.worker.take() else { return sent };
        drop(queue);
        let deadline = std::time::Instant::now() + DRAIN;
        let mut result = sent;
        loop {
            match failures.recv_timeout(deadline.saturating_duration_since(std::time::Instant::now())) {
                Ok(e) => result = Err(Error::Failed(e)),
                Err(RecvTimeoutError::Disconnected) => return result,
                Err(RecvTimeoutError::Timeout) => {
                    return Err(Error::Failed("the webhook did not take the last records in time".into()));
                }
            }
        }
    }
}
