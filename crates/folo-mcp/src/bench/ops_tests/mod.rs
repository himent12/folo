//! Shared benchmark test helpers (`bench_store`, `with_server`, `Forwarder`), JSONL/part parsing tests
//! (`parsing`), and multipart upload / recovery tests (`upload`).

mod parsing;
mod upload;

use std::sync::{Arc, atomic::AtomicUsize};

use super::*;
use crate::test_support::{Defer, LoopbackServer, Request, TestHttp, open_entry, shapes_store};

pub(super) const THREE: PartLimits = PartLimits { records: 3, boxes: 10, bytes: usize::MAX };

pub(super) fn record(image: &str, boxes: usize) -> BenchPrediction {
    let det = folo_api::BenchDetection { class: 0, score: 1.0, x1: 0.0, y1: 0.0, x2: 1.0, y2: 1.0 };
    BenchPrediction { image: image.into(), condition: None, severity: None, boxes: vec![det; boxes] }
}

pub(super) fn bench_store(home: &Path) -> (Arc<folo_server::RealStore>, String) {
    let (store, dataset_id) = shapes_store(home);
    let cond = folo_api::BenchPlanCondition {
        condition: "haze".into(),
        severities: vec![2],
        weight: 1.0,
        why: None,
    };
    let req = CreateBench {
        name: "shapes".into(),
        description: String::new(),
        source: folo_api::BenchSource::Dataset { dataset_id, split: None },
        max_images: None,
        seed: 0,
        plan: Some(BenchPlan { conditions: vec![cond], rationale: None, designed_by: None }),
    };
    let bench = Benchmarks::Store(store.clone()).create_bench(req).unwrap();
    assert_eq!(bench.images, 4);
    (store, bench.id)
}

pub(super) fn with_server(name: &str, f: impl FnOnce(&str, &str, &Path)) {
    let home = folo_test_support::TestDir::new(name);
    let (store, id) = bench_store(&home.join("server"));
    let rt = tokio::runtime::Runtime::new().unwrap();
    let srv = rt.block_on(LoopbackServer::start(store.clone()));
    let url = srv.url.clone();
    let _guard = Defer(Some(|| {
        rt.block_on(srv.shutdown());
        folo_server::Store::shutdown(&*store);
    }));
    f(&url, &id, home.path());
}

pub(super) fn http(url: &str) -> Benchmarks {
    Benchmarks::Http(Arc::new(crate::proxy::HttpStore::new(url, None)))
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Fate {
    Pass,
    LoseAnswer,
    Never,
    Answer(u16, &'static str),
    Raw(u16, &'static str),
}
impl From<bool> for Fate {
    fn from(lose: bool) -> Fate {
        if lose { Fate::LoseAnswer } else { Fate::Pass }
    }
}

pub(super) fn starts_entry(l: &str) -> bool {
    l.starts_with("POST") && (l.contains("/entries ") || l.contains("/entries?"))
}
pub(super) fn stops_entry(l: &str) -> bool {
    l.starts_with("POST") && (l.contains("/stop ") || l.contains("/stop?"))
}
pub(super) fn finishes_entry(l: &str) -> bool {
    l.starts_with("POST") && l.contains("/finish ")
}
pub(super) fn reads_entry(l: &str) -> bool {
    l.starts_with("GET") && l.contains("/entries/")
}
pub(super) fn entry_id_from_line(l: &str, has_action: bool) -> &str {
    l.split(' ').nth(1).unwrap().split('?').next().unwrap().rsplit('/').nth(usize::from(has_action)).unwrap()
}

pub(super) struct Forwarder {
    pub(super) url: String,
    _server: TestHttp,
}

impl Forwarder {
    pub(super) fn new<R: Into<Fate>>(upstream: &str, hook: impl Fn(&str) -> R + Send + 'static) -> Forwarder {
        let upstream = upstream.trim_start_matches("http://").to_string();
        let server = TestHttp::serve(Some(Duration::from_secs(10)), move |client, request, _| {
            let fate = hook(request.line()).into();
            forward(client, request, &upstream, fate);
            true
        });
        Forwarder { url: server.url.clone(), _server: server }
    }

    pub(super) fn counting<R: Into<Fate>>(
        upstream: &str,
        hook: impl Fn(&str) -> R + Send + 'static,
    ) -> (Forwarder, Arc<AtomicUsize>) {
        let removals = Arc::new(AtomicUsize::new(0));
        let seen = removals.clone();
        let via = Forwarder::new(upstream, move |line| {
            if line.starts_with("DELETE") || stops_entry(line) {
                seen.fetch_add(1, Ordering::Relaxed);
            }
            hook(line)
        });
        (via, removals)
    }
}

fn forward(client: &mut std::net::TcpStream, request: Request, upstream: &str, fate: Fate) {
    use std::io::Write;
    let t = Some(Duration::from_secs(10));
    let mut head = Vec::new();
    for line in request.head.lines() {
        if !line.is_empty() && !line.to_ascii_lowercase().starts_with("connection:") {
            head.extend_from_slice(line.as_bytes());
            head.extend_from_slice(b"\r\n");
        }
    }
    head.extend_from_slice(b"Connection: close\r\n\r\n");
    let reply = |c: &mut std::net::TcpStream, status: u16, ct: &str, payload: &str| {
        let _ = write!(
            c,
            "HTTP/1.1 {status} Test\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        );
        let _ = c.shutdown(std::net::Shutdown::Both);
    };
    match fate {
        Fate::Answer(s, code) => {
            return reply(
                client,
                s,
                "application/json",
                &format!(r#"{{"error":{{"code":"{code}","message":"answered by the test","hint":null}}}}"#),
            );
        }
        Fate::Raw(s, text) => return reply(client, s, "text/plain", text),
        Fate::Never => {
            let _ = client.shutdown(std::net::Shutdown::Both);
            return;
        }
        Fate::Pass | Fate::LoseAnswer => {}
    }
    let Ok(mut server) = std::net::TcpStream::connect(upstream) else {
        let _ = client.shutdown(std::net::Shutdown::Both);
        return;
    };
    let _ = (server.set_read_timeout(t), server.set_write_timeout(t));
    if server.write_all(&head).is_ok() && server.write_all(&request.body).is_ok() {
        let (mut answer, deadline, mut chunk) =
            (Vec::new(), std::time::Instant::now() + Duration::from_secs(10), [0u8; 4096]);
        let ok = loop {
            let Some(rem) =
                deadline.checked_duration_since(std::time::Instant::now()).filter(|d| !d.is_zero())
            else {
                break false;
            };
            let _ = server.set_read_timeout(Some(rem));
            match server.read(&mut chunk) {
                Ok(0) => break true,
                Ok(n) => answer.extend_from_slice(&chunk[..n]),
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => break false,
            }
        };
        if ok && fate == Fate::Pass {
            let _ = client.write_all(&answer);
        }
    }
    let _ = client.shutdown(std::net::Shutdown::Both);
}

pub(super) fn write_jsonl(dir: &Path, name: &str, lines: &[String]) -> PathBuf {
    let file = dir.join(name);
    std::fs::write(&file, lines.join("\n")).unwrap();
    file
}

pub(super) fn prediction_file(dir: &Path, name: &str, last_haze: &str) -> PathBuf {
    let mut lines: Vec<_> = (1..=4).map(|i| format!(r#"{{"image":"{i}","boxes":[]}}"#)).collect();
    lines.extend(
        ["1", "2", "3", last_haze]
            .map(|i| format!(r#"{{"image":"{i}","condition":"haze","severity":2,"boxes":[]}}"#)),
    );
    write_jsonl(dir, name, &lines)
}

pub(super) fn whole_file(dir: &Path) -> PathBuf {
    prediction_file(dir, "whole.jsonl", "4")
}
