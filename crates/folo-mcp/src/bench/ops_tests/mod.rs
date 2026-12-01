//! Shared benchmark test helpers (`bench_store`, `with_server`, `Forwarder`), JSONL/part parsing tests
//! (`parsing`), and multipart upload / recovery tests (`upload`).

mod parsing;
mod upload;

use std::sync::{Arc, atomic::AtomicUsize};

use super::*;

pub(super) const THREE: PartLimits = PartLimits { records: 3, boxes: 10, bytes: usize::MAX };

pub(super) fn record(image: &str, boxes: usize) -> BenchPrediction {
    let det = folo_api::BenchDetection { class: 0, score: 1.0, x1: 0.0, y1: 0.0, x2: 1.0, y2: 1.0 };
    BenchPrediction { image: image.into(), condition: None, severity: None, boxes: vec![det; boxes] }
}

pub(super) fn bench_store(home: &Path) -> (Arc<folo_server::RealStore>, String) {
    use folo_server::Store;
    let store = Arc::new(folo_server::RealStore::open(home.to_path_buf()).device("cpu"));
    let ds = store
        .create_synthetic(folo_api::SyntheticDataset {
            name: "shapes".into(),
            images: 20,
            classes: vec!["circle".into(), "square".into()],
            imgsz: 64,
            seed: 3,
        })
        .unwrap();
    let cond = folo_api::BenchPlanCondition {
        condition: "haze".into(),
        severities: vec![2],
        weight: 1.0,
        why: None,
    };
    let req = CreateBench {
        name: "shapes".into(),
        description: String::new(),
        source: folo_api::BenchSource::Dataset { dataset_id: ds.id, split: None },
        max_images: None,
        seed: 0,
        plan: Some(BenchPlan { conditions: vec![cond], rationale: None, designed_by: None }),
    };
    let bench = Benchmarks::Store(store.clone()).create_bench(req).unwrap();
    assert_eq!(bench.images, 4);
    (store, bench.id)
}

pub(super) fn with_server(name: &str, f: impl FnOnce(&str, &str, &Path)) {
    struct Guard(Option<Box<dyn FnOnce()>>);
    impl Drop for Guard {
        fn drop(&mut self) {
            if let Some(d) = self.0.take() {
                d();
            }
        }
    }
    let home = folo_test_support::TestDir::new(name);
    let (store, id) = bench_store(&home.join("server"));
    let rt = tokio::runtime::Runtime::new().unwrap();
    let listener = rt.block_on(tokio::net::TcpListener::bind("127.0.0.1:0")).unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let srv = folo_server::Server::new(store.clone(), folo_server::Options::default());
    let serving = rt.spawn(srv.serve(listener, async move {
        let _ = stopped.await;
    }));
    let _guard = Guard(Some(Box::new(move || {
        let _ = stop.send(());
        let _ = rt.block_on(serving);
        folo_server::Store::shutdown(&*store);
    })));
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
    done: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Forwarder {
    pub(super) fn new<R: Into<Fate>>(upstream: &str, hook: impl Fn(&str) -> R + Send + 'static) -> Forwarder {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let upstream = upstream.trim_start_matches("http://").to_string();
        let done = Arc::new(AtomicBool::new(false));
        let ended = done.clone();
        let thread = std::thread::spawn(move || {
            for client in listener.incoming().flatten() {
                if ended.load(Ordering::Relaxed) {
                    break;
                }
                forward(client, &upstream, &|line| hook(line).into());
            }
        });
        Forwarder { url, done, thread: Some(thread) }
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

impl Drop for Forwarder {
    fn drop(&mut self) {
        self.done.store(true, Ordering::Relaxed);
        let _ = std::net::TcpStream::connect(self.url.trim_start_matches("http://"));
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn forward(mut client: std::net::TcpStream, upstream: &str, hook: &dyn Fn(&str) -> Fate) {
    use std::io::Write;
    let t = Some(Duration::from_secs(10));
    let _ = (client.set_read_timeout(t), client.set_write_timeout(t));
    let mut reader = BufReader::new(client.try_clone().unwrap());
    let (mut head, mut length, mut first) = (Vec::new(), 0usize, String::new());
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 {
            return;
        }
        if first.is_empty() {
            first = line.clone();
        }
        if line == "\r\n" {
            break;
        }
        let lower = line.to_ascii_lowercase();
        if let Some(v) = lower.strip_prefix("content-length:") {
            length = v.trim().parse().unwrap();
        }
        if !lower.starts_with("connection:") {
            head.extend_from_slice(line.as_bytes());
        }
    }
    head.extend_from_slice(b"Connection: close\r\n\r\n");
    let mut body = vec![0; length];
    if reader.read_exact(&mut body).is_err() {
        return;
    }
    let reply = |c: &mut std::net::TcpStream, status: u16, ct: &str, payload: &str| {
        let _ = write!(
            c,
            "HTTP/1.1 {status} Test\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        );
        let _ = c.shutdown(std::net::Shutdown::Both);
    };
    let fate = hook(first.trim());
    match fate {
        Fate::Answer(s, code) => {
            return reply(
                &mut client,
                s,
                "application/json",
                &format!(r#"{{"error":{{"code":"{code}","message":"answered by the test","hint":null}}}}"#),
            );
        }
        Fate::Raw(s, text) => return reply(&mut client, s, "text/plain", text),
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
    if server.write_all(&head).is_ok() && server.write_all(&body).is_ok() {
        let mut answer = Vec::new();
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        let mut chunk = [0u8; 4096];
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

pub(super) fn whole_file(dir: &Path) -> PathBuf {
    let mut lines: Vec<String> = (1..=4).map(|i| format!(r#"{{"image":"{i}","boxes":[]}}"#)).collect();
    lines.extend((1..=4).map(|i| format!(r#"{{"image":"{i}","condition":"haze","severity":2,"boxes":[]}}"#)));
    write_jsonl(dir, "whole.jsonl", &lines)
}
