//! Loopback servers and seeded benchmark fixtures shared by the store, proxy and tool tests.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use folo_server::{RealStore, Store};

/// One connection per request. Keep the body binary for multipart and forwarding tests.
pub(crate) struct Request {
    pub head: String,
    pub body: Vec<u8>,
}

impl Request {
    fn read(stream: &mut TcpStream) -> std::io::Result<Self> {
        let mut reader = BufReader::new(stream);
        let mut head = String::new();
        let mut length = 0;
        loop {
            let start = head.len();
            if reader.read_line(&mut head)? == 0 {
                return Err(std::io::ErrorKind::UnexpectedEof.into());
            }
            let line = &head[start..];
            if matches!(line, "\r\n" | "\n") {
                break;
            }
            if let Some((key, value)) = line.split_once(':')
                && key.trim().eq_ignore_ascii_case("content-length")
            {
                length = value.trim().parse().unwrap();
            }
        }
        let mut body = vec![0; length];
        reader.read_exact(&mut body)?;
        Ok(Self { head, body })
    }

    pub fn line(&self) -> &str {
        self.head.lines().next().unwrap().trim()
    }
}

pub(crate) fn send_json(stream: &mut TcpStream, status: &str, body: &str) {
    let _ = write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
}

/// A handler returns false after its last scripted response. Drop wakes accept and joins the worker.
pub(crate) struct TestHttp {
    pub url: String,
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl TestHttp {
    pub fn serve(
        timeout: Option<Duration>,
        mut handle: impl FnMut(&mut TcpStream, Request, &AtomicBool) -> bool + Send + 'static,
    ) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let done = stop.clone();
        let worker = std::thread::spawn(move || {
            for mut stream in listener.incoming().flatten() {
                if done.load(Ordering::SeqCst) {
                    break;
                }
                if timeout.is_some() {
                    stream.set_read_timeout(timeout).unwrap();
                    stream.set_write_timeout(timeout).unwrap();
                }
                let Ok(request) = Request::read(&mut stream) else { continue };
                if !handle(&mut stream, request, &done) {
                    done.store(true, Ordering::SeqCst);
                    break;
                }
            }
        });
        Self { url: format!("http://{addr}"), addr, stop, worker: Some(worker) }
    }

    pub fn cancel(&self) {
        if !self.stop.swap(true, Ordering::SeqCst) {
            let _ = TcpStream::connect_timeout(&self.addr, Duration::from_millis(200));
        }
    }

    pub fn finish(mut self) {
        self.cancel();
        self.worker.take().unwrap().join().unwrap();
    }
}

impl Drop for TestHttp {
    fn drop(&mut self) {
        if let Some(worker) = self.worker.take() {
            self.cancel();
            let result = worker.join();
            if !std::thread::panicking() {
                result.unwrap();
            }
        }
    }
}

pub(crate) fn shapes_store(home: &Path) -> (Arc<RealStore>, String) {
    let store = Arc::new(RealStore::open(home.to_path_buf()).device("cpu"));
    let ds = synth_dataset(&store, "shapes", 20, &["circle", "square"], 3);
    (store, ds.id)
}

pub(crate) fn open_entry(
    name: &str,
    predictions: Vec<folo_api::BenchPrediction>,
) -> folo_api::StartBenchEntry {
    folo_api::StartBenchEntry {
        contestant: folo_api::BenchContestantSpec::External { scored: true, open: true, predictions },
        name: Some(name.into()),
        max_images: None,
        conditions: None,
    }
}

pub(crate) fn synth_dataset(
    store: &folo_server::RealStore,
    name: &str,
    images: u64,
    classes: &[&str],
    seed: u64,
) -> folo_api::Dataset {
    store
        .create_synthetic(folo_api::SyntheticDataset {
            name: name.into(),
            images,
            classes: classes.iter().map(|c| (*c).into()).collect(),
            imgsz: 64,
            seed,
        })
        .unwrap()
}

/// Loopback `folo_server::Server` for proxy-mode tests.
pub(crate) struct LoopbackServer {
    pub url: String,
    stop: Option<tokio::sync::oneshot::Sender<()>>,
    task: Option<tokio::task::JoinHandle<std::io::Result<()>>>,
}
impl LoopbackServer {
    pub async fn start(store: Arc<dyn Store>) -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
        let task =
            tokio::spawn(folo_server::Server::new(store, Default::default()).serve(listener, async move {
                let _ = stopped.await;
            }));
        Self { url, stop: Some(stop), task: Some(task) }
    }
    pub async fn shutdown(mut self) {
        if let Some(tx) = self.stop.take() {
            let _ = tx.send(());
        }
        if let Some(task) = self.task.take() {
            task.await.unwrap().unwrap();
        }
    }
}
impl Drop for LoopbackServer {
    fn drop(&mut self) {
        if let Some(tx) = self.stop.take() {
            let _ = tx.send(());
        }
    }
}

pub(crate) struct Defer<F: FnOnce()>(pub Option<F>);
impl<F: FnOnce()> Drop for Defer<F> {
    fn drop(&mut self) {
        if let Some(f) = self.0.take() {
            f();
        }
    }
}
