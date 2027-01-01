//! Serving latency over real loopback sockets. Run with `cargo bench -p folo-server --bench serving`; append
//! `-- sse`, `-- predict`, `-- json`, `-- images`, `-- recheck`, `-- logs`, `-- metrics`, `-- thumbs`, `-- label` or
//! `-- upload` for one section.
//!
//! It uses only the crate's public API and a plain `TcpStream` client (`TCP_NODELAY` on), so the same file measures
//! any revision. `FOLO_BENCH_MODEL` names a `.folo` file to predict with (default: an untrained folo-n at 320 px),
//! `FOLO_BENCH_DEVICE` the device (default `cpu`) and `FOLO_BENCH_IMAGES` a folder of images to predict on.

mod files;
mod history;
mod store;

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use folo_server::{MockStore, Options, RealStore, Server, Store};
use folo_test_support::TestDir;

fn main() {
    let only: Vec<String> = std::env::args().skip(1).filter(|a| !a.starts_with("--")).collect();
    let run = |name: &str| only.is_empty() || only.iter().any(|o| o == name);
    println!("folo-server serving bench (release: {})", !cfg!(debug_assertions));
    if run("sse") {
        sse();
    }
    if run("predict") {
        predict();
    }
    if run("json") {
        json();
    }
    if run("images") {
        images();
    }
    if run("recheck") {
        recheck();
    }
    if run("logs") {
        history::logs();
    }
    if run("metrics") {
        history::metrics();
    }
    if run("thumbs") {
        files::thumbs();
    }
    if run("label") {
        files::label();
    }
    if run("upload") {
        files::upload();
    }
}

/// `Server::serve` on a loopback port, on a runtime of its own.
struct Live {
    addr: SocketAddr,
    rt: Option<tokio::runtime::Runtime>,
}

impl Live {
    fn start(store: Arc<dyn Store>) -> Live {
        let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(4).enable_all().build().unwrap();
        let listener = rt.block_on(tokio::net::TcpListener::bind("127.0.0.1:0")).unwrap();
        let addr = listener.local_addr().unwrap();
        let server = Server::new(store, Options::default());
        rt.spawn(async move { server.serve(listener, std::future::pending()).await.unwrap() });
        Live { addr, rt: Some(rt) }
    }

    fn connect(&self) -> Conn {
        let s = TcpStream::connect(self.addr).unwrap();
        s.set_nodelay(true).unwrap();
        s.set_read_timeout(Some(READ_TIMEOUT)).unwrap();
        Conn { host: self.addr.to_string(), r: BufReader::with_capacity(256 * 1024, s) }
    }
}

impl Drop for Live {
    fn drop(&mut self) {
        // Wait for the server's tasks: on Windows, a folder with a file still open in it cannot be deleted.
        if let Some(rt) = self.rt.take() {
            rt.shutdown_timeout(Duration::from_secs(10));
        }
    }
}

/// Longest silence from the server before the bench gives up.
const READ_TIMEOUT: Duration = Duration::from_secs(30);

/// One keep-alive HTTP/1.1 connection.
struct Conn {
    host: String,
    r: BufReader<TcpStream>,
}

struct Answer {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Answer {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
    }
}

impl Conn {
    fn send(&mut self, method: &str, path: &str, headers: &str, body: &[u8]) {
        let head = format!(
            "{method} {path} HTTP/1.1\r\nHost: {}\r\nContent-Length: {}\r\n{headers}\r\n",
            self.host,
            body.len()
        );
        let mut msg = head.into_bytes();
        msg.extend_from_slice(body);
        self.r.get_mut().write_all(&msg).unwrap();
    }

    /// The next line, with its line ending. Panics when the server has closed the connection or says nothing for
    /// [`READ_TIMEOUT`].
    fn line(&mut self, line: &mut String) {
        line.clear();
        assert!(
            self.r.read_line(line).expect("a line from the server") > 0,
            "the server closed the connection"
        );
    }

    fn head(&mut self) -> (u16, Vec<(String, String)>) {
        let mut line = String::new();
        self.line(&mut line);
        let status = line.split(' ').nth(1).and_then(|s| s.parse().ok()).expect("a status line");
        let mut headers = Vec::new();
        loop {
            self.line(&mut line);
            let Some((k, v)) = line.trim_end().split_once(':') else { break };
            headers.push((k.to_ascii_lowercase(), v.trim().to_string()));
        }
        (status, headers)
    }

    fn call(&mut self, method: &str, path: &str, headers: &str, body: &[u8]) -> Answer {
        self.send(method, path, headers, body);
        let (status, headers) = self.head();
        let mut a = Answer { status, headers, body: Vec::new() };
        if a.header("transfer-encoding") == Some("chunked") {
            let mut line = String::new();
            loop {
                self.line(&mut line);
                let n = usize::from_str_radix(line.trim(), 16).unwrap();
                let at = a.body.len();
                a.body.resize(at + n + 2, 0);
                self.r.read_exact(&mut a.body[at..]).unwrap();
                a.body.truncate(at + n);
                if n == 0 {
                    break;
                }
            }
        } else {
            let n = a.header("content-length").map_or(0, |v| v.parse().unwrap());
            a.body.resize(n, 0);
            self.r.read_exact(&mut a.body).unwrap();
        }
        a
    }
}

/// `[p50, p90, max]` of `v` in its own unit.
fn quantiles(mut v: Vec<f64>) -> [f64; 3] {
    v.sort_by(f64::total_cmp);
    [v[v.len() / 2], v[v.len() * 9 / 10], v[v.len() - 1]]
}

fn timed(rounds: usize, mut f: impl FnMut()) -> [f64; 3] {
    f();
    let one = |f: &mut dyn FnMut()| {
        let t = Instant::now();
        f();
        t.elapsed().as_secs_f64() * 1e3
    };
    quantiles((0..rounds).map(|_| one(&mut f)).collect())
}

fn row(name: &str, [p50, p90, max]: [f64; 3], note: &str) {
    println!("  {name:<46} p50 {p50:8.3} ms   p90 {p90:8.3} ms   max {max:8.3} ms   {note}");
}

/// `GET /api/health` on an idle server, then while four clients (as many as the server has async workers) repeat `load`.
fn bystander(live: &Live, what: &str, load: &(dyn Fn(&mut Conn) + Sync)) {
    let mut c = live.connect();
    let mut health = || {
        let t = Instant::now();
        assert_eq!(c.call("GET", "/api/health", "", b"").status, 200);
        t.elapsed().as_secs_f64() * 1e3
    };
    health();
    row("health, idle server", quantiles((0..200).map(|_| health()).collect()), "");
    let done = AtomicBool::new(false);
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                let mut c = live.connect();
                while !done.load(Ordering::Relaxed) {
                    load(&mut c);
                }
            });
        }
        std::thread::sleep(Duration::from_millis(300));
        let mut lat = Vec::new();
        for _ in 0..80 {
            std::thread::sleep(Duration::from_millis(15));
            lat.push(health());
        }
        done.store(true, Ordering::Relaxed);
        row(&format!("health, {what}"), quantiles(lat), "");
    });
}

/// Time from a trainer's `send` to the subscriber's read, for live events that come in close groups (a step's metrics,
/// a log line, the epoch's results).
fn sse() {
    println!("sse: publish -> read latency of a live event");
    let store = Arc::new(store::Events::new());
    let live = Live::start(store.clone());
    for (per_burst, gap_us) in [(1usize, 0u64), (4, 200), (4, 2000)] {
        let mut c = live.connect();
        c.send("GET", "/api/runs/run_bench/events", "Accept: text/event-stream\r\n", b"");
        assert_eq!(c.head().0, 200);
        // Keep-alive comments end a silence without ending the wait, hence a deadline for the whole stream.
        let deadline = Instant::now() + Duration::from_secs(60);
        let mut line = String::new();
        while !line.starts_with("event: status") {
            assert!(Instant::now() < deadline, "no first event");
            c.line(&mut line);
        }
        std::thread::sleep(Duration::from_millis(50));
        let (epoch, bursts) = (Instant::now(), 60usize);
        let events = store.clone();
        let publisher = std::thread::spawn(move || {
            for _ in 0..bursts {
                for _ in 0..per_burst {
                    events.publish(epoch.elapsed().as_nanos() as u64);
                    let t = Instant::now();
                    while (t.elapsed().as_micros() as u64) < gap_us {
                        std::hint::spin_loop();
                    }
                }
                std::thread::sleep(Duration::from_millis(60));
            }
        });
        let mut lat = Vec::new();
        while lat.len() < bursts * per_burst {
            assert!(Instant::now() < deadline, "{} of {} events", lat.len(), bursts * per_burst);
            c.line(&mut line);
            if let Some(at) = line.strip_prefix("data: {\"step\":").and_then(|s| s.split(',').next()) {
                lat.push((epoch.elapsed().as_nanos() as u64 - at.parse::<u64>().unwrap()) as f64 / 1e6);
            }
        }
        publisher.join().unwrap();
        row(&format!("{per_burst} event(s), {gap_us} us apart"), quantiles(lat), "");
    }
}

fn photo(w: u32, h: u32) -> image::RgbImage {
    let mut s = 0x9E37_79B9u32;
    image::RgbImage::from_fn(w, h, |x, y| {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        let n = (s & 15) as u8;
        let v = |f: f32, p: u32| {
            ((((x + p) as f32 * f).sin() * ((y + p) as f32 * f * 0.7).cos() + 1.0) * 110.0) as u8
        };
        image::Rgb([v(0.011, 0) + n, v(0.023, 40) + n, v(0.007, 90) + n])
    })
}

fn encoded(img: &image::RgbImage, format: image::ImageFormat) -> Vec<u8> {
    let mut out = std::io::Cursor::new(Vec::new());
    if format == image::ImageFormat::Jpeg {
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 92).encode_image(img).unwrap();
    } else {
        img.write_to(&mut out, format).unwrap();
    }
    out.into_inner()
}

fn save_model(home: &Path) -> String {
    let path = home.join("models").join("bench.folo");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    match std::env::var_os("FOLO_BENCH_MODEL") {
        Some(from) => drop(std::fs::copy(from, &path).unwrap()),
        None => {
            let mut m = folo_vision::FoloModel::with_rng(
                folo_nn::io::ModelConfig::new("n", 1).unwrap(),
                &mut folo_core::rng::Rng::seed(1),
            )
            .unwrap();
            m.set_classes(vec!["thing".into()]).unwrap();
            m.set_imgsz(320);
            m.save(&path).unwrap();
        }
    }
    let store = RealStore::open(home.to_path_buf());
    store.list_models().unwrap()[0].id.clone()
}

/// Files to predict on by name: those in the folder `FOLO_BENCH_IMAGES`, else made ones.
fn uploads() -> Vec<(String, Vec<u8>)> {
    if let Some(dir) = std::env::var_os("FOLO_BENCH_IMAGES") {
        let mut paths: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
        paths.sort();
        let name = |p: &Path| p.file_name().unwrap().to_string_lossy().into_owned();
        return paths.iter().map(|p| (name(p), std::fs::read(p).unwrap())).collect();
    }
    let (vga, hd, uhd) = (photo(640, 480), photo(1920, 1080), photo(3840, 2160));
    let (jpeg, bmp) = (image::ImageFormat::Jpeg, image::ImageFormat::Bmp);
    [
        ("640x480 JPEG", encoded(&vga, jpeg)),
        ("1080p JPEG", encoded(&hd, jpeg)),
        ("1080p BMP", encoded(&hd, bmp)),
        ("4K JPEG", encoded(&uhd, jpeg)),
        ("4K BMP", encoded(&uhd, bmp)),
    ]
    .map(|(name, file)| (name.to_string(), file))
    .into()
}

/// `POST /api/predict` with an uploaded file, from one client and from four at once. "around the engine" is the wall
/// time less the response's own `timing.total_ms` (decode, preprocess, forward, post-process): sockets, multipart,
/// hand-off and JSON.
fn predict() {
    println!("predict: multipart upload -> boxes");
    let dir = TestDir::new("bench-serving-predict");
    let model = save_model(&dir);
    let device = std::env::var("FOLO_BENCH_DEVICE").unwrap_or_else(|_| "cpu".into());
    let live = Live::start(Arc::new(RealStore::open(dir.to_path_buf()).device(&device)));
    for (name, file) in &uploads() {
        let mut body = format!(
            "--XBOUNDX\r\nContent-Disposition: form-data; name=\"model_id\"\r\n\r\n{model}\r\n--XBOUNDX\r\n\
             Content-Disposition: form-data; name=\"image\"; filename=\"f\"\r\nContent-Type: application/octet-stream\r\n\r\n"
        )
        .into_bytes();
        body.extend_from_slice(file);
        body.extend_from_slice(b"\r\n--XBOUNDX--\r\n");
        // The wall time and the part of it around the engine, in ms.
        let request = |c: &mut Conn| {
            let t = Instant::now();
            let headers = "Content-Type: multipart/form-data; boundary=XBOUNDX\r\n";
            let a = c.call("POST", "/api/predict", headers, &body);
            let ms = t.elapsed().as_secs_f64() * 1e3;
            assert_eq!(a.status, 200, "{}", String::from_utf8_lossy(&a.body));
            let v: serde_json::Value = serde_json::from_slice(&a.body).unwrap();
            (ms, ms - v["timing"]["total_ms"].as_f64().unwrap())
        };
        for (clients, rounds) in [(1, 100), (4, 50)] {
            let start = std::sync::Barrier::new(clients);
            let client = || {
                let mut c = live.connect();
                for _ in 0..4 {
                    request(&mut c);
                }
                start.wait();
                let t = Instant::now();
                let times: Vec<_> = (0..rounds).map(|_| request(&mut c)).collect();
                (times, t.elapsed().as_secs_f64())
            };
            let done: Vec<_> = std::thread::scope(|s| {
                let all: Vec<_> = (0..clients).map(|_| s.spawn(client)).collect();
                all.into_iter().map(|c| c.join().unwrap()).collect()
            });
            let rate: f64 = done.iter().map(|(times, secs)| times.len() as f64 / secs).sum();
            let (mut wall, mut around): (Vec<f64>, Vec<f64>) = done.into_iter().flat_map(|(t, _)| t).unzip();
            wall.sort_by(f64::total_cmp);
            around.sort_by(f64::total_cmp);
            println!(
                "  {name:<20} {:4.1} MB  {clients} client(s)   p50 {:7.2} ms   p95 {:7.2} ms   {rate:6.1}/s   around the \
                 engine p50 {:6.2} ms",
                file.len() as f64 / 1e6,
                wall[wall.len() / 2],
                wall[wall.len() * 95 / 100],
                around[around.len() / 2],
            );
        }
    }
}

/// JSON answers a browser asks for with `Accept-Encoding: gzip`.
fn json() {
    println!("json: answers as a browser asks for them");
    let live = Live::start(Arc::new(MockStore::new()));
    let mut c = live.connect();
    let a = c.call("GET", "/api/datasets", "", b"");
    let v: serde_json::Value = serde_json::from_slice(&a.body).unwrap();
    let id = v["datasets"][0]["id"].as_str().unwrap();
    for path in [
        format!("/api/datasets/{id}/images?limit=1000"),
        "/api/runs/run_1a01/metrics".to_string(),
        "/api/runs/run_1a01/samples".to_string(),
        "/api/models".to_string(),
    ] {
        let plain = c.call("GET", &path, "", b"");
        for (how, headers) in [("identity", ""), ("gzip", "Accept-Encoding: gzip, deflate\r\n")] {
            let mut size = 0;
            let t = timed(40, || {
                let a = c.call("GET", &path, headers, b"");
                assert_eq!(a.status, 200);
                size = a.body.len();
            });
            let name = path.split('?').next().unwrap().trim_start_matches("/api/");
            row(&format!("{name} {how}"), t, &format!("{size} of {} bytes", plain.body.len()));
        }
    }
}

fn dataset(dir: &Path, images: usize, file: &[u8]) {
    for part in ["images/train", "labels/train", "images/val", "labels/val"] {
        std::fs::create_dir_all(dir.join(part)).unwrap();
    }
    for i in 0..images {
        let split = if i % 10 == 0 { "val" } else { "train" };
        std::fs::write(dir.join(format!("images/{split}/{i:06}.jpg")), file).unwrap();
        std::fs::write(dir.join(format!("labels/{split}/{i:06}.txt")), "0 0.5 0.5 0.2 0.2\n").unwrap();
    }
    std::fs::write(dir.join("data.yaml"), "train: images/train\nval: images/val\nnames: [thing]\n").unwrap();
}

fn register(c: &mut Conn, path: &Path) -> String {
    let body = serde_json::json!({ "path": path }).to_string();
    let a = c.call("POST", "/api/datasets", "Content-Type: application/json\r\n", body.as_bytes());
    assert_eq!(a.status, 201, "{}", String::from_utf8_lossy(&a.body));
    serde_json::from_slice::<serde_json::Value>(&a.body).unwrap()["id"].as_str().unwrap().to_string()
}

/// Dataset images: the file itself, a revalidation of it, and a cached thumbnail.
fn images() {
    println!("images: dataset images");
    let dir = TestDir::new("bench-serving-images");
    let file = encoded(&photo(3840, 2160), image::ImageFormat::Jpeg);
    dataset(&dir.join("data"), 4, &file);
    let live = Live::start(Arc::new(RealStore::open(dir.join("home"))));
    let mut c = live.connect();
    let id = register(&mut c, &dir.join("data"));
    let path = format!("/api/datasets/{id}/images/0");
    let etag = c.call("GET", &path, "", b"").header("etag").unwrap().to_string();
    let size = format!("{:.1} MB", file.len() as f64 / 1e6);
    row("full file", timed(40, || assert_eq!(c.call("GET", &path, "", b"").status, 200)), &size);
    let inm = format!("If-None-Match: {etag}\r\n");
    row("full file, 304", timed(40, || assert_eq!(c.call("GET", &path, &inm, b"").status, 304)), &size);
    let thumb = format!("{path}?thumb=256");
    row("thumbnail, cached", timed(100, || assert_eq!(c.call("GET", &thumb, "", b"").status, 200)), "");
}

/// A page of a large dataset when its folder is due for a re-check (every `RECHECK_EVERY` = 5 s in production).
fn recheck() {
    println!("recheck: a page of images whose dataset folder is due for a re-check");
    let dir = TestDir::new("bench-serving-recheck");
    let file = encoded(&photo(64, 64), image::ImageFormat::Jpeg);
    for n in [1000usize, 10_000] {
        let (data, home) = (dir.join(format!("d{n}")), dir.join(format!("home{n}")));
        dataset(&data, n, &file);
        let live = Live::start(Arc::new(RealStore::open(home).recheck_every(Duration::ZERO)));
        let mut c = live.connect();
        let id = register(&mut c, &data);
        let path = format!("/api/datasets/{id}/images?limit=50");
        row(&format!("{n} images"), timed(11, || assert_eq!(c.call("GET", &path, "", b"").status, 200)), "");
    }
}
