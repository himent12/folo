//! What one client or one busy pool may cost the others. A test binary of its own: it counts the process's allocations
//! and fills the global rayon pool.

use std::alloc::{GlobalAlloc, Layout, System};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use folo_server::{Fingerprint, MockStore, Options, Server};
use folo_test_support::TestDir;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
/// The tests share the process they measure.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

struct Counting;

// SAFETY: every call is passed on to `System` unchanged; the default `realloc` and `alloc_zeroed` go through these two.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        PEAK.fetch_max(LIVE.fetch_add(layout.size(), Relaxed) + layout.size(), Relaxed);
        // SAFETY: the caller's contract is `System`'s.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Relaxed);
        // SAFETY: as above; `ptr` came from `System.alloc`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

const MIB: usize = 1 << 20;

/// Long enough for a busy CI machine; only a failure waits this long.
const PATIENCE: Duration = Duration::from_secs(60);

#[test]
fn stalled_uploads_hold_what_they_sent_not_what_they_declared() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let listener = rt.block_on(tokio::net::TcpListener::bind("127.0.0.1:0")).unwrap();
    let addr = listener.local_addr().unwrap();
    let server = Server::new(Arc::new(MockStore::new()), Options::default());
    rt.spawn(async move { server.serve(listener, std::future::pending()).await.unwrap() });
    let healthy = || {
        let mut c = TcpStream::connect(addr).unwrap();
        c.set_read_timeout(Some(PATIENCE)).unwrap();
        write!(c, "GET /api/health HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n").unwrap();
        let mut answer = String::new();
        c.read_to_string(&mut answer).unwrap();
        assert!(answer.starts_with("HTTP/1.1 200"), "{answer}");
    };
    healthy();

    let before = LIVE.load(Relaxed);
    PEAK.store(before, Relaxed);
    let (clients, declared, sent) = (16, 32 * MIB, 64 * 1024);
    let stalled: Vec<TcpStream> = (0..clients)
        .map(|_| {
            let mut c = TcpStream::connect(addr).unwrap();
            write!(
                c,
                "POST /api/predict HTTP/1.1\r\nHost: {addr}\r\nContent-Length: {declared}\r\n\
                 Content-Type: multipart/form-data; boundary=B\r\n\r\n--B\r\n\
                 Content-Disposition: form-data; name=\"image\"; filename=\"f\"\r\n\r\n"
            )
            .unwrap();
            c.write_all(&vec![7; sent]).unwrap();
            c
        })
        .collect();
    let until = Instant::now() + PATIENCE;
    while PEAK.load(Relaxed) < before + clients * sent {
        assert!(Instant::now() < until, "the server has not read the uploads");
        std::thread::sleep(Duration::from_millis(20));
    }
    // Time for the last clients' data, and for anything the server would reserve for them.
    std::thread::sleep(Duration::from_secs(1));
    let peak = PEAK.load(Relaxed) - before;
    assert!(peak < 16 * MIB, "{clients} stalled uploads of {sent} bytes took {} MiB", peak / MIB);
    healthy();

    drop(stalled);
    let until = Instant::now() + PATIENCE;
    while LIVE.load(Relaxed) > before + 2 * MIB {
        assert!(Instant::now() < until, "{} bytes left behind", LIVE.load(Relaxed) - before);
        std::thread::sleep(Duration::from_millis(20));
    }
    rt.shutdown_timeout(Duration::from_secs(10));
}

/// CPU inference and indexing keep the global pool busy for long stretches; a page of images checks its dataset
/// meanwhile.
#[test]
fn dataset_checks_do_not_wait_for_the_global_rayon_pool() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TestDir::new("serving-limits-probe");
    let files = 300;
    for i in 0..files {
        std::fs::write(dir.join(format!("{i:03}.txt")), "x").unwrap();
    }
    let _ = rayon::ThreadPoolBuilder::new().num_threads(2).build_global();
    let (taken, started) = mpsc::channel();
    let mut release = Vec::new();
    for _ in 0..rayon::current_num_threads() {
        let (free, blocked) = mpsc::channel::<()>();
        let taken = taken.clone();
        rayon::spawn(move || {
            taken.send(()).unwrap();
            let _ = blocked.recv();
        });
        release.push(free);
    }
    for _ in &release {
        started.recv_timeout(PATIENCE).unwrap();
    }
    let (done, result) = mpsc::channel();
    let root = dir.to_path_buf();
    let check = std::thread::spawn(move || done.send(Fingerprint::of(&[root], &[])));
    let got = result.recv_timeout(PATIENCE);
    drop(release);
    check.join().unwrap().unwrap();
    assert_eq!(got.expect("the check waited for the global pool").files, files);
}
