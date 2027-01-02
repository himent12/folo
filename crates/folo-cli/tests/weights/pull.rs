//! `folo weights pull` against a release server on loopback (`FOLO_WEIGHTS_BASE_URL`): HTTPS download + redirect,
//! checksum/cut/status/network error handling, retry recovery, atomic `--force`, and `gh` fallback.

use std::collections::{HashMap, VecDeque};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
#[cfg(unix)]
use std::process::Command;
use std::sync::{Arc, Mutex, OnceLock};

use folo_test_support::TestDir;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::common::{Cli, assert_match, s, save_tiny_model, vs};

const NAME: &str = "folo-n";
const ASSET: &str = "/models-v2/folo-n.folo";
const SUMS: &str = "/models-v2/SHA256SUMS";
const NO_GH: &str = "folo-test-no-such-gh";

fn model() -> &'static (Arc<Vec<u8>>, String) {
    static MODEL: OnceLock<(Arc<Vec<u8>>, String)> = OnceLock::new();
    MODEL.get_or_init(|| {
        let dir = TestDir::new("weights-model");
        let path = dir.join("m.folo");
        save_tiny_model(&path, &["cat", "dog"], None, 7);
        let bytes = std::fs::read(&path).unwrap();
        let sha = Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
        (Arc::new(bytes), sha)
    })
}

fn sums_of(sha: &str) -> Answer {
    Answer::Ok(Arc::new(format!("{sha}  folo-n.folo\n0000  other.folo\n").into_bytes()))
}

#[derive(Clone)]
enum Answer {
    Ok(Arc<Vec<u8>>),
    Redirect(String),
    Status(u16),
    Cut(Arc<Vec<u8>>),
}

struct Server {
    base: String,
    requests: Arc<Mutex<Vec<String>>>,
}

impl Server {
    fn start(routes: impl FnOnce(&str) -> Vec<(String, Answer)>) -> Server {
        Self::start_seq(|base| routes(base).into_iter().map(|(p, a)| (p, vec![a])).collect())
    }
    fn start_seq(routes: impl FnOnce(&str) -> Vec<(String, Vec<Answer>)>) -> Server {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let mut queues: HashMap<String, VecDeque<Answer>> =
            routes(&base).into_iter().map(|(p, a)| (p, VecDeque::from(a))).collect();
        let requests = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&requests);
        std::thread::spawn(move || {
            for mut s in listener.incoming().flatten() {
                let (mut head, mut b) = (Vec::new(), [0u8; 1]);
                while !head.ends_with(b"\r\n\r\n") && matches!(s.read(&mut b), Ok(1)) {
                    head.push(b[0]);
                }
                let head = String::from_utf8_lossy(&head).into_owned();
                let path = head.split_whitespace().nth(1).unwrap_or_default().to_string();
                log.lock().unwrap().push(head);
                let ans = queues
                    .get_mut(&path)
                    .and_then(|q| if q.len() > 1 { q.pop_front() } else { q.front().cloned() })
                    .unwrap_or(Answer::Status(404));
                let _ = respond(&mut s, &ans);
            }
        });
        Server { base, requests }
    }
    fn paths(&self) -> Vec<String> {
        let reqs = self.requests.lock().unwrap();
        reqs.iter().map(|h| h.split_whitespace().nth(1).unwrap_or_default().into()).collect()
    }
}

fn respond(s: &mut TcpStream, answer: &Answer) -> std::io::Result<()> {
    let (status, extra, body, announced): (&str, String, &[u8], usize) = match answer {
        Answer::Ok(b) => ("200 OK", String::new(), b, b.len()),
        Answer::Redirect(to) => ("302 Found", format!("Location: {to}\r\n"), b"", 0),
        Answer::Status(404) => ("404 Not Found", String::new(), b"Not Found", 9),
        Answer::Status(c) => (
            match *c {
                400 => "400 Bad Request",
                429 => "429 Too Many Requests",
                502 => "502 Bad Gateway",
                503 => "503 Service Unavailable",
                _ => "500 Error",
            },
            String::new(),
            b"",
            0,
        ),
        Answer::Cut(b) => ("200 OK", String::new(), &b[..b.len() / 2], b.len()),
    };
    write!(s, "HTTP/1.1 {status}\r\n{extra}Content-Length: {announced}\r\nConnection: close\r\n\r\n")?;
    s.write_all(body)?;
    s.flush()
}

fn weights_cli(cache: &Path, base: &str, gh: &str) -> Cli {
    Cli::bare()
        .prefix("weights")
        .env("FOLO_WEIGHTS_RETRY_DELAY_MS", "0")
        .env("FOLO_WEIGHTS_DIR", s(cache))
        .env("FOLO_WEIGHTS_BASE_URL", base)
        .env("FOLO_GH", gh)
}

fn pull(cache: &Path, base: &str, gh: &str, extra: &str) -> (i32, Vec<Value>, String) {
    weights_cli(cache, base, gh).run(&format!("pull {NAME} {extra}"))
}

/// Returns sorted entry names currently present in `cache` (empty if missing).
pub(crate) fn cached(cache: &Path) -> Vec<String> {
    let Ok(dir) = std::fs::read_dir(cache) else { return Vec::new() };
    let mut names: Vec<_> = dir.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
    names.sort();
    names
}

fn assert_installed(cache: &Path, bytes: &[u8]) {
    assert_eq!(cached(cache), ["folo-n.folo"]);
    assert_eq!(std::fs::read(cache.join("folo-n.folo")).unwrap(), bytes);
}

fn failed(cache: &Path, (code, lines, stderr): (i32, Vec<Value>, String), want: &str) -> Value {
    assert_eq!((code, cached(cache)), (1, Vec::<String>::new()), "{stderr}");
    let e = lines.last().unwrap_or_else(|| panic!("no error record: {stderr}"))["error"].clone();
    assert_eq!(e["code"], want, "{e}");
    e
}

#[test]
fn pull_https_redirect_cache_force_retry_and_other_cached_file() {
    const NOTE: &str = "note: this folo-n.folo is not the published file of release models-v2.";
    let (bytes, sha) = model();
    let root = TestDir::new("weights-pull-happy");

    // 1. HTTPS redirect, cache hit, `--force`, and atomic preservation on failed `--force`.
    let server = Server::start(|base| {
        vec![
            (SUMS.into(), sums_of(sha)),
            (ASSET.into(), Answer::Redirect(format!("{base}/cdn/blob?sig=1"))),
            ("/cdn/blob?sig=1".into(), Answer::Ok(Arc::clone(bytes))),
        ]
    });
    let cache = root.join("cache");
    let cli = weights_cli(&cache, &server.base, NO_GH);
    let p = folo_api::json::path(cache.join("folo-n.folo"));
    assert_match(
        &cli.ok(&format!("pull {NAME}")),
        json!({"event": "done", "downloaded": true, "via": "https", "sha256": sha, "official": false, "bytes": bytes.len(), "path": p}),
    );
    assert_installed(&cache, bytes);
    assert_eq!(server.paths(), [SUMS, ASSET, "/cdn/blob?sig=1"]);
    assert!(
        server.requests.lock().unwrap().iter().all(|h| !h.to_ascii_lowercase().contains("authorization:"))
    );
    let cached_rec = cli.one(&format!("pull {NAME}"));
    assert!(cached_rec["downloaded"] == false && cached_rec["via"].is_null() && server.paths().len() == 3);
    assert!(cli.one(&format!("pull {NAME} --force"))["downloaded"] == true && server.paths().len() == 6);
    let broken = Server::start(|_| vec![(SUMS.into(), Answer::Status(503))]);
    weights_cli(&cache, &broken.base, NO_GH).err(1, "download_failed", &format!("pull {NAME} --force"));
    assert_installed(&cache, bytes);

    // 2. Transient retry recovery across 503/429/Cut/502.
    let retry_srv = Server::start_seq(|_| {
        vec![
            (SUMS.into(), vec![Answer::Status(503), Answer::Status(429), sums_of(sha)]),
            (
                ASSET.into(),
                vec![Answer::Cut(Arc::clone(bytes)), Answer::Status(502), Answer::Ok(Arc::clone(bytes))],
            ),
        ]
    });
    let retry_cache = root.join("retry-cache");
    assert_match(
        &weights_cli(&retry_cache, &retry_srv.base, NO_GH).ok(&format!("pull {NAME}")),
        json!({"event": "done", "downloaded": true, "via": "https", "sha256": sha}),
    );
    assert_installed(&retry_cache, bytes);
    assert_eq!(retry_srv.paths(), [SUMS, SUMS, SUMS, ASSET, ASSET, ASSET]);

    // 3. Non-published cached file note on official source, silent on mirror.
    let mut offline = weights_cli(&cache, "", NO_GH);
    for proxy in ["ALL_PROXY", "HTTPS_PROXY", "HTTP_PROXY"] {
        offline = offline.env_remove(&proxy.to_ascii_lowercase()).env(proxy, "http://127.0.0.1:1");
    }
    let (lines, stderr) = offline.both(&format!("pull {NAME}"));
    assert_match(&lines[0], json!({"downloaded": false, "sha256": sha, "official": false, "via": null}));
    assert!(stderr.contains(NOTE), "{stderr}");
    let (records, stderr) = offline.both("list");
    assert_match(&records[0], json!({"name": "folo-n", "cached": true, "official": false}));
    assert_match(&records[1], json!({"name": "folo-s", "cached": false, "official": null}));
    assert!(stderr.matches("note:").count() == 1 && stderr.contains(NOTE), "{stderr}");

    let mirror = Server::start(|_| Vec::new());
    let (code, stdout, stderr) = weights_cli(&cache, &mirror.base, NO_GH).run_raw(&format!("pull {NAME}"));
    assert!(code == 0 && !stdout.contains("note:") && stderr.is_empty() && mirror.paths().is_empty());

    // 4. Only a regular file counts as cached (directories and Unix FIFOs do not).
    let list_uncached = |c: &Path| {
        let (lines, stderr) =
            weights_cli(c, "", NO_GH).timeout(std::time::Duration::from_secs(20)).both("list");
        assert_match(&lines[0], json!({"name": "folo-n", "cached": false, "official": null}));
        assert!(!stderr.contains("note:"), "{stderr}");
    };
    let folder = root.join("folder");
    std::fs::create_dir_all(folder.join("folo-n.folo")).unwrap();
    list_uncached(&folder);
    #[cfg(unix)]
    {
        let pipe = root.join("pipe");
        std::fs::create_dir_all(&pipe).unwrap();
        assert!(Command::new("mkfifo").arg(pipe.join("folo-n.folo")).status().unwrap().success());
        list_uncached(&pipe);
    }
}

#[test]
fn pull_failure_modes_and_gh_fallback() {
    let (bytes, sha) = model();
    let root = TestDir::new("weights-failures");
    let cache = root.join("cache");

    let wrong = "ab".repeat(32);
    let srv = Server::start(|_| {
        vec![(SUMS.into(), sums_of(&wrong)), (ASSET.into(), Answer::Ok(Arc::clone(bytes)))]
    });
    let e = failed(&cache, pull(&cache, &srv.base, NO_GH, ""), "checksum_mismatch");
    assert!(vs(&e["message"]).contains(&wrong) && vs(&e["hint"]).contains("nothing was installed"), "{e}");

    let cut =
        Server::start(|_| vec![(SUMS.into(), sums_of(sha)), (ASSET.into(), Answer::Cut(Arc::clone(bytes)))]);
    let e = failed(&cache, pull(&cache, &cut.base, NO_GH, ""), "download_failed");
    assert!(vs(&e["message"]).contains("broke off") && cut.paths() == [SUMS, ASSET, ASSET, ASSET, ASSET]);

    let busy = Server::start(|_| vec![(SUMS.into(), Answer::Status(503))]);
    assert!(
        vs(&failed(&cache, pull(&cache, &busy.base, NO_GH, ""), "download_failed")["message"])
            .ends_with("answered 503")
    );
    let bad400 = Server::start(|_| vec![(SUMS.into(), Answer::Status(400))]);
    let e = failed(&cache, pull(&cache, &bad400.base, NO_GH, ""), "download_failed");
    assert!(vs(&e["message"]).ends_with("answered 400") && bad400.paths() == [SUMS]);
    let res = weights_cli(&cache, "http://127.0.0.1/bad mirror", NO_GH).run(&format!("pull {NAME}"));
    assert!(!res.2.contains("retrying"));
    failed(&cache, res, "download_failed");

    // 404 falls back to `gh` and reports both missing binary and non-zero `gh` exit.
    let refused = Server::start(|_| Vec::new());
    let e = failed(&cache, pull(&cache, &refused.base, NO_GH, ""), "gh_failed");
    assert!(vs(&e["message"]).contains("answered 404") && vs(&e["hint"]).contains("gh auth login"));
    let e = failed(
        &cache,
        pull(&cache, &refused.base, env!("CARGO_BIN_EXE_folo"), "--repo someone/else"),
        "gh_failed",
    );
    assert!(vs(&e["message"]).contains("--repo someone/else") && vs(&e["hint"]).contains("gh auth status"));
}
