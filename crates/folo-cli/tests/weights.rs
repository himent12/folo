//! `folo weights pull` against a release server on loopback (`FOLO_WEIGHTS_BASE_URL`): HTTPS download + redirect,
//! checksum/cut/status/network error handling, retry recovery, atomic `--force`, and `gh` fallback.

mod common;

use std::collections::{HashMap, VecDeque};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::process::Command;
use std::sync::{Arc, Mutex, OnceLock};

use common::{assert_match, folo_cmd, run_cmd, run_cmd_json, save_tiny_model, vs};
use folo_test_support::TestDir;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const NAME: &str = "folo-n-coco-v2";
const ASSET: &str = "/weights-v2/folo-n-coco-v2.folo";
const SUMS: &str = "/weights-v2/SHA256SUMS";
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
    Answer::Ok(Arc::new(format!("{sha}  folo-n-coco-v2.folo\n0000  other.folo\n").into_bytes()))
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
        Answer::Status(c) => {
            let st = match *c {
                400 => "400 Bad Request",
                429 => "429 Too Many Requests",
                502 => "502 Bad Gateway",
                503 => "503 Service Unavailable",
                _ => "500 Error",
            };
            (st, String::new(), b"", 0)
        }
        Answer::Cut(b) => ("200 OK", String::new(), &b[..b.len() / 2], b.len()),
    };
    write!(s, "HTTP/1.1 {status}\r\n{extra}Content-Length: {announced}\r\nConnection: close\r\n\r\n")?;
    s.write_all(body)?;
    s.flush()
}

fn weights_cmd(cache: &Path, base: &str, gh: &str) -> Command {
    let mut c = folo_cmd();
    c.env("FOLO_WEIGHTS_RETRY_DELAY_MS", "0").env("FOLO_WEIGHTS_DIR", cache);
    c.env("FOLO_WEIGHTS_BASE_URL", base).env("FOLO_GH", gh);
    c
}

fn pull(cache: &Path, base: &str, gh: &str, extra: &[&str]) -> (i32, Vec<Value>, String) {
    run_cmd_json(weights_cmd(cache, base, gh).args(["weights", "pull", NAME, "--json"]).args(extra))
}

fn cached(cache: &Path) -> Vec<String> {
    let Ok(dir) = std::fs::read_dir(cache) else { return Vec::new() };
    let mut names: Vec<_> = dir.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
    names.sort();
    names
}

fn assert_installed(cache: &Path, bytes: &[u8]) {
    assert_eq!(cached(cache), ["folo-n-coco-v2.folo"]);
    assert_eq!(std::fs::read(cache.join("folo-n-coco-v2.folo")).unwrap(), bytes);
}

fn failed(cache: &Path, (code, lines, stderr): (i32, Vec<Value>, String), want: &str) -> Value {
    assert_eq!((code, cached(cache)), (1, Vec::<String>::new()), "{stderr}");
    let e = lines.last().unwrap_or_else(|| panic!("no error record: {stderr}"))["error"].clone();
    assert_eq!(e["code"], want, "{e}");
    e
}

#[test]
fn a_public_release_downloads_over_https_with_its_redirect() {
    let (bytes, sha) = model();
    let server = Server::start(|base| {
        vec![
            (SUMS.into(), sums_of(sha)),
            (ASSET.into(), Answer::Redirect(format!("{base}/cdn/blob?sig=1"))),
            ("/cdn/blob?sig=1".into(), Answer::Ok(Arc::clone(bytes))),
        ]
    });
    let root = TestDir::new("weights-https");
    let cache = root.join("cache");

    let (code, lines, stderr) = pull(&cache, &server.base, NO_GH, &[]);
    assert_eq!(code, 0, "{stderr}");
    let p = folo_api::json::path(cache.join("folo-n-coco-v2.folo"));
    let exp = json!({"event": "done", "downloaded": true, "via": "https", "sha256": sha, "bytes": bytes.len(), "path": p});
    assert_match(lines.last().unwrap(), exp);
    assert_installed(&cache, bytes);
    assert_eq!(server.paths(), [SUMS, ASSET, "/cdn/blob?sig=1"]);
    let reqs = server.requests.lock().unwrap();
    assert!(reqs.iter().all(|h| !h.to_ascii_lowercase().contains("authorization:")));
    drop(reqs);

    // Cached: nothing asked for; `--force` downloads again.
    let (code, lines, stderr) = pull(&cache, &server.base, NO_GH, &[]);
    assert_eq!(
        (code, lines[0]["downloaded"].as_bool(), &lines[0]["via"]),
        (0, Some(false), &Value::Null),
        "{stderr}"
    );
    assert_eq!(server.paths().len(), 3);
    let (code, lines, stderr) = pull(&cache, &server.base, NO_GH, &["--force"]);
    assert_eq!(
        (code, lines[0]["downloaded"].as_bool(), server.paths().len()),
        (0, Some(true), 6),
        "{stderr}"
    );
    assert_eq!(cached(&cache), ["folo-n-coco-v2.folo"]);
}

#[test]
fn a_checksum_mismatch_installs_nothing() {
    let (bytes, _) = model();
    let wrong = "ab".repeat(32);
    let server = Server::start(|_| {
        vec![(SUMS.into(), sums_of(&wrong)), (ASSET.into(), Answer::Ok(Arc::clone(bytes)))]
    });
    let root = TestDir::new("weights-mismatch");
    let cache = root.join("cache");
    let e = failed(&cache, pull(&cache, &server.base, NO_GH, &[]), "checksum_mismatch");
    assert!(vs(&e["message"]).contains(&wrong) && vs(&e["hint"]).contains("nothing was installed"), "{e}");
}

#[test]
fn a_refused_download_falls_back_to_gh_and_says_both_when_it_fails() {
    let server = Server::start(|_| Vec::new());
    let root = TestDir::new("weights-refused");
    let cache = root.join("cache");

    let e = failed(&cache, pull(&cache, &server.base, NO_GH, &[]), "gh_failed");
    let (msg, hint) = (vs(&e["message"]), vs(&e["hint"]));
    assert!(msg.contains(&format!("{}{SUMS} answered 404", server.base)) && msg.contains("not public"));
    assert!(msg.contains(&format!("`{NO_GH}` could not run")) && server.paths() == [SUMS]);
    assert!(hint.contains("gh auth login") && hint.contains("https://cli.github.com"), "{e}");

    let res = pull(&cache, &server.base, env!("CARGO_BIN_EXE_folo"), &["--repo", "someone/else"]);
    let e = failed(&cache, res, "gh_failed");
    assert!(vs(&e["message"]).contains("answered 404") && vs(&e["hint"]).contains("gh auth status"));
    assert!(vs(&e["message"]).contains("`gh release download weights-v2 --repo someone/else` failed"));
}

#[test]
fn a_cut_body_a_server_error_or_no_answer_is_a_download_error() {
    let (bytes, sha) = model();
    let root = TestDir::new("weights-broken");
    let cache = root.join("cache");

    let cut =
        Server::start(|_| vec![(SUMS.into(), sums_of(sha)), (ASSET.into(), Answer::Cut(Arc::clone(bytes)))]);
    let e = failed(&cache, pull(&cache, &cut.base, NO_GH, &[]), "download_failed");
    assert!(
        vs(&e["message"]).contains("broke off") && cut.paths() == [SUMS, ASSET, ASSET, ASSET, ASSET],
        "{e}"
    );

    let busy = Server::start(|_| vec![(SUMS.into(), Answer::Status(503))]);
    let e = failed(&cache, pull(&cache, &busy.base, NO_GH, &[]), "download_failed");
    assert!(vs(&e["message"]).ends_with("answered 503") && busy.paths() == [SUMS, SUMS, SUMS, SUMS], "{e}");

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    std::thread::spawn(move || for _ in listener.incoming() {});
    assert!(
        vs(&failed(&cache, pull(&cache, &base, NO_GH, &[]), "download_failed")["hint"]).contains("network")
    );
}

#[test]
fn transient_errors_and_cut_bodies_recover_on_retry() {
    let (bytes, sha) = model();
    let server = Server::start_seq(|_| {
        vec![
            (SUMS.into(), vec![Answer::Status(503), Answer::Status(429), sums_of(sha)]),
            (
                ASSET.into(),
                vec![Answer::Cut(Arc::clone(bytes)), Answer::Status(502), Answer::Ok(Arc::clone(bytes))],
            ),
        ]
    });
    let root = TestDir::new("weights-retry-ok");
    let cache = root.join("cache");
    let (code, lines, stderr) = pull(&cache, &server.base, NO_GH, &[]);
    assert_eq!(code, 0, "{stderr}");
    let exp = json!({"event": "done", "downloaded": true, "via": "https", "sha256": sha});
    assert_match(lines.last().unwrap(), exp);
    assert_installed(&cache, bytes);
    assert_eq!(server.paths(), [SUMS, SUMS, SUMS, ASSET, ASSET, ASSET]);
}

#[test]
fn non_retryable_client_error_fails_immediately_without_retries() {
    let server = Server::start(|_| vec![(SUMS.into(), Answer::Status(400))]);
    let root = TestDir::new("weights-400");
    let cache = root.join("cache");
    let e = failed(&cache, pull(&cache, &server.base, NO_GH, &[]), "download_failed");
    assert!(vs(&e["message"]).ends_with("answered 400") && server.paths() == [SUMS], "{e}");
}

#[test]
fn malformed_mirror_url_fails_immediately_without_retries() {
    let root = TestDir::new("weights-bad-url");
    let cache = root.join("cache");
    let mut c = weights_cmd(&cache, "http://127.0.0.1/bad mirror", NO_GH);
    let (code, stdout, stderr) = run_cmd(c.args(["weights", "pull", NAME]));
    assert!(code == 1 && stdout.contains("downloading") && cached(&cache).is_empty());
    assert!(!stdout.contains("retrying") && !stderr.contains("retrying"));

    let res = pull(&cache, "http://127.0.0.1/bad mirror", NO_GH, &[]);
    assert!(!res.2.contains("retrying"), "{}", res.2);
    failed(&cache, res, "download_failed");
}

#[test]
fn failed_force_repull_preserves_existing_cached_weights() {
    let (bytes, sha) = model();
    let ok =
        Server::start(|_| vec![(SUMS.into(), sums_of(sha)), (ASSET.into(), Answer::Ok(Arc::clone(bytes)))]);
    let root = TestDir::new("weights-atomic-force");
    let cache = root.join("cache");
    assert_eq!(pull(&cache, &ok.base, NO_GH, &[]).0, 0);

    let broken = Server::start(|_| vec![(SUMS.into(), Answer::Status(503))]);
    let (code, lines, stderr) = pull(&cache, &broken.base, NO_GH, &["--force"]);
    assert_eq!(
        (code, lines.last().unwrap()["error"]["code"].as_str()),
        (1, Some("download_failed")),
        "{stderr}"
    );
    assert_installed(&cache, bytes);
}
