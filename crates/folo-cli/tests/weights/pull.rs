//! `folo weights pull` against a release server on loopback (`FOLO_WEIGHTS_BASE_URL`): HTTPS download + redirect,
//! checksum/cut/status/network error handling, retry recovery, atomic `--force`, and `gh` fallback.

use std::collections::{HashMap, VecDeque};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::process::Command;
use std::sync::{Arc, Mutex, OnceLock};

use folo_test_support::TestDir;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::common::{
    assert_match, folo_cmd, json_lines, run_cmd, run_cmd_json, run_cmd_timeout, save_tiny_model, vs,
};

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

fn weights_cmd(cache: &Path, base: &str, gh: &str) -> Command {
    let mut c = folo_cmd();
    c.env("FOLO_WEIGHTS_RETRY_DELAY_MS", "0").env("FOLO_WEIGHTS_DIR", cache);
    c.env("FOLO_WEIGHTS_BASE_URL", base).env("FOLO_GH", gh);
    c
}

fn pull(cache: &Path, base: &str, gh: &str, extra: &[&str]) -> (i32, Vec<Value>, String) {
    run_cmd_json(weights_cmd(cache, base, gh).args(["weights", "pull", NAME, "--json"]).args(extra))
}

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
    let p = folo_api::json::path(cache.join("folo-n.folo"));
    // A mirror's own file installs as before; it is just not the published one.
    let exp = json!({"event": "done", "downloaded": true, "via": "https", "sha256": sha, "official": false, "bytes": bytes.len(), "path": p});
    assert_match(lines.last().unwrap(), exp);
    assert_installed(&cache, bytes);
    assert_eq!(server.paths(), [SUMS, ASSET, "/cdn/blob?sig=1"]);
    assert!(
        server.requests.lock().unwrap().iter().all(|h| !h.to_ascii_lowercase().contains("authorization:"))
    );

    // Cached: nothing asked for; `--force` downloads again.
    let (code, lines, stderr) = pull(&cache, &server.base, NO_GH, &[]);
    assert!(code == 0 && lines[0]["downloaded"] == false && lines[0]["via"].is_null(), "{stderr}");
    assert_eq!(server.paths().len(), 3);
    let (code, lines, stderr) = pull(&cache, &server.base, NO_GH, &["--force"]);
    assert!(code == 0 && lines[0]["downloaded"] == true && server.paths().len() == 6, "{stderr}");
    assert_eq!(cached(&cache), ["folo-n.folo"]);
}

#[test]
fn another_cached_file_is_kept_and_noted_only_for_folos_own_releases() {
    const NOTE: &str = "note: this folo-n.folo is not the published file of release models-v2.";
    let (bytes, sha) = model();
    let root = TestDir::new("weights-other-file");
    let cache = root.join("cache");
    std::fs::create_dir_all(&cache).unwrap();
    std::fs::write(cache.join("folo-n.folo"), &**bytes).unwrap();
    // The default source, without a network: a request would fail at the closed proxy port.
    let run = |args: &[&str]| {
        let mut c = weights_cmd(&cache, "", NO_GH);
        for proxy in ["ALL_PROXY", "HTTPS_PROXY", "HTTP_PROXY"] {
            // In this order: on Windows both names are the same variable.
            c.env_remove(proxy.to_ascii_lowercase()).env(proxy, "http://127.0.0.1:1");
        }
        let (code, stdout, stderr) = run_cmd(c.arg("weights").args(args));
        assert_eq!(code, 0, "{args:?}: {stderr}");
        (stdout, stderr)
    };

    let (stdout, stderr) = run(&["pull", NAME]);
    assert!(
        stdout.contains("already downloaded") && stdout.contains(NOTE) && stderr.is_empty(),
        "{stdout}{stderr}"
    );
    assert!(stdout.contains("`folo weights pull folo-n --force`"), "{stdout}");
    let (stdout, stderr) = run(&["list"]);
    assert!(
        stdout.matches("note:").count() == 1 && stdout.contains(NOTE) && stderr.is_empty(),
        "{stdout}{stderr}"
    );

    // `--json` keeps the note off stdout.
    let (stdout, stderr) = run(&["pull", NAME, "--json"]);
    assert_match(
        &json_lines(&stdout)[0],
        json!({"downloaded": false, "sha256": sha, "official": false, "via": null}),
    );
    assert!(stderr.contains(NOTE), "{stderr}");
    let (stdout, stderr) = run(&["list", "--json"]);
    let records = json_lines(&stdout);
    assert_match(&records[0], json!({"name": "folo-n", "cached": true, "official": false}));
    assert_match(&records[1], json!({"name": "folo-s", "cached": false, "official": null}));
    assert!(stderr.matches("note:").count() == 1 && stderr.contains(NOTE), "{stderr}");

    // Who chose another source expects other files. Nothing is asked for either.
    let mirror = Server::start(|_| Vec::new());
    for (base, args) in [
        (mirror.base.as_str(), &["pull", NAME][..]),
        (&mirror.base, &["list"]),
        ("", &["pull", NAME, "--repo", "someone/else"]),
    ] {
        let (code, stdout, stderr) = run_cmd(weights_cmd(&cache, base, NO_GH).arg("weights").args(args));
        assert!(code == 0 && !stdout.contains("note:") && stderr.is_empty(), "{args:?}: {stdout}{stderr}");
    }
    assert!(mirror.paths().is_empty());
    assert_installed(&cache, bytes);
}

#[test]
fn only_a_regular_file_counts_as_cached() {
    let root = TestDir::new("weights-not-a-file");
    let list = |cache: &Path| {
        let mut c = weights_cmd(cache, "", NO_GH);
        c.args(["weights", "list", "--json"]);
        let (code, stdout, stderr) = run_cmd_timeout(c, std::time::Duration::from_secs(20));
        assert_eq!(code, 0, "{stderr}");
        assert_match(&json_lines(&stdout)[0], json!({"name": "folo-n", "cached": false, "official": null}));
        assert!(!stderr.contains("note:"), "{stderr}");
    };
    let folder = root.join("folder");
    std::fs::create_dir_all(folder.join("folo-n.folo")).unwrap();
    list(&folder);

    // Opening a named pipe waits until something writes to it.
    #[cfg(unix)]
    {
        let pipe = root.join("pipe");
        std::fs::create_dir_all(&pipe).unwrap();
        assert!(Command::new("mkfifo").arg(pipe.join("folo-n.folo")).status().unwrap().success());
        list(&pipe);
    }
}

#[test]
fn pull_failure_modes_install_nothing() {
    let (bytes, sha) = model();
    let root = TestDir::new("weights-failures");
    let cache = root.join("cache");

    // Checksum mismatch.
    let wrong = "ab".repeat(32);
    let srv = Server::start(|_| {
        vec![(SUMS.into(), sums_of(&wrong)), (ASSET.into(), Answer::Ok(Arc::clone(bytes)))]
    });
    let e = failed(&cache, pull(&cache, &srv.base, NO_GH, &[]), "checksum_mismatch");
    assert!(vs(&e["message"]).contains(&wrong) && vs(&e["hint"]).contains("nothing was installed"), "{e}");

    // Cut body, 503 retry exhaustion, and closed connection.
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

    // Non-retryable 400 and malformed mirror URL fail without retries.
    let bad400 = Server::start(|_| vec![(SUMS.into(), Answer::Status(400))]);
    let e = failed(&cache, pull(&cache, &bad400.base, NO_GH, &[]), "download_failed");
    assert!(vs(&e["message"]).ends_with("answered 400") && bad400.paths() == [SUMS], "{e}");

    let mut c = weights_cmd(&cache, "http://127.0.0.1/bad mirror", NO_GH);
    let (code, stdout, stderr) = run_cmd(c.args(["weights", "pull", NAME]));
    assert!(code == 1 && stdout.contains("downloading") && cached(&cache).is_empty());
    assert!(!stdout.contains("retrying") && !stderr.contains("retrying"));
    let res = pull(&cache, "http://127.0.0.1/bad mirror", NO_GH, &[]);
    assert!(!res.2.contains("retrying"), "{}", res.2);
    failed(&cache, res, "download_failed");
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
    assert!(vs(&e["message"]).contains("`gh release download models-v2 --repo someone/else` failed"));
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
    assert_match(
        lines.last().unwrap(),
        json!({"event": "done", "downloaded": true, "via": "https", "sha256": sha}),
    );
    assert_installed(&cache, bytes);
    assert_eq!(server.paths(), [SUMS, SUMS, SUMS, ASSET, ASSET, ASSET]);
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
    assert!(code == 1 && lines.last().unwrap()["error"]["code"] == "download_failed", "{stderr}");
    assert_installed(&cache, bytes);
}
