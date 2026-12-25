//! `folo weights pull` against a release server on loopback (`FOLO_WEIGHTS_BASE_URL`): HTTPS download + redirect,
//! checksum/cut/status/network error handling, retry recovery, atomic `--force`, and `gh` fallback.

mod common;

use std::collections::{HashMap, VecDeque};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::process::Command;
use std::sync::{Arc, Mutex, OnceLock};

use common::{
    assert_match, folo_cmd, run_cmd, run_cmd_json, save_tiny_model, save_tiny_world, vs, write_synth_yolo,
};
use folo_test_support::TestDir;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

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
    assert_eq!(cached(&cache), ["folo-n.folo"]);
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
    let exp = json!({"event": "done", "downloaded": true, "via": "https", "sha256": sha});
    assert_match(lines.last().unwrap(), exp);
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
    assert_eq!(
        (code, lines.last().unwrap()["error"]["code"].as_str()),
        (1, Some("download_failed")),
        "{stderr}"
    );
    assert_installed(&cache, bytes);
}

#[test]
fn weights_soup_cli_json_weighted_and_errors() {
    let dir = TestDir::new("weights-soup-cli");
    let m1 = dir.join("m1.folo");
    let m2 = dir.join("m2.folo");
    save_tiny_model(&m1, &["cat", "dog"], None, 1);
    save_tiny_model(&m2, &["cat", "dog"], None, 2);
    let out = dir.join("nested").join("soup.folo");

    let (code, lines, stderr) = run_cmd_json(folo_cmd().args([
        "weights",
        "soup",
        m1.to_str().unwrap(),
        m2.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
        "--weights",
        "3,1",
        "--json",
    ]));
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(lines.len(), 1, "{lines:?}");
    let rec = &lines[0];
    assert_match(
        rec,
        json!({
            "event": "done",
            "path": folo_api::json::path(&out),
            "weights": [0.75, 0.25],
            "sources": ["model", "model"],
            "arch": "folo-n",
            "task": "detect",
            "use_ema": true,
            "fused": false,
        }),
    );
    assert!(rec["bytes"].as_u64().unwrap() > 0);
    assert!(rec["tensors"].as_u64().unwrap() > 0);
    for omitted in ["recalibrated_layers", "recalibrated_batches", "recalibrated_images", "device"] {
        assert!(rec.get(omitted).is_none(), "uncalibrated soup must omit `{omitted}`: {rec}");
    }

    let opened = folo_nn::io::ModelFile::open(&out).unwrap();
    assert!(!opened.metadata().fused);
    assert!(opened.metadata().extra.contains_key("folo.soup"));

    // Optional --fuse-bn produces fused inference weights.
    let out_fused = dir.join("soup-fused.folo");
    let (code, lines, stderr) = run_cmd_json(folo_cmd().args([
        "weights",
        "soup",
        m1.to_str().unwrap(),
        m2.to_str().unwrap(),
        "--output",
        out_fused.to_str().unwrap(),
        "--no-ema",
        "--fuse-bn",
        "--json",
    ]));
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(lines[0]["fused"], json!(true));
    assert_eq!(lines[0]["use_ema"], json!(false));
    assert!(folo_nn::io::ModelFile::open(&out_fused).unwrap().metadata().fused);

    // Usage errors: < 2 inputs, mismatched --weights count, non-positive weight.
    let (code, lines, _) = run_cmd_json(folo_cmd().args([
        "weights",
        "soup",
        m1.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
        "--json",
    ]));
    assert_eq!((code, lines[0]["error"]["code"].as_str()), (2, Some("usage")));

    let (code, lines, _) = run_cmd_json(folo_cmd().args([
        "weights",
        "soup",
        m1.to_str().unwrap(),
        m2.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
        "--weights",
        "1,2,3",
        "--json",
    ]));
    assert_eq!((code, lines[0]["error"]["code"].as_str()), (2, Some("usage")));

    let (code, lines, _) = run_cmd_json(folo_cmd().args([
        "weights",
        "soup",
        m1.to_str().unwrap(),
        m2.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
        "--weights",
        "-1,2",
        "--json",
    ]));
    assert_eq!((code, lines[0]["error"]["code"].as_str()), (2, Some("usage")));
}

fn save_tiny_v2_model(path: &Path, classes: &[&str], imgsz: u32, seed: u64) {
    let cfg = folo_vision::FoloV2Config::new("n", classes.len()).unwrap();
    let mut m = folo_vision::FoloV2Model::with_rng(cfg, &mut folo_core::rng::Rng::seed(seed)).unwrap();
    m.set_classes(classes.iter().map(|c| (*c).into()).collect()).unwrap();
    m.set_imgsz(imgsz);
    m.save(path).unwrap();
}

fn save_tiny_fused_model(path: &Path, classes: &[&str], imgsz: u32, seed: u64) {
    let cfg = folo_nn::io::ModelConfig::new("n", classes.len()).unwrap();
    let mut m = folo_vision::FoloModel::with_rng(cfg, &mut folo_core::rng::Rng::seed(seed)).unwrap();
    m.set_classes(classes.iter().map(|c| (*c).into()).collect()).unwrap();
    m.set_imgsz(imgsz);
    m.fuse().unwrap();
    m.save(path).unwrap();
}

fn save_tiny_overflow_model(path: &Path, classes: &[&str], imgsz: u32, seed: u64) {
    use folo_nn::Module;
    let cfg = folo_nn::io::ModelConfig::new("n", classes.len()).unwrap();
    let mut m = folo_vision::FoloModel::with_rng(cfg, &mut folo_core::rng::Rng::seed(seed)).unwrap();
    m.set_classes(classes.iter().map(|c| (*c).into()).collect()).unwrap();
    m.set_imgsz(imgsz);
    {
        let _g = folo_core::no_grad();
        for (name, p) in m.named_parameters() {
            if name.ends_with(".conv.weight") {
                p.mul_scalar_assign(1.0e20).unwrap();
            }
        }
    }
    m.save(path).unwrap();
}

fn assert_recal_updated_bn_only(plain_path: &Path, recal_path: &Path) {
    let plain = folo_nn::io::ModelFile::open(plain_path).unwrap();
    let recal = folo_nn::io::ModelFile::open(recal_path).unwrap();
    let plain_names = plain.names(folo_nn::io::Namespace::Model);
    let recal_names = recal.names(folo_nn::io::Namespace::Model);
    assert_eq!(plain_names, recal_names);

    let (mut changed_mean, mut changed_var, mut unchanged_other) = (0usize, 0usize, 0usize);
    for name in plain_names {
        let a = plain.tensor(name).unwrap().to_vec::<f32>().unwrap();
        let b = recal.tensor(name).unwrap().to_vec::<f32>().unwrap();
        if name.ends_with(".bn.running_mean") {
            assert!(b.iter().all(|v| v.is_finite()), "{name} non-finite");
            if a != b {
                changed_mean += 1;
            }
        } else if name.ends_with(".bn.running_var") {
            assert!(b.iter().all(|v| v.is_finite() && *v >= 0.0), "{name} invalid var");
            if a != b {
                changed_var += 1;
            }
        } else {
            assert_eq!(a, b, "recalibration must not modify non-BN-stat tensor `{name}`");
            unchanged_other += 1;
        }
    }
    assert!(changed_mean > 0 && changed_var > 0, "expected BN running stats to update");
    assert!(unchanged_other > 0);
}

#[test]
fn weights_soup_bn_recalibration_unfused_fused_v2_and_inplace() {
    let dir = TestDir::new("weights-soup-recal");
    let ds = dir.join("ds");
    write_synth_yolo(&ds, 6, 64, &["circle", "square"], 17, 0.2);

    // 1. FOLO v1 unfused inputs: uncalibrated vs recalibrated unfused vs recalibrated + fused.
    let m1 = dir.join("m1.folo");
    let m2 = dir.join("m2.folo");
    save_tiny_model(&m1, &["circle", "square"], Some(64), 11);
    save_tiny_model(&m2, &["circle", "square"], Some(64), 22);

    let soup_plain = dir.join("soup-plain.folo");
    let (code, lines, stderr) = run_cmd_json(folo_cmd().args([
        "weights",
        "soup",
        m1.to_str().unwrap(),
        m2.to_str().unwrap(),
        "-o",
        soup_plain.to_str().unwrap(),
        "--json",
    ]));
    assert_eq!(code, 0, "{stderr}");
    for k in ["recalibrated_layers", "recalibrated_batches", "recalibrated_images", "device"] {
        assert!(lines[0].get(k).is_none(), "plain soup must omit `{k}`");
    }

    let soup_plain_fused = dir.join("soup-plain-fused.folo");
    let (code, _, stderr) = run_cmd_json(folo_cmd().args([
        "weights",
        "soup",
        m1.to_str().unwrap(),
        m2.to_str().unwrap(),
        "-o",
        soup_plain_fused.to_str().unwrap(),
        "--fuse-bn",
        "--json",
    ]));
    assert_eq!(code, 0, "{stderr}");

    let soup_recal = dir.join("soup-recal.folo");
    let (code, lines, stderr) = run_cmd_json(folo_cmd().args([
        "weights",
        "soup",
        m1.to_str().unwrap(),
        m2.to_str().unwrap(),
        "-o",
        soup_recal.to_str().unwrap(),
        "--recalibrate-data",
        ds.to_str().unwrap(),
        "--format",
        "yolo",
        "--recalibrate-batches",
        "2",
        "--batch",
        "2",
        "--imgsz",
        "64",
        "--device",
        "cpu",
        "--workers",
        "0",
        "--seed",
        "5",
        "--json",
    ]));
    assert_eq!(code, 0, "{stderr}");
    let rec = &lines[0];
    assert_match(
        rec,
        json!({
            "event": "done",
            "path": folo_api::json::path(&soup_recal),
            "arch": "folo-n",
            "task": "detect",
            "fused": false,
            "recalibrated_batches": 2,
            "recalibrated_images": 4,
            "device": "cpu",
        }),
    );
    let recal_layers = rec["recalibrated_layers"].as_u64().unwrap();
    assert!(recal_layers > 0, "{rec}");
    assert!(stderr.contains("recalibrated:"), "{stderr}");
    assert_recal_updated_bn_only(&soup_plain, &soup_recal);

    let recal_meta = folo_nn::io::ModelFile::open(&soup_recal).unwrap();
    assert!(!recal_meta.metadata().fused);
    let soup_prov: Value = serde_json::from_str(&recal_meta.metadata().extra["folo.soup"]).unwrap();
    assert_match(
        &soup_prov,
        json!({
            "inputs": ["m1.folo", "m2.folo"],
            "use_ema": true,
            "fuse_bn": false,
            "bn_recalibrate": {
                "layers": recal_layers,
                "batches": 2,
                "images": 4,
                "imgsz": 64,
                "batch": 2,
                "seed": 5,
            }
        }),
    );

    // Recalibrate + --fuse-bn must fuse AFTER recalibration.
    let soup_recal_fused = dir.join("soup-recal-fused.folo");
    let (code, lines, stderr) = run_cmd_json(folo_cmd().args([
        "weights",
        "soup",
        m1.to_str().unwrap(),
        m2.to_str().unwrap(),
        "-o",
        soup_recal_fused.to_str().unwrap(),
        "--fuse-bn",
        "--recalibrate-data",
        ds.to_str().unwrap(),
        "--recalibrate-batches",
        "2",
        "--batch",
        "2",
        "--imgsz",
        "64",
        "--device",
        "cpu",
        "--workers",
        "0",
        "--seed",
        "5",
        "--json",
    ]));
    assert_eq!(code, 0, "{stderr}");
    assert_match(
        &lines[0],
        json!({
            "event": "done",
            "fused": true,
            "recalibrated_layers": recal_layers,
            "recalibrated_batches": 2,
            "recalibrated_images": 4,
            "device": "cpu",
        }),
    );
    let fused_file = folo_nn::io::ModelFile::open(&soup_recal_fused).unwrap();
    assert!(fused_file.metadata().fused);
    let fused_prov: Value = serde_json::from_str(&fused_file.metadata().extra["folo.soup"]).unwrap();
    assert_eq!(fused_prov["fuse_bn"], json!(true));
    assert_eq!(fused_prov["bn_recalibrate"]["images"], json!(4));

    let plain_fused_file = folo_nn::io::ModelFile::open(&soup_plain_fused).unwrap();
    let stem_w_plain = plain_fused_file.tensor("backbone.stem.conv.weight").unwrap().to_vec::<f32>().unwrap();
    let stem_w_recal = fused_file.tensor("backbone.stem.conv.weight").unwrap().to_vec::<f32>().unwrap();
    assert_ne!(
        stem_w_plain, stem_w_recal,
        "recalibrate + --fuse-bn must differ from fusing averaged uncalibrated BN stats"
    );

    // Must match fusing the recalibrated unfused soup directly.
    let mut ref_det = folo_vision::Detector::open(&soup_recal).unwrap();
    ref_det.fuse().unwrap();
    let ref_stem_w = ref_det.as_v1().unwrap().backbone.stem.conv.weight.to_vec::<f32>().unwrap();
    assert_eq!(ref_stem_w.len(), stem_w_recal.len());
    for (a, b) in ref_stem_w.iter().zip(&stem_w_recal) {
        assert!((a - b).abs() < 1e-6, "post-recal fusion mismatch: {a} vs {b}");
    }
    assert!(folo_vision::Detector::open(&soup_recal_fused).unwrap().is_fused());

    // 2. FOLO v2 (`folo2-n`) supports both unfused and post-recalibration `--fuse-bn`.
    let v2_a = dir.join("v2_a.folo");
    let v2_b = dir.join("v2_b.folo");
    save_tiny_v2_model(&v2_a, &["circle", "square"], 64, 31);
    save_tiny_v2_model(&v2_b, &["circle", "square"], 64, 41);

    let v2_plain = dir.join("v2-plain.folo");
    let (code, _, stderr) = run_cmd_json(folo_cmd().args([
        "weights",
        "soup",
        v2_a.to_str().unwrap(),
        v2_b.to_str().unwrap(),
        "-o",
        v2_plain.to_str().unwrap(),
        "--json",
    ]));
    assert_eq!(code, 0, "{stderr}");

    let v2_recal = dir.join("v2-recal.folo");
    let (code, lines, stderr) = run_cmd_json(folo_cmd().args([
        "weights",
        "soup",
        v2_a.to_str().unwrap(),
        v2_b.to_str().unwrap(),
        "-o",
        v2_recal.to_str().unwrap(),
        "--recalibrate-data",
        ds.to_str().unwrap(),
        "--recalibrate-batches",
        "1",
        "--batch",
        "2",
        "--device",
        "cpu",
        "--workers",
        "0",
        "--seed",
        "3",
        "--json",
    ]));
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(lines[0]["arch"], json!("folo2-n"));
    assert_eq!(lines[0]["fused"], json!(false));
    assert!(lines[0]["recalibrated_layers"].as_u64().unwrap() > 0);
    assert_recal_updated_bn_only(&v2_plain, &v2_recal);

    let v2_recal_fused = dir.join("v2-recal-fused.folo");
    let (code, lines, stderr) = run_cmd_json(folo_cmd().args([
        "weights",
        "soup",
        v2_a.to_str().unwrap(),
        v2_b.to_str().unwrap(),
        "-o",
        v2_recal_fused.to_str().unwrap(),
        "--fuse-bn",
        "--recalibrate-data",
        ds.to_str().unwrap(),
        "--recalibrate-batches",
        "1",
        "--batch",
        "2",
        "--device",
        "cpu",
        "--workers",
        "0",
        "--seed",
        "3",
        "--json",
    ]));
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(lines[0]["arch"], json!("folo2-n"));
    assert_eq!(lines[0]["fused"], json!(true));
    assert!(folo_vision::Detector::open(&v2_recal_fused).unwrap().is_fused());

    // 3. In-place overwrite succeeds atomically and leaves no temp files.
    let inplace_dir = dir.join("inplace");
    std::fs::create_dir_all(&inplace_dir).unwrap();
    let inplace = inplace_dir.join("m1.folo");
    std::fs::copy(&m1, &inplace).unwrap();
    let (code, _, stderr) = run_cmd_json(folo_cmd().args([
        "weights",
        "soup",
        inplace.to_str().unwrap(),
        m2.to_str().unwrap(),
        "-o",
        inplace.to_str().unwrap(),
        "--recalibrate-data",
        ds.to_str().unwrap(),
        "--recalibrate-batches",
        "1",
        "--batch",
        "2",
        "--device",
        "cpu",
        "--workers",
        "0",
        "--json",
    ]));
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(cached(&inplace_dir), ["m1.folo"]);
    assert!(folo_nn::io::ModelFile::open(&inplace).unwrap().metadata().extra.contains_key("folo.soup"));
}

#[test]
fn weights_soup_recalibration_errors_and_temp_hygiene() {
    let dir = TestDir::new("weights-soup-recal-err");
    let ds = dir.join("ds");
    write_synth_yolo(&ds, 4, 64, &["circle", "square"], 19, 0.25);

    let empty_train_ds = dir.join("empty-train-ds");
    write_synth_yolo(&empty_train_ds, 2, 64, &["circle", "square"], 23, 1.0);

    let m1 = dir.join("m1.folo");
    let m2 = dir.join("m2.folo");
    save_tiny_model(&m1, &["circle", "square"], Some(64), 1);
    save_tiny_model(&m2, &["circle", "square"], Some(64), 2);

    let f1 = dir.join("f1.folo");
    let f2 = dir.join("f2.folo");
    save_tiny_fused_model(&f1, &["circle", "square"], 64, 1);
    save_tiny_fused_model(&f2, &["circle", "square"], 64, 2);

    let w1 = dir.join("w1.folo");
    let w2 = dir.join("w2.folo");
    save_tiny_world(&w1, "arena", false, None, true, 1);
    save_tiny_world(&w2, "arena", false, None, true, 2);

    let out_dir = dir.join("out");
    std::fs::create_dir_all(&out_dir).unwrap();
    let out = out_dir.join("soup.folo");

    // 1. Stray recalibration-only flags without --recalibrate-data must fail with usage (exit 2).
    for extra in [
        ["--format", "yolo"],
        ["--recalibrate-batches", "4"],
        ["--batch", "4"],
        ["--imgsz", "64"],
        ["--device", "cpu"],
        ["--workers", "0"],
        ["--seed", "1"],
    ] {
        let (code, lines, stderr) = run_cmd_json(
            folo_cmd()
                .args([
                    "weights",
                    "soup",
                    m1.to_str().unwrap(),
                    m2.to_str().unwrap(),
                    "-o",
                    out.to_str().unwrap(),
                ])
                .args(extra)
                .arg("--json"),
        );
        assert_eq!((code, lines[0]["error"]["code"].as_str()), (2, Some("usage")), "{extra:?}: {stderr}");
        assert!(stderr.contains("--recalibrate-data"), "{extra:?}: {stderr}");
    }

    // 2. Invalid recalibration flag values fail cleanly with usage (exit 2).
    for extra in [
        &["--recalibrate-data", ds.to_str().unwrap(), "--recalibrate-batches", "0"][..],
        &["--recalibrate-data", ds.to_str().unwrap(), "--batch", "0"][..],
        &["--recalibrate-data", ds.to_str().unwrap(), "--imgsz", "65"][..],
        &["--recalibrate-data", ""][..],
    ] {
        let (code, lines, stderr) = run_cmd_json(
            folo_cmd()
                .args([
                    "weights",
                    "soup",
                    m1.to_str().unwrap(),
                    m2.to_str().unwrap(),
                    "-o",
                    out.to_str().unwrap(),
                ])
                .args(extra)
                .arg("--json"),
        );
        assert_eq!((code, lines[0]["error"]["code"].as_str()), (2, Some("usage")), "{extra:?}: {stderr}");
    }

    // 3. Fused inputs rejected when --recalibrate-data is provided.
    let (code, lines, stderr) = run_cmd_json(folo_cmd().args([
        "weights",
        "soup",
        f1.to_str().unwrap(),
        f2.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
        "--recalibrate-data",
        ds.to_str().unwrap(),
        "--device",
        "cpu",
        "--json",
    ]));
    assert_eq!((code, lines[0]["error"]["code"].as_str()), (1, Some("invalid_weights")), "{stderr}");
    assert!(vs(&lines[0]["error"]["message"]).contains("fused"), "{lines:?}");

    // 4. Non-detector inputs rejected when --recalibrate-data is provided.
    let (code, lines, stderr) = run_cmd_json(folo_cmd().args([
        "weights",
        "soup",
        w1.to_str().unwrap(),
        w2.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
        "--recalibrate-data",
        ds.to_str().unwrap(),
        "--device",
        "cpu",
        "--json",
    ]));
    assert_eq!((code, lines[0]["error"]["code"].as_str()), (1, Some("invalid_weights")), "{stderr}");
    assert!(vs(&lines[0]["error"]["message"]).contains("detection"), "{lines:?}");

    // 5. Non-existent dataset fails with dataset_not_found (exit 3).
    let missing_ds = dir.join("no-such-dataset");
    let (code, lines, stderr) = run_cmd_json(folo_cmd().args([
        "weights",
        "soup",
        m1.to_str().unwrap(),
        m2.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
        "--recalibrate-data",
        missing_ds.to_str().unwrap(),
        "--device",
        "cpu",
        "--json",
    ]));
    assert_eq!((code, lines[0]["error"]["code"].as_str()), (3, Some("dataset_not_found")), "{stderr}");

    // 6. Empty train split fails with invalid_dataset (exit 1).
    let (code, lines, stderr) = run_cmd_json(folo_cmd().args([
        "weights",
        "soup",
        m1.to_str().unwrap(),
        m2.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
        "--recalibrate-data",
        empty_train_ds.to_str().unwrap(),
        "--device",
        "cpu",
        "--json",
    ]));
    assert_eq!((code, lines[0]["error"]["code"].as_str()), (1, Some("invalid_dataset")), "{stderr}");

    // 7. Non-finite BN recalibration fails closed and leaves existing output untouched.
    let ov1 = dir.join("ov1.folo");
    let ov2 = dir.join("ov2.folo");
    save_tiny_overflow_model(&ov1, &["circle", "square"], 64, 3);
    save_tiny_overflow_model(&ov2, &["circle", "square"], 64, 4);
    let protected_bytes = std::fs::read(&ov1).unwrap();
    let (code, lines, stderr) = run_cmd_json(folo_cmd().args([
        "weights",
        "soup",
        ov1.to_str().unwrap(),
        ov2.to_str().unwrap(),
        "-o",
        ov1.to_str().unwrap(),
        "--recalibrate-data",
        ds.to_str().unwrap(),
        "--recalibrate-batches",
        "1",
        "--batch",
        "2",
        "--device",
        "cpu",
        "--workers",
        "0",
        "--json",
    ]));
    assert_eq!((code, lines[0]["error"]["code"].as_str()), (1, Some("invalid_weights")), "{stderr}");
    assert!(vs(&lines[0]["error"]["message"]).contains("non-finite"), "{lines:?}");
    assert_eq!(
        std::fs::read(&ov1).unwrap(),
        protected_bytes,
        "failed recalibration must not overwrite input"
    );

    // Zero output or stray temp files in out_dir across all failed invocations.
    assert!(cached(&out_dir).is_empty(), "stray files in out_dir: {:?}", cached(&out_dir));
}
