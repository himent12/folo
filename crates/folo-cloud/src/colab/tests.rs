use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use super::*;
use crate::fixture::{Answer, Fixture, assert_error, bash_syntax, values as kv};
use crate::{ErrorKind, InstanceState, LaunchSpec, Provider};

const REFRESH: &str = "1//0g_COLAB_REFRESH_SECRET_1234";
const CLIENT_SECRET: &str = "GOCSPX-COLAB_CLIENT_SECRET_5678";
const PROXY_TOKEN: &str = "colab-proxy-secret-token-99999";
const WORKER_TOKEN: &str = "wrk_colab_secret_token_888888";
/// The release of this version. Tests name it, because the default can be changed by an environment variable.
const OFFICIAL: &str =
    concat!("https://github.com/himent12/folo/releases/download/v", env!("CARGO_PKG_VERSION"));

fn adc_values() -> crate::Values {
    let credentials = format!(
        r#"{{"type":"authorized_user","client_id":"cid","client_secret":"{CLIENT_SECRET}","refresh_token":"{REFRESH}","quota_project_id":"my-quota-proj"}}"#
    );
    kv(&[("credentials_key", &credentials), ("worker_base_url", OFFICIAL)])
}

fn oauth_ok() -> Answer {
    Answer::json(200, r#"{"access_token":"ya29.colab_access_1","expires_in":3600}"#)
}

#[test]
fn swarm_requires_verified_positive_paid_compute_units() {
    let f = Fixture::serve(vec![
        oauth_ok(),
        Answer::json(200, ")]}'\n{\"currentBalance\":\"2.5\"}"),
        Answer::json(200, r#"{"currentBalance":1}"#),
        Answer::json(200, r#"{"currentBalance":0}"#),
        Answer::json(200, r#"{"currentBalance":"NaN"}"#),
        Answer::json(200, r#"{"tier":"SUBSCRIPTION_TIER_PRO"}"#),
        Answer::json(403, r#"{"error":"ya29.colab_access_1"}"#),
    ]);
    let colab = Colab::with_urls(f.base(), f.url("/token"));
    let check = || colab.check_swarm_balance(&adc_values());
    check().unwrap();
    check().unwrap();
    assert_eq!(check().unwrap_err().kind, ErrorKind::Refused);
    for _ in 0..3 {
        assert_error(
            &check().unwrap_err(),
            ErrorKind::Unavailable,
            "compute-unit balance",
            &["ya29.colab_access_1"],
        );
    }
    assert!(f.requests()[1..].iter().all(|r| r.path == "/tun/m/ccu-info?authuser=0"
        && r.header("x-colab-client-agent").is_some_and(|v| v.starts_with("folo/"))));
}

#[test]
fn untagged_controller_never_chooses_a_stale_release_over_its_own_revision() {
    assert!(provider::needs_source(OFFICIAL, false, false));
    assert!(provider::needs_source(OFFICIAL, true, true));
    assert!(!provider::needs_source(OFFICIAL, true, false));
    assert!(!provider::needs_source("https://mirror.example", false, false));
}

#[test]
fn a_development_version_is_refused_for_one_runtime_but_not_for_a_swarm_from_a_checkout() {
    let f = Fixture::serve(Vec::new());
    let colab = Colab { check_download: true, ..Colab::with_urls(f.base(), f.url("/token")) };
    let dev = "https://github.com/himent12/folo/releases/download/v0.2.0-dev";
    let spec = LaunchSpec { worker_base_url: dev.into(), ..test_spec("folo-run-1-ab", "L4") };
    let e = colab.launch(&adc_values(), &spec).unwrap_err();
    assert_error(&e, ErrorKind::NoWorker, "0.2.0-dev is a development version", &[WORKER_TOKEN, REFRESH]);
    assert_eq!(f.requests().len(), 0, "no sign-in and no runtime is asked for");
    if !provider::TAGGED {
        assert_eq!(colab.release_problem(OFFICIAL, true), None, "the swarm builds this exact source");
    }
}

#[test]
fn swarm_bootstrap_pins_source_and_exports_the_token_only_to_serve() {
    let sha = "a".repeat(40);
    let script = |swarm, source| bootstrap_script("https://example.com", 7878, 3600, swarm, source);
    assert!(script(true, Some("main")).is_err());
    assert!(!script(false, None).unwrap().contains("FOLO_COLAB_SWARM_WORKER"));
    for source in [None, Some(sha.as_str())] {
        let code = script(true, source).unwrap();
        assert!(code.contains("export FOLO_TOKEN\nexport FOLO_COLAB_SWARM_WORKER=1\nfolo serve"));
        assert!(code.contains("wait -n \"$FOLO_PID\" \"$TUNNEL_PID\""));
        assert_eq!(code.contains(&format!("/tar.gz/{sha}")), source.is_some());
        assert_eq!(code.contains("cargo +stable build --locked"), source.is_some());
        assert_eq!(code.contains("$BASE/install.sh"), source.is_none());
        if let Some(result) = bash_syntax(&code) {
            assert_eq!(result, Ok(()));
        }
    }
}

fn test_spec(name: &str, offer_id: &str) -> LaunchSpec {
    LaunchSpec {
        name: name.into(),
        offer_id: offer_id.into(),
        disk_gb: 20,
        token: WORKER_TOKEN.into(),
        lifetime_s: 3600,
        worker_base_url: "https://example.com/folo".into(),
    }
}

struct JupyterFixture {
    base: String,
    addr: std::net::SocketAddr,
    state: Arc<JupyterState>,
    thread: Option<std::thread::JoinHandle<()>>,
}
struct JupyterState {
    ws_cmds: Mutex<Vec<String>>,
    put_paths: Mutex<Vec<String>>,
    started: AtomicBool,
    ready: AtomicBool,
    failed: AtomicBool,
    reject_ws_status: Option<u16>,
    ws_rejected: std::sync::atomic::AtomicUsize,
    stop: AtomicBool,
}

impl JupyterFixture {
    fn finish(mut self) {
        self.state.stop.store(true, Ordering::SeqCst);
        let _ = std::net::TcpStream::connect(self.addr);
        if let Some(t) = self.thread.take() {
            t.join().unwrap();
        }
    }
}

impl Drop for JupyterFixture {
    fn drop(&mut self) {
        self.state.stop.store(true, Ordering::SeqCst);
        let _ = std::net::TcpStream::connect(self.addr);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// Loopback HTTP + RFC 6455 WebSocket fixture mimicking Colab's Jupyter server (including rejecting hidden dotfiles).
fn spawn_jupyter(reject_ws_status: Option<u16>) -> JupyterFixture {
    let state = Arc::new(JupyterState {
        ws_cmds: Mutex::new(Vec::new()),
        put_paths: Mutex::new(Vec::new()),
        started: AtomicBool::new(false),
        ready: AtomicBool::new(false),
        failed: AtomicBool::new(false),
        reject_ws_status,
        ws_rejected: std::sync::atomic::AtomicUsize::new(0),
        stop: AtomicBool::new(false),
    });
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let st = state.clone();
    let thread = std::thread::spawn(move || {
        for stream in listener.incoming() {
            if st.stop.load(Ordering::SeqCst) {
                break;
            }
            let Ok(mut stream) = stream else { break };
            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut line = String::new();
            if reader.read_line(&mut line).unwrap_or(0) == 0 {
                continue;
            }
            let mut parts = line.split_whitespace();
            let (method, path) =
                (parts.next().unwrap_or_default().to_string(), parts.next().unwrap_or_default().to_string());
            let (mut content_len, mut is_ws, mut ws_key, mut got_proxy_hdr) =
                (0usize, false, String::new(), false);
            loop {
                let mut h = String::new();
                if reader.read_line(&mut h).unwrap_or(0) == 0 || h == "\r\n" || h == "\n" {
                    break;
                }
                if let Some((k, v)) = h.split_once(':') {
                    let (k, v) = (k.trim().to_ascii_lowercase(), v.trim());
                    if k == "content-length" {
                        content_len = v.parse().unwrap_or(0);
                    } else if k == "upgrade" && v.eq_ignore_ascii_case("websocket") {
                        is_ws = true;
                    } else if k == "sec-websocket-key" {
                        ws_key = v.to_string();
                    } else if k == "x-colab-runtime-proxy-token" && v == PROXY_TOKEN {
                        got_proxy_hdr = true;
                    }
                }
            }
            assert!(got_proxy_hdr, "missing proxy token header on {method} {path}");
            if is_ws {
                if let Some(code) = st.reject_ws_status {
                    st.ws_rejected.fetch_add(1, Ordering::SeqCst);
                    let _ = stream.write_all(
                        format!(
                            "HTTP/1.1 {code} Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        )
                        .as_bytes(),
                    );
                    continue;
                }
                let accept = ws::websocket_accept(&ws_key);
                stream.write_all(format!("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n").as_bytes()).unwrap();
                let mut hdr = [0u8; 2];
                reader.read_exact(&mut hdr).unwrap();
                let len = if (hdr[1] & 0x7f) == 126 {
                    let mut b = [0u8; 2];
                    reader.read_exact(&mut b).unwrap();
                    u16::from_be_bytes(b) as usize
                } else {
                    (hdr[1] & 0x7f) as usize
                };
                let (mut mask, mut payload) = ([0u8; 4], vec![0u8; len]);
                reader.read_exact(&mut mask).unwrap();
                reader.read_exact(&mut payload).unwrap();
                for (i, b) in payload.iter_mut().enumerate() {
                    *b ^= mask[i & 3];
                }
                st.ws_cmds.lock().unwrap().push(String::from_utf8(payload).unwrap());
                st.started.store(true, Ordering::SeqCst);
                continue;
            }
            if content_len > 0 {
                reader.read_exact(&mut vec![0u8; content_len]).unwrap();
            }
            let has_hidden = path.split('?').next().unwrap_or("").split('/').any(|seg| seg.starts_with('.'));
            let (status, resp_body) = if has_hidden {
                (404, r#"{"message":"hidden files disabled"}"#)
            } else if method == "POST" && path == "/api/terminals" {
                (200, r#"{"name":"1"}"#)
            } else if method == "PUT" && path.starts_with("/api/contents/content/") {
                st.put_paths.lock().unwrap().push(path.clone());
                (201, r#"{"name":"ok"}"#)
            } else if method == "GET"
                && path == "/api/contents/content/folo-worker-started?content=1"
                && st.started.load(Ordering::SeqCst)
            {
                (200, r#"{"content":"started\n"}"#)
            } else if method == "GET"
                && path == "/api/contents/content/folo-worker-failed?content=1"
                && st.failed.load(Ordering::SeqCst)
            {
                (200, r#"{"content":"exit 1\n"}"#)
            } else if method == "GET"
                && path == "/api/contents/content/folo-worker-url?content=1"
                && st.ready.load(Ordering::SeqCst)
            {
                (200, r#"{"content":"https://sunny-owl.trycloudflare.com\n"}"#)
            } else {
                (404, "{}")
            };
            let _ = stream.write_all(format!("HTTP/1.1 {status} OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}", resp_body.len()).as_bytes());
        }
    });
    JupyterFixture { base: format!("http://{addr}"), addr, state, thread: Some(thread) }
}

#[test]
fn check_and_offers_list_eligible_gpus_sorted_by_tier() {
    let f = Fixture::serve(vec![
        oauth_ok(),
        Answer::json(200, r#"{"name":"subscription","tier":"SUBSCRIPTION_TIER_PRO_PLUS"}"#),
        Answer::json(
            200,
            r#"{"runtimeSpecs":[
            {"key":{"variant":"VARIANT_CPU","accelerator":"NONE","shape":"SHAPE_STANDARD"},"eligible":true},
            {"key":{"variant":"VARIANT_TPU","accelerator":"V5E1","shape":"SHAPE_STANDARD"},"eligible":true},
            {"key":{"variant":"VARIANT_GPU","accelerator":"H100","shape":"SHAPE_HIGHMEM"},"eligible":false},
            {"key":{"variant":"VARIANT_GPU","accelerator":"A100","shape":"SHAPE_HIGHMEM"},"eligible":true},
            {"key":{"variant":"VARIANT_GPU","accelerator":"T4","shape":"SHAPE_STANDARD"},"eligible":true},
            {"key":{"variant":"VARIANT_GPU","accelerator":"L4","shape":"SHAPE_UNSPECIFIED"},"eligible":true}
        ]}"#,
        ),
    ]);
    let colab = Colab::with_urls(f.base(), f.url("/token"));
    let v = adc_values();
    let acc = colab.check(&v).unwrap();
    assert_eq!((acc.label.as_deref(), acc.balance_usd), (Some("Colab Pro+ / AI Ultra"), None));
    let swarm = acc.note.is_some_and(|n| n.starts_with("A GPU swarm needs no worker download URL if"));
    assert_eq!(swarm, !provider::TAGGED, "a build without a release tag says what swarms do");
    let offers = colab.offers(&v).unwrap();
    assert_eq!(
        offers.iter().map(|o| o.id.as_str()).collect::<Vec<_>>(),
        ["T4@SHAPE_STANDARD", "L4", "A100@SHAPE_HIGHMEM"]
    );
    assert!(
        offers.iter().all(|o| o.price_per_hour.is_none())
            && offers[2].detail.as_deref() == Some("Colab Compute Units · High-RAM")
    );
    let reqs = f.requests();
    assert_eq!(
        (reqs[1].path.as_str(), reqs[1].header("x-goog-user-project")),
        ("/v1beta/subscription", Some("my-quota-proj"))
    );
}

#[test]
fn cancelled_operation_deletes_the_requested_runtime_and_leaves_the_reaper_armed() {
    let f = Fixture::serve(vec![
        oauth_ok(),
        Answer::json(200, r#"{"name":"operations/op-1","done":false}"#),
        Answer::json(200, "{}"),
    ]);
    let colab = Colab::with_urls(f.base(), f.url("/token"));
    let spec = LaunchSpec {
        name: "folo-run_1-ab".into(),
        offer_id: "L4".into(),
        disk_gb: 40,
        token: WORKER_TOKEN.into(),
        lifetime_s: 3600,
        worker_base_url: "https://example.com/folo".into(),
    };
    let err = colab
        .launch_swarm_worker(&adc_values(), &spec, &|| {
            f.requests().iter().any(|r| r.path.starts_with("/v1beta/runtimes?"))
        })
        .unwrap_err();
    assert_error(&err, ErrorKind::Unavailable, "cancelled", &[WORKER_TOKEN, REFRESH, CLIENT_SECRET]);
    let requests = f.requests();
    assert_eq!(requests.len(), 3);
    assert_eq!(requests[2].method, "DELETE");
    assert_eq!(requests[2].path, "/v1beta/runtimes/folo-run-1-ab");
}

#[test]
fn launch_bootstraps_under_content_prioritizes_failure_marker_and_cleans_up() {
    let jf = spawn_jupyter(None);
    let rt_json = serde_json::json!({
        "name": "runtimes/folo-run-1-ab",
        "connectionInfo": { "url": jf.base, "token": PROXY_TOKEN, "expireTime": "2026-12-06T20:00:00Z" }
    });
    let f = Fixture::serve(vec![
        oauth_ok(),
        Answer::json(200, r#"{"name":"operations/op-1","done":false}"#),
        Answer::json(
            200,
            serde_json::json!({"name": "operations/op-1", "done": true, "response": rt_json}).to_string(),
        ),
        Answer::json(200, rt_json.to_string()),
        Answer::json(200, rt_json.to_string()),
        Answer::json(200, rt_json.to_string()),
        Answer::json(200, serde_json::json!({"runtimes": [rt_json]}).to_string()),
        Answer::json(200, "{}"),
    ]);
    let (colab, v) = (Colab::with_urls(f.base(), f.url("/token")), adc_values());
    let id = colab.launch(&v, &test_spec("folo-run_1-ab", "A100@SHAPE_HIGHMEM")).unwrap();
    assert_eq!(id, "folo-run-1-ab");
    let create_req = f
        .requests()
        .into_iter()
        .find(|r| r.method == "POST" && r.path.starts_with("/v1beta/runtimes?"))
        .unwrap();
    assert_eq!(
        create_req.json(),
        serde_json::json!({"runtimeSpec": {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_HIGHMEM"}})
    );
    assert_eq!(
        *jf.state.put_paths.lock().unwrap(),
        vec!["/api/contents/content/folo-token", "/api/contents/content/folo-worker.sh"]
    );
    assert_eq!(colab.state(&v, &id).unwrap(), InstanceState::Starting);
    jf.state.ready.store(true, Ordering::SeqCst);
    assert_eq!(colab.state(&v, &id).unwrap(), InstanceState::running("https://sunny-owl.trycloudflare.com"));
    jf.state.failed.store(true, Ordering::SeqCst);
    assert_eq!(colab.state(&v, &id).unwrap(), InstanceState::Stopped);
    assert_eq!(colab.find(&v, "folo-run_1-ab").unwrap(), vec!["folo-run-1-ab"]);
    colab.terminate(&v, &id).unwrap();
    let ws = jf.state.ws_cmds.lock().unwrap();
    assert!(ws.len() == 1 && ws[0].contains("/content/folo-worker.sh") && !ws[0].contains(WORKER_TOKEN));

    // Failed WS upgrade + failed delete returns Unavailable to keep reaper armed.
    let jf2 = spawn_jupyter(Some(401));
    let rt2 = serde_json::json!({"name": "runtimes/folo-run-2-cd", "connectionInfo": { "url": jf2.base, "token": PROXY_TOKEN }});
    let f2 = Fixture::serve(vec![
        oauth_ok(),
        Answer::json(
            200,
            serde_json::json!({"name": "operations/op-2", "done": true, "response": rt2}).to_string(),
        ),
        Answer::json(500, r#"{"error":{"message":"internal delete failure"}}"#),
    ]);
    let err = Colab::with_urls(f2.base(), f2.url("/token"))
        .launch(&v, &test_spec("folo-run_2-cd", "T4"))
        .unwrap_err();
    assert_error(
        &err,
        ErrorKind::Unavailable,
        "cleanup of Colab runtime folo-run-2-cd also failed",
        &[PROXY_TOKEN, WORKER_TOKEN],
    );
    assert_eq!(jf2.state.ws_rejected.load(Ordering::SeqCst), 1);
    jf2.finish();
}

#[test]
fn errors_credential_rejection_poll_429_and_script_syntax() {
    let f = Fixture::serve(vec![
        oauth_ok(),
        Answer::json(
            200,
            r#"{"name":"operations/op-err","done":true,"error":{"code":8,"message":"quota exhausted ya29.colab_access_1"}}"#,
        ),
        Answer::json(200, r#"{"name":"operations/op-429","done":false}"#),
        Answer::json(429, r#"{"error":{"message":"rate limited"}}"#),
        Answer::json(429, r#"{"error":{"message":"rate limited"}}"#),
        Answer::json(429, r#"{"error":{"message":"rate limited"}}"#),
        Answer::json(429, r#"{"error":{"message":"rate limited"}}"#),
        Answer::empty(404),
    ]);
    let (colab, v) = (Colab::with_urls(f.base(), f.url("/token")), adc_values());

    let err = colab.launch(&v, &test_spec("folo-run_3-ef", "A100")).unwrap_err();
    assert_error(
        &err,
        ErrorKind::Refused,
        "quota exhausted",
        &["ya29.colab_access_1", REFRESH, CLIENT_SECRET],
    );

    let static_err = colab.check(&kv(&[("credentials_key", "ya29.short_lived_static_token")])).unwrap_err();
    assert!(
        static_err.kind == ErrorKind::Invalid
            && static_err.message.contains("refreshable user OAuth credentials")
    );
    let sa = r#"{"type":"service_account","client_email":"sa@proj.iam.gserviceaccount.com","private_key":"-----BEGIN PRIVATE KEY-----\nAAAA\n-----END PRIVATE KEY-----"}"#;
    assert_eq!(colab.check(&kv(&[("credentials_key", sa)])).unwrap_err().kind, ErrorKind::Invalid);

    assert_eq!(colab.launch(&v, &test_spec("folo-run_4-gh", "T4")).unwrap_err().kind, ErrorKind::Unavailable);

    let script = bootstrap_script("https://example.com/it's", 7878, 3600, false, None).unwrap();
    for needle in
        ["--allow-host \"$TUNNEL_HOST\" --tensor-cores", "/usr/lib64-nvidia", "HEALTH_OK", "WATCHDOG_PID"]
    {
        assert!(script.contains(needle), "missing {needle}");
    }
    assert!(!script.contains(WORKER_TOKEN));
    if let Some(res) = bash_syntax(&script) {
        assert_eq!(res, Ok(()), "{script}");
    }
}

#[test]
fn blackwell_offers_discovery_sorting_vram_and_parse_offer() {
    const GIB: u64 = 1 << 30;
    let f = Fixture::serve(vec![
        oauth_ok(),
        Answer::json(
            200,
            r#"{"runtimeSpecs":[
                {"key":{"variant":"VARIANT_GPU","accelerator":"FUTURE_GPU","shape":"SHAPE_STANDARD"},"eligible":true},
                {"key":{"variant":"VARIANT_GPU","accelerator":"GB200","shape":"SHAPE_HIGHMEM"},"eligible":true},
                {"key":{"variant":"VARIANT_GPU","accelerator":"NVIDIA_B200","shape":"SHAPE_UNSPECIFIED"},"eligible":true},
                {"key":{"variant":"VARIANT_GPU","accelerator":"B200","shape":"SHAPE_HIGHMEM"},"eligible":false},
                {"key":{"variant":"VARIANT_GPU","accelerator":"B200","shape":"SHAPE_UNSPECIFIED"},"eligible":true},
                {"key":{"variant":"VARIANT_GPU","accelerator":"B100","shape":"SHAPE_UNSPECIFIED"},"eligible":true},
                {"key":{"variant":"VARIANT_GPU","accelerator":"G4","shape":"SHAPE_HIGHMEM"},"eligible":true},
                {"key":{"variant":"VARIANT_GPU","accelerator":"RTX_PRO_6000_BLACKWELL","shape":"SHAPE_UNSPECIFIED"},"eligible":true},
                {"key":{"variant":"VARIANT_GPU","accelerator":"RTX_PRO_6000","shape":"SHAPE_UNSPECIFIED"},"eligible":true},
                {"key":{"variant":"VARIANT_GPU","accelerator":"BLACKWELL","shape":"SHAPE_UNSPECIFIED"},"eligible":true},
                {"key":{"variant":"VARIANT_GPU","accelerator":"G4","shape":"SHAPE_STANDARD"},"eligible":true},
                {"key":{"variant":"VARIANT_GPU","accelerator":"H100","shape":"SHAPE_UNSPECIFIED"},"eligible":true}
            ]}"#,
        ),
    ]);
    let colab = Colab::with_urls(f.base(), f.url("/token"));
    let offers = colab.offers(&adc_values()).unwrap();
    let summary: Vec<(&str, &str, u64)> =
        offers.iter().map(|o| (o.id.as_str(), o.gpu.as_str(), o.vram_bytes)).collect();
    assert_eq!(
        summary,
        [
            ("H100", "H100", 80 * GIB),
            ("BLACKWELL", "RTX PRO 6000 Blackwell", 96 * GIB),
            ("G4@SHAPE_STANDARD", "RTX PRO 6000 Blackwell", 96 * GIB),
            ("RTX_PRO_6000", "RTX PRO 6000 Blackwell", 96 * GIB),
            ("RTX_PRO_6000_BLACKWELL", "RTX PRO 6000 Blackwell", 96 * GIB),
            ("G4@SHAPE_HIGHMEM", "RTX PRO 6000 Blackwell", 96 * GIB),
            ("B100", "B100 Blackwell", 180 * GIB),
            ("B200", "B200 Blackwell", 180 * GIB),
            ("NVIDIA_B200", "B200 Blackwell", 180 * GIB),
            ("GB200@SHAPE_HIGHMEM", "GB200 Blackwell", 192 * GIB),
            ("FUTURE_GPU@SHAPE_STANDARD", "FUTURE GPU", 0),
        ]
    );
    assert_eq!(offers[5].detail.as_deref(), Some("Colab Compute Units · High-RAM"));
    assert_eq!(offers::parse_offer("G4"), Some(("G4", "SHAPE_UNSPECIFIED")));
    assert_eq!(offers::parse_offer("RTX_PRO_6000"), Some(("RTX_PRO_6000", "SHAPE_UNSPECIFIED")));
    assert_eq!(offers::parse_offer("B200"), Some(("B200", "SHAPE_UNSPECIFIED")));
    assert_eq!(offers::parse_offer("G4@SHAPE_HIGHMEM"), Some(("G4", "SHAPE_HIGHMEM")));
    assert_eq!(offers::parse_offer("G4@"), None);
    assert_eq!(offers::parse_offer("@SHAPE_HIGHMEM"), None);
}
