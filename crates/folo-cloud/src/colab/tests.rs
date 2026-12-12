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

fn adc_values() -> crate::Values {
    let creds = format!(
        r#"{{"type":"authorized_user","client_id":"cid","client_secret":"{CLIENT_SECRET}","refresh_token":"{REFRESH}","quota_project_id":"my-quota-proj"}}"#
    );
    kv(&[("credentials_key", &creds)])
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
    let official = concat!("https://github.com/himent12/folo/releases/download/v", env!("CARGO_PKG_VERSION"));
    assert!(provider::needs_source(official, false, false));
    assert!(provider::needs_source(official, true, true));
    assert!(!provider::needs_source(official, true, false));
    assert!(!provider::needs_source("https://mirror.example", false, false));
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

struct JupyterState {
    ws_cmds: Mutex<Vec<String>>,
    put_paths: Mutex<Vec<String>>,
    started: AtomicBool,
    ready: AtomicBool,
    failed: AtomicBool,
    reject_ws_status: Option<u16>,
    stop: AtomicBool,
}

impl JupyterState {
    fn new(reject_ws_status: Option<u16>) -> Arc<Self> {
        Arc::new(Self {
            ws_cmds: Mutex::new(Vec::new()),
            put_paths: Mutex::new(Vec::new()),
            started: AtomicBool::new(false),
            ready: AtomicBool::new(false),
            failed: AtomicBool::new(false),
            reject_ws_status,
            stop: AtomicBool::new(false),
        })
    }
}

/// Loopback HTTP + RFC 6455 WebSocket fixture mimicking Colab's Jupyter server (including rejecting hidden dotfiles).
fn spawn_jupyter_fixture(
    state: Arc<JupyterState>,
) -> (String, std::net::SocketAddr, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let base = format!("http://{addr}");
    let handle = std::thread::spawn(move || {
        for stream in listener.incoming() {
            if state.stop.load(Ordering::SeqCst) {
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
            let method = parts.next().unwrap_or_default().to_string();
            let path = parts.next().unwrap_or_default().to_string();
            let mut content_len = 0usize;
            let mut is_ws = false;
            let mut ws_key = String::new();
            let mut got_proxy_hdr = false;
            loop {
                let mut h = String::new();
                if reader.read_line(&mut h).unwrap_or(0) == 0 || h == "\r\n" || h == "\n" {
                    break;
                }
                if let Some((k, v)) = h.split_once(':') {
                    let k = k.trim().to_ascii_lowercase();
                    let v = v.trim();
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
                if let Some(code) = state.reject_ws_status {
                    let resp = format!(
                        "HTTP/1.1 {code} Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    );
                    let _ = stream.write_all(resp.as_bytes());
                    let _ = stream.flush();
                    continue;
                }
                let accept = ws::websocket_accept(&ws_key);
                let resp = format!(
                    "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n"
                );
                stream.write_all(resp.as_bytes()).unwrap();
                stream.flush().unwrap();
                let mut hdr = [0u8; 2];
                reader.read_exact(&mut hdr).unwrap();
                let len = match hdr[1] & 0x7f {
                    126 => {
                        let mut b = [0u8; 2];
                        reader.read_exact(&mut b).unwrap();
                        u16::from_be_bytes(b) as usize
                    }
                    n => n as usize,
                };
                let mut mask = [0u8; 4];
                reader.read_exact(&mut mask).unwrap();
                let mut payload = vec![0u8; len];
                reader.read_exact(&mut payload).unwrap();
                for (i, b) in payload.iter_mut().enumerate() {
                    *b ^= mask[i & 3];
                }
                state.ws_cmds.lock().unwrap().push(String::from_utf8(payload).unwrap());
                state.started.store(true, Ordering::SeqCst);
                continue;
            }
            let mut body = vec![0u8; content_len];
            if content_len > 0 {
                reader.read_exact(&mut body).unwrap();
            }
            // Mimic Jupyter's default `allow_hidden = False`: refuse any path segment starting with `.`.
            let has_hidden = path.split('?').next().unwrap_or("").split('/').any(|seg| seg.starts_with('.'));
            let (status, resp_body) = if has_hidden {
                (404, r#"{"message":"hidden files disabled"}"#.to_string())
            } else if method == "POST" && path == "/api/terminals" {
                (200, r#"{"name":"1"}"#.to_string())
            } else if method == "PUT" && path.starts_with("/api/contents/content/") {
                state.put_paths.lock().unwrap().push(path.clone());
                (201, r#"{"name":"ok"}"#.to_string())
            } else if method == "GET" && path == "/api/contents/content/folo-worker-started?content=1" {
                if state.started.load(Ordering::SeqCst) {
                    (200, r#"{"content":"started\n"}"#.to_string())
                } else {
                    (404, "{}".to_string())
                }
            } else if method == "GET" && path == "/api/contents/content/folo-worker-failed?content=1" {
                if state.failed.load(Ordering::SeqCst) {
                    (200, r#"{"content":"exit 1\n"}"#.to_string())
                } else {
                    (404, "{}".to_string())
                }
            } else if method == "GET" && path == "/api/contents/content/folo-worker-url?content=1" {
                if state.ready.load(Ordering::SeqCst) {
                    (200, r#"{"content":"https://sunny-owl.trycloudflare.com\n"}"#.to_string())
                } else {
                    (404, "{}".to_string())
                }
            } else {
                (404, "{}".to_string())
            };
            let reply = format!(
                "HTTP/1.1 {status} OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                resp_body.len()
            );
            let _ = stream.write_all(reply.as_bytes());
            let _ = stream.flush();
        }
    });
    (base, addr, handle)
}

#[test]
fn check_reads_subscription_tier_and_passes_quota_project() {
    let f = Fixture::serve(vec![
        oauth_ok(),
        Answer::json(200, r#"{"name":"subscription","tier":"SUBSCRIPTION_TIER_PRO_PLUS"}"#),
    ]);
    let colab = Colab::with_urls(f.base(), f.url("/token"));
    let acc = colab.check(&adc_values()).unwrap();
    assert_eq!(acc.label.as_deref(), Some("Colab Pro+ / AI Ultra"));
    assert_eq!(acc.balance_usd, None);
    let reqs = f.requests();
    assert_eq!(reqs[1].path, "/v1beta/subscription");
    assert_eq!(reqs[1].header("x-goog-user-project"), Some("my-quota-proj"));
}

#[test]
fn offers_lists_only_eligible_gpus_sorted_by_tier() {
    let f = Fixture::serve(vec![
        oauth_ok(),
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
    let offers = colab.offers(&adc_values()).unwrap();
    let ids: Vec<&str> = offers.iter().map(|o| o.id.as_str()).collect();
    assert_eq!(ids, ["T4@SHAPE_STANDARD", "L4", "A100@SHAPE_HIGHMEM"]);
    assert!(offers.iter().all(|o| o.price_per_hour.is_none()));
    assert_eq!(offers[2].detail.as_deref(), Some("Colab Compute Units · High-RAM"));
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
fn launch_flattens_spec_bootstraps_under_content_and_prioritizes_failure_marker() {
    let jstate = JupyterState::new(None);
    let (jupyter_base, jaddr, jupyter_thread) = spawn_jupyter_fixture(jstate.clone());
    let rt_json = serde_json::json!({
        "name": "runtimes/folo-run-1-ab",
        "connectionInfo": { "url": jupyter_base, "token": PROXY_TOKEN, "expireTime": "2026-12-06T20:00:00Z" }
    });
    let f = Fixture::serve(vec![
        oauth_ok(),
        Answer::json(200, r#"{"name":"operations/op-1","done":false}"#),
        Answer::json(
            200,
            serde_json::json!({"name": "operations/op-1", "done": true, "response": rt_json}).to_string(),
        ),
        Answer::json(200, rt_json.to_string()), // state 1: Starting
        Answer::json(200, rt_json.to_string()), // state 2: Running
        Answer::json(200, rt_json.to_string()), // state 3: Stopped (failed marker beats stale url)
        Answer::json(200, serde_json::json!({"runtimes": [rt_json]}).to_string()), // find
        Answer::json(200, "{}"),                // delete
    ]);
    let colab = Colab::with_urls(f.base(), f.url("/token"));
    let v = adc_values();
    let spec = LaunchSpec {
        name: "folo-run_1-ab".into(),
        offer_id: "A100@SHAPE_HIGHMEM".into(),
        disk_gb: 40,
        token: WORKER_TOKEN.into(),
        lifetime_s: 3600,
        worker_base_url: "https://example.com/folo".into(),
    };
    let id = colab.launch(&v, &spec).unwrap();
    assert_eq!(id, "folo-run-1-ab");
    let create_req = f
        .requests()
        .into_iter()
        .find(|r| r.method == "POST" && r.path.starts_with("/v1beta/runtimes?"))
        .unwrap();
    assert_eq!(
        create_req.json(),
        serde_json::json!({
            "runtimeSpec": {
                "variant": "VARIANT_GPU",
                "accelerator": "A100",
                "shape": "SHAPE_HIGHMEM"
            }
        })
    );
    assert_eq!(
        *jstate.put_paths.lock().unwrap(),
        vec!["/api/contents/content/folo-token", "/api/contents/content/folo-worker.sh"]
    );
    assert_eq!(colab.state(&v, &id).unwrap(), InstanceState::Starting);
    jstate.ready.store(true, Ordering::SeqCst);
    assert_eq!(colab.state(&v, &id).unwrap(), InstanceState::running("https://sunny-owl.trycloudflare.com"));
    // Even if URL marker still exists, failure marker takes precedence.
    jstate.failed.store(true, Ordering::SeqCst);
    assert_eq!(colab.state(&v, &id).unwrap(), InstanceState::Stopped);
    assert_eq!(colab.find(&v, "folo-run_1-ab").unwrap(), vec!["folo-run-1-ab"]);
    colab.terminate(&v, &id).unwrap();

    jstate.stop.store(true, Ordering::SeqCst);
    let _ = std::net::TcpStream::connect(jaddr);
    jupyter_thread.join().unwrap();

    let ws = jstate.ws_cmds.lock().unwrap();
    assert_eq!(ws.len(), 1);
    assert!(ws[0].contains("/content/folo-worker.sh") && !ws[0].contains(WORKER_TOKEN));
}

#[test]
fn failed_ws_upgrade_followed_by_failed_delete_returns_unavailable_to_keep_reaper_armed() {
    let jstate = JupyterState::new(Some(401));
    let (jupyter_base, jaddr, jupyter_thread) = spawn_jupyter_fixture(jstate.clone());
    let rt_json = serde_json::json!({
        "name": "runtimes/folo-run-2-cd",
        "connectionInfo": { "url": jupyter_base, "token": PROXY_TOKEN }
    });
    let f = Fixture::serve(vec![
        oauth_ok(),
        Answer::json(
            200,
            serde_json::json!({"name": "operations/op-2", "done": true, "response": rt_json}).to_string(),
        ),
        Answer::json(500, r#"{"error":{"message":"internal delete failure"}}"#),
    ]);
    let colab = Colab::with_urls(f.base(), f.url("/token"));
    let spec = LaunchSpec {
        name: "folo-run_2-cd".into(),
        offer_id: "T4".into(),
        disk_gb: 20,
        token: WORKER_TOKEN.into(),
        lifetime_s: 3600,
        worker_base_url: "https://example.com/folo".into(),
    };
    let err = colab.launch(&adc_values(), &spec).unwrap_err();
    assert_error(
        &err,
        ErrorKind::Unavailable,
        "cleanup of Colab runtime folo-run-2-cd also failed",
        &[PROXY_TOKEN, WORKER_TOKEN],
    );

    jstate.stop.store(true, Ordering::SeqCst);
    let _ = std::net::TcpStream::connect(jaddr);
    jupyter_thread.join().unwrap();
}

#[test]
fn operation_error_scrubs_access_token_and_script_parses_with_bash() {
    let f = Fixture::serve(vec![
        oauth_ok(),
        Answer::json(
            200,
            r#"{"name":"operations/op-err","done":true,"error":{"code":8,"message":"quota exhausted ya29.colab_access_1"}}"#,
        ),
    ]);
    let colab = Colab::with_urls(f.base(), f.url("/token"));
    let spec = LaunchSpec {
        name: "folo-run_3-ef".into(),
        offer_id: "A100".into(),
        disk_gb: 20,
        token: WORKER_TOKEN.into(),
        lifetime_s: 3600,
        worker_base_url: "https://example.com/folo".into(),
    };
    let err = colab.launch(&adc_values(), &spec).unwrap_err();
    assert_error(
        &err,
        ErrorKind::Refused,
        "quota exhausted",
        &["ya29.colab_access_1", REFRESH, CLIENT_SECRET],
    );

    let script = bootstrap_script("https://example.com/it's", 7878, 3600, false, None).unwrap();
    assert!(script.contains("--allow-host \"$TUNNEL_HOST\" --tensor-cores"));
    assert!(script.contains("/usr/lib64-nvidia"));
    assert!(script.contains("HEALTH_OK"));
    assert!(script.contains("WATCHDOG_PID"));
    assert!(!script.contains(WORKER_TOKEN));
    if let Some(res) = bash_syntax(&script) {
        assert_eq!(res, Ok(()), "{script}");
    }
}

#[test]
fn rejects_static_tokens_and_service_accounts_and_keeps_op_poll_429_unavailable() {
    let f = Fixture::serve(vec![
        oauth_ok(),
        Answer::json(200, r#"{"name":"operations/op-429","done":false}"#),
        Answer::json(429, r#"{"error":{"message":"rate limited"}}"#),
        Answer::json(429, r#"{"error":{"message":"rate limited"}}"#),
        Answer::json(429, r#"{"error":{"message":"rate limited"}}"#),
        Answer::json(429, r#"{"error":{"message":"rate limited"}}"#),
        Answer::empty(404), // best-effort cleanup DELETE after poll failure
    ]);
    let colab = Colab::with_urls(f.base(), f.url("/token"));

    // Static ~1h OAuth2 access tokens are rejected because Colab cannot auto-delete on its own.
    let static_err = colab.check(&kv(&[("credentials_key", "ya29.short_lived_static_token")])).unwrap_err();
    assert_eq!(static_err.kind, ErrorKind::Invalid);
    assert!(static_err.message.contains("refreshable user OAuth credentials"));

    // Service accounts are likewise rejected for Colab.
    let sa = r#"{"type":"service_account","client_email":"sa@proj.iam.gserviceaccount.com","private_key":"-----BEGIN PRIVATE KEY-----\nAAAA\n-----END PRIVATE KEY-----"}"#;
    let sa_err = colab.check(&kv(&[("credentials_key", sa)])).unwrap_err();
    assert_eq!(sa_err.kind, ErrorKind::Invalid);

    // Accepted CreateRuntime whose operation GET hits sustained 429 must stay Unavailable (not Refused)
    // so the control plane keeps its ledger entry armed for the reaper.
    let spec = LaunchSpec {
        name: "folo-run_4-gh".into(),
        offer_id: "T4".into(),
        disk_gb: 20,
        token: WORKER_TOKEN.into(),
        lifetime_s: 3600,
        worker_base_url: "https://example.com/folo".into(),
    };
    let poll_err = colab.launch(&adc_values(), &spec).unwrap_err();
    assert_eq!(poll_err.kind, ErrorKind::Unavailable);
}
