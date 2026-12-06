use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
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

/// Starts a loopback HTTP + WebSocket fixture that handles both Jupyter REST calls and `/terminals/websocket/*`.
fn spawn_jupyter_fixture(
    recorded_ws: Arc<Mutex<Vec<String>>>,
    worker_url_ready: Arc<std::sync::atomic::AtomicBool>,
) -> (String, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let base = format!("http://{addr}");
    let handle = std::thread::spawn(move || {
        // Expect 7 connections: PUT token, PUT script, POST terminals, WS terminal, GET url (404), GET failed (404), GET url (200).
        for _ in 0..7 {
            let Ok((mut stream, _)) = listener.accept() else { break };
            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut line = String::new();
            if reader.read_line(&mut line).unwrap_or(0) == 0 {
                break;
            }
            let mut parts = line.split_whitespace();
            let method = parts.next().unwrap_or_default().to_string();
            let path = parts.next().unwrap_or_default().to_string();
            let mut content_len = 0usize;
            let mut is_ws = false;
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
                    } else if k == "x-colab-runtime-proxy-token" && v == PROXY_TOKEN {
                        got_proxy_hdr = true;
                    }
                }
            }
            assert!(got_proxy_hdr, "missing proxy token header on {method} {path}");
            if is_ws {
                let resp = "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: dummy\r\n\r\n";
                stream.write_all(resp.as_bytes()).unwrap();
                stream.flush().unwrap();
                // Read one masked text frame.
                let mut hdr = [0u8; 2];
                reader.read_exact(&mut hdr).unwrap();
                let len_byte = hdr[1] & 0x7f;
                let len = match len_byte {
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
                recorded_ws.lock().unwrap().push(String::from_utf8(payload).unwrap());
                continue;
            }
            let mut body = vec![0u8; content_len];
            if content_len > 0 {
                reader.read_exact(&mut body).unwrap();
            }
            let (status, resp_body) = if method == "POST" && path == "/api/terminals" {
                (200, r#"{"name":"1"}"#.to_string())
            } else if method == "PUT" && path.starts_with("/api/contents/") {
                (201, r#"{"name":"ok"}"#.to_string())
            } else if method == "GET" && path.starts_with("/api/contents/.folo-worker-url") {
                if worker_url_ready.load(std::sync::atomic::Ordering::SeqCst) {
                    (200, r#"{"content":"https://sunny-owl.trycloudflare.com\n"}"#.to_string())
                } else {
                    (404, r#"{"message":"Not Found"}"#.to_string())
                }
            } else if method == "GET" && path.starts_with("/api/contents/.folo-worker-failed") {
                (404, r#"{"message":"Not Found"}"#.to_string())
            } else {
                (404, "{}".to_string())
            };
            let reply = format!(
                "HTTP/1.1 {status} OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                resp_body.len()
            );
            stream.write_all(reply.as_bytes()).unwrap();
            stream.flush().unwrap();
        }
    });
    (base, handle)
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
fn launch_polls_lro_bootstraps_over_ws_and_polls_ready_url() {
    let ws_msgs = Arc::new(Mutex::new(Vec::new()));
    let ready = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let (jupyter_base, jupyter_thread) = spawn_jupyter_fixture(ws_msgs.clone(), ready.clone());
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
        Answer::json(200, rt_json.to_string()), // state 1: Starting (404 url + 404 failed)
        Answer::json(200, rt_json.to_string()), // state 2: Running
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
    assert_eq!(colab.state(&v, &id).unwrap(), InstanceState::Starting);
    ready.store(true, std::sync::atomic::Ordering::SeqCst);
    assert_eq!(colab.state(&v, &id).unwrap(), InstanceState::running("https://sunny-owl.trycloudflare.com"));
    assert_eq!(colab.find(&v, "folo-run_1-ab").unwrap(), vec!["folo-run-1-ab"]);
    colab.terminate(&v, &id).unwrap();
    jupyter_thread.join().unwrap();

    let ws = ws_msgs.lock().unwrap();
    assert_eq!(ws.len(), 1);
    assert!(ws[0].contains("folo-worker.sh") && !ws[0].contains(WORKER_TOKEN));
}

#[test]
fn failure_scrubs_secrets_and_script_parses_with_bash() {
    let f = Fixture::serve(vec![
        oauth_ok(),
        Answer::json(
            403,
            format!(
                r#"{{"error":{{"status":"PERMISSION_DENIED","message":"insufficient scopes {REFRESH}"}}}}"#
            ),
        ),
    ]);
    let colab = Colab::with_urls(f.base(), f.url("/token"));
    let err = colab.check(&adc_values()).unwrap_err();
    assert_error(&err, ErrorKind::Auth, "colaboratory", &[REFRESH, CLIENT_SECRET]);

    let script = bootstrap_script("https://example.com/it's", 7878, 3600).unwrap();
    assert!(script.contains("--allow-host \"$TUNNEL_HOST\" --tensor-cores"));
    assert!(script.contains("/usr/lib64-nvidia"));
    assert!(!script.contains(WORKER_TOKEN));
    if let Some(res) = bash_syntax(&script) {
        assert_eq!(res, Ok(()), "{script}");
    }
}
