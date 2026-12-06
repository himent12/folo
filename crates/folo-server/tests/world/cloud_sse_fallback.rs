//! Regression test: cloud world training over proxies that do not support SSE (such as Cloudflare Quick Tunnels
//! used by Google Colab) falls back to REST polling and still finishes and downloads weights cleanly.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::http::StatusCode;
use axum::middleware::{self, Next};
use axum::response::IntoResponse;
use folo_server::api::*;
use folo_server::cloud::Tuning;
use folo_server::{RealStore, Store};
use folo_test_support::TestDir;
use serde_json::json;

use super::common::{Http, wait_async};

#[derive(Clone, Copy)]
enum SseProxyMode {
    BadGateway,
    EmptyStream,
}

/// Serves a real FOLO worker whose `/api/world/runs/*/events` SSE route either fails with `502 Bad Gateway`
/// or immediately returns an empty `200 OK` `text/event-stream` (mimicking proxies like Cloudflare Quick
/// Tunnels that reject or buffer SSE) while all REST routes work normally.
async fn start_no_sse_worker(
    store: Arc<dyn Store>,
    mode: SseProxyMode,
) -> (
    String,
    Arc<AtomicUsize>,
    Arc<Mutex<HashMap<String, usize>>>,
    tokio::sync::oneshot::Sender<()>,
    tokio::task::JoinHandle<()>,
) {
    let png_hits = Arc::new(Mutex::new(HashMap::<String, usize>::new()));
    let sse_calls = Arc::new(AtomicUsize::new(0));
    let hits_for_mw = Arc::clone(&png_hits);
    let sse_for_mw = Arc::clone(&sse_calls);
    let srv = folo_server::Server::new(store.clone(), folo_server::Options::default());
    let app = srv.router().layer(middleware::from_fn(move |req: axum::extract::Request, next: Next| {
        let hits = Arc::clone(&hits_for_mw);
        let calls = Arc::clone(&sse_for_mw);
        async move {
            let p = req.uri().path().to_string();
            if p.starts_with("/api/world/runs/") && p.ends_with("/events") {
                calls.fetch_add(1, Ordering::SeqCst);
                return match mode {
                    SseProxyMode::BadGateway => (StatusCode::BAD_GATEWAY, "sse unsupported").into_response(),
                    SseProxyMode::EmptyStream => {
                        (StatusCode::OK, [(axum::http::header::CONTENT_TYPE, "text/event-stream")], "")
                            .into_response()
                    }
                };
            }
            if p.starts_with("/api/world/runs/") && p.ends_with(".png") {
                *hits.lock().unwrap().entry(p).or_insert(0) += 1;
            }
            next.run(req).await
        }
    }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = stop_rx.await;
                srv.close_streams();
            })
            .await;
        let _ = tokio::task::spawn_blocking(move || store.shutdown()).await;
    });
    (format!("http://{addr}"), sse_calls, png_hits, stop_tx, handle)
}

async fn run_sse_fallback_case(tag: &str, mode: SseProxyMode) {
    let worker_dir = TestDir::new(&format!("world-cloud-{tag}-worker"));
    let worker_store: Arc<dyn Store> =
        Arc::new(RealStore::open(worker_dir.to_path_buf()).device("cpu").tiny_world_scale(true));
    let (worker_url, sse_calls, png_hits, worker_stop, worker_task) =
        start_no_sse_worker(worker_store, mode).await;

    let ctrl_dir = TestDir::new(&format!("world-cloud-{tag}-ctrl"));
    let tuning = Tuning {
        poll: Duration::from_millis(120),
        poll_max: Duration::from_millis(250),
        remote_boot_timeout: Duration::from_secs(15),
        lost_grace: Duration::from_secs(5),
        require_gpu: false,
        ..Tuning::default()
    };
    let ctrl_store = Arc::new(
        RealStore::open_with_cloud(ctrl_dir.to_path_buf(), folo_cloud::providers(), tuning).device("cpu"),
    );
    let c = Http::from_store(ctrl_store.clone() as Arc<dyn Store>);

    let conn: CloudConnection = c
        .created(
            "/api/cloud/connections",
            json!({
                "provider": "remote",
                "name": format!("colab-{tag}"),
                "values": { "url": worker_url, "token": "" }
            }),
        )
        .await;
    let ds: WorldDataset = c
        .created(
            "/api/world/datasets/synthetic",
            json!({
                "name": format!("{tag}-arena"),
                "env": "arena",
                "episodes": 3,
                "steps": 5,
                "resolution": 32,
                "val_fraction": 0.34,
                "seed": 11
            }),
        )
        .await;
    let offers: serde_json::Value = c.get(&format!("/api/cloud/connections/{}/offers", conn.id)).await;
    let offer_id = offers["offers"][0]["id"].as_str().expect("remote worker offers at least one device");
    let started = std::time::Instant::now();
    let run: WorldRun = c
        .created(
            "/api/world/runs",
            json!({
                "dataset_id": ds.id,
                "name": format!("{tag}-world-run"),
                "epochs": 1,
                "batch": 4,
                "imgsz": 32,
                "context_frames": 2,
                "rollout_horizon": 2,
                "denoise_steps": 1,
                "compute": { "connection_id": conn.id, "offer_id": offer_id }
            }),
        )
        .await;

    let done = wait_async("world run completes over no-SSE proxy", Duration::from_secs(60), || async {
        let cur: WorldRun = c.get(&format!("/api/world/runs/{}", run.id)).await;
        (!cur.status.is_active() && cur.cloud.as_ref().is_some_and(|cl| cl.phase == CloudPhase::Released))
            .then_some(cur)
    })
    .await;
    let elapsed = started.elapsed();
    assert_eq!(done.status, RunStatus::Completed, "run failed: {:?}", done.error);
    assert!(done.model_id.is_some(), "expected downloaded model_id");
    assert!(ctrl_dir.join("world/runs").join(&run.id).join("weights/best.folo").is_file());
    let metrics: WorldRunMetrics = c.get(&format!("/api/world/runs/{}/metrics", run.id)).await;
    assert!(!metrics.epochs.is_empty(), "REST fallback must mirror epoch metrics");
    let sse_n = sse_calls.load(Ordering::SeqCst);
    assert!(sse_n >= 1, "expected at least one SSE attempt");
    // Ensure immediate empty SSE EOF is paced by `t.poll` (120 ms) rather than spinning tightly.
    let max_expected = (elapsed.as_millis() / 60).max(5) as usize + 10;
    assert!(sse_n <= max_expected, "SSE polling spun without pacing: {sse_n} calls in {elapsed:?}");
    {
        let hits = png_hits.lock().unwrap();
        assert!(!hits.is_empty(), "expected at least one world sample filmstrip PNG to be fetched");
        for (path, count) in hits.iter() {
            assert_eq!(*count, 1, "sample filmstrip {path} was re-downloaded {count} times");
        }
    }

    let _ = worker_stop.send(());
    let _ = worker_task.await;
    tokio::task::spawn_blocking(move || ctrl_store.shutdown()).await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn cloud_world_run_completes_via_rest_polling_when_proxy_rejects_or_buffers_sse() {
    run_sse_fallback_case("502", SseProxyMode::BadGateway).await;
    run_sse_fallback_case("eof", SseProxyMode::EmptyStream).await;
}
