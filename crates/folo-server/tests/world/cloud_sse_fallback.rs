//! Regression test: cloud world training over proxies that do not support SSE (such as Cloudflare Quick Tunnels
//! used by Google Colab) falls back to REST polling and still finishes and downloads weights cleanly.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use axum::http::StatusCode;
use axum::middleware::{self, Next};
use axum::response::IntoResponse;
use folo_server::api::*;
use folo_server::{RealStore, Store};
use folo_test_support::TestDir;
use serde_json::json;

use crate::common::Http;
use crate::{connect_remote, fast_cloud_tuning, synth_world, wait_wrun};

#[derive(Clone, Copy)]
enum SseProxyMode {
    BadGateway,
    EmptyStream,
}

async fn run_sse_fallback_case(tag: &str, mode: SseProxyMode) {
    let worker_dir = TestDir::new(&format!("world-cloud-{tag}-worker"));
    let worker_store: Arc<dyn Store> =
        Arc::new(RealStore::open(worker_dir.to_path_buf()).device("cpu").tiny_world_scale(true));
    let (png_hits, sse_calls) =
        (Arc::new(Mutex::new(HashMap::<String, usize>::new())), Arc::new(AtomicUsize::new(0)));
    let (hits_mw, calls_mw) = (Arc::clone(&png_hits), Arc::clone(&sse_calls));
    let srv = folo_server::Server::new(worker_store.clone(), folo_server::Options::default());
    let app = srv.router().layer(middleware::from_fn(move |req: axum::extract::Request, next: Next| {
        let (hits, calls) = (Arc::clone(&hits_mw), Arc::clone(&calls_mw));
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
    let worker_url = format!("http://{}", listener.local_addr().unwrap());
    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
    let worker_task = tokio::spawn(async move {
        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = stop_rx.await;
                srv.close_streams();
            })
            .await;
        let _ = tokio::task::spawn_blocking(move || worker_store.shutdown()).await;
    });

    let ctrl_dir = TestDir::new(&format!("world-cloud-{tag}-ctrl"));
    let tuning = fast_cloud_tuning(120, 5000);
    let ctrl_store = Arc::new(
        RealStore::open_with_cloud(ctrl_dir.to_path_buf(), folo_cloud::providers(), tuning).device("cpu"),
    );
    let c = Http::from_store(ctrl_store.clone() as Arc<dyn Store>);

    let (conn, offer_id) = connect_remote(&c, &format!("colab-{tag}"), &worker_url, "").await;
    let ds = synth_world(&c, &format!("{tag}-arena"), "arena", json!({ "seed": 11 })).await;
    let started = std::time::Instant::now();
    let run: WorldRun = c
        .created(
            "/api/world/runs",
            json!({
                "dataset_id": ds.id, "name": format!("{tag}-world-run"), "epochs": 1, "batch": 4, "imgsz": 32,
                "context_frames": 2, "rollout_horizon": 2, "denoise_steps": 1,
                "compute": { "connection_id": conn.id, "offer_id": offer_id }
            }),
        )
        .await;

    let done = wait_wrun(&c, &run.id, "no-SSE proxy completion", |r| {
        !r.status.is_active() && r.cloud.as_ref().is_some_and(|cl| cl.phase == CloudPhase::Released)
    })
    .await;
    let elapsed = started.elapsed();
    assert!(done.status == RunStatus::Completed && done.model_id.is_some(), "run failed: {:?}", done.error);
    assert!(ctrl_dir.join("world/runs").join(&run.id).join("weights/best.folo").is_file());
    assert!(
        !c.get::<WorldRunMetrics>(&format!("/api/world/runs/{}/metrics", run.id)).await.epochs.is_empty()
    );

    let sse_n = sse_calls.load(Ordering::SeqCst);
    let max_expected = (elapsed.as_millis() / 60).max(5) as usize + 10;
    assert!((1..=max_expected).contains(&sse_n), "SSE polling out of bounds: {sse_n} calls in {elapsed:?}");
    {
        let hits = png_hits.lock().unwrap();
        assert!(!hits.is_empty() && hits.values().all(|&n| n == 1), "sample filmstrip hits: {hits:?}");
    }

    let _ = stop_tx.send(());
    let _ = worker_task.await;
    tokio::task::spawn_blocking(move || ctrl_store.shutdown()).await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn cloud_world_run_completes_via_rest_polling_when_proxy_rejects_or_buffers_sse() {
    run_sse_fallback_case("502", SseProxyMode::BadGateway).await;
    run_sse_fallback_case("eof", SseProxyMode::EmptyStream).await;
}
