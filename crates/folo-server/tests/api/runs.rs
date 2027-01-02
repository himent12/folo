//! Runs lifecycle, SSE events, log history, queue control, `folo2` end-to-end API, and mock cloud over HTTP.

use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use folo_server::api::*;
use folo_server::mock::MockCloud;
use folo_server::store::{FEATURE_FOLO2_ARCH, TileConfig, TtaConfig};
use folo_server::{MockStore, Store};
use folo_test_support::TestDir;
use http_body_util::BodyExt;
use serde_json::{Value, json};

use super::common::{Http, empty_req, merge, patch_folo_header, wait_async};

const RUN_TIMEOUT: Duration = Duration::from_secs(120);

async fn assert_arch(c: &Http, id: &str, arch: &str) -> Value {
    let (h, b) = c.bytes(&format!("/api/models/{id}")).await;
    assert_eq!(h.get("x-folo-arch").and_then(|v| v.to_str().ok()), Some(arch));
    serde_json::from_slice(&b).unwrap()
}

fn mock_cloud(cloud: MockCloud) -> (Arc<MockStore>, Http) {
    let store = Arc::new(MockStore::with_cloud(cloud));
    (store.clone(), Http::from_store(store))
}

#[tokio::test]
async fn mock_runs_queue_logs_sse_and_folo2() {
    let (c, server, store) = Http::mock();
    assert!(c.has_feature(FEATURE_FOLO2_ARCH).await);
    let list: RunList = c.get("/api/runs").await;
    let live = list.runs.iter().find(|r| r.status == RunStatus::Running).unwrap();
    let failed = list.runs.iter().find(|r| r.status == RunStatus::Failed).unwrap();
    let done = list.runs.iter().find(|r| r.status == RunStatus::Completed && r.cloud.is_none()).unwrap();

    // 1. Metrics, samples, logs, and error codes.
    let m = c.run_metrics(&done.id).await;
    assert_eq!((m.steps.len() as u64, m.epochs.len() as u32), (done.step, done.epochs));
    let thin: RunMetrics = c.get(&format!("/api/runs/{}/metrics?every=100", done.id)).await;
    assert!(thin.steps.last().unwrap().step == done.step && thin.steps.len() as u64 <= done.step / 100 + 1);
    assert_eq!(
        (c.run_samples(&done.id, "?epoch=5").await.epoch, c.run_samples(&done.id, "").await.epoch),
        (5, done.epochs)
    );
    let all: RunLogs = c.get(&format!("/api/runs/{}/logs?limit=5000", done.id)).await;
    assert_eq!(
        c.get::<RunLogs>(&format!("/api/runs/{}/logs?limit=5", done.id)).await.lines,
        all.lines[all.lines.len() - 5..]
    );
    c.err_gets(&[
        (&format!("/api/runs/{}/samples?epoch=9999", done.id), 404, "epoch_not_available"),
        (&format!("/api/runs/{}/logs?limit=x", done.id), 400, "invalid_query"),
        ("/api/runs/run_none/logs", 404, "run_not_found"),
        ("/api/runs/run_none/events", 404, "run_not_found"),
    ])
    .await;

    // 2. Run lifecycle: create -> stop while queued (logs match SSE) -> delete; active delete/stop guards; validation.
    let ds = c.ds_list().await[0].id.clone();
    let cfg = json!({ "dataset_id": ds, "arch": "folo-s", "epochs": 5 });
    let run: Run = c.created("/api/runs", cfg.clone()).await;
    assert_eq!((run.status, &*run.name, run.config.batch), (RunStatus::Queued, "shapes-1k-s", 16));
    let mut sse = c.run_sse(&run.id).await;
    assert_eq!(c.run_stop(&run.id).await.status, RunStatus::Stopping);
    let mut sse_logs = Vec::new();
    sse.until(Duration::from_secs(5), |n, d| match n {
        "log" => {
            sse_logs.push(serde_json::from_str::<LogLine>(d).unwrap().message);
            false
        }
        "status" => match serde_json::from_str::<StatusEvent>(d).unwrap().status {
            RunStatus::Stopping => {
                store.pass_time(Duration::from_secs(2));
                false
            }
            RunStatus::Stopped => true,
            _ => false,
        },
        _ => false,
    })
    .await;
    assert_eq!(c.run_logs(&run.id).await.lines.into_iter().map(|l| l.message).collect::<Vec<_>>(), sse_logs);
    c.run_del(&run.id).await;
    c.err_get(&format!("/api/runs/{}", run.id), 404, "run_not_found").await;

    let r2: Run = c.post("/api/runs", cfg).await;
    store.pass_time(Duration::from_secs(5));
    c.err_del(&format!("/api/runs/{}", r2.id), 409, "run_active").await;
    c.err(empty_req("POST", &format!("/api/runs/{}/stop", done.id)), 409, "run_not_active").await;
    c.run_stop(&r2.id).await;
    store.pass_time(Duration::from_secs(2));
    c.run_del(&r2.id).await;

    c.err_posts(
        "/api/runs",
        &[
            (json!({ "dataset_id": ds, "imgsz": 100 }), 400, "invalid_config", "imgsz"),
            (json!({ "dataset_id": "ds_none" }), 404, "dataset_not_found", ""),
            (json!({ "epochs": 3 }), 422, "invalid_body", ""),
        ],
    )
    .await;
    assert_eq!(
        c.send(Request::post("/api/runs").body(Body::from(r#"{"dataset_id":"x"}"#)).unwrap()).await.0,
        StatusCode::UNSUPPORTED_MEDIA_TYPE
    );

    // 3. Queue move & invalid queue error codes.
    let [a, q] = c.enqueue(["qa", "qc"].map(|n| json!({ "dataset_id": ds, "name": n, "epochs": 50 }))).await;
    assert_eq!(c.run_queue(&q, json!({ "action": "top" })).await.queue_position, Some(1));
    c.err_post(&format!("/api/runs/{}/queue", done.id), json!({ "action": "top" }), 409, "run_not_queued")
        .await;
    c.err_post(&format!("/api/runs/{a}/queue"), json!({ "action": "sideways" }), 422, "invalid_body").await;
    for id in [&a, &q] {
        c.run_stop(id).await;
    }

    // 4. SSE hub cleanup & graceful stream close on shutdown.
    let mut sf = c.run_sse(&failed.id).await;
    let fst: StatusEvent = serde_json::from_str(&sf.read_n(1, Duration::from_secs(2)).await[0].1).unwrap();
    assert!(fst.status == RunStatus::Failed && store.hub_state(&failed.id) == (1, false));
    drop(sf);
    let (mut s_a, mut s_b) = (c.run_sse(&live.id).await, c.run_sse(&live.id).await);
    assert_eq!(store.hub_state(&live.id), (2, true));
    assert_eq!(s_a.read_n(4, Duration::from_secs(5)).await.len(), 4);
    drop(s_a);
    assert_eq!((s_b.read_n(2, Duration::from_secs(5)).await.len(), store.hub_state(&live.id).0), (2, 1));
    drop(s_b);
    wait_async("ticker exits", folo_server::mock::TICK * 20, || async {
        (store.hub_state(&live.id) == (0, false)).then_some(())
    })
    .await;
    let mut s_c = c.run_sse(&live.id).await;
    assert_eq!(s_c.read_n(1, Duration::from_secs(5)).await.len(), 1);
    server.close_streams();
    assert!(
        tokio::time::timeout(Duration::from_secs(5), async { while s_c.body.frame().await.is_some() {} })
            .await
            .is_ok()
    );
}

#[tokio::test]
async fn folo2_real_store_http_contract_and_mock_cloud() {
    // 1. RealStore `folo2-n` train -> val diagnostics -> predict options -> export -> tampered arch header -> resume guard.
    let dir = TestDir::new("api-folo2-real");
    let (c, store) = Http::real(dir.to_path_buf());
    let ds = c.synth_ds("v2-shapes", 8).await;
    let created: Run = c.post("/api/runs", json!({ "dataset_id": ds.id, "name": "real-v2", "arch": "folo2-n", "epochs": 1, "batch": 4, "imgsz": 64, "device": "cpu" })).await;
    assert!(c.run_cli(&created.id).await.cli.contains("--model folo2-n"));
    let done = c
        .wait_run(&created.id, RUN_TIMEOUT, |r| !matches!(r.status, RunStatus::Queued | RunStatus::Running))
        .await;
    assert_eq!(done.status, RunStatus::Completed);
    let mid = done.model_id.unwrap();
    assert_eq!(assert_arch(&c, &mid, "folo2-n").await["arch_name"], json!("folo2-n"));

    c.err_posts("/api/runs", &[
        (json!({ "dataset_id": ds.id, "arch": "folo2-n", "epochs": 1, "compute": { "connection_id": "cc_missing", "offer_id": "off_missing" } }), 404, "connection_not_found", ""),
        (json!({ "dataset_id": ds.id, "arch": "folo2-n", "epochs": 1, "lrf": 0.0, "device": "cpu" }), 400, "invalid_config", ""),
        (json!({ "resume_run_id": created.id, "arch": "folo-n" }), 409, "run_not_resumable", ""),
    ]).await;

    let val: Value = c
        .post("/api/val", json!({ "model_id": mid, "dataset_id": ds.id, "diagnostics": true, "worst": 2 }))
        .await;
    assert!(val["imgsz"] == 64 && val["diagnostics"]["images_diagnosed"].as_u64().unwrap() >= 1);
    let img_id = c.ds_imgs(&ds.id, "?split=val&limit=1").await.images[0].id.clone();
    let pred = |extra| {
        merge(json!({ "model_id": mid, "dataset_id": ds.id, "image_id": img_id, "conf": 0.01 }), extra)
    };
    let tile =
        TileConfig { tile_width: 32, tile_height: 32, overlap_x: 0.2, overlap_y: 0.2, ..Default::default() };
    for extra in [
        json!({}),
        json!({ "tile": tile }),
        json!({ "tta": TtaConfig { scales: vec![1.0], ..Default::default() } }),
        json!({ "fusion": "sebf", "score": "dfl-cgr-diou", "fusion_iou": 0.78, "nms_kind": "diou", "iou_alpha": 0.25 }),
    ] {
        assert_eq!(c.predict(pred(extra)).await.image.width, 64);
    }
    c.err_post(
        "/api/predict",
        pred(json!({ "nms_kind": "soft_linear", "score": "dfl-cgr" })),
        400,
        "invalid_body",
    )
    .await;

    let ex_f16 = c.model_export(&mid, json!({ "format": "folo-f16" })).await;
    let ex_onnx = c.model_export(&mid, json!({ "format": "onnx", "dynamic_batch": true })).await;
    let has_names = |b: &[u8]| {
        let s = String::from_utf8_lossy(b);
        s.contains("\"0\":\"circle\"") && s.contains("\"1\":\"square\"")
    };
    assert!(
        has_names(&std::fs::read(&ex_onnx.path).unwrap())
            && has_names(&c.bytes(&format!("/api/models/{mid}/weights?format=onnx")).await.1)
    );
    assert!(c.model_eval(&mid).await.images >= 1);

    let tampered = patch_folo_header(&std::fs::read(&ex_f16.path).unwrap(), |h| {
        h["__metadata__"]["folo.arch"] = json!("folo-n")
    });
    std::fs::create_dir_all(dir.join("models")).unwrap();
    std::fs::write(dir.join("models/tampered-v2.folo"), tampered).unwrap();
    assert_arch(&c, &c.model_id("tampered-v2").await, "folo2-n").await;
    // Stopped folo2 run refuses arch switch on resume (`400 invalid_config`) and accepts matching `folo2-n`.
    store.hold_runs_after_epochs(true);
    let long: Run = c.post("/api/runs", json!({ "dataset_id": ds.id, "name": "v2-resume", "arch": "folo2-n", "epochs": 2, "batch": 4, "imgsz": 64, "device": "cpu" })).await;
    c.wait_run(&long.id, RUN_TIMEOUT, |r| r.epoch >= 1).await;
    c.run_stop(&long.id).await;
    c.wait_run(&long.id, RUN_TIMEOUT, |r| r.status == RunStatus::Stopped).await;
    store.hold_runs_after_epochs(false);
    c.err_post("/api/runs", json!({ "resume_run_id": long.id, "arch": "folo-n" }), 400, "invalid_config")
        .await;
    assert_eq!(
        c.post::<Run>("/api/runs", json!({ "resume_run_id": long.id, "arch": "folo2-n" })).await.id,
        long.id
    );
    assert_eq!(
        c.wait_run(&long.id, RUN_TIMEOUT, |r| !r.status.is_active()).await.status,
        RunStatus::Completed
    );
    store.shutdown();

    // 2. MockCloud modes (`On`, `NoConnection`, `Off`).
    let (_, app) = mock_cloud(MockCloud::On);
    assert!(app.has_feature("cloud").await);
    let ids: Vec<_> = app.get::<Value>("/api/cloud/providers").await["providers"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p["id"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(ids, ["runpod", "colab", "gcp", "remote"]);
    assert!(mock_cloud(MockCloud::NoConnection).0.cloud_connections().unwrap().is_empty());
    let (s_off, app_off) = mock_cloud(MockCloud::Off);
    assert!(!s_off.features().contains(&"cloud"));
    app_off.err_get("/api/cloud/providers", 501, "not_implemented").await;
}
