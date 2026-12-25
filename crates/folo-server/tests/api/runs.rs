//! Runs lifecycle, SSE events, log history, queue control, `folo2` end-to-end API, and mock cloud over HTTP.

use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use folo_server::api::*;
use folo_server::mock::{MockCloud, PHASE_S};
use folo_server::store::{FEATURE_FOLO2_ARCH, TileConfig, TtaConfig};
use folo_server::{MockStore, Store};
use folo_test_support::TestDir;
use http_body_util::BodyExt;
use serde_json::{Value, json};

use super::common::{Http, empty_req, merge, wait_async};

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
async fn runs_lifecycle() {
    let (c, _server, store) = Http::mock();
    let list: RunList = c.get("/api/runs").await;
    for st in [RunStatus::Running, RunStatus::Completed, RunStatus::Failed, RunStatus::Stopped] {
        assert!(list.runs.iter().any(|r| r.status == st));
    }
    let failed = list.runs.iter().find(|r| r.status == RunStatus::Failed).unwrap();
    assert!(failed.error.as_deref().unwrap().contains("out of memory"));
    let live = list.runs.iter().find(|r| r.status == RunStatus::Running).unwrap();
    assert!(live.epoch > 10 && live.eta_s.is_some() && live.best.is_some());

    let done = list.runs.iter().find(|r| r.status == RunStatus::Completed).unwrap();
    let m = c.run_metrics(&done.id).await;
    assert_eq!((m.steps.len() as u64, m.epochs.len() as u32), (done.step, done.epochs));
    let (first, last) = (&m.epochs[0], m.epochs.last().unwrap());
    assert!(last.train_loss.total < first.train_loss.total && last.val.map50_95 > first.val.map50_95);
    assert_eq!(done.best.unwrap().map50_95, m.epochs.iter().map(|e| e.val.map50_95).fold(0.0, f32::max));
    let thin: RunMetrics = c.get(&format!("/api/runs/{}/metrics?every=100", done.id)).await;
    assert_eq!(thin.steps.last().unwrap().step, done.step);
    assert!(thin.steps.len() as u64 <= done.step / 100 + 1);

    let s: RunSamples = c.get(&format!("/api/runs/{}/samples?epoch=5", done.id)).await;
    assert_eq!((s.epoch, s.samples.len()), (5, 16));
    assert!(s.samples.iter().all(|x| x.pred.iter().all(|p| p.score >= 0.25)));
    assert_eq!(c.get::<RunSamples>(&format!("/api/runs/{}/samples", done.id)).await.epoch, done.epochs);
    c.err_get(&format!("/api/runs/{}/samples?epoch=9999", done.id), 404, "epoch_not_available").await;

    let ds = c.ds_list().await[0].id.clone();
    let cfg = json!({ "dataset_id": ds, "arch": "folo-s", "epochs": 5 });
    let run: Run = c.created("/api/runs", cfg.clone()).await;
    assert_eq!(
        (run.status, &*run.name, run.config.batch, c.get::<RunList>("/api/runs").await.runs[0].id.as_str()),
        (RunStatus::Queued, "shapes-1k-s", 16, run.id.as_str())
    );
    c.del(&format!("/api/runs/{}", run.id)).await;
    c.err_get(&format!("/api/runs/{}", run.id), 404, "run_not_found").await;

    let run: Run = c.post("/api/runs", cfg).await;
    store.pass_time(Duration::from_secs(5));
    assert_eq!(c.run_get(&run.id).await.status, RunStatus::Running);
    c.err_del(&format!("/api/runs/{}", run.id), 409, "run_active").await;
    assert_eq!(c.run_stop(&run.id).await.status, RunStatus::Stopping);
    c.err(empty_req("POST", &format!("/api/runs/{}/stop", done.id)), 409, "run_not_active").await;
    store.pass_time(Duration::from_secs(2));
    assert_eq!(c.run_get(&run.id).await.status, RunStatus::Stopped);
    c.del(&format!("/api/runs/{}", run.id)).await;
    c.err_get(&format!("/api/runs/{}", run.id), 404, "run_not_found").await;

    assert_eq!(
        c.err_post("/api/runs", json!({ "dataset_id": ds, "name": "x".repeat(65) }), 400, "invalid_config")
            .await
            .message,
        "name: must be at most 64 characters"
    );
    c.err_posts(
        "/api/runs",
        &[
            (json!({ "dataset_id": ds, "imgsz": 100 }), 400, "invalid_config", "imgsz"),
            (json!({ "dataset_id": ds, "optimizer": "lion" }), 400, "invalid_config", "optimizer"),
            (json!({ "dataset_id": "ds_none" }), 404, "dataset_not_found", ""),
            (json!({ "epochs": 3 }), 422, "invalid_body", ""),
        ],
    )
    .await;
    let fits: Run = c.post("/api/runs", json!({ "dataset_id": ds, "name": "é".repeat(64) })).await;
    assert_eq!(fits.name.chars().count(), 64);
    let long: Dataset = c
        .post("/api/datasets/synthetic", json!({ "name": "d".repeat(64), "images": 10, "classes": ["a"] }))
        .await;
    let named: Run = c.post("/api/runs", json!({ "dataset_id": long.id, "arch": "folo-n" })).await;
    assert_eq!(named.name, format!("{}-n", "d".repeat(62)));
    assert_eq!(
        c.post::<Run>("/api/runs", serde_json::to_value(&named.config).unwrap()).await.name,
        named.name
    );
    assert_eq!(
        c.send(Request::post("/api/runs").body(Body::from(r#"{"dataset_id":"x"}"#)).unwrap()).await.0,
        StatusCode::UNSUPPORTED_MEDIA_TYPE
    );

    // Distillation is refused on create and resume without adding a run.
    let before = c.get::<RunList>("/api/runs").await.runs.len();
    for extra in [json!({}), json!({ "resume_run_id": "run_x" })] {
        let e = c
            .err_post(
                "/api/runs",
                merge(json!({ "dataset_id": ds, "distill": { "teacher": "folo-s" } }), extra),
                400,
                "invalid_config",
            )
            .await;
        assert!(e.message.contains("distill") && e.hint.as_deref().unwrap_or("").contains("--teacher"));
    }
    assert_eq!(c.get::<RunList>("/api/runs").await.runs.len(), before);
}

#[tokio::test]
async fn sse_live_finished_queued_and_errors() {
    let (c, server, store) = Http::mock();
    let runs = c.get::<RunList>("/api/runs").await.runs;
    let live = runs.iter().find(|r| r.status == RunStatus::Running).unwrap().id.clone();
    let failed = runs.iter().find(|r| r.status == RunStatus::Failed).unwrap().id.clone();

    // Finished run emits one terminal status without starting a ticker; missing run returns 404.
    let mut sf = c.run_sse(&failed).await;
    let fst: StatusEvent = serde_json::from_str(&sf.read_n(1, Duration::from_secs(2)).await[0].1).unwrap();
    assert!(fst.status == RunStatus::Failed && fst.error.is_some() && store.hub_state(&failed) == (1, false));
    drop(sf);
    c.err_get("/api/runs/run_none/events", 404, "run_not_found").await;

    // First subscriber to a new queued run observes queued -> running -> step.
    let ds = c.ds_list().await[0].id.clone();
    let queued: Run = c.post("/api/runs", json!({ "dataset_id": ds, "epochs": 3 })).await;
    assert_eq!(queued.status, RunStatus::Queued);
    let mut sq = c.run_sse(&queued.id).await;
    store.pass_time(Duration::from_secs(2));
    let mut statuses = Vec::new();
    sq.until(Duration::from_secs(5), |n, d| match n {
        "status" => {
            statuses.push(serde_json::from_str::<StatusEvent>(d).unwrap().status);
            false
        }
        "step" => true,
        _ => false,
    })
    .await;
    assert_eq!(statuses, [RunStatus::Queued, RunStatus::Running]);
    drop(sq);

    // Live run multiplexes subscribers, cleans up ticker when last leaves, and closes on server shutdown.
    let (mut s_a, mut s_b) = (c.run_sse(&live).await, c.run_sse(&live).await);
    assert_eq!(store.hub_state(&live), (2, true));
    let (a, b) = (s_a.read_n(4, Duration::from_secs(5)).await, s_b.read_n(2, Duration::from_secs(5)).await);
    assert_eq!((a.len(), &*a[0].0, &*b[0].0), (4, "status", "status"));
    let (st, run): (StatusEvent, Run) = (serde_json::from_str(&a[0].1).unwrap(), c.run_get(&live).await);
    assert!(run.steps_per_epoch > 0);
    assert_eq!(
        (st.status, st.epochs, st.steps_per_epoch),
        (RunStatus::Running, run.epochs, run.steps_per_epoch)
    );
    for (name, data) in &a[1..] {
        if let RunEvent::Step(s) = RunEvent::from_sse(name, data).unwrap().unwrap() {
            assert!(
                s.step > 0
                    && s.lr > 0.0
                    && s.loss.total > 0.0
                    && (s.epochs, s.steps_per_epoch) == (run.epochs, run.steps_per_epoch)
            );
        }
    }
    assert!(a.iter().any(|(n, _)| n == "step"));
    drop(s_a);
    assert_eq!((s_b.read_n(2, Duration::from_secs(5)).await.len(), store.hub_state(&live).0), (2, 1));
    drop(s_b);
    wait_async("ticker exits", folo_server::mock::TICK * 20, || async {
        (store.hub_state(&live) == (0, false)).then_some(())
    })
    .await;

    let mut s_c = c.run_sse(&live).await;
    assert_eq!(s_c.read_n(1, Duration::from_secs(5)).await.len(), 1);
    server.close_streams();
    assert!(
        tokio::time::timeout(Duration::from_secs(5), async { while s_c.body.frame().await.is_some() {} })
            .await
            .is_ok()
    );
}

#[tokio::test]
async fn run_logs_history() {
    let c = Http::mock_app();
    let list: RunList = c.get("/api/runs").await;
    let by = |s: RunStatus| list.runs.iter().find(|r| r.status == s).unwrap();
    let done = list.runs.iter().find(|r| r.status == RunStatus::Completed && r.cloud.is_none()).unwrap();

    let all: RunLogs = c.get(&format!("/api/runs/{}/logs?limit=5000", done.id)).await;
    let msgs: Vec<&str> = all.lines.iter().map(|l| l.message.as_str()).collect();
    assert!(msgs[0].starts_with("training ") && msgs.last().unwrap().starts_with("training complete"));
    assert_eq!(msgs.iter().filter(|m| m.starts_with("epoch ")).count() as u32, done.epochs);
    assert!(all.lines.windows(2).all(|w| w[0].t <= w[1].t));
    assert_eq!(
        c.get::<RunLogs>(&format!("/api/runs/{}/logs?limit=5", done.id)).await.lines,
        all.lines[all.lines.len() - 5..]
    );
    assert_eq!(c.run_logs(&done.id).await.lines.len(), all.lines.len().min(500));

    let failed = c.run_logs(&by(RunStatus::Failed).id).await;
    let last = failed.lines.last().unwrap();
    assert!(last.level == LogLevel::Error && last.message.contains("out of memory"));
    assert!(
        c.run_logs(&by(RunStatus::Stopped).id)
            .await
            .lines
            .last()
            .unwrap()
            .message
            .starts_with("stopped at step")
    );

    let live = by(RunStatus::Running);
    let n =
        c.run_logs(&live.id).await.lines.iter().filter(|l| l.message.starts_with("epoch ")).count() as u32;
    assert!(n + 1 >= live.epoch.saturating_sub(1) && n <= live.epoch);
    c.err_gets(&[
        (&format!("/api/runs/{}/logs?limit=x", done.id), 400, "invalid_query"),
        ("/api/runs/run_none/logs", 404, "run_not_found"),
    ])
    .await;
}

#[tokio::test]
async fn logs_of_a_run_stopped_while_queued_match_sse() {
    let (c, _server, store) = Http::mock();
    let ds = c.ds_list().await[0].id.clone();
    let run: Run = c.post("/api/runs", json!({ "dataset_id": ds })).await;
    let mut s = c.run_sse(&run.id).await;
    assert_eq!(c.run_stop(&run.id).await.status, RunStatus::Stopping);

    let mut sse_logs = Vec::new();
    s.until(Duration::from_secs(5), |n, d| match n {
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
    let hist: Vec<String> = c.run_logs(&run.id).await.lines.into_iter().map(|l| l.message).collect();
    assert!(
        hist.len() == 2
            && hist[0].starts_with("stop requested")
            && hist[1].starts_with("stopped at step 0")
            && hist == sse_logs
    );
}

#[tokio::test]
async fn mock_queue_control() {
    let (c, _server, store) = Http::mock();
    let ds = c.ds_list().await[0].id.clone();
    let mut ids = Vec::new();
    for (i, name) in ["qa", "qb", "qc"].into_iter().enumerate() {
        let r: Run = c.post("/api/runs", json!({ "dataset_id": ds, "name": name, "epochs": 50 })).await;
        assert_eq!(
            (r.status, r.queue_position, r.resolved.is_none()),
            (RunStatus::Queued, Some(i as u32 + 1), true)
        );
        ids.push(r.id);
    }
    let (a, b, q) = (ids[0].clone(), ids[1].clone(), ids[2].clone());
    let pos = |id: &str| {
        let (c, id) = (c.clone(), id.to_string());
        async move { c.run_get(&id).await.queue_position }
    };

    let list: RunList = c.get("/api/runs").await;
    assert_eq!(
        (
            list.runs.iter().find(|r| r.id == "run_3c02").unwrap().queue_position,
            list.runs.iter().find(|r| r.id == b).unwrap().queue_position
        ),
        (None, Some(2))
    );
    let mut events = c.run_sse(&b).await;

    assert_eq!(
        c.post::<Run>(&format!("/api/runs/{q}/queue"), json!({ "action": "top" })).await.queue_position,
        Some(1)
    );
    assert_eq!((pos(&a).await, pos(&b).await), (Some(2), Some(3)));
    for (id, body, want) in [
        (&q, json!({ "action": "up" }), Some(1)),
        (&q, json!({ "action": "down" }), Some(2)),
        (&q, json!({ "position": 99 }), Some(3)),
        (&a, json!({ "action": "bottom" }), Some(3)),
    ] {
        assert_eq!(c.post::<Run>(&format!("/api/runs/{id}/queue"), body).await.queue_position, want);
    }
    assert_eq!((pos(&b).await, pos(&q).await), (Some(1), Some(2)));

    let r: Run = c.post(&format!("/api/runs/{q}/queue"), json!({ "action": "start" })).await;
    assert_eq!((r.queue_position, r.status), (None, RunStatus::Running));
    let res = r.resolved.unwrap();
    assert!(
        serde_json::to_value(res.optimizer).unwrap() != "auto"
            && res.lr0 > 0.0
            && res.accumulate >= 1
            && res.warmup_iters > 0
    );
    assert_eq!((pos(&b).await, pos(&a).await), (Some(1), Some(2)));
    store.pass_time(Duration::from_millis(2500));
    let rb = c.run_get(&b).await;
    assert_eq!((rb.status, rb.queue_position), (RunStatus::Queued, Some(1)));
    let ra: Run = c.post(&format!("/api/runs/{a}/queue"), json!({ "action": "start" })).await;
    assert_eq!((ra.status, ra.queue_position), (RunStatus::Queued, Some(1)));

    events
        .until(Duration::from_secs(3), |n, d| {
            n == "queue"
                && serde_json::from_str::<QueueEvent>(d).unwrap() == QueueEvent { position: 2, waiting: 2 }
        })
        .await;
    let logs = c.run_logs(&q).await;
    let msgs: Vec<&str> = logs.lines.iter().map(|l| l.message.as_str()).collect();
    assert!(
        msgs.contains(&"moved in the queue to position 1 of 3")
            && msgs.contains(&"start requested: starting now")
    );
    assert_eq!(
        c.post::<Run>(&format!("/api/runs/{b}/queue"), json!({ "action": "down" })).await.queue_position,
        Some(2)
    );
    events
        .until(Duration::from_secs(3), |n, d| n == "log" && d.contains("queue position unchanged (2 of 2)"))
        .await;

    assert!(
        c.err_post(&format!("/api/runs/{q}/queue"), json!({ "action": "top" }), 409, "run_not_queued")
            .await
            .message
            .contains("running")
    );
    for (id, body, st, code) in [
        ("run_1a01", json!({ "action": "top" }), 409, "run_not_queued"),
        ("run_3c02", json!({ "position": 1 }), 409, "run_not_queued"),
        (&b, json!({}), 400, "invalid_body"),
        (&b, json!({ "action": "top", "position": 1 }), 400, "invalid_body"),
        (&b, json!({ "position": 0 }), 400, "invalid_body"),
        (&b, json!({ "action": "sideways" }), 422, "invalid_body"),
        ("run_none", json!({ "action": "top" }), 404, "run_not_found"),
    ] {
        c.err_post(&format!("/api/runs/{id}/queue"), body, st, code).await;
    }

    c.run_stop(&q).await;
    store.pass_time(Duration::from_millis(1800));
    let ra = c.run_get(&a).await;
    assert_eq!((ra.status, ra.queue_position, pos(&b).await), (RunStatus::Running, None, Some(1)));
    for id in [&a, &b] {
        c.run_stop(id).await;
    }
}

// --- `folo2` end-to-end HTTP API ---

#[tokio::test]
async fn folo2_capability_estimate_cli_and_cloud_support_on_mock() {
    let (c, _server, store) = Http::mock();
    assert!(c.get::<Health>("/api/health").await.features.iter().any(|f| f == FEATURE_FOLO2_ARCH));
    assert!(c.get::<SystemResponse>("/api/system").await.features.iter().any(|f| f == FEATURE_FOLO2_ARCH));
    let ds = c.ds_list().await[0].id.clone();

    assert!(
        c.post::<Value>(
            "/api/runs/estimate",
            json!({ "dataset_id": ds, "arch": "folo2-s", "epochs": 2, "batch": 4, "imgsz": 64 })
        )
        .await
        .is_object()
    );
    let offer_id =
        c.get::<CloudOfferList>("/api/cloud/connections/cc_4d2a/offers").await.offers[0].id.clone();
    let cloud = json!({ "connection_id": "cc_4d2a", "offer_id": offer_id });
    let cloud_run: Run = c
        .post(
            "/api/runs",
            json!({
                "dataset_id": ds,
                "name": "mock-v2-cloud",
                "arch": "folo2-n",
                "epochs": 1,
                "batch": 4,
                "compute": cloud,
                "cos_lr": true,
                "patience": 25,
                "lrf": 0.05,
                "warmup_epochs": 1.5
            }),
        )
        .await;
    assert_eq!(
        (
            cloud_run.config.cos_lr,
            cloud_run.config.patience,
            cloud_run.config.lrf,
            cloud_run.config.warmup_epochs
        ),
        (Some(true), Some(25), Some(0.05), Some(1.5))
    );
    store.pass_time(Duration::from_secs(60));
    let cloud_done = c.run_get(&cloud_run.id).await;
    let cloud_res = cloud_done.resolved.as_ref().expect("mock cloud folo2 resolved");
    assert!(
        cloud_res.cos_lr
            && (cloud_res.lrf - 0.05).abs() < 1e-9
            && (cloud_res.warmup_epochs - 1.5).abs() < 1e-9
    );
    let cloud_cli =
        c.get::<Value>(&format!("/api/runs/{}/cli", cloud_run.id)).await["cli"].as_str().unwrap().to_string();
    for flag in ["--model folo2-n", "--cos-lr", "--lrf 0.05", "--warmup-epochs 1.5", "--patience 25"] {
        assert!(cloud_cli.contains(flag), "missing `{flag}` in {cloud_cli}");
    }

    let run: Run = c
        .post(
            "/api/runs",
            json!({ "dataset_id": ds, "name": "mock-v2", "arch": "folo2-n", "epochs": 1, "batch": 4 }),
        )
        .await;
    assert!(
        c.get::<Value>(&format!("/api/runs/{}/cli", run.id)).await["cli"]
            .as_str()
            .unwrap()
            .contains("--model folo2-n")
    );

    store.pass_time(Duration::from_secs(60));
    let done = c.run_get(&run.id).await;
    assert_eq!(done.status, RunStatus::Completed, "{done:?}");
    let scratch_res = done.resolved.as_ref().expect("mock folo2 scratch resolved");
    assert_eq!(
        (scratch_res.lr0, scratch_res.musgd.as_ref().map(|m| (m.muon, m.sgd))),
        (folo_nn::optim::AUTO_V2_SCRATCH_LR0, Some((0.5, 0.5)))
    );
    assert!((scratch_res.weight_decay - folo_vision::train::FOLO2_CAUTIOUS_WEIGHT_DECAY).abs() < 1e-12);
    let mid = done.model_id.expect("mock folo2 model_id");
    let mj = assert_arch(&c, &mid, "folo2-n").await;
    assert_eq!(
        (&mj["arch_name"], &mj["params"], &mj["flops_g"], &mj["v2"]["spec"], &mj["v2"]["spd_stem"]),
        (&json!("folo2-n"), &json!(1_980_992), &json!(5.43), &json!(3), &json!(true))
    );
    let (_, mock_w) = c.bytes(&format!("/api/models/{mid}/weights")).await;
    let mock_wf = folo_nn::io::ModelFile::from_bytes(mock_w).unwrap();
    assert!(mock_wf.metadata().config.is_v2(), "mock folo2 weights must be v2");
    let (_, mock_f16) = c.bytes(&format!("/api/models/{mid}/weights?format=f16")).await;
    let mock_f16_wf = folo_nn::io::ModelFile::from_bytes(mock_f16).unwrap();
    assert!(
        mock_f16_wf.metadata().config.is_v2()
            && mock_f16_wf.metadata().dtype == folo_nn::io::FloatDType::F16
            && mock_f16_wf.metadata().fused,
        "mock folo2 ?format=f16 must return fused f16 v2 weights"
    );
    assert!(
        c.get::<RunLogs>(&format!("/api/runs/{}/logs", run.id))
            .await
            .lines
            .iter()
            .any(|l| l.message.contains("training folo2-n"))
    );
    assert_eq!(
        c.get::<Value>("/api/models").await["models"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["id"] == mid)
            .unwrap()["arch_name"],
        "folo2-n"
    );

    assert!(
        c.post::<Value>(
            "/api/runs/estimate",
            json!({ "dataset_id": ds, "weights": mid, "epochs": 1, "compute": cloud })
        )
        .await
        .is_object()
    );
    let ft_cloud: Run =
        c.post("/api/runs", json!({ "dataset_id": ds, "weights": mid, "epochs": 1, "compute": cloud })).await;
    assert!(ft_cloud.cloud.is_some() && ft_cloud.name.contains("folo2-n"), "{}", ft_cloud.name);
    let ft: Run =
        c.post("/api/runs", json!({ "dataset_id": ds, "weights": mid, "epochs": 1, "batch": 4 })).await;
    assert!(ft.name.contains("folo2-n"), "mock fine-tune default name preserves folo2-n: {}", ft.name);
    store.pass_time(Duration::from_secs(60));
    let ft_done = c.run_get(&ft.id).await;
    let ft_res = ft_done.resolved.as_ref().expect("mock folo2 fine-tune resolved");
    assert_eq!((ft_res.lr0, ft_res.musgd.as_ref().map(|m| (m.muon, m.sgd))), (0.01, Some((0.2, 1.0))));
    assert!((ft_res.weight_decay - folo_vision::train::FOLO2_CAUTIOUS_WEIGHT_DECAY).abs() < 1e-12);
}

#[tokio::test]
async fn folo2_real_store_train_val_predict_and_export_end_to_end() {
    let dir = TestDir::new("api-folo2-real");
    let (c, store) = Http::real(dir.to_path_buf());
    let ds: Dataset = c.post("/api/datasets/synthetic", json!({ "name": "v2-shapes", "images": 8, "imgsz": 64, "classes": ["circle", "square"], "seed": 14 })).await;
    let run_cfg = |name: &str, epochs: u32| json!({ "dataset_id": ds.id, "name": name, "arch": "folo2-n", "epochs": epochs, "batch": 4, "imgsz": 64, "device": "cpu", "augment": { "close_mosaic": 1 } });
    let created: Run = c.post("/api/runs", run_cfg("real-v2", 1)).await;
    assert!(
        c.get::<Value>(&format!("/api/runs/{}/cli", created.id)).await["cli"]
            .as_str()
            .unwrap()
            .contains("--model folo2-n")
    );

    let done = c
        .wait_run(&created.id, RUN_TIMEOUT, |r| !matches!(r.status, RunStatus::Queued | RunStatus::Running))
        .await;
    assert_eq!(done.status, RunStatus::Completed);
    let mid = done.model_id.unwrap();
    let mj = assert_arch(&c, &mid, "folo2-n").await;
    assert_eq!((&mj["arch_name"], &mj["flops_g"]), (&json!("folo2-n"), &json!(0.05)));

    let mdir = dir.join("models");
    std::fs::create_dir_all(&mdir).unwrap();
    std::fs::copy(mj["path"].as_str().unwrap(), mdir.join("fixture2.folo")).unwrap();
    let list: Value = c.get("/api/models").await;
    let arr = list["models"].as_array().unwrap();
    for (k, v) in [("id", &*mid), ("id", &*format!("{mid}-last")), ("name", "fixture2")] {
        assert_eq!(arr.iter().find(|m| m[k] == v).unwrap()["arch_name"], "folo2-n");
    }

    let cloud = json!({ "connection_id": "cc_missing", "offer_id": "off_missing" });
    c.err_post(
        "/api/runs",
        json!({ "dataset_id": ds.id, "arch": "folo2-n", "epochs": 1, "batch": 4, "imgsz": 64, "compute": cloud }),
        404,
        "connection_not_found",
    )
    .await;
    c.err_post(
        "/api/runs",
        json!({ "dataset_id": ds.id, "arch": "folo2-n", "epochs": 1, "batch": 4, "imgsz": 64, "device": "cpu", "lrf": 0.0 }),
        400,
        "invalid_config",
    )
    .await;
    c.err_post(
        "/api/runs",
        json!({ "dataset_id": ds.id, "arch": "folo2-n", "epochs": 1, "batch": 4, "imgsz": 64, "device": "cpu", "warmup_epochs": -1.0 }),
        400,
        "invalid_config",
    )
    .await;

    let val: Value = c
        .post("/api/val", json!({ "model_id": mid, "dataset_id": ds.id, "diagnostics": true, "worst": 2 }))
        .await;
    assert!(val["imgsz"] == 64 && val["diagnostics"]["images_diagnosed"].as_u64().unwrap() >= 1);

    let img_id = c.ds_imgs(&ds.id, "?split=val&limit=1").await.images[0].id.clone();
    let tile =
        TileConfig { tile_width: 32, tile_height: 32, overlap_x: 0.2, overlap_y: 0.2, ..Default::default() };
    let tta = TtaConfig { scales: vec![1.0], ..Default::default() };
    for extra in [
        json!({}),
        json!({ "tile": tile }),
        json!({ "tta": tta }),
        json!({ "fusion": "sebf", "score": "dfl-cgr-diou", "fusion_iou": 0.78, "nms_kind": "diou", "iou_alpha": 0.25 }),
    ] {
        let p: PredictResponse = c
            .post(
                "/api/predict",
                merge(
                    json!({ "model_id": mid, "dataset_id": ds.id, "image_id": img_id, "conf": 0.01 }),
                    extra,
                ),
            )
            .await;
        assert_eq!((p.image.width, p.image.height), (64, 64));
    }
    c.err_post(
        "/api/predict",
        json!({ "model_id": mid, "dataset_id": ds.id, "image_id": img_id, "nms_kind": "soft_linear", "score": "dfl-cgr" }),
        400,
        "invalid_body",
    )
    .await;

    let ex_f16: ExportResult =
        c.post(&format!("/api/models/{mid}/export"), json!({ "format": "folo-f16" })).await;
    let ex_onnx: ExportResult = c
        .post(&format!("/api/models/{mid}/export"), json!({ "format": "onnx", "dynamic_batch": true }))
        .await;
    assert!(
        std::path::Path::new(&ex_f16.path).is_file()
            && ex_f16.bytes > 0
            && ex_onnx.path.ends_with(".onnx")
            && ex_onnx.bytes > 0
    );
    let has_names = |b: &[u8]| {
        let s = String::from_utf8_lossy(b);
        s.contains("\"0\":\"circle\"") && s.contains("\"1\":\"square\"")
    };
    assert!(has_names(&std::fs::read(&ex_onnx.path).unwrap()));
    for fmt in ["f16", "onnx"] {
        let (_, b) = c.bytes(&format!("/api/models/{mid}/weights?format={fmt}")).await;
        assert!(!b.is_empty() && (fmt != "onnx" || has_names(&b)));
    }
    assert!(c.get::<ModelEval>(&format!("/api/models/{mid}/eval")).await.images >= 1);
    let tp: ThroughputTable = c.get("/api/system/throughput").await;
    assert!(
        tp.training.iter().all(|r| r.source != ThroughputSource::Measured)
            && tp.inference.iter().all(|r| r.source != ThroughputSource::Measured)
    );

    // Tamper `folo.arch` to `"folo-n"` on a `folo2-n` checkpoint: `folo.config` still resolves `folo2-n`.
    let src = std::fs::read(&ex_f16.path).unwrap();
    let hlen = u64::from_le_bytes(src[..8].try_into().unwrap()) as usize;
    let mut hdr: Value = serde_json::from_slice(&src[8..8 + hlen]).unwrap();
    hdr["__metadata__"]["folo.arch"] = json!("folo-n");
    let mut hb = serde_json::to_vec(&hdr).unwrap();
    while !hb.len().is_multiple_of(8) {
        hb.push(b' ');
    }
    std::fs::write(
        mdir.join("tampered-v2.folo"),
        [&(hb.len() as u64).to_le_bytes()[..], &hb, &src[8 + hlen..]].concat(),
    )
    .unwrap();
    let tid = c
        .get::<ModelList>("/api/models")
        .await
        .models
        .into_iter()
        .find(|m| m.name == "tampered-v2")
        .unwrap()
        .id;
    assert_arch(&c, &tid, "folo2-n").await;
    for w in [&mid, &tid] {
        c.err_post(
            "/api/runs",
            json!({ "dataset_id": ds.id, "weights": w, "epochs": 1, "batch": 4, "imgsz": 64, "compute": cloud }),
            404,
            "connection_not_found",
        )
        .await;
    }

    let long: Run = c.post("/api/runs", run_cfg("real-v2-resume", 200)).await;
    c.wait_run(&long.id, RUN_TIMEOUT, |r| r.epoch >= 1).await;
    c.run_stop(&long.id).await;
    let stopped_ep = c.wait_run(&long.id, RUN_TIMEOUT, |r| r.status == RunStatus::Stopped).await.epoch;
    c.err_posts(
        "/api/runs",
        &[
            (json!({ "resume_run_id": long.id, "arch": "folo-n" }), 400, "invalid_config", ""),
            (
                json!({ "resume_run_id": long.id, "device": "auto", "compute": cloud }),
                404,
                "connection_not_found",
                "",
            ),
        ],
    )
    .await;
    assert_eq!(
        c.post::<Run>("/api/runs", json!({ "resume_run_id": long.id, "arch": "folo2-n" })).await.id,
        long.id
    );
    c.wait_run(&long.id, RUN_TIMEOUT, |r| r.epoch > stopped_ep).await;
    c.run_stop(&long.id).await;
    c.wait_run(&long.id, RUN_TIMEOUT, |r| {
        !matches!(r.status, RunStatus::Queued | RunStatus::Running | RunStatus::Stopping)
    })
    .await;
    store.shutdown();
}

// --- Mock cloud over HTTP ---

#[tokio::test]
async fn the_mock_cloud_has_a_connection_offers_and_a_finished_cloud_run() {
    let (_, app) = mock_cloud(MockCloud::On);
    assert!(
        app.get::<Value>("/api/system").await["features"].as_array().unwrap().iter().any(|f| f == "cloud")
    );
    let p: Value = app.get("/api/cloud/providers").await;
    assert_eq!(
        p["providers"].as_array().unwrap().iter().map(|p| p["id"].as_str().unwrap()).collect::<Vec<_>>(),
        ["runpod", "colab", "gcp", "remote"]
    );

    let c = &app.get::<Value>("/api/cloud/connections").await["connections"][0];
    assert_eq!(
        (c["id"].as_str(), c["account"].as_str(), c["balance_usd"].as_f64()),
        (Some("cc_4d2a"), Some("you@example.com"), Some(42.17))
    );
    let offers_v: Value = app.get("/api/cloud/connections/cc_4d2a/offers").await;
    let offers = offers_v["offers"].as_array().unwrap();
    assert_eq!(offers.iter().filter(|o| o["availability"] == "none").count(), 1);
    let prices: Vec<f64> = offers.iter().map(|o| o["price_per_hour"].as_f64().unwrap()).collect();
    assert!(prices.windows(2).all(|w| w[0] <= w[1]), "cheapest first: {prices:?}");

    let connect = |key: &str| json!({ "provider": "runpod", "values": { "api_key": key } });
    app.err_post("/api/cloud/connections", connect("rpa_bad_key"), 422, "cloud_auth_failed").await;
    let made: Value = app.created("/api/cloud/connections", connect("rpa_0123456789wxyz")).await;
    assert_eq!(
        (made["name"].as_str(), made["values"]["api_key"].as_str()),
        (Some("RunPod 2"), Some("••••wxyz"))
    );
    app.del(&format!("/api/cloud/connections/{}", made["id"].as_str().unwrap())).await;

    let run: Value = app.get("/api/runs/run_3c01").await;
    assert_eq!(
        (
            run["status"].as_str(),
            run["config"]["compute"]["connection_id"].as_str(),
            &run["cloud"]["phase"],
            &run["cloud"]["ended_in"]
        ),
        (Some("completed"), Some("cc_4d2a"), &json!("released"), &json!("collecting"))
    );
    assert!(run["cloud"]["cost_usd"].as_f64().unwrap() > 0.0);
    let i = &app.get::<Value>("/api/cloud/instances").await["instances"][0];
    assert_eq!(
        (i["run_id"].as_str(), i["status"].as_str(), &i["cost_usd"]),
        (Some("run_3c01"), Some("terminated"), &run["cloud"]["cost_usd"])
    );

    let est: Value = app.post_ok("/api/runs/estimate", json!({ "dataset_id": "ds_5a1e", "compute": { "connection_id": "cc_4d2a", "offer_id": "NVIDIA GeForce RTX 4090@secure" } })).await;
    assert_eq!((est["device"].as_str(), &est["cost"]["max_usd"]), (Some("cloud"), &json!(8.28)));

    // MockCloud::NoConnection and MockCloud::Off modes.
    assert_eq!(
        (MockCloud::parse("NONE"), MockCloud::parse("off"), MockCloud::parse("")),
        (MockCloud::NoConnection, MockCloud::Off, MockCloud::On)
    );
    let (store, app_nc) = mock_cloud(MockCloud::NoConnection);
    assert!(
        store.cloud_connections().unwrap().is_empty()
            && app_nc.get::<Value>("/api/runs/run_3c01").await["cloud"]["phase"] == "released"
    );
    let (store, app_off) = mock_cloud(MockCloud::Off);
    assert!(!store.features().contains(&"cloud"));
    app_off.err_get("/api/cloud/providers", 501, "not_implemented").await;
    let r_off: Value = app_off.get("/api/runs/run_3c01").await;
    assert!(r_off.get("cloud").is_none() && r_off["config"].get("compute").is_none(), "{r_off}");
}

#[tokio::test]
async fn a_mock_cloud_run_hands_over_and_fails_when_its_instance_is_terminated() {
    let (store, app) = mock_cloud(MockCloud::On);
    let compute = json!({ "connection_id": "cc_4d2a", "offer_id": "NVIDIA RTX A4000@community" });
    let run: Value =
        app.created("/api/runs", json!({ "dataset_id": "ds_5a1e", "epochs": 3, "compute": compute })).await;
    let id = run["id"].as_str().unwrap().to_string();
    assert_eq!(
        (run["status"].as_str(), run["cloud"]["phase"].as_str(), run["queue_position"].is_null()),
        (Some("queued"), Some("provisioning"), true)
    );

    let (mut sub, mut phases) = (store.subscribe(&id).unwrap(), Vec::new());
    let mut next_phase = async |want: CloudPhase| {
        store.pass_time(Duration::from_secs_f64(PHASE_S));
        while phases.last() != Some(&want) {
            let ev = tokio::time::timeout(Duration::from_secs(5), sub.events.recv()).await.unwrap().unwrap();
            if let RunEvent::Cloud(c) = ev
                && phases.last() != Some(&c.phase)
            {
                phases.push(c.phase);
            }
        }
        app.get::<Value>(&format!("/api/runs/{id}")).await
    };
    next_phase(CloudPhase::Booting).await;
    let syncing = next_phase(CloudPhase::Syncing).await;
    assert_eq!(
        (&syncing["status"], &syncing["cloud"]["phase"], &syncing["cloud"]["progress"]["total_bytes"]),
        (&json!("queued"), &json!("syncing"), &json!(48_000_000))
    );
    let training = next_phase(CloudPhase::Training).await;
    assert_eq!((&training["status"], &training["cloud"]["phase"]), (&json!("running"), &json!("training")));
    assert!(
        phases.ends_with(&[CloudPhase::Booting, CloudPhase::Syncing, CloudPhase::Training]),
        "{phases:?}"
    );
    assert!(
        app.get::<Value>(&format!("/api/runs/{id}/logs"))
            .await
            .to_string()
            .contains("launching RTX A4000 at RunPod")
    );

    let i = &app.get::<Value>("/api/cloud/instances").await["instances"][0];
    assert_eq!((i["run_id"].as_str(), i["status"].as_str()), (Some(id.as_str()), Some("running")));
    app.err_del("/api/cloud/connections/cc_4d2a", 409, "connection_in_use").await;
    let ended: Value =
        app.ok(empty_req("DELETE", &format!("/api/cloud/instances/{}", i["id"].as_str().unwrap()))).await;
    assert_eq!(ended["status"].as_str(), Some("terminated"));
    let lost = wait_async(&format!("run {id} failed"), Duration::from_secs(30), || async {
        let r: Value = app.get(&format!("/api/runs/{id}")).await;
        (r["status"] == "failed").then_some(r)
    })
    .await;
    assert_eq!(
        (lost["error_code"].as_str(), lost["cloud"]["phase"].as_str(), lost["cloud"]["ended_in"].as_str()),
        (Some("cloud_instance_lost"), Some("released"), Some("training"))
    );
    app.err_del("/api/cloud/instances/ci_none", 404, "instance_not_found").await;
    app.err_post(
        "/api/runs",
        json!({ "dataset_id": "ds_5a1e", "device": "cpu", "compute": compute }),
        400,
        "invalid_config",
    )
    .await;
}
