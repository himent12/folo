//! Runs: their lifecycle, SSE events, log history and queue control.

use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use folo_server::api::*;
use http_body_util::BodyExt;
use serde_json::json;

use super::common::{Http, wait_async};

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
    let m: RunMetrics = c.get(&format!("/api/runs/{}/metrics", done.id)).await;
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

    let ds = c.get::<DatasetList>("/api/datasets").await.datasets[0].id.clone();
    let cfg = json!({ "dataset_id": ds, "arch": "folo-s", "epochs": 5 });
    let run: Run = c.created("/api/runs", cfg.clone()).await;
    assert_eq!((run.status, &*run.name, run.config.batch), (RunStatus::Queued, "shapes-1k-s", 16));
    assert_eq!(c.get::<RunList>("/api/runs").await.runs[0].id, run.id);
    c.del(&format!("/api/runs/{}", run.id)).await;
    c.err_get(&format!("/api/runs/{}", run.id), 404, "run_not_found").await;

    let run: Run = c.post("/api/runs", cfg).await;
    store.pass_time(Duration::from_secs(5));
    assert_eq!(c.get::<Run>(&format!("/api/runs/{}", run.id)).await.status, RunStatus::Running);
    c.err_del(&format!("/api/runs/{}", run.id), 409, "run_active").await;
    assert_eq!(c.post_empty::<Run>(&format!("/api/runs/{}/stop", run.id)).await.status, RunStatus::Stopping);
    c.err(super::common::empty_req("POST", &format!("/api/runs/{}/stop", done.id)), 409, "run_not_active")
        .await;
    store.pass_time(Duration::from_secs(2));
    assert_eq!(c.get::<Run>(&format!("/api/runs/{}", run.id)).await.status, RunStatus::Stopped);
    c.del(&format!("/api/runs/{}", run.id)).await;
    c.err_get(&format!("/api/runs/{}", run.id), 404, "run_not_found").await;

    let e = c
        .err_post("/api/runs", json!({ "dataset_id": ds, "name": "x".repeat(65) }), 400, "invalid_config")
        .await;
    assert_eq!(e.message, "name: must be at most 64 characters");
    for (body, st, code, needle) in [
        (json!({ "dataset_id": ds, "imgsz": 100 }), 400, "invalid_config", "imgsz"),
        (json!({ "dataset_id": ds, "optimizer": "lion" }), 400, "invalid_config", "optimizer"),
        (json!({ "dataset_id": "ds_none" }), 404, "dataset_not_found", ""),
        (json!({ "epochs": 3 }), 422, "invalid_body", ""),
    ] {
        assert!(c.err_post("/api/runs", body, st, code).await.message.contains(needle));
    }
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
    let raw = Request::post("/api/runs").body(Body::from(r#"{"dataset_id":"x"}"#)).unwrap();
    assert_eq!(c.send(raw).await.0, StatusCode::UNSUPPORTED_MEDIA_TYPE);
}

#[tokio::test]
async fn sse_live_run_streams_and_cleans_up() {
    let (c, server, store) = Http::mock();
    let live = c
        .get::<RunList>("/api/runs")
        .await
        .runs
        .into_iter()
        .find(|r| r.status == RunStatus::Running)
        .unwrap()
        .id;
    let uri = format!("/api/runs/{live}/events");

    let (mut s_a, mut s_b) = (c.sse(&uri).await, c.sse(&uri).await);
    assert_eq!(store.hub_state(&live), (2, true));
    let (a, b) = (s_a.read_n(4, Duration::from_secs(5)).await, s_b.read_n(2, Duration::from_secs(5)).await);
    assert_eq!((a.len(), &*a[0].0, &*b[0].0), (4, "status", "status"));
    let st: StatusEvent = serde_json::from_str(&a[0].1).unwrap();
    let run: Run = c.get(&format!("/api/runs/{live}")).await;
    assert!(run.steps_per_epoch > 0);
    assert_eq!(
        (st.status, st.epochs, st.steps_per_epoch),
        (RunStatus::Running, run.epochs, run.steps_per_epoch)
    );
    for (name, data) in &a[1..] {
        if let RunEvent::Step(s) = RunEvent::from_sse(name, data).unwrap().unwrap() {
            assert!(s.step > 0 && s.lr > 0.0 && s.loss.total > 0.0);
            assert_eq!((s.epochs, s.steps_per_epoch), (run.epochs, run.steps_per_epoch));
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

    let mut s_c = c.sse(&uri).await;
    assert_eq!(s_c.read_n(1, Duration::from_secs(5)).await.len(), 1);
    server.close_streams();
    assert!(
        tokio::time::timeout(Duration::from_secs(5), async { while s_c.body.frame().await.is_some() {} })
            .await
            .is_ok()
    );
}

#[tokio::test]
async fn sse_finished_run_and_errors() {
    let (c, _server, store) = Http::mock();
    let failed =
        c.get::<RunList>("/api/runs").await.runs.into_iter().find(|r| r.status == RunStatus::Failed).unwrap();
    let mut s = c.sse(&format!("/api/runs/{}/events", failed.id)).await;
    let st: StatusEvent = serde_json::from_str(&s.read_n(1, Duration::from_secs(2)).await[0].1).unwrap();
    assert!(
        st.status == RunStatus::Failed && st.error.is_some() && store.hub_state(&failed.id) == (1, false)
    );
    c.err_get("/api/runs/run_none/events", 404, "run_not_found").await;
}

#[tokio::test]
async fn sse_first_subscriber_sees_queued_to_running() {
    let (c, _server, store) = Http::mock();
    let ds = c.get::<DatasetList>("/api/datasets").await.datasets[0].id.clone();
    let run: Run = c.post("/api/runs", json!({ "dataset_id": ds, "epochs": 3 })).await;
    assert_eq!(run.status, RunStatus::Queued);
    let mut s = c.sse(&format!("/api/runs/{}/events", run.id)).await;
    store.pass_time(Duration::from_secs(2));
    let mut statuses = Vec::new();
    s.until(Duration::from_secs(5), |n, d| match n {
        "status" => {
            statuses.push(serde_json::from_str::<StatusEvent>(d).unwrap().status);
            false
        }
        "step" => true,
        _ => false,
    })
    .await;
    assert_eq!(statuses, [RunStatus::Queued, RunStatus::Running]);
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
    assert_eq!(
        c.get::<RunLogs>(&format!("/api/runs/{}/logs", done.id)).await.lines.len(),
        all.lines.len().min(500)
    );

    let failed: RunLogs = c.get(&format!("/api/runs/{}/logs", by(RunStatus::Failed).id)).await;
    let last = failed.lines.last().unwrap();
    assert!(last.level == LogLevel::Error && last.message.contains("out of memory"));
    let stopped: RunLogs = c.get(&format!("/api/runs/{}/logs", by(RunStatus::Stopped).id)).await;
    assert!(stopped.lines.last().unwrap().message.starts_with("stopped at step"));

    let live = by(RunStatus::Running);
    let n = c
        .get::<RunLogs>(&format!("/api/runs/{}/logs", live.id))
        .await
        .lines
        .iter()
        .filter(|l| l.message.starts_with("epoch "))
        .count() as u32;
    assert!(n + 1 >= live.epoch.saturating_sub(1) && n <= live.epoch);
    c.err_get(&format!("/api/runs/{}/logs?limit=x", done.id), 400, "invalid_query").await;
    c.err_get("/api/runs/run_none/logs", 404, "run_not_found").await;
}

#[tokio::test]
async fn logs_of_a_run_stopped_while_queued_match_sse() {
    let (c, _server, store) = Http::mock();
    let ds = c.get::<DatasetList>("/api/datasets").await.datasets[0].id.clone();
    let run: Run = c.post("/api/runs", json!({ "dataset_id": ds })).await;
    let mut s = c.sse(&format!("/api/runs/{}/events", run.id)).await;
    assert_eq!(c.post_empty::<Run>(&format!("/api/runs/{}/stop", run.id)).await.status, RunStatus::Stopping);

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
    let hist: Vec<String> = c
        .get::<RunLogs>(&format!("/api/runs/{}/logs", run.id))
        .await
        .lines
        .into_iter()
        .map(|l| l.message)
        .collect();
    assert!(
        hist.len() == 2 && hist[0].starts_with("stop requested") && hist[1].starts_with("stopped at step 0")
    );
    assert_eq!(hist, sse_logs);
}

#[tokio::test]
async fn mock_queue_control() {
    let (c, _server, store) = Http::mock();
    let ds = c.get::<DatasetList>("/api/datasets").await.datasets[0].id.clone();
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
        async move { c.get::<Run>(&format!("/api/runs/{id}")).await.queue_position }
    };

    let list: RunList = c.get("/api/runs").await;
    assert_eq!(list.runs.iter().find(|r| r.id == "run_3c02").unwrap().queue_position, None);
    assert_eq!(list.runs.iter().find(|r| r.id == b).unwrap().queue_position, Some(2));
    let mut events = c.sse(&format!("/api/runs/{b}/events")).await;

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
    assert_ne!(serde_json::to_value(res.optimizer).unwrap(), "auto");
    assert!(res.lr0 > 0.0 && res.accumulate >= 1 && res.warmup_iters > 0);
    assert_eq!((pos(&b).await, pos(&a).await), (Some(1), Some(2)));
    store.pass_time(Duration::from_millis(2500));
    let rb: Run = c.get(&format!("/api/runs/{b}")).await;
    assert_eq!((rb.status, rb.queue_position), (RunStatus::Queued, Some(1)));
    let ra: Run = c.post(&format!("/api/runs/{a}/queue"), json!({ "action": "start" })).await;
    assert_eq!((ra.status, ra.queue_position), (RunStatus::Queued, Some(1)));

    events
        .until(Duration::from_secs(3), |n, d| {
            n == "queue"
                && serde_json::from_str::<QueueEvent>(d).unwrap() == QueueEvent { position: 2, waiting: 2 }
        })
        .await;
    let logs: RunLogs = c.get(&format!("/api/runs/{q}/logs")).await;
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

    let _: Run = c.post_empty(&format!("/api/runs/{q}/stop")).await;
    store.pass_time(Duration::from_millis(1800));
    let ra: Run = c.get(&format!("/api/runs/{a}")).await;
    assert_eq!((ra.status, ra.queue_position, pos(&b).await), (RunStatus::Running, None, Some(1)));
    for id in [&a, &b] {
        let _: Run = c.post_empty(&format!("/api/runs/{id}/stop")).await;
    }
}

#[tokio::test]
async fn distillation_is_refused() {
    let c = Http::mock_app();
    let before = c.get::<RunList>("/api/runs").await.runs.len();
    let id = c.get::<DatasetList>("/api/datasets").await.datasets[0].id.clone();
    for extra in [json!({}), json!({ "resume_run_id": "run_x" })] {
        let mut body = json!({ "dataset_id": id, "distill": { "teacher": "folo-s-coco" } });
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        let e = c.err_post("/api/runs", body, 400, "invalid_config").await;
        assert!(e.message.contains("distill") && e.hint.as_deref().unwrap_or("").contains("--teacher"));
    }
    assert_eq!(c.get::<RunList>("/api/runs").await.runs.len(), before);
}
