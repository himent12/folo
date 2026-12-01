//! The queue: stop, resume and restart, moves, the resolved config, and shutdown.

use std::time::Duration;

use axum::http::StatusCode;
use folo_server::Store;
use folo_server::api::*;
use folo_test_support::TestDir;
use serde_json::{Value, json};

use super::harness::{
    Http, SseStream, TIMEOUT, dataset, get_run, open_sse, run_logs, run_metrics, stop_run, tiny, wait_status,
};
use crate::common::{empty_req, patch_json};

async fn until_queue(sse: &mut SseStream, want: Value) {
    loop {
        let (name, v) = sse.next_json(TIMEOUT).await;
        assert_ne!(name, "status", "a status before {want}: {v}");
        if name == "queue" && v == want {
            return;
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn queue_stop_resume_and_restart() {
    let t = TestDir::new("runs-stop");
    let home = t.join("home");
    let (app, s) = Http::real_cpu(&home);
    let ds = dataset(&app, "stoppy", 6).await;
    s.hold_runs_after_epochs(true);

    let a: Run = app.post("/api/runs", tiny(&ds, 2)).await;
    assert_eq!(a.dataset, Some(RunDataset { name: ds.name.clone(), classes: ds.classes.clone() }));
    let b: Run = app.post("/api/runs", tiny(&ds, 2)).await;
    let mut sse = open_sse(&app, &a.id).await;
    sse.until_event(TIMEOUT, "epoch").await;
    assert_eq!(get_run(&app, &b.id).await.status, RunStatus::Queued);
    let stopped_b = stop_run(&app, &b.id).await;
    assert!(
        stopped_b.status == RunStatus::Stopped && stopped_b.model_id.is_none() && stopped_b.started.is_none()
    );
    assert!(run_logs(&app, &b.id).await.lines[0].message.starts_with("queued behind 1"));

    let (c, d): (Run, Run) =
        (app.post("/api/runs", tiny(&ds, 2)).await, app.post("/api/runs", tiny(&ds, 2)).await);
    assert_eq!((c.queue_position, d.queue_position), (Some(1), Some(2)));
    app.del(&format!("/api/runs/{}", c.id)).await;
    app.err_get(&format!("/api/runs/{}", c.id), 404, "run_not_found").await;
    assert!(!home.join("runs").join(&c.id).exists());
    assert_eq!(get_run(&app, &d.id).await.queue_position, Some(1));
    app.del(&format!("/api/runs/{}", d.id)).await;

    app.err_del(&format!("/api/runs/{}", a.id), 409, "run_active").await;
    let stopping = stop_run(&app, &a.id).await;
    assert!(matches!(stopping.status, RunStatus::Stopping | RunStatus::Stopped));
    let stop_uri = format!("/api/runs/{}/stop", a.id);
    let again =
        tokio::time::timeout(Duration::from_secs(10), app.send(empty_req("POST", &stop_uri))).await.unwrap();
    assert!(matches!(again.0, StatusCode::OK | StatusCode::CONFLICT));
    let evs = sse.until_status(TIMEOUT, &["stopped", "completed", "failed"]).await;
    assert_eq!(evs.last().unwrap().1["status"], "stopped");
    let a1 = get_run(&app, &a.id).await;
    assert_eq!((a1.status, a1.epoch, a1.model_id.is_some()), (RunStatus::Stopped, 1, true));
    assert!(run_logs(&app, &a.id).await.lines.iter().any(|l| l.message.starts_with("epoch 1/2: loss ")));
    app.err(empty_req("POST", &stop_uri), 409, "run_not_active").await;
    s.hold_runs_after_epochs(false);

    let e =
        app.err_post("/api/runs", json!({ "resume_run_id": a.id, "epochs": 5 }), 400, "invalid_config").await;
    assert!(e.message.contains("epochs"));
    app.err_post("/api/runs", json!({ "resume_run_id": "run_none" }), 404, "run_not_found").await;
    let res: Run = app
        .post_ok("/api/runs", json!({ "resume_run_id": a.id, "dataset_id": ds.id, "device": "cpu" }))
        .await;
    assert_eq!((res.id.as_str(), res.status), (a.id.as_str(), RunStatus::Queued));
    let evs = sse.until_status(TIMEOUT, &["completed", "failed", "stopped"]).await;
    assert_eq!(evs.last().unwrap().1["status"], "completed");
    let a2 = get_run(&app, &a.id).await;
    assert_eq!((a2.status, a2.epoch, a2.step), (RunStatus::Completed, 2, 4));
    let m = run_metrics(&app, &a.id).await;
    assert_eq!(m.epochs.iter().map(|e| e.epoch).collect::<Vec<_>>(), [1, 2]);
    assert_eq!(m.steps.iter().map(|s| s.step).collect::<Vec<_>>(), [1, 2, 3, 4]);
    let logs = run_logs(&app, &a.id).await;
    assert!(logs.lines.iter().any(|l| l.message == "resuming from weights/last.folo"));
    assert!(logs.lines.iter().any(|l| l.message.starts_with("resumed from")));
    app.err_post("/api/runs", json!({ "resume_run_id": a.id }), 409, "run_not_resumable").await;

    s.hold_runs_after_epochs(true);
    let _: Run = app.post_ok("/api/runs", json!({ "resume_run_id": b.id })).await;
    let mut sse_b = open_sse(&app, &b.id).await;
    sse_b.until_event(TIMEOUT, "epoch").await;
    drop((sse, sse_b, app));
    s.shutdown();
    let b1 = s.get_run(&b.id).unwrap();
    assert_eq!((b1.status, b1.error_code.as_deref()), (RunStatus::Stopped, Some("interrupted")));
    drop(s);

    let mut ckpt_epochs = 0u32;
    patch_json(&home.join("runs").join(&b.id).join("run.json"), |file| {
        file["run"]["status"] = json!("running");
        file["run"]["finished"] = Value::Null;
        ckpt_epochs = file["epochs_done"].as_u64().unwrap() as u32;
        assert!(ckpt_epochs >= 1);
        file["epochs_done"] = json!(0);
        file["run"]["best"] = Value::Null;
        file["last_metrics"] = Value::Null;
    });
    let metrics = home.join("runs").join(&b.id).join("metrics.jsonl");
    let text = std::fs::read_to_string(&metrics).unwrap();
    let cut = text.rfind("{\"event\":\"epoch\"").unwrap();
    let rest = text[cut..].find('\n').map_or("", |n| &text[cut + n + 1..]);
    std::fs::write(&metrics, format!("{}{rest}", &text[..cut])).unwrap();

    let (app, _) = Http::real_cpu(&home);
    let b2 = get_run(&app, &b.id).await;
    assert_eq!(
        (b2.status, b2.epoch, b2.error_code.as_deref()),
        (RunStatus::Stopped, ckpt_epochs, Some("interrupted"))
    );
    assert!(b2.finished.is_some() && b2.best.is_some());
    let b_last = format!("{}-last", b2.model_id.clone().unwrap().trim_end_matches("-last"));
    assert_eq!(app.get::<Model>(&format!("/api/models/{b_last}")).await.metrics, None);
    let line = run_logs(&app, &b.id).await.lines.pop().unwrap().message;
    assert!(line.contains("server stopped during training") && !line.contains("POST /api"));
    assert_eq!(app.get::<RunList>("/api/runs").await.runs.len(), 2);
    assert_eq!(
        app.post_ok::<Run>("/api/runs", json!({ "resume_run_id": b.id })).await.status,
        RunStatus::Queued
    );
    assert_eq!(wait_status(&app, &b.id, &["completed", "failed"]).await, "completed");
    assert_eq!(get_run(&app, &b.id).await.epoch, 2);
    assert!(app.get::<Model>(&format!("/api/models/{b_last}")).await.metrics.is_some());
}

#[tokio::test(flavor = "multi_thread")]
async fn queue_moves_and_resolved_config() {
    let t = TestDir::new("runs-queue");
    let home = t.join("home");
    let (app, s) = Http::real_cpu(&home);
    let ds = dataset(&app, "queued", 12).await;
    s.hold_runs_after_epochs(true);

    let a: Run = app.post("/api/runs", tiny(&ds, 200)).await;
    let mut sse_a = open_sse(&app, &a.id).await;
    sse_a.until_status(TIMEOUT, &["running"]).await;
    let a_now = get_run(&app, &a.id).await;
    assert_eq!(a_now.queue_position, None);
    let resolved = a_now.resolved.clone().unwrap();
    assert_eq!((resolved.optimizer, resolved.lr0, resolved.betas), (ResolvedOptimizer::Musgd, 0.01, None));
    assert_eq!(
        (resolved.batch, resolved.accumulate, resolved.nbs, resolved.optimizer_steps_per_epoch),
        (4, 16, 64, 1)
    );
    sse_a.until_event(TIMEOUT, "epoch").await;
    let cfg: Value =
        serde_json::from_slice(&std::fs::read(home.join("runs").join(&a.id).join("config.json")).unwrap())
            .unwrap();
    assert_eq!(serde_json::from_value::<ResolvedTrain>(cfg["resolved"].clone()).unwrap(), resolved);
    assert_eq!((&cfg["optimizer"]["lr0"], a_now.config.optimizer), (&json!(resolved.lr0), Optimizer::Auto));

    let mut ids = Vec::new();
    for i in 0..3 {
        let r: Run = app.post("/api/runs", tiny(&ds, 3)).await;
        assert_eq!(
            (r.status, r.queue_position, r.resolved.is_none()),
            (RunStatus::Queued, Some(i + 1), true)
        );
        ids.push(r.id);
    }
    let (b, c, d) = (ids[0].clone(), ids[1].clone(), ids[2].clone());
    let mut sse_b = open_sse(&app, &b).await;
    assert_eq!(sse_b.next_json(TIMEOUT).await.0, "status");

    assert_eq!(
        app.post::<Run>(&format!("/api/runs/{d}/queue"), json!({ "action": "top" })).await.queue_position,
        Some(1)
    );
    until_queue(&mut sse_b, json!({ "position": 2, "waiting": 3 })).await;
    let list: RunList = app.get("/api/runs").await;
    let place = |id: &str| list.runs.iter().find(|r| r.id == id).unwrap().queue_position;
    assert_eq!((place(&d), place(&b), place(&c), place(&a.id)), (Some(1), Some(2), Some(3), None));
    assert_eq!(
        app.post::<Run>(&format!("/api/runs/{b}/queue"), json!({ "position": 3 })).await.queue_position,
        Some(3)
    );
    until_queue(&mut sse_b, json!({ "position": 3, "waiting": 3 })).await;
    assert!(run_logs(&app, &b).await.lines.last().unwrap().message.contains("position 3 of 3"));

    let e = app
        .err_post(&format!("/api/runs/{}/queue", a.id), json!({ "action": "top" }), 409, "run_not_queued")
        .await;
    assert!(e.message.contains("running"));
    app.err_post(
        &format!("/api/runs/{b}/queue"),
        json!({ "action": "top", "position": 1 }),
        400,
        "invalid_body",
    )
    .await;
    let r: Run = app.post(&format!("/api/runs/{c}/queue"), json!({ "action": "start" })).await;
    assert_eq!(
        (r.status, r.queue_position, get_run(&app, &a.id).await.status),
        (RunStatus::Queued, Some(1), RunStatus::Running)
    );
    assert!(
        run_logs(&app, &c).await.lines.last().unwrap().message.contains("starts when the active run ends")
    );

    let mut sse_c = open_sse(&app, &c).await;
    stop_run(&app, &a.id).await;
    sse_a.until_status(TIMEOUT, &["stopped"]).await;
    let seen = sse_c.until_status(TIMEOUT, &["running"]).await;
    assert!(seen.iter().rev().find(|(n, _)| n == "queue").is_none_or(|(_, v)| v["position"] == 1));
    until_queue(&mut sse_b, json!({ "position": 2, "waiting": 2 })).await;
    app.err_post(&format!("/api/runs/{c}/queue"), json!({ "action": "bottom" }), 409, "run_not_queued").await;
    stop_run(&app, &d).await;
    until_queue(&mut sse_b, json!({ "position": 1, "waiting": 1 })).await;
    assert_eq!(get_run(&app, &b).await.queue_position, Some(1));
    for id in [&c, &b] {
        stop_run(&app, id).await;
    }
    drop((sse_a, sse_b, sse_c, app));
    s.shutdown();
    drop(s);

    let dir = home.join("runs").join(&a.id);
    for (file, key) in [("run.json", "run"), ("config.json", "")] {
        patch_json(&dir.join(file), |v| {
            let obj = if key.is_empty() { v } else { &mut v[key] };
            assert!(obj.as_object_mut().unwrap().remove("resolved").is_some(), "{file}");
        });
    }
    let (app, _) = Http::real_cpu(&home);
    assert!(resolved.musgd.is_some());
    assert_eq!(get_run(&app, &a.id).await.resolved, Some(ResolvedTrain { musgd: None, ..resolved }));
    let d_run = get_run(&app, &d).await;
    assert_eq!((d_run.resolved, d_run.queue_position), (None, None));
}

#[tokio::test(flavor = "multi_thread")]
async fn no_runs_start_after_shutdown() {
    let t = TestDir::new("runs-shutdown");
    let (app, s) = Http::real_cpu(&t.join("home"));
    let ds = dataset(&app, "tiny", 4).await;
    s.hold_runs_after_epochs(true);
    let stopped: Run = app.post("/api/runs", tiny(&ds, 2)).await;
    stop_run(&app, &stopped.id).await;
    let s2 = s.clone();
    tokio::task::spawn_blocking(move || s2.shutdown()).await.unwrap();
    assert!(app.err_post("/api/runs", tiny(&ds, 1), 503, "shutting_down").await.hint.is_some());
    app.err_post("/api/runs", json!({ "resume_run_id": stopped.id }), 503, "shutting_down").await;
    assert_eq!(s.list_runs().unwrap().len(), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stop_after_the_last_batch_completes_the_run() {
    let t = TestDir::new("runs-stop-last");
    let (app, s) = Http::real_cpu(&t.join("home"));
    let ds = dataset(&app, "last", 4).await;
    s.hold_runs_after_epochs(true);
    let run: Run = app.post("/api/runs", tiny(&ds, 1)).await;
    app.wait_run(&run.id, TIMEOUT, |r| r.epoch == 1).await;
    assert_eq!(stop_run(&app, &run.id).await.status, RunStatus::Stopping);
    let done = app.wait_run(&run.id, TIMEOUT, |r| !r.status.is_active()).await;
    assert_eq!((done.status, done.epoch, done.model_id.is_some()), (RunStatus::Completed, 1, true));
    let logs = run_logs(&app, &run.id).await;
    let msgs: Vec<&str> = logs.lines.iter().map(|l| l.message.as_str()).collect();
    assert_eq!(msgs.iter().filter(|m| **m == folo_server::STOP_REQUESTED).count(), 1);
    assert!(!msgs.iter().any(|m| m.starts_with("stopped")));
    s.hold_runs_after_epochs(false);
}
