//! Labeling runs: lifecycle, saving, crash sweeps, stopping, hand edits, events, restarts, and call failures.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use folo_server::Store;
use folo_server::api::*;
use folo_server::label::agent::BUSY;
use folo_test_support::TestDir;
use serde_json::{Value, json};

use crate::common::{dir_names, read_json, write_files};
use crate::{Fixture, Http, Step, boxes_reply, fixture, fixture_with, paid, png, upload, wait_async};

const OVERLOADED: &str =
    r#"API Error: 529 {"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#;

fn seq() -> Value {
    json!({ "agent": "claude", "batch": 1, "parallel": 1 })
}

async fn run_script(
    tag: &str,
    steps: Vec<Step>,
    n: u8,
    body: Value,
) -> (TestDir, Fixture, LabelJob, LabelJob) {
    let t = TestDir::new(tag);
    let f = fixture(&t.join("home"), steps);
    let job = f.job_with_images(n).await;
    let done = f.run_idle(&job.id, body).await;
    (t, f, job, done)
}

async fn job_with_copy(home: &Path, start: bool) -> (LabelJob, PathBuf, PathBuf, Vec<u8>) {
    let f = fixture(home, if start { vec![Step::Hold] } else { vec![] });
    let job = f.job_with_images(2).await;
    if start {
        f.start(&job.id, json!({ "agent": "claude" })).await;
    }
    let dir = home.join("label").join(&job.id);
    let saved = std::fs::read(dir.join("job.json")).unwrap();
    f.store.shutdown();
    drop(f);
    let copy = home.join("label").join(format!("{} - Copy", job.id));
    std::fs::create_dir_all(&copy).unwrap();
    std::fs::write(dir.join("job.json"), &saved).unwrap();
    std::fs::write(copy.join("job.json"), &saved).unwrap();
    (job, dir, copy, saved)
}

#[tokio::test]
async fn run_lifecycle_saving_sweeps_stopping_withdrawal_rollback_and_events() {
    use LabelImageStatus::{Labeled, Labeling, Pending};

    // 1. Delete while start probes agent does not start a run.
    let t = TestDir::new("label-lifecycle");
    let home = t.join("home");
    let f = fixture(&home, vec![]);
    let jdel = f.job_with_images(2).await;
    let uri = format!("/api/label/jobs/{}", jdel.id);
    let (begun, go) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
    *f.agent.slow_probe.lock().unwrap() = Some((begun.clone(), go.clone()));
    let (app, start_uri) = (f.app.clone(), format!("{uri}/start"));
    let starting = tokio::spawn(async move {
        app.err_post(&start_uri, json!({ "agent": "claude" }), 404, "label_job_not_found").await
    });
    wait_async("slow probe", Duration::from_secs(10), || async {
        begun.load(Ordering::SeqCst).then_some(())
    })
    .await;
    f.del_job(&jdel.id).await;
    go.store(true, Ordering::SeqCst);
    starting.await.unwrap();
    assert_eq!(f.agent.calls(), 0);

    // 2. Periodic save during run + crash-leftover sweep on reload.
    let gate = Arc::new(AtomicBool::new(false));
    let f2 = fixture_with(
        &t.join("save"),
        vec![Step::Reply(boxes_reply(1, "car")), Step::Until(gate.clone())],
        |s| s.label_save_every(Duration::from_millis(50)),
    );
    let js = f2.job_with_images(2).await;
    f2.start(&js.id, seq()).await;
    let jfile = t.join("save/label").join(&js.id).join("job.json");
    wait_async("saved", Duration::from_secs(20), || async {
        (read_json(&jfile)["images"][0]["status"] == "labeled").then_some(())
    })
    .await;
    gate.store(true, Ordering::SeqCst);
    assert_eq!(f2.idle(&js.id).await.counts.labeled, 2);
    drop(f2);
    let sdir = t.join("save/label").join(&js.id);
    write_files(&sdir, &[("images/.upload-1-7", "half"), ("tmp/call-3/1.jpg", "x")]);
    std::fs::write(sdir.join("images/never-recorded.png"), png(9, 8, 8)).unwrap();
    let _f2b = fixture(&t.join("save"), vec![]);
    assert_eq!(
        (dir_names(&sdir.join("images")), sdir.join("tmp").exists()),
        (vec!["img0.png".into(), "img1.png".into()], false)
    );

    // 3. Stopping active run guards in-flight images, allows editing/withdrawing waiting ones, and stops cleanly.
    let f3 = fixture(&t.join("stop"), vec![Step::Reply(boxes_reply(1, "car")), Step::Hold]);
    let j3 = f3.job_with_images(4).await;
    let u3 = format!("/api/label/jobs/{}", j3.id);
    let all = f3.images(&j3.id, "").await.images;
    f3.app.err_post(&format!("{u3}/stop"), json!({}), 409, "label_job_not_active").await;
    let ids: Vec<&str> = all[..3].iter().map(|i| i.id.as_str()).collect();
    f3.start(&j3.id, json!({ "agent": "claude", "image_ids": ids, "batch": 1, "parallel": 1 })).await;
    f3.agent.wait_calls(2).await;
    let page = f3.images(&j3.id, "").await.images;
    assert_eq!(page.iter().map(|i| i.status).collect::<Vec<_>>(), [Labeled, Labeling, Pending, Pending]);
    let held = format!("{u3}/images/{}", page[1].id);
    f3.app.err_post(&format!("{u3}/start"), json!({ "agent": "claude" }), 409, "label_job_active").await;
    f3.app.err_del(&u3, 409, "label_job_active").await;
    f3.app.err_put(&held, json!({ "boxes": [] }), 409, "label_job_active").await;
    let waiting = f3.put_img(&j3.id, &page[2].id, json!({ "boxes": [] })).await;
    assert_eq!((waiting.status, f3.job(&j3.id).await.run.unwrap().total), (Labeled, 2));
    assert_eq!(f3.stop(&j3.id).await.status, LabelJobStatus::Stopping);
    let r3 = f3.idle(&j3.id).await.run.unwrap();
    assert_eq!((r3.outcome, r3.done, r3.total), (Some(LabelOutcome::Stopped), 1, 2));

    // 4. Hand edit + delete while waiting withdraws from active run without losing manual edits.
    let g4 = Arc::new(AtomicBool::new(false));
    let f4 = fixture(&t.join("withdraw"), vec![Step::Until(g4.clone())]);
    let j4 = f4.job_with_images(4).await;
    let a4 = f4.images(&j4.id, "").await.images;
    f4.start(&j4.id, seq()).await;
    f4.agent.wait_calls(1).await;
    f4.put_img(
        &j4.id,
        &a4[1].id,
        json!({ "boxes": [{ "class": 1, "x1": 10, "y1": 10, "x2": 60, "y2": 60 }] }),
    )
    .await;
    f4.del_img(&j4.id, &a4[2].id).await;
    g4.store(true, Ordering::SeqCst);
    assert_eq!((f4.idle(&j4.id).await.run.unwrap().total, f4.agent.calls()), (2, 2));
    assert_eq!(f4.images(&j4.id, "").await.images[1].source, Some(LabelSource::Manual));

    // 5. Failed disk save rolls back in-memory mutations.
    let j5 = f.job_with_images(1).await;
    let u5 = format!("/api/label/jobs/{}", j5.id);
    let first5 = f.images(&j5.id, "").await.images[0].clone();
    let f5 = home.join("label").join(&j5.id).join("job.json");
    std::fs::remove_file(&f5).unwrap();
    std::fs::create_dir_all(f5.join("blocked")).unwrap();
    f.app.err_put(&format!("{u5}/images/{}", first5.id), json!({ "boxes": [] }), 500, "internal").await;
    f.app.err(upload(&format!("{u5}/images"), &[("n.png", png(7, 200, 100))]), 500, "internal").await;
    assert_eq!((f.images(&j5.id, "").await.total, f.job(&j5.id).await.counts.labeled), (1, 0));
    std::fs::remove_dir_all(&f5).unwrap();

    // 6. SSE events follow a run and bulk import (>100 images) collapses into one Reload event.
    let je = f.job_with_images(2).await;
    let mut sse = f.app.sse(&format!("/api/label/jobs/{}/events", je.id)).await;
    assert_eq!(sse.next_raw(Duration::from_secs(5)).await.unwrap().0, "job");
    f.app.err_get("/api/label/jobs/lb_nope/events", 404, "label_job_not_found").await;
    let (_, mut evs) = f.store.labeler().unwrap().subscribe(&je.id).unwrap();
    f.claude(&je.id).await;
    let pe = f.images(&je.id, "").await.images;
    f.del_img(&je.id, &pe[1].id).await;
    let mut seen = Vec::new();
    while let Ok(ev) = evs.try_recv() {
        seen.push(match ev {
            LabelEvent::Job(_) => "job",
            LabelEvent::Image(_) => "image",
            LabelEvent::Removed(_) => "removed",
            LabelEvent::Log(_) => continue,
            LabelEvent::Reload => "reload",
        });
    }
    assert!(seen.contains(&"image") && seen.contains(&"removed") && seen.last() == Some(&"job"));

    let photos = t.join("bulk");
    std::fs::create_dir_all(&photos).unwrap();
    let one = png(1, 16, 16);
    for n in 0..120 {
        std::fs::write(photos.join(format!("{n:03}.png")), &one).unwrap();
    }
    let jb = f.job_with_images(0).await;
    let (_, mut evb) = f.store.labeler().unwrap().subscribe(&jb.id).unwrap();
    assert_eq!(
        (f.add_path(&jb.id, json!({ "path": photos })).await.added.len(), evb.try_recv().unwrap()),
        (120, LabelEvent::Reload)
    );
}

#[tokio::test]
async fn restart_closes_interrupted_run_and_falls_back_on_damaged_or_unwritable_copy() {
    let t = TestDir::new("label-restart");
    let (j2, _, copy2, saved2) = job_with_copy(&t.join("c1"), true).await;
    let f2 = fixture(&t.join("c1"), vec![]);
    assert_eq!(
        (f2.jobs().await.len(), f2.job(&j2.id).await.run.unwrap().outcome),
        (1, Some(LabelOutcome::Stopped))
    );
    assert_eq!(std::fs::read(copy2.join("job.json")).unwrap(), saved2);
    assert!(
        f2.logs(&j2.id)
            .await
            .lines
            .last()
            .unwrap()
            .message
            .starts_with("the server stopped during the agent run")
    );

    let (j3, dir3, _, _) = job_with_copy(&t.join("c2"), false).await;
    std::fs::write(dir3.join("job.json"), json!({ "id": j3.id }).to_string()).unwrap();
    let f3 = fixture(&t.join("c2"), vec![]);
    assert_eq!(f3.job(&j3.id).await.name, j3.name);
    f3.store.shutdown();
}

#[tokio::test]
async fn agent_reply_errors_transient_retries_limits_and_failed_relabel() {
    // 1. Unreadable replies fail only their images and can be retried; dropped-all-boxes fails instead of empty.
    let partial = json!({ "images": [{ "image": 2, "boxes": [{ "label": "truck", "box": [0, 0, 500, 500] }, { "label": "Person", "box": [100, 50, 200, 100] }] }] });
    let steps = vec![
        Step::Reply("no json".into()),
        Step::Reply("{\"oops\":true}".into()),
        Step::Reply(format!("```json\n{partial}\n```")),
    ];
    let (_t, f, job, done) =
        run_script("label-bad-replies", steps, 4, json!({ "agent": "claude", "parallel": 1 })).await;
    assert_eq!((done.counts.labeled, done.counts.failed, f.agent.calls()), (1, 3, 3));
    assert_eq!(f.claude(&job.id).await.counts.labeled, 4);

    let all_drop = json!({ "images": [{ "image": 1, "boxes": [["car", 300, 150, 400, 200]] }, { "image": 2, "boxes": [] }] });
    let (_t, f, job, done) = run_script(
        "label-all-dropped",
        vec![Step::Reply(all_drop.to_string())],
        2,
        json!({ "agent": "claude" }),
    )
    .await;
    assert_eq!((done.counts.labeled, done.counts.failed), (1, 1));
    assert!(f.images(&job.id, "").await.images[0].error.as_deref().unwrap().contains("was dropped"));

    // 2. Hard CLI error stops immediately; transient fault retries once and caps at 2 calls/batch; 429 retries.
    let (_t, f, _, done) = run_script(
        "label-cli-err",
        vec![Step::Reply(boxes_reply(1, "car")), Step::Fail("Invalid API key · Please run /login")],
        6,
        seq(),
    )
    .await;
    let r = done.run.unwrap();
    assert_eq!(
        (r.outcome, r.hint.as_deref(), f.agent.calls()),
        (Some(LabelOutcome::Failed), Some("sign in first"), 2)
    );

    let tsteps = vec![
        Step::Fail(OVERLOADED),
        Step::Reply(boxes_reply(1, "car")),
        Step::FailPaid("stream disconnected before completion: error sending request"),
        Step::FailPaid("exceeded retry limit, last status: 503 Service Unavailable"),
    ];
    let (_t, f, _, done) = run_script("label-transient", tsteps, 3, seq()).await;
    let r = done.run.unwrap();
    assert_eq!(
        (r.outcome, r.done, r.failed, f.agent.calls(), r.usage.input_tokens),
        (Some(LabelOutcome::Completed), 2, 1, 5, 2 * 1000 + 2 * paid().input_tokens)
    );

    // 3. Consecutive soft failures, usage limits, and timeout cap.
    let lim = "You've hit your session limit · resets 3pm (UTC)";
    let g = || Step::Reply("no json".into());
    for (tag, steps, n, calls, failed, err, hint) in [
        (
            "ov",
            (0..6).map(|_| Step::Fail(OVERLOADED)).collect(),
            5,
            6,
            3,
            "3 calls in a row failed",
            Some(BUSY),
        ),
        ("lim", vec![Step::Fail(lim)], 2, 1, 0, lim, Some("the account's usage limit")),
        ("to", vec![Step::Timeout, Step::Timeout, Step::Timeout], 5, 3, 3, "3 calls in a row failed", None),
    ] {
        let (_t, f, _, done) = run_script(tag, steps, n, seq()).await;
        let r = done.run.unwrap();
        assert_eq!(
            (r.outcome, f.agent.calls(), done.counts.failed),
            (Some(LabelOutcome::Failed), calls, failed),
            "{tag}"
        );
        assert!(r.error.as_deref().unwrap().starts_with(err), "{tag}");
        assert_eq!(
            r.hint.as_deref().is_some_and(|h| hint.is_some_and(|p| h.starts_with(p))),
            hint.is_some(),
            "{tag}"
        );
    }

    // 4. Failed relabel preserves existing manual labels and review status.
    let t = TestDir::new("label-relabel");
    let f = fixture(&t.join("home"), vec![g(), g(), Step::Timeout]);
    let job = f.job_with_images(3).await;
    let ids: Vec<String> = f.images(&job.id, "").await.images.into_iter().map(|i| i.id).collect();
    for id in &ids[..2] {
        f.put_img(&job.id, id, json!({ "boxes": [{ "class": 1, "x1": 10, "y1": 10, "x2": 90, "y2": 60 }] }))
            .await;
    }
    f.run_idle(&job.id, json!({ "agent": "claude", "image_ids": [ids[0], ids[2]], "batch": 2 })).await;
    f.run_idle(&job.id, json!({ "agent": "claude", "image_ids": [ids[0]] })).await;
    let page = f.images(&job.id, "").await.images;
    assert_eq!(
        (page[0].status, page[0].source, page[0].reviewed, page[2].status),
        (LabelImageStatus::Labeled, Some(LabelSource::Manual), true, LabelImageStatus::Failed)
    );
    f.run_idle(&job.id, json!({ "agent": "claude", "image_ids": [ids[0]] })).await;
    let again = &f.images(&job.id, "").await.images[0];
    assert_eq!(
        (again.source, again.reviewed, again.error.as_deref()),
        (Some(LabelSource::Agent), false, None)
    );
}

#[tokio::test]
async fn start_validation_errors_and_mock_not_implemented() {
    let t = TestDir::new("label-start-errors");
    let f = fixture(&t.join("home"), vec![]);
    let job = f.job_with_images(1).await;
    let start = format!("/api/label/jobs/{}/start", job.id);

    f.app.err_post(&start, json!({ "agent": "gemini" }), 422, "invalid_body").await;
    assert_eq!(
        f.app.err_post(&start, json!({ "agent": "codex" }), 501, "not_supported").await.hint.as_deref(),
        Some("install it")
    );
    for bad in [
        json!({ "agent": "claude", "model": "x; rm -rf /" }),
        json!({ "agent": "claude", "batch": 0 }),
        json!({ "agent": "claude", "image_ids": ["404"] }),
        json!({ "agent": "claude", "fast": true }),
    ] {
        f.app.err_post(&start, bad, 400, "invalid_body").await;
    }
    f.app
        .err_post("/api/label/jobs/lb_nope/start", json!({ "agent": "claude" }), 404, "label_job_not_found")
        .await;
    f.app.err_post(&format!("/api/label/jobs/{}/dataset", job.id), json!({}), 400, "invalid_dataset").await;
    f.app
        .err_post(
            &format!("/api/label/jobs/{}/dataset", job.id),
            json!({ "name": "a\nb" }),
            400,
            "invalid_body",
        )
        .await;

    f.run_idle(&job.id, json!({ "agent": "claude", "model": "claude-opus-5-5[1m]" })).await;
    assert_eq!(f.agent.asked.lock().unwrap()[0].model.as_deref(), Some("claude-opus-5-5[1m]"));
    let empty = f.job_with_images(0).await;
    f.app
        .err_post(
            &format!("/api/label/jobs/{}/start", empty.id),
            json!({ "agent": "claude" }),
            400,
            "invalid_body",
        )
        .await;

    let mock = Http::mock_app();
    assert!(!mock.has_feature("agent_labeling").await);
    mock.err_get("/api/label/jobs", 501, "not_implemented").await;
    mock.err_post("/api/label/jobs", json!({ "name": "x", "classes": ["a"] }), 501, "not_implemented").await;
}
