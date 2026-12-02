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

use crate::common::{dir_names, read_json};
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

fn unwritable(dir: &Path, on: bool) -> bool {
    #[cfg(windows)]
    {
        let p = dir.join("job.json");
        let mut perms = std::fs::metadata(&p).unwrap().permissions();
        perms.set_readonly(on);
        std::fs::set_permissions(&p, perms).unwrap();
        true
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(if on { 0o555 } else { 0o755 }))
            .unwrap();
        let probe = dir.join(".probe");
        let blocked = std::fs::write(&probe, b"").is_err();
        let _ = std::fs::remove_file(&probe);
        blocked
    }
}

#[tokio::test]
async fn a_job_deleted_while_its_start_waits_for_the_agent_does_not_run() {
    let t = TestDir::new("label-start-delete");
    let f = fixture(&t.join("home"), vec![]);
    let job = f.job_with_images(2).await;
    let uri = format!("/api/label/jobs/{}", job.id);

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
    f.app.del(&uri).await;
    go.store(true, Ordering::SeqCst);

    starting.await.unwrap();
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(f.agent.calls(), 0);
    f.app.err_post(&format!("{uri}/stop"), json!({}), 404, "label_job_not_found").await;
}

#[tokio::test]
async fn a_run_saves_its_labels_while_later_calls_are_still_out() {
    let t = TestDir::new("label-save-during-run");
    let home = t.join("home");
    let gate = Arc::new(AtomicBool::new(false));
    let steps = vec![Step::Reply(boxes_reply(1, "car")), Step::Until(gate.clone())];
    let f = fixture_with(&home, steps, |s| s.label_save_every(Duration::from_millis(50)));
    let job = f.job_with_images(2).await;
    f.start(&job.id, seq()).await;

    let file = home.join("label").join(&job.id).join("job.json");
    wait_async("job.json saved", Duration::from_secs(20), || async {
        let v = read_json(&file);
        (v["images"][0]["status"] == "labeled" && v["run"]["usage"]["calls"] == 1).then_some(())
    })
    .await;
    assert_eq!(f.agent.calls(), 2);
    gate.store(true, Ordering::SeqCst);
    assert_eq!(f.idle(&job.id).await.counts.labeled, 2);
}

#[tokio::test]
async fn what_a_crash_left_in_a_job_folder_is_swept_on_start() {
    let t = TestDir::new("label-sweep");
    let home = t.join("home");
    let f = fixture(&home, vec![]);
    let job = f.job_with_images(2).await;
    drop(f);
    let dir = home.join("label").join(&job.id);
    std::fs::write(dir.join("images/.upload-1-7"), b"half an image").unwrap();
    std::fs::write(dir.join("images/never-recorded.png"), png(9, 8, 8)).unwrap();
    std::fs::create_dir_all(dir.join("tmp/call-3")).unwrap();
    std::fs::write(dir.join("tmp/call-3/1.jpg"), b"x").unwrap();

    let f = fixture(&home, vec![]);
    assert_eq!(dir_names(&dir.join("images")), ["img0.png", "img1.png"]);
    assert!(!dir.join("tmp").exists());
    let page = f.images(&job.id, "").await;
    assert_eq!(page.total, 2);
    assert_eq!(
        f.app.bytes(&format!("/api/label/jobs/{}/images/{}", job.id, page.images[1].id)).await.1,
        png(1, 200, 100)
    );
}

#[tokio::test]
async fn stopping_ends_the_calls_and_guards_images_in_the_run() {
    use LabelImageStatus::{Labeled, Labeling, Pending};
    let t = TestDir::new("label-stop");
    let f = fixture(&t.join("home"), vec![Step::Reply(boxes_reply(1, "car")), Step::Hold]);
    let job = f.job_with_images(4).await;
    let uri = format!("/api/label/jobs/{}", job.id);
    let all = f.images(&job.id, "").await.images;
    f.app.err_post(&format!("{uri}/stop"), json!({}), 409, "label_job_not_active").await;

    let ids: Vec<&str> = all[..3].iter().map(|i| i.id.as_str()).collect();
    f.start(&job.id, json!({ "agent": "claude", "image_ids": ids, "batch": 1, "parallel": 1 })).await;
    f.agent.wait_calls(2).await;
    let page = f.images(&job.id, "").await.images;
    assert_eq!(page.iter().map(|i| i.status).collect::<Vec<_>>(), [Labeled, Labeling, Pending, Pending]);
    assert_eq!(f.images(&job.id, "?status=labeling").await.total, 1);

    let boxes = json!({ "boxes": [] });
    let held = format!("{uri}/images/{}", page[1].id);
    f.app.err_post(&format!("{uri}/start"), json!({ "agent": "claude" }), 409, "label_job_active").await;
    f.app.err_put(&uri, json!({ "name": "x" }), 409, "label_job_active").await;
    f.app.err_del(&uri, 409, "label_job_active").await;
    f.app.err_post(&format!("{uri}/dataset"), json!({}), 409, "label_job_active").await;
    f.app.err_put(&held, boxes.clone(), 409, "label_job_active").await;
    f.app.err_del(&held, 409, "label_job_active").await;
    f.put_img(&job.id, &page[0].id, boxes.clone()).await;
    f.put_img(&job.id, &page[3].id, boxes.clone()).await;
    let waiting = f.put_img(&job.id, &page[2].id, boxes).await;
    assert_eq!(
        (waiting.status, waiting.source, f.job(&job.id).await.run.unwrap().total),
        (Labeled, Some(LabelSource::Manual), 2)
    );
    let added: LabelImagesAdded =
        f.app.ok(upload(&format!("{uri}/images"), &[("late.png", png(77, 50, 50))])).await;
    assert_eq!(added.job.status, LabelJobStatus::Running);

    assert_eq!(
        f.app.post::<LabelJob>(&format!("{uri}/stop"), json!({})).await.status,
        LabelJobStatus::Stopping
    );
    let run = f.idle(&job.id).await.run.unwrap();
    assert_eq!(
        (run.outcome, run.done, run.failed, run.total, f.agent.calls()),
        (Some(LabelOutcome::Stopped), 1, 0, 2, 2)
    );
    let st: Vec<_> = f.images(&job.id, "").await.images.into_iter().map(|i| i.status).collect();
    assert_eq!(st, [Labeled, Pending, Labeled, Labeled, Pending]);
    assert!(!t.join("home/label").join(&job.id).join("tmp").exists());
}

#[tokio::test]
async fn images_changed_by_hand_while_they_wait_leave_the_run() {
    let t = TestDir::new("label-withdraw");
    let gate = Arc::new(AtomicBool::new(false));
    let f = fixture(&t.join("home"), vec![Step::Until(gate.clone())]);
    let job = f.job_with_images(4).await;
    let all = f.images(&job.id, "").await.images;

    f.start(&job.id, seq()).await;
    f.agent.wait_calls(1).await;
    f.put_img(
        &job.id,
        &all[1].id,
        json!({ "boxes": [{ "class": 1, "x1": 10, "y1": 10, "x2": 60, "y2": 60 }] }),
    )
    .await;
    f.app.del(&format!("/api/label/jobs/{}/images/{}", job.id, all[2].id)).await;
    gate.store(true, Ordering::SeqCst);

    let run = f.idle(&job.id).await.run.unwrap();
    assert_eq!(
        (run.outcome, run.total, run.done, run.failed, f.agent.calls()),
        (Some(LabelOutcome::Completed), 2, 2, 0, 2)
    );
    let page = f.images(&job.id, "").await.images;
    let srcs: Vec<_> = page.iter().map(|i| i.source).collect();
    assert_eq!(srcs, [Some(LabelSource::Agent), Some(LabelSource::Manual), Some(LabelSource::Agent)]);
    assert_eq!(page[1].boxes, [BBox { class: 1, x1: 10.0, y1: 10.0, x2: 60.0, y2: 60.0 }]);
}

#[tokio::test]
async fn a_change_that_cannot_be_saved_is_undone() {
    let t = TestDir::new("label-save-fails");
    let home = t.join("home");
    let f = fixture(&home, vec![]);
    let job = f.job_with_images(1).await;
    let uri = format!("/api/label/jobs/{}", job.id);
    let first = f.images(&job.id, "").await.images[0].clone();
    let dir = home.join("label").join(&job.id);
    let file = dir.join("job.json");
    std::fs::remove_file(&file).unwrap();
    std::fs::create_dir_all(file.join("blocked")).unwrap();

    let boxes = json!({ "boxes": [{ "class": 1, "x1": 10, "y1": 10, "x2": 60, "y2": 60 }] });
    f.app.err_put(&format!("{uri}/images/{}", first.id), boxes.clone(), 500, "internal").await;
    let files = [("new1.png", png(7, 200, 100)), ("new2.png", png(8, 200, 100))];
    f.app.err(upload(&format!("{uri}/images"), &files), 500, "internal").await;
    let after = f.images(&job.id, "").await;
    assert!(
        after.total == 1
            && after.images[0].status == first.status
            && after.images[0].boxes.is_empty()
            && after.images[0].source.is_none()
    );
    let counts = f.job(&job.id).await.counts;
    assert_eq!((counts.images, counts.labeled, dir_names(&dir.join("images")).len()), (1, 0, 1));

    std::fs::remove_dir_all(&file).unwrap();
    let added: LabelImagesAdded = f.app.ok(upload(&format!("{uri}/images"), &files)).await;
    assert_eq!(added.added.iter().map(|i| i.id.as_str()).collect::<Vec<_>>(), ["2", "3"]);
    assert_eq!(f.put_img(&job.id, &first.id, boxes).await.source, Some(LabelSource::Manual));
}

#[tokio::test]
async fn events_follow_a_run() {
    let t = TestDir::new("label-events");
    let f = fixture(&t.join("home"), vec![]);
    let job = f.job_with_images(2).await;
    let uri = format!("/api/label/jobs/{}", job.id);

    let mut sse = f.app.sse(&format!("{uri}/events")).await;
    let (ev_name, ev_data) = sse.next_raw(Duration::from_secs(5)).await.unwrap();
    assert!(ev_name == "job" && ev_data.starts_with('{'));
    f.app.err_get("/api/label/jobs/lb_nope/events", 404, "label_job_not_found").await;

    let (snapshot, mut events) = f.store.labeler().unwrap().subscribe(&job.id).unwrap();
    assert_eq!(snapshot.counts.pending, 2);
    f.claude(&job.id).await;
    let page = f.images(&job.id, "").await.images;
    f.put_img(&job.id, &page[0].id, json!({ "boxes": [] })).await;
    f.app.del(&format!("{uri}/images/{}", page[1].id)).await;

    let mut seen = Vec::new();
    while let Ok(event) = events.try_recv() {
        seen.push(match &event {
            LabelEvent::Job(j) => format!("job {:?} {}/{}", j.status, j.counts.labeled, j.counts.images),
            LabelEvent::Image(i) => format!("image {} {:?}", i.id, i.status),
            LabelEvent::Removed(r) => format!("removed {}", r.id),
            LabelEvent::Log(_) => continue,
            LabelEvent::Reload => "reload".into(),
        });
    }
    assert_eq!(
        seen,
        [
            "job Running 0/2",
            "image 1 Labeling",
            "image 2 Labeling",
            "image 1 Labeled",
            "image 2 Labeled",
            "job Running 2/2",
            "job Idle 2/2",
            "image 1 Labeled",
            "job Idle 2/2",
            "removed 2",
            "job Idle 1/1",
        ]
    );
}

#[tokio::test]
async fn many_images_at_once_send_one_reload() {
    let t = TestDir::new("label-bulk");
    let photos = t.join("photos");
    std::fs::create_dir_all(&photos).unwrap();
    let one = png(1, 16, 16);
    for n in 0..120 {
        std::fs::write(photos.join(format!("{n:03}.png")), &one).unwrap();
    }
    let f = fixture(&t.join("home"), vec![]);
    let job = f.job_with_images(0).await;
    let (_, mut events) = f.store.labeler().unwrap().subscribe(&job.id).unwrap();
    let added: LabelImagesAdded =
        f.app.post(&format!("/api/label/jobs/{}/images", job.id), json!({ "path": photos })).await;
    assert_eq!(added.added.len(), 120);
    assert_eq!(events.try_recv().unwrap(), LabelEvent::Reload);
    assert!(matches!(events.try_recv().unwrap(), LabelEvent::Job(j) if j.counts.images == 120));
    assert!(events.try_recv().is_err());
}

#[tokio::test]
async fn a_run_cut_short_by_a_restart_is_closed_as_stopped() {
    let t = TestDir::new("label-restart");
    let home = t.join("home");
    let f = fixture(&home, vec![Step::Hold]);
    let job = f.job_with_images(2).await;
    f.start(&job.id, json!({ "agent": "claude" })).await;
    let file = home.join("label").join(&job.id).join("job.json");
    let saved = std::fs::read(&file).unwrap();
    f.store.shutdown();
    std::fs::write(&file, saved).unwrap();
    drop(f);

    let f = fixture(&home, vec![]);
    let job = f.job(&job.id).await;
    let run = job.run.unwrap();
    assert_eq!(
        (job.status, run.outcome, job.counts.pending),
        (LabelJobStatus::Idle, Some(LabelOutcome::Stopped), 2)
    );
    assert!(run.finished.is_some());
    assert!(
        f.logs(&job.id)
            .await
            .lines
            .last()
            .unwrap()
            .message
            .starts_with("the server stopped during the agent run")
    );
}

#[tokio::test]
async fn a_copied_job_folder_is_left_as_it_is() {
    let t = TestDir::new("label-copy");
    let home = t.join("home");
    let (job, _, copy, saved) = job_with_copy(&home, true).await;
    let before = dir_names(&copy);

    let f = fixture(&home, vec![]);
    assert_eq!(f.app.get::<LabelJobList>("/api/label/jobs").await.jobs.len(), 1);
    assert_eq!(f.job(&job.id).await.run.unwrap().outcome, Some(LabelOutcome::Stopped));
    assert_eq!((std::fs::read(copy.join("job.json")).unwrap(), dir_names(&copy)), (saved, before));
}

#[tokio::test]
async fn a_damaged_job_record_does_not_hide_its_backup() {
    let t = TestDir::new("label-copy-damaged");
    let home = t.join("home");
    let (job, dir, _, saved) = job_with_copy(&home, false).await;
    let mut newer: Value = serde_json::from_slice(&saved).unwrap();
    newer["version"] = json!(999);
    for damaged in [newer, json!({ "id": job.id })] {
        std::fs::write(dir.join("job.json"), damaged.to_string()).unwrap();
        let f = fixture(&home, vec![]);
        assert_eq!(f.app.get::<LabelJobList>("/api/label/jobs").await.jobs.len(), 1);
        assert_eq!(f.job(&job.id).await.name, job.name);
        f.store.shutdown();
    }
}

#[tokio::test]
async fn a_job_whose_recovery_cannot_be_written_does_not_hide_its_backup() {
    let t = TestDir::new("label-copy-unwritable");
    let home = t.join("home");
    let (job, dir, _, saved) = job_with_copy(&home, true).await;
    let blocked = unwritable(&dir, true);

    let f = fixture(&home, vec![]);
    let list: LabelJobList = f.app.get("/api/label/jobs").await;
    let got = f.job(&job.id).await;
    f.store.shutdown();
    let original = std::fs::read(dir.join("job.json")).unwrap();
    unwritable(&dir, false);
    assert_eq!((list.jobs.len(), got.run.unwrap().outcome), (1, Some(LabelOutcome::Stopped)));
    if blocked {
        assert_eq!(original, saved);
    }
}

#[tokio::test]
async fn replies_that_cannot_be_read_fail_their_images_only() {
    let partial = json!({ "images": [{ "image": 2, "boxes": [
        { "label": "truck", "box": [0, 0, 500, 500] },
        { "label": "Person", "box": [100, 50, 200, 100] },
    ] }] });
    let steps = vec![
        Step::Reply("I'm sorry, I can't see any images.".into()),
        Step::Reply("{\"oops\": true}".into()),
        Step::Reply(format!("```json\n{partial}\n```")),
    ];
    let (_t, f, job, done) =
        run_script("label-bad-replies", steps, 4, json!({ "agent": "claude", "parallel": 1 })).await;
    let run = done.run.unwrap();
    assert_eq!(
        (run.outcome, run.done, run.failed, run.usage.calls, f.agent.calls()),
        (Some(LabelOutcome::Completed), 1, 3, 3, 3)
    );
    assert_eq!(done.counts, LabelCounts { images: 4, pending: 0, labeled: 1, failed: 3, boxes: 1 });

    let page = f.images(&job.id, "").await;
    use LabelImageStatus::{Failed, Labeled};
    let st: Vec<_> = page.images.iter().map(|i| (i.status, i.boxes.len())).collect();
    assert_eq!(st, [(Failed, 0), (Failed, 0), (Failed, 0), (Labeled, 1)]);
    assert!(page.images[0].error.as_deref().unwrap().starts_with("the reply is not the JSON asked for"));
    assert_eq!(page.images[2].error.as_deref(), Some("the agent's reply left this image out"));
    assert_eq!(page.images[3].boxes, [BBox { class: 1, x1: 100.0, y1: 50.0, x2: 200.0, y2: 100.0 }]);
    let logs = f.logs(&job.id).await;
    let text: Vec<&str> = logs.lines.iter().map(|l| l.message.as_str()).collect();
    assert!(text.iter().any(|m| m.starts_with("call 1: the reply has no JSON object; asking once more")));
    assert!(text.iter().any(|m| m.starts_with("call 2: 1 box dropped")));

    let again = f.start(&job.id, json!({ "agent": "claude" })).await;
    assert_eq!(again.run.unwrap().total, 3);
    let done = f.idle(&job.id).await;
    assert_eq!(done.counts, LabelCounts { images: 4, pending: 0, labeled: 4, failed: 0, boxes: 4 });
    assert!(f.images(&job.id, "").await.images.iter().all(|i| i.error.is_none()));
    assert_eq!((done.usage.calls, done.run.unwrap().usage.calls), (5, 2));
}

#[tokio::test]
async fn a_cli_error_ends_the_run_before_more_calls_are_made() {
    let steps = vec![Step::Reply(boxes_reply(1, "car")), Step::Fail("Invalid API key · Please run /login")];
    let (_t, f, job, done) = run_script("label-cli-error", steps, 6, seq()).await;
    let run = done.run.unwrap();
    assert_eq!(
        (run.outcome, run.error.as_deref(), run.hint.as_deref()),
        (Some(LabelOutcome::Failed), Some("Invalid API key · Please run /login"), Some("sign in first"))
    );
    assert_eq!((f.agent.calls(), run.done, run.failed, run.total), (2, 1, 0, 6));
    assert_eq!(done.counts, LabelCounts { images: 6, pending: 5, labeled: 1, failed: 0, boxes: 1 });
    let logs = f.logs(&job.id).await;
    let last = logs.lines.last().unwrap();
    assert!(
        last.level == LogLevel::Error && last.message.starts_with("Claude Code stopped: Invalid API key")
    );

    let again = f.start(&job.id, json!({ "agent": "claude" })).await;
    assert_eq!((again.run.unwrap().total, f.idle(&job.id).await.counts.labeled), (5, 6));
}

#[tokio::test]
async fn a_passing_fault_is_asked_again_once_and_the_run_goes_on() {
    let steps = vec![
        Step::Fail(OVERLOADED),
        Step::Reply(boxes_reply(1, "car")),
        Step::FailPaid("stream disconnected before completion: error sending request"),
        Step::FailPaid("exceeded retry limit, last status: 503 Service Unavailable"),
    ];
    let (_t, f, job, done) = run_script("label-transient", steps, 3, seq()).await;
    let run = done.run.unwrap();
    assert_eq!(
        (run.outcome, run.done, run.failed, f.agent.calls(), run.usage.calls),
        (Some(LabelOutcome::Completed), 2, 1, 5, 4)
    );
    assert_eq!((run.usage.input_tokens, done.usage), (2 * 1000 + 2 * paid().input_tokens, run.usage));
    assert_eq!(
        f.images(&job.id, "").await.images[1].error.as_deref(),
        Some("exceeded retry limit, last status: 503 Service Unavailable")
    );
    let logs = f.logs(&job.id).await;
    let text: Vec<&str> = logs.lines.iter().map(|l| l.message.as_str()).collect();
    assert!(
        text.iter().any(|m| m.starts_with("call 1: API Error: 529") && m.ends_with("asking again in 0 s"))
    );
    assert!(text.iter().any(|m| m.starts_with("call 2: stream disconnected")));
}

#[tokio::test]
async fn passing_faults_in_a_row_end_the_run_and_a_usage_limit_ends_it_at_once() {
    let (_t, f, _, done) =
        run_script("label-transient-run", (0..6).map(|_| Step::Fail(OVERLOADED)).collect(), 5, seq()).await;
    let run = done.run.unwrap();
    assert_eq!(
        (run.outcome, f.agent.calls(), run.hint.as_deref()),
        (Some(LabelOutcome::Failed), 6, Some(BUSY))
    );
    assert!(run.error.unwrap().starts_with("3 calls in a row failed; the last one: API Error: 529"));
    assert_eq!(done.counts, LabelCounts { images: 5, pending: 2, labeled: 0, failed: 3, boxes: 0 });

    let limit = "You've hit your session limit · resets 3pm (Europe/Berlin)";
    let (_t, f, _, done) = run_script("label-usage-limit", vec![Step::Fail(limit)], 2, seq()).await;
    let run = done.run.unwrap();
    assert_eq!(
        (run.outcome, f.agent.calls(), run.error.as_deref()),
        (Some(LabelOutcome::Failed), 1, Some(limit))
    );
    assert!(
        run.hint.unwrap().starts_with("the account's usage limit was reached (resets 3pm (Europe/Berlin))")
    );

    let rate = "API Error: 429 Rate limit reached. Please try again in 0.05s.";
    let (_t, f, _, done) =
        run_script("label-rate-limit", vec![Step::Fail(rate)], 1, json!({ "agent": "claude" })).await;
    let run = done.run.unwrap();
    assert_eq!((run.outcome, run.done, f.agent.calls()), (Some(LabelOutcome::Completed), 1, 2));
}

#[tokio::test]
async fn a_status_that_is_no_fault_keeps_the_hint_its_text_would_get_out_of_the_run() {
    let steps = vec![Step::FailStatus("API Error: 503 Service Unavailable", 400)];
    let (_t, f, _, done) = run_script("label-status-hint", steps, 2, seq()).await;
    let run = done.run.unwrap();
    assert_eq!(
        (run.outcome, f.agent.calls(), run.error.as_deref(), run.hint.as_deref()),
        (Some(LabelOutcome::Failed), 1, Some("API Error: 503 Service Unavailable"), None)
    );
}

#[tokio::test]
async fn a_batch_makes_two_calls_at_most_whatever_made_them_fail() {
    let steps = vec![
        Step::FailPaid("API Error: 503 Service Unavailable"),
        Step::Reply("Sure! Here are the boxes.".into()),
        Step::Fail("API Error: 503 Service Unavailable"),
    ];
    let (_t, f, job, done) = run_script("label-mixed-failures", steps, 2, seq()).await;
    let run = done.run.unwrap();
    assert_eq!(
        (run.outcome, run.done, run.failed, f.agent.calls()),
        (Some(LabelOutcome::Completed), 1, 1, 4)
    );
    assert_eq!((run.usage.calls, run.usage.input_tokens), (3, paid().input_tokens + 2 * 1000));
    assert_eq!(f.images(&job.id, "").await.images[0].error.as_deref(), Some("the reply has no JSON object"));
}

#[tokio::test]
async fn an_image_whose_every_box_was_dropped_fails_instead_of_looking_empty() {
    let reply = json!({ "images": [{ "image": 1, "boxes": [["car", 300, 150, 400, 200]] }, { "image": 2, "boxes": [] }] });
    let (_t, f, job, done) = run_script(
        "label-all-dropped",
        vec![Step::Reply(reply.to_string())],
        2,
        json!({ "agent": "claude" }),
    )
    .await;
    assert_eq!(done.counts, LabelCounts { images: 2, pending: 0, labeled: 1, failed: 1, boxes: 0 });
    let page = f.images(&job.id, "").await;
    assert!(
        page.images[0]
            .error
            .as_deref()
            .unwrap()
            .starts_with("the one box the agent gave this image was dropped")
    );
    assert_eq!((page.images[1].status, page.images[1].error.as_deref()), (LabelImageStatus::Labeled, None));
}

#[tokio::test]
async fn a_failed_relabel_keeps_the_labels_and_their_review() {
    let t = TestDir::new("label-failed-relabel");
    let g = || Step::Reply("Sure! Here are the boxes you asked for.".into());
    let f = fixture(&t.join("home"), vec![g(), g(), Step::Timeout]);
    let job = f.job_with_images(3).await;
    let ids: Vec<String> = f.images(&job.id, "").await.images.into_iter().map(|i| i.id).collect();
    let saved = json!({ "boxes": [{ "class": 1, "x1": 10, "y1": 10, "x2": 90, "y2": 60 }] });
    for id in &ids[..2] {
        f.put_img(&job.id, id, saved.clone()).await;
    }

    f.run_idle(&job.id, json!({ "agent": "claude", "image_ids": [ids[0], ids[2]], "batch": 2 })).await;
    let done = f.run_idle(&job.id, json!({ "agent": "claude", "image_ids": [ids[0]] })).await;
    let run = done.run.unwrap();
    assert_eq!((run.outcome, run.done, run.failed), (Some(LabelOutcome::Completed), 0, 1));
    assert_eq!(done.counts, LabelCounts { images: 3, pending: 0, labeled: 2, failed: 1, boxes: 2 });
    let page = f.images(&job.id, "").await.images;
    assert_eq!(
        (page[0].status, page[0].source, page[0].reviewed, page[0].boxes.len()),
        (LabelImageStatus::Labeled, Some(LabelSource::Manual), true, 1)
    );
    assert!(page[0].error.as_deref().unwrap().starts_with("Claude Code did not answer"));
    assert_eq!(
        (page[2].status, page[2].error.as_deref()),
        (LabelImageStatus::Failed, Some("the reply has no JSON object"))
    );
    assert_eq!(f.images(&job.id, "?status=labeled&reviewed=true").await.total, 2);
    let ds: Dataset =
        f.app.created(&format!("/api/label/jobs/{}/dataset", job.id), json!({ "val_fraction": 0 })).await;
    assert_eq!(ds.splits, Splits { train: 2, val: 0, test: 0 });

    f.run_idle(&job.id, json!({ "agent": "claude", "image_ids": [ids[0]] })).await;
    let again = &f.images(&job.id, "").await.images[0];
    assert_eq!(
        (again.source, again.reviewed, again.error.as_deref()),
        (Some(LabelSource::Agent), false, None)
    );
}

#[tokio::test]
async fn an_agent_that_only_returns_garbage_is_given_up_on_after_three_calls() {
    let steps = (0..6).map(|_| Step::Reply("Sure! Here are the boxes you asked for.".into())).collect();
    let (_t, f, _, done) = run_script("label-garbage", steps, 6, seq()).await;
    let run = done.run.unwrap();
    assert_eq!((run.outcome, f.agent.calls(), run.usage.calls), (Some(LabelOutcome::Failed), 3, 3));
    assert!(
        run.error.unwrap().starts_with("3 calls in a row failed; the last one: the reply has no JSON object")
    );
    assert_eq!(done.counts, LabelCounts { images: 6, pending: 4, labeled: 0, failed: 2, boxes: 0 });
}

#[tokio::test]
async fn calls_that_time_out_in_a_row_end_the_run() {
    let steps = vec![Step::Timeout, Step::Timeout, Step::Timeout];
    let (_t, f, _, done) = run_script("label-timeouts", steps, 5, seq()).await;
    let run = done.run.unwrap();
    assert_eq!((run.outcome, f.agent.calls()), (Some(LabelOutcome::Failed), 3));
    assert!(
        run.error.unwrap().starts_with("3 calls in a row failed; the last one: Claude Code did not answer")
    );
    assert_eq!(done.counts, LabelCounts { images: 5, pending: 2, labeled: 0, failed: 3, boxes: 0 });
}

#[tokio::test]
async fn start_refuses_what_it_cannot_run() {
    let t = TestDir::new("label-start-errors");
    let f = fixture(&t.join("home"), vec![]);
    let job = f.job_with_images(1).await;
    let start = format!("/api/label/jobs/{}/start", job.id);

    f.app.err_post(&start, json!({ "agent": "gemini" }), 422, "invalid_body").await;
    let e = f.app.err_post(&start, json!({ "agent": "codex" }), 501, "not_supported").await;
    assert_eq!(
        (e.message.as_str(), e.hint.as_deref()),
        ("Codex is not installed on the server's machine", Some("install it"))
    );
    for bad in [
        json!({ "agent": "claude", "model": "x; rm -rf /" }),
        json!({ "agent": "claude", "model": "m".repeat(101) }),
        json!({ "agent": "claude", "batch": 0 }),
        json!({ "agent": "claude", "batch": 17 }),
        json!({ "agent": "claude", "parallel": 9 }),
        json!({ "agent": "claude", "image_ids": ["404"] }),
        json!({ "agent": "claude", "note": "n".repeat(2001) }),
        json!({ "agent": "claude", "fast": true }),
    ] {
        f.app.err_post(&start, bad, 400, "invalid_body").await;
    }
    f.app
        .err_post("/api/label/jobs/lb_nope/start", json!({ "agent": "claude" }), 404, "label_job_not_found")
        .await;
    assert_eq!(f.agent.calls(), 0);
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
    let asked = f.agent.asked.lock().unwrap()[0].clone();
    assert_eq!(
        (asked.model.as_deref(), asked.effort, asked.fast),
        (Some("claude-opus-5-5[1m]"), LabelEffort::Medium, false)
    );
    let empty = f.job_with_images(0).await;
    assert!(
        f.app
            .err_post(
                &format!("/api/label/jobs/{}/start", empty.id),
                json!({ "agent": "claude" }),
                400,
                "invalid_body"
            )
            .await
            .message
            .contains("the job has no images")
    );
    let all = f.start(&job.id, json!({ "agent": "claude", "scope": "all" })).await;
    assert_eq!(all.run.unwrap().total, 1);
    f.idle(&job.id).await;
}

#[tokio::test]
async fn the_mock_server_has_no_agent_labeling() {
    let app = Http::mock_app();
    let system: Value = app.get("/api/system").await;
    assert!(!system["features"].as_array().unwrap().contains(&json!("agent_labeling")));
    app.err_gets(&[
        ("/api/label/agents", 501, "not_implemented"),
        ("/api/label/jobs", 501, "not_implemented"),
        ("/api/label/jobs/lb_1", 501, "not_implemented"),
        ("/api/label/jobs/lb_1/events", 501, "not_implemented"),
    ])
    .await;
    app.err_post("/api/label/jobs", json!({ "name": "x", "classes": ["a"] }), 501, "not_implemented").await;
}
