//! Runs: a deleted job, labels saved as calls return, crash sweeps, stopping, hand edits, changes that
//! cannot be saved, events, and restarts.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use folo_server::Store;
use folo_server::api::*;
use folo_test_support::TestDir;
use serde_json::{Value, json};

use super::harness::{Step, boxes_reply, fixture, fixture_with, png, upload, wait_async};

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
    f.start(&job.id, json!({ "agent": "claude", "batch": 1, "parallel": 1 })).await;

    let file = home.join("label").join(&job.id).join("job.json");
    wait_async("job.json saved", Duration::from_secs(20), || async {
        let v: Value = serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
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
    let mut left: Vec<String> = std::fs::read_dir(dir.join("images"))
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    left.sort();
    assert_eq!(left, ["img0.png", "img1.png"]);
    assert!(!dir.join("tmp").exists());
    let page = f.images(&job.id, "").await;
    assert_eq!(page.total, 2);
    let uri = format!("/api/label/jobs/{}/images/{}", job.id, page.images[1].id);
    assert_eq!(f.app.bytes(&uri).await.1, png(1, 200, 100));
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
    assert_eq!((run.outcome, run.done, run.failed, run.total), (Some(LabelOutcome::Stopped), 1, 0, 2));
    assert_eq!(f.agent.calls(), 2);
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

    f.start(&job.id, json!({ "agent": "claude", "batch": 1, "parallel": 1 })).await;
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
    assert_eq!((run.outcome, run.total, run.done, run.failed), (Some(LabelOutcome::Completed), 2, 2, 0));
    assert_eq!(f.agent.calls(), 2);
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
    assert!(after.total == 1 && after.images[0].status == first.status);
    assert!(after.images[0].boxes.is_empty() && after.images[0].source.is_none());
    let counts = f.job(&job.id).await.counts;
    assert_eq!((counts.images, counts.labeled), (1, 0));
    assert_eq!(std::fs::read_dir(dir.join("images")).unwrap().count(), 1);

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
    let names = |d: &Path| {
        let mut v: Vec<_> = std::fs::read_dir(d).unwrap().map(|e| e.unwrap().file_name()).collect();
        v.sort();
        v
    };
    let before = names(&copy);

    let f = fixture(&home, vec![]);
    assert_eq!(f.app.get::<LabelJobList>("/api/label/jobs").await.jobs.len(), 1);
    assert_eq!(f.job(&job.id).await.run.unwrap().outcome, Some(LabelOutcome::Stopped));
    assert_eq!((std::fs::read(copy.join("job.json")).unwrap(), names(&copy)), (saved, before));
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
