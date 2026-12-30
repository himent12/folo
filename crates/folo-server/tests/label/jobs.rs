//! Jobs: upload, label, review and make a dataset; folder images read in place; image filters and revisions.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use axum::http::header;
use folo_server::api::*;
use folo_test_support::TestDir;
use serde_json::{Value, json};

use crate::common::{dir_names, dir_names_opt, hdr, req_h};
use crate::{Step, fixture, png};

fn failed_codes(r: &LabelReviewResult) -> Vec<(&str, &str)> {
    r.failed.iter().map(|x| (x.id.as_str(), x.code.as_str())).collect()
}

#[tokio::test]
async fn conditional_job_edits_compare_only_supplied_fields_and_commit_together() {
    let t = TestDir::new("label-job-expect");
    let f = fixture(&t.join("home"), vec![]);
    let system: Value = f.app.get("/api/system").await;
    assert!(system["features"].as_array().unwrap().contains(&json!("label_job_expect")));
    let opened = f.job_with_images(0).await;
    let uri = format!("/api/label/jobs/{}", opened.id);
    // An older, unconditional client appends a class before the other client's event arrives.
    let appended: LabelJob = f.app.put(&uri, json!({"classes": ["car", "person", "bus"]})).await;
    f.app
        .err_put(
            &uri,
            json!({
                "name": "do not save", "classes": ["van", "person"],
                "expect": {"name": opened.name, "classes": opened.classes}
            }),
            409,
            "label_job_changed",
        )
        .await;
    let after = f.job(&opened.id).await;
    assert_eq!((&after.name, &after.classes), (&opened.name, &appended.classes));

    // The same snapshot can still update instructions without overwriting the new classes.
    let revised: LabelJob = f.app.put(&uri, json!({
        "instructions": "Only parked cars.\nSkip reflections.", "expect": {"instructions": opened.instructions}
    })).await;
    assert_eq!(revised.classes, appended.classes);
    assert_eq!(revised.instructions, "Only parked cars.\nSkip reflections.");
    f.app
        .err_put(
            &uri,
            json!({"instructions": "", "expect": {"instructions": opened.instructions}}),
            409,
            "label_job_changed",
        )
        .await;
    f.app.err_put(&uri, json!({"name": "other", "expect": {"name": "old"}}), 409, "label_job_changed").await;
    f.app.err_put(&uri, json!({"name": "other", "expect": {"nam": opened.name}}), 422, "invalid_body").await;
    let renamed: LabelJob = f.app.put(&uri, json!({"name": "road", "expect": {"name": opened.name}})).await;
    assert_eq!(renamed.name, "road");
    assert_eq!(renamed.instructions, revised.instructions);
    assert_eq!(renamed.classes, appended.classes);
}

#[tokio::test]
async fn fragmented_images_keep_upload_order_bytes_and_named_metadata() {
    let t = TestDir::new("label-fragmented");
    let f = fixture(&t.join("home"), vec![]);
    let job = f.job_with_images(0).await;
    let uri = format!("/api/label/jobs/{}/images", job.id);
    let files = [("b.png", png(1, 64, 48)), ("a.png", png(2, 48, 64))];
    let request = |meta: &str| crate::image_upload(&uri, &files, "image/png", &[("meta", meta)]);
    let bad = crate::common::fragmented(request(r#"[{"file":"missing.png"}]"#)).await;
    f.app.err(bad, 400, "invalid_body").await;
    let req = crate::common::fragmented(request(r#"[{"file":"a.png","boxes":[]}]"#)).await;
    let result: LabelImagesAdded = f.app.ok(req).await;
    assert_eq!(result.added.len(), 2);
    assert_eq!(result.added[0].status, LabelImageStatus::Pending);
    assert_eq!(result.added[1].status, LabelImageStatus::Labeled);
    for (image, (name, original)) in result.added.iter().zip(files) {
        assert_eq!(image.file, name);
        assert_eq!(f.app.bytes(&format!("{uri}/{}", image.id)).await.1, original);
    }
}

#[tokio::test]
async fn upload_label_review_and_make_a_dataset() {
    let t = TestDir::new("label-flow");
    let home = t.join("home");
    let f = fixture(&home, vec![]);

    let system: Value = f.app.get("/api/system").await;
    assert!(system["features"].as_array().unwrap().contains(&json!("agent_labeling")), "{system}");
    let agents: LabelAgentList = f.app.get("/api/label/agents").await;
    let a = &agents.agents;
    assert!(a.len() == 2 && a[0].available && a[0].version.is_some() && a[0].hint.is_none());
    assert!(!a[1].available && a[1].hint.is_some());

    let (long, nope) = ("y".repeat(4001), t.join("nope"));
    f.app
        .err_posts(
            "/api/label/jobs",
            &[
                (json!({ "name": " ", "classes": ["car"] }), 400, "invalid_body", "name"),
                (json!({ "name": "a\nb", "classes": ["car"] }), 400, "invalid_body", "name"),
                (json!({ "name": "x", "classes": [] }), 400, "invalid_body", "classes"),
                (json!({ "name": "x", "classes": ["car", "CAR"] }), 400, "invalid_body", "class"),
                (json!({ "name": "x", "classes": ["a,b"] }), 400, "invalid_body", "class"),
                (
                    json!({ "name": "x", "classes": ["car"], "instructions": long }),
                    400,
                    "invalid_body",
                    "instructions",
                ),
                (json!({ "name": "x", "classes": ["car"], "path": nope }), 404, "path_not_found", ""),
            ],
        )
        .await;
    assert!(f.app.get::<LabelJobList>("/api/label/jobs").await.jobs.is_empty());

    let job = f.job_with_images(0).await;
    assert!(job.id.starts_with("lb_"));
    assert_eq!(
        (job.status, job.counts, job.run.clone()),
        (LabelJobStatus::Idle, LabelCounts::default(), None)
    );
    let uri = format!("/api/label/jobs/{}", job.id);

    let mut files: Vec<(String, Vec<u8>)> =
        (0..5).map(|n| (format!("shot {n}.png"), png(n, 200, 100))).collect();
    files.extend([
        ("copy.png".into(), png(0, 200, 100)),
        ("notes.txt".into(), b"hello".to_vec()),
        ("broken.jpg".into(), b"not a jpeg".to_vec()),
    ]);
    let added = f.upload_images(&job.id, &files).await;
    assert_eq!(added.added.len(), 5);
    let a0 = &added.added[0];
    assert_eq!(
        (a0.file.as_str(), a0.width, a0.height, a0.status),
        ("shot_0.png", 200, 100, LabelImageStatus::Pending)
    );
    let skipped: Vec<_> = added.skipped.iter().map(|s| (s.file.as_str(), s.reason.as_str())).collect();
    assert_eq!(
        skipped,
        [
            ("notes.txt", "not a JPEG, PNG, BMP or WebP file"),
            ("broken.jpg", "not a readable image"),
            ("copy.png", "the job already has this image (shot_0.png)"),
        ]
    );
    assert_eq!(added.job.counts, LabelCounts { images: 5, pending: 5, ..Default::default() });
    assert_eq!(dir_names(&home.join("label").join(&job.id).join("images")).len(), 5);
    let again = f.upload_images(&job.id, &[("shot 0.png", png(9, 64, 64))]).await;
    assert_eq!(again.added[0].file, "shot_0-2.png");
    let no_parts = req_h(
        "POST",
        &format!("{uri}/images"),
        &[(header::CONTENT_TYPE, "multipart/form-data; boundary=X")],
        "--X--\r\n",
    );
    f.app.err(no_parts, 400, "invalid_body").await;

    let first_uri = format!("{uri}/images/{}", a0.id);
    let (h, bytes) = f.app.bytes(&first_uri).await;
    let etag = hdr(&h, header::ETAG).to_string();
    assert!(
        etag.starts_with('"') && etag.ends_with('"') && !etag.starts_with("W/") && bytes == png(0, 200, 100)
    );
    f.app.check_304(&first_uri, &etag, false).await;
    let thumb = folo_data::decode(&f.app.bytes(&format!("{first_uri}?thumb=64")).await.1).unwrap();
    assert_eq!((thumb.width, thumb.height), (64, 32));
    f.app.err_get(&format!("{uri}/images/999"), 404, "image_not_found").await;

    let started =
        f.start(&job.id, json!({ "agent": "claude", "effort": "high", "note": "Tight boxes." })).await;
    let run = started.run.unwrap();
    assert_eq!(
        (started.status, run.agent, run.model.as_deref(), run.total),
        (LabelJobStatus::Running, LabelAgentId::Claude, Some("small"), 6)
    );
    let done = f.idle(&job.id).await;
    let run = done.run.clone().unwrap();
    assert_eq!((run.outcome, run.done, run.failed, run.error), (Some(LabelOutcome::Completed), 6, 0, None));
    assert!(run.finished.is_some());
    assert_eq!(done.counts, LabelCounts { images: 6, pending: 0, labeled: 6, failed: 0, boxes: 6 });
    let usage = LabelUsage {
        calls: 3,
        input_tokens: 3000,
        cached_input_tokens: 1200,
        output_tokens: 150,
        cost_usd: Some(0.03),
    };
    assert!(run.usage.calls == 3 && (run.usage.cost_usd.unwrap() - 0.03).abs() < 1e-9);
    assert_eq!(LabelUsage { cost_usd: usage.cost_usd, ..done.usage }, usage);

    let asked = f.agent.asked.lock().unwrap().clone();
    assert_eq!(asked.len(), 3);
    for a in &asked {
        assert_eq!((a.images, a.model.as_deref(), a.effort), (2, Some("small"), LabelEffort::High));
        assert!(a.prompt.starts_with("Classes: car, person\nInstructions: Only parked cars.\n"));
        assert!(a.prompt.contains("For this request: Tight boxes."));
    }

    let page = f.images(&job.id, "?status=labeled").await;
    assert_eq!((page.total, page.images.len(), page.images[0].source), (6, 6, Some(LabelSource::Agent)));
    assert_eq!(page.images[0].boxes, [BBox { class: 0, x1: 50.0, y1: 10.0, x2: 150.0, y2: 60.0 }]);
    assert_eq!(page.images[5].boxes, [BBox { class: 0, x1: 50.0, y1: 10.0, x2: 64.0, y2: 60.0 }]);
    assert_eq!(f.images(&job.id, "?status=pending").await.total, 0);
    // Every image is labeled, so pages with and without the filter are the same.
    for (paging, first, len) in [("offset=0&limit=4", 0, 4), ("offset=4&limit=5", 4, 2), ("offset=9", 6, 0)] {
        let all = f.images(&job.id, &format!("?{paging}")).await;
        assert_eq!((all.total, &all.images[..]), (6, &page.images[first..first + len]), "{paging}");
        assert_eq!(all, f.images(&job.id, &format!("?status=labeled&{paging}")).await, "{paging}");
    }
    f.app.err_get(&format!("{uri}/images?status=done"), 400, "invalid_query").await;
    let e = f.app.err_post(&format!("{uri}/start"), json!({ "agent": "claude" }), 400, "invalid_body").await;
    assert!(e.message.contains("every image is labeled") && e.hint.unwrap().contains("scope"));

    let second = &page.images[1].id;
    let edited = f
        .put_img(
            &job.id,
            second,
            json!({ "boxes": [{ "class": 1, "x1": 150, "y1": 20, "x2": 260, "y2": 80 }] }),
        )
        .await;
    assert_eq!(edited.source, Some(LabelSource::Manual));
    assert_eq!(edited.boxes, [BBox { class: 1, x1: 150.0, y1: 20.0, x2: 200.0, y2: 80.0 }]);
    f.app
        .err_put(
            &format!("{uri}/images/{second}"),
            json!({ "boxes": [{ "class": 2, "x1": 1, "y1": 1, "x2": 9, "y2": 9 }] }),
            400,
            "invalid_body",
        )
        .await;
    let empty = f.put_img(&job.id, &page.images[2].id, json!({ "boxes": [] })).await;
    assert_eq!((empty.status, empty.boxes.len()), (LabelImageStatus::Labeled, 0));
    let last = &page.images[5];
    f.app.del(&format!("{uri}/images/{}", last.id)).await;
    assert!(!home.join("label").join(&job.id).join("images").join(&last.file).exists());
    f.app.err_del(&format!("{uri}/images/{}", last.id), 404, "image_not_found").await;

    f.app.err_put(&uri, json!({ "classes": ["car"] }), 400, "invalid_body").await;
    f.app.err_put(&uri, json!({ "classes": ["Person", "car"] }), 400, "invalid_body").await;
    let renamed: LabelJob =
        f.app.put(&uri, json!({ "name": "Street 2", "classes": ["car", "pedestrian", "bus"] })).await;
    assert_eq!(
        (renamed.name.as_str(), renamed.classes.len(), renamed.instructions.as_str()),
        ("Street 2", 3, "Only parked cars.")
    );

    f.app.err_post(&format!("{uri}/dataset"), json!({ "val_fraction": 0.9 }), 400, "invalid_body").await;
    let ds: Dataset = f.app.created(&format!("{uri}/dataset"), json!({})).await;
    assert_eq!(
        (ds.name.as_str(), ds.format, ds.splits),
        ("Street 2", DatasetFormat::Yolo, Splits { train: 4, val: 1, test: 0 })
    );
    assert!(
        ds.classes == ["car", "pedestrian", "bus"] && Path::new(&ds.path) == home.join("datasets/street-2")
    );
    let stats = ds.stats.unwrap();
    assert_eq!((stats.boxes, stats.empty_images, stats.class_counts), (4, 1, vec![3, 1, 0]));
    let in_ds = f.app.ds_imgs(&ds.id, "").await;
    assert_eq!(in_ds.total, 5);
    let b = in_ds.images.iter().find(|i| i.file.ends_with("shot_1.png")).unwrap().boxes[0];
    assert!(
        b.class == 1
            && (b.x1 - 150.0).abs() < 0.01
            && (b.x2 - 200.0).abs() < 0.01
            && (b.y2 - 80.0).abs() < 0.01
    );
    let after = f.job(&job.id).await;
    assert_eq!(after.dataset_id.as_deref(), Some(ds.id.as_str()));
    let ds2: Dataset =
        f.app.created(&format!("{uri}/dataset"), json!({ "name": "Street 2", "seed": 3 })).await;
    assert_eq!(Path::new(&ds2.path), home.join("datasets/street-2-2"));

    let logs = f.logs(&job.id).await;
    let text: Vec<&str> = logs.lines.iter().map(|l| l.message.as_str()).collect();
    assert!(text[0].starts_with("Claude Code (small, high effort) starts on 6 images: 3 calls of up to 2"));
    assert!(text.iter().any(|m| m.starts_with("call 1: 2 images labeled, 2 boxes · 1000 tokens in, 50 out")));
    assert!(
        text.iter().any(|m| m.starts_with("Claude Code is done: 6 of 6 images labeled, 0 failed · 3 calls"))
    );
    assert!(text.last().unwrap().starts_with("dataset 'Street 2' made: 4 train and 1 val images"));
    drop(f);

    let f = fixture(&home, vec![]);
    let jobs: LabelJobList = f.app.get("/api/label/jobs").await;
    assert_eq!(jobs.jobs.len(), 1);
    let kept = &jobs.jobs[0];
    assert_eq!((kept.name.as_str(), &kept.classes, kept.counts), ("Street 2", &after.classes, after.counts));
    assert_eq!(kept.dataset_id.as_deref(), Some(ds2.id.as_str()));
    assert_eq!((kept.run.as_ref().unwrap().outcome, kept.usage.calls), (Some(LabelOutcome::Completed), 3));
    assert_eq!(f.images(&job.id, "").await.total, 5);
    assert_eq!(f.app.get::<RunLogs>(&format!("{uri}/logs?limit=2")).await.lines.len(), 2);

    f.app.del(&uri).await;
    assert!(!home.join("label").join(&job.id).exists() && !home.join("cache/thumbs").join(&job.id).exists());
    f.app.err_get(&uri, 404, "label_job_not_found").await;
    assert!(Path::new(&ds.path).join("data.yaml").is_file());
}

#[tokio::test]
async fn folder_images_are_read_in_place() {
    let t = TestDir::new("label-folder");
    let photos = t.join("photos");
    std::fs::create_dir_all(photos.join("day 2")).unwrap();
    for (rel, data) in [
        ("b.png", png(1, 80, 60)),
        ("a.png", png(2, 80, 60)),
        ("day 2/a.png", png(3, 80, 60)),
        ("day 2/readme.md", b"not an image".to_vec()),
        ("cut.jpg", b"\xff\xd8 truncated".to_vec()),
    ] {
        std::fs::write(photos.join(rel), data).unwrap();
    }
    let f = fixture(&t.join("home"), vec![]);

    let job: LabelJob =
        f.app.post("/api/label/jobs", json!({ "name": "photos", "classes": ["cat"], "path": photos })).await;
    assert_eq!(job.counts.images, 3);
    let page = f.images(&job.id, "").await;
    let files: Vec<&str> = page.images.iter().map(|i| i.file.as_str()).collect();
    assert_eq!(files, ["a.png", "b.png", "a-2.png"]);
    assert!(!t.join("home/label").join(&job.id).join("images").exists());
    assert_eq!(
        f.app.bytes(&format!("/api/label/jobs/{}/images/{}", job.id, page.images[2].id)).await.1,
        png(3, 80, 60)
    );

    std::fs::write(photos.join("c.png"), png(4, 80, 60)).unwrap();
    let uri = format!("/api/label/jobs/{}/images", job.id);
    let again: LabelImagesAdded = f.app.post(&uri, json!({ "path": photos })).await;
    assert_eq!(again.added.iter().map(|i| i.file.as_str()).collect::<Vec<_>>(), ["c.png"]);
    assert_eq!(again.skipped.iter().filter(|s| s.reason == "the job already has this file").count(), 3);
    assert_eq!(again.skipped.iter().filter(|s| s.reason == "not a readable image").count(), 1);
    f.app.err_post(&uri, json!({ "path": t.join("nope") }), 404, "path_not_found").await;

    let quoted = format!(" \"{}\" ", photos.to_string_lossy());
    let again: LabelImagesAdded = f.app.post(&uri, json!({ "path": quoted })).await;
    assert!(again.added.is_empty());
    assert_eq!(again.skipped.iter().filter(|s| s.reason == "the job already has this file").count(), 4);

    std::fs::create_dir_all(t.join("notes/sub")).unwrap();
    std::fs::write(t.join("notes/a.md"), "x").unwrap();
    std::fs::write(t.join("notes/sub/b.TIF"), "x").unwrap();
    let none: LabelImagesAdded = f.app.post(&uri, json!({ "path": t.join("notes") })).await;
    let want = "no JPEG, PNG, BMP or WebP images in this folder or its subfolders (it has .md, .tif files)";
    assert!(none.added.is_empty() && none.skipped.len() == 1 && none.skipped[0].reason == want);
    let file: LabelImagesAdded = f.app.post(&uri, json!({ "path": t.join("notes/a.md") })).await;
    assert_eq!(
        (file.skipped[0].file.as_str(), file.skipped[0].reason.as_str()),
        ("a.md", "not a JPEG, PNG, BMP or WebP file")
    );
    let e = f.app.err_post(&uri, json!({ "path": "\"photos\"" }), 400, "invalid_body").await;
    assert_eq!(e.message, "path must be a full path: photos is relative");

    f.claude(&job.id).await;
    let (gone, away) = (photos.join("day 2/a.png"), t.join("a.png"));
    std::fs::rename(&gone, &away).unwrap();
    let dataset = format!("/api/label/jobs/{}/dataset", job.id);
    let e = f.app.err_post(&dataset, json!({}), 404, "image_not_found").await;
    let named = e.message.strip_prefix("1 labeled image is no longer on disk, such as ").unwrap();
    assert!(
        Path::new(named).ends_with(Path::new("photos/day 2/a.png"))
            && dir_names_opt(&t.join("home/datasets")).is_empty()
    );
    std::fs::rename(&away, &gone).unwrap();
    let ds: Dataset = f.app.created(&dataset, json!({ "val_fraction": 0 })).await;
    assert_eq!(ds.splits, Splits { train: 4, val: 0, test: 0 });
    assert!(
        Path::new(&ds.path).join("images/train/a-2.png").is_file()
            && Path::new(&ds.path).join("labels/train/a-2.txt").is_file()
    );
    f.app.del(&format!("/api/label/jobs/{}/images/{}", job.id, page.images[0].id)).await;
    f.app.del(&format!("/api/label/jobs/{}", job.id)).await;
    assert!(photos.join("a.png").is_file() && gone.is_file());
}

#[tokio::test]
async fn export_rejects_changed_and_corrupt_source_images() {
    let t = TestDir::new("label-export-integrity");
    let photos = t.join("photos");
    std::fs::create_dir_all(&photos).unwrap();
    let img_path = photos.join("shape.jpg");
    let enc = |w, h, rgb| {
        folo_data::encode(&folo_data::Image::new(w, h, rgb), folo_data::ImageFormat::Jpeg(90)).unwrap()
    };
    let orig = enc(64, 64, [20, 120, 200]);
    std::fs::write(&img_path, &orig).unwrap();

    let f = fixture(&t.join("home"), vec![]);
    let job: LabelJob =
        f.app.post("/api/label/jobs", json!({ "name": "shapes", "classes": ["box"], "path": photos })).await;
    let img_id = f.images(&job.id, "").await.images[0].id.clone();
    f.put_img(
        &job.id,
        &img_id,
        json!({ "boxes": [{ "class": 0, "x1": 8.0, "y1": 8.0, "x2": 24.0, "y2": 24.0 }] }),
    )
    .await;
    let export_uri = format!("/api/label/jobs/{}/dataset", job.id);

    let other = enc(64, 64, [220, 30, 10]);
    assert_ne!(other, orig);
    let truncated = orig[..orig.len() - 2].to_vec();
    assert!(folo_data::jpeg_truncated(&truncated));
    for (bytes, st, code, needle) in [
        (enc(128, 128, [20, 120, 200]), 400, "invalid_dataset", "128x128"),
        (other.clone(), 400, "invalid_dataset", "changed on disk"),
        (b"not a jpeg at all".to_vec(), 422, "image_decode_failed", ""),
        (truncated, 422, "image_decode_failed", "truncated"),
    ] {
        std::fs::write(&img_path, &bytes).unwrap();
        let e = f.app.err_post(&export_uri, json!({}), st, code).await;
        assert!(e.message.contains(needle), "{needle}: {}", e.message);
        assert!(f.app.ds_list().await.is_empty() && f.job(&job.id).await.dataset_id.is_none());
        assert!(dir_names_opt(&t.join("home/datasets")).is_empty());
    }

    std::fs::write(&img_path, &orig).unwrap();
    let ds: Dataset = f.app.created(&export_uri, json!({})).await;
    assert_eq!(ds.splits, Splits { train: 1, val: 0, test: 0 });
    assert_eq!(f.job(&job.id).await.dataset_id.as_deref(), Some(ds.id.as_str()));

    let job2: LabelJob = f
        .app
        .post("/api/label/jobs", json!({ "name": "shapes-agent", "classes": ["box"], "path": photos }))
        .await;
    std::fs::write(&img_path, &other).unwrap();
    let finished = f.claude(&job2.id).await;
    assert_eq!((finished.counts.labeled, finished.counts.failed), (0, 1));
    assert!(
        f.images(&job2.id, "").await.images[0]
            .error
            .as_deref()
            .is_some_and(|m| m.contains("changed on disk"))
    );
}

#[tokio::test]
async fn review_filters_and_revisions() {
    let t = TestDir::new("label-review-revisions");
    let f = fixture(&t.join("home"), vec![]);
    let system: Value = f.app.get("/api/system").await;
    let feats = system["features"].as_array().unwrap();
    assert!(
        feats.contains(&json!(FEATURE_LABEL_IMAGE_FILTERS))
            && feats.contains(&json!(FEATURE_LABEL_REVISIONS))
    );
    assert_eq!(f.app.get::<Value>("/api/health").await["features"], system["features"]);

    let job = f.job_with_images(3).await;
    let uri = format!("/api/label/jobs/{}", job.id);
    let page = f.images(&job.id, "").await;
    let ids: Vec<String> = page.images.iter().map(|i| i.id.clone()).collect();
    let img_uri = |id: &str| format!("{uri}/images/{id}");

    assert!(
        f.app
            .err_put(&img_uri(&ids[0]), json!({ "reviewed": true }), 400, "invalid_body")
            .await
            .message
            .contains("save its boxes")
    );
    f.app.err_put(&img_uri(&ids[0]), json!({}), 400, "invalid_body").await;

    let r1 = f.start(&job.id, json!({ "agent": "claude" })).await.run.unwrap().id;
    f.idle(&job.id).await;
    let first = f.images(&job.id, "").await;
    assert!(first.images.iter().all(|i| i.status == LabelImageStatus::Labeled && !i.reviewed));
    let r2 = f.start(&job.id, json!({ "agent": "claude", "scope": "all" })).await.run.unwrap().id;
    f.idle(&job.id).await;
    assert!(r1.starts_with("lr_") && r2.starts_with("lr_") && r1 != r2);

    let labeled = f.images(&job.id, "").await;
    assert!(labeled.images.iter().all(|i| i.status == LabelImageStatus::Labeled && !i.reviewed));
    let right = f.put_img(&job.id, &ids[0], json!({ "reviewed": true })).await;
    assert_eq!(
        (right.reviewed, right.source, &right.boxes),
        (true, Some(LabelSource::Agent), &labeled.images[0].boxes)
    );
    assert!(f.put_img(&job.id, &ids[1], json!({ "boxes": [] })).await.reviewed);
    let undone = f.put_img(&job.id, &ids[1], json!({ "reviewed": false })).await;
    assert_eq!((undone.reviewed, undone.source), (false, Some(LabelSource::Manual)));

    let rev = f.images(&job.id, "?reviewed=true").await;
    assert_eq!((rev.total, rev.images[0].id.as_str()), (1, ids[0].as_str()));
    let todo = f.images(&job.id, "?status=labeled&reviewed=false&limit=1").await;
    assert_eq!((todo.total, todo.images.len(), todo.images[0].id.as_str()), (2, 1, ids[1].as_str()));
    let picked = f.images(&job.id, &format!("?ids={},{},nope", ids[2], ids[0])).await;
    let got: Vec<&str> = picked.images.iter().map(|i| i.id.as_str()).collect();
    assert_eq!((picked.total, got), (2, vec![ids[0].as_str(), ids[2].as_str()]));
    assert_eq!(f.images(&job.id, "?ids=nope&reviewed=true").await.total, 0);
    f.app.err_get(&format!("{uri}/images?reviewed=maybe"), 400, "invalid_query").await;

    f.run_idle(&job.id, json!({ "agent": "claude", "image_ids": [&ids[0]] })).await;
    let all = f.images(&job.id, "").await;
    assert_eq!((all.images[0].source, all.images[0].reviewed), (Some(LabelSource::Agent), false));
    let rev = label_box_revision(&all.images[0].boxes);
    assert!(rev.starts_with(&format!("{}-", all.images[0].boxes.len())));

    f.app
        .err_put(
            &img_uri(&ids[0]),
            json!({ "boxes": [], "expect": "0-00000000" }),
            409,
            "label_boxes_changed",
        )
        .await;
    assert_eq!(f.images(&job.id, "").await.images[0].boxes, all.images[0].boxes);
    let saved = f.put_img(&job.id, &ids[0], json!({ "boxes": [], "expect": rev })).await;
    assert!(saved.boxes.is_empty() && saved.reviewed && label_box_revision(&saved.boxes) == "0-811c9dc5");

    let mut body = json!({ "image_ids": [&ids[1], &ids[2], "nope", &ids[1]] });
    body["expect"][&ids[2]] = json!("9-0");
    let r = f.review(&job.id, body).await;
    assert_eq!((r.updated, r.failed_total, r.to_review), (1, 2, 1));
    assert_eq!(failed_codes(&r), [(ids[2].as_str(), "label_boxes_changed"), ("nope", "image_not_found")]);
    let r = f.review(&job.id, json!({ "image_ids": [&ids[1]], "reviewed": false })).await;
    assert_eq!((r.updated, r.to_review, r.failed.len()), (1, 2, 0));
    let rev_page = f.images(&job.id, "?reviewed=true").await;
    assert_eq!((rev_page.total, rev_page.images[0].id.as_str()), (1, ids[0].as_str()));
    let many: Vec<String> = (0..1001).map(|i| i.to_string()).collect();
    f.app.err_post(&format!("{uri}/review"), json!({ "image_ids": many }), 400, "invalid_body").await;
    let mut stray = json!({ "image_ids": [&ids[1]] });
    stray["expect"][&ids[2]] = json!(label_box_revision(&all.images[2].boxes));
    f.app.err_post(&format!("{uri}/review"), stray, 400, "invalid_body").await;
    assert_eq!(f.images(&job.id, "?reviewed=true").await.total, 1);
}

#[tokio::test]
async fn review_false_refuses_unlabeled_images_and_keeps_active_run_waiting() {
    let t = TestDir::new("label-review-unlabeled");
    let gate = Arc::new(AtomicBool::new(false));
    let f = fixture(&t.join("home"), vec![Step::Until(gate.clone())]);
    let job = f.job_with_images(2).await;
    let uri = format!("/api/label/jobs/{}", job.id);

    f.app.err_put(&format!("{uri}/images/1"), json!({ "reviewed": false }), 400, "invalid_body").await;
    let r = f.review(&job.id, json!({ "image_ids": ["1", "2"], "reviewed": false })).await;
    assert!(r.updated == 0 && r.failed_total == 2 && r.failed.iter().all(|x| x.code == "invalid_body"));

    f.start(&job.id, json!({ "agent": "claude", "batch": 1, "parallel": 1 })).await;
    f.agent.wait_calls(1).await;
    let live: Vec<_> = f.images(&job.id, "").await.images.into_iter().map(|i| i.status).collect();
    assert_eq!(live, [LabelImageStatus::Labeling, LabelImageStatus::Pending]);

    for reviewed in [false, true] {
        f.app
            .err_put(&format!("{uri}/images/1"), json!({ "reviewed": reviewed }), 409, "label_job_active")
            .await;
        let r = f.review(&job.id, json!({ "image_ids": ["1", "2"], "reviewed": reviewed })).await;
        assert_eq!((r.updated, r.failed_total), (0, 2), "reviewed={reviewed}");
        assert_eq!(failed_codes(&r), [("1", "label_job_active"), ("2", "invalid_body")]);
    }
    f.app.err_put(&format!("{uri}/images/2"), json!({ "reviewed": false }), 400, "invalid_body").await;
    assert_eq!(f.job(&job.id).await.run.unwrap().total, 2);

    gate.store(true, Ordering::SeqCst);
    let done = f.idle(&job.id).await;
    let run = done.run.unwrap();
    assert_eq!((run.total, run.done, run.failed, done.counts.labeled, done.counts.pending), (2, 2, 0, 2, 0));

    assert!(f.put_img(&job.id, "1", json!({ "reviewed": true })).await.reviewed);
    assert!(!f.put_img(&job.id, "1", json!({ "reviewed": false })).await.reviewed);
    for (reviewed, to_review) in [(true, 0), (false, 2)] {
        let r = f.review(&job.id, json!({ "image_ids": ["1", "2"], "reviewed": reviewed })).await;
        assert_eq!((r.updated, r.failed_total, r.to_review), (2, 0, to_review));
    }
}
