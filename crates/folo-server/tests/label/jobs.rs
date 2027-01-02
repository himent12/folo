//! Jobs: upload, label, review and make a dataset; folder images read in place; image filters and revisions.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use axum::http::header;
use folo_server::api::*;
use folo_test_support::TestDir;
use serde_json::json;

use crate::common::{hdr, req_h, write_files};
use crate::{Step, fixture, png};

crate::test_fns! {
    fn failed_codes(r: &LabelReviewResult) -> Vec<(&str, &str)> => r.failed.iter().map(|x| (x.id.as_str(), x.code.as_str())).collect();
}

#[tokio::test]
async fn upload_label_conditional_edits_fragmented_and_dataset_flow() {
    let t = TestDir::new("label-flow");
    let home = t.join("home");
    let f = fixture(&home, vec![]);

    assert!(f.app.has_feature("agent_labeling").await && f.app.has_feature("label_job_expect").await);
    let agents: LabelAgentList = f.app.get("/api/label/agents").await;
    assert!(agents.agents.len() == 2 && agents.agents[0].available && !agents.agents[1].available);

    f.app
        .err_posts(
            "/api/label/jobs",
            &[
                (json!({ "name": "x", "classes": ["car", "CAR"] }), 400, "invalid_body", "class"),
                (
                    json!({ "name": "x", "classes": ["car"], "path": t.join("nope") }),
                    404,
                    "path_not_found",
                    "",
                ),
            ],
        )
        .await;

    // Conditional job edits (`expect`) compare only supplied fields and commit atomically.
    let job = f.job_with_images(0).await;
    let uri = format!("/api/label/jobs/{}", job.id);
    let appended = f.put_job(&job.id, json!({ "classes": ["car", "person", "bus"] })).await;
    f.app.err_put(&uri, json!({ "name": "no", "classes": ["van", "person"], "expect": { "name": job.name, "classes": job.classes } }), 409, "label_job_changed").await;
    assert_eq!(f.job(&job.id).await.name, job.name);
    let revised = f.put_job(&job.id, json!({ "instructions": "Only parked cars.\nSkip reflections.", "expect": { "instructions": job.instructions } })).await;
    assert_eq!(
        (&revised.classes, revised.instructions.as_str()),
        (&appended.classes, "Only parked cars.\nSkip reflections.")
    );
    f.app
        .err_puts(
            &uri,
            &[
                (
                    json!({ "instructions": "", "expect": { "instructions": job.instructions } }),
                    409,
                    "label_job_changed",
                    "",
                ),
                (json!({ "name": "x", "expect": { "nam": job.name } }), 422, "invalid_body", ""),
            ],
        )
        .await;

    // Fragmented multipart upload preserves order, bytes, and named metadata.
    let frag_files = [("b.png", png(1, 64, 48)), ("a.png", png(2, 48, 64))];
    let frag_req = |meta: &str| {
        crate::image_upload(&format!("{uri}/images"), &frag_files, "image/png", &[("meta", meta)])
    };
    f.app
        .err(crate::common::fragmented(frag_req(r#"[{"file":"missing.png"}]"#)).await, 400, "invalid_body")
        .await;
    let frag_res: LabelImagesAdded =
        f.app.ok(crate::common::fragmented(frag_req(r#"[{"file":"a.png","boxes":[]}]"#)).await).await;
    assert_eq!(
        (frag_res.added.len(), frag_res.added[0].status, frag_res.added[1].status),
        (2, LabelImageStatus::Pending, LabelImageStatus::Labeled)
    );
    f.del_img(&job.id, &frag_res.added[0].id).await;
    f.del_img(&job.id, &frag_res.added[1].id).await;

    // Standard upload with dedup, invalid/corrupt skips, collision numbering, ETag/304, thumbnail.
    let mut files: Vec<(String, Vec<u8>)> =
        (0..5).map(|n| (format!("shot {n}.png"), png(n, 200, 100))).collect();
    files.extend([
        ("copy.png".into(), png(0, 200, 100)),
        ("notes.txt".into(), b"hi".to_vec()),
        ("broken.jpg".into(), b"bad".to_vec()),
    ]);
    let added = f.upload_images(&job.id, &files).await;
    assert_eq!((added.added.len(), added.skipped.len(), added.added[0].file.as_str()), (5, 3, "shot_0.png"));
    assert_eq!(
        f.upload_images(&job.id, &[("shot 0.png", png(9, 64, 64))]).await.added[0].file,
        "shot_0-2.png"
    );
    let no_parts = req_h(
        "POST",
        &format!("{uri}/images"),
        &[(header::CONTENT_TYPE, "multipart/form-data; boundary=X")],
        "--X--\r\n",
    );
    f.app.err(no_parts, 400, "invalid_body").await;

    let first_uri = format!("{uri}/images/{}", added.added[0].id);
    let (h, bytes) = f.app.bytes(&first_uri).await;
    assert_eq!(bytes, png(0, 200, 100));
    f.app.check_304(&first_uri, hdr(&h, header::ETAG), false).await;
    assert_eq!(folo_data::decode(&f.app.bytes(&format!("{first_uri}?thumb=64")).await.1).unwrap().width, 64);
    f.app.err_get(&format!("{uri}/images/999"), 404, "image_not_found").await;

    // Run agent, verify usage/prompts/paging, hand-edit & delete, export dataset, restart reload, delete job.
    let done =
        f.run_idle(&job.id, json!({ "agent": "claude", "effort": "high", "note": "Tight boxes." })).await;
    let run = done.run.unwrap();
    assert_eq!(
        (run.outcome, run.done, run.usage.calls, done.counts.labeled),
        (Some(LabelOutcome::Completed), 6, 3, 6)
    );
    assert!(f.agent.asked.lock().unwrap()[0].prompt.contains("For this request: Tight boxes."));

    let page = f.images(&job.id, "?status=labeled").await;
    assert_eq!((page.total, page.images[0].source), (6, Some(LabelSource::Agent)));
    assert_eq!(f.images(&job.id, "?offset=4&limit=5").await.images.len(), 2);
    f.app.err_get(&format!("{uri}/images?status=done"), 400, "invalid_query").await;
    f.app.err_post(&format!("{uri}/start"), json!({ "agent": "claude" }), 400, "invalid_body").await;

    let edited = f
        .put_img(
            &job.id,
            &page.images[1].id,
            json!({ "boxes": [{ "class": 1, "x1": 150, "y1": 20, "x2": 260, "y2": 80 }] }),
        )
        .await;
    assert_eq!((edited.source, edited.boxes[0].x2), (Some(LabelSource::Manual), 200.0));
    f.app
        .err_put(
            &format!("{uri}/images/{}", page.images[1].id),
            json!({ "boxes": [{ "class": 9, "x1": 1, "y1": 1, "x2": 9, "y2": 9 }] }),
            400,
            "invalid_body",
        )
        .await;
    f.put_img(&job.id, &page.images[2].id, json!({ "boxes": [] })).await;
    let last = &page.images[5];
    f.del_img(&job.id, &last.id).await;
    assert!(!home.join("label").join(&job.id).join("images").join(&last.file).exists());

    f.app.err_put(&uri, json!({ "classes": ["car"] }), 400, "invalid_body").await;
    f.put_job(&job.id, json!({ "name": "Street 2", "classes": ["car", "pedestrian", "bus"] })).await;
    f.app.err_post(&format!("{uri}/dataset"), json!({ "val_fraction": 0.9 }), 400, "invalid_body").await;
    let ds = f.mk_dataset(&job.id, json!({})).await;
    assert_eq!(
        (ds.name.as_str(), ds.splits, ds.stats.unwrap().empty_images),
        ("Street 2", Splits { train: 4, val: 1, test: 0 }, 1)
    );
    let ds2 = f.mk_dataset(&job.id, json!({ "name": "Street 2", "seed": 3 })).await;
    assert_eq!(Path::new(&ds2.path), home.join("datasets/street-2-2"));
    assert!(f.logs(&job.id).await.lines.last().unwrap().message.starts_with("dataset 'Street 2' made"));
    drop(f);

    let f = fixture(&home, vec![]);
    assert_eq!(
        (f.jobs().await.len(), f.job(&job.id).await.dataset_id.as_deref()),
        (1, Some(ds2.id.as_str()))
    );
    f.del_job(&job.id).await;
    assert!(!home.join("label").join(&job.id).exists() && Path::new(&ds.path).join("data.yaml").is_file());
    f.app.err_get(&uri, 404, "label_job_not_found").await;
}

#[tokio::test]
async fn folder_images_in_place_and_export_integrity() {
    let t = TestDir::new("label-folder-integrity");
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
    let job = f.new_job(json!({ "name": "photos", "classes": ["cat"], "path": photos })).await;
    assert_eq!(job.counts.images, 3);
    let page = f.images(&job.id, "").await;
    assert_eq!(
        page.images.iter().map(|i| i.file.as_str()).collect::<Vec<_>>(),
        ["a.png", "b.png", "a-2.png"]
    );
    assert!(!t.join("home/label").join(&job.id).join("images").exists());

    std::fs::write(photos.join("c.png"), png(4, 80, 60)).unwrap();
    let again = f.add_path(&job.id, json!({ "path": format!(" \"{}\" ", photos.to_string_lossy()) })).await;
    assert_eq!((again.added.len(), again.added[0].file.as_str()), (1, "c.png"));
    write_files(&t, &[("notes/a.md", "x")]);
    assert!(f.add_path(&job.id, json!({ "path": t.join("notes") })).await.added.is_empty());
    f.app
        .err_post(
            &format!("/api/label/jobs/{}/images", job.id),
            json!({ "path": "\"photos\"" }),
            400,
            "invalid_body",
        )
        .await;

    f.claude(&job.id).await;
    let (gone, away) = (photos.join("day 2/a.png"), t.join("a.png"));
    std::fs::rename(&gone, &away).unwrap();
    f.app.err_post(&format!("/api/label/jobs/{}/dataset", job.id), json!({}), 404, "image_not_found").await;
    std::fs::rename(&away, &gone).unwrap();
    let ds = f.mk_dataset(&job.id, json!({ "val_fraction": 0 })).await;
    assert_eq!(ds.splits, Splits { train: 4, val: 0, test: 0 });
    f.del_job(&job.id).await;
    assert!(photos.join("a.png").is_file() && gone.is_file());

    // Changed dimensions, changed bytes, corrupt or truncated JPEGs fail export & agent labeling cleanly.
    let p2 = t.join("photos2");
    std::fs::create_dir_all(&p2).unwrap();
    let img_path = p2.join("shape.jpg");
    let enc = |w, h, rgb| {
        folo_data::encode(&folo_data::Image::new(w, h, rgb), folo_data::ImageFormat::Jpeg(90)).unwrap()
    };
    let (orig, other) = (enc(64, 64, [20, 120, 200]), enc(64, 64, [220, 30, 10]));
    std::fs::write(&img_path, &orig).unwrap();
    let j2 = f.new_job(json!({ "name": "shapes", "classes": ["box"], "path": p2 })).await;
    let iid = f.images(&j2.id, "").await.images[0].id.clone();
    f.put_img(
        &j2.id,
        &iid,
        json!({ "boxes": [{ "class": 0, "x1": 8.0, "y1": 8.0, "x2": 24.0, "y2": 24.0 }] }),
    )
    .await;
    let exp_uri = format!("/api/label/jobs/{}/dataset", j2.id);
    for (bytes, st, code, needle) in [
        (other.clone(), 400, "invalid_dataset", "changed on disk"),
        (orig[..orig.len() - 2].to_vec(), 422, "image_decode_failed", "truncated"),
    ] {
        std::fs::write(&img_path, &bytes).unwrap();
        assert!(f.app.err_post(&exp_uri, json!({}), st, code).await.message.contains(needle));
    }
    std::fs::write(&img_path, &orig).unwrap();
    assert_eq!(f.mk_dataset(&j2.id, json!({})).await.splits.train, 1);

    let j3 = f.new_job(json!({ "name": "shapes-agent", "classes": ["box"], "path": p2 })).await;
    std::fs::write(&img_path, &other).unwrap();
    let fin = f.claude(&j3.id).await;
    assert_eq!((fin.counts.labeled, fin.counts.failed), (0, 1));
    assert!(f.images(&j3.id, "").await.images[0].error.as_deref().unwrap().contains("changed on disk"));
}

#[tokio::test]
async fn review_filters_revisions_and_active_guards() {
    let t = TestDir::new("label-review");
    let gate = Arc::new(AtomicBool::new(false));
    let f = fixture(&t.join("home"), vec![Step::Until(gate.clone())]);
    assert!(
        f.app.has_feature(FEATURE_LABEL_IMAGE_FILTERS).await
            && f.app.has_feature(FEATURE_LABEL_REVISIONS).await
    );

    // Unlabeled images refuse review=false/true; active labeling returns 409 label_job_active.
    let job = f.job_with_images(3).await;
    let uri = format!("/api/label/jobs/{}", job.id);
    let ids: Vec<String> = f.images(&job.id, "").await.images.into_iter().map(|i| i.id).collect();
    let img_uri = |id: &str| format!("{uri}/images/{id}");
    f.app.err_put(&img_uri(&ids[0]), json!({ "reviewed": true }), 400, "invalid_body").await;

    f.start(&job.id, json!({ "agent": "claude", "batch": 1, "parallel": 1 })).await;
    f.agent.wait_calls(1).await;
    f.app.err_put(&img_uri(&ids[0]), json!({ "reviewed": false }), 409, "label_job_active").await;
    let r = f.review(&job.id, json!({ "image_ids": [&ids[0], &ids[1]], "reviewed": true })).await;
    assert_eq!(failed_codes(&r), [(ids[0].as_str(), "label_job_active"), (ids[1].as_str(), "invalid_body")]);
    gate.store(true, Ordering::SeqCst);
    f.idle(&job.id).await;

    // Review filters, box revisions (`expect`), batch review partial failures, and bounds.
    let right = f.put_img(&job.id, &ids[0], json!({ "reviewed": true })).await;
    assert_eq!((right.reviewed, right.source), (true, Some(LabelSource::Agent)));
    assert!(f.put_img(&job.id, &ids[1], json!({ "boxes": [] })).await.reviewed);
    assert!(!f.put_img(&job.id, &ids[1], json!({ "reviewed": false })).await.reviewed);
    assert_eq!(f.images(&job.id, "?reviewed=true").await.total, 1);
    assert_eq!(f.images(&job.id, "?status=labeled&reviewed=false&limit=1").await.total, 2);
    assert_eq!(f.images(&job.id, &format!("?ids={},{},nope", ids[2], ids[0])).await.total, 2);
    f.app.err_get(&format!("{uri}/images?reviewed=maybe"), 400, "invalid_query").await;

    let all = f.images(&job.id, "").await.images;
    let rev = label_box_revision(&all[0].boxes);
    f.app
        .err_put(
            &img_uri(&ids[0]),
            json!({ "boxes": [], "expect": "0-00000000" }),
            409,
            "label_boxes_changed",
        )
        .await;
    assert!(f.put_img(&job.id, &ids[0], json!({ "boxes": [], "expect": rev })).await.boxes.is_empty());

    let mut body = json!({ "image_ids": [&ids[1], &ids[2], "nope", &ids[1]] });
    body["expect"][&ids[2]] = json!("9-0");
    let rb = f.review(&job.id, body).await;
    assert_eq!((rb.updated, rb.failed_total), (1, 2));
    assert_eq!(failed_codes(&rb), [(ids[2].as_str(), "label_boxes_changed"), ("nope", "image_not_found")]);
    let mut stray = json!({ "image_ids": [&ids[1]] });
    stray["expect"][&ids[2]] = json!(label_box_revision(&all[2].boxes));
    f.app.err_post(&format!("{uri}/review"), stray, 400, "invalid_body").await;
}
