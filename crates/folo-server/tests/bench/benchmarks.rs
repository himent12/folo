//! Benchmarks (dataset split and labeling job sources, images, variants, plans, seeds, leaderboard, events)
//! and model entries running on the queue and agreeing with validation.

use axum::http::header;
use folo_server::api::*;
use folo_test_support::TestDir;
use serde_json::{Value, json};

use crate::{
    Fixture, TIMEOUT, axis, b_uri, dir_names_opt, ds_src, e_uri, external, hdr, model_req, multipart,
    open_entry, small_plan, truth_predictions,
};

#[tokio::test(flavor = "multi_thread")]
async fn benchmarks_from_a_dataset_split_plans_seeds_images_and_leaderboard() {
    let t = TestDir::new("bench-create");
    let f = Fixture::new(&t.join("home"));
    let c = &f.c;

    assert!(c.has_feature("vision_bench").await);
    let cat: BenchCatalog = c.get("/api/bench/catalog").await;
    assert_eq!((cat.conditions.len(), cat.severities, cat.axes.len()), (12, 5, 5));

    let ds = f.ds("shapes", 20).await;
    let src = ds_src(&ds.id, None);
    c.err_posts(
        "/api/bench/benchmarks",
        &[
            (json!({ "name": " ", "source": src }), 400, "invalid_body", ""),
            (json!({ "name": "b", "source": ds_src("ds_none", None) }), 404, "dataset_not_found", ""),
        ],
    )
    .await;
    assert!(f.benches().await.is_empty());

    let val = c.ds_imgs(&ds.id, "?split=val").await;
    let b =
        f.bench(json!({ "name": "shapes val", "description": "toy shapes", "source": src, "seed": 3 })).await;
    let tboxes: u64 = val.images.iter().map(|i| i.boxes.len() as u64).sum();
    assert!(
        b.id.starts_with("bn_")
            && b.source == BenchSource::Dataset { dataset_id: ds.id.clone(), split: Some(Split::Val) }
    );
    assert_eq!(
        (b.images, &*b.source_name, b.classes.len(), b.boxes, b.class_boxes.iter().sum::<u64>()),
        (4, "shapes", 2, tboxes, tboxes)
    );
    assert_eq!(
        (&b.plan, b.entries, &b.best, b.fingerprint.len()),
        (&folo_bench::default_plan(), 0, &None, 64)
    );

    let images = f.page(&b.id, "").await;
    assert_eq!(images.images.iter().map(|i| i.id.as_str()).collect::<Vec<_>>(), ["1", "2", "3", "4"]);
    let other = f.bench(json!({ "name": "other", "source": src, "seed": 4 })).await;
    assert_ne!(other.fingerprint, b.fingerprint);
    let five = f
        .bench(json!({ "name": "five", "source": ds_src(&ds.id, Some("train")), "max_images": 5, "seed": 9 }))
        .await;
    assert_eq!((five.images, f.benches().await[0].id.as_str()), (5, five.id.as_str()));

    let uri = b_uri(&b.id);
    c.err_put(
        &uri,
        json!({ "plan": { "conditions": [{ "condition": "haze", "severities": [3, 1] }] } }),
        400,
        "invalid_body",
    )
    .await;
    assert_eq!(f.bench_put(&b.id, json!({ "name": "renamed" })).await.fingerprint, b.fingerprint);
    let planned = f.bench_put(&b.id, json!({ "plan": small_plan() })).await;
    assert!(planned.fingerprint != b.fingerprint && planned.plan.conditions.len() == 2);

    // Clean, variant, thumbnail, and box-transform parity + ETag/304.
    let first = &images.images[0];
    let (h, stored) = c.bytes(&format!("{uri}/images/1")).await;
    let etag = hdr(&h, header::ETAG).to_string();
    assert!(hdr(&h, header::CACHE_CONTROL).contains("immutable"));
    assert!(
        hdr(&c.check_304(&format!("{uri}/images/1"), &etag, false).await, header::CACHE_CONTROL)
            .contains("immutable")
    );
    let src_im = val.images.iter().find(|i| i.file.ends_with(&first.file)).unwrap();
    assert_eq!(stored, c.bytes(&format!("/api/datasets/{}/images/{}", ds.id, src_im.id)).await.1);

    let haze_uri = format!("{uri}/images/1?condition=haze&severity=3");
    let (hh, haze) = c.bytes(&haze_uri).await;
    let hetag = hdr(&hh, header::ETAG).to_string();
    assert!(
        hh[header::CONTENT_TYPE] == "image/jpeg"
            && hdr(&hh, header::CACHE_CONTROL).contains("immutable")
            && hetag != etag
    );
    c.check_304(&haze_uri, &hetag, false).await;
    let hseed = folo_bench::conditions::variant_seed(3, "1", folo_bench::Condition::Haze, 3);
    assert_eq!(
        haze,
        folo_bench::conditions::render(&stored, folo_bench::Condition::Haze, 3, &first.boxes, hseed)
            .unwrap()
            .jpeg
    );

    let (th_h, th) = c.bytes(&format!("{uri}/images/1?condition=distance&severity=2&thumb=32")).await;
    assert!(th.starts_with(&[0xff, 0xd8]) && hdr(&th_h, header::CACHE_CONTROL).contains("immutable"));
    let far = f.page(&b.id, "&condition=distance&severity=2").await;
    let idx = images.images.iter().position(|i| !i.boxes.is_empty()).unwrap();
    let im = &images.images[idx];
    let dist = c.bytes(&format!("{uri}/images/{}?condition=distance&severity=2", im.id)).await.1;
    let dseed = folo_bench::conditions::variant_seed(3, &im.id, folo_bench::Condition::Distance, 2);
    let r = folo_bench::conditions::render(
        &c.bytes(&format!("{uri}/images/{}", im.id)).await.1,
        folo_bench::Condition::Distance,
        2,
        &im.boxes,
        dseed,
    )
    .unwrap();
    assert_eq!((dist, r.boxes), (r.jpeg, far.images[idx].boxes.clone()));
    for q in ["?condition=haze", "?condition=fog&severity=1"] {
        c.err_get(&format!("{uri}/images/1{q}"), 400, "invalid_query").await;
    }
    c.err_get(&format!("{uri}/images/99"), 404, "image_not_found").await;

    // Leaderboard ordering & plan freeze rules (complete > partial > running > stopped).
    let open = f.post_entry(&b.id, open_entry("open", vec![])).await;
    assert!(
        c.err_put(&uri, json!({ "plan": { "conditions": [] } }), 409, "bench_frozen")
            .await
            .message
            .contains("running entry ('open')")
    );
    f.stop_entry(&b.id, &open.id).await;
    f.bench_put(&b.id, json!({ "plan": small_plan() })).await;

    let shifted: Vec<Value> = f
        .small_plan_truth(&b.id, 1.0, 0.6)
        .await
        .into_iter()
        .map(|mut r| {
            for bx in r["boxes"].as_array_mut().unwrap() {
                bx["x1"] = json!(bx["x1"].as_f64().unwrap() + 2.0);
                bx["x2"] = json!(bx["x2"].as_f64().unwrap() + 2.0);
            }
            r
        })
        .collect();
    let complete = f.post_entry(&b.id, external("complete", true, shifted)).await;
    let pa =
        f.post_entry(&b.id, external("partial a", true, truth_predictions(&images.images, None, 1.0))).await;
    let pb =
        f.post_entry(&b.id, external("partial b", true, truth_predictions(&images.images, None, 1.0))).await;
    let (cs, ps) = (complete.score.clone().unwrap(), pa.score.clone().unwrap());
    assert!(!cs.partial && ps.partial && ps.total > cs.total && pb.score.unwrap().total == ps.total);
    let running = f.post_entry(&b.id, open_entry("running", vec![])).await;
    assert_eq!(
        f.entries(&b.id).await.iter().map(|e| e.name.as_str()).collect::<Vec<_>>(),
        ["complete", "partial a", "partial b", "running", "open"]
    );
    let best = f.bench_get(&b.id).await.best.unwrap();
    assert_eq!((best.entry_id, best.partial), (complete.id, false));
    f.stop_entry(&b.id, &running.id).await;
    c.err_put(&uri, json!({ "plan": { "conditions": [] } }), 409, "bench_frozen").await;

    c.del(&b_uri(&other.id)).await;
    c.err_get(&b_uri(&other.id), 404, "bench_not_found").await;
    assert!(!t.join("home/bench").join(&other.id).exists());
}

#[tokio::test(flavor = "multi_thread")]
async fn label_job_source_events_lag_and_integrity() {
    let t = TestDir::new("bench-job");
    let home = t.join("home");
    let f = Fixture::new(&home);
    let c = &f.c;
    let job: LabelJob =
        c.post("/api/label/jobs", json!({ "name": "pond", "classes": ["fish", "frog"] })).await;
    let ds = f.ds("pond-images", 10).await;
    let imgs = c.ds_imgs(&ds.id, "").await;
    let mut raw = Vec::new();
    for im in &imgs.images[..3] {
        raw.push((
            format!("{}.jpg", im.id),
            c.bytes(&format!("/api/datasets/{}/images/{}", ds.id, im.id)).await.1,
        ));
    }
    let refs: Vec<_> = raw.iter().map(|(n, b)| ("image", n.as_str(), None, b.as_slice())).collect();
    let added: LabelImagesAdded =
        c.ok(multipart(&format!("/api/label/jobs/{}/images", job.id), &[], &refs)).await;
    let ids: Vec<String> = added.added.iter().map(|i| i.id.clone()).collect();
    let drawn = json!({ "boxes": [{ "class": 1, "x1": 4, "y1": 4, "x2": 30, "y2": 20 }, { "class": 0, "x1": 50, "y1": 10, "x2": 60, "y2": 30 }] });
    let _: LabelImage = c.put(&format!("/api/label/jobs/{}/images/{}", job.id, ids[0]), drawn).await;
    let _: LabelImage =
        c.put(&format!("/api/label/jobs/{}/images/{}", job.id, ids[2]), json!({ "boxes": [] })).await;

    let b = f.bench(json!({ "name": "pond", "source": { "kind": "label_job", "job_id": job.id }, "plan": { "conditions": [] } })).await;
    assert_eq!(
        (b.images, b.boxes, &b.class_boxes, &b.classes, &*b.source_name),
        (2, 2, &vec![1, 1], &job.classes, "pond")
    );
    let truth = f.page(&b.id, "").await;
    let mut boxes: Vec<BBox> = truth.images.iter().flat_map(|i| i.boxes.clone()).collect();
    boxes.sort_by_key(|b| b.class);
    assert_eq!(boxes[1], BBox { class: 1, x1: 4.0, y1: 4.0, x2: 30.0, y2: 20.0 });

    let empty: LabelJob = c.post("/api/label/jobs", json!({ "name": "e", "classes": ["a"] })).await;
    c.err_post(
        "/api/bench/benchmarks",
        json!({ "name": "e", "source": { "kind": "label_job", "job_id": empty.id } }),
        400,
        "invalid_dataset",
    )
    .await;

    // Live SSE events + lag resync.
    let mut ev = f.events(&b.id).await;
    assert_eq!(ev.next_json(TIMEOUT).await.0, "bench");
    let e = f.post_entry(&b.id, external("truth", true, truth_predictions(&truth.images, None, 0.9))).await;
    let (n1, d1) = ev.next_json(TIMEOUT).await;
    let (n2, d2) = ev.next_json(TIMEOUT).await;
    assert_eq!(
        (&*n1, d1["status"].as_str(), &*n2, d2["entries"].as_u64(), d2["best"]["entry_id"].as_str()),
        ("entry", Some("done"), "bench", Some(1), Some(&*e.id))
    );
    f.bench_put(&b.id, json!({ "name": "pond 2" })).await;
    assert_eq!(ev.next_json(TIMEOUT).await.1["name"].as_str(), Some("pond 2"));
    c.del(&e_uri(&b.id, &e.id)).await;
    let (n4, d4) = ev.next_json(TIMEOUT).await;
    let (n5, d5) = ev.next_json(TIMEOUT).await;
    assert_eq!(
        (&*n4, d4["id"].as_str(), &*n5, d5["entries"].as_u64(), d5["best"].is_null()),
        ("removed", Some(&*e.id), "bench", Some(0), true)
    );

    for i in 0..1100 {
        f.bench_put(&b.id, json!({ "name": format!("name {i}") })).await;
    }
    assert_eq!(ev.next_json(TIMEOUT).await.1["name"].as_str(), Some("name 1099"));

    // Changed / resized / corrupt / missing source images are rejected without leaving benchmark folders.
    let folder = t.join("images");
    std::fs::create_dir_all(&folder).unwrap();
    let img = folder.join("item.jpg");
    image::RgbImage::from_pixel(64, 64, image::Rgb([10, 20, 30])).save(&img).unwrap();
    let lj: LabelJob = c
        .post(
            "/api/label/jobs",
            json!({ "name": "label source", "classes": ["circle"], "path": folder.to_string_lossy() }),
        )
        .await;
    let iid =
        c.get::<LabelImagePage>(&format!("/api/label/jobs/{}/images", lj.id)).await.images[0].id.clone();
    let _: LabelImage = c
        .put(
            &format!("/api/label/jobs/{}/images/{iid}", lj.id),
            json!({ "boxes": [{ "class": 0, "x1": 8.0, "y1": 8.0, "x2": 40.0, "y2": 40.0 }] }),
        )
        .await;
    let body = json!({ "name": "from label job", "source": { "kind": "label_job", "job_id": lj.id }, "plan": { "conditions": [] } });
    let before_dirs = dir_names_opt(&home.join("bench"));

    image::RgbImage::from_pixel(64, 64, image::Rgb([220, 10, 10])).save(&img).unwrap();
    assert!(
        c.err_post("/api/bench/benchmarks", body.clone(), 400, "invalid_dataset")
            .await
            .message
            .contains("changed on disk")
    );
    std::fs::remove_file(&img).unwrap();
    c.err_post("/api/bench/benchmarks", body, 404, "image_not_found").await;
    assert_eq!(dir_names_opt(&home.join("bench")), before_dirs);
}

#[tokio::test(flavor = "multi_thread")]
async fn model_entries_run_on_the_queue_and_agree_with_validation() {
    let t = TestDir::new("bench-model");
    let home = t.join("home");
    let f = Fixture::new(&home);
    let c = &f.c;
    let ds = f.ds("shapes", 20).await;
    let src = ds_src(&ds.id, None);
    let val = c.ds_imgs(&ds.id, "?split=val").await;
    let mut seed = 0;
    let b = loop {
        let b = f.bench(json!({ "name": "b", "source": src, "plan": small_plan(), "seed": seed })).await;
        let order: Vec<String> = f.page(&b.id, "").await.images.into_iter().map(|i| i.file).collect();
        if val.images.len() == order.len()
            && val.images.iter().zip(&order).all(|(v, o)| v.file.ends_with(o.as_str()))
        {
            break b;
        }
        seed += 1;
        assert!(seed < 500);
    };
    let entries = format!("{}/entries", b_uri(&b.id));
    let m = f.model(&home, "shapes-n", &["circle", "square"], 1, true).await;
    let n = b.images;

    let mut ev = f.events(&b.id).await;
    assert_eq!(ev.next_json(TIMEOUT).await.0, "bench");
    let run_m = model_req(&m);
    let e: BenchEntry = c.post(&entries, run_m.clone()).await;
    assert!(
        e.id.starts_with("be_")
            && e.status == BenchEntryStatus::Queued
            && e.missing_classes.is_empty()
            && e.fingerprint == b.fingerprint
    );
    assert_eq!(
        (&*e.name, e.images, e.conditions, e.scored, e.progress.total),
        ("shapes-n", n, true, true, 4 * n)
    );

    let done = f.ended(&b.id, &e.id).await;
    let (sc, spd) = (done.score.clone().unwrap(), done.speed.clone().unwrap());
    assert_eq!(
        (done.status, done.progress.done, done.progress.total, done.conditions_run, done.ci95.is_some()),
        (BenchEntryStatus::Done, 4 * n, 4 * n, 2, true)
    );
    assert!(
        sc.partial == axis(&sc, BenchAxis::Calibration).is_none()
            && spd.device == "cpu"
            && spd.ms_per_image > 0.0
    );

    let (mut seen, mut active) = (Vec::new(), Vec::new());
    loop {
        let (name, data) = ev.next_json(TIMEOUT).await;
        if name == "bench" {
            active.push(data["active"].as_bool().unwrap());
        } else if name == "entry" {
            let st = data["status"].as_str().unwrap().to_string();
            seen.push(st.clone());
            if st == "done" {
                break;
            }
        }
    }
    assert_eq!((&*seen[0], active.as_slice()), ("queued", &[true][..]));
    assert!(seen.iter().any(|s| s == "running"));
    assert_eq!(ev.next_json(TIMEOUT).await.1["active"].as_bool(), Some(false));

    let r = f.result(&b.id, &e.id).await;
    assert_eq!(
        (&r.entry, r.robustness.as_ref().unwrap().conditions.len(), r.self_labeling.curve.len()),
        (&done, 2, 101)
    );
    let gal = f.gallery(&b.id, &e.id, "").await;
    assert_eq!(gal.total, n);
    for im in &gal.images {
        assert!(im.detections.iter().all(|d| d.score >= r.accuracy.best_conf && d.class < 2));
        assert!(im.detections.len() as u32 - im.wrong + im.missed == im.image.boxes.len() as u32);
    }
    let v =
        c.val_report(json!({ "model_id": m, "dataset_id": ds.id, "split": "val", "preset": "fast" })).await;
    assert!(
        v.images == n
            && v.val.map50 > 0.0
            && (r.accuracy.map50_95 - v.val.map50_95).abs() < 1e-5
            && (r.accuracy.map50 - v.val.map50).abs() < 1e-5
    );

    let pets = f.model(&home, "pets", &["dog", "cat"], 3, false).await;
    c.err_posts(
        &entries,
        &[
            (model_req(&pets), 400, "bench_class_mismatch", "dog"),
            (model_req("m_none"), 404, "model_not_found", ""),
        ],
    )
    .await;

    // Stop held running entry & reject result of non-done entry.
    f.store.hold_bench_entries(true);
    let r: BenchEntry = c.post(&entries, run_m).await;
    f.held(&b.id, &r.id).await;
    assert_eq!(f.stop_entry(&b.id, &r.id).await.status, BenchEntryStatus::Stopping);
    f.store.hold_bench_entries(false);
    let s = f.ended(&b.id, &r.id).await;
    assert_eq!((s.status, s.score, s.map50_95), (BenchEntryStatus::Stopped, None, None));
    c.err_get(&format!("{}/result", e_uri(&b.id, &r.id)), 409, "bench_entry_not_done").await;
}
