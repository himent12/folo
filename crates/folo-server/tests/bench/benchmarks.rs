//! Benchmarks (dataset split and labeling job sources, images, variants, plans, seeds, leaderboard, events)
//! and model entries running on the queue and agreeing with validation.

use axum::http::header;
use folo_server::api::*;
use folo_test_support::TestDir;
use serde_json::{Value, json};

use crate::{
    Fixture, Http, TIMEOUT, axis, dir_names_opt, external, hdr, multipart, open_entry, small_plan,
    truth_predictions,
};

#[tokio::test(flavor = "multi_thread")]
async fn benchmarks_from_a_dataset_split_their_images_and_plans() {
    let t = TestDir::new("bench-create");
    let f = Fixture::new(&t.join("home"));
    let c = &f.c;

    assert!(
        c.get::<Value>("/api/system").await["features"].as_array().unwrap().contains(&json!("vision_bench"))
    );
    let cat: BenchCatalog = c.get("/api/bench/catalog").await;
    assert_eq!((cat.conditions.len(), cat.severities, cat.axes.len()), (12, 5, 5));
    let mock = Http::mock_app();
    mock.err_get("/api/bench/benchmarks", 501, "not_implemented").await;
    assert!(
        !mock.get::<Value>("/api/system").await["features"]
            .as_array()
            .unwrap()
            .contains(&json!("vision_bench"))
    );

    let ds = f.ds("shapes", 20).await;
    let src = json!({ "kind": "dataset", "dataset_id": ds.id });
    c.err_posts("/api/bench/benchmarks", &[
        (json!({ "name": " ", "source": src }), 400, "invalid_body", ""),
        (json!({ "name": "b", "source": src, "max_images": 0 }), 400, "invalid_body", ""),
        (json!({ "name": "b", "source": src, "max_images": 5001 }), 400, "invalid_body", ""),
        (json!({ "name": "b", "source": src, "plan": { "conditions": [{ "condition": "fog", "severities": [1] }] } }), 400, "invalid_body", ""),
        (json!({ "name": "b", "source": src, "description": "x".repeat(4001) }), 400, "invalid_body", ""),
        (json!({ "name": "b", "source": { "kind": "dataset", "dataset_id": ds.id, "split": "test" } }), 400, "invalid_dataset", ""),
        (json!({ "name": "b", "source": { "kind": "dataset", "dataset_id": "ds_none" } }), 404, "dataset_not_found", ""),
        (json!({ "name": "b", "source": { "kind": "label_job", "job_id": "lb_none" } }), 404, "label_job_not_found", ""),
    ]).await;
    assert!(c.get::<BenchList>("/api/bench/benchmarks").await.benchmarks.is_empty());

    let val = c.ds_imgs(&ds.id, "?split=val").await;
    let b =
        f.bench(json!({ "name": "shapes val", "description": "toy shapes", "source": src, "seed": 3 })).await;
    assert!(
        b.id.starts_with("bn_")
            && b.source == BenchSource::Dataset { dataset_id: ds.id.clone(), split: Some(Split::Val) }
    );
    let tboxes: u64 = val.images.iter().map(|i| i.boxes.len() as u64).sum();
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

    let again = f.bench(json!({ "name": "again", "source": src, "seed": 3 })).await;
    assert_eq!(
        (again.fingerprint, f.page(&again.id, "").await.images),
        (b.fingerprint.clone(), images.images)
    );
    let other = f.bench(json!({ "name": "other", "source": src, "seed": 4 })).await;
    assert_ne!(other.fingerprint, b.fingerprint);
    let train = json!({ "kind": "dataset", "dataset_id": ds.id, "split": "train" });
    let ten = f.bench(json!({ "name": "ten", "source": train, "max_images": 10, "seed": 9 })).await;
    let five = f.bench(json!({ "name": "five", "source": train, "max_images": 5, "seed": 9 })).await;
    let files = |p: BenchImagePage| p.images.into_iter().map(|i| i.file).collect::<Vec<_>>();
    assert_eq!((ten.images, five.images), (10, 5));
    assert_eq!(files(f.page(&ten.id, "").await)[..5], files(f.page(&five.id, "").await));
    assert_eq!(c.get::<BenchList>("/api/bench/benchmarks").await.benchmarks[0].id, five.id);

    let uri = format!("/api/bench/benchmarks/{}", b.id);
    c.err_put(
        &uri,
        json!({ "plan": { "conditions": [{ "condition": "haze", "severities": [3, 1] }] } }),
        400,
        "invalid_body",
    )
    .await;
    let ren: Bench = c.put(&uri, json!({ "name": "renamed", "description": "a pond" })).await;
    assert_eq!((&*ren.name, &*ren.fingerprint), ("renamed", &*b.fingerprint));
    let planned: Bench = c.put(&uri, json!({ "plan": small_plan() })).await;
    assert!(planned.fingerprint != b.fingerprint && planned.plan.conditions.len() == 2);

    let truth = f.page(&b.id, "").await;
    let first = &truth.images[0];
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
    let seed = folo_bench::conditions::variant_seed(3, "1", folo_bench::Condition::Haze, 3);
    assert_eq!(
        haze,
        folo_bench::conditions::render(&stored, folo_bench::Condition::Haze, 3, &first.boxes, seed)
            .unwrap()
            .jpeg
    );
    assert_eq!(c.bytes(&haze_uri).await.1, haze);

    for q in
        ["?thumb=32", "?condition=distance&severity=2&thumb=32", "?condition=distance&severity=2&thumb=32"]
    {
        let (h, th) = c.bytes(&format!("{uri}/images/1{q}")).await;
        assert!(th.starts_with(&[0xff, 0xd8]) && hdr(&h, header::CACHE_CONTROL).contains("immutable"));
    }
    let far = f.page(&b.id, "&condition=distance&severity=2").await;
    assert_eq!(f.page(&b.id, "&condition=haze&severity=5").await.images, truth.images);
    let idx = truth.images.iter().position(|i| !i.boxes.is_empty()).unwrap();
    let im = &truth.images[idx];
    assert_ne!(far.images[idx].boxes, im.boxes);
    let dist = c.bytes(&format!("{uri}/images/{}?condition=distance&severity=2", im.id)).await.1;
    let seed = folo_bench::conditions::variant_seed(3, &im.id, folo_bench::Condition::Distance, 2);
    let r = folo_bench::conditions::render(
        &c.bytes(&format!("{uri}/images/{}", im.id)).await.1,
        folo_bench::Condition::Distance,
        2,
        &im.boxes,
        seed,
    )
    .unwrap();
    assert_eq!((dist, r.boxes), (r.jpeg, far.images[idx].boxes.clone()));
    for q in ["?condition=haze", "?severity=2", "?condition=fog&severity=1", "?condition=haze&severity=9"] {
        c.err_get(&format!("{uri}/images/1{q}"), 400, "invalid_query").await;
    }
    c.err_get(&format!("{uri}/images/99"), 404, "image_not_found").await;

    c.del(&format!("/api/bench/benchmarks/{}", other.id)).await;
    c.err_get(&format!("/api/bench/benchmarks/{}", other.id), 404, "bench_not_found").await;
    assert!(!t.join("home/bench").join(&other.id).exists());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_benchmark_from_a_labeling_job_and_its_events() {
    let t = TestDir::new("bench-job");
    let f = Fixture::new(&t.join("home"));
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

    let mut ev = f.events(&b.id).await;
    let (n, d) = ev.next_json(TIMEOUT).await;
    assert_eq!((&*n, d["id"].as_str()), ("bench", Some(&*b.id)));
    let e: BenchEntry = c
        .post(
            &format!("/api/bench/benchmarks/{}/entries", b.id),
            external("truth", true, truth_predictions(&truth.images, None, 0.9)),
        )
        .await;
    let (n1, d1) = ev.next_json(TIMEOUT).await;
    assert_eq!((&*n1, d1["id"].as_str(), d1["status"].as_str()), ("entry", Some(&*e.id), Some("done")));
    let (n2, d2) = ev.next_json(TIMEOUT).await;
    assert_eq!(
        (&*n2, d2["entries"].as_u64(), d2["best"]["entry_id"].as_str()),
        ("bench", Some(1), Some(&*e.id))
    );
    let _: Bench = c.put(&format!("/api/bench/benchmarks/{}", b.id), json!({ "name": "pond 2" })).await;
    let (n3, d3) = ev.next_json(TIMEOUT).await;
    assert_eq!((&*n3, d3["name"].as_str()), ("bench", Some("pond 2")));
    c.del(&format!("/api/bench/benchmarks/{}/entries/{}", b.id, e.id)).await;
    let (n4, d4) = ev.next_json(TIMEOUT).await;
    assert_eq!((&*n4, d4["id"].as_str()), ("removed", Some(&*e.id)));
    let (n5, d5) = ev.next_json(TIMEOUT).await;
    assert_eq!((&*n5, d5["entries"].as_u64(), d5["best"].is_null()), ("bench", Some(0), true));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_subscriber_that_falls_behind_gets_the_benchmark_again() {
    let t = TestDir::new("bench-lag");
    let f = Fixture::new(&t.join("home"));
    let ds = f.ds("shapes", 10).await;
    let b = f.bench(json!({ "name": "b", "source": { "kind": "dataset", "dataset_id": ds.id } })).await;
    let uri = format!("/api/bench/benchmarks/{}", b.id);
    let mut ev = f.events(&b.id).await;
    assert_eq!(ev.next_json(TIMEOUT).await.0, "bench");
    for i in 0..1100 {
        let _: Bench = f.c.put(&uri, json!({ "name": format!("name {i}") })).await;
    }
    let (name, data) = ev.next_json(TIMEOUT).await;
    assert_eq!((&*name, data["name"].as_str()), ("bench", Some("name 1099")));
}

#[tokio::test(flavor = "multi_thread")]
async fn plans_seeds_and_the_leaderboard() {
    let t = TestDir::new("bench-board");
    let f = Fixture::new(&t.join("home"));
    let c = &f.c;
    let ds = f.ds("shapes", 20).await;
    let src = json!({ "kind": "dataset", "dataset_id": ds.id });
    let e = c
        .err_post(
            "/api/bench/benchmarks",
            json!({ "name": "b", "source": src, "seed": 9_007_199_254_740_992u64 }),
            400,
            "invalid_body",
        )
        .await;
    assert!(e.message.contains("seed must be at most 9007199254740991"));
    let b = f
        .bench(json!({ "name": "b", "source": src, "seed": 9_007_199_254_740_991u64, "plan": small_plan() }))
        .await;
    assert!(b.id.len() > 12);
    let (uri, entries) =
        (format!("/api/bench/benchmarks/{}", b.id), format!("/api/bench/benchmarks/{}/entries", b.id));
    let images = f.page(&b.id, "").await.images;

    let open: BenchEntry = c.post(&entries, open_entry("open", vec![])).await;
    assert!(
        c.err_put(&uri, json!({ "plan": { "conditions": [] } }), 409, "bench_frozen")
            .await
            .message
            .contains("running entry ('open')")
    );
    f.stop_entry(&b.id, &open.id).await;
    let _: Bench = c.put(&uri, json!({ "plan": small_plan() })).await;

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
    let complete: BenchEntry = c.post(&entries, external("complete", true, shifted)).await;
    let pa: BenchEntry =
        c.post(&entries, external("partial a", true, truth_predictions(&images, None, 1.0))).await;
    let pb: BenchEntry =
        c.post(&entries, external("partial b", true, truth_predictions(&images, None, 1.0))).await;
    let (cs, ps) = (complete.score.clone().unwrap(), pa.score.clone().unwrap());
    assert!(!cs.partial && ps.partial && ps.total > cs.total && pb.score.unwrap().total == ps.total);
    let running: BenchEntry = c.post(&entries, open_entry("running", vec![])).await;
    let board: BenchEntryList = c.get(&entries).await;
    assert_eq!(
        board.entries.iter().map(|e| e.name.as_str()).collect::<Vec<_>>(),
        ["complete", "partial a", "partial b", "running", "open"]
    );
    let best = c.get::<Bench>(&uri).await.best.unwrap();
    assert_eq!((best.entry_id, best.partial), (complete.id, false));
    f.stop_entry(&b.id, &running.id).await;
    c.err_put(&uri, json!({ "plan": { "conditions": [] } }), 409, "bench_frozen").await;
}

#[tokio::test(flavor = "multi_thread")]
async fn benchmark_from_label_job_rejects_changed_resized_corrupt_or_missing_images() {
    let t = TestDir::new("bench-label-changed-image");
    let home = t.join("home");
    let f = Fixture::new(&home);
    let c = &f.c;
    let folder = t.join("images");
    std::fs::create_dir_all(&folder).unwrap();
    let img = folder.join("item.jpg");
    image::RgbImage::from_pixel(64, 64, image::Rgb([10, 20, 30])).save(&img).unwrap();

    let job: LabelJob = c
        .post(
            "/api/label/jobs",
            json!({ "name": "label source", "classes": ["circle"], "path": folder.to_string_lossy() }),
        )
        .await;
    let iid =
        c.get::<LabelImagePage>(&format!("/api/label/jobs/{}/images", job.id)).await.images[0].id.clone();
    let _: LabelImage = c
        .put(
            &format!("/api/label/jobs/{}/images/{iid}", job.id),
            json!({ "boxes": [{ "class": 0, "x1": 8.0, "y1": 8.0, "x2": 40.0, "y2": 40.0 }] }),
        )
        .await;
    let body = json!({ "name": "from label job", "source": { "kind": "label_job", "job_id": job.id }, "plan": { "conditions": [] } });

    image::RgbImage::from_pixel(64, 64, image::Rgb([220, 10, 10])).save(&img).unwrap();
    assert!(
        c.err_post("/api/bench/benchmarks", body.clone(), 400, "invalid_dataset")
            .await
            .message
            .contains("changed on disk since it was added to the job")
    );
    image::RgbImage::from_pixel(32, 32, image::Rgb([10, 20, 30])).save(&img).unwrap();
    assert!(
        c.err_post("/api/bench/benchmarks", body.clone(), 400, "invalid_dataset")
            .await
            .message
            .contains("changed size on disk")
    );
    std::fs::write(&img, b"not a valid jpeg").unwrap();
    c.err_post("/api/bench/benchmarks", body.clone(), 422, "image_decode_failed").await;
    std::fs::remove_file(&img).unwrap();
    c.err_post("/api/bench/benchmarks", body, 404, "image_not_found").await;

    assert!(
        c.get::<BenchList>("/api/bench/benchmarks").await.benchmarks.is_empty()
            && dir_names_opt(&home.join("bench")).is_empty()
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn model_entries_run_on_the_queue_and_agree_with_validation() {
    let t = TestDir::new("bench-model");
    let home = t.join("home");
    let f = Fixture::new(&home);
    let c = &f.c;
    let ds = f.ds("shapes", 20).await;
    let src = json!({ "kind": "dataset", "dataset_id": ds.id });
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
    let entries = format!("/api/bench/benchmarks/{}/entries", b.id);
    let m = f.model(&home, "shapes-n", &["circle", "square"], 1, true).await;
    let n = b.images;

    let mut ev = f.events(&b.id).await;
    assert_eq!(ev.next_json(TIMEOUT).await.0, "bench");
    let run_m = json!({ "contestant": { "kind": "model", "model_id": m } });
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
    assert!(
        matches!(&e.contestant, BenchContestant::Model { model_id, arch, imgsz: 64, .. } if *model_id == m && arch == "folo-n")
    );

    let done = f.ended(&b.id, &e.id).await;
    assert_eq!(
        (done.status, done.progress.done, done.progress.total, done.conditions_run, done.ci95.is_some()),
        (BenchEntryStatus::Done, 4 * n, 4 * n, 2, true)
    );
    let sc = done.score.clone().unwrap();
    let spd = done.speed.clone().unwrap();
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
            seen.push((st.clone(), data["progress"]["condition"].as_str().map(str::to_string)));
            if st == "done" {
                break;
            }
        }
    }
    assert_eq!((&*seen[0].0, active.as_slice()), ("queued", &[true][..]));
    assert!(seen.iter().any(|(s, _)| s == "running"));
    let (name, data) = ev.next_json(TIMEOUT).await;
    assert_eq!((&*name, data["active"].as_bool(), data["entries"].as_u64()), ("bench", Some(false), Some(1)));

    let r = f.result(&b.id, &e.id).await;
    assert_eq!(
        (&r.entry, r.robustness.as_ref().unwrap().conditions.len(), r.self_labeling.curve.len()),
        (&done, 2, 101)
    );
    assert!(r.calibration.is_some() || r.accuracy.map50_95 == 0.0);
    let gal = f.gallery(&b.id, &e.id, "").await;
    assert_eq!(gal.total, n);
    for im in &gal.images {
        assert!(im.detections.iter().all(|d| d.score >= r.accuracy.best_conf && d.class < 2));
        assert!(im.missed as usize <= im.image.boxes.len());
        assert_eq!(im.detections.len() as u32 - im.wrong + im.missed, im.image.boxes.len() as u32);
    }
    let v: ValReport =
        c.post("/api/val", json!({ "model_id": m, "dataset_id": ds.id, "split": "val" })).await;
    assert!(v.images == n && v.val.map50 > 0.0);
    assert!(
        (r.accuracy.map50_95 - v.val.map50_95).abs() < 1e-5 && (r.accuracy.map50 - v.val.map50).abs() < 1e-5
    );

    let partly = f.model(&home, "squares", &["Square", "triangle"], 2, false).await;
    let p: BenchEntry = c.post(&entries, json!({ "contestant": { "kind": "model", "model_id": partly }, "conditions": false, "max_images": 2 })).await;
    assert_eq!(
        (p.missing_classes, p.images, p.conditions, p.progress.total),
        (vec!["circle".into()], 2, false, 2)
    );
    let pets = f.model(&home, "pets", &["dog", "cat"], 3, false).await;
    assert!(
        c.err_post(
            &entries,
            json!({ "contestant": { "kind": "model", "model_id": pets } }),
            400,
            "bench_class_mismatch"
        )
        .await
        .message
        .contains("dog")
    );
    c.err_post(
        &entries,
        json!({ "contestant": { "kind": "model", "model_id": "m_none" } }),
        404,
        "model_not_found",
    )
    .await;
    assert!(f.ended(&b.id, &p.id).await.score.unwrap().partial);
    let r2 = f.result(&b.id, &p.id).await;
    assert!(r2.robustness.is_none() && r2.accuracy.per_class.iter().all(|x| x.class < 2));

    let (a, w): (BenchEntry, BenchEntry) =
        (c.post(&entries, run_m.clone()).await, c.post(&entries, run_m.clone()).await);
    assert!(matches!(
        f.stop_entry(&b.id, &w.id).await.status,
        BenchEntryStatus::Stopped | BenchEntryStatus::Stopping
    ));
    assert_eq!(f.ended(&b.id, &w.id).await.status, BenchEntryStatus::Stopped);
    c.err_get(&format!("{entries}/{}/result", w.id), 409, "bench_entry_not_done").await;
    assert_eq!(f.ended(&b.id, &a.id).await.status, BenchEntryStatus::Done);

    f.store.hold_bench_entries(true);
    let r: BenchEntry = c.post(&entries, run_m).await;
    f.held(&b.id, &r.id).await;
    assert_eq!(f.stop_entry(&b.id, &r.id).await.status, BenchEntryStatus::Stopping);
    f.store.hold_bench_entries(false);
    let s = f.ended(&b.id, &r.id).await;
    assert_eq!((s.status, s.score, s.map50_95), (BenchEntryStatus::Stopped, None, None));
}
