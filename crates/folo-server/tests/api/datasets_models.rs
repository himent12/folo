//! Datasets, models, prediction (JSON/multipart), evaluation, validation, throughput, estimates, and benchmark probes.

use std::sync::Arc;

use axum::http::{StatusCode, header};
use folo_server::api::*;
use folo_server::{RealStore, Store};
use folo_test_support::TestDir;
use serde_json::{Value, json};

use super::common::{
    Http, empty_req, empty_yolo, get_h, get_req, hdr, multipart, req_h, save_model, write_files,
};

#[tokio::test]
async fn mock_datasets_models_predict_val_and_throughput() {
    let c = Http::mock_app();
    // 1. Datasets, image pagination, strong ETag / 304 / HEAD / thumb, synthetic CRUD, tombstones.
    let list = c.ds_list().await;
    assert_eq!(
        list.iter().map(|d| d.name.as_str()).collect::<Vec<_>>(),
        ["shapes-1k", "traffic-cams", "fasteners"]
    );
    let f = list.iter().find(|d| d.name == "fasteners").unwrap();
    let full = c.ds_get(&f.id).await;
    assert_eq!(
        full.stats.as_ref().unwrap().class_counts.iter().sum::<u64>(),
        full.stats.as_ref().unwrap().boxes
    );
    let page = c.ds_imgs(&f.id, "?split=val&offset=10&limit=5").await;
    assert_eq!((page.total, page.images.len()), (full.splits.val, 5));
    assert!(
        c.ds_imgs(&f.id, "?class=1&limit=1000")
            .await
            .images
            .iter()
            .all(|i| i.boxes.iter().any(|b| b.class == 1))
    );

    let img_uri = format!("/api/datasets/{}/images/{}", f.id, page.images[0].id);
    let (st, h, body) = c.send(get_h(&img_uri, header::ACCEPT_ENCODING, "gzip")).await;
    assert_eq!(
        (st, hdr(&h, header::CONTENT_TYPE), h.get(header::CONTENT_ENCODING).is_none()),
        (StatusCode::OK, "image/jpeg", true)
    );
    let etag = hdr(&h, header::ETAG).to_string();
    assert!(etag.starts_with('"') && !etag.starts_with("W/"));
    c.check_304(&img_uri, &etag, false).await;
    assert_eq!(
        c.send(req_h("HEAD", &img_uri, &[(header::IF_NONE_MATCH, &etag)], axum::body::Body::empty())).await.0,
        StatusCode::NOT_MODIFIED
    );
    let (so, ho, bo) = c.send(empty_req("HEAD", &img_uri)).await;
    assert_eq!(
        (so, bo.is_empty(), hdr(&ho, header::CONTENT_LENGTH)),
        (StatusCode::OK, true, &*body.len().to_string())
    );
    let (ht, thumb) = c.bytes(&format!("{img_uri}?thumb=256")).await;
    assert!(hdr(&ht, header::ETAG) != etag && image::load_from_memory(&thumb).unwrap().width() == 256);

    for (r, s, code) in [
        (get_req(&format!("/api/datasets/{}/images?split=nope", f.id)), 400, "invalid_query"),
        (
            get_h(&format!("/api/datasets/{}/images/zzz", f.id), header::IF_NONE_MATCH, "*"),
            404,
            "image_not_found",
        ),
        (get_req("/api/datasets/ds_none"), 404, "dataset_not_found"),
    ] {
        c.err(r, s, code).await;
    }

    // 2. Models, weak ETag/304, eval, val, JSON + multipart + fragmented predict.
    let m0 = &c.models_list().await[0];
    assert_eq!(&c.model_get(&m0.id).await, m0);
    assert!(c.model_export(&m0.id, json!({ "format": "onnx" })).await.path.ends_with(".onnx"));
    c.err_post(&format!("/api/models/{}/export", m0.id), json!({ "format": "tflite" }), 422, "invalid_body")
        .await;
    c.err_gets(&[
        ("/api/models/m_none", 404, "model_not_found"),
        ("/api/models/m_none/eval", 404, "model_not_found"),
    ])
    .await;
    for path in ["/api/models", "/api/models/m_31aa", "/api/models/m_31aa/eval"] {
        let (h, _) = c.bytes(path).await;
        let etag = hdr(&h, header::ETAG).to_string();
        assert!(etag.starts_with("W/\"") && hdr(&h, header::CACHE_CONTROL) == "no-cache");
        c.check_304(path, &etag, true).await;
    }
    let ev = c.model_eval("m_31aa").await;
    assert!(ev.images > 0 && ev.pr.len() == 3 && ev.pr[0].recall.len() == 101 && ev.confusion.len() == 4);
    let vr = c.val_report(json!({ "model_id": "m_31aa", "dataset_id": "ds_5a1e" })).await;
    assert_eq!((vr.split, vr.images, vr.imgsz), (Split::Val, 200, 640));
    c.err_posts(
        "/api/val",
        &[
            (json!({ "model_id": "nope", "dataset_id": "ds_5a1e" }), 404, "model_not_found", ""),
            (json!({ "model_id": "m_31aa", "dataset_id": "ds_5a1e", "conf": 2.0 }), 400, "invalid_body", ""),
        ],
    )
    .await;

    let model_id = c.model_id("traffic-s-best").await;
    let traffic = list.iter().find(|d| d.name == "traffic-cams").unwrap();
    let p = c
        .predict(json!({ "model_id": model_id, "dataset_id": traffic.id, "image_id": "000010", "conf": 0.3 }))
        .await;
    assert!(
        p.image.width == 1280
            && p.boxes.iter().all(|b| b.score >= 0.3)
            && p.boxes.windows(2).all(|w| w[0].score >= w[1].score)
    );

    let (_, jpg) = c.bytes(&format!("/api/datasets/{}/images/000003", traffic.id)).await;
    let mp = |bytes: &[u8], max_det: &str| {
        multipart(
            "/api/predict",
            &[("model_id", &model_id), ("conf", "0.1"), ("max_det", max_det)],
            &[("image", "a.jpg", Some("image/jpeg"), bytes)],
        )
    };
    let (up, up2): (PredictResponse, PredictResponse) =
        (c.ok(mp(&jpg, "300")).await, c.ok(mp(&jpg, "1")).await);
    assert!(up2.boxes.len() == 1 && up2.boxes[0] == up.boxes[0]);
    let rep = multipart(
        "/api/predict",
        &[("model_id", &model_id), ("conf", "0.1"), ("max_det", "300")],
        &[("image", "first.jpg", None, b"invalid"), ("image", "last.jpg", Some("image/jpeg"), &jpg)],
    );
    assert_eq!(c.ok::<PredictResponse>(super::common::fragmented(rep).await).await, up);
    for (r, s, code) in [
        (mp(b"", "300"), 400, "invalid_body"),
        (mp(b"not an image", "300"), 422, "image_decode_failed"),
        (get_req("/api/predict/stream"), 501, "not_implemented"),
    ] {
        c.err(r, s, code).await;
    }

    // 3. Throughput features, strict estimate/benchmark validation, and CLI quoting.
    let sys: SystemResponse = c.get("/api/system").await;
    assert!(
        [FEATURE_THROUGHPUT, FEATURE_RUN_ESTIMATE, FEATURE_BENCHMARK, FEATURE_RUN_CLI]
            .iter()
            .all(|f| sys.features.iter().any(|x| x == f))
    );
    c.err_post(
        "/api/runs/estimate",
        json!({ "dataset_id": "ds_5a1e", "batch_size": 4 }),
        422,
        "invalid_body",
    )
    .await;
    c.err_post("/api/system/benchmark", json!({ "budget_s": 0.5 }), 400, "invalid_body").await;
    let run: Run = c.post("/api/runs", json!({ "dataset_id": "ds_5a1e", "epochs": 3, "name": "a b" })).await;
    assert!(c.run_cli(&run.id).await.cli.ends_with("--name 'a b' --epochs 3"));
    c.err_get("/api/runs/run_nope/cli", 404, "run_not_found").await;
    c.run_stop(&run.id).await;
}

#[tokio::test]
async fn real_store_disk_dataset_etag_val_thresholds_and_predict_non_leakage() {
    let root = TestDir::new("real-store");
    let ds_dir = root.join("ds");
    write_files(
        &ds_dir,
        &[
            ("data.yaml", "names:\n  0: bolt\n  1: nut\n"),
            ("labels/train/x.txt", "0 0.5 0.5 0.5 0.5\n1 0.5 0.25 0.1 0.1\n"),
        ],
    );
    std::fs::create_dir_all(ds_dir.join("images/train")).unwrap();
    image::RgbImage::from_pixel(64, 32, image::Rgb([1, 2, 3]))
        .save(ds_dir.join("images/train/x.png"))
        .unwrap();

    let home = root.join("home");
    let (c, _) = Http::real(home.clone());
    assert!(!c.get::<Health>("/api/health").await.mock);
    let ds: Dataset =
        c.created("/api/datasets", json!({ "path": format!(" \"{}\"", ds_dir.to_str().unwrap()) })).await;
    assert_eq!(
        (&*ds.name, ds.format, c.ds_imgs(&ds.id, "").await.images[0].boxes[0].x1),
        ("ds", DatasetFormat::Yolo, 16.0)
    );
    assert_eq!(Http::real(home).0.ds_list().await.len(), 1);
    c.err_post(
        "/api/predict",
        json!({ "model_id": "m_1", "dataset_id": ds.id, "image_id": "9" }),
        404,
        "image_not_found",
    )
    .await;
    c.ds_del(&ds.id).await;
    assert!(c.ds_list().await.is_empty() && ds_dir.join("images/train/x.png").exists());

    // Malformed registry is never overwritten.
    let bad = root.join("bad-home");
    empty_yolo(&root.join("bad-ds"));
    write_files(&bad, &[("datasets.json", b"{ not json")]);
    Http::real(bad.clone())
        .0
        .err_post("/api/datasets", json!({ "path": root.join("bad-ds") }), 500, "internal")
        .await;
    assert_eq!(std::fs::read_to_string(bad.join("datasets.json")).unwrap(), "{ not json");

    // Model ETag invalidation, val thresholds, and `per_class_conf` non-leakage on RealStore.
    let vds_dir = root.join("vds");
    let cfg = folo_data::synthetic::SyntheticConfig {
        images: 4,
        classes: vec!["circle".into(), "square".into()],
        imgsz: 64,
        seed: 11,
        vary_aspect: false,
        val_fraction: 0.5,
        ..Default::default()
    };
    folo_data::synthetic::write_yolo(&cfg, &vds_dir, folo_data::ImageFormat::Png).unwrap();
    let store = Arc::new(RealStore::open(root.join("vhome")).device("cpu"));
    let rc = Http::from_store(store.clone());

    let empty_etag = hdr(&rc.bytes("/api/models").await.0, header::ETAG).to_string();
    save_model(&root.join("vhome"), "demo", &["circle", "square"], 64, 11, false);
    let (s2, h2, b2) = rc.send(get_h("/api/models", header::IF_NONE_MATCH, &empty_etag)).await;
    assert!(s2 == StatusCode::OK && hdr(&h2, header::ETAG) != empty_etag);
    let mid = serde_json::from_slice::<ModelList>(&b2).unwrap().models[0].id.clone();
    let muri = format!("/api/models/{mid}");
    let det = hdr(&rc.bytes(&muri).await.0, header::ETAG).to_string();
    rc.check_304(&muri, &det, false).await;

    let vds: Dataset =
        rc.post("/api/datasets", json!({ "path": vds_dir, "name": "shapes", "format": "yolo" })).await;
    let img_id = rc.ds_imgs(&vds.id, "?limit=1").await.images[0].id.clone();
    let val: Value = rc
        .post("/api/val", json!({ "model_id": mid, "dataset_id": vds.id, "split": "val", "imgsz": 64 }))
        .await;
    assert!(
        val["thresholds"]["global"]["best_conf"].is_f64()
            && !val["thresholds"]["per_class"].as_array().unwrap().is_empty()
    );

    let base = json!({ "model_id": mid, "dataset_id": vds.id, "image_id": img_id, "conf": 0.0 });
    let sup = json!({ "model_id": mid, "dataset_id": vds.id, "image_id": img_id, "conf": 0.0, "per_class_conf": { "0": 1.0, "1": 1.0 }, "conf_inclusive": true });
    assert!(rc.post::<Value>("/api/predict", sup).await["boxes"].as_array().unwrap().is_empty());
    assert!(!rc.post::<Value>("/api/predict", base).await["boxes"].as_array().unwrap().is_empty());

    let img_path = std::fs::read_dir(vds_dir.join("images/val"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| p.is_file())
        .unwrap();
    let img_bytes = std::fs::read(img_path).unwrap();
    let mp = multipart(
        "/api/predict",
        &[
            ("model_id", &mid),
            ("conf", "0.0"),
            ("per_class_conf", r#"{"0":1.0,"1":1.0}"#),
            ("conf_inclusive", "true"),
        ],
        &[("image", "a.png", Some("image/png"), &img_bytes)],
    );
    assert!(rc.ok::<Value>(mp).await["boxes"].as_array().unwrap().is_empty());
    rc.err_post(
        "/api/predict",
        json!({ "model_id": mid, "dataset_id": vds.id, "image_id": img_id, "per_class_conf": { "9": 0.5 } }),
        400,
        "invalid_config",
    )
    .await;
    store.shutdown();
}
