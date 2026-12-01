//! Models, prediction (JSON and multipart), evaluation curves and validation.

use std::sync::Arc;

use axum::http::{StatusCode, header};
use folo_server::api::*;
use folo_server::{Options, RealStore, Server, Store};
use folo_test_support::TestDir;
use serde_json::{Value, json};

use super::common::{Http, get_h, get_req, multipart, post_req, save_model};

#[tokio::test]
async fn models() {
    let c = Http::mock_app();
    let list: ModelList = c.get("/api/models").await;
    assert!((5..=6).contains(&list.models.len()));
    let created: Vec<_> = list.models.iter().map(|m| m.created.clone()).collect();
    let mut sorted = created.clone();
    sorted.sort_by(|a, b| b.cmp(a));
    assert_eq!(created, sorted);

    let m = &list.models[0];
    assert_eq!(&c.get::<Model>(&format!("/api/models/{}", m.id)).await, m);
    let ex: ExportResult = c.post(&format!("/api/models/{}/export", m.id), json!({ "format": "onnx" })).await;
    assert!(ex.path.ends_with(".onnx") && ex.bytes > 0);
    c.err_post(&format!("/api/models/{}/export", m.id), json!({ "format": "tflite" }), 422, "invalid_body")
        .await;
    c.err_get("/api/models/m_none", 404, "model_not_found").await;

    let by = |id: &str| list.models.iter().find(|m| m.id == id).unwrap();
    assert_eq!(by("m_31ab").head, Head::O2o);
    assert_eq!(by("m_53d1").trained_with, Some(TrainedWith { amp: true, imgsz: 640, epochs: 80 }));
    assert_eq!((by("m_53d2").head, by("m_53d2").trained_with), (Head::O2m, None));
    for m in list.models.iter().filter(|m| m.trained_with.is_some()) {
        let r: Run = c.get(&format!("/api/runs/{}", m.run_id.as_deref().unwrap())).await;
        let t = m.trained_with.unwrap();
        assert_eq!(
            (m.head, t.amp, t.imgsz, t.epochs),
            (r.config.head, r.config.amp, r.config.imgsz, r.epochs)
        );
    }
    assert_eq!((by("m_53d2").precision, by("m_53d2").fused), (Some(ModelPrecision::F16), Some(true)));
    for m in list.models.iter().filter(|m| m.id != "m_53d2") {
        assert_eq!((m.precision, m.fused), (Some(ModelPrecision::F32), Some(false)));
    }
    let raw: Value = c.get("/api/models/m_53d2").await;
    assert_eq!((&raw["precision"], &raw["fused"]), (&json!("f16"), &json!(true)));
}

#[tokio::test]
async fn predict_json_and_multipart() {
    let c = Http::mock_app();
    let model = c
        .get::<ModelList>("/api/models")
        .await
        .models
        .into_iter()
        .find(|m| m.name == "traffic-s-best")
        .unwrap();
    let traffic = c
        .get::<DatasetList>("/api/datasets")
        .await
        .datasets
        .into_iter()
        .find(|d| d.name == "traffic-cams")
        .unwrap();

    let req = json!({ "model_id": model.id, "dataset_id": traffic.id, "image_id": "000010", "conf": 0.3 });
    let p: PredictResponse = c.post("/api/predict", req.clone()).await;
    assert_eq!((p.image.width, p.image.height), (1280, 720));
    assert!(p.boxes.iter().all(|b| b.score >= 0.3 && b.x1 <= b.x2 && b.y1 <= b.y2));
    assert!(p.boxes.windows(2).all(|w| w[0].score >= w[1].score) && p.timing.total_ms > 0.0);
    assert_eq!(c.post::<PredictResponse>("/api/predict", req).await, p);

    let (_, jpg) = c.bytes(&format!("/api/datasets/{}/images/000003", traffic.id)).await;
    let mp = |bytes: &[u8], max_det: &str| {
        multipart(
            "/api/predict",
            &[("model_id", &model.id), ("conf", "0.1"), ("max_det", max_det)],
            &[("image", "a.jpg", Some("image/jpeg"), bytes)],
        )
    };
    let up: PredictResponse = c.ok(mp(&jpg, "300")).await;
    assert_eq!((up.image.width, up.image.height, up.boxes.is_empty()), (1280, 720, false));
    let up2: PredictResponse = c.ok(mp(&jpg, "1")).await;
    assert_eq!((up2.boxes.len(), &up2.boxes[0]), (1, &up.boxes[0]));

    for (r, s, code) in [
        (mp(b"not an image", "300"), 422, "image_decode_failed"),
        (
            post_req(
                "/api/predict",
                json!({ "model_id": "m_none", "dataset_id": traffic.id, "image_id": "000001" }),
            ),
            404,
            "model_not_found",
        ),
        (
            post_req(
                "/api/predict",
                json!({ "model_id": model.id, "dataset_id": traffic.id, "image_id": "000001", "conf": 2 }),
            ),
            400,
            "invalid_body",
        ),
        (get_req("/api/predict/stream"), 501, "not_implemented"),
    ] {
        c.err(r, s, code).await;
    }
}

#[tokio::test]
async fn predictions_stay_within_the_model_classes() {
    let c = Http::mock_app();
    let model: Model = c.get("/api/models/m_31aa").await;
    assert_eq!(model.classes.len(), 3);
    for i in 0..20 {
        let req = json!({ "model_id": "m_31aa", "dataset_id": "ds_7c2f", "image_id": format!("{i:06}"), "conf": 0.0 });
        for b in c.post::<PredictResponse>("/api/predict", req).await.boxes {
            assert!((b.class as usize) < model.classes.len() && b.name == model.classes[b.class as usize]);
        }
    }
    let req = json!({ "model_id": "m_53d1", "dataset_id": "ds_3b9d", "image_id": "000700", "conf": 0.0 });
    assert!(c.post::<PredictResponse>("/api/predict", req).await.boxes.iter().any(|b| b.name == "bolt"));
}

#[tokio::test]
async fn model_eval_curves_and_confusion() {
    let c = Http::mock_app();
    for m in c.get::<ModelList>("/api/models").await.models {
        let ev: ModelEval = c.get(&format!("/api/models/{}/eval", m.id)).await;
        let n = m.classes.len();
        assert!(ev.images > 0 && ev.pr.len() == n && ev.per_class.len() == n);
        for (i, curve) in ev.pr.iter().enumerate() {
            assert_eq!((curve.class as usize, curve.recall.len(), curve.precision.len()), (i, 101, 101));
            assert_eq!((curve.recall[0], curve.recall[100]), (0.0, 1.0));
            assert!(curve.precision.iter().all(|p| (0.0..=1.0).contains(p)));
            assert!(curve.precision.windows(2).all(|w| w[0] >= w[1]));
            let mean = curve.precision.iter().sum::<f32>() / 101.0;
            assert!((curve.ap50 - mean).abs() < 1e-3 && ev.per_class[i].map50 == curve.ap50);
            assert!(curve.ap50 > 0.2 && curve.ap50 < 1.0);
        }
        assert!(
            ev.confusion.len() == n + 1
                && ev.confusion.iter().all(|r| r.len() == n + 1)
                && ev.confusion[n][n] == 0
        );
        let truth: u32 = ev.confusion[..n].iter().flatten().sum();
        let diag: u32 = (0..n).map(|i| ev.confusion[i][i]).sum();
        assert!(truth > 0 && diag as f32 > 0.5 * truth as f32);
        for (i, row) in ev.confusion.iter().enumerate().take(n) {
            assert!((0..n).filter(|&j| j != i).all(|j| row[i] >= row[j]));
        }
        assert_eq!(c.get::<ModelEval>(&format!("/api/models/{}/eval", m.id)).await, ev);
    }
    c.err_get("/api/models/m_none/eval", 404, "model_not_found").await;
}

#[tokio::test]
async fn val_endpoint() {
    let c = Http::mock_app();
    let req = json!({ "model_id": "m_31aa", "dataset_id": "ds_5a1e" });
    let r: ValReport = c.post("/api/val", req.clone()).await;
    assert_eq!((r.split, r.images, r.imgsz, r.val.per_class.len()), (Split::Val, 200, 640, 3));
    assert!(
        r.val.map50 > 0.0 && r.val.map50 <= 1.0 && r.val.map50_95 <= r.val.map50 && r.timing.total_s > 0.0
    );
    assert_eq!(c.post::<ValReport>("/api/val", req).await, r);
    let tr = json!({ "model_id": "m_31aa", "dataset_id": "ds_5a1e", "split": "train" });
    assert_eq!(c.post::<ValReport>("/api/val", tr).await.images, 800);
    for (body, s, code) in [
        (json!({ "model_id": "m_31aa", "dataset_id": "ds_5a1e", "split": "test" }), 400, "invalid_dataset"),
        (json!({ "model_id": "nope", "dataset_id": "ds_5a1e" }), 404, "model_not_found"),
        (json!({ "model_id": "m_31aa", "dataset_id": "ds_5a1e", "conf": 2.0 }), 400, "invalid_body"),
    ] {
        c.err_post("/api/val", body, s, code).await;
    }
    let dir = TestDir::new("val-real");
    let (real, _) = Http::real(dir.to_path_buf());
    real.err_post("/api/val", json!({ "model_id": "m_1", "dataset_id": "ds_1" }), 404, "model_not_found")
        .await;
}

#[tokio::test]
async fn model_routes_support_etag_and_not_modified() {
    let c = Http::mock_app();
    for path in ["/api/models", "/api/models/m_31aa", "/api/models/m_31aa/eval"] {
        let (h, body) = c.bytes(path).await;
        let etag = h[header::ETAG].to_str().unwrap().to_string();
        assert!(etag.starts_with("W/\"") && etag.ends_with('"') && h[header::CACHE_CONTROL] == "no-cache");
        assert!(h.get_all(header::VARY).iter().any(|v| v == "accept-encoding") && !body.is_empty());
        assert_eq!(c.check_304(path, &etag, true).await[header::CACHE_CONTROL], "no-cache");
        let (s200, h200, b200) = c.send(get_h(path, header::IF_NONE_MATCH, "W/\"stale\"")).await;
        assert_eq!((s200, h200[header::ETAG].to_str().unwrap(), b200), (StatusCode::OK, &*etag, body));
    }

    let dir = TestDir::new("models-etag-real");
    let (real, _) = Http::real(dir.to_path_buf());
    let empty_etag = real.bytes("/api/models").await.0[header::ETAG].to_str().unwrap().to_string();
    save_model(&dir, "demo", &["cat"], 64, 7, false);
    let (s2, h2, b2) = real.send(get_h("/api/models", header::IF_NONE_MATCH, &empty_etag)).await;
    assert_eq!(s2, StatusCode::OK);
    assert_ne!(h2[header::ETAG].to_str().unwrap(), empty_etag);
    let list: ModelList = serde_json::from_slice(&b2).unwrap();
    assert_eq!(list.models.len(), 1);
    let uri = format!("/api/models/{}", list.models[0].id);
    let det = real.bytes(&uri).await.0[header::ETAG].to_str().unwrap().to_string();
    real.check_304(&uri, &det, false).await;
}

#[tokio::test]
async fn real_store_val_thresholds_and_predict_non_leakage() {
    let dir = TestDir::new("real-val-predict-thresholds");
    let ds_dir = dir.join("ds");
    folo_data::synthetic::write_yolo(
        &folo_data::synthetic::SyntheticConfig {
            images: 4,
            classes: vec!["circle".into(), "square".into()],
            imgsz: 64,
            seed: 11,
            vary_aspect: false,
            val_fraction: 0.5,
            ..Default::default()
        },
        &ds_dir,
        folo_data::ImageFormat::Png,
    )
    .unwrap();
    save_model(&dir, "demo", &["circle", "square"], 64, 11, false);

    let store = Arc::new(RealStore::open(dir.to_path_buf()).device("cpu"));
    let ds = store
        .register_dataset(RegisterDataset {
            name: Some("shapes".into()),
            path: ds_dir.to_string_lossy().into_owned(),
            format: DatasetFormat::Yolo,
        })
        .unwrap();
    let mid = store.list_models().unwrap()[0].id.clone();
    let img_id = store
        .list_images(&ds.id, &folo_server::store::ImageQuery { limit: 1, ..Default::default() })
        .unwrap()
        .images[0]
        .id
        .clone();
    let c = Http(Server::new(Arc::clone(&store) as Arc<dyn Store>, Options::default()).router());

    let health: Value = c.get("/api/health").await;
    assert!(health["features"].as_array().unwrap().iter().any(|f| f == "threshold_calibration"));
    let val: Value = c
        .post("/api/val", json!({ "model_id": mid, "dataset_id": ds.id, "split": "val", "imgsz": 64 }))
        .await;
    assert!(val["thresholds"]["global"]["best_conf"].is_f64() && val["thresholds"]["macro_f1"].is_f64());
    assert!(!val["thresholds"]["per_class"].as_array().unwrap().is_empty());

    let sup: Value = c.post("/api/predict", json!({ "model_id": mid, "dataset_id": ds.id, "image_id": img_id, "conf": 0.0, "per_class_conf": { "0": 1.0, "1": 1.0 }, "conf_inclusive": true })).await;
    assert!(sup["boxes"].as_array().unwrap().is_empty());
    let unc: Value = c
        .post(
            "/api/predict",
            json!({ "model_id": mid, "dataset_id": ds.id, "image_id": img_id, "conf": 0.0 }),
        )
        .await;
    assert!(!unc["boxes"].as_array().unwrap().is_empty(), "leaked per_class_conf");

    let img_bytes = std::fs::read(
        std::fs::read_dir(ds_dir.join("images/val"))
            .unwrap()
            .map(|e| e.unwrap().path())
            .find(|p| p.is_file())
            .unwrap(),
    )
    .unwrap();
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
    assert!(c.ok::<Value>(mp).await["boxes"].as_array().unwrap().is_empty());
    let bad =
        json!({ "model_id": mid, "dataset_id": ds.id, "image_id": img_id, "per_class_conf": { "9": 0.5 } });
    c.err_post("/api/predict", bad, 400, "invalid_config").await;
    store.shutdown();
}
