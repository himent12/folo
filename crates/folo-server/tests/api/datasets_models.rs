//! Datasets, models, prediction (JSON/multipart), evaluation, validation, throughput, estimates, and benchmark probes.

use std::sync::Arc;

use axum::http::{StatusCode, header};
use folo_server::api::*;
use folo_server::{MockStore, RealStore, Store};
use folo_test_support::TestDir;
use serde_json::{Value, json};

use super::common::{
    Http, empty_req, get_h, get_req, hdr, multipart, png_bytes, post_req, req_h, save_model,
};

fn empty_yolo(dir: &std::path::Path) {
    std::fs::create_dir_all(dir.join("images")).unwrap();
    std::fs::create_dir_all(dir.join("labels")).unwrap();
}

// --- Datasets ---

#[tokio::test]
async fn datasets_and_images() {
    let c = Http::mock_app();
    let list = c.ds_list().await;
    assert_eq!(
        list.iter().map(|d| d.name.as_str()).collect::<Vec<_>>(),
        ["shapes-1k", "traffic-cams", "fasteners"]
    );
    assert!(list.iter().all(|d| d.stats.is_none()));
    let f = list.iter().find(|d| d.name == "fasteners").unwrap();
    assert_eq!(f.classes, ["bolt", "nut"]);

    let full = c.ds_get(&f.id).await;
    let (stats, n) = (full.stats.unwrap(), full.splits.train + full.splits.val + full.splits.test);
    assert_eq!(
        (
            stats.class_counts.iter().sum::<u64>(),
            stats.box_size_hist.counts.iter().sum::<u64>(),
            stats.boxes_per_image_hist.counts.iter().sum::<u64>()
        ),
        (stats.boxes, stats.boxes, n)
    );

    let val_uri = format!("/api/datasets/{}/images?split=val&offset=10&limit=5", f.id);
    let page: ImagePage = c.get(&val_uri).await;
    assert_eq!((page.total, page.images.len()), (full.splits.val, 5));
    assert!(page.images.iter().all(|i| i.split == Split::Val && i.width == 1920 && i.height == 1080));
    let nuts = c.ds_imgs(&f.id, "?class=1&limit=1000").await;
    assert!(nuts.images.iter().all(|i| i.boxes.iter().any(|b| b.class == 1)) && nuts.total < n);
    assert_eq!(c.get::<ImagePage>(&val_uri).await, page);
    c.err_get(&format!("/api/datasets/{}/images?split=nope", f.id), 400, "invalid_query").await;

    let img_uri = format!("/api/datasets/{}/images/{}", f.id, page.images[0].id);
    let (st, h, body) = c.send(get_h(&img_uri, header::ACCEPT_ENCODING, "gzip")).await;
    assert_eq!(
        (st, hdr(&h, header::CONTENT_TYPE), h.get(header::CONTENT_ENCODING).is_none()),
        (StatusCode::OK, "image/jpeg", true)
    );
    let etag = hdr(&h, header::ETAG).to_string();
    assert!(etag.starts_with('"') && etag.ends_with('"') && !etag.starts_with("W/"));
    assert_eq!(c.check_304(&img_uri, &etag, false).await[header::CACHE_CONTROL], h[header::CACHE_CONTROL]);
    let (sh, hh, bh) =
        c.send(req_h("HEAD", &img_uri, &[(header::IF_NONE_MATCH, &etag)], axum::body::Body::empty())).await;
    assert_eq!((sh, hdr(&hh, header::ETAG), bh.is_empty()), (StatusCode::NOT_MODIFIED, &*etag, true));
    let (so, ho, bo) = c.send(empty_req("HEAD", &img_uri)).await;
    assert_eq!(
        (
            so,
            hdr(&ho, header::ETAG),
            bo.is_empty(),
            hdr(&ho, header::CONTENT_TYPE),
            hdr(&ho, header::CONTENT_LENGTH)
        ),
        (StatusCode::OK, &*etag, true, "image/jpeg", &*body.len().to_string())
    );
    let dec = image::load_from_memory(&body).unwrap();
    assert_eq!((dec.width(), dec.height()), (1920, 1080));

    let thumb_uri = format!("{img_uri}?thumb=256");
    let (ht, thumb) = c.bytes(&thumb_uri).await;
    let tetag = hdr(&ht, header::ETAG).to_string();
    assert_ne!(tetag, etag);
    c.check_304(&thumb_uri, &tetag, false).await;
    let t = image::load_from_memory(&thumb).unwrap();
    assert_eq!((t.width(), t.height()), (256, 144));

    let syn: Dataset = c
        .created(
            "/api/datasets/synthetic",
            json!({ "name": "tiny", "images": 20, "classes": ["circle", "star"], "imgsz": 320, "seed": 4 }),
        )
        .await;
    assert_eq!(
        (syn.splits, syn.stats.unwrap().class_counts.len(), c.ds_imgs(&syn.id, "").await.total),
        (Splits { train: 16, val: 4, test: 0 }, 2, 20)
    );

    let gone = TestDir::new("gone");
    let zzz = format!("/api/datasets/{}/images/zzz", f.id);
    for (r, s, code) in [
        (get_h(&zzz, header::IF_NONE_MATCH, "*"), 404, "image_not_found"),
        (get_req("/api/datasets/ds_none"), 404, "dataset_not_found"),
        (post_req("/api/datasets/synthetic", json!({ "name": "" })), 400, "invalid_body"),
        (post_req("/api/datasets/synthetic", json!({ "images": 3 })), 422, "invalid_body"),
        (
            post_req("/api/datasets", json!({ "path": gone.join("definitely/not/here") })),
            404,
            "path_not_found",
        ),
    ] {
        c.err(r, s, code).await;
    }
    assert_eq!(
        c.err_post("/api/datasets", json!({ "path": "bccd" }), 400, "invalid_body").await.message,
        "'bccd' is not a full path"
    );

    c.del(&format!("/api/datasets/{}", syn.id)).await;
    assert_eq!(c.ds_list().await.len(), 3);
    c.err_del(&format!("/api/datasets/{}", syn.id), 404, "dataset_not_found").await;
}

#[tokio::test]
async fn real_store_disk_dataset_and_engine_checks() {
    let root = TestDir::new("real-store");
    let ds_dir = root.join("ds");
    std::fs::create_dir_all(ds_dir.join("images/train")).unwrap();
    std::fs::create_dir_all(ds_dir.join("labels/train")).unwrap();
    std::fs::write(ds_dir.join("data.yaml"), "names:\n  0: bolt\n  1: nut\n").unwrap();
    image::RgbImage::from_pixel(64, 32, image::Rgb([1, 2, 3]))
        .save(ds_dir.join("images/train/x.png"))
        .unwrap();
    std::fs::write(ds_dir.join("labels/train/x.txt"), "0 0.5 0.5 0.5 0.5\n1 0.5 0.25 0.1 0.1\n").unwrap();

    let home = root.join("home");
    let (c, _) = Http::real(home.clone());
    assert!(!c.get::<Health>("/api/health").await.mock);
    let ds: Dataset =
        c.created("/api/datasets", json!({ "path": format!(" \"{}\"", ds_dir.to_str().unwrap()) })).await;
    assert_eq!(
        (&*ds.name, ds.format, &*ds.path, ds.classes.as_slice(), ds.stats.unwrap().class_counts.as_slice()),
        (
            "ds",
            DatasetFormat::Yolo,
            &*folo_api::json::path(&ds_dir),
            &["bolt".to_string(), "nut".to_string()][..],
            &[1, 1][..]
        )
    );
    assert_eq!(c.ds_imgs(&ds.id, "").await.images[0].boxes[0].x1, 16.0);
    assert_eq!(
        hdr(&c.bytes(&format!("/api/datasets/{}/images/0", ds.id)).await.0, header::CONTENT_TYPE),
        "image/png"
    );

    assert_eq!(Http::real(home).0.ds_list().await.len(), 1);
    for (uri, body, s, code) in [
        ("/api/runs", json!({ "dataset_id": ds.id, "epochs": 0 }), 400, "invalid_config"),
        (
            "/api/predict",
            json!({ "model_id": "m_1", "dataset_id": ds.id, "image_id": "0" }),
            404,
            "model_not_found",
        ),
        (
            "/api/predict",
            json!({ "model_id": "m_1", "dataset_id": ds.id, "image_id": "9" }),
            404,
            "image_not_found",
        ),
    ] {
        c.err_post(uri, body, s, code).await;
    }
    assert!(
        c.get::<RunList>("/api/runs").await.runs.is_empty()
            && c.get::<ModelList>("/api/models").await.models.is_empty()
    );
    let sys: SystemInfo = c.get("/api/system").await;
    assert!(sys.gpus.iter().enumerate().all(|(i, g)| g.ordinal == i as u32 && !g.name.is_empty()));
    c.del(&format!("/api/datasets/{}", ds.id)).await;
    assert!(c.ds_list().await.is_empty() && ds_dir.join("images/train/x.png").exists());

    // Malformed registry is never overwritten.
    let bad = root.join("bad-home");
    empty_yolo(&root.join("bad-ds"));
    std::fs::create_dir_all(&bad).unwrap();
    std::fs::write(bad.join("datasets.json"), "{ not json").unwrap();
    let (bc, _) = Http::real(bad.clone());
    bc.err_post("/api/datasets", json!({ "path": root.join("bad-ds").to_str().unwrap() }), 500, "internal")
        .await;
    assert_eq!(std::fs::read_to_string(bad.join("datasets.json")).unwrap(), "{ not json");
}

#[tokio::test]
async fn mock_dataset_registration_naming_tombstones_and_deletion_rules() {
    let dir = TestDir::new("mock-ds-rules");
    for d in ["a", "b"] {
        empty_yolo(&dir.join(d));
    }
    let c = Http::mock_app();
    let syn = |n: &str| {
        c.post::<Dataset>("/api/datasets/synthetic", json!({ "name": n, "images": 10, "imgsz": 64 }))
    };

    // Empty classes cannot train; files=true refused for external folders; id reclaimed only by same path.
    let a = c.reg_ds(&dir.join("a")).await;
    assert!(a.classes.is_empty());
    assert!(
        c.err_post("/api/runs", json!({ "dataset_id": a.id }), 400, "invalid_config")
            .await
            .message
            .contains("no classes")
    );
    c.err_del(&format!("/api/datasets/{}?files=true", a.id), 400, "invalid_query").await;
    assert!(dir.join("a/images").is_dir());
    c.del(&format!("/api/datasets/{}", a.id)).await;
    assert_ne!(c.reg_ds(&dir.join("b")).await.id, a.id);
    assert_eq!(c.reg_ds(&dir.join("a")).await.id, a.id);

    // Duplicate synthetic names are numbered; generated sets delete with files=true unless a run is active.
    let (t1, t2) = (syn("Tiny").await, syn("Tiny").await);
    assert_eq!((&*t1.name, &*t2.name), ("Tiny", "Tiny-2"));
    c.del(&format!("/api/datasets/{}?files=true", t1.id)).await;
    let _: Run = c.post("/api/runs", json!({ "dataset_id": t2.id, "epochs": 2 })).await;
    let other = syn("b").await;
    c.err_del(&format!("/api/datasets/{}?files=true", other.id), 409, "run_active").await;
}

// --- Models, prediction, eval, val ---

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
    assert_eq!(
        (by("m_53d2").head, by("m_53d2").trained_with, by("m_53d2").precision, by("m_53d2").fused),
        (Head::O2m, None, Some(ModelPrecision::F16), Some(true))
    );
    for m in list.models.iter().filter(|m| m.trained_with.is_some()) {
        let (r, t) = (c.run_get(m.run_id.as_deref().unwrap()).await, m.trained_with.unwrap());
        assert_eq!(
            (m.head, t.amp, t.imgsz, t.epochs),
            (r.config.head, r.config.amp, r.config.imgsz, r.epochs)
        );
    }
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
    let traffic = c.ds_list().await.into_iter().find(|d| d.name == "traffic-cams").unwrap();

    let req = json!({ "model_id": model.id, "dataset_id": traffic.id, "image_id": "000010", "conf": 0.3 });
    let p: PredictResponse = c.post("/api/predict", req.clone()).await;
    assert_eq!((p.image.width, p.image.height), (1280, 720));
    assert!(
        p.boxes.iter().all(|b| b.score >= 0.3 && b.x1 <= b.x2 && b.y1 <= b.y2)
            && p.boxes.windows(2).all(|w| w[0].score >= w[1].score)
            && p.timing.total_ms > 0.0
    );
    assert_eq!(c.post::<PredictResponse>("/api/predict", req).await, p);

    let (_, jpg) = c.bytes(&format!("/api/datasets/{}/images/000003", traffic.id)).await;
    let mp = |bytes: &[u8], max_det: &str| {
        multipart(
            "/api/predict",
            &[("model_id", &model.id), ("conf", "0.1"), ("max_det", max_det)],
            &[("image", "a.jpg", Some("image/jpeg"), bytes)],
        )
    };
    let (up, up2): (PredictResponse, PredictResponse) =
        (c.ok(mp(&jpg, "300")).await, c.ok(mp(&jpg, "1")).await);
    assert_eq!(
        (up.image.width, up.image.height, up.boxes.is_empty(), up2.boxes.len(), &up2.boxes[0]),
        (1280, 720, false, 1, &up.boxes[0])
    );

    // The last image wins, even when the fields span multiple body frames.
    let repeated = multipart(
        "/api/predict",
        &[("model_id", &model.id), ("conf", "0.1"), ("max_det", "300")],
        &[("image", "first.jpg", None, b"invalid"), ("image", "last.jpg", Some("image/jpeg"), &jpg)],
    );
    assert_eq!(c.ok::<PredictResponse>(super::common::fragmented(repeated).await).await, up);

    for (r, s, code) in [
        (mp(b"", "300"), 400, "invalid_body"),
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

    // Predictions stay within the model's classes across mismatched datasets.
    let m3: Model = c.get("/api/models/m_31aa").await;
    assert_eq!(m3.classes.len(), 3);
    for i in 0..20 {
        let req = json!({ "model_id": "m_31aa", "dataset_id": "ds_7c2f", "image_id": format!("{i:06}"), "conf": 0.0 });
        for b in c.post::<PredictResponse>("/api/predict", req).await.boxes {
            assert!((b.class as usize) < m3.classes.len() && b.name == m3.classes[b.class as usize]);
        }
    }
    let req = json!({ "model_id": "m_53d1", "dataset_id": "ds_3b9d", "image_id": "000700", "conf": 0.0 });
    assert!(c.post::<PredictResponse>("/api/predict", req).await.boxes.iter().any(|b| b.name == "bolt"));
}

#[tokio::test]
async fn mock_agnostic_nms_drops_overlapping_boxes_of_other_classes() {
    let c = Http::mock_app();
    let overlap = |a: &ScoredBox, b: &ScoredBox| {
        let side = |a1: f32, a2: f32, b1: f32, b2: f32| (a2.min(b2) - a1.max(b1)).max(0.0);
        let inter = side(a.x1, a.x2, b.x1, b.x2) * side(a.y1, a.y2, b.y1, b.y2);
        let area = |b: &ScoredBox| (b.x2 - b.x1) * (b.y2 - b.y1);
        inter / (area(a) + area(b) - inter)
    };
    const IOU: f32 = 0.1;
    let mut of_another_class = 0;
    // The mock invents other boxes for each uploaded picture.
    for i in 0..20 {
        let picture = png_bytes(i, 320, 240);
        let predict = async |agnostic: &str| {
            let fields = [("model_id", "m_31aa"), ("conf", "0"), ("iou", "0.1"), ("agnostic_nms", agnostic)];
            let upload = multipart("/api/predict", &fields, &[("image", "a.png", None, &picture)]);
            c.ok::<PredictResponse>(upload).await.boxes
        };
        let (all, kept) = (predict("false").await, predict("true").await);
        for (n, b) in kept.iter().enumerate() {
            assert!(all.contains(b) && kept[..n].iter().all(|k| overlap(k, b) <= IOU), "{b:?}");
        }
        for b in all.iter().filter(|b| !kept.contains(b)) {
            let better: Vec<_> = kept.iter().filter(|k| k.score >= b.score && overlap(k, b) > IOU).collect();
            assert!(!better.is_empty(), "nothing suppresses {b:?}");
            of_another_class += usize::from(better.iter().all(|k| k.class != b.class));
        }
    }
    assert!(of_another_class > 0, "the images must have such boxes");
}

#[tokio::test]
async fn model_eval_curves_and_confusion() {
    let c = Http::mock_app();
    for m in c.get::<ModelList>("/api/models").await.models {
        let (ev, n): (ModelEval, usize) =
            (c.get(&format!("/api/models/{}/eval", m.id)).await, m.classes.len());
        assert!(ev.images > 0 && ev.pr.len() == n && ev.per_class.len() == n);
        for (i, curve) in ev.pr.iter().enumerate() {
            assert_eq!(
                (
                    curve.class as usize,
                    curve.recall.len(),
                    curve.precision.len(),
                    curve.recall[0],
                    curve.recall[100]
                ),
                (i, 101, 101, 0.0, 1.0)
            );
            assert!(
                curve.precision.iter().all(|p| (0.0..=1.0).contains(p))
                    && curve.precision.windows(2).all(|w| w[0] >= w[1])
            );
            let mean = curve.precision.iter().sum::<f32>() / 101.0;
            assert!(
                (curve.ap50 - mean).abs() < 1e-3
                    && ev.per_class[i].map50 == curve.ap50
                    && curve.ap50 > 0.2
                    && curve.ap50 < 1.0
            );
        }
        assert!(
            ev.confusion.len() == n + 1
                && ev.confusion.iter().all(|r| r.len() == n + 1)
                && ev.confusion[n][n] == 0
        );
        let (truth, diag): (u32, u32) =
            (ev.confusion[..n].iter().flatten().sum(), (0..n).map(|i| ev.confusion[i][i]).sum());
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
    assert_eq!(
        c.post::<ValReport>(
            "/api/val",
            json!({ "model_id": "m_31aa", "dataset_id": "ds_5a1e", "split": "train" })
        )
        .await
        .images,
        800
    );
    c.err_posts(
        "/api/val",
        &[
            (
                json!({ "model_id": "m_31aa", "dataset_id": "ds_5a1e", "split": "test" }),
                400,
                "invalid_dataset",
                "",
            ),
            (json!({ "model_id": "nope", "dataset_id": "ds_5a1e" }), 404, "model_not_found", ""),
            (json!({ "model_id": "m_31aa", "dataset_id": "ds_5a1e", "conf": 2.0 }), 400, "invalid_body", ""),
        ],
    )
    .await;
    let dir = TestDir::new("val-real");
    Http::real(dir.to_path_buf())
        .0
        .err_post("/api/val", json!({ "model_id": "m_1", "dataset_id": "ds_1" }), 404, "model_not_found")
        .await;
}

#[tokio::test]
async fn model_routes_support_etag_and_not_modified() {
    let c = Http::mock_app();
    for path in ["/api/models", "/api/models/m_31aa", "/api/models/m_31aa/eval"] {
        let (h, body) = c.bytes(path).await;
        let etag = hdr(&h, header::ETAG).to_string();
        assert!(
            etag.starts_with("W/\"") && etag.ends_with('"') && hdr(&h, header::CACHE_CONTROL) == "no-cache"
        );
        assert!(h.get_all(header::VARY).iter().any(|v| v == "accept-encoding") && !body.is_empty());
        assert_eq!(c.check_304(path, &etag, true).await[header::CACHE_CONTROL], "no-cache");
        let (s200, h200, b200) = c.send(get_h(path, header::IF_NONE_MATCH, "W/\"stale\"")).await;
        assert_eq!((s200, hdr(&h200, header::ETAG), b200), (StatusCode::OK, &*etag, body));
    }

    let dir = TestDir::new("models-etag-real");
    let (real, _) = Http::real(dir.to_path_buf());
    let empty_etag = hdr(&real.bytes("/api/models").await.0, header::ETAG).to_string();
    save_model(&dir, "demo", &["cat"], 64, 7, false);
    let (s2, h2, b2) = real.send(get_h("/api/models", header::IF_NONE_MATCH, &empty_etag)).await;
    assert_eq!(s2, StatusCode::OK);
    assert_ne!(hdr(&h2, header::ETAG), empty_etag);
    let list: ModelList = serde_json::from_slice(&b2).unwrap();
    assert_eq!(list.models.len(), 1);
    let uri = format!("/api/models/{}", list.models[0].id);
    let det = hdr(&real.bytes(&uri).await.0, header::ETAG).to_string();
    real.check_304(&uri, &det, false).await;
}

#[tokio::test]
async fn real_store_val_thresholds_and_predict_non_leakage() {
    let dir = TestDir::new("real-val-predict-thresholds");
    let ds_dir = dir.join("ds");
    let cfg = folo_data::synthetic::SyntheticConfig {
        images: 4,
        classes: vec!["circle".into(), "square".into()],
        imgsz: 64,
        seed: 11,
        vary_aspect: false,
        val_fraction: 0.5,
        ..Default::default()
    };
    folo_data::synthetic::write_yolo(&cfg, &ds_dir, folo_data::ImageFormat::Png).unwrap();
    save_model(&dir, "demo", &["circle", "square"], 64, 11, false);

    let store = Arc::new(RealStore::open(dir.to_path_buf()).device("cpu"));
    let c = Http::from_store(store.clone());
    let ds: Dataset =
        c.post("/api/datasets", json!({ "path": ds_dir, "name": "shapes", "format": "yolo" })).await;
    let mid = store.list_models().unwrap()[0].id.clone();
    let img_id = c.ds_imgs(&ds.id, "?limit=1").await.images[0].id.clone();

    assert!(
        c.get::<Value>("/api/health").await["features"]
            .as_array()
            .unwrap()
            .iter()
            .any(|f| f == "threshold_calibration")
    );
    let val: Value = c
        .post("/api/val", json!({ "model_id": mid, "dataset_id": ds.id, "split": "val", "imgsz": 64 }))
        .await;
    assert!(
        val["thresholds"]["global"]["best_conf"].is_f64()
            && val["thresholds"]["macro_f1"].is_f64()
            && !val["thresholds"]["per_class"].as_array().unwrap().is_empty()
    );

    let base = json!({ "model_id": mid, "dataset_id": ds.id, "image_id": img_id, "conf": 0.0 });
    let sup_req = json!({ "model_id": mid, "dataset_id": ds.id, "image_id": img_id, "conf": 0.0, "per_class_conf": { "0": 1.0, "1": 1.0 }, "conf_inclusive": true });
    assert!(c.post::<Value>("/api/predict", sup_req).await["boxes"].as_array().unwrap().is_empty());
    assert!(
        !c.post::<Value>("/api/predict", base).await["boxes"].as_array().unwrap().is_empty(),
        "leaked per_class_conf"
    );

    let img_path = std::fs::read_dir(ds_dir.join("images/val"))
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
    assert!(c.ok::<Value>(mp).await["boxes"].as_array().unwrap().is_empty());
    c.err_post(
        "/api/predict",
        json!({ "model_id": mid, "dataset_id": ds.id, "image_id": img_id, "per_class_conf": { "9": 0.5 } }),
        400,
        "invalid_config",
    )
    .await;
    store.shutdown();
}

// --- Metrics, throughput, run estimates, and benchmark probe ---

#[tokio::test]
async fn mock_model_and_run_metrics_consistency() {
    let c = Http::mock_app();
    let conf_ok = |x: Option<f32>| {
        x.is_some_and(|v| (0.001..1.0).contains(&v) && (v * 1000.0 - (v * 1000.0).round()).abs() < 1e-3)
    };
    let (mut bad, mut checked) = (Vec::new(), 0);
    for m in c.get::<ModelList>("/api/models").await.models {
        let metrics = m.metrics.unwrap();
        assert!(conf_ok(metrics.best_f1_conf), "{}: {metrics:?}", m.id);
        let rid = m.run_id.as_deref().unwrap();
        let (run, hist, ev) = (
            c.run_get(rid).await,
            c.run_metrics(rid).await,
            c.get::<ModelEval>(&format!("/api/models/{}/eval", m.id)).await,
        );
        let ds = c.ds_get(&run.config.dataset_id).await;
        assert_eq!(
            (
                ev.best_f1_conf,
                ev.dataset_id.as_deref(),
                ev.dataset_name.as_deref(),
                ev.split,
                ev.split_fallback,
                ev.confusion_conf,
                ev.confusion_iou
            ),
            (
                metrics.best_f1_conf,
                Some(&*ds.id),
                Some(&*ds.name),
                Some(Split::Val),
                None,
                Some(0.25),
                Some(0.45)
            )
        );
        let best = run.best.unwrap().epoch;
        let v = &hist.epochs.iter().find(|e| e.epoch == best).unwrap().val;
        let from_run = ModelMetrics {
            map50: v.map50,
            map50_95: v.map50_95,
            precision: v.precision,
            recall: v.recall,
            best_f1_conf: v.best_f1_conf,
        };
        if m.metrics != Some(from_run) {
            bad.push(format!("{}: stored {:?} vs {rid} epoch {best}", m.id, m.metrics));
        }
        let n = v.per_class.len() as f32;
        for (name, sum, overall) in [
            ("precision", v.per_class.iter().map(|x| x.precision).sum::<f32>(), v.precision),
            ("recall", v.per_class.iter().map(|x| x.recall).sum::<f32>(), v.recall),
            ("map50", v.per_class.iter().map(|x| x.map50).sum::<f32>(), v.map50),
            ("map50_95", v.per_class.iter().map(|x| x.map50_95).sum::<f32>(), v.map50_95),
        ] {
            let mean = sum / n;
            if (mean - overall).abs() > 1e-3 {
                bad.push(format!("{rid} epoch {best}: {name} {overall} vs {mean}"));
            }
        }
        assert_eq!(ev.per_class.len(), v.per_class.len());
        for (e, r) in ev.per_class.iter().zip(&v.per_class) {
            if (e.precision - r.precision).abs() > 0.01
                || (e.recall - r.recall).abs() > 0.01
                || (e.map50 - r.map50).abs() > 0.01
            {
                bad.push(format!("{} class {}", m.id, e.class));
            }
        }
        checked += 1;
    }
    assert!(bad.is_empty() && checked >= 5, "{}", bad.join("\n"));

    for r in c.get::<RunList>("/api/runs").await.runs {
        let hist = c.run_metrics(&r.id).await;
        assert!(
            (!hist.epochs.is_empty() || r.epoch == 0)
                && hist.epochs.iter().all(|e| conf_ok(e.val.best_f1_conf))
        );
    }
    assert!(
        serde_json::to_value(&c.run_metrics("run_1a01").await.epochs[0]).unwrap()["val"]["best_f1_conf"]
            .is_number()
    );
    let r: ValReport =
        c.post("/api/val", json!({ "model_id": "m_31aa", "dataset_id": "ds_5a1e", "conf": 0.6 })).await;
    assert!(r.val.best_f1_conf.unwrap() >= 0.6 && r.dataset_name.as_deref() == Some("shapes-1k"));
}

#[tokio::test]
async fn mock_throughput_table_labels_both_sources() {
    let c = Http::mock_app();
    let s: SystemResponse = c.get("/api/system").await;
    for f in [FEATURE_THROUGHPUT, FEATURE_RUN_ESTIMATE, FEATURE_BENCHMARK] {
        assert!(s.features.iter().any(|x| x == f), "{f}");
    }
    let raw: Value = c.get("/api/system/throughput").await;
    let t: ThroughputTable = serde_json::from_value(raw.clone()).unwrap();
    assert_eq!(
        (&*t.device, &*t.device_name, &raw["training"][0]["source"]),
        ("gpu:0", "NVIDIA GeForce RTX 4080 SUPER", &json!("measured"))
    );
    let n640 = t
        .training
        .iter()
        .find(|r| r.device == "gpu:0" && r.arch == Arch::N && r.imgsz == 640 && !r.amp)
        .unwrap();
    let m = n640.mosaic.unwrap();
    assert_eq!(
        (
            n640.source,
            n640.samples,
            n640.note.as_ref(),
            m.samples,
            n640.batch,
            n640.imgs_per_s,
            &*n640.measured_on
        ),
        (ThroughputSource::Measured, 99, None, 81, 16, m.imgs_per_s, "NVIDIA GeForce RTX 4080 SUPER")
    );
    assert!(
        m.low <= m.imgs_per_s
            && m.imgs_per_s <= m.high
            && n640.close_mosaic.is_some()
            && n640.val.is_some()
            && n640.updated.is_some()
            && n640.peak_vram_bytes.is_some_and(|b| b > 3_000_000_000)
    );

    let mut keys = std::collections::HashSet::new();
    for r in &t.training {
        assert!(keys.insert((r.device.clone(), r.arch, r.imgsz, r.amp)));
        if r.source == ThroughputSource::Reference {
            assert_eq!((r.samples, r.updated.as_ref()), (0, None));
            assert!(r.note.as_ref().is_some_and(|n| n.contains("docs/BENCHMARKS.md")));
        }
    }
    let x640 = t
        .training
        .iter()
        .find(|r| r.arch == Arch::X && r.imgsz == 640 && r.device == "gpu:0" && !r.amp)
        .unwrap();
    assert_eq!(x640.source, ThroughputSource::Reference);
    assert!(
        t.training.iter().any(|r| r.device == "cpu" && !r.amp)
            && !t.training.iter().any(|r| r.device == "cpu" && r.amp)
    );
    let inf = t.inference.iter().find(|r| r.source == ThroughputSource::Measured).unwrap();
    assert_eq!((inf.arch, inf.imgsz, inf.precision, inf.samples), (Arch::N, 640, InferPrecision::F32, 214));
    assert!(
        (inf.imgs_per_s - 1000.0 / inf.latency_ms).abs() < 0.1
            && t.inference
                .iter()
                .any(|r| r.precision == InferPrecision::F16 && r.source == ThroughputSource::Reference)
    );
    assert_eq!(c.get::<Value>("/api/system/throughput").await, raw);
}

#[tokio::test]
async fn mock_run_estimates() {
    let c = Http::mock_app();
    let est = "/api/runs/estimate";
    let e: RunEstimate = c.post(est, json!({ "dataset_id": "ds_5a1e", "epochs": 100 })).await;
    assert_eq!(
        (e.source, e.confidence, e.val_source, e.basis.exact, e.basis.samples, e.basis.updated.is_some()),
        (ThroughputSource::Measured, Confidence::High, ThroughputSource::Measured, true, 99, true)
    );
    assert_eq!((e.train_images, e.val_images, e.batches_per_epoch, e.epochs), (800, 200, 50, 100));
    assert_eq!(
        e.phases.iter().map(|p| (p.phase, p.epochs)).collect::<Vec<_>>(),
        [(PhaseKind::Mosaic, 90), (PhaseKind::CloseMosaic, 10)]
    );
    let sum: f64 = e.phases.iter().map(|p| p.epochs as f64 * p.epoch_s).sum::<f64>() + e.startup_s;
    assert!(
        (sum - e.est_total_s).abs() < 1.0
            && e.est_total_s_low < e.est_total_s
            && e.est_total_s < e.est_total_s_high
    );
    assert_eq!(
        (e.vram_source, e.est_peak_vram_bytes),
        (Some(ThroughputSource::Measured), Some(3_652_000_000))
    );

    let e: RunEstimate = c.post(est, json!({ "dataset_id": "ds_5a1e", "arch": "folo-m" })).await;
    assert_eq!(
        (e.source, e.confidence, e.basis.exact, e.basis.arch),
        (ThroughputSource::Measured, Confidence::Medium, false, Arch::S)
    );

    let e: RunEstimate =
        c.post(est, json!({ "dataset_id": "ds_5a1e", "device": "cpu", "imgsz": 320, "epochs": 10 })).await;
    let pe: Vec<_> = e.phases.iter().map(|p| p.epochs).collect();
    assert_eq!(
        (e.source, e.confidence, &*e.device, e.close_mosaic, pe),
        (ThroughputSource::Reference, Confidence::Low, "cpu", 5, vec![5, 5])
    );
    assert!(
        e.basis.note.contains("docs/BENCHMARKS.md")
            && e.est_peak_vram_bytes.is_none()
            && e.vram_source.is_none()
    );
    let cli = e.cli.unwrap();
    assert!(cli.starts_with("folo train --data ") && cli.ends_with("--epochs 10 --imgsz 320 --device cpu"));

    let other =
        c.get::<ModelList>("/api/models").await.models.into_iter().find(|m| m.arch != Arch::N).unwrap();
    let nano: RunEstimate = c.post(est, json!({ "dataset_id": "ds_5a1e", "arch": "folo-n" })).await;
    let exp: RunEstimate = c.post(est, json!({ "dataset_id": "ds_5a1e", "arch": other.arch })).await;
    assert_ne!(nano.est_total_s, exp.est_total_s);
    let fw: RunEstimate =
        c.post(est, json!({ "dataset_id": "ds_5a1e", "arch": "folo-n", "weights": other.id })).await;
    assert_eq!((fw.est_total_s, fw.basis.arch), (exp.est_total_s, exp.basis.arch));
    let wcli = fw.cli.unwrap();
    assert!(wcli.contains("--weights ") && !wcli.contains("--model "));

    c.err_posts(
        est,
        &[
            (json!({ "dataset_id": "ds_nope" }), 404, "dataset_not_found", ""),
            (json!({ "dataset_id": "ds_5a1e", "epochs": 0 }), 400, "invalid_config", ""),
            (json!({ "epochs": 3 }), 422, "invalid_body", ""),
            (
                json!({ "dataset_id": "ds_5a1e", "distill": { "teacher": "folo-n" } }),
                400,
                "invalid_config",
                "",
            ),
            (json!({ "dataset_id": "ds_5a1e", "device": "cpu", "amp": true }), 501, "not_supported", ""),
            (json!({ "dataset_id": "ds_5a1e", "device": "gpu:1" }), 404, "device_not_found", ""),
            (json!({ "dataset_id": "ds_5a1e", "augment": { "mosaic": -1.0 } }), 400, "invalid_config", ""),
            (json!({ "dataset_id": "ds_5a1e", "resume_run_id": "run_1" }), 422, "invalid_body", ""),
            (json!({ "dataset_id": "ds_5a1e", "checkpoint": "m_31aa" }), 422, "invalid_body", ""),
        ],
    )
    .await;
    for path in [est, "/api/runs"] {
        for typo in [
            json!({ "dataset_id": "ds_5a1e", "batch_size": 4 }),
            json!({ "dataset_id": "ds_5a1e", "augment": { "mosiac": 0.0 } }),
            json!({ "dataset_id": "ds_5a1e", "compute": { "connection_id": "cc_1", "offer_id": "o_1", "max_hour": 1.0 } }),
        ] {
            c.err_post(path, typo, 422, "invalid_body").await;
        }
    }
    let long = json!({ "dataset_id": "ds_5a1e", "name": "n".repeat(65) });
    let _: RunEstimate = c.post(est, long.clone()).await;
    c.err_post("/api/runs", long, 400, "invalid_config").await;
    assert_eq!(c.get::<RunList>("/api/runs").await.runs.len(), 7);

    let run: Run = c.post("/api/runs", json!({ "dataset_id": "ds_5a1e", "epochs": 3, "name": "a b" })).await;
    let cmd: CliCommand = c.get(&format!("/api/runs/{}/cli", run.id)).await;
    assert_eq!(&cmd.argv[..2], ["folo", "train"]);
    assert!(cmd.cli.ends_with("--name 'a b' --epochs 3"));
    c.err_get("/api/runs/run_nope/cli", 404, "run_not_found").await;
    assert!(c.get::<SystemResponse>("/api/system").await.features.iter().any(|f| f == FEATURE_RUN_CLI));
}

#[tokio::test]
async fn mock_benchmark_probe() {
    let c = Http::mock_app();
    let r: BenchmarkReport = c.post("/api/system/benchmark", json!({})).await;
    let tr = &r.training;
    assert_eq!(
        (tr.arch, tr.imgsz, tr.amp, tr.source, tr.samples, tr.probes),
        (Arch::N, 320, false, ThroughputSource::Measured, 1, 1)
    );
    assert!(r.train_imgs_per_s > 300.0 && r.latency_ms > 0.0 && r.predictions >= 5);
    let t: ThroughputTable = c.get("/api/system/throughput").await;
    let row = t
        .training
        .iter()
        .find(|x| x.arch == Arch::N && x.imgsz == 320 && !x.amp && x.device == "gpu:0")
        .unwrap();
    assert_eq!(row.source, ThroughputSource::Measured);
    c.err_posts(
        "/api/system/benchmark",
        &[
            (json!({ "budget_s": 0.5 }), 400, "invalid_body", ""),
            (json!({ "imgsz": 100 }), 400, "invalid_body", ""),
        ],
    )
    .await;
    let no_tc = Http::from_store(Arc::new(
        MockStore::new().with_tensor_cores(folo_server::mock::MockTensorCores::None),
    ));
    no_tc.err_post("/api/system/benchmark", json!({ "amp": true }), 501, "not_supported").await;
    let run: Run = c.post("/api/runs", json!({ "dataset_id": "ds_5a1e", "epochs": 2 })).await;
    c.err_post("/api/system/benchmark", json!({}), 409, "run_active").await;
    c.run_stop(&run.id).await;
}
