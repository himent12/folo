//! Datasets and their images, in mock mode and on the real store's disk.

use axum::http::{StatusCode, header};
use folo_server::api::*;
use folo_test_support::TestDir;
use serde_json::json;

use super::common::{Http, empty_req, get_h, get_req, post_req, req_h};

fn empty_yolo(dir: &std::path::Path) {
    std::fs::create_dir_all(dir.join("images")).unwrap();
    std::fs::create_dir_all(dir.join("labels")).unwrap();
}

#[tokio::test]
async fn datasets_and_images() {
    let c = Http::mock_app();
    let list: DatasetList = c.get("/api/datasets").await;
    let names: Vec<_> = list.datasets.iter().map(|d| d.name.as_str()).collect();
    assert_eq!(names, ["shapes-1k", "traffic-cams", "fasteners"]);
    assert!(list.datasets.iter().all(|d| d.stats.is_none()));
    let f = list.datasets.iter().find(|d| d.name == "fasteners").unwrap();
    assert_eq!(f.classes, ["bolt", "nut"]);

    let full: Dataset = c.get(&format!("/api/datasets/{}", f.id)).await;
    let stats = full.stats.unwrap();
    let n = full.splits.train + full.splits.val + full.splits.test;
    assert_eq!(stats.class_counts.iter().sum::<u64>(), stats.boxes);
    assert_eq!(stats.box_size_hist.counts.iter().sum::<u64>(), stats.boxes);
    assert_eq!(stats.boxes_per_image_hist.counts.iter().sum::<u64>(), n);

    let val_uri = format!("/api/datasets/{}/images?split=val&offset=10&limit=5", f.id);
    let page: ImagePage = c.get(&val_uri).await;
    assert_eq!((page.total, page.images.len()), (full.splits.val, 5));
    assert!(page.images.iter().all(|i| i.split == Split::Val && i.width == 1920 && i.height == 1080));
    let nuts: ImagePage = c.get(&format!("/api/datasets/{}/images?class=1&limit=1000", f.id)).await;
    assert!(nuts.images.iter().all(|i| i.boxes.iter().any(|b| b.class == 1)) && nuts.total < n);
    assert_eq!(c.get::<ImagePage>(&val_uri).await, page);
    c.err_get(&format!("/api/datasets/{}/images?split=nope", f.id), 400, "invalid_query").await;

    let img_uri = format!("/api/datasets/{}/images/{}", f.id, page.images[0].id);
    let (st, h, body) = c.send(get_h(&img_uri, header::ACCEPT_ENCODING, "gzip")).await;
    assert_eq!((st, h[header::CONTENT_TYPE].to_str().unwrap()), (StatusCode::OK, "image/jpeg"));
    assert!(h.get(header::CONTENT_ENCODING).is_none());
    let etag = h[header::ETAG].to_str().unwrap().to_string();
    assert!(etag.starts_with('"') && etag.ends_with('"') && !etag.starts_with("W/"));
    assert_eq!(c.check_304(&img_uri, &etag, false).await[header::CACHE_CONTROL], h[header::CACHE_CONTROL]);
    let head_304 = req_h("HEAD", &img_uri, &[(header::IF_NONE_MATCH, &etag)], axum::body::Body::empty());
    let (sh, hh, bh) = c.send(head_304).await;
    assert_eq!(
        (sh, hh[header::ETAG].to_str().unwrap(), bh.is_empty()),
        (StatusCode::NOT_MODIFIED, &*etag, true)
    );
    let (so, ho, bo) = c.send(empty_req("HEAD", &img_uri)).await;
    assert_eq!((so, ho[header::ETAG].to_str().unwrap(), bo.is_empty()), (StatusCode::OK, &*etag, true));
    assert_eq!(
        (ho[header::CONTENT_TYPE].to_str().unwrap(), ho[header::CONTENT_LENGTH].to_str().unwrap()),
        ("image/jpeg", &*body.len().to_string())
    );
    let dec = image::load_from_memory(&body).unwrap();
    assert_eq!((dec.width(), dec.height()), (1920, 1080));

    let thumb_uri = format!("{img_uri}?thumb=256");
    let (ht, thumb) = c.bytes(&thumb_uri).await;
    let tetag = ht[header::ETAG].to_str().unwrap().to_string();
    assert_ne!(tetag, etag);
    c.check_304(&thumb_uri, &tetag, false).await;
    let t = image::load_from_memory(&thumb).unwrap();
    assert_eq!((t.width(), t.height()), (256, 144));

    let syn_req =
        json!({ "name": "tiny", "images": 20, "classes": ["circle", "star"], "imgsz": 320, "seed": 4 });
    let syn: Dataset = c.created("/api/datasets/synthetic", syn_req).await;
    assert_eq!(
        (syn.splits, syn.stats.unwrap().class_counts.len()),
        (Splits { train: 16, val: 4, test: 0 }, 2)
    );
    assert_eq!(c.get::<ImagePage>(&format!("/api/datasets/{}/images", syn.id)).await.total, 20);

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
    let e = c.err_post("/api/datasets", json!({ "path": "bccd" }), 400, "invalid_body").await;
    assert_eq!(e.message, "'bccd' is not a full path");

    c.del(&format!("/api/datasets/{}", syn.id)).await;
    assert_eq!(c.get::<DatasetList>("/api/datasets").await.datasets.len(), 3);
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
    let quoted = format!(" \"{}\"", ds_dir.to_str().unwrap());
    let ds: Dataset = c.created("/api/datasets", json!({ "path": quoted })).await;
    assert_eq!(
        (&*ds.name, ds.format, &*ds.path),
        ("ds", DatasetFormat::Yolo, &*folo_api::json::path(&ds_dir))
    );
    assert_eq!(ds.classes, ["bolt", "nut"]);
    assert_eq!(ds.stats.unwrap().class_counts, [1, 1]);
    assert_eq!(
        c.get::<ImagePage>(&format!("/api/datasets/{}/images", ds.id)).await.images[0].boxes[0].x1,
        16.0
    );
    let (h, _) = c.bytes(&format!("/api/datasets/{}/images/0", ds.id)).await;
    assert_eq!(h[header::CONTENT_TYPE], "image/png");

    let (reopened, _) = Http::real(home);
    assert_eq!(reopened.get::<DatasetList>("/api/datasets").await.datasets.len(), 1);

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
    assert!(c.get::<RunList>("/api/runs").await.runs.is_empty());
    assert!(c.get::<ModelList>("/api/models").await.models.is_empty());
    let sys: SystemInfo = c.get("/api/system").await;
    assert!(sys.gpus.iter().enumerate().all(|(i, g)| g.ordinal == i as u32 && !g.name.is_empty()));

    c.del(&format!("/api/datasets/{}", ds.id)).await;
    assert!(c.get::<DatasetList>("/api/datasets").await.datasets.is_empty());
    assert!(ds_dir.join("images/train/x.png").exists());
}

#[tokio::test]
async fn datasets_without_classes_cannot_train() {
    let dir = TestDir::new("empty-ds");
    empty_yolo(&dir);
    let c = Http::mock_app();
    let ds: Dataset = c.post("/api/datasets", json!({ "path": dir.to_str().unwrap() })).await;
    assert!(ds.classes.is_empty());
    let e = c.err_post("/api/runs", json!({ "dataset_id": ds.id }), 400, "invalid_config").await;
    assert!(e.message.contains("no classes"));
}

#[tokio::test]
async fn malformed_registry_is_never_overwritten() {
    let root = TestDir::new("bad-registry");
    empty_yolo(&root.join("ds"));
    std::fs::write(root.join("datasets.json"), "{ not json").unwrap();
    let (c, _) = Http::real(root.to_path_buf());
    let body = json!({ "path": root.join("ds").to_str().unwrap() });
    c.err_post("/api/datasets", body, 500, "internal").await;
    assert_eq!(std::fs::read_to_string(root.join("datasets.json")).unwrap(), "{ not json");
}

#[tokio::test]
async fn mock_mode_deletes_a_generated_set_with_files_but_never_a_folder() {
    let dir = TestDir::new("mock-delete-files");
    empty_yolo(&dir);
    let c = Http::mock_app();
    let syn = |n: &str| {
        c.post::<Dataset>("/api/datasets/synthetic", json!({ "name": n, "images": 10, "imgsz": 64 }))
    };
    let made = syn("tiny").await;
    let disk: Dataset = c.post("/api/datasets", json!({ "path": dir.to_str().unwrap() })).await;
    c.err_del(&format!("/api/datasets/{}?files=true", disk.id), 400, "invalid_query").await;
    assert!(dir.join("images").is_dir());
    c.del(&format!("/api/datasets/{}?files=true", made.id)).await;
    let (other, trained) = (syn("b").await, syn("c").await);
    let _: Run = c.post("/api/runs", json!({ "dataset_id": trained.id, "epochs": 2 })).await;
    c.err_del(&format!("/api/datasets/{}?files=true", other.id), 409, "run_active").await;
}

#[tokio::test]
async fn mock_mode_numbers_a_sample_set_whose_name_is_taken() {
    let c = Http::mock_app();
    let body = json!({ "name": "Tiny", "images": 10, "imgsz": 64 });
    let (a, b): (Dataset, Dataset) = (
        c.post("/api/datasets/synthetic", body.clone()).await,
        c.post("/api/datasets/synthetic", body).await,
    );
    assert_eq!((&*a.name, &*b.name), ("Tiny", "Tiny-2"));
}

#[tokio::test]
async fn mock_mode_gives_a_folder_its_id_back_and_never_to_another() {
    let dir = TestDir::new("mock-ids");
    for d in ["a", "b"] {
        empty_yolo(&dir.join(d));
    }
    let c = Http::mock_app();
    let reg = |d: &str| c.post::<Dataset>("/api/datasets", json!({ "path": dir.join(d).to_str().unwrap() }));
    let a = reg("a").await;
    c.del(&format!("/api/datasets/{}", a.id)).await;
    assert_ne!(reg("b").await.id, a.id);
    assert_eq!(reg("a").await.id, a.id);
}
