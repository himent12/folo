//! The real store's datasets: registration, synthetic generation, listing, images and thumbnails, the registry and
//! the index cache across restarts, and re-indexing when files change.

mod common;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use axum::http::{StatusCode, header};
use common::{Http, get_h, patch_json, write_shapes};
use folo_server::RealStore;
use folo_server::api::*;
use folo_test_support::TestDir;
use serde_json::{Value, json};

async fn reg(app: &Http, path: &Path) -> Dataset {
    app.post("/api/datasets", json!({ "path": path })).await
}
async fn ds_get(app: &Http, id: &str) -> Dataset {
    app.get(&format!("/api/datasets/{id}")).await
}
async fn ds_imgs(app: &Http, id: &str, q: &str) -> ImagePage {
    app.get(&format!("/api/datasets/{id}/images{q}")).await
}
async fn ds_list(app: &Http) -> Vec<Dataset> {
    app.get::<DatasetList>("/api/datasets").await.datasets
}

fn write_coco(yolo: &Path, coco: &Path, images: usize) {
    write_shapes(yolo, images, 5);
    folo_data::convert::convert(&folo_data::open(yolo).unwrap(), coco, folo_data::Format::Coco).unwrap();
}

fn write_run(home: &Path, id: &str, ds: &Dataset) {
    let dir = home.join("runs").join(id);
    std::fs::create_dir_all(&dir).unwrap();
    let run = json!({
        "run": { "id": id, "name": id, "status": "completed", "config": { "dataset_id": ds.id },
                 "created": "2026-11-01T00:00:00Z", "epoch": 1, "epochs": 1, "step": 1, "steps_per_epoch": 1,
                 "device": "cpu" },
        "dataset": { "id": ds.id, "name": ds.name, "path": ds.path, "format": ds.format },
    });
    std::fs::write(dir.join("run.json"), run.to_string()).unwrap();
}

#[tokio::test]
async fn synthetic_datasets_images_and_thumbnails() {
    let t = TestDir::new("real-synth");
    let home = t.join("home");
    let app = Http::real_recheck(&home);
    let body = json!({ "name": "Shapes Mini", "images": 12, "imgsz": 64, "classes": ["apple", "square"], "seed": 1 });
    let ds: Dataset = app.created("/api/datasets/synthetic", body.clone()).await;
    assert_eq!(
        (ds.name.as_str(), ds.format, ds.splits),
        ("Shapes Mini", DatasetFormat::Yolo, Splits { train: 10, val: 2, test: 0 })
    );
    assert!(ds.classes == ["apple", "square"] && Path::new(&ds.path) == home.join("datasets/shapes-mini"));
    let stats = ds.stats.clone().unwrap();
    assert!(stats.boxes > 0 && stats.class_counts.iter().sum::<u64>() == stats.boxes);
    let again: Dataset = app.created("/api/datasets/synthetic", body).await;
    assert!(Path::new(&again.path) == home.join("datasets/shapes-mini-2") && again.id != ds.id);

    let all = ds_imgs(&app, &ds.id, "?limit=1000").await;
    assert_eq!((all.total, all.images.len()), (12, 12));
    for im in &all.images {
        assert!((im.width, im.height) == (64, 64) && im.file.starts_with("images/"));
        for b in &im.boxes {
            assert!(0.0 <= b.x1 && b.x1 < b.x2 && b.x2 <= 64.0 && 0.0 <= b.y1 && b.y1 < b.y2 && b.y2 <= 64.0);
        }
    }
    let page = ds_imgs(&app, &ds.id, "?offset=10&limit=5").await;
    assert_eq!(
        (page.total, page.images.len(), page.images[0].id.as_str()),
        (12, 2, all.images[10].id.as_str())
    );
    let val = ds_imgs(&app, &ds.id, "?split=val").await;
    assert!(val.total == 2 && val.images.iter().all(|i| i.split == Split::Val));
    let sq = ds_imgs(&app, &ds.id, "?class=1&limit=1000").await;
    let want = all.images.iter().filter(|i| i.boxes.iter().any(|b| b.class == 1)).count() as u64;
    assert!(sq.total == want && sq.images.iter().all(|i| i.boxes.iter().any(|b| b.class == 1)));

    let id = &all.images[3].id;
    let img_uri = format!("/api/datasets/{}/images/{id}", ds.id);
    let (h, img_bytes) = app.bytes(&img_uri).await;
    let img_etag = h[header::ETAG].to_str().unwrap().to_string();
    assert!(h[header::CONTENT_TYPE] == "image/jpeg" && img_etag.starts_with('"') && img_etag.ends_with('"'));
    assert_eq!(app.check_304(&img_uri, &img_etag, false).await[header::CACHE_CONTROL], "no-cache");
    assert_eq!(image::load_from_memory(&img_bytes).unwrap().width(), 64);

    let thumb = format!("{img_uri}?thumb=32");
    let (th, bytes) = app.bytes(&thumb).await;
    let thumb_etag = th[header::ETAG].to_str().unwrap().to_string();
    assert!(th[header::CONTENT_TYPE] == "image/jpeg" && thumb_etag != img_etag);
    assert_eq!(image::load_from_memory(&bytes).unwrap().width(), 32);
    assert_eq!(std::fs::read_dir(home.join("cache/thumbs").join(&ds.id)).unwrap().count(), 1);
    assert_eq!(app.bytes(&thumb).await.1, bytes);
    app.check_304(&thumb, &thumb_etag, false).await;

    image::RgbImage::from_pixel(64, 64, image::Rgb([12, 34, 56]))
        .save(Path::new(&ds.path).join(&all.images[3].file))
        .unwrap();
    let (s200, h200, new_bytes) = app.send(get_h(&img_uri, header::IF_NONE_MATCH, &img_etag)).await;
    assert!(
        s200 == StatusCode::OK && h200[header::ETAG].to_str().unwrap() != img_etag && new_bytes != img_bytes
    );
    assert_eq!(
        image::load_from_memory(&app.bytes(&format!("{img_uri}?thumb=2048")).await.1).unwrap().width(),
        64
    );
    for bad in ["999", "abc", "03"] {
        app.err_get(&format!("/api/datasets/{}/images/{bad}", ds.id), 404, "image_not_found").await;
    }

    app.err_posts(
        "/api/datasets/synthetic",
        &[
            (
                json!({ "name": "x", "classes": ["a", "b", "c", "d", "e", "f", "g", "h", "i"] }),
                400,
                "invalid_body",
                "classes",
            ),
            (json!({ "name": "x", "classes": ["a", "a"] }), 400, "invalid_body", "twice"),
            (json!({ "name": "x", "images": 0 }), 400, "invalid_body", "images"),
            (json!({ "name": "x", "imgsz": 8 }), 400, "invalid_body", "imgsz"),
            (json!({ "name": " " }), 400, "invalid_body", "name"),
        ],
    )
    .await;
    app.err_post("/api/runs", json!({ "dataset_id": ds.id, "imgsz": 48 }), 400, "invalid_config").await;
}

#[tokio::test]
async fn registry_and_index_cache_survive_restarts_and_track_changes() {
    let t = TestDir::new("real-registry");
    let (home, data) = (t.join("home"), t.join("shapes"));
    write_shapes(&data, 10, 5);
    let app1 = Http::real_recheck(&home);
    let ds: Dataset = app1.post("/api/datasets", json!({ "path": data, "name": "mine" })).await;
    let boxes = ds.stats.unwrap().boxes;
    let cache = home.join("cache/datasets").join(format!("{}.json", ds.id));
    assert!(cache.is_file());
    let reg: Value = serde_json::from_slice(&std::fs::read(home.join("datasets.json")).unwrap()).unwrap();
    assert_eq!((reg[0]["id"].as_str(), reg[0]["name"].as_str()), (Some(ds.id.as_str()), Some("mine")));
    drop(app1);

    let stamp = std::fs::metadata(&cache).unwrap().modified().unwrap();
    let app2 = Http::real_recheck(&home);
    let list = ds_list(&app2).await;
    assert_eq!((list.len(), list[0].name.as_str(), list[0].splits.train), (1, "mine", 8));
    assert_eq!(ds_get(&app2, &ds.id).await.stats.unwrap().boxes, boxes);
    assert_eq!(std::fs::metadata(&cache).unwrap().modified().unwrap(), stamp);
    drop(app2);

    patch_json(&cache, |v| {
        v["version"] = json!(5);
        v["splits"]["test"] = json!(99);
    });
    assert_eq!(ds_get(&Http::real_recheck(&home), &ds.id).await.splits, Splits { train: 8, val: 2, test: 0 });

    let label = data.join("labels/train/000000.txt");
    let mut text = std::fs::read_to_string(&label).unwrap();
    text.push_str("0 0.5 0.5 0.123 0.321\n");
    std::fs::write(&label, &text).unwrap();
    let app3 = Http::real_recheck(&home);
    assert_eq!(ds_get(&app3, &ds.id).await.stats.unwrap().boxes, boxes + 1);

    std::fs::remove_file(data.join("images/val/000009.png")).unwrap();
    assert_eq!(ds_get(&app3, &ds.id).await.splits, Splits { train: 8, val: 1, test: 0 });
    assert_eq!(ds_imgs(&app3, &ds.id, "?split=val").await.total, 1);

    app3.del(&format!("/api/datasets/{}", ds.id)).await;
    assert!(!cache.exists() && data.join("images/train/000000.png").is_file());
    assert!(ds_list(&Http::real_recheck(&home)).await.is_empty());
    assert!(
        std::fs::read_dir(&home)
            .unwrap()
            .flatten()
            .all(|e| !e.file_name().to_string_lossy().ends_with(".tmp"))
    );
}

#[tokio::test]
async fn a_box_moved_in_place_changes_the_revision_not_the_stats() {
    let t = TestDir::new("real-revision");
    let (home, data) = (t.join("home"), t.join("shapes"));
    write_shapes(&data, 4, 5);
    let label = data.join("labels/train/000000.txt");
    let write_at = |text: &str, secs: u64| {
        std::fs::write(&label, text).unwrap();
        let at = std::time::SystemTime::UNIX_EPOCH + Duration::from_secs(secs);
        std::fs::File::options().write(true).open(&label).unwrap().set_modified(at).unwrap();
    };
    write_at("0 0.2500 0.5 0.2 0.2\n", 1_700_000_000);
    let app = Http::real_recheck(&home);
    let ds = reg(&app, &data).await;
    let before = ds_get(&app, &ds.id).await;
    assert!(before.revision.is_some() && ds_get(&app, &ds.id).await.revision == before.revision);

    write_at("0 0.7500 0.5 0.2 0.2\n", 1_700_000_060);
    let after = ds_get(&app, &ds.id).await;
    assert!(ds_imgs(&app, &ds.id, "?limit=1").await.images[0].boxes[0].x1 > 32.0);
    assert!(after.stats == before.stats && after.revision != before.revision);
    let list = ds_list(&app).await;
    assert_eq!((list[0].stats.as_ref(), list[0].revision.as_ref()), (None, None));
}

#[tokio::test]
async fn coco_folders_and_registration_errors() {
    let t = TestDir::new("real-coco");
    let (home, yolo, coco) = (t.join("home"), t.join("yolo"), t.join("coco"));
    write_coco(&yolo, &coco, 8);
    let app = Http::real_recheck(&home);
    let a = reg(&app, &yolo).await;
    let b: Dataset = app.post("/api/datasets", json!({ "path": coco, "format": "coco" })).await;
    assert_eq!((b.format, b.name.as_str(), b.splits), (DatasetFormat::Coco, "coco", a.splits));
    let (sa, sb) = (a.stats.unwrap(), b.stats.unwrap());
    assert!(b.classes == a.classes && (sa.boxes, sa.class_counts) == (sb.boxes, sb.class_counts));
    assert!(ds_imgs(&app, &b.id, "?limit=1").await.images[0].file.starts_with("images/train/"));
    assert_eq!(reg(&app, &coco.join("annotations/instances_train.json")).await.name, "coco-2");

    app.err_post("/api/datasets", json!({ "path": t.join("nope") }), 404, "path_not_found").await;
    std::fs::create_dir_all(t.join("empty")).unwrap();
    let e = app.err_post("/api/datasets", json!({ "path": t.join("empty") }), 400, "unknown_format").await;
    assert!(e.message.starts_with("could not detect a dataset") && e.hint.is_none());
    image::RgbImage::new(8, 8).save(t.join("empty/a.jpg")).unwrap();
    image::RgbImage::new(8, 8).save(t.join("empty/b.png")).unwrap();
    let e = app.err_post("/api/datasets", json!({ "path": t.join("empty") }), 400, "unknown_format").await;
    assert!(
        e.message.ends_with("has 2 images but no labels") && e.hint.unwrap().starts_with("label them first")
    );
    std::fs::write(yolo.join("data.yaml"), "train: images/train\nnc: 3\nnames: [a]\n").unwrap();
    app.err_post("/api/datasets", json!({ "path": yolo }), 400, "invalid_dataset").await;
    assert_eq!(ds_list(&app).await.len(), 3);
}

#[tokio::test]
async fn external_split_sources_are_watched() {
    let t = TestDir::new("real-external");
    let (home, shared, ds_dir) = (t.join("home"), t.join("shared"), t.join("ds"));
    write_shapes(&shared, 10, 5);
    std::fs::create_dir_all(&ds_dir).unwrap();
    let yaml = serde_json::to_string(shared.join("images/train").to_str().unwrap()).unwrap();
    std::fs::write(
        ds_dir.join("data.yaml"),
        format!("train: {yaml}\nnames: [circle, square, triangle, star, ring, cross]\n"),
    )
    .unwrap();
    let app = Http::real_recheck(&home);
    let ds = reg(&app, &ds_dir).await;
    assert_eq!(ds.splits.train, 8);
    let boxes = ds.stats.unwrap().boxes;
    assert!(Path::new(&ds_imgs(&app, &ds.id, "?limit=1").await.images[0].file).is_absolute());
    app.bytes(&format!("/api/datasets/{}/images/0?thumb=32", ds.id)).await;

    let label = shared.join("labels/train/000000.txt");
    let mut text = std::fs::read_to_string(&label).unwrap();
    text.push_str("1 0.5 0.5 0.111 0.222\n");
    std::fs::write(&label, &text).unwrap();
    assert_eq!(ds_get(&app, &ds.id).await.stats.unwrap().boxes, boxes + 1);
    text.push_str("1 0.4 0.4 0.111 0.222\n");
    std::fs::write(&label, &text).unwrap();
    assert_eq!(ds_get(&Http::real_recheck(&home), &ds.id).await.stats.unwrap().boxes, boxes + 2);
}

#[tokio::test]
async fn relative_paths_are_refused() {
    let t = TestDir::new("real-relative");
    let app = Http::real_recheck(&t.join("home"));
    for rel in ["shapes", "./shapes/data.yaml", "\"shapes\""] {
        let e = app.err_post("/api/datasets", json!({ "path": rel }), 400, "invalid_body").await;
        assert!(e.message.ends_with("is not a full path"), "{}", e.message);
    }
    assert!(ds_list(&app).await.is_empty());
}

#[tokio::test]
async fn lists_recursive_roots_and_rejected_images_are_watched() {
    let t = TestDir::new("real-sources");
    let (home, shared, ds_dir) = (t.join("home"), t.join("shared"), t.join("ds"));
    write_shapes(&shared, 10, 5);
    std::fs::create_dir_all(&ds_dir).unwrap();
    let q = |p: PathBuf| serde_json::to_string(p.to_str().unwrap()).unwrap();
    let list = shared.join("train.txt");
    let first: Vec<String> = (0..4)
        .map(|i| shared.join(format!("images/train/{i:06}.png")).to_string_lossy().into_owned())
        .collect();
    std::fs::write(&list, first.join("\n")).unwrap();
    let yaml = format!(
        "train: {}\nval: {}\nnames: [circle, square, triangle, star, ring, cross]\n",
        q(list.clone()),
        q(shared.join("images/val"))
    );
    std::fs::write(ds_dir.join("data.yaml"), yaml).unwrap();
    let app = Http::real_recheck(&home);
    let id = reg(&app, &ds_dir).await.id;
    assert_eq!(ds_get(&app, &id).await.splits, Splits { train: 4, val: 2, test: 0 });

    let mut more = first;
    more.push(shared.join("images/train/000004.png").to_string_lossy().into_owned());
    std::fs::write(&list, more.join("\n")).unwrap();
    assert_eq!(ds_get(&app, &id).await.splits.train, 5);

    std::fs::create_dir_all(shared.join("images/val/extra")).unwrap();
    std::fs::copy(shared.join("images/train/000005.png"), shared.join("images/val/extra/x.png")).unwrap();
    assert_eq!(ds_get(&app, &id).await.splits.val, 3);

    std::fs::create_dir_all(shared.join("images/val/broken")).unwrap();
    std::fs::write(shared.join("images/val/broken/y.png"), b"not a png").unwrap();
    assert_eq!(ds_get(&app, &id).await.splits.val, 3);
    std::fs::copy(shared.join("images/train/000006.png"), shared.join("images/val/broken/y.png")).unwrap();
    assert_eq!(ds_get(&app, &id).await.splits.val, 4);
    std::fs::remove_file(shared.join("images/val/broken/y.png")).unwrap();
    assert_eq!(ds_get(&Http::real_recheck(&home), &id).await.splits.val, 3);
}

#[tokio::test]
async fn a_yaml_root_created_later_is_picked_up() {
    let t = TestDir::new("real-later");
    let (home, ds_dir, later) = (t.join("home"), t.join("ds"), t.join("later"));
    write_shapes(&ds_dir, 5, 5);
    let path_s = serde_json::to_string(later.to_str().unwrap()).unwrap();
    std::fs::write(ds_dir.join("data.yaml"), format!("path: {path_s}\ntrain: images/train\nval: images/val\nnames: [circle, square, triangle, star, ring, cross]\n")).unwrap();
    let app = Http::real_recheck(&home);
    let ds = reg(&app, &ds_dir).await;
    assert_eq!(ds.splits, Splits { train: 4, val: 1, test: 0 });
    write_shapes(&later, 10, 5);
    assert_eq!(ds_get(&app, &ds.id).await.splits, Splits { train: 8, val: 2, test: 0 });
    std::fs::remove_dir_all(&later).unwrap();
    assert_eq!(ds_get(&Http::real_recheck(&home), &ds.id).await.splits, Splits { train: 4, val: 1, test: 0 });
}

#[tokio::test]
async fn files_are_relative_to_the_dataset_root() {
    let t = TestDir::new("real-root");
    let (yolo, coco) = (t.join("yolo"), t.join("coco"));
    write_coco(&yolo, &coco, 6);
    std::fs::remove_file(coco.join("images/train/000000.png")).unwrap();
    let app = Http::real_recheck(&t.join("home"));
    let json_path = coco.join("annotations/instances_train.json");
    let ds = reg(&app, &json_path).await;
    assert!(ds_imgs(&app, &ds.id, "").await.images.iter().all(|i| i.file.starts_with("images/train/")));
    let issues: IssuePage = app.get(&format!("/api/datasets/{}/issues?kind=missing_image", ds.id)).await;
    assert_eq!(issues.issues[0].file, "images/train/000000.png");
    let report = folo_data::check::check(&json_path, &Default::default()).unwrap();
    let cli = report.issues.iter().find(|i| i.kind == folo_data::check::CheckKind::MissingImage).unwrap();
    assert_eq!(folo_data::paths::relative_to(&cli.file, &report.root), issues.issues[0].file);
}

#[tokio::test]
async fn a_data_dir_inside_the_dataset_keeps_its_cache() {
    let t = TestDir::new("real-inside");
    let data = t.join("ds");
    write_shapes(&data, 6, 5);
    let home = data.join(".folo");
    let a = Http::real_recheck(&home);
    let ds = reg(&a, &data).await;
    a.bytes(&format!("/api/datasets/{}/images/0?thumb=32", ds.id)).await;
    ds_get(&a, &ds.id).await;
    drop(a);
    let cache = home.join("cache/datasets").join(format!("{}.json", ds.id));
    let stamp = std::fs::metadata(&cache).unwrap().modified().unwrap();
    assert_eq!(ds_get(&Http::real_recheck(&home), &ds.id).await.splits, ds.splits);
    assert_eq!(std::fs::metadata(&cache).unwrap().modified().unwrap(), stamp);
}

#[tokio::test]
async fn an_empty_root_folder_created_later_counts_as_a_change() {
    let t = TestDir::new("real-empty-root");
    let (home, ds_dir) = (t.join("home"), t.join("ds"));
    write_shapes(&ds_dir, 5, 5);
    std::fs::write(ds_dir.join("data.yaml"), "path: later\ntrain: images/train\nval: images/val\nnames: [circle, square, triangle, star, ring, cross]\n").unwrap();
    let app = Http::real_recheck(&home);
    let ds = reg(&app, &ds_dir).await;
    assert_eq!(ds.splits.train, 4);
    assert_eq!(ds_imgs(&app, &ds.id, "?limit=1").await.images[0].file, "images/train/000000.png");
    std::fs::create_dir_all(ds_dir.join("later")).unwrap();
    let moved = ds_imgs(&app, &ds.id, "?limit=1").await.images[0].file.clone();
    assert!(Path::new(&moved).is_absolute());
    assert_eq!(ds_imgs(&Http::real_recheck(&home), &ds.id, "?limit=1").await.images[0].file, moved);
    std::fs::remove_dir(ds_dir.join("later")).unwrap();
    assert_eq!(ds_imgs(&app, &ds.id, "?limit=1").await.images[0].file, "images/train/000000.png");
}

#[tokio::test]
async fn registering_a_folder_again_returns_the_same_dataset() {
    let t = TestDir::new("real-idem");
    let (home, data) = (t.join("home"), t.join("shapes"));
    write_shapes(&data, 6, 5);
    let store = Arc::new(RealStore::open(home.clone()).recheck_every(Duration::ZERO));
    let racers: Vec<_> = (0..4)
        .map(|i| {
            let (store, path) = (store.clone(), data.clone());
            std::thread::spawn(move || {
                use folo_server::Store;
                let path = if i % 2 == 0 { path } else { path.join("../shapes") };
                store
                    .register_dataset(RegisterDataset {
                        name: Some(format!("n{i}")),
                        path: path.to_string_lossy().into_owned(),
                        format: DatasetFormat::Auto,
                    })
                    .unwrap()
            })
        })
        .collect();
    let ids: Vec<Dataset> = racers.into_iter().map(|h| h.join().unwrap()).collect();
    assert!(ids.iter().all(|d| d.id == ids[0].id) && !ids[0].path.contains('\\'));
    drop(store);
    let a = Http::real_recheck(&home);
    let again = reg(&a, &data).await;
    assert!(again.id == ids[0].id && ds_list(&a).await.len() == 1);
    drop(a);
    write_run(&home, "run_0001", &again);
    let a = Http::real_recheck(&home);
    a.del(&format!("/api/datasets/{}", again.id)).await;
    assert_eq!(reg(&a, &data.join("../shapes")).await.id, ids[0].id);
}

#[tokio::test]
async fn a_missing_folder_stays_listed_and_can_be_unregistered() {
    let t = TestDir::new("real-moved");
    let (home, data, moved) = (t.join("home"), t.join("shapes"), t.join("shapes-moved"));
    write_shapes(&data, 6, 5);
    let app = Http::real_recheck(&home);
    let ds: Dataset = app.post("/api/datasets", json!({ "path": data, "name": "mine" })).await;
    std::fs::rename(&data, &moved).unwrap();
    for a in [app.clone(), Http::real_recheck(&home)] {
        assert_eq!(ds_list(&a).await.iter().map(|d| d.name.as_str()).collect::<Vec<_>>(), ["mine"]);
        let e = a.err_get(&format!("/api/datasets/{}", ds.id), 404, "path_not_found").await;
        assert!(e.message.starts_with("the folder of dataset 'mine' is gone"));
        assert!(e.hint.unwrap().contains("move the folder back"));
    }
    std::fs::rename(&moved, &data).unwrap();
    assert_eq!(ds_get(&app, &ds.id).await.splits, ds.splits);
    std::fs::rename(&data, &moved).unwrap();
    let app2 = Http::real_recheck(&home);
    app2.del(&format!("/api/datasets/{}", ds.id)).await;
    assert!(ds_list(&app2).await.is_empty());
}

#[tokio::test]
async fn a_sample_set_has_few_tiny_boxes() {
    let t = TestDir::new("real-synth-tiny");
    let app = Http::real_recheck(&t.join("home"));
    for imgsz in [640, 1024] {
        let req = json!({ "name": "shapes-synth", "images": 150, "imgsz": imgsz, "seed": 0 });
        let h = app.post::<Dataset>("/api/datasets/synthetic", req).await.stats.unwrap().box_size_hist;
        let total: u64 = h.counts.iter().sum();
        let tiny: u64 =
            h.counts.iter().zip(&h.edges[1..]).filter(|(_, e)| **e <= 0.05 + 1e-9).map(|(c, _)| c).sum();
        assert!((tiny as f64 / total as f64) < 0.09, "{imgsz} px: {tiny}/{total}");
    }
}

#[tokio::test]
async fn generated_datasets_can_go_with_their_files() {
    let t = TestDir::new("real-delete-files");
    let (home, outside) = (t.join("home"), t.join("mine"));
    write_shapes(&outside, 4, 5);
    let app = Http::real_recheck(&home);
    let made: Dataset = app
        .post("/api/datasets/synthetic", json!({ "name": "shapes-synth", "images": 10, "imgsz": 64 }))
        .await;
    let mine = reg(&app, &outside).await;
    let e = app.err_del(&format!("/api/datasets/{}?files=true", mine.id), 400, "invalid_query").await;
    assert!(e.message.contains("not a folder FOLO wrote") && outside.join("data.yaml").is_file());
    assert!(ds_list(&app).await.len() == 2 && Path::new(&made.path).is_dir());
    app.del(&format!("/api/datasets/{}?files=true", made.id)).await;
    assert!(!Path::new(&made.path).exists());
    assert_eq!(ds_list(&app).await.iter().map(|d| d.id.as_str()).collect::<Vec<_>>(), [mine.id.as_str()]);
}

#[tokio::test]
async fn a_registry_from_before_tombstones_loads_and_reconnects() {
    let t = TestDir::new("real-legacy-registry");
    let (home, data) = (t.join("home"), t.join("shapes"));
    write_shapes(&data, 6, 5);
    std::fs::create_dir_all(&home).unwrap();
    let legacy = json!([{ "id": "ds_0bad", "name": "old", "path": data, "format": "yolo", "created": "2026-10-01T00:00:00Z" }]);
    std::fs::write(home.join("datasets.json"), legacy.to_string()).unwrap();
    let app = Http::real_recheck(&home);
    let ds = ds_get(&app, "ds_0bad").await;
    assert_eq!((ds.name.as_str(), ds.splits.train + ds.splits.val), ("old", 6));
    drop(app);
    write_run(&home, "run_0002", &ds);
    let app = Http::real_recheck(&home);
    app.del("/api/datasets/ds_0bad").await;
    let removed: Value =
        serde_json::from_slice(&std::fs::read(home.join("datasets.removed.json")).unwrap()).unwrap();
    assert_eq!(removed[0]["id"], "ds_0bad");
    assert_eq!(reg(&app, &data).await.id, "ds_0bad");
}

#[tokio::test]
async fn a_folder_above_a_dataset_names_the_dataset_inside() {
    let t = TestDir::new("real-wrapped");
    write_shapes(&t.join("wrapped/my-set"), 6, 5);
    write_shapes(&t.join("deeper/2026/my-set"), 4, 5);
    std::fs::create_dir_all(t.join("deeper/notes")).unwrap();
    let app = Http::real_recheck(&t.join("home"));
    for (folder, inside) in [("wrapped", "wrapped/my-set"), ("deeper", "deeper/2026/my-set")] {
        let e = app.err_post("/api/datasets", json!({ "path": t.join(folder) }), 400, "unknown_format").await;
        assert!(
            e.message.ends_with("inside it holds a dataset") && e.message.replace('\\', "/").contains(inside)
        );
        assert!(e.hint.unwrap().starts_with("register '"));
    }
    assert!(ds_list(&app).await.is_empty());
}

#[tokio::test]
async fn a_damaged_registry_is_an_error_not_an_empty_list() {
    let t = TestDir::new("real-damaged-registry");
    let (home, data) = (t.join("home"), t.join("shapes"));
    write_shapes(&data, 6, 5);
    reg(&Http::real_recheck(&home), &data).await;
    let text = std::fs::read_to_string(home.join("datasets.json")).unwrap();
    let cut = &text[..text.len() / 2];
    std::fs::write(home.join("datasets.json"), cut).unwrap();
    let app = Http::real_recheck(&home);
    let e = app.err_get("/api/datasets", 500, "internal").await;
    assert!(e.message.contains("datasets.json is malformed") && e.hint.unwrap().contains("fix the JSON"));
    assert_eq!(std::fs::read_to_string(home.join("datasets.json")).unwrap(), cut);

    std::fs::write(home.join("datasets.json"), &text).unwrap();
    let e = app.err_get("/api/datasets", 500, "internal").await;
    assert!(e.message.contains("lists 1 dataset this server did not load"));
    assert!(e.hint.unwrap().contains("restart folo serve"));

    let other = t.join("other");
    write_shapes(&other, 3, 5);
    let e = app.err_post("/api/datasets", json!({ "path": other }), 500, "internal").await;
    assert!(e.hint.unwrap().contains("restart folo serve"));
    let synth = json!({ "name": "probe", "images": 1, "imgsz": 64 });
    let e = app.err_post("/api/datasets/synthetic", synth, 500, "internal").await;
    assert!(e.hint.unwrap().contains("restart folo serve"));
    assert_eq!(std::fs::read_dir(home.join("datasets")).map_or(0, |d| d.count()), 0);
    let e = app.err_get("/api/datasets", 500, "internal").await;
    assert!(e.message.contains("lists 1 dataset this server did not load"));
    assert_eq!(std::fs::read_to_string(home.join("datasets.json")).unwrap(), text);
    drop(app);

    let app = Http::real_recheck(&home);
    assert_eq!(ds_list(&app).await.len(), 1);
    reg(&app, &other).await;
    assert_eq!(ds_list(&app).await.len(), 2);
    assert!(ds_list(&Http::real_recheck(&t.join("fresh"))).await.is_empty());
}
