//! Real-store datasets (registration, synthetic generation, listing, images/thumbnails, registry/cache
//! restarts, live re-indexing) and `GET /api/datasets/{id}/issues` in mock and real mode.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use axum::http::{StatusCode, header};
use folo_server::RealStore;
use folo_server::api::*;
use folo_test_support::TestDir;
use serde_json::json;

use crate::common::{
    Http, create_dangling_link, dir_names, dir_names_opt, get_h, patch_json, read_json, write_shapes,
};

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

fn count_kind(page: &IssuePage, kind: &str) -> usize {
    page.issues.iter().filter(|i| i.kind == kind).count()
}

async fn issues(app: &Http, id: &str, q: &str) -> IssuePage {
    app.get(&format!("/api/datasets/{id}/issues{q}")).await
}

fn has_issue(p: &IssuePage, kind: &str, needle: &str) -> bool {
    p.issues.iter().any(|i| i.kind == kind && i.message.contains(needle))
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

    let all = app.ds_imgs(&ds.id, "?limit=1000").await;
    assert_eq!((all.total, all.images.len()), (12, 12));
    for im in &all.images {
        assert!((im.width, im.height) == (64, 64) && im.file.starts_with("images/"));
        for b in &im.boxes {
            assert!(0.0 <= b.x1 && b.x1 < b.x2 && b.x2 <= 64.0 && 0.0 <= b.y1 && b.y1 < b.y2 && b.y2 <= 64.0);
        }
    }
    let page = app.ds_imgs(&ds.id, "?offset=10&limit=5").await;
    assert_eq!(
        (page.total, page.images.len(), page.images[0].id.as_str()),
        (12, 2, all.images[10].id.as_str())
    );
    let val = app.ds_imgs(&ds.id, "?split=val").await;
    assert!(val.total == 2 && val.images.iter().all(|i| i.split == Split::Val));
    let sq = app.ds_imgs(&ds.id, "?class=1&limit=1000").await;
    let want = all.images.iter().filter(|i| i.boxes.iter().any(|b| b.class == 1)).count() as u64;
    assert!(sq.total == want && sq.images.iter().all(|i| i.boxes.iter().any(|b| b.class == 1)));

    let img_uri = format!("/api/datasets/{}/images/{}", ds.id, all.images[3].id);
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
    assert_eq!(dir_names(&home.join("cache/thumbs").join(&ds.id)).len(), 1);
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
                json!({ "name": "x", "classes": ["a","b","c","d","e","f","g","h","i"] }),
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
    let reg = read_json(&home.join("datasets.json"));
    assert_eq!((reg[0]["id"].as_str(), reg[0]["name"].as_str()), (Some(ds.id.as_str()), Some("mine")));
    drop(app1);

    let stamp = std::fs::metadata(&cache).unwrap().modified().unwrap();
    let app2 = Http::real_recheck(&home);
    let list = app2.ds_list().await;
    assert_eq!((list.len(), list[0].name.as_str(), list[0].splits.train), (1, "mine", 8));
    assert_eq!(app2.ds_get(&ds.id).await.stats.unwrap().boxes, boxes);
    assert_eq!(std::fs::metadata(&cache).unwrap().modified().unwrap(), stamp);
    drop(app2);

    patch_json(&cache, |v| {
        v["version"] = json!(5);
        v["splits"]["test"] = json!(99);
    });
    assert_eq!(Http::real_recheck(&home).ds_get(&ds.id).await.splits, Splits { train: 8, val: 2, test: 0 });

    let label = data.join("labels/train/000000.txt");
    let mut text = std::fs::read_to_string(&label).unwrap();
    text.push_str("0 0.5 0.5 0.123 0.321\n");
    std::fs::write(&label, &text).unwrap();
    let app3 = Http::real_recheck(&home);
    assert_eq!(app3.ds_get(&ds.id).await.stats.unwrap().boxes, boxes + 1);

    std::fs::remove_file(data.join("images/val/000009.png")).unwrap();
    assert_eq!(app3.ds_get(&ds.id).await.splits, Splits { train: 8, val: 1, test: 0 });
    assert_eq!(app3.ds_imgs(&ds.id, "?split=val").await.total, 1);

    app3.del(&format!("/api/datasets/{}", ds.id)).await;
    assert!(!cache.exists() && data.join("images/train/000000.png").is_file());
    assert!(Http::real_recheck(&home).ds_list().await.is_empty());
    assert!(dir_names(&home).iter().all(|n| !n.ends_with(".tmp")));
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
    let ds = app.reg_ds(&data).await;
    let before = app.ds_get(&ds.id).await;
    assert!(before.revision.is_some() && app.ds_get(&ds.id).await.revision == before.revision);

    write_at("0 0.7500 0.5 0.2 0.2\n", 1_700_000_060);
    let after = app.ds_get(&ds.id).await;
    assert!(app.ds_imgs(&ds.id, "?limit=1").await.images[0].boxes[0].x1 > 32.0);
    assert!(after.stats == before.stats && after.revision != before.revision);
    let list = app.ds_list().await;
    assert_eq!((list[0].stats.as_ref(), list[0].revision.as_ref()), (None, None));
}

#[tokio::test]
async fn coco_folders_and_registration_errors() {
    let t = TestDir::new("real-coco");
    let (home, yolo, coco) = (t.join("home"), t.join("yolo"), t.join("coco"));
    write_coco(&yolo, &coco, 8);
    let app = Http::real_recheck(&home);
    let a = app.reg_ds(&yolo).await;
    let b: Dataset = app.post("/api/datasets", json!({ "path": coco, "format": "coco" })).await;
    assert_eq!((b.format, b.name.as_str(), b.splits), (DatasetFormat::Coco, "coco", a.splits));
    let (sa, sb) = (a.stats.unwrap(), b.stats.unwrap());
    assert!(b.classes == a.classes && (sa.boxes, sa.class_counts) == (sb.boxes, sb.class_counts));
    assert!(app.ds_imgs(&b.id, "?limit=1").await.images[0].file.starts_with("images/train/"));
    assert_eq!(app.reg_ds(&coco.join("annotations/instances_train.json")).await.name, "coco-2");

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
    assert_eq!(app.ds_list().await.len(), 3);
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
    let ds = app.reg_ds(&ds_dir).await;
    assert_eq!(ds.splits.train, 8);
    let boxes = ds.stats.unwrap().boxes;
    assert!(Path::new(&app.ds_imgs(&ds.id, "?limit=1").await.images[0].file).is_absolute());
    app.bytes(&format!("/api/datasets/{}/images/0?thumb=32", ds.id)).await;

    let label = shared.join("labels/train/000000.txt");
    let mut text = std::fs::read_to_string(&label).unwrap();
    text.push_str("1 0.5 0.5 0.111 0.222\n");
    std::fs::write(&label, &text).unwrap();
    assert_eq!(app.ds_get(&ds.id).await.stats.unwrap().boxes, boxes + 1);
    text.push_str("1 0.4 0.4 0.111 0.222\n");
    std::fs::write(&label, &text).unwrap();
    assert_eq!(Http::real_recheck(&home).ds_get(&ds.id).await.stats.unwrap().boxes, boxes + 2);
}

#[tokio::test]
async fn relative_paths_are_refused() {
    let t = TestDir::new("real-relative");
    let app = Http::real_recheck(&t.join("home"));
    for rel in ["shapes", "./shapes/data.yaml", "\"shapes\""] {
        let e = app.err_post("/api/datasets", json!({ "path": rel }), 400, "invalid_body").await;
        assert!(e.message.ends_with("is not a full path"), "{}", e.message);
    }
    assert!(app.ds_list().await.is_empty());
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
    let id = app.reg_ds(&ds_dir).await.id;
    assert_eq!(app.ds_get(&id).await.splits, Splits { train: 4, val: 2, test: 0 });

    let mut more = first;
    more.push(shared.join("images/train/000004.png").to_string_lossy().into_owned());
    std::fs::write(&list, more.join("\n")).unwrap();
    assert_eq!(app.ds_get(&id).await.splits.train, 5);

    std::fs::create_dir_all(shared.join("images/val/extra")).unwrap();
    std::fs::copy(shared.join("images/train/000005.png"), shared.join("images/val/extra/x.png")).unwrap();
    assert_eq!(app.ds_get(&id).await.splits.val, 3);

    std::fs::create_dir_all(shared.join("images/val/broken")).unwrap();
    std::fs::write(shared.join("images/val/broken/y.png"), b"not a png").unwrap();
    assert_eq!(app.ds_get(&id).await.splits.val, 3);
    std::fs::copy(shared.join("images/train/000006.png"), shared.join("images/val/broken/y.png")).unwrap();
    assert_eq!(app.ds_get(&id).await.splits.val, 4);
    std::fs::remove_file(shared.join("images/val/broken/y.png")).unwrap();
    assert_eq!(Http::real_recheck(&home).ds_get(&id).await.splits.val, 3);
}

#[tokio::test]
async fn a_yaml_root_created_later_is_picked_up() {
    let t = TestDir::new("real-later");
    let (home, ds_dir, later) = (t.join("home"), t.join("ds"), t.join("later"));
    write_shapes(&ds_dir, 5, 5);
    let path_s = serde_json::to_string(later.to_str().unwrap()).unwrap();
    std::fs::write(ds_dir.join("data.yaml"), format!("path: {path_s}\ntrain: images/train\nval: images/val\nnames: [circle, square, triangle, star, ring, cross]\n")).unwrap();
    let app = Http::real_recheck(&home);
    let ds = app.reg_ds(&ds_dir).await;
    assert_eq!(ds.splits, Splits { train: 4, val: 1, test: 0 });
    write_shapes(&later, 10, 5);
    assert_eq!(app.ds_get(&ds.id).await.splits, Splits { train: 8, val: 2, test: 0 });
    std::fs::remove_dir_all(&later).unwrap();
    assert_eq!(Http::real_recheck(&home).ds_get(&ds.id).await.splits, Splits { train: 4, val: 1, test: 0 });
}

#[tokio::test]
async fn files_are_relative_to_the_dataset_root() {
    let t = TestDir::new("real-root");
    let (yolo, coco) = (t.join("yolo"), t.join("coco"));
    write_coco(&yolo, &coco, 6);
    std::fs::remove_file(coco.join("images/train/000000.png")).unwrap();
    let app = Http::real_recheck(&t.join("home"));
    let json_path = coco.join("annotations/instances_train.json");
    let ds = app.reg_ds(&json_path).await;
    assert!(app.ds_imgs(&ds.id, "").await.images.iter().all(|i| i.file.starts_with("images/train/")));
    let page = issues(&app, &ds.id, "?kind=missing_image").await;
    assert_eq!(page.issues[0].file, "images/train/000000.png");
    let report = folo_data::check::check(&json_path, &Default::default()).unwrap();
    let cli = report.issues.iter().find(|i| i.kind == folo_data::check::CheckKind::MissingImage).unwrap();
    assert_eq!(folo_data::paths::relative_to(&cli.file, &report.root), page.issues[0].file);
}

#[tokio::test]
async fn a_data_dir_inside_the_dataset_keeps_its_cache() {
    let t = TestDir::new("real-inside");
    let data = t.join("ds");
    write_shapes(&data, 6, 5);
    let home = data.join(".folo");
    let a = Http::real_recheck(&home);
    let ds = a.reg_ds(&data).await;
    a.bytes(&format!("/api/datasets/{}/images/0?thumb=32", ds.id)).await;
    a.ds_get(&ds.id).await;
    drop(a);
    let cache = home.join("cache/datasets").join(format!("{}.json", ds.id));
    let stamp = std::fs::metadata(&cache).unwrap().modified().unwrap();
    assert_eq!(Http::real_recheck(&home).ds_get(&ds.id).await.splits, ds.splits);
    assert_eq!(std::fs::metadata(&cache).unwrap().modified().unwrap(), stamp);
}

#[tokio::test]
async fn an_empty_root_folder_created_later_counts_as_a_change() {
    let t = TestDir::new("real-empty-root");
    let (home, ds_dir) = (t.join("home"), t.join("ds"));
    write_shapes(&ds_dir, 5, 5);
    std::fs::write(ds_dir.join("data.yaml"), "path: later\ntrain: images/train\nval: images/val\nnames: [circle, square, triangle, star, ring, cross]\n").unwrap();
    let app = Http::real_recheck(&home);
    let ds = app.reg_ds(&ds_dir).await;
    assert_eq!(ds.splits.train, 4);
    assert_eq!(app.ds_imgs(&ds.id, "?limit=1").await.images[0].file, "images/train/000000.png");
    std::fs::create_dir_all(ds_dir.join("later")).unwrap();
    let moved = app.ds_imgs(&ds.id, "?limit=1").await.images[0].file.clone();
    assert!(Path::new(&moved).is_absolute());
    assert_eq!(Http::real_recheck(&home).ds_imgs(&ds.id, "?limit=1").await.images[0].file, moved);
    std::fs::remove_dir(ds_dir.join("later")).unwrap();
    assert_eq!(app.ds_imgs(&ds.id, "?limit=1").await.images[0].file, "images/train/000000.png");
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
    let again = a.reg_ds(&data).await;
    assert!(again.id == ids[0].id && a.ds_list().await.len() == 1);
    drop(a);
    write_run(&home, "run_0001", &again);
    let a = Http::real_recheck(&home);
    a.del(&format!("/api/datasets/{}", again.id)).await;
    assert_eq!(a.reg_ds(&data.join("../shapes")).await.id, ids[0].id);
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
        assert_eq!(a.ds_list().await.iter().map(|d| d.name.as_str()).collect::<Vec<_>>(), ["mine"]);
        let e = a.err_get(&format!("/api/datasets/{}", ds.id), 404, "path_not_found").await;
        assert!(e.message.starts_with("the folder of dataset 'mine' is gone"));
        assert!(e.hint.unwrap().contains("move the folder back"));
    }
    std::fs::rename(&moved, &data).unwrap();
    assert_eq!(app.ds_get(&ds.id).await.splits, ds.splits);
    std::fs::rename(&data, &moved).unwrap();
    let app2 = Http::real_recheck(&home);
    app2.del(&format!("/api/datasets/{}", ds.id)).await;
    assert!(app2.ds_list().await.is_empty());
}

#[tokio::test]
async fn a_sample_set_has_few_tiny_boxes() {
    let t = TestDir::new("real-synth-tiny");
    let app = Http::real_recheck(&t.join("home"));
    for imgsz in [640, 1024] {
        let req = json!({ "name": "shapes-synth", "images": 150, "imgsz": imgsz, "seed": 0 });
        let h = app.post::<Dataset>("/api/datasets/synthetic", req).await.stats.unwrap().box_size_hist;
        let upper = &h.edges[1..];
        assert_eq!(h.counts.len(), upper.len());
        let total: u64 = h.counts.iter().sum();
        let tiny: u64 = h.counts.iter().zip(upper).filter(|(_, e)| **e <= 0.05 + 1e-9).map(|(c, _)| c).sum();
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
    let mine = app.reg_ds(&outside).await;
    let e = app.err_del(&format!("/api/datasets/{}?files=true", mine.id), 400, "invalid_query").await;
    assert!(e.message.contains("not a folder FOLO wrote") && outside.join("data.yaml").is_file());
    assert!(app.ds_list().await.len() == 2 && Path::new(&made.path).is_dir());
    app.del(&format!("/api/datasets/{}?files=true", made.id)).await;
    assert!(!Path::new(&made.path).exists());
    assert_eq!(app.ds_list().await.iter().map(|d| d.id.as_str()).collect::<Vec<_>>(), [mine.id.as_str()]);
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
    let ds = app.ds_get("ds_0bad").await;
    assert_eq!((ds.name.as_str(), ds.splits.train + ds.splits.val), ("old", 6));
    drop(app);
    write_run(&home, "run_0002", &ds);
    let app = Http::real_recheck(&home);
    app.del("/api/datasets/ds_0bad").await;
    assert_eq!(read_json(&home.join("datasets.removed.json"))[0]["id"], "ds_0bad");
    assert_eq!(app.reg_ds(&data).await.id, "ds_0bad");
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
    assert!(app.ds_list().await.is_empty());
}

#[tokio::test]
async fn a_damaged_registry_is_an_error_not_an_empty_list() {
    let t = TestDir::new("real-damaged-registry");
    let (home, data) = (t.join("home"), t.join("shapes"));
    write_shapes(&data, 6, 5);
    Http::real_recheck(&home).reg_ds(&data).await;
    let text = std::fs::read_to_string(home.join("datasets.json")).unwrap();
    let cut = &text[..text.len() / 2];
    std::fs::write(home.join("datasets.json"), cut).unwrap();
    let app = Http::real_recheck(&home);
    let e = app.err_get("/api/datasets", 500, "internal").await;
    assert!(e.message.contains("datasets.json is malformed") && e.hint.unwrap().contains("fix the JSON"));
    assert_eq!(std::fs::read_to_string(home.join("datasets.json")).unwrap(), cut);

    std::fs::write(home.join("datasets.json"), &text).unwrap();
    let e = app.err_get("/api/datasets", 500, "internal").await;
    assert!(
        e.message.contains("lists 1 dataset this server did not load")
            && e.hint.unwrap().contains("restart folo serve")
    );

    let other = t.join("other");
    write_shapes(&other, 3, 5);
    assert!(
        app.err_post("/api/datasets", json!({ "path": other }), 500, "internal")
            .await
            .hint
            .unwrap()
            .contains("restart folo serve")
    );
    let synth = json!({ "name": "probe", "images": 1, "imgsz": 64 });
    assert!(
        app.err_post("/api/datasets/synthetic", synth, 500, "internal")
            .await
            .hint
            .unwrap()
            .contains("restart folo serve")
    );
    assert_eq!(dir_names_opt(&home.join("datasets")).len(), 0);
    assert!(
        app.err_get("/api/datasets", 500, "internal")
            .await
            .message
            .contains("lists 1 dataset this server did not load")
    );
    assert_eq!(std::fs::read_to_string(home.join("datasets.json")).unwrap(), text);
    drop(app);

    let app = Http::real_recheck(&home);
    assert_eq!(app.ds_list().await.len(), 1);
    app.reg_ds(&other).await;
    assert_eq!(app.ds_list().await.len(), 2);
    assert!(Http::real_recheck(&t.join("fresh")).ds_list().await.is_empty());
}

#[tokio::test]
async fn mock_issues_agree_with_the_stats() {
    let app = Http::mock_app();
    let list = app.ds_list().await;
    for d in &list {
        let stats = app.ds_get(&d.id).await.stats.unwrap();
        let all = issues(&app, &d.id, "?limit=1000").await;
        assert!(all.total <= 1000 || all.issues.len() == 1000);
        let empty = issues(&app, &d.id, "?kind=empty_image&limit=1000").await;
        assert_eq!(empty.total, stats.empty_images, "{}", d.name);
        assert!(empty.issues.iter().all(|i| i.severity == IssueSeverity::Info && i.line.is_none()));
        let errors = all.issues.iter().filter(|i| i.severity == IssueSeverity::Error).count() as u64;
        assert_eq!(errors, stats.broken_labels, "{}: one error per broken label file", d.name);
        for i in &all.issues {
            assert!(ISSUE_KINDS.contains(&i.kind.as_str()), "{}", i.kind);
            assert!(i.file.starts_with("images/") || i.file.starts_with("labels/"), "{}", i.file);
            assert_eq!(i.line.is_some(), i.file.starts_with("labels/"), "{i:?}");
        }
        assert_eq!(issues(&app, &d.id, "?limit=1000").await, all);
    }
    let tid = &list.iter().find(|d| d.name == "traffic-cams").unwrap().id;
    let all = issues(&app, tid, "?limit=1000").await;
    assert!(count_kind(&all, "clipped_box") + count_kind(&all, "duplicate_image") > 0, "a few warnings");
    let page = issues(&app, tid, "?offset=2&limit=3").await;
    assert_eq!((page.total, page.issues.as_slice()), (all.total, &all.issues[2..5]));
    let errors = issues(&app, tid, "?severity=error&limit=1000").await;
    assert_eq!((errors.total, &errors.counts), (3, &all.counts));
    assert!(errors.issues.iter().all(|i| i.severity == IssueSeverity::Error && i.fix.is_some()));
    assert_eq!(all.counts.error + all.counts.warning + all.counts.info, all.total);
    assert_eq!(all.counts.by_kind.values().sum::<u64>(), all.total);
    assert_eq!(
        all.counts.by_kind.get("empty_image").copied().unwrap_or(0),
        count_kind(&all, "empty_image") as u64
    );
    assert!(all.issues.iter().filter(|i| i.kind == "empty_image").all(|i| i.fix.is_none()));
    app.err_gets(&[
        (&format!("/api/datasets/{tid}/issues?kind=nope"), 400, "invalid_query"),
        (&format!("/api/datasets/{tid}/issues?severity=fatal"), 400, "invalid_query"),
        ("/api/datasets/ds_none/issues", 404, "dataset_not_found"),
    ])
    .await;
}

/// `stats.broken_labels` counts images left out for a broken label, one per broken label file, while `/issues`
/// lists every broken line.
#[tokio::test]
async fn real_broken_labels_count_the_images_left_out_not_the_lines() {
    let t = TestDir::new("issues-broken-count");
    let (home, data) = (t.join("home"), t.join("shapes"));
    write_shapes(&data, 10, 2);
    let clean = folo_data::open(&data).unwrap().split_sizes().iter().sum::<usize>() as u64;
    let three = "0 0.5 0.5 0.2 0.2\n42 0.5 0.5 0.1 0.1\n0 0.5 0.5\n0 1.5 1.5 0.2 0.2\n";
    std::fs::write(data.join("labels/train/000001.txt"), three).unwrap();
    std::fs::write(data.join("labels/train/000002.txt"), "42 0.5 0.5 0.1 0.1\n").unwrap();
    let app = Http::real_recheck(&home);
    let ds = app.reg_ds(&data).await;
    assert_eq!(ds.stats.clone().unwrap().broken_labels, 2, "two broken label files");
    assert_eq!(ds.splits.train + ds.splits.val + ds.splits.test, clean - 2);
    let errors = issues(&app, &ds.id, "?severity=error&limit=1000").await;
    let mut lines: Vec<(&str, Option<u32>)> =
        errors.issues.iter().map(|i| (i.file.as_str(), i.line)).collect();
    lines.sort();
    assert_eq!(
        lines,
        [
            ("labels/train/000001.txt", Some(2)),
            ("labels/train/000001.txt", Some(3)),
            ("labels/train/000001.txt", Some(4)),
            ("labels/train/000002.txt", Some(1)),
        ]
    );
}

#[tokio::test]
async fn real_coco_broken_labels_count_the_entries_dropped() {
    let t = TestDir::new("issues-broken-coco");
    let (home, yolo, coco) = (t.join("home"), t.join("shapes"), t.join("coco"));
    write_shapes(&yolo, 10, 2);
    let loaded = folo_data::open(&yolo).unwrap();
    let clean = loaded.split_sizes().iter().sum::<usize>() as u64;
    folo_data::convert::convert(&loaded, &coco, folo_data::Format::Coco).unwrap();
    let file = coco.join("annotations/instances_train.json");
    patch_json(&file, |v| {
        v["categories"].as_array_mut().unwrap().push(json!({}));
        v["annotations"]
            .as_array_mut()
            .unwrap()
            .push(json!({ "id": 999_999, "category_id": 0, "bbox": [1, 1, 4, 4], "area": 16, "iscrowd": 0 }));
    });
    let app = Http::real_recheck(&home);
    let ds: Dataset = app.post("/api/datasets", json!({ "path": coco, "format": "coco" })).await;
    assert_eq!(ds.stats.unwrap().broken_labels, 2, "a category and an annotation dropped");
    assert_eq!(ds.splits.train + ds.splits.val + ds.splits.test, clean, "no image left out");

    patch_json(&file, |v| {
        let (img, cat) = (v["images"][0]["id"].clone(), v["annotations"][0]["category_id"].clone());
        for (n, bbox) in [json!([1, 1, -4, 4]), json!("4 4")].into_iter().enumerate() {
            v["annotations"].as_array_mut().unwrap().push(
                json!({ "id": 999_000 + n, "image_id": img, "category_id": cat, "bbox": bbox, "area": 16, "iscrowd": 0 }),
            );
        }
    });
    let copy = t.join("coco2");
    std::fs::rename(&coco, &copy).unwrap();
    let ds: Dataset = app.post("/api/datasets", json!({ "path": copy, "format": "coco" })).await;
    assert_eq!(ds.stats.unwrap().broken_labels, 3, "one image for its two bad annotations, not two");
    assert_eq!(ds.splits.train + ds.splits.val + ds.splits.test, clean - 1);
}

#[tokio::test]
async fn real_issues_are_cached_and_refreshed() {
    let t = TestDir::new("issues-real");
    let (home, data) = (t.join("home"), t.join("shapes"));
    write_shapes(&data, 10, 2);
    std::fs::write(data.join("labels/train/000001.txt"), "0 0.5 0.5 0.2 0.2\n42 0.5 0.5 0.1 0.1\n").unwrap();
    std::fs::write(data.join("images/train/000002.png"), b"not a png").unwrap();
    std::fs::copy(data.join("images/train/000003.png"), data.join("images/train/000003b.png")).unwrap();
    let app = Http::real_recheck(&home);
    let ds = app.reg_ds(&data).await;
    let all = issues(&app, &ds.id, "?limit=1000").await;
    let find = |page: &IssuePage, kind: &str| page.issues.iter().find(|i| i.kind == kind).cloned();
    let overflow = find(&all, "class_overflow").expect("class_overflow");
    assert_eq!(
        (overflow.file.as_str(), overflow.line, overflow.severity, overflow.fix.as_deref()),
        ("labels/train/000001.txt", Some(2), IssueSeverity::Error, Some("delete line 2"))
    );
    assert_eq!(all.counts.by_kind["class_overflow"], 1);
    assert_eq!(find(&all, "corrupt_image").unwrap().file, "images/train/000002.png");
    assert_eq!(find(&all, "duplicate_image").unwrap().file, "images/train/000003b.png");
    assert_eq!(count_kind(&all, "empty_image") as u64, ds.stats.unwrap().empty_images);
    let only = issues(&app, &ds.id, "?kind=corrupt_image").await;
    assert_eq!((only.total, only.issues.len()), (1, 1));

    std::fs::write(data.join("labels/train/000001.txt"), "0 0.5 0.5 0.2 0.2\n").unwrap();
    std::fs::remove_file(data.join("images/train/000002.png")).unwrap();
    let fixed = issues(&app, &ds.id, "?limit=1000").await;
    assert!(find(&fixed, "class_overflow").is_none() && find(&fixed, "corrupt_image").is_none(), "{fixed:?}");
    drop(app);
    let app2 = Http::real_recheck(&home);
    assert_eq!(issues(&app2, &ds.id, "?limit=1000").await, fixed);
    app2.err_get("/api/datasets/ds_none/issues", 404, "dataset_not_found").await;
}

#[tokio::test]
async fn real_issues_report_and_refresh_dangling_links() {
    let t = TestDir::new("issues-dangling-link");
    let (home, data) = (t.join("home"), t.join("shapes"));
    write_shapes(&data, 10, 2);
    let guard = create_dangling_link(&data.join("images/train/dead"), &t.join("dead-target"));
    let app = Http::real_recheck(&home);
    let ds = app.reg_ds(&data).await;
    let all = issues(&app, &ds.id, "?limit=1000").await;
    let link_issue = all
        .issues
        .iter()
        .find(|i| i.file == "images/train/dead")
        .unwrap_or_else(|| panic!("expected dangling link issue in {all:?}"));
    assert_eq!((link_issue.kind.as_str(), link_issue.severity), ("other", IssueSeverity::Warning));
    assert!(link_issue.message.contains("dangling symlink"), "{link_issue:?}");

    drop(guard);
    let after = issues(&app, &ds.id, "?limit=1000").await;
    assert!(after.issues.iter().all(|i| i.file != "images/train/dead"), "{after:?}");
}

async fn external_yaml(t: &TestDir, val: &str) -> (Http, String) {
    write_shapes(&t.join("data"), 10, 2);
    std::fs::create_dir_all(t.join("cfg/nested")).unwrap();
    let yaml = t.join("cfg/nested/data.yaml");
    std::fs::write(
        &yaml,
        format!("path: ../../data\ntrain: images/train\nval: {val}\nnames: [circle, square, triangle]\n"),
    )
    .unwrap();
    let app = Http::real_recheck(&t.join("home"));
    let ds = app.reg_ds(&yaml).await;
    (app, ds.id)
}

#[tokio::test]
async fn real_issues_refresh_dangling_split_outside_manifest_and_dataset_root() {
    let t = TestDir::new("issues-dangling-split-outside");
    let dead_val = t.join("cfg/external/val_dead");
    std::fs::create_dir_all(dead_val.parent().unwrap()).unwrap();
    let guard = create_dangling_link(&dead_val, &t.join("dead-target-a"));
    let (app, id) = external_yaml(&t, "../external/val_dead").await;
    assert!(has_issue(&issues(&app, &id, "?limit=1000").await, "other", "dead-target-a"));
    drop(guard);
    assert!(!has_issue(&issues(&app, &id, "?limit=1000").await, "other", "dangling symlink"));
    let guard_b = create_dangling_link(&dead_val, &t.join("dead-target-b"));
    assert!(has_issue(&issues(&app, &id, "?limit=1000").await, "other", "dead-target-b"));
    drop(guard_b);
    let _guard_c = create_dangling_link(&dead_val, &t.join("dead-target-c"));
    assert!(has_issue(&issues(&app, &id, "?limit=1000").await, "other", "dead-target-c"));
}

#[tokio::test]
async fn real_issues_refresh_external_mirrored_label_dangling_link_for_empty_split() {
    let t = TestDir::new("issues-dangling-ext-mirror-label");
    std::fs::create_dir_all(t.join("cfg/external/images/val")).unwrap();
    std::fs::create_dir_all(t.join("cfg/external/labels/val")).unwrap();
    let dead_lbl = t.join("cfg/external/labels/val/bad.txt");
    let guard = create_dangling_link(&dead_lbl, &t.join("lbl-target-a"));
    let (app, id) = external_yaml(&t, "../external/images/val").await;
    assert!(has_issue(&issues(&app, &id, "?limit=1000").await, "broken_label", "lbl-target-a"));
    drop(guard);
    assert!(issues(&app, &id, "?limit=1000").await.issues.iter().all(|i| i.kind != "broken_label"));
    let _guard_b = create_dangling_link(&dead_lbl, &t.join("lbl-target-b"));
    assert!(has_issue(&issues(&app, &id, "?limit=1000").await, "broken_label", "lbl-target-b"));
}
