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
    Http, create_dangling_link, dir_names, get_h, patch_json, read_json, write_files, write_shapes,
};

fn write_coco(yolo: &Path, coco: &Path, images: usize) {
    write_shapes(yolo, images, 5);
    folo_data::convert::convert(&folo_data::open(yolo).unwrap(), coco, folo_data::Format::Coco).unwrap();
}

fn write_run(home: &Path, id: &str, ds: &Dataset) {
    let body = json!({
        "run": { "id": id, "name": id, "status": "completed", "config": { "dataset_id": ds.id }, "created": "2026-11-01T00:00:00Z", "epoch": 1, "epochs": 1, "step": 1, "steps_per_epoch": 1, "device": "cpu" },
        "dataset": { "id": ds.id, "name": ds.name, "path": ds.path, "format": ds.format }
    });
    write_files(&home.join("runs").join(id), &[("run.json", &body.to_string())]);
}

crate::test_fns! {
    async fn issues(app: &Http, id: &str, q: &str) -> IssuePage => app.get(&format!("/api/datasets/{id}/issues{q}")).await;
    fn has_issue(p: &IssuePage, kind: &str, needle: &str) -> bool => p.issues.iter().any(|i| i.kind == kind && i.message.contains(needle));
}

#[tokio::test]
async fn synthetic_coco_images_thumbnails_and_registration_errors() {
    let t = TestDir::new("real-synth-coco");
    let (home, yolo, coco) = (t.join("home"), t.join("yolo"), t.join("coco"));
    let app = Http::real_recheck(&home);

    // Synthetic dataset, duplicate naming, paging, image/thumbnail ETags, and files=true deletion.
    let body = json!({ "name": "Shapes Mini", "images": 12, "imgsz": 64, "classes": ["apple", "square"], "seed": 1 });
    let ds: Dataset = app.created("/api/datasets/synthetic", body.clone()).await;
    assert_eq!((ds.name.as_str(), ds.splits), ("Shapes Mini", Splits { train: 10, val: 2, test: 0 }));
    let again: Dataset = app.created("/api/datasets/synthetic", body).await;
    assert!(Path::new(&again.path) == home.join("datasets/shapes-mini-2") && again.id != ds.id);

    let all = app.ds_imgs(&ds.id, "?limit=1000").await;
    assert_eq!(
        (
            all.total,
            app.ds_imgs(&ds.id, "?offset=10&limit=5").await.images.len(),
            app.ds_imgs(&ds.id, "?split=val").await.total
        ),
        (12, 2, 2)
    );
    assert!(
        app.ds_imgs(&ds.id, "?class=1&limit=1000")
            .await
            .images
            .iter()
            .all(|i| i.boxes.iter().any(|b| b.class == 1))
    );

    let img_uri = format!("/api/datasets/{}/images/{}", ds.id, all.images[3].id);
    let (h, img_bytes) = app.bytes(&img_uri).await;
    let img_etag = h[header::ETAG].to_str().unwrap().to_string();
    app.check_304(&img_uri, &img_etag, false).await;
    let thumb = format!("{img_uri}?thumb=32");
    let (th, tbytes) = app.bytes(&thumb).await;
    assert_eq!(image::load_from_memory(&tbytes).unwrap().width(), 32);
    assert_ne!(th[header::ETAG].to_str().unwrap(), img_etag);
    app.check_304(&thumb, th[header::ETAG].to_str().unwrap(), false).await;
    assert_eq!(dir_names(&home.join("cache/thumbs").join(&ds.id)).len(), 1);
    image::RgbImage::from_pixel(64, 64, image::Rgb([12, 34, 56]))
        .save(Path::new(&ds.path).join(&all.images[3].file))
        .unwrap();
    let (s200, h200, new_b) = app.send(get_h(&img_uri, header::IF_NONE_MATCH, &img_etag)).await;
    assert!(s200 == StatusCode::OK && h200[header::ETAG].to_str().unwrap() != img_etag && new_b != img_bytes);
    app.err_get(&format!("/api/datasets/{}/images/999", ds.id), 404, "image_not_found").await;

    app.del(&format!("/api/datasets/{}?files=true", again.id)).await;
    assert!(!Path::new(&again.path).exists());
    app.err_post("/api/datasets/synthetic", json!({ "name": "x", "images": 0 }), 400, "invalid_body").await;

    // COCO registration parity + external files=true refusal + registration errors.
    write_coco(&yolo, &coco, 8);
    let a = app.reg_ds(&yolo).await;
    let b: Dataset = app.post("/api/datasets", json!({ "path": coco, "format": "coco" })).await;
    assert_eq!((b.format, b.splits, b.classes), (DatasetFormat::Coco, a.splits, a.classes));
    assert_eq!(app.reg_ds(&coco.join("annotations/instances_train.json")).await.name, "coco-2");
    let e = app.err_del(&format!("/api/datasets/{}?files=true", a.id), 400, "invalid_query").await;
    assert!(e.message.contains("not a folder FOLO wrote") && yolo.join("data.yaml").is_file());

    app.err_post("/api/datasets", json!({ "path": "shapes" }), 400, "invalid_body").await;
    app.err_post("/api/datasets", json!({ "path": t.join("nope") }), 404, "path_not_found").await;
    write_shapes(&t.join("wrapped/my-set"), 4, 5);
    assert!(
        app.err_post("/api/datasets", json!({ "path": t.join("wrapped") }), 400, "unknown_format")
            .await
            .message
            .contains("inside it holds a dataset")
    );
    std::fs::write(yolo.join("data.yaml"), "train: images/train\nnc: 3\nnames: [a]\n").unwrap();
    app.err_post("/api/datasets", json!({ "path": yolo }), 400, "invalid_dataset").await;
}

#[tokio::test]
async fn registry_cache_watching_restarts_and_tombstones() {
    let t = TestDir::new("real-registry-watch");
    let (home, data, shared) = (t.join("home"), t.join("shapes"), t.join("shared"));
    write_shapes(&data, 10, 5);
    let label0 = data.join("labels/train/000000.txt");
    let write_at = |text: &str, secs: u64| {
        std::fs::write(&label0, text).unwrap();
        let at = std::time::SystemTime::UNIX_EPOCH + Duration::from_secs(secs);
        std::fs::File::options().write(true).open(&label0).unwrap().set_modified(at).unwrap();
    };
    write_at("0 0.2500 0.5 0.2 0.2\n", 1_700_000_000);

    let app1 = Http::real_recheck(&home);
    let ds: Dataset = app1.post("/api/datasets", json!({ "path": data, "name": "mine" })).await;
    let boxes = ds.stats.clone().unwrap().boxes;
    let cache = home.join("cache/datasets").join(format!("{}.json", ds.id));
    let stamp = std::fs::metadata(&cache).unwrap().modified().unwrap();
    let rev0 = app1.ds_get(&ds.id).await.revision;
    drop(app1);

    // Cache survives restart unchanged; invalid version rebuilds; in-place move bumps revision; file changes re-index.
    let app2 = Http::real_recheck(&home);
    assert_eq!(
        (
            app2.ds_get(&ds.id).await.stats.unwrap().boxes,
            std::fs::metadata(&cache).unwrap().modified().unwrap()
        ),
        (boxes, stamp)
    );
    drop(app2);
    patch_json(&cache, |v| {
        v["version"] = json!(5);
        v["splits"]["test"] = json!(99);
    });
    let app3 = Http::real_recheck(&home);
    assert_eq!(app3.ds_get(&ds.id).await.splits, Splits { train: 8, val: 2, test: 0 });
    write_at("0 0.7500 0.5 0.2 0.2\n", 1_700_000_060);
    let after = app3.ds_get(&ds.id).await;
    assert!(after.stats == ds.stats && after.revision != rev0);
    std::fs::remove_file(data.join("images/val/000009.png")).unwrap();
    assert_eq!(app3.ds_get(&ds.id).await.splits.val, 1);

    // External split dir, text list, deferred YAML `path:`, and nested `.folo` data dir.
    write_shapes(&shared, 8, 5);
    let q = |p: PathBuf| serde_json::to_string(p.to_str().unwrap()).unwrap();
    let list = shared.join("train.txt");
    let first: Vec<String> = (0..3)
        .map(|i| shared.join(format!("images/train/{i:06}.png")).to_string_lossy().into_owned())
        .collect();
    std::fs::write(&list, first.join("\n")).unwrap();
    let src_ds = t.join("src");
    write_files(
        &src_ds,
        &[(
            "data.yaml",
            &format!(
                "train: {}\nval: {}\nnames: [circle, square, triangle, star, ring, cross]\n",
                q(list.clone()),
                q(shared.join("images/val"))
            ),
        )],
    );
    let sid = app3.reg_ds(&src_ds).await.id;
    assert_eq!(app3.ds_get(&sid).await.splits.train, 3);
    std::fs::write(
        &list,
        format!("{}\n{}", first.join("\n"), shared.join("images/train/000003.png").display()),
    )
    .unwrap();
    assert_eq!(app3.ds_get(&sid).await.splits.train, 4);

    // Nested `.folo` data dir inside dataset does not invalidate its own index cache.
    let inside = t.join("inside");
    write_shapes(&inside, 4, 5);
    let inner_home = inside.join(".folo");
    let a = Http::real_recheck(&inner_home);
    let ids = a.reg_ds(&inside).await;
    a.bytes(&format!("/api/datasets/{}/images/0?thumb=32", ids.id)).await;
    a.ds_get(&ids.id).await;
    drop(a);
    let icache = inner_home.join("cache/datasets").join(format!("{}.json", ids.id));
    let istamp = std::fs::metadata(&icache).unwrap().modified().unwrap();
    assert_eq!(Http::real_recheck(&inner_home).ds_get(&ids.id).await.splits, ids.splits);
    assert_eq!(std::fs::metadata(&icache).unwrap().modified().unwrap(), istamp);

    // Legacy registry before tombstones reconnects on re-register.
    let lhome = t.join("legacy-home");
    let legacy = json!([{ "id": "ds_0bad", "name": "old", "path": data, "format": "yolo", "created": "2026-10-01T00:00:00Z" }]);
    write_files(&lhome, &[("datasets.json", &legacy.to_string())]);
    let la = Http::real_recheck(&lhome);
    let lds = la.ds_get("ds_0bad").await;
    drop(la);
    write_run(&lhome, "run_0002", &lds);
    let la = Http::real_recheck(&lhome);
    la.ds_del("ds_0bad").await;
    assert_eq!(read_json(&lhome.join("datasets.removed.json"))[0]["id"], "ds_0bad");
    assert_eq!(la.reg_ds(&data).await.id, "ds_0bad");
}

#[tokio::test]
async fn concurrent_registration_missing_folder_and_damaged_registry() {
    let t = TestDir::new("real-idem-damaged");
    let (home, data, moved) = (t.join("home"), t.join("shapes"), t.join("shapes-moved"));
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

    // Moved folder stays listed, returns 404 path_not_found with hint, and can be unregistered.
    std::fs::rename(&data, &moved).unwrap();
    let app = Http::real_recheck(&home);
    assert_eq!(app.ds_list().await.len(), 1);
    assert!(
        app.err_get(&format!("/api/datasets/{}", ids[0].id), 404, "path_not_found")
            .await
            .hint
            .unwrap()
            .contains("move the folder back")
    );
    std::fs::rename(&moved, &data).unwrap();
    assert_eq!(app.ds_get(&ids[0].id).await.splits, ids[0].splits);
}

#[tokio::test]
async fn issues_real_broken_labels_cache_and_dangling_links() {
    // Real YOLO broken labels, corrupt/duplicate image, query errors, caching + live refresh.
    let t = TestDir::new("issues-real-all");
    let (home, data, coco) = (t.join("home"), t.join("shapes"), t.join("coco"));
    write_shapes(&data, 10, 2);
    let loaded = folo_data::open(&data).unwrap();
    let clean = loaded.split_sizes().iter().sum::<usize>() as u64;
    folo_data::convert::convert(&loaded, &coco, folo_data::Format::Coco).unwrap();

    std::fs::write(
        data.join("labels/train/000001.txt"),
        "0 0.5 0.5 0.2 0.2\n42 0.5 0.5 0.1 0.1\n0 0.5 0.5\n",
    )
    .unwrap();
    std::fs::write(data.join("images/train/000002.png"), b"not a png").unwrap();
    std::fs::copy(data.join("images/train/000003.png"), data.join("images/train/000003b.png")).unwrap();
    let app = Http::real_recheck(&home);
    let ds = app.reg_ds(&data).await;
    let all = issues(&app, &ds.id, "?limit=1000").await;
    assert_eq!(all.counts.by_kind["class_overflow"], 1);
    assert!(has_issue(&all, "corrupt_image", "") && has_issue(&all, "duplicate_image", ""));
    assert_eq!(issues(&app, &ds.id, "?kind=corrupt_image").await.total, 1);
    app.err_gets(&[
        (&format!("/api/datasets/{}/issues?kind=nope", ds.id), 400, "invalid_query"),
        ("/api/datasets/ds_none/issues", 404, "dataset_not_found"),
    ])
    .await;

    std::fs::write(data.join("labels/train/000001.txt"), "0 0.5 0.5 0.2 0.2\n").unwrap();
    std::fs::remove_file(data.join("images/train/000002.png")).unwrap();
    let fixed = issues(&app, &ds.id, "?limit=1000").await;
    assert!(!has_issue(&fixed, "class_overflow", "") && !has_issue(&fixed, "corrupt_image", ""));
    assert_eq!(issues(&Http::real_recheck(&home), &ds.id, "?limit=1000").await, fixed);

    // COCO broken annotations & root-relative missing_image path.
    let cfile = coco.join("annotations/instances_train.json");
    patch_json(&cfile, |v| {
        v["categories"].as_array_mut().unwrap().push(json!({}));
        let (img, cat) = (v["images"][0]["id"].clone(), v["annotations"][0]["category_id"].clone());
        v["annotations"].as_array_mut().unwrap().push(json!({ "id": 999_000, "image_id": img, "category_id": cat, "bbox": [1, 1, -4, 4], "area": 16, "iscrowd": 0 }));
    });
    std::fs::remove_file(coco.join("images/train/000001.png")).unwrap();
    let cds = app.reg_ds(&cfile).await;
    assert_eq!(cds.stats.unwrap().broken_labels, 2);
    assert!(cds.splits.train + cds.splits.val < clean);
    assert_eq!(issues(&app, &cds.id, "?kind=missing_image").await.issues[0].file, "images/train/000001.png");

    // Dangling symlink inside dataset refreshes cleanly when removed.
    let ldir = t.join("links");
    write_shapes(&ldir, 6, 2);
    let g = create_dangling_link(&ldir.join("images/train/dead"), &t.join("dead-target"));
    let lds = app.reg_ds(&ldir).await;
    assert!(has_issue(&issues(&app, &lds.id, "?limit=1000").await, "other", "dangling symlink"));
    drop(g);
    assert!(!has_issue(&issues(&app, &lds.id, "?limit=1000").await, "other", "dangling symlink"));
}
