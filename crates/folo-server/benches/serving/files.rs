//! Thumbnails nobody asked for yet, a full labeling job, and a dataset upload of many small files.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use folo_server::RealStore;
use folo_test_support::TestDir;

use super::{Live, dataset, encoded, photo, quantiles, register, row, timed};

/// Thumbnails that are in no cache, each asked for once.
pub fn thumbs() {
    println!("thumbs: 256 px thumbnails of 4K photos, not in the cache");
    let dir = TestDir::new("bench-serving-thumbs");
    let file = encoded(&photo(3840, 2160), image::ImageFormat::Jpeg);
    dataset(&dir.join("data"), 48, &file);
    let live = Live::start(Arc::new(RealStore::open(dir.join("home"))));
    let mut c = live.connect();
    let id = register(&mut c, &dir.join("data"));
    let get = |c: &mut super::Conn, i: usize, side: usize| {
        let t = Instant::now();
        let path = format!("/api/datasets/{id}/images/{i}?thumb={side}");
        assert_eq!(c.call("GET", &path, "", b"").status, 200);
        t.elapsed().as_secs_f64() * 1e3
    };
    row("one at a time", quantiles((0..24).map(|i| get(&mut c, i, 256)).collect()), "");
    let t = Instant::now();
    std::thread::scope(|s| {
        for w in 0..6 {
            let (live, get) = (&live, &get);
            s.spawn(move || {
                let mut c = live.connect();
                for i in 0..4 {
                    get(&mut c, 24 + w * 4 + i, 256);
                }
            });
        }
    });
    row("24 over 6 connections, all of them", [t.elapsed().as_secs_f64() * 1e3; 3], "");
    let mut walls = Vec::new();
    for side in 200..206 {
        let t = Instant::now();
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| get(&mut live.connect(), 0, side));
            }
        });
        walls.push(t.elapsed().as_secs_f64() * 1e3);
    }
    row("the same one from 8 clients at once", quantiles(walls), "");
}

const LABEL_IMAGES: usize = 10_000;

fn label_job(home: &Path) -> String {
    let id = "lb_be9c";
    let dir = home.join("label").join(id);
    std::fs::create_dir_all(&dir).unwrap();
    let boxes: Vec<_> = (0..5)
        .map(|i| {
            let x = 13.37 + i as f32 * 101.3;
            serde_json::json!({ "class": i % 3, "x1": x, "y1": x * 0.71, "x2": x + 88.8, "y2": x * 0.71 + 60.2 })
        })
        .collect();
    let images: Vec<_> = (1..=LABEL_IMAGES)
        .map(|i| {
            serde_json::json!({
                "id": i.to_string(), "file": format!("frame_{i:06}.jpg"), "external": home.join(format!("photos/frame_{i:06}.jpg")),
                "sha256": format!("{i:064x}"), "width": 1920, "height": 1080, "status": "labeled", "boxes": boxes,
                "source": "agent", "error": null,
            })
        })
        .collect();
    let job = serde_json::json!({
        "version": 1, "id": id, "name": "bench", "classes": ["a", "b", "c"], "instructions": "",
        "created": "2026-01-01T00:00:00Z", "next_image": LABEL_IMAGES + 1, "images": images, "run": null,
        "usage": folo_server::api::LabelUsage::default(), "dataset_id": null,
    });
    std::fs::write(dir.join("job.json"), job.to_string()).unwrap();
    id.into()
}

/// A labeling job with as many images as one holds.
pub fn label() {
    println!("label: a job with {LABEL_IMAGES} labeled images");
    let dir = TestDir::new("bench-serving-label");
    let id = label_job(&dir);
    let live = Live::start(Arc::new(RealStore::open(dir.to_path_buf())));
    let mut c = live.connect();
    let base = format!("/api/label/jobs/{id}");
    let mut get = |path: &str| assert_eq!(c.call("GET", path, "", b"").status, 200, "{path}");
    row("the job", timed(40, || get(&base)), "");
    row("a page of 100 images", timed(40, || get(&format!("{base}/images?limit=100&offset=5000"))), "");
    let mut i = 0;
    let edit = || {
        i += 1;
        let body = format!(r#"{{"boxes":[{{"class":1,"x1":{i}.5,"y1":20,"x2":300,"y2":200}}]}}"#);
        let path = format!("{base}/images/{}", 5000 + i);
        let a = c.call("PUT", &path, "Content-Type: application/json\r\n", body.as_bytes());
        assert_eq!(a.status, 200, "{}", String::from_utf8_lossy(&a.body));
    };
    row("saving one image's boxes", timed(20, edit), "");
    // One person draws boxes while others page through the job.
    let done = AtomicBool::new(false);
    std::thread::scope(|s| {
        s.spawn(|| {
            let mut c = live.connect();
            let body = br#"{"boxes":[{"class":1,"x1":5,"y1":20,"x2":300,"y2":200}]}"#;
            while !done.load(Ordering::Relaxed) {
                let path = format!("{base}/images/7");
                assert_eq!(c.call("PUT", &path, "Content-Type: application/json\r\n", body).status, 200);
            }
        });
        super::bystander(&live, "4 readers and an editor", &|c| {
            assert_eq!(c.call("GET", &format!("{base}/images?limit=100"), "", b"").status, 200);
        });
        done.store(true, Ordering::Relaxed);
    });
}

/// `/api/uploads` with a dataset of many small files, as a cloud run sends one to its worker.
pub fn upload() {
    const FILES: usize = 4000;
    const PART: usize = 8 * 1024 * 1024;
    println!("upload: a dataset of {FILES} images and as many label files, in parts");
    let photo = encoded(&photo(640, 480), image::ImageFormat::Jpeg);
    let mut tar = tar::Builder::new(Vec::new());
    let mut add = |name: String, bytes: &[u8]| {
        let mut h = tar::Header::new_gnu();
        h.set_size(bytes.len() as u64);
        h.set_mode(0o644);
        tar.append_data(&mut h, name, bytes).unwrap();
    };
    add("data.yaml".into(), b"train: images/train\nval: images/val\nnames: [thing]\n");
    for i in 0..FILES {
        let split = if i % 10 == 0 { "val" } else { "train" };
        add(format!("images/{split}/{i:06}.jpg"), &photo);
        add(format!("labels/{split}/{i:06}.txt"), b"0 0.5 0.5 0.2 0.2\n");
    }
    let tar = tar.into_inner().unwrap();
    let dir = TestDir::new("bench-serving-upload");
    let live = Live::start(Arc::new(RealStore::open(dir.to_path_buf())));
    let mut c = live.connect();
    let (mut parts, mut complete) = (Vec::new(), Vec::new());
    for n in 0..5 {
        let body = serde_json::json!({ "kind": "dataset", "name": format!("up{n}"), "format": "yolo" });
        let a =
            c.call("POST", "/api/uploads", "Content-Type: application/json\r\n", body.to_string().as_bytes());
        let v: serde_json::Value = serde_json::from_slice(&a.body).unwrap();
        let id = v["upload"]["id"].as_str().unwrap_or_else(|| panic!("{v}")).to_string();
        let t = Instant::now();
        for (i, part) in tar.chunks(PART).enumerate() {
            let path = format!("/api/uploads/{id}/parts/{i}");
            let a = c.call("PUT", &path, "Content-Type: application/octet-stream\r\n", part);
            assert_eq!(a.status, 200, "{}", String::from_utf8_lossy(&a.body));
        }
        parts.push(t.elapsed().as_secs_f64() * 1e3);
        let t = Instant::now();
        let a = c.call("POST", &format!("/api/uploads/{id}/complete"), "", b"");
        assert_eq!(a.status, 201, "{}", String::from_utf8_lossy(&a.body));
        complete.push(t.elapsed().as_secs_f64() * 1e3);
    }
    row("all parts", quantiles(parts), &format!("{:.1} MB", tar.len() as f64 / 1e6));
    row("complete (indexing)", quantiles(complete), "");
}
