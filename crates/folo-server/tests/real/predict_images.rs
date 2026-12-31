//! Uploaded images of `POST /api/predict`: each answer is about its own image, whatever the server decoded before or
//! decodes at the same time, with models of every task.

use std::path::Path;
use std::sync::Arc;

use folo_data::{Image, ImageFormat};
use folo_server::api::*;
use folo_test_support::TestDir;
use serde_json::Value;

use super::common::{Http, multipart};
use super::predict_tasks::*;

/// A task's name, a function that writes a model of it, and fields for its requests.
type Task = (&'static str, fn(&Path), &'static [(&'static str, &'static str)]);

/// Coloured tiles, others for every `seed`.
fn tiles(width: u32, height: u32, seed: u64) -> Image {
    let mut rng = folo_data::Rng::new(seed);
    let mut img = Image::new(width, height, [90, 120, 60]);
    for y in (0..height).step_by(50) {
        for x in (0..width).step_by(50) {
            let colour = [0; 3].map(|_: u8| rng.below(256) as u8);
            let (x, y) = (i64::from(x), i64::from(y));
            img.fill_rect(x, y, x + 50, y + 50, colour);
        }
    }
    img
}

/// What a model found in the image `file`.
async fn found(c: &Http, model: &str, fields: &[(&str, &str)], file: &[u8]) -> Value {
    let fields = [&[("model_id", model)], fields].concat();
    let image = [("image", "image", None, file)];
    let mut r: Value = c.ok(multipart("/api/predict", &fields, &image)).await;
    let r = r.as_object_mut().unwrap();
    ["boxes", "masks", "keypoints", "obb", "probs"].iter().filter_map(|k| r.remove(*k)).collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn uploads_do_not_show_in_later_or_concurrent_predictions() {
    const TASKS: [Task; 5] = [
        ("detect", save_detector, &[]),
        ("segment", save_segmenter, &[("mask_size", "64"), ("max_det", "20")]),
        ("pose", save_pose_model, &[]),
        ("obb", save_obb_model, &[]),
        ("classify", save_classifier, &[]),
    ];
    let dir = TestDir::new("predict-images");
    std::fs::create_dir_all(dir.join("models")).unwrap();
    for (name, save, _) in TASKS {
        save(&dir.join(format!("models/{name}.folo")));
    }
    let c = Arc::new(Http::real_cpu(&dir).0);
    let models = c.get::<ModelList>("/api/models").await.models;
    let id = |name: &str| models.iter().find(|m| m.name == name).unwrap().id.clone();
    let ids: Arc<[String; 5]> = Arc::new(TASKS.map(|(name, ..)| id(name)));

    // Sizes that are decoded on several threads and reuse memory, one of them cut off halfway.
    let mut files: Vec<Vec<u8>> = [(900, 800, 1), (720, 1000, 2), (900, 800, 3)]
        .map(|(w, h, seed)| folo_data::encode(&tiles(w, h, seed), ImageFormat::Jpeg(95)).unwrap())
        .into();
    files.push([&files[0][..files[0].len() / 2], &[0xFF, 0xD9]].concat());
    // The same pixels as PNG files, which always get new memory.
    let mut want: Vec<Vec<Value>> = vec![Vec::new(); TASKS.len()];
    for file in &files {
        let png = folo_data::encode(&folo_data::decode(file).unwrap(), ImageFormat::Png).unwrap();
        for (task, want) in want.iter_mut().enumerate() {
            want.push(found(&c, &ids[task], TASKS[task].2, &png).await);
        }
    }
    for (want, (name, ..)) in want.iter().zip(TASKS) {
        let differ = (0..4).all(|a| (0..a).all(|b| want[a] != want[b]));
        assert!(differ, "{name}: the images look the same to the model");
    }

    // One request at a time, which is when a server without a GPU decodes on several threads.
    for (image, file) in files.iter().enumerate().chain(files.iter().enumerate().rev()) {
        let got = found(&c, &ids[0], TASKS[0].2, file).await;
        assert!(got == want[0][image], "image {image}, one request at a time");
    }

    let (files, want) = (Arc::new(files), Arc::new(want));
    let clients = (0..4).map(|first| {
        let (c, ids, files, want) = (c.clone(), ids.clone(), files.clone(), want.clone());
        tokio::spawn(async move {
            // Together, every model with every image.
            for i in 5 * first..5 * first + 5 {
                let (task, image) = (i % 5, i % 4);
                let got = found(&c, &ids[task], TASKS[task].2, &files[image]).await;
                assert!(got == want[task][image], "client {first}, {}, image {image}", TASKS[task].0);
            }
        })
    });
    for client in clients.collect::<Vec<_>>() {
        client.await.unwrap();
    }
}
