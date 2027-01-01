//! `POST /api/predict` with segmentation, pose, oriented-box and classification models: the results are those of the
//! model's own `predict`, and options reach the network's output. Also class selection with detectors.

use std::path::Path;

use axum::body::Body;
use axum::http::Request;
use folo_core::{Tensor, no_grad, rng::Rng};
use folo_data::Image;
use folo_data::dataset::pose::KeypointLayout;
use folo_data::dataset::seg::BitMask;
use folo_nn::Module;
use folo_nn::io::{FoloFile, ModelConfig, Purpose};
use folo_server::api::*;
use folo_test_support::TestDir;
use folo_vision::classify::{ClassifyHeadConfig, FoloClassifier};
use folo_vision::nms::NmsConfig;
use folo_vision::obb::{FoloObbModel, ObbNmsConfig};
use folo_vision::pose::FoloPoseModel;
use folo_vision::predict::InputSize;
use folo_vision::segment::{FoloSegmentModel, SegPredictConfig, mask_polygons};
use serde_json::{Value, json};

use super::common::{Http, build_model, multipart, post_req};

const NAMES: [&str; 3] = ["person", "Dog", "cat"];
const FLOWERS: [&str; 7] = ["aster", "daisy", "iris", "lily", "rose", "tulip", "violet"];
const IMGSZ: u32 = 96;
/// The fields that only models of other tasks than detection return.
const TASK_FIELDS: [&str; 5] = ["task", "masks", "keypoints", "obb", "probs"];

fn names() -> Vec<String> {
    NAMES.map(String::from).to_vec()
}

fn config() -> ModelConfig {
    ModelConfig::new("n", NAMES.len()).unwrap()
}

/// Gives a new model random batch statistics and class outputs, so that what it finds differs from place to place, as
/// after training. `strong` names outputs of the task to make larger.
fn randomize(m: &dyn Module, seed: u64, strong: &str) {
    let (_g, mut rng) = (no_grad(), Rng::seed(seed));
    for t in m.named_tensors() {
        let class_output = t.name.starts_with("head.cls.") && t.name.contains(".out.");
        let range = match t.name.rsplit('.').next().unwrap() {
            "running_mean" => [-0.2, 0.2],
            "running_var" => [0.05, 0.25],
            "bias" if class_output => [-0.2, 0.2],
            "weight" if class_output => [-0.01, 0.01],
            "weight" if !strong.is_empty() && t.name.contains(strong) => [-0.03, 0.03],
            _ => continue,
        };
        t.tensor.copy_from(&Tensor::rand_uniform(t.tensor.dims(), range[0], range[1], &mut rng)).unwrap();
    }
}

pub fn save_segmenter(path: &Path) {
    let mut m = FoloSegmentModel::new(&config(), &mut Rng::seed(5)).unwrap();
    m.detector.set_classes(names()).unwrap();
    m.detector.set_imgsz(IMGSZ);
    randomize(&m, 5, "");
    m.save(path).unwrap();
}

pub fn save_pose_model(path: &Path) {
    let layout = KeypointLayout::new([5, 3], None).unwrap();
    let mut m = FoloPoseModel::new(&config(), layout, &mut Rng::seed(7)).unwrap();
    m.detector.set_classes(names()).unwrap();
    m.detector.set_imgsz(IMGSZ);
    randomize(&m, 7, "");
    m.save(path).unwrap();
}

pub fn save_obb_model(path: &Path) {
    let mut m = FoloObbModel::with_rng(&config(), &mut Rng::seed(9)).unwrap();
    m.set_classes(names()).unwrap();
    m.set_imgsz(IMGSZ);
    randomize(&m, 9, "angle.");
    m.save(path).unwrap();
}

pub fn save_classifier(path: &Path) {
    let config = ModelConfig::new("n", FLOWERS.len()).unwrap();
    let head = ClassifyHeadConfig { embed: 64, dropout: 0.0 };
    let mut m = FoloClassifier::with_rng(&config, head, &mut Rng::seed(12)).unwrap();
    m.set_classes(FLOWERS.map(String::from).to_vec()).unwrap();
    m.set_imgsz(IMGSZ);
    randomize(&m, 12, "head.linear");
    m.save(path).unwrap();
}

pub fn save_detector(path: &Path) {
    let m = build_model("n", &["circle", "square"], 64, 3);
    randomize(&m, 3, "");
    m.save(path).unwrap();
}

/// A server with a model file that `save` writes, and the file read back for inference.
fn serve(t: &TestDir, save: impl FnOnce(&Path)) -> (Http, FoloFile) {
    let path = t.join("models/m.folo");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    save(&path);
    (Http::real_cpu(t).0, FoloFile::open(&path).unwrap())
}

fn picture() -> Image {
    let (w, h) = (90, 50);
    let pixel = |x: u32, y: u32| [(x * 7 + 40) as u8, (y * 11 + 40) as u8, ((x + y) * 5 + 40) as u8];
    let data = (0..h).flat_map(|y| (0..w).flat_map(move |x| pixel(x, y))).collect();
    Image::from_raw(w, h, data).unwrap()
}

async fn model_id(c: &Http) -> String {
    c.get::<ModelList>("/api/models").await.models[0].id.clone()
}

/// A request to run the server's only model on [`picture`].
async fn upload(c: &Http, fields: &[(&str, &str)]) -> Request<Body> {
    let id = model_id(c).await;
    let fields = [&[("model_id", id.as_str())], fields].concat();
    let png = folo_data::encode(&picture(), folo_data::ImageFormat::Png).unwrap();
    multipart("/api/predict", &fields, &[("image", "a.png", None, &png)])
}

async fn predict(c: &Http, fields: &[(&str, &str)]) -> PredictResponse {
    c.ok(upload(c, fields).await).await
}

/// What a response of `task` always has. It carries its own field and no other task's.
fn check_common(r: &PredictResponse, task: &str, field: &str) {
    assert_eq!((r.task.as_deref(), r.image), (Some(task), ImageSize { width: 90, height: 50 }));
    assert_eq!((r.device.as_str(), &r.effective), ("cpu", &None));
    assert!(r.timing.inference_ms > 0.0 && r.timing.total_ms >= r.timing.inference_ms);
    let v = serde_json::to_value(r).unwrap();
    let has: Vec<_> = TASK_FIELDS.into_iter().filter(|f| v.get(f).is_some()).collect();
    assert_eq!(has, ["task", field]);
}

fn assert_box(got: &ScoredBox, want: &folo_vision::Detection) {
    let b = want.bbox;
    assert_eq!((got.class, got.name.as_str()), (want.class, NAMES[want.class as usize]));
    assert_eq!((got.score, [got.x1, got.y1, got.x2, got.y2]), (want.score, [b.x1, b.y1, b.x2, b.y2]));
}

fn mask_of(m: &Mask) -> BitMask {
    let [h, w] = m.size.unwrap().map(|v| v as usize);
    let (mut mask, mut at) = (BitMask::new(w, h), 0);
    for (i, &n) in m.counts.as_ref().unwrap().iter().enumerate() {
        for cell in at..at + n as usize {
            if i % 2 == 1 {
                mask.fill_span(cell % h, cell / h, cell / h + 1);
            }
        }
        at += n as usize;
    }
    assert_eq!(at, w * h);
    mask
}

#[tokio::test(flavor = "multi_thread")]
async fn a_segmentation_model_returns_masks() {
    let t = TestDir::new("predict-segment");
    let (c, file) = serve(&t, save_segmenter);
    let mut model = FoloSegmentModel::from_file(&file, Purpose::Inference).unwrap();
    model.fuse().unwrap();
    let nms = NmsConfig { conf: 0.4, iou: 0.6, max_det: 20, ..Default::default() };
    let cfg = SegPredictConfig { nms, ..Default::default() };
    let want = model.predict(&[picture()], IMGSZ, &cfg).unwrap().remove(0);
    assert!(want.iter().filter(|d| d.mask.count() > 0).count() > 3, "needs masks");

    let square = [("conf", "0.4"), ("iou", "0.6"), ("max_det", "20"), ("rect", "false")];
    let rle = predict(&c, &square).await;
    check_common(&rle, "segment", "masks");
    assert!(rle.cold, "the first call loads the model");
    let polygons = predict(&c, &[&square[..], &[("mask_format", "polygons")]].concat()).await;
    assert!(!polygons.cold, "the model stays loaded");
    assert_eq!([rle.boxes.len(), rle.masks.len(), polygons.masks.len()], [want.len(); 3]);
    for (i, w) in want.iter().enumerate() {
        assert_box(&rle.boxes[i], &w.detection);
        assert_eq!((&rle.boxes[i], rle.masks[i].area), (&polygons.boxes[i], w.mask.count() as f64));
        assert_eq!((mask_of(&rle.masks[i]), &rle.masks[i].polygons), (w.mask.clone(), &None));
        let outline: Vec<Vec<f32>> = mask_polygons(&w.mask).iter().map(|p| p.concat()).collect();
        assert_eq!((polygons.masks[i].polygons.as_ref(), &polygons.masks[i].counts), (Some(&outline), &None));
    }

    // A grid of half the size, with a third of the picture's area per cell at most lost to rounding.
    let coarse = predict(&c, &[&square[..], &[("mask_size", "45")]].concat()).await;
    assert_eq!(coarse.masks[0].size, Some([25, 45]));
    let (fine, small) = (rle.masks[0].area, coarse.masks[0].area);
    assert!((fine - small).abs() < 0.2 * fine, "{fine} and {small}");
    let sure = predict(&c, &[&square[..], &[("mask_threshold", "0.8")]].concat()).await;
    assert!(sure.masks.iter().zip(&rle.masks).all(|(s, r)| s.area <= r.area));
    assert!(sure.masks != rle.masks, "the threshold changes nothing");

    // The default input is not padded to a square.
    let rect = predict(&c, &square[..3]).await;
    assert!(!rect.boxes.is_empty() && rect.boxes != rle.boxes);
    let want = model.predict(&[picture()], InputSize::rect(IMGSZ), &cfg).unwrap().remove(0);
    assert_eq!([rect.boxes.len(), rect.masks.len()], [want.len(); 2]);
    for ((b, m), w) in rect.boxes.iter().zip(&rect.masks).zip(&want) {
        assert_box(b, &w.detection);
        assert_eq!(mask_of(m), w.mask);
    }
    let only = predict(&c, &[&square[..], &[("classes", "dog"), ("agnostic_nms", "true")]].concat()).await;
    assert!(!only.boxes.is_empty() && only.boxes.iter().all(|b| b.name == "Dog"), "{:?}", only.boxes);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_pose_model_returns_keypoints() {
    let t = TestDir::new("predict-pose");
    let (c, file) = serve(&t, save_pose_model);
    let mut model = FoloPoseModel::from_file(&file, Purpose::Inference).unwrap();
    model.fuse().unwrap();
    let nms = NmsConfig { conf: 0.4, iou: 0.6, max_det: 20, ..Default::default() };
    let fields = [("conf", "0.4"), ("iou", "0.6"), ("max_det", "20"), ("rect", "false")];
    for (fields, size) in [(&fields[..], IMGSZ.into()), (&fields[..3], InputSize::rect(IMGSZ))] {
        let want = model.predict(&[picture()], size, &nms).unwrap().remove(0);
        assert!(want.len() > 3, "needs objects");
        let r = predict(&c, fields).await;
        check_common(&r, "pose", "keypoints");
        assert_eq!([r.boxes.len(), r.keypoints.len()], [want.len(); 2]);
        for ((b, points), w) in r.boxes.iter().zip(&r.keypoints).zip(&want) {
            assert_box(b, &w.detection);
            assert_eq!(points, &w.keypoints.iter().map(|k| [k.x, k.y, k.score]).collect::<Vec<_>>());
        }
    }

    // The same from a dataset image as JSON, with per-class thresholds and a class selection.
    let ds = c.synth_ds("shapes", 6).await.id;
    let ask = |extra: Value| {
        let mut body = json!({ "model_id": "", "dataset_id": ds, "image_id": "0", "conf": 0.4 });
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        let c = &c;
        async move {
            body["model_id"] = json!(model_id(c).await);
            c.post_ok::<PredictResponse>("/api/predict", body).await
        }
    };
    let all = ask(json!({})).await;
    let found: std::collections::BTreeSet<u32> = all.boxes.iter().map(|b| b.class).collect();
    assert!(found.len() > 1, "needs objects of two classes");
    let class = all.boxes[0].class;
    let one = ask(json!({ "classes": [class] })).await;
    assert!(!one.boxes.is_empty() && one.boxes.iter().all(|b| b.class == class));
    assert_eq!(one.boxes.len(), one.keypoints.len());
    let none = ask(json!({ "classes": [class], "per_class_conf": { class.to_string(): 1.0 } })).await;
    assert!(none.boxes.is_empty() && none.keypoints.is_empty());
    assert_eq!(none.task.as_deref(), Some("pose"), "told apart from a detector without a result");
}

#[tokio::test(flavor = "multi_thread")]
async fn an_oriented_box_model_returns_turned_boxes() {
    let t = TestDir::new("predict-obb");
    let (c, file) = serve(&t, save_obb_model);
    let mut model = FoloObbModel::from_file(&file, Purpose::Inference).unwrap();
    model.fuse().unwrap();
    let close =
        |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (a - b).abs() < 0.01);
    let plain = ObbNmsConfig { conf: 0.4, ..Default::default() };
    for (nms, size, fields) in [
        (plain, IMGSZ.into(), vec![("conf", "0.4"), ("rect", "false")]),
        (plain, InputSize::rect(IMGSZ), vec![("conf", "0.4")]),
        (
            ObbNmsConfig { conf: 0.3, iou: 0.2, max_det: 7, agnostic: true, ..Default::default() },
            IMGSZ.into(),
            vec![
                ("conf", "0.3"),
                ("iou", "0.2"),
                ("max_det", "7"),
                ("agnostic_nms", "true"),
                ("rect", "false"),
            ],
        ),
    ] {
        let want = model.predict_at(&picture(), size, &nms).unwrap();
        assert!(want.iter().any(|d| d.bbox.angle > 0.05), "needs turned boxes: {want:?}");
        let r = predict(&c, &fields).await;
        check_common(&r, "obb", "obb");
        assert_eq!([r.boxes.len(), r.obb.len()], [want.len(); 2]);
        for ((b, o), w) in r.boxes.iter().zip(&r.obb).zip(&want) {
            assert_eq!(b.class, w.class);
            assert!(close(&[b.score], &[w.score]), "{b:?}, {w:?}");
            let (got, exp) = ([o.cx, o.cy, o.w, o.h, o.angle], w.bbox);
            assert!(close(&got, &[exp.cx, exp.cy, exp.w, exp.h, exp.angle]), "{o:?}, {exp:?}");
            assert!(close(&o.corners.concat(), &exp.corners().concat()), "{o:?}");
            let xs = o.corners.map(|[x, _]| x.clamp(0.0, 90.0));
            let ys = o.corners.map(|[_, y]| y.clamp(0.0, 50.0));
            let (min, max) = (
                |v: [f32; 4]| v.into_iter().fold(f32::MAX, f32::min),
                |v: [f32; 4]| v.into_iter().fold(f32::MIN, f32::max),
            );
            assert!(close(&[b.x1, b.y1, b.x2, b.y2], &[min(xs), min(ys), max(xs), max(ys)]), "{b:?}, {o:?}");
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_classification_model_returns_the_most_likely_classes() {
    let t = TestDir::new("predict-classify");
    let (c, file) = serve(&t, save_classifier);
    let mut model = FoloClassifier::from_file(&file, Purpose::Inference).unwrap();
    model.fuse().unwrap();
    let want = model.predict(&picture()).unwrap();
    let r = predict(&c, &[]).await;
    check_common(&r, "classify", "probs");
    assert!(r.boxes.is_empty());
    assert_eq!(r.probs.iter().map(|p| p.class).collect::<Vec<_>>(), want.top5);
    for p in &r.probs {
        assert_eq!((p.name.as_str(), p.score), (FLOWERS[p.class as usize], want.probs[p.class as usize]));
    }
    let two = predict(&c, &[("top_k", "2")]).await;
    assert_eq!(two.probs, r.probs[..2]);
    let all = predict(&c, &[("top_k", "50")]).await;
    assert_eq!(all.probs.len(), FLOWERS.len());
    assert!((all.probs.iter().map(|p| p.score).sum::<f32>() - 1.0).abs() < 1e-5);

    for (field, value) in [("conf", "0.5"), ("classes", "rose"), ("mask_size", "64"), ("rect", "true")] {
        let e = c.err(upload(&c, &[(field, value)]).await, 400, "invalid_body").await;
        assert_eq!(e.message, format!("field `{field}`: does not apply to a classify model"));
    }
    c.err(upload(&c, &[("top_k", "0")]).await, 400, "invalid_body").await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_detector_keeps_the_classes_asked_for_and_its_old_response() {
    let t = TestDir::new("predict-classes");
    let (c, _) = serve(&t, save_detector);
    let raw: Value = c.ok(upload(&c, &[("conf", "0.1")]).await).await;
    let keys: Vec<_> = raw.as_object().unwrap().keys().map(String::as_str).collect();
    assert_eq!(keys, ["model_id", "image", "boxes", "timing", "device", "cold", "effective"]);

    let of = |r: &PredictResponse, class: u32| r.boxes.iter().filter(|b| b.class == class).count();
    let all = predict(&c, &[("conf", "0.1")]).await;
    assert!(of(&all, 0) > 0 && of(&all, 1) > 0, "needs both classes: {:?}", all.boxes);
    for (asked, kept) in [("square", 1), ("0", 0), (r#"["CIRCLE"]"#, 0)] {
        let r = predict(&c, &[("conf", "0.1"), ("classes", asked)]).await;
        assert!(of(&r, kept) > 0 && of(&r, 1 - kept) == 0, "{asked}: {:?}", r.boxes);
    }
    let one = predict(&c, &[("conf", "0.1"), ("agnostic_nms", "true"), ("iou", "0.1")]).await;
    let two = predict(&c, &[("conf", "0.1"), ("agnostic_nms", "false"), ("iou", "0.1")]).await;
    assert!(one.boxes.len() < two.boxes.len(), "boxes of two classes overlap here");
    // Tiles and views are then merged as if their own options asked for it.
    for (field, plain, merged) in [
        ("tile", r#"{"tile_width":64}"#, r#"{"tile_width":64,"class_agnostic":true}"#),
        (
            "tta",
            r#"{"scales":[1.0,1.5],"hflip":false}"#,
            r#"{"scales":[1.0,1.5],"hflip":false,"class_agnostic":true}"#,
        ),
    ] {
        let boxes = async |options, agnostic| {
            let fields = [("conf", "0.1"), (field, options), ("agnostic_nms", agnostic)];
            predict(&c, &fields).await.boxes
        };
        assert_ne!(boxes(plain, "false").await, boxes(merged, "false").await, "{field}: needs overlaps");
        assert_eq!(boxes(plain, "true").await, boxes(merged, "true").await, "{field}");
    }
    let again = predict(&c, &[("conf", "0.1")]).await;
    assert_eq!(again.boxes, all.boxes, "options of one request do not reach the next");

    let e = c.err(upload(&c, &[("classes", "dog")]).await, 400, "invalid_body").await;
    assert_eq!(e.hint.as_deref(), Some("its classes: 0 circle, 1 square"));
    for (field, value) in [("top_k", "3"), ("mask_format", "rle"), ("mask_threshold", "0.5")] {
        let e = c.err(upload(&c, &[(field, value)]).await, 400, "invalid_body").await;
        assert_eq!(e.message, format!("field `{field}`: does not apply to a detection model"));
    }
    let ds = c.synth_ds("shapes", 6).await.id;
    let id = model_id(&c).await;
    for bad in [json!({ "classes": [] }), json!({ "classes": [9] }), json!({ "mask_size": 1 })] {
        let mut body = json!({ "model_id": id, "dataset_id": ds, "image_id": "0" });
        body.as_object_mut().unwrap().extend(bad.as_object().unwrap().clone());
        c.err(post_req("/api/predict", body), 400, "invalid_body").await;
    }
}
