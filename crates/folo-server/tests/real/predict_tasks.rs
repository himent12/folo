//! `POST /api/predict` with segmentation, pose, oriented-box and classification models: the results are those of the
//! model's own `predict`, and options reach the network's output. Also class selection with detectors.

use std::path::Path;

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

use super::common::{Http, build_model, merge, multipart, post_req};

const NAMES: [&str; 3] = ["person", "Dog", "cat"];
const FLOWERS: [&str; 7] = ["aster", "daisy", "iris", "lily", "rose", "tulip", "violet"];
const IMGSZ: u32 = 96;
const TASK_FIELDS: [&str; 5] = ["task", "masks", "keypoints", "obb", "probs"];

fn names() -> Vec<String> {
    NAMES.map(String::from).to_vec()
}

fn config() -> ModelConfig {
    ModelConfig::new("n", NAMES.len()).unwrap()
}

fn randomize(m: &dyn Module, seed: u64, strong: &str) {
    let (_g, mut rng) = (no_grad(), Rng::seed(seed));
    for t in m.named_tensors() {
        let cls = t.name.starts_with("head.cls.") && t.name.contains(".out.");
        let range = match t.name.rsplit('.').next().unwrap() {
            "running_mean" => [-0.2, 0.2],
            "running_var" => [0.05, 0.25],
            "bias" if cls => [-0.2, 0.2],
            "weight" if cls => [-0.01, 0.01],
            "weight" if !strong.is_empty() && t.name.contains(strong) => [-0.03, 0.03],
            _ => continue,
        };
        t.tensor.copy_from(&Tensor::rand_uniform(t.tensor.dims(), range[0], range[1], &mut rng)).unwrap();
    }
}

/// Saves a synthetic segmentation model at `path`.
pub fn save_segmenter(path: &Path) {
    let mut m = FoloSegmentModel::new(&config(), &mut Rng::seed(5)).unwrap();
    m.detector.set_classes(names()).unwrap();
    m.detector.set_imgsz(IMGSZ);
    randomize(&m, 5, "");
    m.save(path).unwrap();
}

/// Saves a synthetic pose model at `path`.
pub fn save_pose_model(path: &Path) {
    let mut m =
        FoloPoseModel::new(&config(), KeypointLayout::new([5, 3], None).unwrap(), &mut Rng::seed(7)).unwrap();
    m.detector.set_classes(names()).unwrap();
    m.detector.set_imgsz(IMGSZ);
    randomize(&m, 7, "");
    m.save(path).unwrap();
}

/// Saves a synthetic oriented-box model at `path`.
pub fn save_obb_model(path: &Path) {
    let mut m = FoloObbModel::with_rng(&config(), &mut Rng::seed(9)).unwrap();
    m.set_classes(names()).unwrap();
    m.set_imgsz(IMGSZ);
    randomize(&m, 9, "angle.");
    m.save(path).unwrap();
}

/// Saves a synthetic classification model at `path`.
pub fn save_classifier(path: &Path) {
    let mut m = FoloClassifier::with_rng(
        &ModelConfig::new("n", FLOWERS.len()).unwrap(),
        ClassifyHeadConfig { embed: 64, dropout: 0.0 },
        &mut Rng::seed(12),
    )
    .unwrap();
    m.set_classes(FLOWERS.map(String::from).to_vec()).unwrap();
    m.set_imgsz(IMGSZ);
    randomize(&m, 12, "head.linear");
    m.save(path).unwrap();
}

/// Saves a synthetic detection model at `path`.
pub fn save_detector(path: &Path) {
    let m = build_model("n", &["circle", "square"], 64, 3);
    randomize(&m, 3, "");
    m.save(path).unwrap();
}

fn picture() -> Image {
    let (w, h) = (90, 50);
    let data = (0..h)
        .flat_map(|y| {
            (0..w).flat_map(move |x| [(x * 7 + 40) as u8, (y * 11 + 40) as u8, ((x + y) * 5 + 40) as u8])
        })
        .collect();
    Image::from_raw(w, h, data).unwrap()
}

fn check_common(r: &PredictResponse, task: &str, field: &str) {
    assert_eq!(
        (r.task.as_deref(), r.image, r.device.as_str(), &r.effective),
        (Some(task), ImageSize { width: 90, height: 50 }, "cpu", &None)
    );
    assert!(r.timing.inference_ms > 0.0 && r.timing.total_ms >= r.timing.inference_ms);
    let v = serde_json::to_value(r).unwrap();
    let has: Vec<_> = TASK_FIELDS.into_iter().filter(|f| v.get(f).is_some()).collect();
    assert_eq!(has, ["task", field]);
}

fn assert_box(got: &ScoredBox, want: &folo_vision::Detection) {
    let b = want.bbox;
    assert_eq!(
        (got.class, got.name.as_str(), got.score, [got.x1, got.y1, got.x2, got.y2]),
        (want.class, NAMES[want.class as usize], want.score, [b.x1, b.y1, b.x2, b.y2])
    );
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
async fn all_vision_tasks_and_detector_options_match_native_predict() {
    let t = TestDir::new("predict-all-tasks");
    std::fs::create_dir_all(t.join("models")).unwrap();
    for (name, save) in [
        ("seg", save_segmenter as fn(&Path)),
        ("pose", save_pose_model),
        ("obb", save_obb_model),
        ("cls", save_classifier),
        ("det", save_detector),
    ] {
        save(&t.join(format!("models/{name}.folo")));
    }
    let (c, _store) = Http::real_cpu(&t);
    let pic = picture();
    let png = folo_data::encode(&pic, folo_data::ImageFormat::Png).unwrap();
    let id_of = async |name: &str| c.model_id(name).await;
    let mp = |id: &str, fields: &[(&str, &str)]| {
        let all = [&[("model_id", id)], fields].concat();
        multipart("/api/predict", &all, &[("image", "a.png", None, &png)])
    };
    let pred = async |id: &str, fields: &[(&str, &str)]| c.ok::<PredictResponse>(mp(id, fields)).await;

    // 1. Segmentation: RLE, polygons, mask_size, mask_threshold, rect, class filter.
    let seg_id = id_of("seg").await;
    let mut seg =
        FoloSegmentModel::from_file(&FoloFile::open(t.join("models/seg.folo")).unwrap(), Purpose::Inference)
            .unwrap();
    seg.fuse().unwrap();
    let nms = NmsConfig { conf: 0.4, iou: 0.6, max_det: 20, ..Default::default() };
    let want_seg = seg
        .predict(
            std::slice::from_ref(&pic),
            IMGSZ,
            &SegPredictConfig { nms: nms.clone(), ..Default::default() },
        )
        .unwrap()
        .remove(0);
    let sq = [("conf", "0.4"), ("iou", "0.6"), ("max_det", "20"), ("rect", "false")];
    let rle = pred(&seg_id, &sq).await;
    check_common(&rle, "segment", "masks");
    let poly = pred(&seg_id, &[&sq[..], &[("mask_format", "polygons")]].concat()).await;
    assert!(rle.cold && !poly.cold && rle.masks.len() == want_seg.len());
    for (i, w) in want_seg.iter().enumerate() {
        assert_box(&rle.boxes[i], &w.detection);
        assert_eq!(mask_of(&rle.masks[i]), w.mask);
        let outline: Vec<Vec<f32>> = mask_polygons(&w.mask).iter().map(|p| p.concat()).collect();
        assert_eq!(poly.masks[i].polygons.as_ref(), Some(&outline));
    }
    assert_eq!(
        pred(&seg_id, &[&sq[..], &[("mask_size", "45")]].concat()).await.masks[0].size,
        Some([25, 45])
    );
    assert!(pred(&seg_id, &[&sq[..], &[("mask_threshold", "0.8")]].concat()).await.masks != rle.masks);
    assert_ne!(pred(&seg_id, &sq[..3]).await.boxes, rle.boxes);
    let only = pred(&seg_id, &[&sq[..], &[("classes", "dog"), ("agnostic_nms", "true")]].concat()).await;
    assert!(!only.boxes.is_empty() && only.boxes.iter().all(|b| b.name == "Dog"));

    // 2. Pose: rect parity, JSON dataset predict with classes & per_class_conf.
    let pose_id = id_of("pose").await;
    let mut pose =
        FoloPoseModel::from_file(&FoloFile::open(t.join("models/pose.folo")).unwrap(), Purpose::Inference)
            .unwrap();
    pose.fuse().unwrap();
    let want_p = pose.predict(std::slice::from_ref(&pic), InputSize::rect(IMGSZ), &nms).unwrap().remove(0);
    let rp = pred(&pose_id, &sq[..3]).await;
    check_common(&rp, "pose", "keypoints");
    for ((b, pts), w) in rp.boxes.iter().zip(&rp.keypoints).zip(&want_p) {
        assert_box(b, &w.detection);
        assert_eq!(pts, &w.keypoints.iter().map(|k| [k.x, k.y, k.score]).collect::<Vec<_>>());
    }
    let ds = c.synth_ds("shapes", 6).await.id;
    let pbase = json!({ "model_id": pose_id, "dataset_id": ds, "image_id": "0", "conf": 0.4 });
    let pall = c.predict(pbase.clone()).await;
    let cls = pall.boxes[0].class;
    let pone = c.predict(merge(pbase.clone(), json!({ "classes": [cls] }))).await;
    assert!(
        !pone.boxes.is_empty()
            && pone.boxes.iter().all(|b| b.class == cls)
            && pone.boxes.len() == pone.keypoints.len()
    );
    let pnone = c
        .predict(merge(pbase, json!({ "classes": [cls], "per_class_conf": { cls.to_string(): 1.0 } })))
        .await;
    assert!(pnone.boxes.is_empty() && pnone.task.as_deref() == Some("pose"));

    // 3. OBB: agnostic_nms parity.
    let obb_id = id_of("obb").await;
    let mut obb =
        FoloObbModel::from_file(&FoloFile::open(t.join("models/obb.folo")).unwrap(), Purpose::Inference)
            .unwrap();
    obb.fuse().unwrap();
    let close = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 0.01);
    let onms = ObbNmsConfig { conf: 0.3, iou: 0.2, max_det: 7, agnostic: true, ..Default::default() };
    let want_o = obb.predict_at(&pic, IMGSZ, &onms).unwrap();
    let ro = pred(
        &obb_id,
        &[("conf", "0.3"), ("iou", "0.2"), ("max_det", "7"), ("agnostic_nms", "true"), ("rect", "false")],
    )
    .await;
    check_common(&ro, "obb", "obb");
    assert_eq!(ro.obb.len(), want_o.len());
    for (o, w) in ro.obb.iter().zip(&want_o) {
        assert!(close(
            &[o.cx, o.cy, o.w, o.h, o.angle],
            &[w.bbox.cx, w.bbox.cy, w.bbox.w, w.bbox.h, w.bbox.angle]
        ));
    }

    // 4. Classification: top5, top_k, and invalid task-field rejections.
    let cls_id = id_of("cls").await;
    let mut cls_m =
        FoloClassifier::from_file(&FoloFile::open(t.join("models/cls.folo")).unwrap(), Purpose::Inference)
            .unwrap();
    cls_m.fuse().unwrap();
    let want_c = cls_m.predict(&pic).unwrap();
    let rc = pred(&cls_id, &[]).await;
    check_common(&rc, "classify", "probs");
    assert_eq!(rc.probs.iter().map(|p| p.class).collect::<Vec<_>>(), want_c.top5);
    assert_eq!(pred(&cls_id, &[("top_k", "2")]).await.probs, rc.probs[..2]);
    assert_eq!(pred(&cls_id, &[("top_k", "50")]).await.probs.len(), FLOWERS.len());
    for (k, v) in [("conf", "0.5"), ("top_k", "0")] {
        c.err(mp(&cls_id, &[(k, v)]), 400, "invalid_body").await;
    }

    // 5. Detector: response shape, classes filter, agnostic_nms + tile propagation, and invalid field rejections.
    let det_id = id_of("det").await;
    let raw: Value = c.ok(mp(&det_id, &[("conf", "0.1")])).await;
    let keys: Vec<_> = raw.as_object().unwrap().keys().map(String::as_str).collect();
    assert_eq!(keys, ["model_id", "image", "boxes", "timing", "device", "cold", "effective"]);
    let all = pred(&det_id, &[("conf", "0.1")]).await;
    for (asked, kept) in [("square", 1), (r#"["CIRCLE"]"#, 0)] {
        let r = pred(&det_id, &[("conf", "0.1"), ("classes", asked)]).await;
        assert!(!r.boxes.is_empty() && r.boxes.iter().all(|b| b.class == kept));
    }
    assert!(
        pred(&det_id, &[("conf", "0.1"), ("agnostic_nms", "true"), ("iou", "0.1")]).await.boxes.len()
            < pred(&det_id, &[("conf", "0.1"), ("agnostic_nms", "false"), ("iou", "0.1")]).await.boxes.len()
    );
    let (plain, merged) = (r#"{"tile_width":64}"#, r#"{"tile_width":64,"class_agnostic":true}"#);
    assert_ne!(
        pred(&det_id, &[("conf", "0.1"), ("tile", plain), ("agnostic_nms", "false")]).await.boxes,
        pred(&det_id, &[("conf", "0.1"), ("tile", merged), ("agnostic_nms", "false")]).await.boxes
    );
    assert_eq!(
        pred(&det_id, &[("conf", "0.1"), ("tile", plain), ("agnostic_nms", "true")]).await.boxes,
        pred(&det_id, &[("conf", "0.1"), ("tile", merged), ("agnostic_nms", "true")]).await.boxes
    );
    assert_eq!(pred(&det_id, &[("conf", "0.1")]).await.boxes, all.boxes);
    c.err(mp(&det_id, &[("classes", "dog")]), 400, "invalid_body").await;
    for bad in [json!({ "classes": [9] }), json!({ "mask_size": 1 })] {
        c.err(
            post_req(
                "/api/predict",
                merge(json!({ "model_id": det_id, "dataset_id": ds, "image_id": "0" }), bad),
            ),
            400,
            "invalid_body",
        )
        .await;
    }
}
