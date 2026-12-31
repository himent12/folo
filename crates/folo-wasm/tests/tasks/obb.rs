//! Oriented boxes against `FoloObbModel::predict`, and the settings it does not have against a plain reading of every
//! anchor.

use folo_data::dataset::obb::{ObbBox, unletterbox};
use folo_nn::Module;
use folo_vision::model::HeadMode;
use folo_vision::obb::{FoloObbModel, ObbDetection, ObbNmsConfig, obb_nms};
use folo_wasm::{ObbDetector, ObbResult, OrientedBox};

use super::common::perturb_named;
use super::*;

fn obb_file(config: &ModelConfig, seed: u64) -> Vec<u8> {
    let mut m = FoloObbModel::with_rng(config, &mut Rng::seed(seed)).unwrap();
    m.set_classes(names()).unwrap();
    randomize(&m, seed, config.family == "folo2");
    // Boxes turned by every angle: those of a new model are nearly upright.
    let outputs = ["angle.p3.out.weight", "angle.p4.out.weight", "angle.p5.out.weight"];
    perturb_named(&m, seed, 0.02, &outputs);
    // Small ones, twice as wide as high: without this each covers the whole picture.
    let _g = no_grad();
    for t in m.named_tensors() {
        if t.name.contains("box.") && t.name.ends_with(".out.weight") {
            t.tensor.mul_scalar_assign(0.05).unwrap();
        }
        if t.name.contains("box.") && t.name.ends_with(".out.bias") {
            let bins = t.tensor.numel() / 4;
            let bias =
                [0.6f32, 1.5, 0.7, 1.4].into_iter().flat_map(|k| (0..bins).map(move |bin| -k * bin as f32));
            t.tensor.copy_from(&Tensor::from_vec(bias.collect(), [4 * bins]).unwrap()).unwrap();
        }
    }
    save_to_bytes("wasm-obb", "m.folo", |p| m.save(p).unwrap())
}

fn v2_obb(head: HeadMode) -> ModelConfig {
    FoloV2Config::new("n", NAMES.len()).unwrap().with_head(head).to_model_config().unwrap()
}

cached_bytes!(pub(crate) obb_v1, obb_file(&v1(), 9));
cached_bytes!(obb_v2, obb_file(&v2_obb(HeadMode::O2m), 10));
cached_bytes!(obb_o2o, obb_file(&v2_obb(HeadMode::O2o), 14));
// FOLO v1 has a second angle branch for its NMS-free head.
cached_bytes!(obb_v1_o2o, obb_file(&ModelConfig { head: "o2o".into(), ..v1() }, 15));

pub(crate) fn detector(bytes: Vec<u8>, backend: BackendChoice) -> ObbDetector {
    block_on(ObbDetector::load(bytes, load_options(backend))).unwrap()
}

fn native(bytes: Vec<u8>) -> FoloObbModel {
    let mut m = FoloObbModel::from_file(&FoloFile::from_bytes(bytes).unwrap(), Purpose::Inference).unwrap();
    m.fuse().unwrap();
    m.set_imgsz(IMGSZ);
    m
}

fn find(picture: &Picture, m: &ObbDetector, json: &str) -> ObbResult {
    block_on(m.predict(&picture.rgba, picture.w, picture.h, from_json(json))).unwrap()
}

fn as_result(picture: &Picture, d: &ObbDetection) -> OrientedBox {
    let ObbDetection { bbox, score, class } = *d;
    let [x1, y1, x2, y2] = bbox.aabb();
    let (w, h) = (picture.w as f32, picture.h as f32);
    let (x1, y1, x2, y2) = (x1.max(0.0).min(w), y1.max(0.0).min(h), x2.max(0.0).min(w), y2.max(0.0).min(h));
    let detection = ScoredBox { class, name: NAMES[class as usize].into(), score, x1, y1, x2, y2 };
    OrientedBox { detection, bbox, corners: bbox.corners() }
}

#[test]
fn oriented_boxes_are_those_of_native_prediction() {
    let picture = Picture::new(90, 50);
    let (input, lb) = picture.rect_input();
    for (bytes, name, conf) in
        [(obb_v1(), "v1", 0.4), (obb_v2(), "v2", 0.4), (obb_o2o(), "o2o", 0.3), (obb_v1_o2o(), "v1 o2o", 0.3)]
    {
        let (model, reference) = (detector(bytes.clone(), BackendChoice::Cpu), native(bytes));
        // `FoloObbModel::predict` divides pixels by 255 where the browser multiplies by 1/255, so its results are only
        // nearly equal. With the same input they are the same.
        let check = |json: &str, want: &[ObbDetection], same_input: bool| {
            let what = format!("{name} {json}");
            let want: Vec<_> = want.iter().map(|d| as_result(&picture, d)).collect();
            assert!(want.len() > 3, "{what}: needs objects");
            let got = find(&picture, &model, json).boxes;
            if same_input {
                return assert_eq!(got, want, "{what}");
            }
            assert_eq!(got.len(), want.len(), "{what}");
            for (g, w) in got.iter().zip(&want) {
                let values = |b: &OrientedBox| {
                    let ScoredBox { score, x1, y1, x2, y2, .. } = b.detection;
                    let ObbBox { cx, cy, w, h, angle } = b.bbox;
                    [vec![score, x1, y1, x2, y2, cx, cy, w, h, angle], b.corners.concat()].concat()
                };
                assert_eq!(
                    (g.detection.class, &g.detection.name),
                    (w.detection.class, &w.detection.name),
                    "{what}"
                );
                let near = values(g).iter().zip(values(w)).all(|(a, b)| (a - b).abs() < 0.01);
                assert!(near, "{what}: {g:?}, {w:?}");
            }
        };
        let nms = ObbNmsConfig { conf, ..Default::default() };
        let want = reference.predict(&picture.rgb, &nms).unwrap();
        let inside = |d: &&ObbDetection| {
            d.bbox.corners().iter().all(|[x, y]| (0.0..90.0).contains(x) && (0.0..50.0).contains(y))
        };
        let angles: Vec<_> = want.iter().filter(inside).map(|d| d.bbox.angle).collect();
        let spread = angles.iter().any(|a| *a < 0.7) && angles.iter().any(|a| *a > 0.9);
        assert!(spread, "{name}: needs boxes in the picture, turned by different angles: {angles:?}");
        check(&format!(r#"{{"conf":{conf},"rect":false}}"#), &want, false);
        let few = ObbNmsConfig { iou: 0.2, max_det: 7, agnostic: true, ..nms };
        let want = reference.predict(&picture.rgb, &few).unwrap();
        let json = format!(r#"{{"conf":{conf},"iou":0.2,"maxDet":7,"agnosticNms":true,"rect":false}}"#);
        check(&json, &want, false);

        let _g = no_grad();
        let mut want = reference.forward(&input).unwrap().detections(&nms).unwrap().remove(0);
        want.retain_mut(|d| unletterbox(&d.bbox, &lb).map(|b| d.bbox = b).is_some());
        check(&format!(r#"{{"conf":{conf}}}"#), &want, true);
    }
}

/// Every anchor's box with its best class, dropped unless `keep`, then NMS.
fn plain_reading(
    m: &FoloObbModel,
    input: &Tensor,
    keep: impl Fn(u32, f32) -> bool,
    nms: &ObbNmsConfig,
) -> Vec<ObbDetection> {
    let _g = no_grad();
    let (boxes, scores) = m.forward(input).unwrap().decode_images().unwrap().remove(0);
    let best = |(bbox, row): (ObbBox, &[f32; NAMES.len()])| {
        let score = row.iter().copied().fold(0.0, f32::max);
        let class = row.iter().position(|s| *s == score).unwrap() as u32;
        ObbDetection { bbox, score, class }
    };
    let mut found: Vec<_> = boxes.into_iter().zip(scores.as_chunks().0).map(best).collect();
    found.retain(|d| keep(d.class, d.score));
    if m.head_mode() == HeadMode::O2o {
        found.sort_by(|a, b| b.score.total_cmp(&a.score));
        found.truncate(nms.max_det);
        return found;
    }
    obb_nms(&found, &ObbNmsConfig { conf: 0.0, ..*nms })
}

#[test]
fn classes_and_their_thresholds_apply_before_nms_and_before_max_det() {
    let picture = Picture::new(90, 50);
    let (input, lb) = picture.rect_input();
    for (bytes, name) in [(obb_v1(), "v1"), (obb_v2(), "v2"), (obb_o2o(), "o2o"), (obb_v1_o2o(), "v1 o2o")] {
        let (model, reference) = (detector(bytes.clone(), BackendChoice::Cpu), native(bytes));
        let all = find(&picture, &model, r#"{"conf":0,"maxDet":1000}"#).boxes;
        let mut outranked = 0;
        for class in 0..3 {
            let of_class: Vec<_> = all.iter().filter(|b| b.detection.class == class).cloned().collect();
            for n in [1, 3] {
                let json = format!(r#"{{"conf":0,"maxDet":{n},"classes":[{class}]}}"#);
                let want = &of_class[..n.min(of_class.len())];
                assert_eq!(find(&picture, &model, &json).boxes, want, "{name} {json}");
                outranked +=
                    usize::from(!want.is_empty() && all[..n].iter().all(|b| b.detection.class != class));
            }
        }
        assert!(outranked > 0, "{name}: needs a class whose best box comes after `maxDet` others");

        let nms = ObbNmsConfig { iou: 0.3, max_det: 9, agnostic: true, ..Default::default() };
        let keep = |class: u32, score: f32| match class {
            0 => score >= 0.35,
            2 => score >= 0.25,
            _ => false,
        };
        let mut want = plain_reading(&reference, &input, keep, &nms);
        want.retain_mut(|d| unletterbox(&d.bbox, &lb).map(|b| d.bbox = b).is_some());
        let want: Vec<_> = want.iter().map(|d| as_result(&picture, d)).collect();
        assert!(want.len() > 3, "{name}: needs objects");
        let json = r#"{"conf":0.35,"perClassConf":{"2":0.25},"classes":["cat","person"],"iou":0.3,"maxDet":9,
            "agnosticNms":true}"#;
        assert_eq!(find(&picture, &model, json).boxes, want, "{name}");

        // A score equal to the threshold stays, as in `FoloObbModel::predict`, unless `confInclusive` is off.
        let best = all[0].detection.score;
        let at = |rest: &str| find(&picture, &model, &format!(r#"{{"conf":{best}{rest}}}"#)).boxes.len();
        assert!(at("") > 0 && at("") > at(r#","confInclusive":false"#), "{name}");
    }
}

#[test]
fn webgpu_finds_the_oriented_boxes_of_the_cpu() {
    if !has_gpu() {
        return;
    }
    let picture = Picture::new(90, 50);
    let near = |a: [f32; 2], b: [f32; 2]| (a[0] - b[0]).hypot(a[1] - b[1]) < 0.2;
    for bytes in [obb_v1(), obb_v2(), obb_o2o(), obb_v1_o2o()] {
        // Without NMS, whose choice between two boxes can hang on the last bit of a score.
        let json = r#"{"conf":0.3,"iou":1,"maxDet":1000}"#;
        let want = find(&picture, &detector(bytes.clone(), BackendChoice::Cpu), json).boxes;
        let got = find(&picture, &detector(bytes, BackendChoice::Webgpu), json);
        assert_eq!((got.backend, got.boxes.len()), (Backend::Webgpu, want.len()));
        for w in &want {
            // An angle that crosses the end of its range names the same corners in another order.
            let same = |g: &&OrientedBox| {
                g.detection.class == w.detection.class
                    && (g.detection.score - w.detection.score).abs() < 1e-3
                    && w.corners.iter().all(|c| g.corners.iter().any(|d| near(*c, *d)))
            };
            assert!(got.boxes.iter().any(|g| same(&g)), "{w:?}");
        }
    }
}
