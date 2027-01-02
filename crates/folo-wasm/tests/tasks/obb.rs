//! Oriented boxes against `FoloObbModel::predict`, and class/threshold filtering before NMS & `maxDet`.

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
    perturb_named(&m, seed, 0.02, &["angle.p3.out.weight", "angle.p4.out.weight", "angle.p5.out.weight"]);
    let _g = no_grad();
    for t in m.named_tensors() {
        if t.name.contains("box.") && t.name.ends_with(".out.weight") {
            t.tensor.mul_scalar_assign(0.05).unwrap();
        }
        if t.name.contains("box.") && t.name.ends_with(".out.bias") {
            let bins = t.tensor.numel() / 4;
            let bias =
                [0.6f32, 1.5, 0.7, 1.4].into_iter().flat_map(|k| (0..bins).map(move |b| -k * b as f32));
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
cached_bytes!(obb_v1_o2o, obb_file(&ModelConfig { head: "o2o".into(), ..v1() }, 15));
task_helpers!(pub(crate) detector(ObbDetector), native(FoloObbModel), imgsz: IMGSZ);

fn find(picture: &Picture, m: &ObbDetector, json: &str) -> ObbResult {
    block_on(m.predict(&picture.rgba, picture.w, picture.h, from_json(json))).unwrap()
}

fn as_result(picture: &Picture, d: &ObbDetection) -> OrientedBox {
    let ObbDetection { bbox, score, class } = *d;
    let [x1, y1, x2, y2] = bbox.aabb();
    let (w, h) = (picture.w as f32, picture.h as f32);
    let detection = ScoredBox {
        class,
        name: NAMES[class as usize].into(),
        score,
        x1: x1.clamp(0.0, w),
        y1: y1.clamp(0.0, h),
        x2: x2.clamp(0.0, w),
        y2: y2.clamp(0.0, h),
    };
    OrientedBox { detection, bbox, corners: bbox.corners() }
}

fn plain_reading(
    m: &FoloObbModel,
    input: &Tensor,
    keep: impl Fn(u32, f32) -> bool,
    nms: &ObbNmsConfig,
) -> Vec<ObbDetection> {
    let _g = no_grad();
    let (boxes, scores) = m.forward(input).unwrap().decode_images().unwrap().remove(0);
    let mut found: Vec<_> = boxes
        .into_iter()
        .zip(scores.as_chunks::<3>().0)
        .map(|(bbox, row)| {
            let score = row.iter().copied().fold(0.0, f32::max);
            let class = row.iter().position(|s| *s == score).unwrap() as u32;
            ObbDetection { bbox, score, class }
        })
        .filter(|d| keep(d.class, d.score))
        .collect();
    if m.head_mode() == HeadMode::O2o {
        found.sort_by(|a, b| b.score.total_cmp(&a.score));
        found.truncate(nms.max_det);
        return found;
    }
    obb_nms(&found, &ObbNmsConfig { conf: 0.0, ..*nms })
}

#[test]
fn obb_native_parity_classes_and_thresholds() {
    let picture = Picture::new(90, 50);
    let (input, lb) = picture.rect_input();
    for (bytes, name, conf, [first, second]) in [
        (obb_v1(), "v1", 0.4, [0, 2]),
        (obb_v2(), "v2", 0.4, [0, 2]),
        (obb_o2o(), "o2o", 0.3, [1, 2]),
        (obb_v1_o2o(), "v1 o2o", 0.3, [0, 1]),
    ] {
        let (model, reference) = (detector(bytes.clone(), BackendChoice::Cpu), native(bytes));
        let check = |json: &str, want: &[ObbDetection], exact: bool| {
            let what = format!("{name} {json}");
            let want: Vec<_> = want.iter().map(|d| as_result(&picture, d)).collect();
            assert!(want.len() > 3, "{what}");
            let got = find(&picture, &model, json).boxes;
            if exact {
                return assert_eq!(got, want, "{what}");
            }
            assert_eq!(got.len(), want.len(), "{what}");
            for (g, w) in got.iter().zip(&want) {
                let vals = |b: &OrientedBox| {
                    let ScoredBox { score, x1, y1, x2, y2, .. } = b.detection;
                    let ObbBox { cx, cy, w, h, angle } = b.bbox;
                    [vec![score, x1, y1, x2, y2, cx, cy, w, h, angle], b.corners.concat()].concat()
                };
                assert_eq!(
                    (g.detection.class, &g.detection.name),
                    (w.detection.class, &w.detection.name),
                    "{what}"
                );
                assert!(vals(g).iter().zip(vals(w)).all(|(a, b)| (a - b).abs() < 0.01), "{what}");
            }
        };
        let nms = ObbNmsConfig { conf, ..Default::default() };
        let want = reference.predict(&picture.rgb, &nms).unwrap();
        let inside = |d: &&ObbDetection| {
            d.bbox.corners().iter().all(|[x, y]| (0.0..90.0).contains(x) && (0.0..50.0).contains(y))
        };
        let angles: Vec<_> = want.iter().filter(inside).map(|d| d.bbox.angle).collect();
        assert!(angles.iter().any(|a| *a < 0.7) && angles.iter().any(|a| *a > 0.9), "{name}");
        check(&format!(r#"{{"conf":{conf},"rect":false}}"#), &want, false);
        for max_det in [7, 300] {
            let cfg = ObbNmsConfig { iou: 0.2, max_det, agnostic: true, ..nms };
            let w = reference.predict(&picture.rgb, &cfg).unwrap();
            let pc = reference.predict(&picture.rgb, &ObbNmsConfig { agnostic: false, ..cfg }).unwrap();
            assert!(!(max_det == 300 && reference.head_mode() == HeadMode::O2m) || w != pc, "{name}");
            check(
                &format!(r#"{{"conf":{conf},"iou":0.2,"maxDet":{max_det},"agnosticNms":true,"rect":false}}"#),
                &w,
                false,
            );
        }
        check(
            &format!(r#"{{"conf":{conf}}}"#),
            &reference.predict_at(&picture.rgb, InputSize::rect(IMGSZ), &nms).unwrap(),
            false,
        );
        let mut exact_w = {
            let _g = no_grad();
            reference.forward(&input).unwrap().detections(&nms).unwrap().remove(0)
        };
        exact_w.retain_mut(|d| unletterbox(&d.bbox, &lb).map(|b| d.bbox = b).is_some());
        check(&format!(r#"{{"conf":{conf}}}"#), &exact_w, true);

        // Class filtering & per-class thresholds apply before NMS and maxDet.
        let all = find(&picture, &model, r#"{"conf":0,"maxDet":1000}"#).boxes;
        let mut outranked = 0;
        for class in 0..3 {
            let of_c: Vec<_> = all.iter().filter(|b| b.detection.class == class).cloned().collect();
            for n in [1, 3] {
                let w = &of_c[..n.min(of_c.len())];
                assert_eq!(
                    find(&picture, &model, &format!(r#"{{"conf":0,"maxDet":{n},"classes":[{class}]}}"#))
                        .boxes,
                    w,
                    "{name}"
                );
                outranked +=
                    usize::from(!w.is_empty() && all[..n].iter().all(|b| b.detection.class != class));
            }
        }
        assert!(outranked > 0, "{name}");

        let scores: Vec<_> =
            all.iter().map(|b| &b.detection).filter(|d| d.class == second).map(|d| d.score).collect();
        let (c_thr, own) = (scores[scores.len() / 4], scores[scores.len() * 3 / 4]);
        let keep = |c: u32, s: f32| (c == first && s >= c_thr) || (c == second && s >= own);
        let read = |max_det: usize, agnostic: bool| {
            let cfg = ObbNmsConfig { iou: 0.2, max_det, agnostic, ..Default::default() };
            let mut w = plain_reading(&reference, &input, keep, &cfg);
            w.retain_mut(|d| unletterbox(&d.bbox, &lb).map(|b| d.bbox = b).is_some());
            w.iter().map(|d| as_result(&picture, d)).collect::<Vec<_>>()
        };
        for max_det in [5, 1000] {
            let json = format!(
                r#"{{"conf":{c_thr},"perClassConf":{{"{second}":{own}}},"classes":["{}",{second}],"iou":0.2,"maxDet":{max_det},"agnosticNms":true}}"#,
                NAMES[first as usize]
            );
            assert_eq!(find(&picture, &model, &json).boxes, read(max_det, true), "{name} {json}");
        }
        let w1k = read(1000, true);
        let of = |c: u32| w1k.iter().map(|b| &b.detection).filter(move |d| d.class == c);
        assert!(of(first).count() > 0 && of(second).any(|d| d.score < c_thr), "{name}");
        assert!(reference.head_mode() == HeadMode::O2o || w1k != read(1000, false), "{name}");

        let best = all[0].detection.score;
        let at = |rest: &str| find(&picture, &model, &format!(r#"{{"conf":{best}{rest}}}"#)).boxes.len();
        assert!(at("") > 0 && at("") > at(r#","confInclusive":false"#), "{name}");
    }
}

#[test]
fn webgpu_finds_oriented_boxes_f32_and_f16() {
    if !has_gpu() {
        return;
    }
    let picture = Picture::new(90, 50);
    let json = r#"{"conf":0.3,"iou":1,"maxDet":1000}"#;
    for (files, precision, pixels, score) in [
        (vec![obb_v1(), obb_v2(), obb_o2o()], Precision::F32, 0.2, 1e-3),
        (vec![obb_v1(), obb_v2()], Precision::F16, 2.0, 0.05),
    ] {
        for bytes in files {
            let want = find(&picture, &detector(bytes.clone(), BackendChoice::Cpu), json).boxes;
            let load = LoadOptions { precision: Some(precision), ..load_options(BackendChoice::Webgpu) };
            let model = block_on(ObbDetector::load(bytes, load)).unwrap();
            assert_eq!(model.info().precision == precision, model.info().precision_fallback.is_none());
            let got = find(&picture, &model, json);
            assert_eq!(got.backend, Backend::Webgpu);
            let mut left = got.boxes;
            assert!(precision == Precision::F16 || left.len() == want.len());
            for w in want.iter().filter(|w| precision == Precision::F32 || w.detection.score > 0.3 + score) {
                let gap = |g: &OrientedBox| {
                    let to = |c: [f32; 2]| g.corners.iter().map(move |d| (c[0] - d[0]).hypot(c[1] - d[1]));
                    w.corners.iter().map(|&c| to(c).fold(f32::MAX, f32::min)).fold(0.0, f32::max)
                };
                let same = |g: &OrientedBox| {
                    g.detection.class == w.detection.class
                        && (g.detection.score - w.detection.score).abs() < score
                        && gap(g) < pixels
                };
                let nearest = (0..left.len())
                    .filter(|&i| same(&left[i]))
                    .min_by(|&a, &b| gap(&left[a]).total_cmp(&gap(&left[b])));
                left.swap_remove(nearest.unwrap_or_else(|| panic!("{precision:?}: {w:?}")));
            }
            assert!(left.iter().all(|g| g.detection.score < 0.3 + 2.0 * score), "{precision:?}");
        }
    }
}
