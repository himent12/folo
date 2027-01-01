//! [`FoloObbModel`]: forward, files, fusing and transfer.

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad};
use folo_data::dataset::obb::ObbTarget;
use folo_nn::Module;
use folo_nn::io::{FloatDType, FoloFile, ModelFile, Purpose};
use folo_test_support::TestDir;

use crate::Detector;
use crate::decode::make_anchors;
use crate::model::{HeadMode, ModelConfig};
use crate::obb::*;
use crate::test_util::{assert_tensors_close, f32v, test_gpu};

fn config(v2: bool, o2o: bool) -> ModelConfig {
    let mut c = if v2 { ModelConfig::new_v2("n", 3) } else { ModelConfig::new("n", 3) }.unwrap();
    if o2o {
        c.head = "o2o".into();
    }
    c
}

fn images(n: usize) -> Tensor {
    Tensor::rand_uniform([n, 3, 64, 64], 0.0, 1.0, &mut Rng::seed(9))
}

fn targets() -> Vec<Vec<ObbTarget>> {
    let t = |class, b| ObbTarget { class, bbox: b };
    vec![
        vec![t(0, ObbBox::new(20., 30., 30., 12., 0.4)), t(2, ObbBox::new(45., 40., 16., 16., 0.1))],
        vec![t(1, ObbBox::new(32., 32., 50., 24., 1.3))],
    ]
}

fn outputs(o: &ObbOutput) -> [&Tensor; 3] {
    [&o.main.box_raw, &o.main.cls_raw, &o.main.angle_raw]
}

#[test]
fn every_parameter_learns_from_one_step() {
    for (v2, o2o) in [(false, false), (false, true), (true, false), (true, true)] {
        let m = FoloObbModel::new(&config(v2, o2o)).unwrap();
        m.train();
        let out = m.forward(&images(2)).unwrap();
        assert_eq!(out.main.box_raw.dims(), [2, 64, 84]);
        assert_eq!((out.main.cls_raw.dims(), out.main.angle_raw.dims()), (&[2, 3, 84][..], &[2, 1, 84][..]));
        assert_eq!((out.mode, out.o2o.is_some()), (HeadMode::O2m, o2o));
        assert_eq!(m.o2o_angle.is_some(), o2o && !v2);
        // A new head's boxes are upright on average.
        let logits = f32v(&out.main.angle_raw);
        let mean = logits.iter().map(|&x| angle_from_logit(x)).sum::<f32>() / logits.len() as f32;
        assert!(mean.abs() < 0.2, "mean angle {mean}");
        let loss = obb_training_loss(&out, &targets(), &ObbLossConfig::default(), 0, 10).unwrap();
        assert!(loss.num_fg > 0 && loss.items.total().is_finite());
        let grads = loss.total.backward().unwrap();
        let mut learned = Vec::new();
        for (name, p) in m.named_parameters() {
            let g = f32v(grads.get(&p).unwrap_or_else(|| panic!("no gradient for {name}")));
            assert!(g.iter().all(|v| v.is_finite()), "{name}");
            // The one-to-one branch has one anchor per object, so some levels have no box to learn from.
            let one_to_one = name.starts_with("head.o2o.box.") || name.starts_with("o2o_angle.");
            let learns = g.iter().any(|v| *v != 0.0);
            assert!(learns || one_to_one, "zero gradient on {name}");
            if learns {
                learned.push(name);
            }
        }
        for branch in ["head.o2o.box.", "o2o_angle."] {
            assert_eq!(learned.iter().any(|n| n.starts_with(branch)), o2o && !v2, "{branch}");
        }
    }
}

#[test]
fn files_keep_the_model_and_its_task() {
    let dir = TestDir::new("obb-files");
    for (v2, o2o) in [(false, true), (true, false)] {
        let mut m = FoloObbModel::with_rng(&config(v2, o2o), &mut Rng::seed(4)).unwrap();
        m.set_classes(["ship", "plane", "truck"].map(String::from).to_vec()).unwrap();
        m.set_imgsz(64);
        m.eval();
        let _g = no_grad();
        let (x, path) = (images(2), dir.join(format!("m{v2}.folo")));
        let want = m.forward(&x).unwrap();
        m.save(&path).unwrap();

        let file = FoloFile::open(&path).unwrap();
        assert_eq!(file.task().as_str(), "obb");
        // The keys every task file has.
        let meta = file.as_custom_metadata().unwrap();
        let config: serde_json::Value = meta.parse_config().unwrap();
        let base = if v2 { "folo2-n" } else { "folo-n" };
        assert_eq!((meta.arch.as_str(), &config["arch"]), (format!("{base}-obb").as_str(), &base.into()));
        assert_eq!((&config["family"], &config["spec"]), (&"folo-obb".into(), &1.into()));
        assert_eq!((&config["classes"][2], &config["imgsz"]), (&"truck".into(), &64.into()));
        assert_eq!(config["detector"], serde_json::to_value(m.config().unwrap()).unwrap());
        assert!(ModelFile::open(&path).is_err(), "a detection loader must refuse it");
        let back = FoloObbModel::open(&path).unwrap();
        assert_eq!((back.classes(), back.imgsz(), back.arch()), (m.classes(), 64, m.arch()));
        assert_eq!(back.head_mode(), if o2o { HeadMode::O2o } else { HeadMode::O2m });
        for (a, b) in outputs(&back.forward(&x).unwrap()).iter().zip(outputs(&want)) {
            assert_eq!(f32v(a), f32v(b));
        }

        // A fused half-precision export loads for inference only.
        let small = dir.join(format!("half{v2}.folo"));
        m.export(&small, FloatDType::F16).unwrap();
        let fused = FoloFile::open(&small).unwrap();
        assert!(FoloObbModel::from_file(&fused, Purpose::Training).is_err());
        let fused = FoloObbModel::from_file(&fused, Purpose::Inference).unwrap();
        assert!(fused.is_fused());
        for (a, b) in outputs(&fused.forward(&x).unwrap()).iter().zip(outputs(&want)) {
            assert_tensors_close(a, b, 0.05, "half precision");
        }

        m.fuse().unwrap();
        m.fuse().unwrap();
        assert!(m.named_tensors().iter().all(|t| !t.name.contains(".bn.")));
        for (a, b) in outputs(&m.forward(&x).unwrap()).iter().zip(outputs(&want)) {
            assert_tensors_close(a, b, 1e-3, "fused");
        }
    }
}

#[test]
fn detection_weights_transfer_and_unsupported_configs_fail() {
    let dir = TestDir::new("obb-transfer");
    let source = Detector::from_model_config(&config(false, false), &mut Rng::seed(77)).unwrap();
    let path = dir.join("detect.folo");
    source.as_v1().unwrap().save(&path).unwrap();
    let file = ModelFile::open(&path).unwrap();
    let m = FoloObbModel::new(&config(false, true)).unwrap();
    let angle = f32v(&m.angle.levels[0].conv0.conv.weight);
    m.transfer_from(&file).unwrap();
    let find = |m: &dyn Module, name: &str| {
        f32v(&m.named_tensors().into_iter().find(|t| t.name == name).unwrap().tensor)
    };
    for name in ["backbone.stem.conv.weight", "neck.out5.cv2.conv.weight", "head.box.p4.out.weight"] {
        assert_eq!(find(&m, name), find(&source, name), "{name}");
    }
    assert_eq!(find(&m, "head.o2o.box.p4.out.weight"), find(&source, "head.box.p4.out.weight"));
    assert_eq!(f32v(&m.angle.levels[0].conv0.conv.weight), angle);
    assert!(FoloObbModel::from_file(file.as_folo_file(), Purpose::Inference).is_err());

    for change in [
        (|c| c.dfl_margin = 4) as fn(&mut ModelConfig),
        |c| c.iou_head = Some(true),
        |c| c.fdr_loops = Some(2),
        |c| c.sparse_refine_k = Some(32),
    ] {
        let mut c = config(true, false);
        change(&mut c);
        assert!(FoloObbModel::new(&c).is_err());
    }
    let mut plain = FoloObbModel::new(&config(false, false)).unwrap();
    assert!(plain.set_head_mode(HeadMode::O2o).is_err());
    assert!(plain.set_classes(vec!["one".into()]).is_err());
}

#[test]
fn detections_agree_with_the_full_decode() {
    for o2o in [false, true] {
        let m = FoloObbModel::new(&config(false, o2o)).unwrap();
        m.eval();
        let _g = no_grad();
        let mut out = m.forward(&images(2)).unwrap();
        let (dims, mut rng) = (out.main.cls_raw.dims().to_vec(), Rng::seed(2));
        out.main.cls_raw = Tensor::rand_uniform(dims, -4.0, 1.0, &mut rng);
        let cfg = ObbNmsConfig { conf: 0.3, iou: 1.0, max_det: 50, ..ObbNmsConfig::default() };
        let decoded = out.decode_images().unwrap();
        for (dets, (boxes, scores)) in out.detections(&cfg).unwrap().iter().zip(&decoded) {
            let mut want: Vec<ObbDetection> = boxes
                .iter()
                .zip(scores.chunks(3))
                .map(|(&bbox, s)| {
                    let c = (0..3).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap();
                    ObbDetection { bbox, score: s[c], class: c as u32 }
                })
                .filter(|d| d.score >= cfg.conf)
                .collect();
            want.sort_by(|a, b| b.score.total_cmp(&a.score));
            want.truncate(50);
            assert_eq!(dets, &want);
        }
        let multi = ObbNmsConfig { multi_label: true, max_det: 1000, ..cfg };
        let count = |c: &ObbNmsConfig| out.detections(c).unwrap().iter().map(Vec::len).sum::<usize>();
        // Without NMS there are at most as many rows as anchors.
        let most = if o2o { out.anchors.len() } else { usize::MAX };
        let named = |s: &[f32]| s.iter().filter(|s| **s >= cfg.conf).count();
        let all: usize = decoded.iter().map(|(_, s)| named(s).min(most)).sum();
        assert_eq!(count(&multi), all);
        assert!(all > count(&ObbNmsConfig { max_det: 1000, ..cfg }));
    }
    let m = FoloObbModel::new(&config(false, false)).unwrap();
    m.eval();
    let image = folo_data::Image::new(90, 40, [120, 60, 30]);
    let loose = ObbNmsConfig { conf: 0.0, max_det: 5, ..ObbNmsConfig::default() };
    assert_eq!(m.predict(&image, &loose).unwrap().len(), 5);
}

/// Random outputs of `mode` for one 64-pixel image, and its anchors' boxes and scores.
fn random_output(mode: HeadMode, seed: u64) -> (ObbOutput, Vec<ObbBox>, Vec<f32>) {
    let (anchors, mut rng) = (make_anchors(64, 64, &[8, 16, 32], 0.5), Rng::seed(seed));
    let mut t = |c: usize| Tensor::rand_uniform([1, c, 84], -3.0, 3.0, &mut rng);
    let main = ObbBranch { box_raw: t(64), cls_raw: t(3), angle_raw: t(1) };
    let out = ObbOutput { main, o2o: None, mode, anchors, reg_max: 16, num_classes: 3 };
    let (boxes, scores) = out.decode_images().unwrap().remove(0);
    (out, boxes, scores)
}

#[test]
fn one_to_one_detections_follow_the_detectors_rule() {
    // The detectors' own selection, on boxes that only carry their anchor's number.
    let numbered: Vec<_> = (0..84).map(|a| crate::Xyxy::new(a as f32, 0.0, a as f32 + 1.0, 1.0)).collect();
    // From spread scores to logits so high that most scores round to 1.
    for logits in [[-3.0, 3.0], [14.0, 24.0]] {
        let mut out = random_output(HeadMode::O2o, 8).0;
        out.main.cls_raw = Tensor::rand_uniform([1, 3, 84], logits[0], logits[1], &mut Rng::seed(3));
        let (boxes, scores) = out.decode_images().unwrap().remove(0);
        for (multi_label, max_det, conf) in [
            (false, 10, 0.0),
            (true, 10, 0.0),
            (true, 300, 0.0),
            (true, 84, 0.6),
            (false, 84, 0.6),
            (true, 1, 0.0),
        ] {
            let cfg = ObbNmsConfig { conf, max_det, multi_label, ..ObbNmsConfig::default() };
            for classes in [None, Some(vec![1]), Some(vec![2, 0])] {
                let got = out.detections_of(classes.as_deref(), &cfg).unwrap().remove(0);
                let rule = crate::NmsConfig { conf, max_det, multi_label, classes, ..Default::default() };
                let want: Vec<ObbDetection> = crate::nms::topk_detections(&numbered, &scores, 3, &rule)
                    .iter()
                    .map(|d| ObbDetection { bbox: boxes[d.bbox.x1 as usize], score: d.score, class: d.class })
                    .collect();
                assert_eq!(got, want, "{rule:?}");
                assert!(!want.is_empty());
                if rule.classes.is_none() {
                    assert_eq!(out.detections(&cfg).unwrap()[0], want);
                }
            }
        }
    }
}

#[test]
fn other_classes_take_no_place_from_the_wanted_ones() {
    for mode in [HeadMode::O2m, HeadMode::O2o] {
        let (mut out, boxes, _) = random_output(mode, 8);
        // Class 0 is better than class 1 at every anchor.
        let ahead = Tensor::from_vec(vec![8.0f32, 0.0, 0.0], [1, 3, 1]).unwrap();
        out.main.cls_raw = out.main.cls_raw.add(&ahead).unwrap();
        let scores = out.decode_images().unwrap().remove(0).1;
        let mut ones: Vec<ObbDetection> = boxes
            .iter()
            .zip(scores.chunks(3))
            .map(|(&bbox, s)| ObbDetection { bbox, score: s[1], class: 1 })
            .filter(|d| d.score >= 0.25)
            .collect();
        ones.sort_by(|a, b| b.score.total_cmp(&a.score));
        assert!(ones.len() > 20);
        for agnostic in [false, true] {
            // Fewer places than class 0 has boxes, for the result and for the candidates.
            let cfg = ObbNmsConfig {
                max_det: 5,
                max_candidates: 20,
                agnostic,
                multi_label: true,
                ..ObbNmsConfig::default()
            };
            assert!(out.detections(&cfg).unwrap()[0].iter().all(|d| d.class == 0));
            let want = if mode == HeadMode::O2m { obb_nms(&ones, &cfg) } else { ones[..5].to_vec() };
            assert_eq!(want.len(), 5);
            assert_eq!(out.detections_of(Some(&[1]), &cfg).unwrap()[0], want, "{mode:?} {agnostic}");
            // No anchor has it as its best class.
            let best = ObbNmsConfig { conf: 0.0, multi_label: false, ..cfg };
            assert!(out.detections_of(Some(&[1]), &best).unwrap()[0].is_empty());
            assert!(out.detections_of(Some(&[7]), &cfg).unwrap()[0].is_empty(), "no such class");
        }
    }
}

#[test]
fn the_few_anchors_of_a_wanted_class_are_found_behind_many_others() {
    for mode in [HeadMode::O2m, HeadMode::O2o] {
        let mut out = random_output(mode, 8).0;
        out.main.box_raw = Tensor::zeros([1, 64, 84]);
        out.main.angle_raw = Tensor::zeros([1, 1, 84]);
        // Class 1 is the best class at the last 4 anchors only, with lower scores than the others have elsewhere.
        let row = |many: f32, few: f32| [vec![many; 80], vec![few; 4]].concat();
        let logits = [row(2.0, -6.0), row(-3.0, -1.0), row(2.0, -6.0)].concat();
        out.main.cls_raw = Tensor::from_vec(logits, [1, 3, 84]).unwrap();
        for multi_label in [false, true] {
            let cfg = ObbNmsConfig {
                conf: 0.01,
                iou: 1.0,
                max_det: 4,
                max_candidates: 4,
                multi_label,
                ..ObbNmsConfig::default()
            };
            assert!(out.detections(&cfg).unwrap()[0].iter().all(|d| d.class != 1));
            let found = out.detections_of(Some(&[1]), &cfg).unwrap().remove(0);
            assert_eq!(found.len(), 4, "{mode:?} {multi_label}");
            assert!(found.iter().all(|d| d.class == 1 && d.score > 0.2), "{mode:?} {multi_label}: {found:?}");
        }
    }
}

#[test]
fn the_confidence_limit_is_exact_near_one_and_zero() {
    for mode in [HeadMode::O2m, HeadMode::O2o] {
        let (mut out, ..) = random_output(mode, 8);
        // From scores that round to 1 down to ones near 0.
        out.main.cls_raw =
            Tensor::from_vec((0..252).map(|i| 25.0 - 0.2 * i as f32).collect(), [1, 3, 84]).unwrap();
        let scores = out.decode_images().unwrap().remove(0).1;
        assert_eq!(scores[0], 1.0);
        for conf in [1.0, 0.999_999_9, 0.9999, 0.5, 1e-3, 1e-9, 0.0] {
            let cfg = ObbNmsConfig { conf, iou: 1.0, max_det: 1000, ..ObbNmsConfig::default() };
            let best = |row: &[f32]| row.iter().fold(0.0f32, |m, &s| m.max(s)) >= conf;
            assert_eq!(out.detections(&cfg).unwrap()[0].len(), scores.chunks(3).filter(|r| best(r)).count());
            let all = ObbNmsConfig { multi_label: true, ..cfg };
            let most = if mode == HeadMode::O2o { 84 } else { usize::MAX };
            let named = scores.iter().filter(|s| **s >= conf).count();
            assert_eq!(out.detections(&all).unwrap()[0].len(), named.min(most));
        }
    }
}

#[test]
fn outputs_that_do_not_fit_together_are_errors() {
    let (good, ..) = random_output(HeadMode::O2m, 8);
    let cfg = ObbNmsConfig::default();
    assert!(good.detections(&cfg).is_ok());
    let fails = |change: fn(&mut ObbOutput)| {
        let mut out = good.clone();
        change(&mut out);
        let targets = [vec![ObbTarget { class: 0, bbox: ObbBox::new(30., 30., 40., 20., 0.2) }]];
        let loss = ObbLossConfig::default();
        out.detections(&cfg).is_err()
            && out.decode_images().is_err()
            && obb_loss(&out.main, &out.anchors, out.reg_max, &targets, &loss).is_err()
    };
    assert!(fails(|o| o.anchors.strides.clear()));
    assert!(fails(|o| o.anchors.strides[3] = 0.0));
    assert!(fails(|o| o.anchors.strides[3] = f32::NAN));
    assert!(fails(|o| o.anchors.points.truncate(5)));
    assert!(fails(|o| o.anchors.points[0][0] = f32::NAN));
    assert!(fails(|o| o.anchors.points[2][1] = f32::MAX));
    assert!(fails(|o| o.reg_max = usize::MAX));
    assert!(fails(|o| {
        o.reg_max = 1;
        o.main.box_raw = Tensor::zeros([1, 4, 84]);
    }));
}

#[test]
fn gpu_outputs_and_gradients_match_the_cpu() {
    let Some(gpu) = test_gpu() else { return };
    let mut m = FoloObbModel::new(&config(false, false)).unwrap();
    m.train();
    let (x, cfg) = (images(2), ObbLossConfig::default());
    let step = |m: &FoloObbModel, x: &Tensor| {
        let out = m.forward(x).unwrap();
        let loss = obb_training_loss(&out, &targets(), &cfg, 0, 10).unwrap();
        let g = loss.total.backward().unwrap();
        (loss.items, f32v(g.get(&m.angle.levels[0].out.weight).unwrap()))
    };
    let (want, want_grad) = step(&m, &x);
    m.to_device(gpu).unwrap();
    assert_eq!(m.device(), gpu);
    let (got, grad) = step(&m, &x.to_device(gpu).unwrap());
    assert!((got.total() - want.total()).abs() < 2e-2 * want.total(), "{got:?} {want:?}");
    let scale = want_grad.iter().fold(0.0f32, |s, v| s.max(v.abs()));
    crate::test_util::assert_slice_close(&grad, &want_grad, 0.05 * scale, "angle gradient");
    assert_eq!(x.dtype(), DType::F32);
}
