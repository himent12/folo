//! [`FoloObbModel`]: forward, files, fusing and transfer.

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad};
use folo_data::dataset::obb::ObbTarget;
use folo_nn::Module;
use folo_nn::io::{FloatDType, FoloFile, ModelFile, Purpose};
use folo_test_support::TestDir;

use crate::Detector;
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
        let all = decoded.iter().flat_map(|(_, s)| s).filter(|s| **s >= cfg.conf).count();
        let best = count(&ObbNmsConfig { max_det: 1000, ..cfg });
        assert_eq!(count(&multi), if o2o { best } else { all });
        assert!(all > best);
    }
    let m = FoloObbModel::new(&config(false, false)).unwrap();
    m.eval();
    let image = folo_data::Image::new(90, 40, [120, 60, 30]);
    let loose = ObbNmsConfig { conf: 0.0, max_det: 5, ..ObbNmsConfig::default() };
    assert_eq!(m.predict(&image, &loose).unwrap().len(), 5);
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
