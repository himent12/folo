//! Tests of depth models, their loss, metrics, files and training.

use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::dataset::depth::{
    DepthBatch, DepthDataset, DepthLoaderConfig, DepthMap, DepthSample, SyntheticDepth, SyntheticDepthConfig,
    epoch_batches,
};
use folo_data::{Image, Letterbox, Split};
use folo_nn::io::{FoloFile, ModelConfig, Purpose};
use folo_nn::{Module, RunningStats};
use folo_test_support::TestDir;

use super::eval::{map_fits, taps, unletterbox};
use super::*;
use crate::export::onnx::proto::Dim;
use crate::export::onnx::{DynamicAxes, OnnxOptions};
use crate::model::v2::FoloV2Config;
use crate::model::{Detector, HeadMode};
use crate::task_head::tests::{assert_same, configs, random_images, randomize};
use crate::test_util::{f32v, test_gpu_context};

const RANGE: DepthRange = DepthRange { min_depth: 0.5, max_depth: 12.0 };

fn model(cfg: &ModelConfig, seed: u64) -> FoloDepthModel {
    let m = FoloDepthModel::new(cfg, RANGE, &mut Rng::seed(seed)).unwrap();
    randomize(&m, seed + 1);
    m
}

fn rooms(images: usize) -> SyntheticDepth {
    let cfg = SyntheticDepthConfig { images, width: 64, height: 48, val_fraction: 0.0, ..Default::default() };
    SyntheticDepth::new(cfg, Split::Train).unwrap()
}

fn batches(data: &dyn DepthDataset, batch_size: usize, imgsz: u32) -> Vec<DepthBatch> {
    let cfg = DepthLoaderConfig { batch_size, imgsz, shuffle: false, flip_lr: 0.0, ..Default::default() };
    epoch_batches(data, &cfg, 0).unwrap().map(|b| b.unwrap()).collect()
}

fn without_depth(batch: &DepthBatch) -> DepthBatch {
    DepthBatch { depths: vec![0.0; batch.depths.len()], ..batch.clone() }
}

fn state(m: &FoloDepthModel) -> Vec<(String, Vec<f32>)> {
    m.named_tensors().iter().map(|n| (n.name.clone(), f32v(&n.tensor))).collect()
}

fn error<T>(r: crate::Result<T>) -> String {
    r.err().expect("an error").to_string()
}

#[test]
fn levels_are_those_of_the_detection_head() {
    let x = random_images([1, 3, 64, 96], 1);
    // The full v2 neck has gates and a mix after it, which the plain one does not.
    let full =
        FoloV2Config::new("n", 2).unwrap().with_mhc_neck(true).with_area_attn(true).with_aifi_layers(1);
    let full = full.to_model_config().unwrap();
    let v2 = || FoloV2Config::new("n", 2).unwrap();
    let pretrained = [
        v2().with_vit_backbone(Some("vit_t".into())),
        v2().with_convnext_backbone(Some("convnext_t".into())),
    ];
    let pretrained = pretrained.map(|c| c.to_model_config().unwrap());
    for cfg in configs(2).into_iter().chain([full]).chain(pretrained) {
        for training in [true, false] {
            let m = model(&cfg, 3);
            m.set_training(training);
            let _g = no_grad();
            let levels = m.levels(&x).unwrap();
            // Training mode moves the running statistics, but does not read them.
            let (_, want) = m.detector().forward_head_with_pyramid(&x, HeadMode::O2m).unwrap();
            for (got, want) in levels.iter().zip(want.iter().rev()) {
                assert_eq!(f32v(got), f32v(want), "{} training {training}", m.arch());
            }
            assert_eq!(levels.len(), if m.detector().is_v2() { 4 } else { 3 });
            if let Some(p2) = levels.get(3) {
                assert_eq!(p2.dims()[2..], [16, 24]);
            }
        }
    }
}

#[test]
fn v1_depths_stay_in_range_and_fusing_keeps_them() {
    check_depths(&configs(1)[0]);
}

#[test]
fn v2_depths_stay_in_range_and_fusing_keeps_them() {
    check_depths(&configs(1)[1]);
}

fn check_depths(cfg: &ModelConfig) {
    let x = random_images([2, 3, 64, 96], 2);
    let mut m = model(cfg, 7);
    assert!(m.is_training());
    m.eval();
    let _g = no_grad();
    let want = m.forward(&x).unwrap();
    assert_eq!((want.dims(), want.dtype()), (&[2, 1, 16, 24][..], DType::F32));
    assert!(f32v(&want).iter().all(|&d| RANGE.contains(d)));
    m.fuse().unwrap();
    assert!(m.is_fused() && !m.named_tensors().iter().any(|t| t.name.contains(".bn.")));
    assert_same(&m.forward(&x).unwrap(), &want, 1e-4, &m.arch());
    assert!(error(m.forward(&random_images([1, 3, 64, 40], 2))).contains("multiple"));

    let Some((device, ctx)) = test_gpu_context() else { return };
    m.to_device(device).unwrap();
    let on_gpu = x.to_device(device).unwrap();
    assert_same(&m.forward(&on_gpu).unwrap(), &want, 1e-3, "GPU");
    if ctx.caps().shader_f16 {
        m.to_dtype(DType::F16).unwrap();
        let half = m.forward(&on_gpu.to_dtype(DType::F16).unwrap()).unwrap();
        assert_eq!(half.dtype(), DType::F32);
        assert_same(&half, &want, 2e-2, "GPU F16");
    }
}

#[test]
fn the_head_is_not_part_of_the_model() {
    for cfg in configs(5) {
        let det = Detector::from_model_config(&cfg, &mut Rng::seed(1)).unwrap();
        let backbone = f32v(&det.named_parameters()[0].1);
        let m = FoloDepthModel::from_detector(det, RANGE, &mut Rng::seed(2)).unwrap();
        let names: Vec<_> = m.named_tensors().into_iter().map(|t| t.name).collect();
        assert!(names.iter().all(|n| ["backbone.", "neck.", "depth."].iter().any(|p| n.starts_with(p))));
        assert!(names.contains(&"depth.stage1.lateral.conv.weight".to_string()), "{names:?}");
        assert_eq!(f32v(&m.named_parameters()[0].1), backbone, "pretrained weights stay");
        assert_eq!(m.decoder().width() % 8, 0);
    }
    let mut det = Detector::from_model_config(&configs(1)[0], &mut Rng::seed(1)).unwrap();
    for (min_depth, max_depth) in [(0.0, 1.0), (2.0, 2.0), (f32::NAN, 1.0), (1.0, f32::INFINITY)] {
        let range = DepthRange { min_depth, max_depth };
        assert!(error(range.check()).contains("0 < min_depth < max_depth"), "{range:?}");
    }
    det.fuse().unwrap();
    assert!(error(FoloDepthModel::from_detector(det, RANGE, &mut Rng::seed(2))).contains("not fused"));
}

#[test]
fn files_round_trip() {
    let dir = TestDir::new("depth-files");
    let x = random_images([1, 3, 64, 64], 5);
    let _g = no_grad();
    for (cfg, arch) in configs(3).iter().zip(["folo-n-depth", "folo2-n-depth"]) {
        let mut m = model(cfg, 11);
        m.set_imgsz(320);
        m.eval();
        let want = f32v(&m.forward(&x).unwrap());
        let path = dir.join(format!("{arch}.folo"));
        m.save(&path).unwrap();
        let file = FoloFile::open(&path).unwrap();
        let meta = file.as_custom_metadata().unwrap();
        assert_eq!((meta.task.as_str(), meta.arch.as_str(), meta.fused), ("depth", arch, false));
        assert_eq!(
            (meta.config["family"].as_str(), meta.config["spec"].as_u64()),
            (Some("folo-depth"), Some(1))
        );
        assert_eq!(meta.config["max_depth"], 12.0);
        let back = FoloDepthModel::open(&path).unwrap();
        assert_eq!((back.range(), back.imgsz(), back.is_training()), (RANGE, 320, false));
        assert_eq!(f32v(&back.forward(&x).unwrap()), want);
        assert!(FoloDepthModel::from_file(&file, Purpose::Training).is_ok());

        m.fuse().unwrap();
        m.to_dtype(DType::F16).unwrap();
        m.save(&path).unwrap();
        // As for every task, `F16` files load as `F32`.
        let back = FoloDepthModel::open(&path).unwrap();
        assert!(back.is_fused() && back.dtype() == DType::F32);
        let half = Tensor::from_vec(f32v(&back.forward(&x).unwrap()), [1, 1, 16, 16]).unwrap();
        assert_same(&half, &Tensor::from_vec(want, [1, 1, 16, 16]).unwrap(), 1e-2, "F16 file");
        assert!(FoloDepthModel::from_file(&FoloFile::open(&path).unwrap(), Purpose::Training).is_err());
    }
    let seg = crate::segment::FoloSegmentModel::new(&configs(1)[0], &mut Rng::seed(0)).unwrap();
    seg.save(dir.join("seg.folo")).unwrap();
    let e = error(FoloDepthModel::open(dir.join("seg.folo")));
    assert!(e.contains("holds a `segment` model, not a `depth` model"), "{e}");
}

/// `(silog, gradient)` of the definition, for one image.
fn reference_loss(pred: &[f32], truth: &[f32], [h, w]: [usize; 2], cfg: &DepthLossConfig) -> [f64; 2] {
    let ok = |i: usize| RANGE.contains(truth[i]);
    let d = |i: usize| f64::from(pred[i]).ln() - f64::from(truth[i]).ln();
    let all: Vec<f64> = (0..h * w).filter(|&i| ok(i)).map(d).collect();
    let mean = |f: fn(f64) -> f64| all.iter().map(|&v| f(v)).sum::<f64>() / all.len() as f64;
    let silog = (mean(|v| v * v) - f64::from(cfg.variance_focus) * mean(|v| v).powi(2) + 1e-6).sqrt();
    let mut grad = 0.0;
    for step in (0..cfg.grad_scales).map(|k| 1 << k) {
        let (mut sum, mut n) = (0.0, 0);
        for y in (0..h).step_by(step) {
            for x in (0..w).step_by(step).filter(|x| ok(y * w + x)) {
                let i = y * w + x;
                n += 1;
                for (inside, j) in [(x + step < w, i + step), (y + step < h, i + step * w)] {
                    if inside && ok(j) {
                        sum += (d(j) - d(i)).abs();
                    }
                }
            }
        }
        grad += if n == 0 { 0.0 } else { sum / f64::from(n) };
    }
    [silog * f64::from(cfg.silog_gain), grad * f64::from(cfg.grad_gain)]
}

/// Depths between 1 and 6, and truths of which some are missing, out of range or not finite.
fn random_depths(dims: [usize; 4], seed: u64) -> (Tensor, Tensor) {
    let mut rng = Rng::seed(seed);
    let pred = Tensor::rand_uniform(dims, 1.0, 6.0, &mut rng);
    let mut truth = f32v(&Tensor::rand_uniform(dims, 1.0, 6.0, &mut rng));
    for (i, t) in truth.iter_mut().enumerate() {
        *t = [0.0, -1.0, 80.0, 0.1, f32::NAN, f32::INFINITY].get(i * 7 % 23).copied().unwrap_or(*t);
    }
    (pred, Tensor::from_vec(truth, dims).unwrap())
}

#[test]
fn the_loss_follows_its_definition() {
    let (pred, truth) = random_depths([3, 1, 9, 13], 1);
    // The second image has no measured depth, and does not count.
    let mut t = f32v(&truth);
    t[117..234].fill(0.0);
    let truth = Tensor::from_vec(t.clone(), [3, 1, 9, 13]).unwrap();
    let p = f32v(&pred);
    for cfg in [
        DepthLossConfig::default(),
        DepthLossConfig { variance_focus: 0.5, silog_gain: 2.0, grad_gain: 0.1, grad_scales: 1 },
        DepthLossConfig { variance_focus: 0.0, grad_scales: 9, ..Default::default() },
        DepthLossConfig { grad_gain: 0.0, ..Default::default() },
    ] {
        let loss = depth_loss(&pred, &truth, &RANGE, &cfg).unwrap();
        let want = [0, 234].map(|i| reference_loss(&p[i..i + 117], &t[i..i + 117], [9, 13], &cfg));
        let want = [0, 1].map(|k| ((want[0][k] + want[1][k]) / 2.0) as f32);
        let got = [loss.items.silog, loss.items.grad];
        assert!(
            got.iter().zip(want).all(|(g, w)| (g - w).abs() <= 1e-5 * w.abs()),
            "{cfg:?}: {got:?} is not {want:?}"
        );
        assert!((f32v(&loss.total)[0] - loss.items.total()).abs() < 1e-5);
        assert_eq!((loss.images, loss.pixels), (2, t.iter().filter(|&&t| RANGE.contains(t)).count()));
        if let Some((device, _)) = test_gpu_context() {
            let gpu = depth_loss(&pred.to_device(device).unwrap(), &truth, &RANGE, &cfg).unwrap();
            assert!((gpu.items.total() - loss.items.total()).abs() < 1e-4 * loss.items.total());
        }
    }

    // A wrong scale costs nothing when only the variance counts, and a perfect prediction costs nothing at all.
    let clean = Tensor::rand_uniform([1, 1, 8, 8], 1.0, 4.0, &mut Rng::seed(4));
    let only_variance = DepthLossConfig { variance_focus: 1.0, ..Default::default() };
    let scaled = clean.mul_scalar(2.5).unwrap();
    assert!(depth_loss(&scaled, &clean, &RANGE, &only_variance).unwrap().items.total() < 2e-3);
    assert!(depth_loss(&scaled, &clean, &RANGE, &DepthLossConfig::default()).unwrap().items.silog > 0.3);
    let perfect = clean.clone().requires_grad_();
    let loss = depth_loss(&perfect, &clean, &RANGE, &DepthLossConfig::default()).unwrap();
    assert!(loss.items.total() < 2e-3);
    let grads = loss.total.backward().unwrap();
    assert!(f32v(grads.get(&perfect).unwrap()).iter().all(|g| g.is_finite()));
}

#[test]
fn loss_gradients_match_finite_differences() {
    let (pred, truth) = random_depths([2, 1, 6, 7], 12);
    let check = GradCheck { eps: 2e-3, atol: 2e-3, rtol: 1e-2, max_checks: 0, ..Default::default() };
    for cfg in [
        DepthLossConfig { grad_gain: 0.0, ..Default::default() },
        DepthLossConfig { silog_gain: 0.0, grad_gain: 1.0, grad_scales: 3, ..Default::default() },
        DepthLossConfig::default(),
    ] {
        let f = |x: &[Tensor]| Ok(depth_loss(&x[0], &truth, &RANGE, &cfg).unwrap().total);
        grad_check_with(f, std::slice::from_ref(&pred), &check).unwrap_or_else(|e| panic!("{cfg:?}: {e}"));
    }
    // Pixels without a usable depth do not learn.
    let leaf = pred.clone().requires_grad_();
    let grads = depth_loss(&leaf, &truth, &RANGE, &Default::default()).unwrap().total.backward().unwrap();
    for (g, t) in f32v(grads.get(&leaf).unwrap()).into_iter().zip(f32v(&truth)) {
        assert_eq!(g != 0.0, RANGE.contains(t), "gradient {g} at depth {t}");
    }
}

#[test]
fn the_loss_checks_its_input() {
    let (pred, truth) = random_depths([1, 1, 4, 4], 1);
    let ok = DepthLossConfig::default();
    let nothing = Tensor::zeros([1, 1, 4, 4]);
    let leaf = pred.clone().requires_grad_();
    let loss = depth_loss(&leaf, &nothing, &RANGE, &ok).unwrap();
    assert_eq!((loss.images, loss.pixels, loss.items), (0, 0, DepthLossItems::default()));
    assert!(f32v(loss.total.backward().unwrap().get(&leaf).unwrap()).iter().all(|&g| g == 0.0));
    let broken = pred.mul_scalar(f32::NAN).unwrap();
    assert!(!depth_loss(&broken, &truth, &RANGE, &ok).unwrap().items.total().is_finite());

    // What the model says where nothing was measured does not matter, even when it has no logarithm.
    let usable: Vec<bool> = f32v(&truth).iter().map(|&t| RANGE.contains(t)).collect();
    let mut odd = f32v(&pred);
    let bad = [0.0, -2.0, f32::NAN, f32::INFINITY];
    odd.iter_mut().zip(&usable).filter(|(_, u)| !**u).zip(bad.iter().cycle()).for_each(|((p, _), &b)| *p = b);
    assert!(usable.iter().filter(|u| !**u).count() >= 2, "{usable:?}");
    let run = |values: Vec<f32>, device: Device| {
        let p = Tensor::from_vec(values, [1, 1, 4, 4]).unwrap().to_device(device).unwrap().requires_grad_();
        let loss = depth_loss(&p, &truth, &RANGE, &ok).unwrap();
        let grads = loss.total.backward().unwrap();
        (loss.items, f32v(grads.get(&p).unwrap()))
    };
    for device in [Some(Device::Cpu), test_gpu_context().map(|(device, _)| device)].into_iter().flatten() {
        let (got, want) = (run(odd.clone(), device), run(f32v(&pred), device));
        assert_eq!(got, want, "{device:?}");
        assert!(got.1.iter().zip(&usable).all(|(g, u)| g.is_finite() && (*g != 0.0) == *u), "{:?}", got.1);
    }

    let small = truth.narrow(2, 0, 2).unwrap();
    assert!(error(depth_loss(&pred, &small, &RANGE, &ok)).contains("measured ones"));
    let flat = pred.reshape([1, 4, 4]).unwrap();
    assert!(error(depth_loss(&flat, &flat, &RANGE, &ok)).contains("[B, 1, H, W]"));
    for (cfg, part) in [
        (DepthLossConfig { variance_focus: 1.5, ..ok }, "variance_focus"),
        (DepthLossConfig { silog_gain: f32::NAN, ..ok }, "silog_gain"),
        (DepthLossConfig { grad_gain: -1.0, ..ok }, "grad_gain"),
        (DepthLossConfig { grad_scales: 40, ..ok }, "grad_scales"),
    ] {
        assert!(error(depth_loss(&pred, &truth, &RANGE, &cfg)).contains(part), "{part}");
    }
}

fn line(depths: &[f32]) -> DepthMap {
    DepthMap::new(depths.len() as u32, 1, depths.to_vec()).unwrap()
}

#[test]
fn metrics_match_values_worked_out_by_hand() {
    let range = DepthRange { min_depth: 1.0, max_depth: 10.0 };
    let mut eval = DepthEvaluator::new(DepthEvalConfig { range, median_scaling: false }).unwrap();
    // 0, NaN and 40 are not usable. 100 is clipped to 10.
    let truth = line(&[2.0, 4.0, 5.0, 8.0, 0.0, f32::NAN, 40.0]);
    let pred = line(&[2.0, 6.0, 100.0, 7.0, 3.0, 3.0, 3.0]);
    let m = eval.add_image(&pred, &truth).unwrap().unwrap();
    let logs = [0.0, 1.5f64.ln(), 2f64.ln(), 0.875f64.ln()];
    let (mean, square) = (logs.iter().sum::<f64>() / 4.0, logs.iter().map(|l| l * l).sum::<f64>() / 4.0);
    let want = DepthMetrics {
        abs_rel: (0.0 + 0.5 + 1.0 + 0.125) / 4.0,
        sq_rel: (0.0 + 1.0 + 5.0 + 0.125) / 4.0,
        rmse: ((0.0 + 4.0 + 25.0 + 1.0) / 4.0f64).sqrt(),
        rmse_log: square.sqrt(),
        silog: 100.0 * (square - mean * mean).sqrt(),
        delta1: 0.5,
        delta2: 0.75,
        delta3: 0.75,
    };
    let close = |a: &DepthMetrics, b: &DepthMetrics| {
        let [a, b] = [a, b].map(|m| serde_json::to_value(m).unwrap());
        let (a, b) = (a.as_object().unwrap(), b.as_object().unwrap());
        a.iter().all(|(k, v)| (v.as_f64().unwrap() - b[k].as_f64().unwrap()).abs() < 1e-9)
    };
    assert!(close(&m, &want), "{m:?} is not {want:?}");

    // The report is the mean over the images, and an image without depth does not count.
    assert_eq!(eval.add_image(&line(&[3.0]), &line(&[0.0])).unwrap(), None);
    eval.add_image(&line(&[5.0, 5.0]), &line(&[5.0, 5.0])).unwrap();
    let report = eval.compute();
    assert_eq!((report.images, report.skipped), (2, 1));
    // Of the 7 depths above 0 that were measured, only the 40 is out of range.
    assert!((report.in_range_share - 6.0 / 7.0).abs() < 1e-12);
    assert!((report.metrics.abs_rel - want.abs_rel / 2.0).abs() < 1e-12);
    assert_eq!((report.metrics.delta1, report.metrics.delta3), (0.75, 0.875));
    assert!(error(eval.add_image(&line(&[1.0]), &truth)).contains("1x1"));
    assert!(eval.add_image(&line(&[f32::NAN]), &line(&[5.0])).unwrap().unwrap().rmse.is_nan());
    assert_eq!(DepthEvaluator::new(Default::default()).unwrap().compute(), DepthReport::default());
}

#[test]
fn median_scaling_removes_an_unknown_scale() {
    let range = DepthRange { min_depth: 0.5, max_depth: 50.0 };
    let run = |median_scaling, pred: &[f32], truth: &[f32]| {
        let mut eval = DepthEvaluator::new(DepthEvalConfig { range, median_scaling }).unwrap();
        eval.add_image(&line(pred), &line(truth)).unwrap().unwrap()
    };
    let truth = [1.0, 4.0, 2.0, 32.0];
    let scaled = truth.map(|t| t * 0.125);
    let (plain, fixed) = (run(false, &scaled, &truth), run(true, &scaled, &truth));
    assert!(plain.abs_rel > 0.4 && plain.delta1 == 0.0, "{plain:?}");
    // The scale is applied before clipping, or 0.125 and 0.25 would both have become 0.5.
    assert!(fixed.abs_rel < 1e-6 && fixed.silog < 1e-3 && fixed.delta1 == 1.0, "{fixed:?}");
    // The median of an even number of values is the mean of the middle two: 3 over 2, and 4 over 2.
    assert!((run(true, &[1.0, 3.0], &[2.0, 4.0]).abs_rel - (0.25 + 0.125) / 2.0).abs() < 1e-6);
    assert!((run(true, &[1.0, 2.0, 9.0], &[4.0, 4.0, 4.0]).abs_rel - (0.5 + 0.0 + 3.5) / 3.0).abs() < 1e-6);
    // A median that is not above 0 gives no scale: negative depths would turn into perfect ones, and 0 into NaN.
    for pred in [[-1.0, -2.0, -3.0], [0.0, 0.0, 1.0], [1.0, f32::INFINITY, f32::INFINITY]] {
        let truth = [2.0, 4.0, 6.0];
        assert_eq!(run(true, &pred, &truth), run(false, &pred, &truth));
        assert!(run(true, &pred, &truth).abs_rel > 0.1);
    }
}

#[test]
fn predictions_map_back_onto_the_picture() {
    // The cells hold a ramp that is linear in the input, and padding holds a value that must not leak.
    let ramp = |x: f32, y: f32| 1.0 + x / 64.0 + y / 32.0;
    let sizes = [(64, 48), (50, 130), (200, 100), (64, 64), (7, 5), (300, 2), (201, 77), (33, 129)];
    let mut trimmed = 0;
    // In the square, and in an input without the padding that the picture does not need.
    for ((w, h), size) in sizes.into_iter().flat_map(|s| [(s, 64.into()), (s, InputSize::rect(64))]) {
        let lb = size.letterbox(w, h);
        trimmed += usize::from(lb.out != [64, 64]);
        let cells = lb.out.map(|side| side as usize / 4);
        // The centres of the cells that count on each axis, in pixels of the resized picture. When a thin picture lies
        // between two centres, it is the cell with the middle of the picture.
        let centres = [0, 1].map(|k| {
            let all = (0..cells[k]).map(|i| (i as f32 + 0.5) * 4.0 - lb.pad[k]);
            let size = lb.resized[k] as f32;
            let on: Vec<f32> = all.clone().filter(|c| (0.0..size).contains(c)).collect();
            if on.is_empty() { all.filter(|c| (c - size / 2.0).abs() <= 2.0).take(1).collect() } else { on }
        });
        let cell = |i: usize| {
            let [x, y] = [0, 1].map(|k| ([i % cells[0], i / cells[0]][k] as f32 + 0.5) * 4.0 - lb.pad[k]);
            if centres[0].contains(&x) && centres[1].contains(&y) { ramp(x, y) } else { 1e6 }
        };
        let pred: Vec<f32> = (0..cells[0] * cells[1]).map(cell).collect();
        let map = unletterbox(&pred, cells, &lb, [w, h]).unwrap();
        assert_eq!((map.width, map.height, map.data.len() as u32), (w, h, w * h));
        for (i, &d) in map.data.iter().enumerate() {
            let at = [i as u32 % w, i as u32 / w].map(|v| v as f32 + 0.5);
            // Between the outer centres and the border, the outer cells go on.
            let [x, y] = [0, 1].map(|k| {
                let (c, scale) = (&centres[k], lb.resized[k] as f32 / lb.orig[k] as f32);
                (at[k] * scale).clamp(c[0], c[c.len() - 1])
            });
            assert!((d - ramp(x, y)).abs() < 1e-4, "{w}x{h} at {at:?}: {d}, not {}", ramp(x, y));
        }
    }
    assert_eq!(trimmed, 5, "pictures whose input is not the square");
}

#[test]
fn the_output_of_the_network_becomes_a_map_per_letterbox() {
    let mut m = model(&configs(1)[0], 6);
    m.fuse().unwrap();
    let images = [Image::new(80, 60, [90; 3]), Image::new(33, 70, [200, 10, 60])];
    let (input, mut letterboxes) = network_input(&images, 64.into(), m.detector()).unwrap();
    // Like `predict`: with gradients, activations round differently.
    let _g = no_grad();
    let out = m.forward(&input).unwrap();
    assert_eq!(depth_maps(&out, &letterboxes).unwrap(), m.predict(&images, 64).unwrap());
    // Every third pixel of a map has the depth of a map with a third of the size.
    letterboxes.truncate(1);
    let one = out.narrow(0, 0, 1).unwrap();
    letterboxes[0].orig = [240, 180];
    let fine = depth_maps(&one, &letterboxes).unwrap().remove(0);
    letterboxes[0].orig = [80, 60];
    let coarse = depth_maps(&one, &letterboxes).unwrap().remove(0);
    for (i, &d) in coarse.data.iter().enumerate() {
        let centre = fine.data[(3 * (i / 80) + 1) * 240 + 3 * (i % 80) + 1];
        assert!((d - centre).abs() < 1e-4, "{i}: {d}, not {centre}");
    }

    assert_eq!(
        error(depth_maps(&out, &letterboxes)),
        "invalid config: depth_maps: expected depths [1, 1, h, w], got [2, 1, 16, 16]"
    );
    assert!(error(depth_maps(&one.squeeze(1).unwrap(), &letterboxes)).contains("got [1, 16, 16]"));
    let good = letterboxes[0];
    for bad in [
        Letterbox { orig: [u32::MAX; 2], ..good },
        Letterbox { out: [0, 64], ..good },
        Letterbox { resized: [64, 0], ..good },
        Letterbox { pad: [f32::NAN, 0.0], ..good },
    ] {
        assert!(error(depth_maps(&one, &[bad])).contains("gives no depth map"), "{bad:?}");
    }
    // The long side of an empty map takes no memory.
    for [width, height] in [[0, u32::MAX], [u32::MAX, 0], [0, 0]] {
        let empty = depth_maps(&one, &[Letterbox { orig: [width, height], ..good }]).unwrap();
        assert_eq!(empty, [DepthMap { width, height, data: Vec::new() }]);
    }
}

#[test]
fn the_size_of_a_map_is_checked_without_overflow() {
    // The largest allocation of wasm32, where `usize` has 32 bits.
    let limit = i32::MAX as u64;
    for size in [[0, 0], [u32::MAX, 0], [0, u32::MAX], [1, 1], [16384, 32767], [u32::MAX / 8, 1]] {
        assert!(map_fits(size, limit), "{size:?}");
    }
    for size in [[16384, 32768], [1 << 16, 1 << 16], [u32::MAX, 1], [1, u32::MAX], [u32::MAX, u32::MAX]] {
        assert!(!map_fits(size, limit), "{size:?}");
    }
    assert!(map_fits([1 << 16, 1 << 16], i64::MAX as u64) && !map_fits([u32::MAX; 2], i64::MAX as u64));
}

#[test]
fn interpolation_stays_in_the_prediction_when_f32_rounds_the_cells() {
    let lb = Letterbox { pad: [1.0, 0.0], ..Letterbox::identity(1, 1) };
    for cells in [(1 << 24) + 4, (1 << 25) + 3, (1 << 26) - 1] {
        for (x0, x1, share) in taps(&lb, 0, cells, 3).unwrap() {
            assert!(x0 < cells && x1 < cells && (0.0..=1.0).contains(&share), "{cells}: {x0} {x1} {share}");
        }
    }
}

#[test]
fn predicting_returns_a_map_per_image() {
    let mut m = model(&configs(1)[1], 5);
    let images = [Image::new(80, 60, [90; 3]), Image::new(33, 70, [200, 10, 60])];
    assert!(error(m.predict(&images, 64)).contains("training mode"));
    m.fuse().unwrap();
    assert!(error(m.predict(&images, 60)).contains("multiple"));
    assert!(m.predict(&[], 64).unwrap().is_empty());
    let both = m.predict(&images, 64).unwrap();
    for (map, image) in both.iter().zip(&images) {
        assert_eq!((map.width, map.height), (image.width, image.height));
        assert!(map.data.iter().all(|&d| RANGE.contains(d)));
        // A batch does not change the result.
        let alone = m.predict(std::slice::from_ref(image), 64).unwrap().remove(0);
        assert!(alone.data.iter().zip(&map.data).all(|(a, b)| (a - b).abs() < 1e-4));
    }
}

#[test]
fn colours_follow_the_published_maps() {
    // From Matplotlib's tables, between the anchors.
    let turbo = [(7, [56, 39, 109]), (128, [164, 252, 60]), (201, [243, 99, 21])];
    let inferno = [(7, [3, 2, 16]), (128, [188, 55, 84]), (201, [252, 159, 7])];
    for (map, known) in [(Colormap::Turbo, turbo), (Colormap::Inferno, inferno)] {
        for (i, want) in known {
            let got = map.table()[i];
            assert!(
                got.iter().zip(want).all(|(&g, w)| i32::from(g).abs_diff(w) <= 3),
                "{map:?} {i}: {got:?}"
            );
        }
        assert_eq!(
            (map.rgb(-1.0), map.rgb(7.0), map.rgb(f32::NAN)),
            (map.table()[0], map.table()[255], map.table()[0])
        );
    }
    let depth = DepthMap::new(5, 1, vec![1.0, 2.0, 3.0, 0.0, f32::NAN]).unwrap();
    let image = colorize(&depth, Colormap::Inferno, None);
    let table = Colormap::Inferno.table();
    let want = [table[255], table[128], table[0], [0; 3], [0; 3]];
    assert_eq!((0..5).map(|x| image.pixel(x, 0)).collect::<Vec<_>>(), want);
    let fixed = colorize(&depth, Colormap::Inferno, Some([2.0, 4.0]));
    assert_eq!([0, 1, 2].map(|x| fixed.pixel(x, 0)), [table[255], table[255], table[128]]);
    let flat = colorize(&line(&[2.0, 2.0]), Colormap::Turbo, None);
    assert_eq!(flat.pixel(1, 0), Colormap::Turbo.table()[255]);
    assert_eq!(colorize(&line(&[0.0]), Colormap::Turbo, None).pixel(0, 0), [0; 3]);
}

fn overfit_config() -> DepthTrainConfig {
    DepthTrainConfig {
        epochs: 24,
        batch: 2,
        nbs: 2,
        imgsz: 64,
        lr0: 8e-3,
        warmup_epochs: 0.0,
        flip_lr: 0.0,
        ema: false,
        ..Default::default()
    }
}

#[test]
fn training_learns_the_depth_of_two_rooms() {
    let data = rooms(2);
    // The running statistics have to catch up within 24 steps.
    let cfg = ModelConfig { bn_momentum: 0.3, ..configs(1)[0].clone() };
    let net = FoloDepthModel::new(&cfg, RANGE, &mut Rng::seed(1)).unwrap();
    let eval = DepthEvalConfig { range: RANGE, median_scaling: false };
    net.eval();
    let before = net.validate(&data, 64, 2, &eval).unwrap();
    let mut trainer = DepthTrainer::new(net, DepthLossConfig::default(), overfit_config(), 2).unwrap();
    let mut losses = Vec::new();
    trainer
        .fit(&data, None, |epoch, m, report| {
            assert!(report.is_none() && !m.is_training() && epoch.images == 2);
            losses.push(epoch.items.total());
            Ok(true)
        })
        .unwrap();
    assert_eq!(trainer.steps(), 24);
    let after = trainer.into_model().unwrap().validate(&data, 64, 2, &eval).unwrap();
    assert!(losses[23] < 0.4 * losses[0], "{losses:?}");
    let (a, b) = (after.metrics, before.metrics);
    assert!(a.abs_rel < 0.5 * b.abs_rel && a.delta1 > 0.7, "{a:?} after {b:?}");
}

#[test]
fn the_average_keeps_up_with_a_run_from_scratch() {
    let data = rooms(1);
    let net = || FoloDepthModel::new(&configs(1)[0], RANGE, &mut Rng::seed(1)).unwrap();
    let weights = |m: &FoloDepthModel| m.parameters().iter().flat_map(f32v).collect::<Vec<_>>();
    let [average, current] = [true, false].map(|ema| {
        let cfg = DepthTrainConfig { epochs: 12, batch: 1, nbs: 1, ema, ..overfit_config() };
        let mut trainer = DepthTrainer::new(net(), DepthLossConfig::default(), cfg, 1).unwrap();
        trainer.fit(&data, None, |_, _, _| Ok(true)).unwrap();
        weights(&trainer.into_model().unwrap())
    });
    let distance = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| (a - b) * (a - b)).sum::<f32>().sqrt();
    // As a share of the way that the current weights went.
    let behind = distance(&average, &current) / distance(&weights(&net()), &current);
    assert!(behind < 0.01, "the average is {behind} behind");
}

#[test]
fn v1_steps_are_the_same_on_a_gpu_and_reach_every_weight() {
    check_step(&configs(1)[0]);
}

#[test]
fn v2_steps_are_the_same_on_a_gpu_and_reach_every_weight() {
    check_step(&configs(1)[1]);
}

fn check_step(cfg: &ModelConfig) {
    let data = rooms(2);
    let batch = batches(&data, 2, 64).remove(0);
    let truth = Tensor::from_vec(batch.depths.clone(), batch.depth_shape).unwrap();
    let mut m = model(cfg, 21);
    let run = |m: &FoloDepthModel, device: Device| {
        let x = Tensor::from_vec(batch.images.clone(), batch.shape).unwrap().to_device(device).unwrap();
        let loss = depth_loss(&m.forward(&x).unwrap(), &truth, &RANGE, &Default::default()).unwrap();
        let grads = loss.total.backward().unwrap();
        let get = |(name, p): (String, Tensor)| {
            let g = f32v(grads.get(&p).unwrap_or_else(|| panic!("{name} has no gradient")));
            (name, g)
        };
        (loss.items.total(), m.named_parameters().into_iter().map(get).collect::<Vec<_>>())
    };
    let (loss, want) = run(&m, Device::Cpu);
    for (name, g) in &want {
        assert!(g.iter().all(|v| v.is_finite()) && g.iter().any(|v| *v != 0.0), "gradient of {name}");
    }
    let Some((device, _)) = test_gpu_context() else { return };
    m.to_device(device).unwrap();
    let (on_gpu, got) = run(&m, device);
    assert!((on_gpu - loss).abs() < 1e-3 * loss, "{on_gpu} is not {loss}");
    let norm = |v: &mut dyn Iterator<Item = f32>| v.map(|x| x * x).sum::<f32>().sqrt();
    let noise = 1e-5 * norm(&mut want.iter().flat_map(|(_, g)| g.iter().copied()));
    for ((name, want), (_, got)) in want.iter().zip(&got) {
        let off = norm(&mut got.iter().zip(want).map(|(a, b)| a - b));
        let size = norm(&mut want.iter().copied());
        assert!(off <= 2e-2 * size + noise, "{name}: gradient off by {off} of {size}");
    }
    let cfg = DepthTrainConfig { batch: 2, nbs: 2, epochs: 1, ..overfit_config() };
    let mut trainer = DepthTrainer::new(m, Default::default(), cfg, 2).unwrap();
    let loss = trainer.step(batch.clone()).unwrap();
    assert!((f32v(&loss.total)[0] - loss.items.total()).abs() < 1e-5 * loss.items.total(), "{loss:?}");
    assert_eq!((trainer.steps(), trainer.model().device()), (1, device));
    let mut blank = without_depth(&batch);
    blank.images[100] = f32::NAN;
    assert!(error(trainer.step(blank)).contains("running statistics"));
    assert!(RunningStats::all_finite(trainer.model()).unwrap());
}

#[test]
fn every_image_has_the_same_weight_in_a_step() {
    let one = batches(&rooms(1), 1, 64).remove(0);
    // `n` times the same image, so that the batch statistics are those of one image. The last `blank` of them have no
    // measured depth.
    let copies = |n: usize, blank: usize| {
        let mut b = one.clone();
        (b.images, b.depths) = (one.images.repeat(n), one.depths.repeat(n));
        (b.shape[0], b.depth_shape[0]) = (n, n);
        b.depths[(n - blank) * 256..].fill(0.0);
        b
    };
    let step = |split: &[DepthBatch], nbs: usize| {
        let batch = split[0].shape[0];
        let cfg = DepthTrainConfig {
            batch,
            nbs,
            adamw: false,
            lr0: 0.1,
            // Large enough to notice when it depends on the batch.
            weight_decay: 0.5,
            clip_grad_norm: 0.0,
            ..overfit_config()
        };
        let mut t = DepthTrainer::new(model(&configs(1)[0], 31), Default::default(), cfg, 4).unwrap();
        let before = f32v(&t.model().decoder().out.weight);
        split.iter().for_each(|b| drop(t.step(b.clone()).unwrap()));
        assert_eq!(t.steps(), 1);
        let after = f32v(&t.model().decoder().out.weight);
        after.iter().zip(&before).map(|(a, b)| a - b).collect::<Vec<_>>()
    };
    let want = step(&[copies(1, 0)], 1);
    let size = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(size > 1e-4, "{size}");
    for (split, nbs) in [
        (vec![copies(3, 0)], 3),
        // More images than `nbs`, and a last batch that is not full.
        (vec![copies(3, 0)], 1),
        (vec![copies(3, 0)], 4),
        (vec![copies(1, 0); 3], 3),
        (vec![copies(3, 2)], 3),
        (vec![copies(1, 0), copies(1, 1)], 2),
    ] {
        let got = step(&split, nbs);
        let off = got.iter().zip(&want).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(
            off < 1e-2 * size,
            "{} batches of {} for {nbs}: off by {off} of {size}",
            split.len(),
            split[0].shape[0]
        );
    }
}

/// Fails for image 1, and has no measured depth in image 2.
struct Damaged(SyntheticDepth);

impl DepthDataset for Damaged {
    fn len(&self) -> usize {
        self.0.len()
    }
    fn get(&self, index: usize) -> folo_data::Result<DepthSample> {
        let mut s = self.0.get(index)?;
        match index {
            1 => return Err(folo_data::DataError::Config("damaged".into())),
            2 => s.depth.data.fill(0.0),
            _ => {}
        }
        Ok(s)
    }
}

#[test]
fn the_trainer_reports_problems() {
    let net = || FoloDepthModel::new(&configs(1)[0], RANGE, &mut Rng::seed(1)).unwrap();
    let new = |cfg: DepthTrainConfig, n| DepthTrainer::new(net(), Default::default(), cfg, n);
    let ok = DepthTrainConfig { epochs: 1, batch: 3, nbs: 3, ema: true, ..overfit_config() };
    for (cfg, n, part) in [
        (DepthTrainConfig { batch: 0, ..ok.clone() }, 3, "positive"),
        (DepthTrainConfig { imgsz: 60, ..ok.clone() }, 3, "multiple of 32"),
        (DepthTrainConfig { clip_grad_norm: f64::NAN, ..ok.clone() }, 3, "clip_grad_norm"),
        (DepthTrainConfig { clip_grad_norm: f64::INFINITY, ..ok.clone() }, 3, "clip_grad_norm"),
        (DepthTrainConfig { flip_lr: 1.5, ..ok.clone() }, 3, "flip_lr"),
        (ok.clone(), 0, "no images"),
    ] {
        assert!(error(new(cfg, n)).contains(part), "{part}");
    }
    let mut fused = net();
    fused.fuse().unwrap();
    assert!(error(DepthTrainer::new(fused, Default::default(), ok.clone(), 3)).contains("fused"));

    // An image that cannot be read is replaced in training and left out in validation.
    let data = Damaged(rooms(3));
    let mut t = new(ok.clone(), 3).unwrap();
    assert!(error(t.fit(&rooms(2), None, |_, _, _| Ok(true))).contains("made for 3"));
    assert!(error(t.fit(&data, Some(&rooms(0)), |_, _, _| Ok(true))).contains("validation split"));
    t.fit(&data, Some(&data), |epoch, _, report| {
        let report = report.unwrap();
        assert_eq!((report.images, report.skipped, report.unreadable.len()), (1, 1, 1));
        assert_eq!((report.unreadable[0].index, epoch.images), (1, 1));
        Ok(true)
    })
    .unwrap();
    assert_eq!(t.unreadable().keys().copied().collect::<Vec<_>>(), [1]);
    assert_eq!((t.steps(), t.model().imgsz()), (1, 64));

    // Depths in another unit than the range are an error, not perfect metrics.
    let far =
        DepthEvalConfig { range: DepthRange { min_depth: 500.0, max_depth: 9e3 }, median_scaling: false };
    let e = error(t.model().validate(&rooms(2), 64, 2, &far));
    assert!(e.contains("no validation image has a measured depth between 500 and 9000"), "{e}");

    // Nothing to learn from is an error of the data, not a step of weight decay.
    let mut batch = batches(&rooms(3), 3, 64).remove(0);
    batch.depths.fill(0.0);
    assert_eq!(t.step(batch.clone()).unwrap().images, 0);
    assert_eq!(t.steps(), 1);
    batch.depths.fill(2.0);
    batch.images.fill(f32::NAN);
    assert!(error(t.step(batch)).contains("not finite"));
    assert_eq!(t.steps(), 1);
}

#[test]
fn a_step_that_fails_leaves_no_trace() {
    let good = batches(&rooms(2), 2, 64).remove(0);
    let mut bad = good.clone();
    bad.images[100] = f32::NAN;
    // Fails in the loss, after the forward pass has changed the running statistics.
    let odd = DepthBatch { depth_shape: [2, 1, 8, 32], ..good.clone() };
    // Without a measured depth, the loss and the gradients are 0. Only the running statistics show the bad pixel.
    let blank = without_depth(&bad);
    let cfg = DepthTrainConfig { batch: 2, nbs: 4, ema: false, ..overfit_config() };
    let new = |cfg| DepthTrainer::new(model(&configs(1)[0], 51), Default::default(), cfg, 4).unwrap();
    let mut t = new(cfg.clone());
    let before = state(t.model());
    for (batch, part) in [(&bad, "the loss is"), (&odd, "measured ones"), (&blank, "running statistics")] {
        // Both batches of a step are dropped when the second one is bad.
        t.step(good.clone()).unwrap();
        assert_ne!(state(t.model()), before, "the forward pass moves the running statistics");
        assert!(error(t.step(batch.clone())).contains(part));
        assert_eq!(state(t.model()), before, "{part}");
    }
    // Training can go on, and nothing of the bad batch gets into the weights or their average.
    for ema in [false, true] {
        let mut t = new(DepthTrainConfig { ema, ..cfg.clone() });
        for batch in [&good, &bad, &blank, &good, &good] {
            assert_eq!(t.step(batch.clone()).is_err(), batch.images[100].is_nan());
        }
        assert_eq!(t.steps(), 1);
        let m = t.into_model().unwrap();
        assert!(state(&m).iter().all(|(_, v)| v.iter().all(|x| x.is_finite())), "ema {ema}");
        let map = m.predict(&[Image::new(64, 48, [90; 3])], 64).unwrap().remove(0);
        assert!(map.data.iter().all(|&d| RANGE.contains(d)), "ema {ema}");
    }
    // Weights so large that only the variance of their outputs overflows.
    let mut t = new(cfg);
    let mut weights = t.model().named_parameters().into_iter();
    let stem = weights.find(|(name, _)| name == "backbone.stem.conv.weight").expect("a stem").1;
    {
        let _g = no_grad();
        stem.copy_from(&stem.mul_scalar(1e25).unwrap()).unwrap();
    }
    let before = state(t.model());
    assert!(error(t.step(good)).contains("running statistics"));
    assert_eq!(state(t.model()), before);
}

#[test]
fn onnx_graphs_have_one_depth_output() {
    let (v, p) = (Dim::Value, |s: &str| Dim::Param(s.into()));
    let opts = OnnxOptions { height: 64, width: 96, ..OnnxOptions::new(64) };
    for cfg in configs(2) {
        let mut m = model(&cfg, 41);
        assert!(error(m.to_onnx(&opts)).contains("fused"));
        m.fuse().unwrap();
        let fixed = m.to_onnx(&opts).unwrap();
        assert_eq!(fixed.outputs.len(), 1);
        assert_eq!(
            (fixed.outputs[0].name.as_str(), &fixed.outputs[0].shape),
            ("depth", &vec![v(1), v(1), v(16), v(24)])
        );
        assert_eq!(fixed.metadata["folo.task"], "depth");
        assert_eq!(fixed.metadata["folo.arch"], m.arch());
        assert!(!fixed.metadata.contains_key("folo.classes"));
        let half =
            m.to_onnx_with_axes(&OnnxOptions { half: true, ..opts.clone() }, DynamicAxes::ALL).unwrap();
        let shape = vec![p("batch"), v(1), p("depth_height"), p("depth_width")];
        assert_eq!((half.outputs[0].dtype, &half.outputs[0].shape), ("float16", &shape));
        assert!(m.to_onnx(&OnnxOptions::new(60)).is_err());
    }
    let far = DepthRange { min_depth: 1.0, max_depth: 1e5 };
    let mut m = FoloDepthModel::new(&configs(1)[0], far, &mut Rng::seed(0)).unwrap();
    m.fuse().unwrap();
    assert!(error(m.to_onnx(&OnnxOptions { half: true, ..opts })).contains("F16"));
}
