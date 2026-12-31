use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::dataset::seg::SyntheticSegDataset;
use folo_data::dataset::task::TaskDataset;
use folo_data::synthetic::SyntheticConfig;
use folo_data::{Letterbox, LetterboxOptions, Split};
use folo_nn::Module;
use folo_nn::io::{FoloFile, ModelConfig, Purpose};
use folo_test_support::TestDir;
use serde::Deserialize;

use super::*;
use crate::model::HeadMode;
use crate::nms::Detection;
use crate::task_head::tests::{
    Damaged, assert_same, check_average, check_loss_and_gradients, check_refused_batches, configs,
    random_images, randomize,
};
use crate::test_util::{f32v, test_gpu_context};

fn uniform(dims: &[usize], lo: f32, hi: f32, seed: u64) -> Tensor {
    Tensor::rand_uniform(dims, lo, hi, &mut Rng::seed(seed))
}

/// Masks of a `9 x 7` prototype grid with their crops: two in one image, one of them over the edge, and one without
/// pixels.
fn mask_cases() -> Vec<(usize, Xyxy, BitMask)> {
    let ring = [1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    let mask = |x0: usize, y0: usize, on: &[f32], w: usize| {
        let mut values = vec![0.0; 63];
        for (i, &v) in on.iter().enumerate() {
            values[(y0 + i / w) * 9 + x0 + i % w] = v;
        }
        BitMask::from_values(&values, 9, 7, 0.5)
    };
    vec![
        (1, Xyxy::new(1.2, 0.8, 5.0, 4.4), mask(2, 1, &ring, 3)),
        (0, Xyxy::new(3.1, 3.2, 3.4, 3.9), BitMask::new(9, 7)),
        (1, Xyxy::new(4.0, 2.0, 11.0, 9.0), mask(5, 3, &[1.0; 12], 4)),
    ]
}

fn targets(cases: &[(usize, Xyxy, BitMask)]) -> Vec<MaskTarget<'_>> {
    cases.iter().map(|(image, crop, mask)| MaskTarget { image: *image, crop: *crop, mask }).collect()
}

#[test]
fn mask_loss_matches_its_definition() {
    let cases = mask_cases();
    let (coefs, protos) = (uniform(&[3, 5], -1.5, 1.5, 1), uniform(&[2, 5, 7, 9], -2.0, 2.0, 2));
    let cfg = MaskLossConfig { bce_gain: 3.0, dice_gain: 0.5 };
    let (loss, items) = mask_loss(&coefs, &protos, &targets(&cases), &cfg).unwrap();
    let (c, p) = (f32v(&coefs), f32v(&protos));
    let (mut bce, mut dice) = (0.0, 0.0);
    // The crops above in whole pixels.
    for ((n, (image, _, mask)), [x0, y0, x1, y1]) in
        cases.iter().enumerate().zip([[1, 0, 5, 5], [3, 3, 4, 4], [4, 2, 9, 7]])
    {
        let (mut sum, mut both, mut either, mut area) = (0.0, 0.0, 0.0, 0.0);
        for (x, y) in (y0..y1).flat_map(|y| (x0..x1).map(move |x| (x, y))) {
            let logit: f64 =
                (0..5).map(|m| f64::from(c[n * 5 + m] * p[((image * 5 + m) * 7 + y) * 9 + x])).sum();
            let (prob, t) = (1.0 / (1.0 + (-logit).exp()), if mask.get(x, y) { 1.0 } else { 0.0 });
            sum -= t * prob.ln() + (1.0 - t) * (1.0 - prob).ln();
            both += prob * t;
            either += prob + t;
            area += 1.0;
        }
        bce += 3.0 * sum / area / 3.0;
        dice += 0.5 * (1.0 - (2.0 * both + 1.0) / (either + 1.0)) / 3.0;
    }
    assert!((f64::from(items.bce) - bce).abs() < 1e-5 && (f64::from(items.dice) - dice).abs() < 1e-5);
    assert!((f32v(&loss)[0] - items.total()).abs() < 1e-6);
    // Far logits stay finite.
    let far = mask_loss(&coefs.mul_scalar(1e4).unwrap(), &protos, &targets(&cases), &cfg).unwrap().1;
    assert!(far.total().is_finite() && far.bce > 100.0);
}

#[test]
fn mask_loss_gradients_match_finite_differences() {
    let cases = mask_cases();
    let inputs = [uniform(&[3, 5], -1.0, 1.0, 3), uniform(&[2, 5, 7, 9], -1.0, 1.0, 4)];
    for cfg in [
        MaskLossConfig::default(),
        MaskLossConfig { bce_gain: 0.0, dice_gain: 5.0 },
        MaskLossConfig { bce_gain: 5.0, dice_gain: 0.0 },
    ] {
        let f = |x: &[Tensor]| Ok(mask_loss(&x[0], &x[1], &targets(&cases), &cfg).unwrap().0);
        let all = GradCheck { max_checks: 0, atol: 1e-3, ..Default::default() };
        grad_check_with(f, &inputs, &all).unwrap();
    }
}

#[test]
fn mask_loss_edge_cases() {
    let cfg = MaskLossConfig::default();
    let (coefs, protos) = (Tensor::zeros([0, 5]).requires_grad_(), uniform(&[2, 5, 7, 9], -1.0, 1.0, 5));
    let protos = protos.requires_grad_();
    let (loss, items) = mask_loss(&coefs, &protos, &[], &cfg).unwrap();
    assert_eq!((f32v(&loss)[0], items), (0.0, MaskLossItems::default()));
    let grads = loss.backward().unwrap();
    assert!(f32v(grads.get(&protos).unwrap()).iter().all(|&g| g == 0.0));

    let cases = mask_cases();
    let coefs = uniform(&[3, 5], -1.0, 1.0, 6);
    let small = BitMask::new(8, 7);
    let mut wrong_size = targets(&cases);
    wrong_size[1].mask = &small;
    let mut wrong_image = targets(&cases);
    wrong_image[0].image = 2;
    for (coefs, protos, targets) in [
        (&coefs, &protos, &targets(&cases)[..2]),
        (&uniform(&[3, 4], 0.0, 1.0, 6), &protos, &targets(&cases)),
        (&coefs, &uniform(&[2, 5, 63], 0.0, 1.0, 6), &targets(&cases)),
        (&coefs.to_dtype(DType::F16).unwrap(), &protos, &targets(&cases)),
        (&coefs, &protos, &wrong_size),
        (&coefs, &protos, &wrong_image),
    ] {
        assert!(mask_loss(coefs, protos, targets, &cfg).unwrap_err().to_string().contains("mask"));
    }
    for (m, h, w) in [(0, 2, 2), (2, 0, 2), (2, 2, 0)] {
        let (coefs, protos) = (Tensor::zeros([1, m]), Tensor::zeros([1, m, h, w]));
        let mask = BitMask::new(w, h);
        let target = MaskTarget { image: 0, crop: Xyxy::new(0.0, 0.0, 2.0, 2.0), mask: &mask };
        let e = mask_loss(&coefs.requires_grad_(), &protos, &[target], &cfg).unwrap_err().to_string();
        assert!(e.contains("no pixels"), "{e}");
    }
    // Without gradients the value is the same and nothing is recorded.
    let recorded = mask_loss(&coefs, &protos, &targets(&cases), &cfg).unwrap().0;
    let _g = no_grad();
    let plain = mask_loss(&coefs, &protos, &targets(&cases), &cfg).unwrap().0;
    assert_eq!((f32v(&plain), plain.requires_grad()), (f32v(&recorded), false));
}

#[test]
fn masks_match_a_pixel_by_pixel_reference() {
    let [m, ph, pw] = [4, 16, 24];
    for (seed, [w, h]) in [[60, 40], [31, 77], [200, 90], [7, 5]].into_iter().enumerate() {
        let lb = Letterbox::compute(w, h, 96, 64, &LetterboxOptions::default());
        let coef = f32v(&uniform(&[m], -1.5, 1.5, seed as u64));
        let protos = f32v(&uniform(&[m, ph, pw], -2.0, 2.0, 10 + seed as u64));
        // In input pixels. The last box reaches out of the image.
        for (i, b) in [[30.0, 12.0, 60.0, 50.5], [40.2, 20.1, 41.0, 60.0], [-10.0, -10.0, 200.0, 200.0]]
            .into_iter()
            .enumerate()
        {
            let bbox = Xyxy::new(b[0], b[1], b[2], b[3]);
            let d = Detection { bbox, score: 0.5, class: 1 };
            let cfg = SegPredictConfig { probs: i != 1, polygons: i == 0, ..Default::default() };
            let got = post::mask_of(&d, &coef, &protos, [ph, pw], &lb, &cfg);
            let [x1, y1, x2, y2] = lb.unmap_xyxy(b);
            assert_eq!(got.detection.bbox, Xyxy::new(x1, y1, x2, y2));
            assert_eq!((got.mask.width(), got.mask.height()), (w as usize, h as usize));
            let prob = |u: usize, v: usize| {
                let z: f32 = (0..m).map(|c| coef[c] * protos[(c * ph + v) * pw + u]).sum();
                1.0 / (1.0 + (-z).exp())
            };
            for (x, y) in (0..h).flat_map(|y| (0..w).map(move |x| (x, y))) {
                let (cx, cy) = (x as f32 + 0.5, y as f32 + 0.5);
                let mut want = 0.0;
                if cx >= x1 && cx < x2 && cy >= y1 && cy < y2 {
                    // A quarter of the input's resolution.
                    let u = ((cx * lb.ratio[0] + lb.pad[0]) / 4.0 - 0.5).clamp(0.0, pw as f32 - 1.0);
                    let v = ((cy * lb.ratio[1] + lb.pad[1]) / 4.0 - 0.5).clamp(0.0, ph as f32 - 1.0);
                    let (u0, v0) = (u.floor() as usize, v.floor() as usize);
                    let (u1, v1) = ((u0 + 1).min(pw - 1), (v0 + 1).min(ph - 1));
                    let (s, t) = (u - u0 as f32, v - v0 as f32);
                    want = (prob(u0, v0) * (1.0 - s) + prob(u1, v0) * s) * (1.0 - t)
                        + (prob(u0, v1) * (1.0 - s) + prob(u1, v1) * s) * t;
                }
                let on = got.mask.get(x as usize, y as usize);
                assert!(on == (want > 0.5) || (want - 0.5).abs() < 1e-4, "{x},{y}: {want}");
                if let Some(probs) = &got.probs {
                    assert!((probs[(y * w + x) as usize] - want).abs() < 1e-4, "{x},{y}: {want}");
                }
            }
            assert_eq!(got.probs.is_some(), i != 1);
            assert_eq!(got.polygons, (i == 0).then(|| mask_polygons(&got.mask)));
        }
    }
}

#[test]
fn outputs_have_yolo_shapes_and_survive_fusing() {
    for (cfg, c3) in configs(3).iter().zip([64, 64]) {
        let mut model = FoloSegmentModel::new(cfg, &mut Rng::seed(1)).unwrap();
        randomize(&model, 2);
        model.eval();
        assert_eq!((model.num_protos(), model.detector.neck_channels()[0]), (NUM_PROTOS, c3));
        let names: Vec<_> = model.named_tensors().into_iter().map(|t| t.name).collect();
        for name in
            ["proto.cv1.conv.weight", "proto.out.bias", "coef.p5.conv1.bn.weight", "coef.p3.out.weight"]
        {
            assert!(names.iter().any(|n| n == name), "{name}");
        }
        let x = random_images([2, 3, 64, 96], 3);
        let _g = no_grad();
        let out = model.forward(&x).unwrap();
        assert_eq!((out.coef_raw.dims(), out.protos.dims()), (&[2, 32, 126][..], &[2, 32, 16, 24][..]));
        // The detector is not changed by its new branches.
        let (alone, _) = model.detector.forward_head_with_pyramid(&x, HeadMode::O2m).unwrap();
        assert_eq!(f32v(&alone.head.box_raw), f32v(&out.detect.head.box_raw));
        let images = [Image::new(90, 60, [90; 3]), Image::new(50, 70, [90; 3])];
        let cfg =
            SegPredictConfig { nms: NmsConfig { conf: 0.0, ..Default::default() }, ..Default::default() };
        let before = model.predict(&images, 64, &cfg).unwrap();
        assert!(before.iter().all(|d| !d.is_empty()));
        // Each image has its own masks.
        for (image, found) in images.iter().zip(&before) {
            let alone = model.predict(std::slice::from_ref(image), 64, &cfg).unwrap();
            assert_eq!(alone[0].len(), found.len());
            assert!(alone[0].iter().zip(found).all(|(a, b)| a.mask == b.mask || a.mask.iou(&b.mask) > 0.95));
        }

        model.fuse().unwrap();
        assert!(model.is_fused() && !model.is_training());
        assert!(model.named_tensors().iter().all(|t| !t.name.contains(".bn.")));
        let fused = model.forward(&x).unwrap();
        assert_same(&fused.coef_raw, &out.coef_raw, 1e-4, "coefficients");
        assert_same(&fused.protos, &out.protos, 1e-4, "prototypes");
        assert_eq!(model.predict(&images, 64, &cfg).unwrap()[0].len(), before[0].len());
        assert!(model.predict(&[], 64, &cfg).unwrap().is_empty());
        assert!(model.predict(&images, 65, &cfg).is_err());
        let cut_off = Image { width: 64, height: 64, data: vec![0; 2] };
        assert!(model.predict(&[cut_off], 64, &cfg).is_err());
        for protos in
            [Tensor::zeros([2, 32, 0, 24]), Tensor::zeros([2, 8, 16, 24]), Tensor::zeros([2, 32, 384])]
        {
            let boxes = [Letterbox::compute(90, 60, 96, 64, &LetterboxOptions::default()); 2];
            assert!(postprocess(&SegOutput { protos, ..fused.clone() }, &boxes, &cfg).is_err());
        }
        assert!(FoloSegmentModel::from_detector(model.detector, 32, &mut Rng::seed(0)).is_err());
    }
    let one_to_one = ModelConfig { head: "o2o".into(), ..configs(3)[0].clone() };
    let e = FoloSegmentModel::new(&one_to_one, &mut Rng::seed(0)).err().unwrap();
    assert!(e.to_string().contains("one-to-one"), "{e}");
}

#[test]
fn files_give_back_a_v1_model() {
    check_files(&configs(2)[0]);
}

#[test]
fn files_give_back_a_v2_model() {
    check_files(&configs(2)[1]);
}

fn check_files(cfg: &ModelConfig) {
    let dir = TestDir::new("vision-segment");
    let (x, path) = (random_images([1, 3, 64, 64], 4), dir.join("seg.folo"));
    let mut rng = Rng::seed(6);
    let mut detector = Detector::from_model_config(cfg, &mut rng).unwrap();
    detector.set_classes(vec!["cat".into(), "dog".into()]).unwrap();
    detector.set_imgsz(64);
    let mut model = FoloSegmentModel::from_detector(detector, 8, &mut rng).unwrap();
    randomize(&model, 7);
    model.eval();
    for (fuse, half) in [(false, false), (true, false), (true, true)] {
        if fuse && !model.is_fused() {
            model.fuse().unwrap();
        }
        if half {
            model.to_dtype(DType::F16).unwrap();
        }
        model.save(&path).unwrap();
        let file = FoloFile::open(&path).unwrap();
        assert_eq!(file.task().as_str(), TASK);
        let meta = file.as_custom_metadata().unwrap();
        assert_eq!((meta.family.as_str(), meta.spec), ("folo-segment", 1));
        let config: serde_json::Value = meta.parse_config().unwrap();
        assert_eq!(config["arch"], model.detector.arch());
        assert_eq!(meta.arch, format!("{}-segment", model.detector.arch()));
        assert_eq!((&config["classes"][1], &config["imgsz"]), (&"dog".into(), &64.into()));
        let back = FoloSegmentModel::open(&path).unwrap();
        assert_eq!((back.is_fused(), back.num_protos(), back.dtype()), (fuse, 8, DType::F32));
        assert_eq!((back.detector.classes(), back.detector.imgsz()), (model.detector.classes(), 64));
        for (a, b) in back.named_tensors().iter().zip(model.named_tensors()) {
            assert_eq!((&a.name, f32v(&a.tensor)), (&b.name, f32v(&b.tensor)));
        }
        if !half {
            let _g = no_grad();
            assert_eq!(f32v(&back.forward(&x).unwrap().protos), f32v(&model.forward(&x).unwrap().protos));
        }
        assert_eq!(FoloSegmentModel::from_file(&file, Purpose::Training).is_err(), fuse);
        let e = crate::pose::FoloPoseModel::open(&path).err().unwrap().to_string();
        assert!(e.contains("`segment`"), "{e}");
        assert!(Detector::open(&path).is_err());
    }
}

fn data(images: usize, imgsz: u32) -> SyntheticSegDataset {
    let cfg = SyntheticConfig {
        images,
        imgsz,
        classes: vec!["circle".into(), "square".into()],
        val_fraction: 0.0,
        min_objects: 1,
        max_objects: 2,
        empty_fraction: 0.0,
        small_fraction: 0.0,
        edge_fraction: 0.0,
        vary_aspect: false,
        max_occlusion: 0.0,
        ..Default::default()
    };
    SyntheticSegDataset::new(cfg, Split::Train).unwrap()
}

fn check_training_loss(cfg: &ModelConfig) {
    let model = FoloSegmentModel::new(cfg, &mut Rng::seed(8)).unwrap();
    check_loss_and_gradients(model, &data(2, 64), &SegLossConfig::default(), 0.02);
}

#[test]
fn training_loss_reaches_every_v1_weight_on_cpu_and_gpu() {
    check_training_loss(&configs(2)[0]);
}

#[test]
fn training_loss_reaches_every_v2_weight_on_cpu_and_gpu() {
    check_training_loss(&configs(2)[1]);
}

#[test]
fn validation_and_training_need_the_models_classes() {
    let model = FoloSegmentModel::new(&configs(3)[0], &mut Rng::seed(8)).unwrap();
    model.eval();
    let data = data(1, 64);
    assert!(model.validate(&data, 64, 1).unwrap_err().to_string().contains("classes"));
    let model = FoloSegmentModel::new(&configs(2)[0], &mut Rng::seed(8)).unwrap();
    model.eval();
    let report = model.validate(&Damaged(self::data(3, 64), 3), 64, 2).unwrap();
    assert_eq!((report.boxes.num_images, report.unreadable.len(), report.unreadable[0].index), (2, 1, 1));
    let e = model.validate(&Damaged(self::data(3, 64), 0), 64, 2).unwrap_err().to_string();
    assert!(e.contains("no images"), "{e}");

    let classes = data.class_names().iter().rev().cloned().collect();
    let other = SyntheticConfig { images: 1, imgsz: 64, classes, val_fraction: 0.0, ..Default::default() };
    let other = SyntheticSegDataset::new(other, Split::Train).unwrap();
    let model = FoloSegmentModel::new(&configs(2)[0], &mut Rng::seed(8)).unwrap();
    let cfg = TaskTrainConfig { epochs: 1, batch: 1, imgsz: 64, ..Default::default() };
    let mut trainer = TaskTrainer::new(model, SegLossConfig::default(), cfg, 1).unwrap();
    let e = trainer.fit(&data, Some(&other), |_, _, _| Ok(true)).unwrap_err().to_string();
    assert!(e.contains("class names") && trainer.steps() == 0, "{e}");
}

#[test]
fn a_gpu_predicts_what_the_cpu_does() {
    let Some((device, ctx)) = test_gpu_context() else { return };
    let x = random_images([2, 3, 64, 96], 9);
    for (i, cfg) in configs(2).iter().enumerate() {
        let mut model = FoloSegmentModel::new(cfg, &mut Rng::seed(10)).unwrap();
        randomize(&model, 11);
        model.fuse().unwrap();
        let _g = no_grad();
        let want = model.forward(&x).unwrap();
        let mut types = vec![(DType::F32, 1e-3)];
        if ctx.caps().shader_f16 {
            types.push((DType::F16, 3e-2));
        }
        for (dtype, tol) in types {
            model.to_device(Device::Cpu).unwrap();
            model.to_dtype(dtype).unwrap();
            model.to_device(device).unwrap();
            let got = model.forward(&x.to_device(device).unwrap().to_dtype(dtype).unwrap()).unwrap();
            assert_same(&got.coef_raw, &want.coef_raw, tol, &format!("coefficients of {i} in {dtype}"));
            assert_same(&got.protos, &want.protos, tol, &format!("prototypes of {i} in {dtype}"));
            let found =
                model.predict(&[Image::new(90, 60, [90; 3])], 64, &SegPredictConfig::default()).unwrap();
            assert_eq!(found.len(), 1);
        }
    }
}

#[test]
fn a_refused_batch_leaves_the_norms_as_they_were() {
    let new = || FoloSegmentModel::new(&configs(2)[0], &mut Rng::seed(5)).unwrap();
    check_refused_batches(new, &data(1, 64), SegLossConfig::default());
}

#[test]
fn the_average_keeps_up_with_a_run_from_scratch() {
    let new = || FoloSegmentModel::new(&configs(2)[0], &mut Rng::seed(5)).unwrap();
    check_average(new, &data(1, 64), SegLossConfig::default());
}

/// Trains on `data` and returns the mean loss of each epoch and the trained model.
fn train(
    data: &SyntheticSegDataset,
    loss: SegLossConfig,
    cfg: TaskTrainConfig,
) -> (Vec<TaskLossItems>, FoloSegmentModel) {
    let model = FoloSegmentModel::new(&configs(2)[0], &mut Rng::seed(12)).unwrap();
    let mut trainer = TaskTrainer::new(model, loss, cfg, data.len()).unwrap();
    let mut losses = Vec::new();
    trainer
        .fit(data, None, |e, _, _| {
            losses.push(e.items);
            Ok(true)
        })
        .unwrap();
    (losses, trainer.into_model().unwrap())
}

fn overfit_config(epochs: usize, imgsz: u32) -> TaskTrainConfig {
    TaskTrainConfig {
        epochs,
        batch: 4,
        nbs: 4,
        imgsz,
        adamw: true,
        lr0: 2e-3,
        lrf: 0.1,
        momentum: 0.9,
        warmup_epochs: 2.0,
        warmup_bias_lr: 2e-3,
        flip_lr: 0.0,
        ..Default::default()
    }
}

#[test]
fn training_lowers_the_mask_loss() {
    let (losses, model) = train(&data(4, 64), SegLossConfig::default(), overfit_config(25, 64));
    let mask = |i: &TaskLossItems| i.task[0].1 + i.task[1].1;
    let (first, last) = (mask(&losses[0]), mask(losses.last().unwrap()));
    assert!(last < 0.5 * first, "mask loss {first} -> {last}");
    assert!(losses.last().unwrap().total() < 0.7 * losses[0].total());
    assert!(!model.is_training());
}

/// `cargo test --release -p folo-vision --lib -- --ignored segment::tests::overfit`.
#[test]
#[ignore = "trains for 300 steps"]
fn overfit_finds_every_mask() {
    let data = data(4, 96);
    // Two circles are about one stride wide. Without this rescue, the assigner can leave such objects without anchors.
    let mut loss = SegLossConfig::default();
    loss.detect.tal.stal_min_px = 32.0;
    let (_, model) = train(&data, loss, overfit_config(300, 96));
    let report = model.validate(&data, 96, 4).unwrap();
    let (boxes, masks) = (report.boxes.map50_95, report.masks.map50_95);
    // Prototypes of 24x24 pixels allow mask IoUs of 0.77 to 0.93 on these objects.
    assert!(report.masks.map50 > 0.95 && masks > 0.65 && boxes > 0.9, "boxes {boxes}, masks {masks}");
}

#[derive(Deserialize)]
struct Fixture {
    classes: usize,
    size: [usize; 2],
    coco: CocoAp,
    images: Vec<MaskImage>,
}

#[derive(Deserialize)]
pub(crate) struct CocoAp {
    pub map50_95: f32,
    pub map_per_iou: Vec<f32>,
    pub recall: f32,
    pub per_class: Vec<Vec<f32>>,
}

impl CocoAp {
    #[track_caller]
    pub(crate) fn assert_matches(&self, got: &ApReport) {
        let close = |a: f32, b: f32| (a - b).abs() < 1e-6;
        assert!(close(got.map50_95, self.map50_95), "{} vs {}", got.map50_95, self.map50_95);
        assert!(close(got.recall, self.recall), "{} vs {}", got.recall, self.recall);
        assert!(close(got.map50, self.map_per_iou[0]));
        assert!(got.map_per_iou.iter().zip(&self.map_per_iou).all(|(a, b)| close(*a, *b)));
        for (c, want) in got.per_class.iter().zip(&self.per_class) {
            assert!(c.ap.iter().zip(want).all(|(a, b)| close(*a, *b)), "class {}: {:?}", c.class, c.ap);
        }
    }
}

#[derive(Deserialize)]
struct MaskImage {
    truths: Vec<Mask>,
    preds: Vec<Mask>,
}

#[derive(Deserialize)]
struct Mask {
    class: u32,
    #[serde(default)]
    score: f32,
    /// Row-major run lengths, the first one of pixels that are off.
    mask: Vec<usize>,
}

impl Mask {
    fn pixels(&self, [w, h]: [usize; 2]) -> BitMask {
        let values: Vec<f32> =
            self.mask.iter().enumerate().flat_map(|(i, &n)| std::iter::repeat_n((i % 2) as f32, n)).collect();
        BitMask::from_values(&values, w, h, 0.5)
    }
}

/// `bench/parity/task_reference.py` made the masks and scored them with pycocotools.
#[test]
fn mask_ap_matches_pycocotools() {
    let fx: Fixture =
        serde_json::from_str(include_str!("../../tests/fixtures/coco_tasks/masks.json")).unwrap();
    let mut eval = SegEvaluator::new(fx.classes);
    let bbox = Xyxy::new(0.0, 0.0, 1.0, 1.0);
    for image in &fx.images {
        let pred = |m: &Mask| SegDetection {
            detection: Detection { bbox, score: m.score, class: m.class },
            mask: m.pixels(fx.size),
            probs: None,
            polygons: None,
        };
        let truth = |m: &Mask| SegTruth { class: m.class, bbox, mask: m.pixels(fx.size) };
        let (preds, truths): (Vec<_>, Vec<_>) =
            (image.preds.iter().map(pred).collect(), image.truths.iter().map(truth).collect());
        eval.add_image(&preds, &truths);
    }
    fx.coco.assert_matches(&eval.compute().masks);
}

#[test]
fn perfect_masks_score_one() {
    let data = data(3, 64);
    let mut eval = SegEvaluator::new(2);
    for i in 0..data.len() {
        let sample = data.get(i).unwrap();
        let (w, h) = (sample.image.width, sample.image.height);
        let truths: Vec<_> = sample.labels.iter().map(|l| SegTruth::from_label(l, w, h)).collect();
        let pred = |t: &SegTruth| SegDetection {
            detection: Detection { bbox: t.bbox, score: 0.9, class: t.class },
            mask: t.mask.clone(),
            probs: None,
            polygons: None,
        };
        eval.add_image(&truths.iter().map(pred).collect::<Vec<_>>(), &truths);
    }
    let report = eval.compute();
    assert_eq!((report.masks.map50_95, report.masks.recall, report.boxes.map50_95), (1.0, 1.0, 1.0));
    // Masks without pixels never match.
    let mut eval = SegEvaluator::new(1);
    let mask = BitMask::new(4, 4);
    let truth = SegTruth { class: 0, bbox: Xyxy::new(0.0, 0.0, 1.0, 1.0), mask: mask.clone() };
    let detection = Detection { bbox: truth.bbox, score: 0.5, class: 0 };
    eval.add_image(&[SegDetection { detection, mask, probs: None, polygons: None }], &[truth]);
    assert_eq!((eval.compute().masks.map50, eval.compute().boxes.map50), (0.0, 1.0));
}
