use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::dataset::pose::{StickConfig, SyntheticPoseDataset, Visibility, stick_layout};
use folo_data::dataset::task::TaskDataset;
use folo_data::{LetterboxOptions, Split};
use folo_nn::Module;
use folo_nn::io::{FoloFile, ModelConfig, Purpose};
use folo_test_support::TestDir;
use serde::Deserialize;

use super::*;
use crate::boxes::Xyxy;
use crate::model::DetectorOutput;
use crate::segment::tests::CocoAp;
use crate::task_head::tests::{
    Damaged, assert_same, check_loss_and_gradients, check_refused_batches, configs, first_batch,
    random_images, randomize,
};
use crate::test_util::{f32v, test_gpu_context};

const SIGMAS: [f32; 4] = [0.05, 0.1, 0.08, 0.2];

/// Anchor point, stride, area and keypoints.
type Object = ([f32; 2], f32, f32, [Option<[f32; 2]>; 4]);

/// Objects with all, two and none of four keypoints labelled, on two strides.
fn objects() -> [Object; 3] {
    [
        ([20.0, 28.0], 8.0, 900.0, [[18.0, 20.0], [26.0, 30.0], [12.0, 33.0], [40.0, 25.0]].map(Some)),
        ([40.0, 24.0], 16.0, 2500.0, [None, Some([50.0, 31.5]), None, Some([36.0, 8.0])]),
        ([60.0, 60.0], 8.0, 400.0, [None; 4]),
    ]
}

fn targets(objects: &[Object]) -> Vec<KeypointTarget<'_>> {
    objects
        .iter()
        .map(|(anchor, stride, area, keypoints)| KeypointTarget {
            anchor: *anchor,
            stride: *stride,
            area: *area,
            keypoints,
        })
        .collect()
}

fn uniform(dims: &[usize], lo: f32, hi: f32, seed: u64) -> Tensor {
    Tensor::rand_uniform(dims, lo, hi, &mut Rng::seed(seed))
}

#[test]
fn keypoint_loss_matches_yolo() {
    let objects = objects();
    let raw = uniform(&[3, 12], -1.0, 1.0, 1);
    let cfg = KeypointLossConfig { keypoint_gain: 2.0, visibility_gain: 0.5 };
    let (loss, items) = keypoint_loss(&raw, &targets(&objects), &SIGMAS, &cfg).unwrap();
    // YOLO works in grid cells: predictions, targets and areas are divided by the stride.
    let v = f32v(&raw);
    let (mut position, mut visibility) = (0.0, 0.0);
    for (i, (anchor, stride, area, points)) in objects.iter().enumerate() {
        let labelled = points.iter().flatten().count() as f32;
        let factor = 4.0 / (labelled + 1e-9);
        for (k, point) in points.iter().enumerate() {
            let [x, y, z] = [0, 1, 2].map(|j| v[(i * 4 + k) * 3 + j]);
            let p = 1.0 / (1.0 + (-z).exp());
            visibility -= if point.is_some() { p.ln() } else { (1.0 - p).ln() } / 12.0;
            let Some(want) = point else { continue };
            let [cx, cy] = [anchor[0] / stride, anchor[1] / stride];
            let (dx, dy) = (x * 2.0 + cx - 0.5 - want[0] / stride, y * 2.0 + cy - 0.5 - want[1] / stride);
            let e = (dx * dx + dy * dy) / ((2.0 * SIGMAS[k]).powi(2) * (area / stride / stride + 1e-9) * 2.0);
            position += factor * (1.0 - (-e).exp()) / 12.0;
        }
    }
    assert!((items.keypoint - 2.0 * position).abs() < 1e-5, "{} vs {}", items.keypoint, 2.0 * position);
    assert!((items.visibility - 0.5 * visibility).abs() < 1e-5);
    assert!((f32v(&loss)[0] - items.total()).abs() < 1e-6);
    // Exact positions and sure visibilities cost nothing.
    let mut exact = Vec::new();
    for (anchor, stride, _, points) in &objects {
        for p in points {
            let at = p.unwrap_or_default();
            exact.extend([0, 1].map(|i| ((at[i] - anchor[i]) / stride + 0.5) / 2.0));
            exact.push(if p.is_some() { 30.0 } else { -30.0 });
        }
    }
    let exact = Tensor::from_vec(exact, [3, 12]).unwrap();
    assert!(keypoint_loss(&exact, &targets(&objects), &SIGMAS, &cfg).unwrap().1.total() < 1e-6);
}

#[test]
fn keypoint_loss_gradients_match_finite_differences() {
    let objects = objects();
    let all = GradCheck { max_checks: 0, eps: 3e-3, atol: 2e-3, ..Default::default() };
    for d in [2, 3] {
        // Close enough for the exponential not to vanish.
        let f = |x: &[Tensor]| {
            Ok(keypoint_loss(&x[0], &targets(&objects), &SIGMAS, &KeypointLossConfig::default()).unwrap().0)
        };
        let near = [[0.13, -0.27, 0.4], [0.6, 0.4, -0.7], [-0.3, 0.5, 1.1], [1.4, 0.1, 0.2]];
        let row = near.iter().flat_map(|k| &k[..d]).copied().collect::<Vec<f32>>();
        let raw = Tensor::from_vec(row.repeat(3), [3, 4 * d]).unwrap();
        grad_check_with(f, std::slice::from_ref(&raw), &all).unwrap();
        let grads = {
            let x = raw.requires_grad_();
            let loss = f(std::slice::from_ref(&x)).unwrap();
            f32v(loss.backward().unwrap().get(&x).unwrap())
        };
        // Unlabelled keypoints pull on the visibility only.
        assert!(grads[8 * d..].chunks_exact(d).all(|g| g[0] == 0.0 && g[1] == 0.0));
        assert!(grads[..4 * d].iter().all(|g| *g != 0.0));
    }
}

#[test]
fn keypoint_loss_edge_cases() {
    let (objects, cfg) = (objects(), KeypointLossConfig::default());
    let empty = Tensor::zeros([0, 12]).requires_grad_();
    let (loss, items) = keypoint_loss(&empty, &[], &SIGMAS, &cfg).unwrap();
    assert_eq!((f32v(&loss)[0], items), (0.0, KeypointLossItems::default()));
    loss.backward().unwrap();
    let raw = uniform(&[3, 12], -1.0, 1.0, 2);
    let all = targets(&objects);
    for (raw, targets, sigmas) in [
        (&raw, &all[..2], &SIGMAS[..]),
        (&raw, &all[..], &SIGMAS[..3]),
        (&raw, &all[..], &[0.1, 0.0, 0.1, 0.1][..]),
        (&uniform(&[3, 16], 0.0, 1.0, 2), &all[..], &SIGMAS[..]),
        (&raw.to_dtype(DType::F16).unwrap(), &all[..], &SIGMAS[..]),
    ] {
        assert!(keypoint_loss(raw, targets, sigmas, &cfg).unwrap_err().to_string().contains("keypoint"));
    }
}

fn random_model(cfg: &folo_nn::io::ModelConfig, layout: KeypointLayout, seed: u64) -> FoloPoseModel {
    let model = FoloPoseModel::new(cfg, layout, &mut Rng::seed(seed)).unwrap();
    randomize(&model, seed + 1);
    model.eval();
    model
}

#[test]
fn keypoints_are_decoded_from_their_anchor() {
    let model = random_model(&configs(2)[0], KeypointLayout::new([5, 3], None).unwrap(), 1);
    let _g = no_grad();
    let out = model.forward(&random_images([2, 3, 64, 96], 2)).unwrap();
    assert_eq!(out.kpt_raw.dims(), [2, 15, 126]);
    let boxes =
        [[90, 60], [40, 70]].map(|[w, h]| Letterbox::compute(w, h, 96, 64, &LetterboxOptions::default()));
    let nms = NmsConfig { conf: 0.0, max_det: 40, ..Default::default() };
    let found = postprocess(&out, model.layout(), &boxes, &nms).unwrap();
    let plain = out.detect.detections(&nms, DetectorOutput::default_iou_alpha()).unwrap();
    let (raw, anchors) = (f32v(&out.kpt_raw), &out.detect.head.anchors);
    let mut inside = 0;
    for (i, lb) in boxes.iter().enumerate() {
        assert_eq!(found[i].len(), plain[i].len());
        let decoded = &out.detect.decode_images(DetectorOutput::default_iou_alpha()).unwrap()[i].0;
        for (got, want) in found[i].iter().zip(&plain[i]) {
            assert_eq!(got.detection, to_image(want, lb));
            let a = decoded.iter().position(|b| *b == want.bbox).unwrap();
            let [cx, cy] = anchors.point_px(a).map(|v| v / anchors.strides[a]);
            for (k, p) in got.keypoints.iter().enumerate() {
                let [x, y, v] = [0, 1, 2].map(|j| raw[(i * 15 + k * 3 + j) * 126 + a]);
                // YOLO's decoding, then out of the letterbox and into the image.
                let (x, y) =
                    ((x * 2.0 + cx - 0.5) * anchors.strides[a], (y * 2.0 + cy - 0.5) * anchors.strides[a]);
                let (x, y) = ((x - lb.pad[0]) / lb.ratio[0], (y - lb.pad[1]) / lb.ratio[1]);
                let clip = |v: f32, n: u32| v.clamp(0.0, n as f32);
                assert!((p.x - clip(x, lb.orig[0])).abs() < 1e-3 && (p.y - clip(y, lb.orig[1])).abs() < 1e-3);
                assert!((p.score - 1.0 / (1.0 + (-v).exp())).abs() < 1e-6);
                inside += usize::from(p.x == x && p.y == y);
            }
        }
    }
    assert!(inside > 0);
    assert!(postprocess(&out, &stick_layout(), &boxes, &nms).is_err());
    assert!(postprocess(&out, model.layout(), &boxes[..1], &nms).is_err());
}

#[test]
fn outputs_have_yolo_shapes_and_survive_fusing() {
    for cfg in &configs(1) {
        for (layout, outputs) in
            [(KeypointLayout::coco(), 51), (KeypointLayout::new([4, 2], None).unwrap(), 8)]
        {
            let mut model = random_model(cfg, layout, 3);
            let names: Vec<_> = model.named_tensors().into_iter().map(|t| t.name).collect();
            assert!(names.iter().any(|n| n == "kpt.p4.conv0.conv.weight"));
            let x = random_images([1, 3, 64, 96], 4);
            let _g = no_grad();
            let raw = model.forward(&x).unwrap().kpt_raw;
            assert_eq!(raw.dims(), [1, outputs, 126]);
            model.fuse().unwrap();
            assert!(model.is_fused() && model.named_tensors().iter().all(|t| !t.name.contains(".bn.")));
            assert_same(&model.forward(&x).unwrap().kpt_raw, &raw, 1e-4, "keypoints");
            let nms = NmsConfig { conf: 0.0, ..Default::default() };
            let found = model.predict(&[Image::new(90, 60, [90; 3])], 64, &nms).unwrap();
            assert_eq!(found[0][0].keypoints.len() * model.layout().kpt_shape[1], outputs);
            assert!(outputs == 51 || found[0][0].keypoints.iter().all(|k| k.score == 1.0));
        }
    }
    let bad = KeypointLayout { kpt_shape: [3, 4], flip_idx: None };
    assert!(FoloPoseModel::new(&configs(1)[0], bad, &mut Rng::seed(0)).is_err());
}

#[test]
fn files_give_back_a_v1_model_and_its_layout() {
    check_files(&configs(1)[0], stick_layout());
}

#[test]
fn files_give_back_a_v2_model_and_its_layout() {
    check_files(&configs(1)[1], KeypointLayout::new([4, 2], None).unwrap());
}

fn check_files(cfg: &ModelConfig, layout: KeypointLayout) {
    let dir = TestDir::new("vision-pose");
    let (x, path) = (random_images([1, 3, 64, 64], 5), dir.join("pose.folo"));
    let mut model = random_model(cfg, layout, 6);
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
        let back = FoloPoseModel::open(&path).unwrap();
        assert_eq!((back.layout(), back.is_fused(), back.dtype()), (model.layout(), fuse, DType::F32));
        for (a, b) in back.named_tensors().iter().zip(model.named_tensors()) {
            assert_eq!((&a.name, f32v(&a.tensor)), (&b.name, f32v(&b.tensor)));
        }
        if !half {
            let _g = no_grad();
            assert_eq!(f32v(&back.forward(&x).unwrap().kpt_raw), f32v(&model.forward(&x).unwrap().kpt_raw));
        }
        assert_eq!(FoloPoseModel::from_file(&file, Purpose::Training).is_err(), fuse);
        let e = crate::segment::FoloSegmentModel::open(&path).err().unwrap().to_string();
        assert!(e.contains("`pose`"), "{e}");
    }
}

fn data(images: usize, imgsz: u32) -> SyntheticPoseDataset {
    let cfg = StickConfig { images, imgsz, max_figures: 1, val_fraction: 0.0, ..Default::default() };
    SyntheticPoseDataset::new(cfg, Split::Train).unwrap()
}

fn check_training_loss(cfg: &ModelConfig) {
    let model = FoloPoseModel::new(cfg, stick_layout(), &mut Rng::seed(8)).unwrap();
    check_loss_and_gradients(model, &data(2, 64), &PoseLossConfig::default(), 0.02);
}

#[test]
fn training_loss_reaches_every_v1_weight_on_cpu_and_gpu() {
    check_training_loss(&configs(1)[0]);
}

#[test]
fn training_loss_reaches_every_v2_weight_on_cpu_and_gpu() {
    check_training_loss(&configs(1)[1]);
}

#[test]
fn a_diverged_run_stops_with_the_weights_it_had() {
    let model = FoloPoseModel::new(&configs(1)[0], stick_layout(), &mut Rng::seed(8)).unwrap();
    let before: Vec<_> = model.parameters().iter().map(f32v).collect();
    let data = data(2, 64);
    let cfg = TaskTrainConfig { batch: 2, nbs: 2, imgsz: 64, ema: false, ..Default::default() };
    // The loss is just finite, its gradients are not.
    let loss = PoseLossConfig {
        keypoints: KeypointLossConfig { keypoint_gain: 0.0, visibility_gain: 1e38 },
        ..Default::default()
    };
    let mut trainer = TaskTrainer::new(model, loss, cfg, 2).unwrap();
    let e = trainer.step(first_batch(&data, 2, 64)).unwrap_err().to_string();
    assert!(e.contains("gradient is not finite") && trainer.steps() == 0, "{e}");
    let after: Vec<_> = trainer.model().parameters().iter().map(f32v).collect();
    assert_eq!(before, after);
}

#[test]
fn a_gpu_predicts_what_the_cpu_does() {
    let Some((device, _)) = test_gpu_context() else { return };
    let x = random_images([2, 3, 64, 96], 9);
    for cfg in &configs(1) {
        let mut model = random_model(cfg, stick_layout(), 10);
        model.fuse().unwrap();
        let _g = no_grad();
        let want = model.forward(&x).unwrap().kpt_raw;
        model.to_device(device).unwrap();
        assert_same(&model.forward(&x.to_device(device).unwrap()).unwrap().kpt_raw, &want, 1e-3, "keypoints");
        assert_eq!(
            model.predict(&[Image::new(90, 60, [90; 3])], 64, &NmsConfig::default()).unwrap().len(),
            1
        );
        model.to_device(Device::Cpu).unwrap();
    }
}

#[test]
fn a_refused_batch_leaves_the_norms_as_they_were() {
    let new = || FoloPoseModel::new(&configs(1)[0], stick_layout(), &mut Rng::seed(5)).unwrap();
    check_refused_batches(new, &data(1, 64), PoseLossConfig::default());
}

/// Trains on `data` and returns the mean loss of each epoch and the trained model.
fn train(data: &SyntheticPoseDataset, epochs: usize, imgsz: u32) -> (Vec<TaskLossItems>, FoloPoseModel) {
    let cfg = TaskTrainConfig {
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
    };
    let model = FoloPoseModel::new(&configs(1)[0], stick_layout(), &mut Rng::seed(12)).unwrap();
    let mut trainer = TaskTrainer::new(model, PoseLossConfig::default(), cfg, data.len()).unwrap();
    let mut losses = Vec::new();
    trainer
        .fit(data, None, |e, _, _| {
            losses.push(e.items);
            Ok(true)
        })
        .unwrap();
    (losses, trainer.into_model().unwrap())
}

#[test]
fn training_lowers_the_keypoint_loss() {
    let (losses, _) = train(&data(4, 64), 25, 64);
    let (first, last) = (losses[0], *losses.last().unwrap());
    assert!(last.task[0].1 < 0.6 * first.task[0].1, "keypoint loss {:?} -> {:?}", first.task, last.task);
    assert!(last.total() < 0.7 * first.total());
}

/// `cargo test --release -p folo-vision --lib -- --ignored pose::tests::overfit`.
#[test]
#[ignore = "trains for 300 steps"]
fn overfit_finds_every_keypoint() {
    let data = data(4, 96);
    let (_, model) = train(&data, 300, 96);
    let report = model.validate(&data, 96, 4).unwrap();
    let (boxes, keypoints) = (report.boxes.map50_95, report.keypoints.map50_95);
    assert!(
        report.keypoints.map50 > 0.95 && keypoints > 0.7 && boxes > 0.7,
        "boxes {boxes}, OKS {keypoints}"
    );
}

#[test]
fn unreadable_images_do_not_end_a_run() {
    let data = Damaged(data(3, 64), 3);
    let model = FoloPoseModel::new(&configs(1)[0], stick_layout(), &mut Rng::seed(13)).unwrap();
    let cfg = TaskTrainConfig { epochs: 1, batch: 2, nbs: 2, imgsz: 64, ..Default::default() };
    let mut trainer = TaskTrainer::new(model, PoseLossConfig::default(), cfg, 3).unwrap();
    let mut epochs = 0;
    trainer
        .fit(&data, Some(&data), |_, _, report| {
            let report = report.unwrap();
            assert_eq!((report.boxes.num_images, report.unreadable[0].index), (2, 1));
            epochs += 1;
            Ok(true)
        })
        .unwrap();
    assert_eq!((epochs, trainer.steps()), (1, 2));
    assert_eq!(trainer.unreadable().keys().collect::<Vec<_>>(), [&1]);
    // The schedule was made for three images.
    let e = trainer.fit(&Damaged(data.0, 2), None, |_, _, _| Ok(true)).unwrap_err().to_string();
    assert!(e.contains("3 images"), "{e}");
}

#[test]
fn trainer_checks_settings_averages_weights_and_stops() {
    let data = data(3, 64);
    let make = || FoloPoseModel::new(&configs(1)[0], stick_layout(), &mut Rng::seed(13)).unwrap();
    // Long enough for the average to span more than the last step.
    let cfg = TaskTrainConfig { epochs: 12, batch: 2, nbs: 4, imgsz: 64, ..Default::default() };
    for bad in [
        TaskTrainConfig { epochs: 0, ..cfg.clone() },
        TaskTrainConfig { imgsz: 70, ..cfg.clone() },
        TaskTrainConfig { clip_grad_norm: -1.0, ..cfg.clone() },
    ] {
        assert!(TaskTrainer::new(make(), PoseLossConfig::default(), bad, 3).is_err());
    }
    assert!(TaskTrainer::new(make(), PoseLossConfig::default(), cfg.clone(), 0).is_err());
    let mut fused = make();
    fused.fuse().unwrap();
    assert!(TaskTrainer::new(fused, PoseLossConfig::default(), cfg.clone(), 3).is_err());
    let mut half = make();
    half.to_dtype(DType::F16).unwrap();
    let e = TaskTrainer::new(half, PoseLossConfig::default(), cfg.clone(), 3).err().unwrap().to_string();
    assert!(e.contains("F32"), "{e}");

    // Two batches make one step. The run ends when the callback says so.
    let run = |cfg: TaskTrainConfig| {
        let mut trainer = TaskTrainer::new(make(), PoseLossConfig::default(), cfg, 3).unwrap();
        let mut epochs = 0;
        trainer
            .fit(&data, Some(&data), |e, model, report| {
                assert_eq!((e.epoch, report.unwrap().boxes.num_images), (epochs, 3));
                assert!(model.kpt.outputs() == 39 && e.items.total().is_finite());
                // The model is ready to use and to save, whichever weights it has.
                assert_eq!((model.detector.classes(), model.detector.imgsz()), (data.class_names(), 64));
                assert!(model.predict(&[Image::new(64, 64, [9; 3])], 64, &NmsConfig::default()).is_ok());
                epochs += 1;
                Ok(epochs < 2)
            })
            .unwrap();
        assert_eq!((epochs, trainer.steps()), (2, 2));
        let current = f32v(&trainer.model().kpt.levels[0].out.weight);
        let model = trainer.into_model().unwrap();
        assert_eq!((model.detector.classes(), model.detector.imgsz()), (data.class_names(), 64));
        assert_eq!(f32v(&model.kpt.levels[0].out.weight), current);
        current
    };
    let (averaged, last) = (run(cfg.clone()), run(TaskTrainConfig { ema: false, ..cfg.clone() }));
    assert_ne!(averaged, last);
    assert_eq!(averaged, run(cfg.clone()), "a run is reproducible");

    // A dataset with other keypoints or classes is refused before training, and before validating.
    let other = FoloPoseModel::new(&configs(1)[0], KeypointLayout::coco(), &mut Rng::seed(0)).unwrap();
    other.eval();
    assert!(other.validate(&data, 64, 2).unwrap_err().to_string().contains("kpt_shape"));
    let e = make().validate_with(&data, 64, 2, &[0.1; 4]).unwrap_err().to_string();
    assert!(e.contains("4 keypoint sigmas"), "{e}");
    let mut trainer = TaskTrainer::new(other, PoseLossConfig::default(), cfg.clone(), 3).unwrap();
    let e = trainer.fit(&data, None, |_, _, _| Ok(true)).unwrap_err().to_string();
    assert!(e.contains("kpt_shape"), "{e}");
    let other = FoloPoseModel::new(&configs(2)[0], stick_layout(), &mut Rng::seed(0)).unwrap();
    let mut trainer = TaskTrainer::new(other, PoseLossConfig::default(), cfg, 3).unwrap();
    assert!(trainer.fit(&data, None, |_, _, _| Ok(true)).unwrap_err().to_string().contains("classes"));
}

#[derive(Deserialize)]
struct Fixture {
    classes: usize,
    coco: CocoAp,
    images: Vec<PoseImage>,
}

#[derive(Deserialize)]
struct PoseImage {
    truths: Vec<Truth>,
    preds: Vec<Pred>,
    /// Per class, the OKS of its best 20 detections with its truths.
    oks: Vec<Vec<Vec<f64>>>,
}

#[derive(Deserialize)]
struct Truth {
    class: u32,
    /// `x y w h`.
    bbox: [f32; 4],
    area: f32,
    keypoints: Vec<(f32, f32, u8)>,
    crowd: u8,
}

#[derive(Deserialize)]
struct Pred {
    class: u32,
    score: f32,
    keypoints: Vec<[f32; 2]>,
}

/// `bench/parity/task_reference.py` made the poses and scored them with pycocotools.
#[test]
fn oks_and_ap_match_pycocotools() {
    let fx: Fixture =
        serde_json::from_str(include_str!("../../tests/fixtures/coco_tasks/keypoints.json")).unwrap();
    let mut eval = PoseEvaluator::new(fx.classes, COCO_SIGMAS.to_vec()).unwrap();
    let (mut unlabelled, mut crowds, mut compared) = (0, 0, 0);
    for image in &fx.images {
        let truth = |t: &Truth| {
            let [x, y, w, h] = t.bbox;
            let flag = |v| [Visibility::Unlabeled, Visibility::Hidden, Visibility::Visible][usize::from(v)];
            PoseTruth {
                class: t.class,
                bbox: Xyxy::new(x, y, x + w, y + h),
                area: t.area,
                keypoints: t.keypoints.iter().map(|&(x, y, v)| KeypointLabel::new(x, y, flag(v))).collect(),
                crowd: t.crowd == 1,
            }
        };
        let pred = |p: &Pred| PoseDetection {
            detection: Detection { bbox: Xyxy::new(0.0, 0.0, 1.0, 1.0), score: p.score, class: p.class },
            keypoints: p.keypoints.iter().map(|&[x, y]| Keypoint { x, y, score: 1.0 }).collect(),
        };
        let truths: Vec<_> = image.truths.iter().map(truth).collect();
        let preds: Vec<_> = image.preds.iter().map(pred).collect();
        for (class, want) in image.oks.iter().enumerate() {
            let of = |c: u32| c as usize == class;
            let mut best: Vec<_> = preds.iter().filter(|p| of(p.detection.class)).collect();
            best.sort_by(|a, b| b.detection.score.total_cmp(&a.detection.score));
            for (p, row) in best.iter().zip(want) {
                for (t, want) in truths.iter().filter(|t| of(t.class)).zip(row) {
                    let got = oks(&p.keypoints, t, &COCO_SIGMAS);
                    assert!((got - want).abs() < 1e-6, "{got} vs {want}");
                    compared += 1;
                }
            }
        }
        unlabelled += truths.iter().filter(|t| !t.keypoints.iter().any(|k| k.is_labeled())).count();
        crowds += truths.iter().filter(|t| t.crowd).count();
        eval.add_image(&preds, &truths);
    }
    assert!(unlabelled > 0 && crowds > 0 && compared > 100, "{unlabelled} {crowds} {compared}");
    fx.coco.assert_matches(&eval.compute().keypoints);
}

#[test]
fn truths_come_from_labels() {
    let data = data(2, 64);
    let sigmas = default_sigmas(&stick_layout());
    assert_eq!(sigmas, vec![1.0 / 13.0; 13]);
    assert_eq!(default_sigmas(&KeypointLayout::coco()), COCO_SIGMAS);
    assert!(PoseEvaluator::new(1, vec![0.1, -0.1]).is_err());
    let mut eval = PoseEvaluator::new(1, sigmas).unwrap();
    for i in 0..data.len() {
        let sample = data.get(i).unwrap();
        let truths: Vec<_> = sample.labels.iter().map(|l| PoseTruth::from_label(l, 64, 64)).collect();
        let pred = |t: &PoseTruth| PoseDetection {
            detection: Detection { bbox: t.bbox, score: 0.9, class: t.class },
            keypoints: t.keypoints.iter().map(|k| Keypoint { x: k.x, y: k.y, score: 1.0 }).collect(),
        };
        assert!(truths.iter().all(|t| (t.area - 0.53 * t.bbox.area()).abs() < 1e-3));
        eval.add_image(&truths.iter().map(pred).collect::<Vec<_>>(), &truths);
    }
    let report = eval.compute();
    assert_eq!((report.keypoints.map50_95, report.boxes.map50_95), (1.0, 1.0));
    let json = serde_json::to_string(&PoseDetection {
        detection: Detection { bbox: Xyxy::new(0.0, 1.0, 2.0, 3.0), score: 0.5, class: 0 },
        keypoints: vec![Keypoint::default()],
    });
    assert!(json.unwrap().contains(r#""keypoints":[{"x":0.0,"y":0.0,"score":0.0}]"#));
}
