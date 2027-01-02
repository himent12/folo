//! Tests that segmentation and pose models share, and helpers for their own tests.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::dataset::task::{TaskDataset, TaskLoaderConfig, epoch_batches};
use folo_nn::Module;
use folo_nn::io::ModelConfig;

use super::*;
use crate::boxes::Xyxy;
use crate::fusion::{BoxFusion, ScoreRule};
use crate::loss::{BoxLossKind, ImageTargets, LossConfig};
use crate::model::v2::FoloV2Config;
use crate::model::{Detector, DetectorOutput, HeadMode};
use crate::nms::{NmsConfig, NmsKind};
use crate::test_util::{copy_uniform, det_bits, f32v, test_gpu, test_gpu_context};

/// A v1 and a v2 detector config, the second with every v2 part that changes the head's inputs.
pub(crate) fn configs(classes: usize) -> [ModelConfig; 2] {
    let v2 = FoloV2Config::new("n", classes).unwrap().with_iou_head(true).to_model_config().unwrap();
    [ModelConfig::new("n", classes).unwrap(), v2]
}

pub(crate) fn random_images(dims: [usize; 4], seed: u64) -> Tensor {
    Tensor::rand_uniform(dims, 0.0, 1.0, &mut Rng::seed(seed))
}

pub(crate) fn uniform(dims: &[usize], lo: f32, hi: f32, seed: u64) -> Tensor {
    Tensor::rand_uniform(dims, lo, hi, &mut Rng::seed(seed))
}

pub(crate) fn overfit_task_config(epochs: usize, imgsz: u32, lr0: f64) -> TaskTrainConfig {
    TaskTrainConfig {
        epochs,
        batch: 4,
        nbs: 4,
        imgsz,
        adamw: true,
        lr0,
        lrf: 0.1,
        momentum: 0.9,
        warmup_epochs: 2.0,
        warmup_bias_lr: lr0,
        flip_lr: 0.0,
        ..Default::default()
    }
}

pub(crate) fn gpu_test_dtypes(ctx: &folo_gpu::GpuContext, f16_tol: f32) -> Vec<(DType, f32)> {
    let mut types = vec![(DType::F32, 1e-3)];
    if ctx.caps().shader_f16 {
        types.push((DType::F16, f16_tol));
    }
    types
}

#[track_caller]
pub(crate) fn assert_named_tensors_eq(a: &dyn Module, b: &dyn Module) {
    for (a, b) in a.named_tensors().iter().zip(b.named_tensors()) {
        assert_eq!((&a.name, f32v(&a.tensor)), (&b.name, f32v(&b.tensor)));
    }
}

#[track_caller]
pub(crate) fn assert_grad_norms_close(
    got: &[(String, Vec<f32>)],
    want: &[(String, Vec<f32>)],
    tol: f32,
    noise_scale: f32,
) {
    let norm = |v: &mut dyn Iterator<Item = f32>| v.map(|x| x * x).sum::<f32>().sqrt();
    let noise = noise_scale * norm(&mut want.iter().flat_map(|(_, g)| g.iter().copied()));
    for ((name, got), (_, want)) in got.iter().zip(want) {
        let off = norm(&mut got.iter().zip(want).map(|(a, b)| a - b));
        let size = norm(&mut want.iter().copied());
        assert!(off <= tol * size + noise, "{name}: gradient off by {off} of {size}");
    }
}

/// Trains `model` on `data` and returns the mean loss of each epoch and the trained model.
pub(crate) fn train_task<M: TaskModel>(
    model: M,
    data: &dyn TaskDataset<M::Label>,
    loss: M::LossConfig,
    cfg: TaskTrainConfig,
) -> (Vec<TaskLossItems>, M) {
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

/// Weights of a trained model's size: fresh ones leave the outputs of the last layers nearly equal.
pub(crate) fn randomize(m: &dyn Module, seed: u64) {
    let _g = no_grad();
    let mut rng = Rng::seed(seed);
    for t in m.named_tensors() {
        let (lo, hi) = match t.name.as_str() {
            n if n.ends_with("running_mean") => (-0.2, 0.2),
            n if n.ends_with("running_var") => (0.5, 1.5),
            n if n.ends_with("out.bias") => (-1.0, 1.0),
            _ => continue,
        };
        copy_uniform(&t.tensor, lo, hi, &mut rng);
    }
}

/// The largest difference of two outputs relative to the size of the values.
#[track_caller]
pub(crate) fn assert_same(got: &Tensor, want: &Tensor, tol: f32, what: &str) {
    assert_eq!(got.dims(), want.dims(), "{what}");
    let (got, want) = (f32v(got), f32v(want));
    let scale = want.iter().fold(1.0f32, |m, v| m.max(v.abs()));
    let off = got.iter().zip(&want).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(off <= tol * scale, "{what}: off by {off}, values up to {scale}");
}

/// The first `len` images of a dataset, of which image 1 cannot be read.
pub(crate) struct Damaged<D>(pub D, pub usize);

impl<L: folo_data::dataset::task::TaskLabel, D: TaskDataset<L>> TaskDataset<L> for Damaged<D> {
    fn len(&self) -> usize {
        self.1
    }
    fn get(&self, index: usize) -> folo_data::Result<folo_data::dataset::task::TaskSample<L>> {
        if index == 1 { Err(folo_data::DataError::Config("damaged".into())) } else { self.0.get(index) }
    }
    fn labels(&self, index: usize) -> &[L] {
        self.0.labels(index)
    }
    fn class_names(&self) -> &[String] {
        self.0.class_names()
    }
    fn layout(&self) -> &L::Layout {
        self.0.layout()
    }
}

/// The first training batch of `data`.
pub(crate) fn first_batch<L: folo_data::dataset::task::TaskLabel>(
    data: &dyn TaskDataset<L>,
    batch_size: usize,
    imgsz: u32,
) -> folo_data::dataset::task::TaskBatch<L> {
    let cfg = TaskLoaderConfig { batch_size, imgsz, seed: 0, shuffle: false, flip_lr: 0.0 };
    epoch_batches(data, &cfg, 0).unwrap().next().unwrap().unwrap()
}

/// The loss is finite, reaches every weight, and is the same on a GPU, gradients included.
pub(crate) fn check_loss_and_gradients<M: TaskModel>(
    mut model: M,
    data: &dyn TaskDataset<M::Label>,
    cfg: &M::LossConfig,
    tol: f32,
) {
    model.train();
    let batch = first_batch(data, 2, 64);
    let images = Tensor::from_vec(batch.images, batch.shape).unwrap();
    let loss = model.loss(&images, &batch.labels, cfg).unwrap();
    assert!(loss.num_fg > 0);
    let sum = loss.items.total() * batch.shape[0] as f32;
    assert!((loss.total_value - sum).abs() < 1e-3 * sum, "{} is not {sum}", loss.total_value);
    assert!((f32v(&loss.total)[0] - sum).abs() < 1e-3 * sum);
    assert!(loss.items.task.iter().all(|(name, v)| !name.is_empty() && *v > 0.0), "{:?}", loss.items.task);
    let grads = loss.total.backward().unwrap();
    let params = model.named_parameters();
    let want: Vec<(String, Vec<f32>)> = params
        .iter()
        .map(|(name, p)| {
            (name.clone(), f32v(grads.get(p).unwrap_or_else(|| panic!("{name} has no gradient"))))
        })
        .collect();
    assert!(params.iter().any(|(n, _)| is_task_tensor(n)));
    // The IoU head, which v2 detectors can have, changes the scores, so it has to learn too.
    assert_eq!(loss.items.aux > 0.0, params.iter().any(|(n, _)| n.contains("iou_out")), "{:?}", loss.items);
    // A level without assigned anchors has no gradient, so each part counts over all levels.
    let part = |name: &str| ["p3.", "p4.", "p5."].iter().fold(name.to_string(), |n, p| n.replace(p, ""));
    let mut reached = std::collections::BTreeMap::new();
    for (name, g) in &want {
        assert!(g.iter().all(|v| v.is_finite()), "gradient of {name}");
        *reached.entry(part(name)).or_insert(false) |= g.iter().any(|v| *v != 0.0);
    }
    assert!(reached.values().all(|r| *r), "{reached:?}");

    check_background_batch(&model, &images, cfg);

    let Some((device, _)) = test_gpu_context() else { return };
    // The batch statistics moved in the first pass, but training does not read them.
    model.to_device(device).unwrap();
    let images = images.to_device(device).unwrap();
    check_background_batch(&model, &images, cfg);
    let on_gpu = model.loss(&images, &batch.labels, cfg).unwrap();
    assert_eq!(on_gpu.num_fg, loss.num_fg);
    assert!((on_gpu.total_value - loss.total_value).abs() < 1e-3 * loss.total_value);
    let grads = on_gpu.total.backward().unwrap();
    let got: Vec<_> =
        model.named_parameters().into_iter().map(|(n, p)| (n, f32v(grads.get(&p).unwrap()))).collect();
    // A bias before a norm has no effect: its gradient is the rounding error of a sum that should be zero.
    assert_grad_norms_close(&got, &want, tol, 1e-6);
}

/// The running statistics of a model's norms.
pub(crate) fn statistics(m: &dyn Module) -> Vec<f32> {
    m.named_tensors().iter().filter(|t| t.name.contains("running_")).flat_map(|t| f32v(&t.tensor)).collect()
}

/// Generates the four shared `FitConfig`-based trainer tests (step-loop parity, GPU parity, refused
/// batches, and malformed-batch rollback) for classify and OBB trainer test modules.
macro_rules! fit_trainer_tests {
    (
        trainer: $trainer:ty,
        model: $model:ty,
        new_model: $new_model:expr,
        new_loop_model: $new_loop_model:expr,
        data: $data:expr,
        step_data: $step_data:expr,
        malformed_data: $malformed_data:expr,
        cfg: $cfg:expr,
        weight: |$m:ident| $weight:expr,
        loss_val: |$r:ident| $loss_val:expr,
        val_images: $val_images:expr,
        check_training: $check_training:expr $(,)?
    ) => {
        #[test]
        fn a_loop_of_steps_trains_like_train_epoch() {
            let data = $step_data;
            let mut cfg = ($cfg)(2);
            (cfg.fit.ema, cfg.fit.nominal_batch) = (true, data.source().len().min(4).max(2));
            let make = || <$trainer>::new($new_loop_model, cfg, &data).unwrap();
            let (mut whole, mut steps) = (make(), make());
            for epoch in 0..2 {
                whole.train_epoch(&data).unwrap();
                for batch in data.epoch(epoch) {
                    steps.train_step(&batch.unwrap()).unwrap();
                }
                steps.end_epoch().unwrap();
            }
            let weights = |$m: &$model| f32v($weight);
            let averaged = steps
                .with_averaged(|m| {
                    assert!(!$check_training || !folo_nn::Module::is_training(m));
                    Ok(weights(m))
                })
                .unwrap();
            assert!(!$check_training || folo_nn::Module::is_training(steps.model()));
            assert_ne!(averaged, weights(steps.model()));
            for trainer in [whole, steps] {
                assert_eq!(weights(&trainer.into_model().unwrap()), averaged);
            }
        }

        #[test]
        fn gpu_training_follows_the_cpu() {
            let Some(gpu) = test_gpu() else { return };
            let data = $data;
            let mut cfg = ($cfg)(2);
            (cfg.fit.ema, cfg.fit.optimizer, cfg.fit.lr0) = (true, OptimKind::MuSgd, 0.01);
            let run = |device| {
                let mut m = $new_model;
                m.to_device(device).unwrap();
                let weights = |$m: &$model| f32v($weight);
                let start = weights(&m);
                let mut t = <$trainer>::new(m, cfg, &data).unwrap();
                let mut losses = Vec::new();
                t.fit(&data, None, |$r| losses.push($loss_val)).unwrap();
                assert_ne!(weights(t.model()), start, "the weights did not change");
                assert_eq!(t.validate(&data).unwrap().images, $val_images);
                assert_eq!(t.into_model().unwrap().device(), device);
                losses
            };
            let (want, got) = (run(Device::Cpu), run(gpu));
            assert!(want.iter().zip(&got).all(|(w, g)| (w - g).abs() < 0.05 * w), "{got:?} {want:?}");
        }

        #[test]
        fn a_refused_batch_leaves_the_norms_as_they_were() {
            let data = $data;
            let good = data.epoch(0).next().unwrap().unwrap();
            for device in [Some(Device::Cpu), test_gpu()].into_iter().flatten() {
                for (value, ema) in [(f32::NAN, false), (1e25, false), (1e25, true)] {
                    let mut cfg = ($cfg)(2);
                    cfg.fit.ema = ema;
                    let mut m = $new_model;
                    m.to_device(device).unwrap();
                    let mut t = <$trainer>::new(m, cfg, &data).unwrap();
                    t.train_step(&good).unwrap();
                    let before = statistics(t.model());
                    let mut bad = good.clone();
                    bad.images[100] = value;
                    assert!(t.train_step(&bad).is_err());
                    assert!(statistics(t.model()) == before, "{device:?}, {value}, average {ema}");
                    t.train_step(&good).unwrap();
                    assert!(statistics(&t.into_model().unwrap()).iter().all(|v| v.is_finite()));
                }
            }
        }

        #[test]
        fn a_malformed_batch_takes_the_batches_before_it_along() {
            let data = $malformed_data;
            let good = data.epoch(0).next().unwrap().unwrap();
            let mut bad = good.clone();
            bad.images.pop();
            let mut cfg = ($cfg)(2);
            (cfg.fit.warmup_epochs, cfg.fit.ema) = (0.0, false);
            let make = || <$trainer>::new($new_model, cfg, &data).unwrap();
            let weights = |$m: &$model| f32v($weight);
            let state = |t: &$trainer| (weights(t.model()), statistics(t.model()));
            let (mut clean, mut t) = (make(), make());
            let start = state(&t);
            t.train_step(&good).unwrap();
            assert!(t.train_step(&bad).is_err());
            assert!(state(&t) == start, "back to the last update");
            for t in [&mut clean, &mut t] {
                t.train_step(&good).unwrap();
                assert!(state(t).0 == start.0, "an update with one batch");
                t.train_step(&good).unwrap();
                assert!(state(t).0 != start.0, "no update with two batches");
            }
            assert!(state(&t) == state(&clean));
        }
    };
}
pub(crate) use fit_trainer_tests;

/// A batch that cannot be used leaves the norms of a model as they were after the last step, with and without an
/// average.
pub(crate) fn check_refused_batches<M: TaskModel>(
    new: impl Fn() -> M,
    data: &dyn TaskDataset<M::Label>,
    loss: M::LossConfig,
) {
    let good = first_batch(data, 1, 64);
    let with = |value: f32| {
        let mut batch = good.clone();
        batch.images[100] = value;
        batch
    };
    for device in [Some(Device::Cpu), test_gpu()].into_iter().flatten() {
        let on_device = || {
            let mut model = new();
            model.to_device(device).unwrap();
            model
        };
        // The loss alone does not show the second one: dividing by an infinite deviation gives zeros.
        let model = on_device();
        model.train();
        let images = Tensor::from_vec(with(1e25).images, good.shape).unwrap().to_device(device).unwrap();
        assert!(model.loss(&images, &good.labels, &loss).unwrap().total_value.is_finite());
        assert!(statistics(&model).iter().any(|v| !v.is_finite()));

        for (value, why) in [(f32::NAN, "the loss"), (1e25, "the running statistics")] {
            for ema in [false, true] {
                let cfg = TaskTrainConfig { batch: 1, nbs: 2, imgsz: 64, ema, ..Default::default() };
                let mut trainer = TaskTrainer::new(on_device(), loss.clone(), cfg, 2).unwrap();
                // The model being trained, not its average.
                let before = statistics(&trainer.stepper.model);
                trainer.step(good.clone()).unwrap();
                let e = trainer.step(with(value)).err().map(|e| e.to_string()).unwrap_or_default();
                assert!(statistics(&trainer.stepper.model) == before, "{device:?}, {value}, average {ema}");
                assert!(e.contains(why) && trainer.steps() == 0, "{e}");
                // The first batch went with the bad one, so the next step takes two more.
                trainer.step(good.clone()).unwrap();
                assert_eq!(trainer.steps(), 0);
                trainer.step(good.clone()).unwrap();
                assert_eq!(trainer.steps(), 1);
                assert!(statistics(trainer.model()).iter().all(|v| v.is_finite()));
                assert!(statistics(&trainer.into_model().unwrap()).iter().all(|v| v.is_finite()));
            }
        }
    }
}

/// The average keeps up with a short run from scratch. From trained weights it is an average over a part of the run.
pub(crate) fn check_average<M: TaskModel>(
    new: impl Fn() -> M,
    data: &dyn TaskDataset<M::Label>,
    loss: M::LossConfig,
) {
    let weights = |m: &M| m.parameters().iter().flat_map(f32v).collect::<Vec<_>>();
    let distance = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| (a - b) * (a - b)).sum::<f32>().sqrt();
    // How far the average is behind the current weights, as a share of the way they went.
    let lag = |start: &dyn Fn() -> M| {
        let [average, current] = [true, false].map(|ema| {
            let cfg = TaskTrainConfig { epochs: 12, batch: 1, nbs: 1, imgsz: 64, ema, ..Default::default() };
            let mut trainer = TaskTrainer::new(start(), loss.clone(), cfg, 1).unwrap();
            trainer.fit(data, None, |_, _, _| Ok(true)).unwrap();
            weights(&trainer.into_model().unwrap())
        });
        distance(&average, &current) / distance(&weights(&start()), &current)
    };
    let scratch = lag(&new);
    let tuned = lag(&|| {
        let model = new();
        randomize(&model, 6);
        model
    });
    assert!(scratch < 0.01, "from scratch the average is {scratch} behind");
    assert!((0.05..0.5).contains(&tuned), "from trained weights the average is {tuned} behind");
}

/// Images without objects train the scores only.
#[track_caller]
fn check_background_batch<M: TaskModel>(model: &M, images: &Tensor, cfg: &M::LossConfig) {
    let loss = model.loss(images, &vec![Vec::new(); images.dims()[0]], cfg).unwrap();
    assert_eq!((loss.num_fg, loss.items.task.map(|t| t.1)), (0, [0.0; 2]));
    assert!(loss.total_value > 0.0 && loss.items.detect.cls > 0.0 && loss.items.aux == 0.0);
    let grads = loss.total.backward().unwrap();
    for (name, p) in model.named_parameters().into_iter().filter(|(n, _)| is_task_tensor(n)) {
        assert!(grads.get(&p).is_none_or(|g| f32v(g).iter().all(|v| *v == 0.0)), "gradient of {name}");
    }
}

fn is_task_tensor(name: &str) -> bool {
    ["proto.", "coef.", "kpt."].iter().any(|p| name.starts_with(p))
}

#[test]
fn selection_is_the_detectors_and_keeps_the_anchor() {
    let x = random_images([2, 3, 64, 96], 1);
    for (cfg, conf) in configs(3).iter().zip([0.3, 0.1]) {
        let det = Detector::from_model_config(cfg, &mut Rng::seed(4)).unwrap();
        randomize(&det, 5);
        det.eval();
        let out = {
            let _g = no_grad();
            det.forward_head_with_pyramid(&x, HeadMode::O2m).unwrap().0
        };
        let decoded = out.decode_images(DetectorOutput::default_iou_alpha()).unwrap();
        let base = NmsConfig { conf, ..Default::default() };
        let found = out.detections(&base, DetectorOutput::default_iou_alpha()).unwrap();
        let class = found.iter().flatten().next().unwrap().class;
        for nms in [
            base.clone(),
            NmsConfig { multi_label: true, max_candidates: 50, ..base.clone() },
            NmsConfig { agnostic: true, max_det: 5, nms_kind: NmsKind::Diou, ..base.clone() },
            NmsConfig { classes: Some(vec![class]), conf_inclusive: true, ..base.clone() },
            base.clone().with_per_class_conf([(0, 0.9), (2, 0.2)].into()),
        ] {
            let want = out.detections(&nms, DetectorOutput::default_iou_alpha()).unwrap();
            let got = select(&out, &nms).unwrap();
            assert!(want.iter().any(|d| !d.is_empty()), "{nms:?}");
            for ((got, want), (boxes, scores)) in got.iter().zip(&want).zip(&decoded) {
                let dets: Vec<_> = got.iter().map(|s| s.detection).collect();
                assert_eq!(det_bits(&dets), det_bits(want), "{nms:?}");
                for s in got {
                    let (a, c) = (s.anchor as usize, s.detection.class as usize);
                    assert_eq!((s.detection.bbox, s.detection.score), (boxes[a], scores[a * 3 + c]));
                }
            }
        }
        for bad in [
            NmsConfig { fusion: BoxFusion::Vote, ..base.clone() },
            NmsConfig { score: ScoreRule::Consensus, ..base.clone() },
            NmsConfig { nms_kind: NmsKind::SoftGaussian { sigma: 0.5 }, ..base.clone() },
        ] {
            assert!(select(&out, &bad).unwrap_err().to_string().contains("box fusion"), "{bad:?}");
        }
        assert!(select(&out, &NmsConfig { conf: f32::NAN, ..base }).is_err());
    }
}

#[test]
fn positives_point_at_the_object_of_each_anchor() {
    let det = Detector::from_model_config(&configs(3)[0], &mut Rng::seed(4)).unwrap();
    let (out, _) = det.forward_head_with_pyramid(&random_images([2, 3, 64, 64], 2), HeadMode::O2m).unwrap();
    let (a, b) = (Xyxy::new(4.0, 4.0, 40.0, 44.0), Xyxy::new(20.0, 16.0, 60.0, 62.0));
    let targets = vec![
        // The same box with two classes, another box, and an exact duplicate.
        ImageTargets { boxes: vec![a, a, b, b], labels: vec![0, 1, 1, 1], weights: None },
        ImageTargets { boxes: vec![b], labels: vec![2], weights: None },
    ];
    let cfg = LossConfig::default();
    let positives = detection_loss_with_positives(&out, targets.clone(), &cfg, 1.0).unwrap().positives;
    let positives = positives.unwrap();
    let mut seen = vec![vec![0; 4], vec![0; 1]];
    for i in 0..positives.len() {
        let (image, object) = (positives.image[i] as usize, positives.object[i] as usize);
        let [x, y] = out.head.anchors.point_px(positives.anchor[i] as usize);
        let t = &targets[image].boxes[object];
        assert!(x > t.x1 && x < t.x2 && y > t.y1 && y < t.y2, "anchor {x},{y} is outside {t:?}");
        seen[image][object] += 1;
    }
    assert!(seen[0][0] + seen[0][1] > 0 && seen[0][2] > 0 && seen[1][0] > 0, "{seen:?}");
    assert_eq!(seen[0][3], 0, "the first duplicate owns the anchors");
    // Rows of a per-anchor tensor that holds its own index.
    let n = out.head.num_anchors();
    let raw = Tensor::from_vec((0..2 * 3 * n).map(|v| v as f32).collect::<Vec<_>>(), [2, 3, n]).unwrap();
    let rows = f32v(&positives.gather(&raw).unwrap());
    for (i, &row) in rows.as_chunks::<3>().0.iter().enumerate() {
        let at = |d: usize| ((positives.image[i] as usize * 3 + d) * n + positives.anchor[i] as usize) as f32;
        assert_eq!(row, [at(0), at(1), at(2)]);
    }
    let wiou = LossConfig { box_loss: BoxLossKind::WiouV3, ..cfg };
    let e = detection_loss_with_positives(&out, targets.clone(), &wiou, 1.0).err().unwrap().to_string();
    assert!(e.contains("WIoU"), "{e}");
    // Without objects there are no positives, and a NaN output gives none at all.
    let none = vec![ImageTargets::default(), ImageTargets::default()];
    assert_eq!(detection_loss_with_positives(&out, none, &cfg, 1.0).unwrap().positives.unwrap().len(), 0);
}

#[test]
fn branches_follow_the_anchor_order_and_type_of_the_head() {
    let mut rng = Rng::seed(3);
    let mut init = crate::model::blocks::Init::new(&mut rng);
    let branch = AnchorBranch::new([8, 12, 16], 6, &mut init);
    branch.eval();
    let feats = [(8, 6, 4), (12, 3, 2), (16, 2, 1)]
        .map(|(c, h, w)| Tensor::rand_uniform([2, c, h, w], -1.0, 1.0, &mut Rng::seed(c as u64)));
    let y = branch.forward(&feats).unwrap();
    assert_eq!((branch.outputs(), y.dims(), y.dtype()), (6, &[2, 6, 24 + 6 + 2][..], DType::F32));
    // Each level fills its own range, row by row.
    let level = |i: usize| {
        let l = &branch.levels[i];
        use folo_nn::Forward;
        l.out.forward(&l.conv1.forward(&l.conv0.forward(&feats[i]).unwrap()).unwrap()).unwrap()
    };
    let (y, last) = (f32v(&y), f32v(&level(1)));
    for (channel, row) in last.as_chunks::<6>().0.iter().take(6).enumerate() {
        assert_eq!(&y[channel * 32 + 24..][..6], row);
    }
}
