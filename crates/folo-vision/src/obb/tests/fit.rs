//! Training: a small model learns two images by heart.

use folo_core::Device;
use folo_data::Split;
use folo_data::dataset::obb::{OBB_SHAPES, ObbLoader, ObbLoaderConfig, SyntheticObb, SyntheticObbConfig};
use folo_nn::optim::OptimKind;
use std::sync::Arc;

use crate::model::ModelConfig;
use crate::obb::*;
use crate::task_head::tests::statistics;
use crate::test_util::{f32v, test_gpu};

/// Two synthetic 64-pixel images with rotated shapes, in one batch without augmentation.
fn loader(classes: usize) -> ObbLoader {
    let cfg = SyntheticObbConfig {
        images: 2,
        classes: OBB_SHAPES[..classes].iter().map(|c| c.to_string()).collect(),
        imgsz: 64,
        seed: 2,
        min_objects: 1,
        max_objects: 2,
        val_fraction: 0.0,
        ..SyntheticObbConfig::default()
    };
    let data = SyntheticObb::new(cfg, Split::Train).unwrap();
    ObbLoader::new(Arc::new(data), ObbLoaderConfig { shuffle: false, ..ObbLoaderConfig::val(2, 64) }).unwrap()
}

fn config(o2o: bool) -> ModelConfig {
    let mut c = ModelConfig::new("n", 2).unwrap();
    // Statistics that follow a run of a few dozen steps.
    c.bn_momentum = 0.3;
    if o2o {
        c.head = "o2o".into();
    }
    c
}

fn fit_config(epochs: u32) -> FitConfig {
    FitConfig {
        epochs,
        optimizer: OptimKind::AdamW,
        lr0: 0.005,
        lrf: 0.1,
        warmup_epochs: 1.0,
        weight_decay: 0.0,
        nominal_batch: 2,
        ..FitConfig::default()
    }
}

#[test]
fn a_small_model_overfits_rotated_shapes() {
    let data = loader(2);
    let fit = FitConfig { warmup_epochs: 0.0, ..fit_config(20) };
    let cfg = ObbTrainConfig { fit, loss: ObbLossConfig::default() };
    let mut trainer = ObbTrainer::new(FoloObbModel::new(&config(false)).unwrap(), cfg, &data).unwrap();
    let mut losses = Vec::new();
    trainer.fit(&data, None, |r| losses.push(r.loss)).unwrap();
    let (first, last) = (losses[0], losses[losses.len() - 1]);
    assert!(last.total() < 0.4 * first.total(), "{first:?} -> {last:?}");
    let report = trainer.validate(&data).unwrap();
    assert!(report.map50 > 0.95, "{report:?}");

    // Every object is found, turned the right way.
    let model = trainer.into_model().unwrap();
    assert_eq!(model.imgsz(), 64);
    let nms = ObbNmsConfig { conf: 0.3, ..ObbNmsConfig::default() };
    let batch = data.epoch(0).next().unwrap().unwrap();
    let x = folo_core::Tensor::from_slice(&batch.images, batch.shape).unwrap();
    for (dets, truths) in model.detect(&x, &nms).unwrap().iter().zip(&batch.targets) {
        for t in truths {
            let iou = dets
                .iter()
                .filter(|d| d.class == t.class)
                .map(|d| rotated_iou(&d.bbox, &t.bbox))
                .fold(0.0, f32::max);
            assert!(iou > 0.6, "{t:?} in {dets:?}");
        }
    }
}

#[test]
fn trainer_steps_average_and_check_their_input() {
    let data = loader(2);
    let fit = FitConfig { ema: true, optimizer: OptimKind::MuSgd, lr0: 0.01, ..fit_config(2) };
    let cfg = ObbTrainConfig { fit, loss: ObbLossConfig::default() };
    let model = |o2o| FoloObbModel::new(&config(o2o)).unwrap();
    let mut t = ObbTrainer::new(model(true), cfg, &data).unwrap();
    let mut reports = Vec::new();
    t.fit(&data, Some(&data), |r| reports.push(r.clone())).unwrap();
    assert_eq!(reports.iter().map(|r| r.epoch).collect::<Vec<_>>(), [0, 1]);
    assert!(reports.iter().all(|r| r.loss.total() > 0.0 && r.val.as_ref().unwrap().images == 2));
    assert!(!t.into_model().unwrap().is_fused());

    let mut fused = model(false);
    fused.fuse().unwrap();
    assert!(ObbTrainer::new(fused, cfg, &data).is_err());
    assert!(ObbTrainer::new(model(false), cfg, &loader(3)).is_err(), "class counts differ");
    let bad = ObbTrainConfig { fit: FitConfig { epochs: 0, ..fit }, ..cfg };
    assert!(ObbTrainer::new(model(false), bad, &data).is_err());
    let m = model(false);
    assert!(evaluate_obb(&m, &data, &ObbNmsConfig::eval()).is_err(), "still in training mode");
    folo_nn::Module::eval(&m);
    assert!(evaluate_obb(&m, &data, &ObbNmsConfig::eval()).is_ok());
    assert!(evaluate_obb(&m, &loader(3), &ObbNmsConfig::eval()).is_err(), "class counts differ");
    // The averaged copy predicts with the branch the model was set to.
    let mut m = model(true);
    m.set_head_mode(crate::model::HeadMode::O2m).unwrap();
    assert_eq!(m.twin().unwrap().head_mode(), crate::model::HeadMode::O2m);
}

#[test]
fn gpu_training_follows_the_cpu() {
    let Some(gpu) = test_gpu() else { return };
    let data = loader(2);
    let fit = FitConfig { ema: true, optimizer: OptimKind::MuSgd, lr0: 0.01, ..fit_config(2) };
    let cfg = ObbTrainConfig { fit, loss: ObbLossConfig::default() };
    let run = |device| {
        let mut m = FoloObbModel::new(&config(false)).unwrap();
        m.to_device(device).unwrap();
        let start = f32v(&m.angle.levels[0].out.weight);
        let mut t = ObbTrainer::new(m, cfg, &data).unwrap();
        let mut losses = Vec::new();
        t.fit(&data, None, |r| losses.push(r.loss.total())).unwrap();
        assert_ne!(f32v(&t.model().angle.levels[0].out.weight), start, "the weights did not change");
        assert_eq!(t.validate(&data).unwrap().images, 2);
        assert_eq!(t.into_model().unwrap().device(), device);
        losses
    };
    let (want, got) = (run(Device::Cpu), run(gpu));
    assert!(want.iter().zip(&got).all(|(w, g)| (w - g).abs() < 0.05 * w), "{got:?} {want:?}");
}

#[test]
fn a_refused_batch_leaves_the_norms_as_they_were() {
    let data = loader(2);
    let good = data.epoch(0).next().unwrap().unwrap();
    for device in [Some(Device::Cpu), test_gpu()].into_iter().flatten() {
        for (value, ema) in [(f32::NAN, false), (1e25, false), (1e25, true)] {
            let cfg =
                ObbTrainConfig { fit: FitConfig { ema, ..fit_config(2) }, loss: ObbLossConfig::default() };
            let mut m = FoloObbModel::new(&config(false)).unwrap();
            m.to_device(device).unwrap();
            let mut t = ObbTrainer::new(m, cfg, &data).unwrap();
            t.train_step(&good).unwrap();
            let before = statistics(t.model());
            // Dividing by the infinite deviation of 1e25 gives zeros, so the loss does not show it.
            let mut bad = good.clone();
            bad.images[100] = value;
            let refused = t.train_step(&bad).is_err();
            assert!(statistics(t.model()) == before, "{device:?}, {value}, average {ema}");
            assert!(refused);
            t.train_step(&good).unwrap();
            assert!(statistics(&t.into_model().unwrap()).iter().all(|v| v.is_finite()));
        }
    }
}

#[test]
fn a_malformed_batch_takes_the_batches_before_it_along() {
    // Two batches per update.
    let data = ObbLoader::new(loader(2).source().clone(), ObbLoaderConfig::val(1, 64)).unwrap();
    let good = data.epoch(0).next().unwrap().unwrap();
    let mut bad = good.clone();
    bad.images.pop();
    let fit = FitConfig { warmup_epochs: 0.0, ema: false, ..fit_config(2) };
    let cfg = ObbTrainConfig { fit, loss: ObbLossConfig::default() };
    let mut t = ObbTrainer::new(FoloObbModel::new(&config(false)).unwrap(), cfg, &data).unwrap();
    let state = |t: &ObbTrainer| (f32v(&t.model().angle.levels[0].out.weight), statistics(t.model()));
    let start = state(&t);
    t.train_step(&good).unwrap();
    assert!(t.train_step(&bad).is_err());
    assert!(state(&t) == start, "back to the last update");
    t.train_step(&good).unwrap();
    assert!(state(&t).0 == start.0, "an update with one batch");
    t.train_step(&good).unwrap();
    assert!(state(&t).0 != start.0, "no update with two batches");
}
