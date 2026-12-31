//! Training: a small model learns two images by heart.

use folo_data::Split;
use folo_data::dataset::obb::{OBB_SHAPES, ObbLoader, ObbLoaderConfig, SyntheticObb, SyntheticObbConfig};
use folo_nn::optim::OptimKind;
use std::sync::Arc;

use crate::model::ModelConfig;
use crate::obb::*;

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
        ema: false,
        ..FitConfig::default()
    }
}

#[test]
fn a_small_model_overfits_rotated_shapes() {
    let data = loader(2);
    let cfg = ObbTrainConfig { fit: fit_config(30), loss: ObbLossConfig::default() };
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
    let training = model(false);
    assert!(evaluate_obb(&training, &data, &ObbNmsConfig::eval()).is_err());
}
