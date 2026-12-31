//! Training: a small model learns synthetic shapes.

use folo_core::rng::Rng;
use folo_core::{Device, Tensor};
use folo_data::Split;
use folo_data::dataset::classify::{
    ClassifyLoader, ClassifyLoaderConfig, SyntheticClassify, SyntheticClassifyConfig,
};
use folo_nn::Module;
use folo_nn::optim::OptimKind;
use std::sync::Arc;

use crate::classify::*;
use crate::model::ModelConfig;
use crate::task_head::tests::statistics;
use crate::test_util::{f32v, test_gpu};

fn loader(classes: &[&str]) -> ClassifyLoader {
    let cfg = SyntheticClassifyConfig {
        train_per_class: 3,
        val_per_class: 0,
        classes: classes.iter().map(|c| c.to_string()).collect(),
        imgsz: 64,
        seed: 5,
        ..SyntheticClassifyConfig::default()
    };
    let data = SyntheticClassify::new(cfg, Split::Train).unwrap();
    let cfg = ClassifyLoaderConfig { shuffle: true, ..ClassifyLoaderConfig::val(6, 64) };
    ClassifyLoader::new(Arc::new(data), cfg).unwrap()
}

fn model() -> FoloClassifier {
    let mut c = ModelConfig::new("n", 2).unwrap();
    // Statistics that follow a run of a few dozen steps.
    c.bn_momentum = 0.3;
    FoloClassifier::with_rng(&c, ClassifyHeadConfig { embed: 64, dropout: 0.0 }, &mut Rng::seed(0)).unwrap()
}

fn config(epochs: u32) -> ClassifyTrainConfig {
    let fit = FitConfig {
        epochs,
        optimizer: OptimKind::AdamW,
        lr0: 0.004,
        lrf: 0.1,
        weight_decay: 0.0,
        nominal_batch: 6,
        ..FitConfig::default()
    };
    ClassifyTrainConfig { fit, label_smoothing: 0.0 }
}

#[test]
fn a_small_model_overfits_shapes() {
    let data = loader(&["circle", "triangle"]);
    let mut trainer = ClassifyTrainer::new(model(), config(20), &data).unwrap();
    let mut losses = Vec::new();
    trainer.fit(&data, None, |r| losses.push(r.loss)).unwrap();
    let (first, last) = (losses[0], losses[losses.len() - 1]);
    assert!(last < 0.1 * first, "{losses:?}");
    assert_eq!(trainer.validate(&data).unwrap().top1_acc, 1.0);
    let model = trainer.into_model().unwrap();
    assert_eq!(model.imgsz(), 64);
    for i in 0..data.source().len() {
        let r = model.predict(&data.source().image(i).unwrap()).unwrap();
        assert_eq!(r.top1, data.source().label(i));
    }
}

#[test]
fn trainer_averages_repeats_and_checks_its_input() {
    let data = loader(&["circle", "triangle"]);
    let mut cfg = config(2);
    (cfg.fit.ema, cfg.fit.optimizer, cfg.fit.lr0, cfg.label_smoothing) = (true, OptimKind::MuSgd, 0.01, 0.1);
    let run = || {
        let mut m = model();
        m.set_dropout(0.2).unwrap();
        let mut t = ClassifyTrainer::new(m, cfg, &data).unwrap();
        let mut reports = Vec::new();
        t.fit(&data, Some(&data), |r| reports.push(r.clone())).unwrap();
        reports
    };
    let reports = run();
    assert_eq!(reports.iter().map(|r| r.epoch).collect::<Vec<_>>(), [0, 1]);
    assert!(reports.iter().all(|r| r.loss > 0.0 && r.val.as_ref().unwrap().images == 6));
    assert_eq!(run(), reports);

    let mut fused = model();
    fused.fuse().unwrap();
    assert!(ClassifyTrainer::new(fused, cfg, &data).is_err());
    assert!(ClassifyTrainer::new(model(), cfg, &loader(&["circle", "ring", "square"])).is_err());
    for bad in [
        ClassifyTrainConfig { label_smoothing: 1.0, ..cfg },
        ClassifyTrainConfig { fit: FitConfig { epochs: 0, ..cfg.fit }, ..cfg },
    ] {
        assert!(ClassifyTrainer::new(model(), bad, &data).is_err());
    }
    assert!(evaluate_classifier(&model(), &data).is_err(), "still in training mode");
}

#[test]
fn a_loop_of_steps_trains_like_train_epoch() {
    let source = loader(&["circle", "triangle"]).source().clone();
    // Updates of two batches, so the third of an epoch waits for its end.
    let data = ClassifyLoader::new(source, ClassifyLoaderConfig::val(2, 64)).unwrap();
    let mut cfg = config(2);
    (cfg.fit.ema, cfg.fit.nominal_batch) = (true, 4);
    let trainer = || ClassifyTrainer::new(model(), cfg, &data).unwrap();
    let (mut whole, mut steps) = (trainer(), trainer());
    for epoch in 0..2 {
        whole.train_epoch(&data).unwrap();
        for batch in data.epoch(epoch) {
            steps.train_step(&batch.unwrap()).unwrap();
        }
        steps.end_epoch().unwrap();
    }
    let weights = |m: &FoloClassifier| f32v(&m.head.linear.weight);
    let averaged = steps
        .with_averaged(|m| {
            assert!(!m.is_training());
            Ok(weights(m))
        })
        .unwrap();
    assert!(steps.model().is_training());
    assert_ne!(averaged, weights(steps.model()));
    for trainer in [whole, steps] {
        assert_eq!(weights(&trainer.into_model().unwrap()), averaged);
    }
}

#[test]
fn gpu_training_follows_the_cpu() {
    let Some(gpu) = test_gpu() else { return };
    let data = loader(&["circle", "triangle"]);
    let mut cfg = config(2);
    (cfg.fit.ema, cfg.fit.optimizer, cfg.fit.lr0) = (true, OptimKind::MuSgd, 0.01);
    let run = |device| {
        let mut m = model();
        m.to_device(device).unwrap();
        let start = f32v(&m.head.linear.weight);
        let mut t = ClassifyTrainer::new(m, cfg, &data).unwrap();
        let mut losses = Vec::new();
        t.fit(&data, None, |r| losses.push(r.loss)).unwrap();
        assert_ne!(f32v(&t.model().head.linear.weight), start, "the weights did not change");
        assert_eq!(t.validate(&data).unwrap().images, 6);
        assert_eq!(t.into_model().unwrap().device(), device);
        losses
    };
    let (want, got) = (run(Device::Cpu), run(gpu));
    assert!(want.iter().zip(&got).all(|(w, g)| (w - g).abs() < 0.05 * w), "{got:?} {want:?}");
}

#[test]
fn an_update_is_the_mean_gradient_of_its_images_in_any_batches() {
    let source = loader(&["circle", "triangle"]).source().clone();
    let bias_after_an_epoch = |batch: usize| {
        let data = ClassifyLoader::new(source.clone(), ClassifyLoaderConfig::val(batch, 64)).unwrap();
        let mut cfg = config(1);
        (cfg.fit.optimizer, cfg.fit.lr0, cfg.fit.momentum) = (OptimKind::Sgd, 0.1, 0.0);
        (cfg.fit.warmup_epochs, cfg.fit.clip_grad_norm) = (0.0, 0.0);
        // Without weights the scores are the bias, whatever BatchNorm makes of the batches.
        let m = model();
        let (weight, bias) = (&m.head.linear.weight, m.head.linear.bias.as_ref().unwrap());
        folo_core::with_no_grad(|| {
            weight.copy_from(&Tensor::zeros(weight.dims())).unwrap();
            bias.copy_from(&Tensor::from_vec(vec![1.0, -1.0], [2]).unwrap()).unwrap();
        });
        let mut t = ClassifyTrainer::new(m, cfg, &data).unwrap();
        // A batch that is refused, here for want of gradients, does not count.
        let first = data.epoch(0).next().unwrap().unwrap();
        assert!(folo_core::with_no_grad(|| t.train_step(&first)).is_err());
        t.train_epoch(&data).unwrap();
        f32v(t.model().head.linear.bias.as_ref().unwrap())
    };
    // One update of three images of each class: the gradient is softmax(1, -1) less (1/2, 1/2).
    let step = 0.1 * (1.0 / (1.0 + (-2.0f32).exp()) - 0.5);
    for batch in [6, 4, 3, 2, 1] {
        let bias = bias_after_an_epoch(batch);
        let off = (bias[0] - (1.0 - step)).abs().max((bias[1] - (step - 1.0)).abs());
        assert!(off < 1e-6, "batches of {batch}: {bias:?}, step {step}");
    }
}

#[test]
fn a_refused_batch_leaves_the_norms_as_they_were() {
    let data = loader(&["circle", "triangle"]);
    let good = data.epoch(0).next().unwrap().unwrap();
    for device in [Some(Device::Cpu), test_gpu()].into_iter().flatten() {
        for (value, ema) in [(f32::NAN, false), (1e25, false), (1e25, true)] {
            let mut cfg = config(2);
            cfg.fit.ema = ema;
            let mut m = model();
            m.to_device(device).unwrap();
            let mut t = ClassifyTrainer::new(m, cfg, &data).unwrap();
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
    let source = loader(&["circle", "triangle"]).source().clone();
    let data = ClassifyLoader::new(source, ClassifyLoaderConfig::val(3, 64)).unwrap();
    let good = data.epoch(0).next().unwrap().unwrap();
    let mut bad = good.clone();
    bad.images.pop();
    let mut cfg = config(2);
    (cfg.fit.warmup_epochs, cfg.fit.ema) = (0.0, false);
    let trainer = || ClassifyTrainer::new(model(), cfg, &data).unwrap();
    let state = |t: &ClassifyTrainer| (f32v(&t.model().head.linear.weight), statistics(t.model()));
    let (mut clean, mut t) = (trainer(), trainer());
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
