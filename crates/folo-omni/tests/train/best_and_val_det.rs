//! Regression tests for:
//! 1. `OmniTrainer::into_best_model()` returning best-epoch weights (instead of the degraded final
//!    epoch) for both `run_dir = Some(...)` (disk-backed `best.folo`), `run_dir = None`
//!    (CPU-resident snapshot), across `resume` / `resume_vision` when a pre-resume epoch remains
//!    best, and fallback behavior after `run_steps()` without `train_epoch()`.
//! 2. `Joint`-mode `run_validation()` populating deterministic finite `val_det_loss` (and
//!    `best_val_det_loss`, preserved across resume) when `val_ds` carries box annotations, and
//!    returning `None` cleanly when val boxes are absent or contain zero GT boxes.

use std::sync::Arc;

use folo_api::OmniTrainMode;
use folo_core::Device;
use folo_core::rng::Rng;
use folo_data::synthetic::{SyntheticConfig, write_yolo};
use folo_data::world::{
    WorldBoxSidecar, WorldDataset, WorldSynthConfig, open_world, save_world_boxes, world_boxes_path,
    write_world_synth,
};
use folo_data::{ImageFormat, Split, open};
use folo_nn::Module;
use folo_omni::{
    FoloOmniModel, OmniModelConfig, OmniObjectiveConfig, OmniScale, OmniTrainConfig, OmniTrainer,
    load_omni_weights,
};
use folo_test_support::TestDir;
use folo_world::WorldActionConfig;

use crate::tiny_arena_model_cfg;

fn assert_models_bit_identical(a: &FoloOmniModel, b: &FoloOmniModel, label: &str) {
    let ta = a.named_tensors();
    let tb = b.named_tensors();
    assert_eq!(ta.len(), tb.len(), "{label}: tensor count mismatch");
    for (na, nb) in ta.iter().zip(&tb) {
        assert_eq!(na.name, nb.name, "{label}: tensor name mismatch");
        let va = na.tensor.to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
        let vb = nb.tensor.to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
        assert_eq!(va.len(), vb.len(), "{label}/{}: length mismatch", na.name);
        for (i, (&x, &y)) in va.iter().zip(&vb).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "{label}/{}[{i}]: {x} != {y}", na.name);
        }
    }
}

fn models_differ(a: &FoloOmniModel, b: &FoloOmniModel) -> bool {
    a.named_tensors().iter().zip(b.named_tensors()).any(|(na, nb)| {
        let va = na.tensor.to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
        let vb = nb.tensor.to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
        va.iter().zip(&vb).any(|(x, y)| x.to_bits() != y.to_bits())
    })
}

fn make_tiny_vision_ds(
    dir: &TestDir,
    seed: u64,
) -> (Arc<dyn folo_data::Dataset>, Arc<dyn folo_data::Dataset>, OmniModelConfig) {
    let synth_cfg = SyntheticConfig { images: 6, imgsz: 32, seed, ..Default::default() };
    write_yolo(&synth_cfg, dir.path(), ImageFormat::Png).unwrap();
    let loaded = open(dir.path()).unwrap();
    let train_ds: Arc<dyn folo_data::Dataset> = Arc::new(loaded.split(Split::Train).clone());
    let val_ds: Arc<dyn folo_data::Dataset> = Arc::new(loaded.split(Split::Val).clone());
    let mcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        loaded.classes.len(),
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_class_names(loaded.classes.clone());
    (train_ds, val_ds, mcfg)
}

/// Aggressive-LR `VisionOnly` config where epoch 1 records a finite `val_det_loss` best (`is_best = true`)
/// and subsequent epochs overshoot so `val_det_loss` degrades (`is_best = false`).
fn degrading_vision_cfg(epochs: u32, use_ema: bool) -> OmniTrainConfig {
    OmniTrainConfig {
        mode: OmniTrainMode::VisionOnly,
        epochs,
        batch_size: 4,
        lr0: 0.25,
        weight_decay: 0.0,
        warmup_epochs: 0.0,
        lr_min_ratio: 1.0,
        grad_clip: 5.0,
        use_ema,
        val_every: 1,
        seed: 505,
        device: Device::Cpu,
        ..OmniTrainConfig::default()
    }
}

fn assert_into_best_returns_peak_epoch(with_run_dir: bool, use_ema: bool) {
    let ds_dir = TestDir::new("omni-best-peak-ds");
    let run_dir = with_run_dir.then(|| TestDir::new("omni-best-peak-run"));
    let (train_ds, val_ds, mcfg) = make_tiny_vision_ds(&ds_dir, 501);
    let model = FoloOmniModel::new(mcfg, &mut Rng::seed(502)).unwrap();
    let cfg = degrading_vision_cfg(3, use_ema);

    let mut trainer = OmniTrainer::new_vision(
        model,
        train_ds,
        Some(val_ds),
        cfg,
        run_dir.as_ref().map(|d| d.path().to_path_buf()),
    )
    .unwrap();

    // Epoch 1 establishes an initial best, Epoch 2 improves to the peak, and Epoch 3 degrades.
    let rep1 = trainer.train_epoch(0, None).unwrap().expect("epoch 1");
    assert!(rep1.is_best, "epoch 1 must be best");
    assert!(rep1.val_det_loss.is_some_and(f32::is_finite));
    let mut peak_expected = trainer.ema_model().unwrap_or(trainer.model()).clone_weights().unwrap();
    let mut peak_epoch = 1u32;

    let rep2 = trainer.train_epoch(1, None).unwrap().expect("epoch 2");
    if rep2.is_best {
        peak_expected = trainer.ema_model().unwrap_or(trainer.model()).clone_weights().unwrap();
        peak_epoch = 2;
    }
    let rep3 = trainer.train_epoch(2, None).unwrap().expect("epoch 3");
    assert!(
        !rep3.is_best,
        "expected epoch 3 to degrade past peak epoch {peak_epoch} (val_det: ep1={:?}, ep2={:?}, ep3={:?})",
        rep1.val_det_loss, rep2.val_det_loss, rep3.val_det_loss
    );

    let final_eval = trainer.ema_model().unwrap_or(trainer.model()).clone_weights().unwrap();
    assert!(
        models_differ(&peak_expected, &final_eval),
        "final epoch weights must differ from peak epoch {peak_epoch} so the regression test is non-trivial"
    );

    let best = trainer.into_best_model().unwrap();
    assert!(!best.is_training(), "into_best_model must return an eval-mode model");
    assert_eq!(best.device(), Device::Cpu);
    assert_models_bit_identical(
        &best,
        &peak_expected,
        &format!("into_best_model(run_dir={with_run_dir}, use_ema={use_ema}, peak_epoch={peak_epoch})"),
    );
    assert!(models_differ(&best, &final_eval), "into_best_model must NOT return degraded final weights");
}

#[test]
fn into_best_model_returns_peak_epoch_with_run_dir() {
    assert_into_best_returns_peak_epoch(true, true);
    assert_into_best_returns_peak_epoch(true, false);
}

#[test]
fn into_best_model_returns_peak_epoch_without_run_dir() {
    assert_into_best_returns_peak_epoch(false, true);
    assert_into_best_returns_peak_epoch(false, false);
}

#[test]
fn into_best_model_after_resume_preserves_pre_resume_best_epoch() {
    let ds_dir = TestDir::new("omni-best-resume-ds");
    let run_dir = TestDir::new("omni-best-resume-run");
    let (train_ds, val_ds, mcfg) = make_tiny_vision_ds(&ds_dir, 601);
    let model = FoloOmniModel::new(mcfg, &mut Rng::seed(602)).unwrap();
    let cfg = degrading_vision_cfg(3, true);

    // Phase 1: run epochs 1 & 2 into `run_dir` so epoch 2 is the peak (`best.epoch == 2`),
    // then save `last.folo` at epoch 2 AND also test resuming after a degraded epoch 3.
    let mut trainer1 = OmniTrainer::new_vision(
        model,
        train_ds.clone(),
        Some(val_ds.clone()),
        cfg.clone(),
        Some(run_dir.path().to_path_buf()),
    )
    .unwrap();
    let rep1 = trainer1.train_epoch(0, None).unwrap().expect("epoch 1");
    assert!(rep1.is_best);
    let mut peak_expected = trainer1.ema_model().unwrap().clone_weights().unwrap();
    let mut peak_epoch = 1u32;

    let rep2 = trainer1.train_epoch(1, None).unwrap().expect("epoch 2");
    if rep2.is_best {
        peak_expected = trainer1.ema_model().unwrap().clone_weights().unwrap();
        peak_epoch = 2;
    }
    drop(trainer1);

    let ckpt_path = run_dir.path().join("weights").join("last.folo");
    let best_path = run_dir.path().join("weights").join("best.folo");
    let (disk_best_before, _) = load_omni_weights(&best_path).unwrap();
    assert_models_bit_identical(&disk_best_before, &peak_expected, "best.folo before resume");

    // Resume A: same `run_dir` — epoch 3 runs validation and degrades (`is_best == false`);
    // `best.folo` stays untouched and `into_best_model` returns the pre-resume peak.
    let mut resumed_same = OmniTrainer::resume_vision(
        &ckpt_path,
        train_ds.clone(),
        Some(val_ds.clone()),
        Some(run_dir.path().to_path_buf()),
    )
    .unwrap();
    let sum_same = resumed_same.run(None, None).unwrap();
    assert_eq!(sum_same.best_epoch, Some(peak_epoch));
    assert!(!sum_same.epoch_reports[0].is_best, "resumed epoch 3 must degrade past pre-resume peak");
    let best_same = resumed_same.into_best_model().unwrap();
    assert!(!best_same.is_training());
    assert_models_bit_identical(&best_same, &peak_expected, "resume same run_dir into_best_model");
    let (disk_best_after, _) = load_omni_weights(&best_path).unwrap();
    assert_models_bit_identical(&disk_best_after, &peak_expected, "best.folo after worse resumed epoch");

    // Now `run_dir/weights/last.folo` is at epoch 3 (degraded) while `best.folo` is still `peak_epoch` (< 3)!
    // Resume B: `run_dir = None` from the epoch-3 checkpoint where `best.epoch < start_epoch` —
    // even after the source directory is removed, CPU-snapshotted pre-resume best weights survive
    // epoch 4 (`val_every = 0`) and `into_best_model` returns the pre-resume peak.
    let mut extend_cfg = cfg;
    extend_cfg.epochs = 4;
    extend_cfg.val_every = 0;
    let mut resumed_mem = {
        let ephem_dir = TestDir::new("omni-best-resume-ephem");
        let wdir = ephem_dir.path().join("weights");
        std::fs::create_dir_all(&wdir).unwrap();
        std::fs::copy(&ckpt_path, wdir.join("last.folo")).unwrap();
        std::fs::copy(&best_path, wdir.join("best.folo")).unwrap();
        OmniTrainer::resume_vision_with_config(
            wdir.join("last.folo"),
            extend_cfg.clone(),
            train_ds.clone(),
            Some(val_ds.clone()),
            None,
        )
        .unwrap()
    };
    let sum_mem = resumed_mem.run(None, None).unwrap();
    assert_eq!(sum_mem.best_epoch, Some(peak_epoch));
    assert!(!sum_mem.epoch_reports[0].is_best);
    let best_mem = resumed_mem.into_best_model().unwrap();
    assert!(!best_mem.is_training());
    assert_models_bit_identical(&best_mem, &peak_expected, "resume run_dir=None into_best_model");

    // Resume C: fresh output `run_dir` from the epoch-3 checkpoint — `best.folo` is carried over
    // into the new directory and `into_best_model` returns the pre-resume peak.
    let new_run_dir = TestDir::new("omni-best-resume-new-dir");
    let mut resumed_new = OmniTrainer::resume_vision_with_config(
        &ckpt_path,
        extend_cfg,
        train_ds,
        Some(val_ds),
        Some(new_run_dir.path().to_path_buf()),
    )
    .unwrap();
    let sum_new = resumed_new.run(None, None).unwrap();
    assert_eq!(sum_new.best_epoch, Some(peak_epoch));
    assert!(!sum_new.epoch_reports[0].is_best);
    let carried_best = new_run_dir.path().join("weights").join("best.folo");
    assert!(carried_best.is_file(), "resume into new run_dir must carry over best.folo");
    let best_new = resumed_new.into_best_model().unwrap();
    assert!(!best_new.is_training());
    assert_models_bit_identical(&best_new, &peak_expected, "resume new run_dir into_best_model");
}

#[test]
fn into_best_model_fallback_after_run_steps_without_train_epoch() {
    let ds_dir = TestDir::new("omni-best-steps-ds");
    let (train_ds, _, mcfg) = make_tiny_vision_ds(&ds_dir, 650);
    let model = FoloOmniModel::new(mcfg, &mut Rng::seed(651)).unwrap();
    let cfg = OmniTrainConfig {
        mode: OmniTrainMode::VisionOnly,
        epochs: 2,
        batch_size: 2,
        lr0: 1e-3,
        use_ema: true,
        val_every: 0,
        seed: 652,
        device: Device::Cpu,
        ..OmniTrainConfig::default()
    };

    let mut trainer = OmniTrainer::new_vision(model, train_ds, None, cfg, None).unwrap();
    let outcome = trainer.run_steps(1, None, None).unwrap();
    assert_eq!(outcome.steps_taken, 1);
    let ema_expected = trainer.ema_model().unwrap().clone_weights().unwrap();

    let best = trainer.into_best_model().unwrap();
    assert!(!best.is_training());
    assert_models_bit_identical(&best, &ema_expected, "run_steps fallback into_best_model");
}

fn make_joint_train_val_ds(dir: &TestDir, seed: u64) -> (Arc<dyn WorldDataset>, Arc<dyn WorldDataset>) {
    let synth_cfg = WorldSynthConfig {
        environment: "arena".into(),
        episodes: 4,
        val_fraction: 0.5,
        resolution: [32, 32],
        max_steps: 10,
        seed,
        include_boxes: true,
        ..WorldSynthConfig::default()
    };
    write_world_synth(&synth_cfg, dir.path()).expect("write synthetic arena train+val dataset");
    let loaded = open_world(dir.path()).expect("open synthetic arena train+val dataset");
    assert!(!loaded.train.is_empty() && !loaded.val.is_empty());
    (Arc::new(loaded.train), Arc::new(loaded.val))
}

fn joint_val_cfg(epochs: u32) -> OmniTrainConfig {
    OmniTrainConfig {
        mode: OmniTrainMode::Joint,
        epochs,
        batch_size: 4,
        lr0: 1e-3,
        weight_decay: 0.0,
        warmup_epochs: 0.0,
        use_ema: true,
        self_forcing_prob: 0.0,
        terminal_oversample: 1,
        val_every: 1,
        val_episodes: 2,
        val_horizon: 2,
        seed: 711,
        device: Device::Cpu,
        objective: OmniObjectiveConfig {
            t_zero_prob: 0.5,
            context_noise_prob: 0.0,
            cfg_drop_prob: 0.0,
            temporal_corrupt_prob: 0.0,
            ..OmniObjectiveConfig::default()
        },
        ..OmniTrainConfig::default()
    }
}

#[test]
fn joint_validation_populates_deterministic_val_det_loss_and_preserves_across_resume() {
    let ds_dir = TestDir::new("omni-joint-val-det-ds");
    let run_dir = TestDir::new("omni-joint-val-det-run");
    let (train_ds, val_ds) = make_joint_train_val_ds(&ds_dir, 701);
    let mcfg = tiny_arena_model_cfg(2, 0);

    // Run 1: epoch 1 with val boxes present populates both val_psnr_1step and val_det_loss.
    let model1 = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(702)).unwrap();
    let mut trainer1 = OmniTrainer::new_world(
        model1,
        train_ds.clone(),
        Some(val_ds.clone()),
        joint_val_cfg(2),
        Some(run_dir.path().to_path_buf()),
    )
    .unwrap();
    let rep1 = trainer1.train_epoch(0, None).unwrap().expect("epoch 1");
    let psnr1 = rep1.val_psnr_1step.expect("Joint validation must populate val_psnr_1step");
    let det1 = rep1.val_det_loss.expect("Joint validation with val boxes must populate val_det_loss");
    assert!(psnr1.is_finite(), "val_psnr_1step must be finite, got {psnr1}");
    assert!(det1.is_finite() && det1 > 0.0, "val_det_loss must be finite and > 0, got {det1}");
    drop(trainer1);

    // Determinism check: identical fresh run produces bit-identical val_det_loss.
    let model_det = FoloOmniModel::new(mcfg, &mut Rng::seed(702)).unwrap();
    let mut trainer_det =
        OmniTrainer::new_world(model_det, train_ds.clone(), Some(val_ds.clone()), joint_val_cfg(2), None)
            .unwrap();
    let rep_det = trainer_det.train_epoch(0, None).unwrap().expect("epoch 1 determinism");
    assert_eq!(
        rep_det.val_det_loss.map(f32::to_bits),
        Some(det1.to_bits()),
        "Joint val_det_loss must be deterministic across identical runs"
    );

    // Resume with val disabled for epoch 2 so restored best_val_psnr & best_val_det_loss are checked directly.
    let mut resume_cfg = joint_val_cfg(2);
    resume_cfg.val_every = 0;
    let ckpt_path = run_dir.path().join("weights").join("last.folo");
    let mut resumed = OmniTrainer::resume_with_config(
        &ckpt_path,
        resume_cfg,
        train_ds,
        Some(val_ds),
        Some(run_dir.path().to_path_buf()),
    )
    .unwrap();
    let sum = resumed.run(None, None).unwrap();
    assert_eq!(sum.best_epoch, Some(1));
    assert_eq!(sum.best_val_psnr.map(f32::to_bits), Some(psnr1.to_bits()));
    assert_eq!(
        sum.best_val_det_loss.map(f32::to_bits),
        Some(det1.to_bits()),
        "resume_with_config must preserve Joint best_val_det_loss from checkpoint"
    );
}

#[test]
fn joint_validation_returns_none_val_det_loss_when_val_boxes_absent_or_empty() {
    // Case A: val_boxes.json is completely absent while train_boxes.json is present.
    let ds_absent = TestDir::new("omni-joint-val-nobox-ds");
    let synth_cfg = WorldSynthConfig {
        environment: "arena".into(),
        episodes: 4,
        val_fraction: 0.5,
        resolution: [32, 32],
        max_steps: 6,
        seed: 721,
        include_boxes: true,
        ..WorldSynthConfig::default()
    };
    write_world_synth(&synth_cfg, ds_absent.path()).unwrap();
    let val_boxes_file = world_boxes_path(ds_absent.path(), "val").unwrap();
    std::fs::remove_file(&val_boxes_file).unwrap();
    let loaded = open_world(ds_absent.path()).unwrap();
    assert!(loaded.val.load_boxes().unwrap().is_none());

    let mcfg = tiny_arena_model_cfg(2, 0);
    let model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(722)).unwrap();
    let mut trainer = OmniTrainer::new_world(
        model,
        Arc::new(loaded.train),
        Some(Arc::new(loaded.val)),
        joint_val_cfg(1),
        None,
    )
    .unwrap();
    let sum = trainer.run(None, None).unwrap();
    assert!(sum.epoch_reports[0].val_psnr_1step.is_some_and(f32::is_finite));
    assert_eq!(
        sum.epoch_reports[0].val_det_loss, None,
        "val_det_loss must be None when val_boxes.json is absent"
    );
    assert_eq!(sum.best_val_det_loss, None);

    // Case B: val_boxes.json exists with matching classes, but every val frame has zero GT boxes.
    let ds_empty = TestDir::new("omni-joint-val-emptybox-ds");
    write_world_synth(&synth_cfg, ds_empty.path()).unwrap();
    let loaded_empty = open_world(ds_empty.path()).unwrap();
    let mut sidecar: WorldBoxSidecar = loaded_empty.val.load_boxes().unwrap().expect("val boxes");
    for frames in sidecar.episodes.values_mut() {
        for frame_boxes in frames.iter_mut() {
            frame_boxes.clear();
        }
    }
    save_world_boxes(ds_empty.path(), "val", &sidecar).unwrap();
    let loaded_empty = open_world(ds_empty.path()).unwrap();

    let model2 = FoloOmniModel::new(mcfg, &mut Rng::seed(722)).unwrap();
    let mut trainer2 = OmniTrainer::new_world(
        model2,
        Arc::new(loaded_empty.train),
        Some(Arc::new(loaded_empty.val)),
        joint_val_cfg(1),
        None,
    )
    .unwrap();
    let sum2 = trainer2.run(None, None).unwrap();
    assert!(sum2.epoch_reports[0].val_psnr_1step.is_some_and(f32::is_finite));
    assert_eq!(
        sum2.epoch_reports[0].val_det_loss, None,
        "val_det_loss must be None when val box sidecar contains zero GT boxes"
    );
    assert_eq!(sum2.best_val_det_loss, None);
}
