//! Bit-exact CPU checkpoint resume (`AdamW` & `MuSgd`, `bptt_steps = 2`, `memory_channels = 8`,
//! Self-Forcing, Diffusion Forcing) and GPU F16 AMP `GradScaler` smoke test.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use folo_api::OmniTrainMode;
use folo_core::Device;
use folo_core::rng::Rng;
use folo_data::synthetic::{SyntheticConfig, write_yolo};
use folo_data::{ImageFormat, Split, open};
use folo_nn::Module;
use folo_omni::{
    FoloOmniModel, OmniModelConfig, OmniObjectiveConfig, OmniScale, OmniTrainConfig, OmniTrainer,
};
use folo_test_support::TestDir;
use folo_world::{WorldActionConfig, WorldOptimizerChoice};

use crate::{make_arena_world_ds, tiny_arena_model_cfg};

fn assert_models_bit_identical(a: &FoloOmniModel, b: &FoloOmniModel, label: &str) {
    let ta = a.named_tensors();
    let tb = b.named_tensors();
    assert_eq!(ta.len(), tb.len(), "{label}: tensor count mismatch");
    for (na, nb) in ta.iter().zip(&tb) {
        assert_eq!(na.name, nb.name, "{label}: tensor name mismatch");
        let va = na.tensor.to_vec::<f32>().unwrap();
        let vb = nb.tensor.to_vec::<f32>().unwrap();
        assert_eq!(va.len(), vb.len(), "{label}/{}: length mismatch", na.name);
        for (i, (&x, &y)) in va.iter().zip(&vb).enumerate() {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "{label}/{}[{i}]: {x} != {y} (not bit-identical after resume)",
                na.name
            );
        }
    }
}

fn verify_bit_exact_resume(optimizer: WorldOptimizerChoice) {
    let ds_dir = TestDir::new("omni-resume-ds");
    let run_a_dir = TestDir::new("omni-resume-a");
    let run_b_dir = TestDir::new("omni-resume-b");
    let train_ds = make_arena_world_ds(&ds_dir, 2, 5, true, 55);

    let mcfg = tiny_arena_model_cfg(2, 8);
    let make_cfg = |epochs: u32| OmniTrainConfig {
        mode: OmniTrainMode::Joint,
        epochs,
        batch_size: 4,
        optimizer,
        lr0: 1e-3,
        weight_decay: 1e-2,
        warmup_epochs: 1.0,
        lr_min_ratio: 0.1,
        grad_clip: 1.0,
        use_ema: true,
        amp: false,
        bptt_steps: 2,
        self_forcing_prob: 0.5,
        self_forcing_steps: 1,
        self_forcing_ramp_epochs: 1,
        context_noise_std: 0.05,
        terminal_oversample: 1,
        val_every: 0,
        seed: 77,
        device: Device::Cpu,
        objective: OmniObjectiveConfig {
            t_zero_prob: 0.5,
            context_noise_prob: 0.25,
            cfg_drop_prob: 0.1,
            shortcut_consistency_weight: 0.0,
            temporal_corrupt_prob: 0.4,
            ..OmniObjectiveConfig::default()
        },
        ..OmniTrainConfig::default()
    };

    // Run A: 4 uninterrupted epochs.
    let model_a = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(999)).unwrap();
    let mut trainer_a = OmniTrainer::new_world(
        model_a,
        train_ds.clone(),
        None,
        make_cfg(4),
        Some(run_a_dir.path().to_path_buf()),
    )
    .unwrap();
    let sum_a = trainer_a.run(None, None).unwrap();
    assert_eq!(sum_a.epochs_completed, 4);

    // Run B part 1: stop cleanly after epoch 2 (while keeping exact same 4-epoch LR schedule!).
    let model_b = FoloOmniModel::new(mcfg, &mut Rng::seed(999)).unwrap();
    let mut trainer_b1 = OmniTrainer::new_world(
        model_b,
        train_ds.clone(),
        None,
        make_cfg(4),
        Some(run_b_dir.path().to_path_buf()),
    )
    .unwrap();
    let stop_after_2 = Arc::new(AtomicBool::new(false));
    let stop_clone = stop_after_2.clone();
    let mut cb = move |rep: &folo_omni::OmniEpochReport| {
        if rep.epoch == 2 {
            stop_clone.store(true, Ordering::Release);
        }
    };
    let sum_b1 = trainer_b1.run(Some(stop_after_2), Some(&mut cb)).unwrap();
    assert!(sum_b1.stopped);
    assert_eq!(sum_b1.epochs_completed, 2);
    drop(trainer_b1);

    // Run B part 2: resume from weights/last.folo and finish epochs 3 & 4.
    let ckpt_path = run_b_dir.path().join("weights").join("last.folo");
    let mut trainer_b2 =
        OmniTrainer::resume(&ckpt_path, train_ds, None, Some(run_b_dir.path().to_path_buf())).unwrap();
    assert_eq!(trainer_b2.epochs_completed(), 2);
    let sum_b2 = trainer_b2.run(None, None).unwrap();
    assert!(!sum_b2.stopped);
    assert_eq!(sum_b2.epochs_completed, 4);
    assert_eq!(sum_b2.steps_completed, sum_a.steps_completed);

    // Verify bit-identical epoch 3 & 4 losses and bit-identical final live & EMA weights!
    for idx in 0..2 {
        let la = sum_a.epoch_reports[2 + idx].train_loss;
        let lb = sum_b2.epoch_reports[idx].train_loss;
        assert_eq!(
            la.total.to_bits(),
            lb.total.to_bits(),
            "{optimizer:?} epoch {} total loss mismatch: {la:?} vs {lb:?}",
            3 + idx
        );
        assert_eq!(la.flow.to_bits(), lb.flow.to_bits());
        assert_eq!(la.det.to_bits(), lb.det.to_bits());
        assert_eq!(la.future_det.to_bits(), lb.future_det.to_bits());
        assert_eq!(la.temporal_det.to_bits(), lb.temporal_det.to_bits());
    }
    assert_models_bit_identical(trainer_a.model(), trainer_b2.model(), &format!("{optimizer:?} live"));
    assert_models_bit_identical(
        trainer_a.ema_model().unwrap(),
        trainer_b2.ema_model().unwrap(),
        &format!("{optimizer:?} ema"),
    );
}

#[test]
fn bit_exact_cpu_checkpoint_resume_adamw_bptt_memory_sf_df() {
    verify_bit_exact_resume(WorldOptimizerChoice::AdamW);
}

#[test]
fn bit_exact_cpu_checkpoint_resume_musgd_bptt_memory_sf_df() {
    verify_bit_exact_resume(WorldOptimizerChoice::MuSgd);
}

#[test]
fn vision_only_resume_with_config_preserves_best_val_det_loss() {
    let ds_dir = TestDir::new("omni-vis-resume-ds");
    let run_dir = TestDir::new("omni-vis-resume-run");
    let synth_cfg = SyntheticConfig { images: 6, imgsz: 32, seed: 81, ..Default::default() };
    write_yolo(&synth_cfg, ds_dir.path(), ImageFormat::Png).unwrap();
    let loaded = open(ds_dir.path()).unwrap();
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
    let model = FoloOmniModel::new(mcfg, &mut Rng::seed(82)).unwrap();

    let base_cfg = OmniTrainConfig {
        mode: OmniTrainMode::VisionOnly,
        epochs: 2,
        batch_size: 4,
        lr0: 2e-3,
        weight_decay: 0.0,
        warmup_epochs: 0.5,
        val_every: 1,
        seed: 83,
        device: Device::Cpu,
        ..OmniTrainConfig::default()
    };

    let mut trainer1 = OmniTrainer::new_vision(
        model,
        train_ds.clone(),
        Some(val_ds.clone()),
        base_cfg.clone(),
        Some(run_dir.path().to_path_buf()),
    )
    .unwrap();
    let stop_after_1 = Arc::new(AtomicBool::new(false));
    let stop_clone = stop_after_1.clone();
    let mut cb = move |rep: &folo_omni::OmniEpochReport| {
        if rep.epoch == 1 {
            stop_clone.store(true, Ordering::Release);
        }
    };
    let sum1 = trainer1.run(Some(stop_after_1), Some(&mut cb)).unwrap();
    assert!(sum1.stopped && sum1.epochs_completed == 1);
    let ep1_best_val = sum1.best_val_det_loss.expect("epoch 1 validation det loss");
    drop(trainer1);

    // Resume via resume_vision_with_config extending epochs to 3 and disabling further val so
    // the restored best_val_det_loss is checked directly!
    let mut resume_cfg = base_cfg;
    resume_cfg.epochs = 3;
    resume_cfg.val_every = 0;
    let ckpt_path = run_dir.path().join("weights").join("last.folo");
    let mut trainer2 = OmniTrainer::resume_vision_with_config(
        &ckpt_path,
        resume_cfg,
        train_ds,
        Some(val_ds),
        Some(run_dir.path().to_path_buf()),
    )
    .unwrap();
    assert_eq!(trainer2.epochs_completed(), 1);
    let sum2 = trainer2.run(None, None).unwrap();
    assert_eq!(sum2.epochs_completed, 3);
    assert_eq!(
        sum2.best_val_det_loss.map(f32::to_bits),
        Some(ep1_best_val.to_bits()),
        "resume_vision_with_config must repopulate best_val_det_loss from checkpoint"
    );
}

#[test]
fn gpu_f16_amp_omni_trainer_smoke_test() {
    let Ok(ctx) = folo_gpu::GpuContext::shared() else {
        eprintln!("skipping gpu_f16_amp_omni_trainer_smoke_test: no GPU context");
        return;
    };
    if ctx.summary().device_type == "Cpu" || !ctx.caps().shader_f16 {
        eprintln!(
            "skipping gpu_f16_amp_omni_trainer_smoke_test: device_type={}, shader_f16={}",
            ctx.summary().device_type,
            ctx.caps().shader_f16
        );
        return;
    }
    let Ok(gpu_dev) = folo_gpu::init() else {
        eprintln!("skipping gpu_f16_amp_omni_trainer_smoke_test: folo_gpu::init failed");
        return;
    };

    let ds_dir = TestDir::new("omni-gpu-amp-ds");
    let run_dir = TestDir::new("omni-gpu-amp-run");
    let train_ds = make_arena_world_ds(&ds_dir, 2, 5, true, 303);

    let mcfg = tiny_arena_model_cfg(2, 8).with_iou_head(true).with_predictive_fusion(true);
    let model = FoloOmniModel::new(mcfg, &mut Rng::seed(17)).unwrap();

    let cfg = OmniTrainConfig {
        mode: OmniTrainMode::Joint,
        epochs: 2,
        batch_size: 4,
        lr0: 1e-3,
        weight_decay: 1e-2,
        warmup_epochs: 0.5,
        grad_clip: 1.0,
        use_ema: true,
        amp: true,
        bptt_steps: 2,
        self_forcing_prob: 0.3,
        context_noise_std: 0.05,
        terminal_oversample: 1,
        val_every: 0,
        seed: 18,
        device: gpu_dev,
        objective: OmniObjectiveConfig {
            t_zero_prob: 0.5,
            temporal_corrupt_prob: 0.5,
            ..OmniObjectiveConfig::default()
        },
        ..OmniTrainConfig::default()
    };

    let mut trainer =
        OmniTrainer::new_world(model, train_ds, None, cfg, Some(run_dir.path().to_path_buf())).unwrap();
    let summary = trainer.run(None, None).unwrap();
    assert_eq!(summary.epochs_completed, 2);
    assert!(summary.steps_completed > 0, "AMP trainer should complete optimizer steps on GPU");
    assert!(
        summary.final_train_loss.is_finite(),
        "final loss must be finite: {:?}",
        summary.final_train_loss
    );

    // Every model and EMA tensor must be 100% finite (including PredictiveFusionGate::gamma under GradScaler).
    for nt in trainer.model().named_tensors() {
        let vals = nt.tensor.to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
        assert!(vals.iter().all(|v| v.is_finite()), "non-finite model tensor {} after GPU AMP", nt.name);
    }
    for nt in trainer.ema_model().unwrap().named_tensors() {
        let vals = nt.tensor.to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
        assert!(vals.iter().all(|v| v.is_finite()), "non-finite EMA tensor {} after GPU AMP", nt.name);
    }
    let gate_g = trainer
        .model()
        .predictive_gate
        .as_ref()
        .unwrap()
        .p3
        .gamma
        .to_device(Device::Cpu)
        .unwrap()
        .to_vec::<f32>()
        .unwrap();
    assert!(gate_g.iter().all(|v| v.is_finite()));
    assert!(
        gate_g.iter().any(|v| v.abs() > 0.0),
        "PredictiveFusionGate::p3.gamma should update finitely under GPU F16 AMP"
    );
}
