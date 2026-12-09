//! End-to-end integration tests for first-class latent-space [`folo_omni::OmniTrainer::new_latent`]
//! (paired with a frozen [`folo_world::WorldVae`]) in both `Joint` (with synchronized bounding boxes)
//! and `WorldSelfSupervised` (unboxed, with `flip_lr`) modes, including latent-space validation
//! (`val_psnr_1step`, `val_det_loss`, `val_map50`), checkpoint resume, and `into_best_latent_model`.

use std::sync::Arc;

use folo_api::OmniTrainMode;
use folo_core::Device;
use folo_core::rng::Rng;
use folo_data::world::{
    FlipActionMap, SequenceAugmentConfig, WorldDataset, WorldSynthConfig, open_world, write_world_synth,
};
use folo_omni::{
    OmniBestMetric, OmniModelConfig, OmniObjectiveConfig, OmniRolloutEngine, OmniScale, OmniTrainConfig,
    OmniTrainer,
};
use folo_test_support::TestDir;
use folo_vision::nms::NmsConfig;
use folo_world::{SampleConfig, WorldActionConfig, WorldVae, WorldVaeConfig};

fn make_arena_128_ds(
    dir: &TestDir,
    episodes: usize,
    max_steps: u32,
    include_boxes: bool,
    seed: u64,
) -> Arc<dyn WorldDataset> {
    let synth_cfg = WorldSynthConfig {
        environment: "arena".into(),
        episodes,
        val_fraction: 0.0,
        resolution: [128, 128],
        max_steps,
        seed,
        include_boxes,
        ..WorldSynthConfig::default()
    };
    write_world_synth(&synth_cfg, dir.path()).expect("write synthetic 128x128 arena dataset");
    let loaded = open_world(dir.path()).expect("open synthetic 128x128 arena dataset");
    Arc::new(loaded.train)
}

fn tiny_d4_vae(seed: u64) -> WorldVae {
    let vcfg = WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4);
    WorldVae::new(vcfg, &mut Rng::seed(seed)).expect("tiny d4 WorldVae")
}

fn tiny_latent_arena_cfg() -> OmniModelConfig {
    let classes: Vec<String> = folo_data::world::env_entity_classes("arena")
        .expect("arena classes")
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    OmniModelConfig::new(
        OmniScale::TinyTest,
        [128, 128],
        classes.len(),
        2,
        WorldActionConfig::Discrete { num_actions: 9 },
    )
    .with_class_names(classes)
    .with_latent(4, 4)
    .with_reward_done(true)
}

#[test]
fn latent_trainer_joint_convergence_val_and_resume() {
    let train_dir = TestDir::new("omni-latent-joint-train");
    let val_dir = TestDir::new("omni-latent-joint-val");
    let run_dir = TestDir::new("omni-latent-joint-run");

    let train_ds = make_arena_128_ds(&train_dir, 2, 4, true, 4101);
    let val_ds = make_arena_128_ds(&val_dir, 1, 4, true, 4102);
    let vae = tiny_d4_vae(4103);
    let vae_for_resume = vae.clone_weights().unwrap();

    let mcfg = tiny_latent_arena_cfg();
    let model = folo_omni::FoloOmniModel::new(mcfg, &mut Rng::seed(4104)).unwrap();

    let tcfg = OmniTrainConfig {
        mode: OmniTrainMode::Joint,
        epochs: 4,
        batch_size: 2,
        lr0: 2e-3,
        weight_decay: 0.0,
        warmup_epochs: 0.0,
        use_ema: false,
        self_forcing_prob: 0.0,
        terminal_oversample: 1,
        best_metric: OmniBestMetric::joint_balanced(),
        val_every: 2,
        val_episodes: 1,
        val_horizon: 2,
        sample: SampleConfig { num_steps: 1, ..SampleConfig::default() },
        seed: 4105,
        device: Device::Cpu,
        objective: OmniObjectiveConfig {
            t_zero_prob: 1.0,
            context_noise_prob: 0.0,
            cfg_drop_prob: 0.0,
            motion_flow_weight: 1.5,
            jepa_cosine_weight: 0.5,
            ..OmniObjectiveConfig::default()
        },
        ..OmniTrainConfig::default()
    };

    let mut trainer = OmniTrainer::new_latent(
        model,
        vae,
        train_ds.clone(),
        Some(val_ds.clone()),
        tcfg,
        Some(run_dir.path().to_path_buf()),
    )
    .unwrap();
    let cache = trainer.latent_cache().expect("latent cache present");
    assert_eq!(cache.latent_hw(), [32, 32]);
    assert_eq!(cache.latent_channels(), 4);

    // Run epochs 0..2 and verify validation produces pixel-space PSNR + latent val_det_loss + val_map50.
    let rep1 = trainer.train_epoch(0, None).unwrap().expect("epoch 1");
    let rep2 = trainer.train_epoch(1, None).unwrap().expect("epoch 2");
    assert!(rep1.train_loss.is_finite() && rep2.train_loss.is_finite());
    assert!(rep1.train_loss.flow > 0.0 && rep1.train_loss.det > 0.0);
    assert!(rep2.val_psnr_1step.is_some_and(f32::is_finite), "expected pixel-space val_psnr_1step");
    assert!(rep2.val_det_loss.is_some_and(f32::is_finite), "expected latent val_det_loss");
    assert!(rep2.val_map50.is_some_and(|v| v.is_finite() && (0.0..=1.0).contains(&v)));

    // Resume from checkpoint for epochs 2..4 and verify convergence + into_best_latent_model!
    let ckpt = run_dir.path().join("weights").join("last.folo");
    drop(trainer);
    let mut resumed = OmniTrainer::resume_latent(
        &ckpt,
        vae_for_resume,
        train_ds,
        Some(val_ds.clone()),
        Some(run_dir.path().to_path_buf()),
    )
    .unwrap();
    let sum = resumed.run(None, None).unwrap();
    assert_eq!(sum.epochs_completed, 4);
    assert!(
        sum.final_train_loss.total < rep1.train_loss.total,
        "latent Joint loss must converge: ep1={} ep4={}",
        rep1.train_loss.total,
        sum.final_train_loss.total
    );

    let latent_model = resumed.into_best_latent_model().unwrap();
    let frame0 = val_ds.get_frame(0, 0).unwrap();
    let dets = latent_model.detect_image(&frame0, &NmsConfig::val(), 0.5).unwrap();
    assert!(dets.iter().all(|d| d.score.is_finite()));
    let mut engine =
        OmniRolloutEngine::new(latent_model, SampleConfig { num_steps: 1, ..SampleConfig::default() }, 7)
            .unwrap();
    engine.reset_frames(&[frame0.clone(), frame0], Some(7)).unwrap();
    let step = engine.step(&folo_data::world::Action::Discrete(0)).unwrap();
    assert_eq!(step.frame.dims(), [1, 3, 128, 128]);
}

#[test]
fn latent_trainer_self_supervised_convergence_and_flip_lr() {
    let train_dir = TestDir::new("omni-latent-ss-train");
    let train_ds = make_arena_128_ds(&train_dir, 2, 4, false, 4201);
    let vae = tiny_d4_vae(4202);
    let mcfg = tiny_latent_arena_cfg().with_reward_done(false);
    let model = folo_omni::FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(4203)).unwrap();

    // Pixel-space HSV augmentation must be rejected in latent pre-encoded mode.
    let bad_cfg = OmniTrainConfig {
        mode: OmniTrainMode::WorldSelfSupervised,
        augment: SequenceAugmentConfig { hsv: [0.02, 0.0, 0.0], ..SequenceAugmentConfig::default() },
        ..OmniTrainConfig::default()
    };
    assert!(
        OmniTrainer::new_latent(
            model.clone_weights().unwrap(),
            vae.clone_weights().unwrap(),
            train_ds.clone(),
            None,
            bad_cfg,
            None,
        )
        .is_err(),
        "pixel-space HSV augmentation must be rejected for latent pre-encoded training"
    );

    // WorldSelfSupervised with horizontal flip_lr + motion_flow_weight converges cleanly!
    let tcfg = OmniTrainConfig {
        mode: OmniTrainMode::WorldSelfSupervised,
        epochs: 4,
        batch_size: 2,
        lr0: 2e-3,
        weight_decay: 0.0,
        warmup_epochs: 0.0,
        use_ema: false,
        self_forcing_prob: 0.0,
        augment: SequenceAugmentConfig {
            hsv: [0.0; 3],
            flip_lr: 0.5,
            flip_action_map: Some(FlipActionMap::Discrete { perm: vec![0, 1, 2, 4, 3, 6, 5, 8, 7] }),
        },
        val_every: 0,
        seed: 4204,
        device: Device::Cpu,
        objective: OmniObjectiveConfig {
            t_zero_prob: 1.0,
            context_noise_prob: 0.0,
            cfg_drop_prob: 0.0,
            motion_flow_weight: 2.0,
            jepa_cosine_weight: 0.5,
            ..OmniObjectiveConfig::default()
        },
        ..OmniTrainConfig::default()
    };
    let mut trainer = OmniTrainer::new_latent(model, vae, train_ds, None, tcfg, None).unwrap();
    assert!(trainer.latent_cache().unwrap().has_flipped());
    let sum = trainer.run(None, None).unwrap();
    let first = sum.epoch_reports.first().unwrap().train_loss;
    let last = sum.epoch_reports.last().unwrap().train_loss;
    assert!(first.is_finite() && last.is_finite());
    assert_eq!(first.det, 0.0);
    assert!(
        last.flow < first.flow,
        "latent WorldSelfSupervised flow loss must converge: first={} last={}",
        first.flow,
        last.flow
    );
}
