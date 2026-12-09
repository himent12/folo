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

struct OverrideWorldDataset {
    inner: Arc<dyn WorldDataset>,
    episode_ids: Option<Vec<String>>,
    sidecar: Option<folo_data::world::WorldBoxSidecar>,
    action_space_override: Option<folo_data::world::ActionSpace>,
}

impl WorldDataset for OverrideWorldDataset {
    fn len(&self) -> usize {
        self.inner.len()
    }
    fn split(&self) -> folo_data::Split {
        self.inner.split()
    }
    fn action_space(&self) -> &folo_data::world::ActionSpace {
        self.action_space_override.as_ref().unwrap_or_else(|| self.inner.action_space())
    }
    fn fps(&self) -> f32 {
        self.inner.fps()
    }
    fn resolution(&self) -> [u32; 2] {
        self.inner.resolution()
    }
    fn has_rewards(&self) -> bool {
        self.inner.has_rewards()
    }
    fn has_dones(&self) -> bool {
        self.inner.has_dones()
    }
    fn episode_len(&self, ep: usize) -> usize {
        self.inner.episode_len(ep)
    }
    fn episode_id(&self, ep: usize) -> &str {
        self.episode_ids.as_ref().map_or_else(|| self.inner.episode_id(ep), |ids| ids[ep].as_str())
    }
    fn episode_resolution(&self, ep: usize) -> [u32; 2] {
        self.inner.episode_resolution(ep)
    }
    fn get_frame(&self, ep: usize, frame: usize) -> folo_data::Result<folo_data::Image> {
        self.inner.get_frame(ep, frame)
    }
    fn get_raw_rgb24(&self, ep: usize, frame: usize) -> Option<&[u8]> {
        self.inner.get_raw_rgb24(ep, frame)
    }
    fn get_transitions(&self, ep: usize) -> folo_data::Result<folo_data::world::EpisodeTransitions> {
        self.inner.get_transitions(ep)
    }
    fn get_meta_json(&self, ep: usize) -> folo_data::Result<Option<String>> {
        self.inner.get_meta_json(ep)
    }
    fn load_boxes(&self) -> folo_data::Result<Option<folo_data::world::WorldBoxSidecar>> {
        if let Some(ref sc) = self.sidecar { Ok(Some(sc.clone())) } else { self.inner.load_boxes() }
    }
}

struct RenamedVisionDataset {
    inner: Arc<dyn folo_data::Dataset>,
    classes: Vec<String>,
}

impl folo_data::Dataset for RenamedVisionDataset {
    fn len(&self) -> usize {
        self.inner.len()
    }
    fn get(&self, index: usize) -> folo_data::Result<folo_data::Sample> {
        self.inner.get(index)
    }
    fn boxes(&self, index: usize) -> &[folo_data::BBox] {
        self.inner.boxes(index)
    }
    fn class_names(&self) -> &[String] {
        &self.classes
    }
    fn split(&self) -> folo_data::Split {
        self.inner.split()
    }
}

#[test]
fn latent_vae_fingerprint_and_pixel_latent_resume_mismatch_rejected() {
    let train_dir = TestDir::new("omni-latent-fp-train");
    let pixel_dir = TestDir::new("omni-latent-fp-pixel-run");
    let latent_dir = TestDir::new("omni-latent-fp-latent-run");

    let train_ds = make_arena_128_ds(&train_dir, 2, 4, true, 4301);
    let sidecar = train_ds.load_boxes().unwrap().expect("boxes");

    // Two independently initialized WorldVaes with IDENTICAL configs (different weights).
    let vae_a = tiny_d4_vae(4302);
    let vae_b = tiny_d4_vae(4303);
    assert_eq!(vae_a.config(), vae_b.config());

    let cache_a =
        Arc::new(folo_world::LatentEpisodeCache::build(train_ds.as_ref(), &vae_a, [128, 128], 4).unwrap());
    let mcfg = tiny_latent_arena_cfg().with_reward_done(false);
    let model = folo_omni::FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(4304)).unwrap();

    let tcfg = OmniTrainConfig {
        mode: OmniTrainMode::Joint,
        epochs: 2,
        batch_size: 2,
        lr0: 1e-3,
        weight_decay: 0.0,
        warmup_epochs: 0.0,
        use_ema: false,
        self_forcing_prob: 0.0,
        val_every: 0,
        seed: 4305,
        device: Device::Cpu,
        ..OmniTrainConfig::default()
    };

    // 1. new_latent_from_cache MUST reject cache_a paired with vae_b (same config, different weights).
    let cache_err = OmniTrainer::new_latent_from_cache(
        model.clone_weights().unwrap(),
        vae_b.clone_weights().unwrap(),
        cache_a.clone(),
        Some(sidecar.clone()),
        None,
        tcfg.clone(),
        None,
    );
    assert!(
        cache_err.is_err(),
        "new_latent_from_cache must reject WorldVae with identical config but different weights"
    );

    // 2. Train 1 latent epoch with vae_a and save checkpoint; resume_latent with vae_b MUST fail!
    let mut trainer = OmniTrainer::new_latent_from_cache(
        model,
        vae_a.clone_weights().unwrap(),
        cache_a,
        Some(sidecar),
        None,
        tcfg.clone(),
        Some(latent_dir.path().to_path_buf()),
    )
    .unwrap();
    trainer.train_epoch(0, None).unwrap().expect("epoch 1");
    drop(trainer);
    let latent_ckpt = latent_dir.path().join("weights").join("last.folo");

    assert!(
        OmniTrainer::resume_latent(&latent_ckpt, vae_b, train_ds.clone(), None, None).is_err(),
        "resume_latent must reject WorldVae with identical config but different weights"
    );

    // 3. Latent checkpoint resumed via pixel `resume` MUST fail!
    assert!(
        OmniTrainer::resume(&latent_ckpt, train_ds.clone(), None, None).is_err(),
        "OmniTrainer::resume must reject a latent-space checkpoint"
    );

    // 4. Pixel checkpoint resumed via `resume_latent` MUST fail!
    let pixel_mcfg = crate::tiny_arena_model_cfg(2, 0).with_reward_done(false);
    let pixel_model = folo_omni::FoloOmniModel::new(pixel_mcfg, &mut Rng::seed(4306)).unwrap();
    let pixel_ds_dir = TestDir::new("omni-latent-fp-pixel-ds");
    let pixel_ds = crate::make_arena_world_ds(&pixel_ds_dir, 2, 4, true, 4307);
    let mut pixel_trainer = OmniTrainer::new_world(
        pixel_model,
        pixel_ds.clone(),
        None,
        tcfg,
        Some(pixel_dir.path().to_path_buf()),
    )
    .unwrap();
    pixel_trainer.train_epoch(0, None).unwrap().expect("pixel epoch 1");
    drop(pixel_trainer);
    let pixel_ckpt = pixel_dir.path().join("weights").join("last.folo");
    assert!(
        OmniTrainer::resume_latent(&pixel_ckpt, vae_a, pixel_ds, None, None).is_err(),
        "OmniTrainer::resume_latent must reject a pixel-space checkpoint"
    );
}

#[test]
fn latent_sidecar_missing_and_duplicate_episode_ids_rejected_and_empty_frames_allowed() {
    let train_dir = TestDir::new("omni-latent-sidecar-ep");
    let train_ds = make_arena_128_ds(&train_dir, 2, 4, true, 4401);
    let full_sidecar = train_ds.load_boxes().unwrap().expect("boxes");
    let vae = tiny_d4_vae(4402);
    let cache =
        Arc::new(folo_world::LatentEpisodeCache::build(train_ds.as_ref(), &vae, [128, 128], 4).unwrap());
    let mcfg = tiny_latent_arena_cfg().with_reward_done(false);
    let model = folo_omni::FoloOmniModel::new(mcfg, &mut Rng::seed(4403)).unwrap();
    let tcfg = OmniTrainConfig {
        mode: OmniTrainMode::Joint,
        epochs: 1,
        batch_size: 2,
        use_ema: false,
        val_every: 0,
        seed: 4404,
        device: Device::Cpu,
        ..OmniTrainConfig::default()
    };

    // 1. Missing episode ID in sidecar MUST be rejected (not silently treated as background).
    let mut missing_sidecar = full_sidecar.clone();
    let removed_id = train_ds.episode_id(1).to_string();
    missing_sidecar.episodes.remove(&removed_id);
    assert!(
        OmniTrainer::new_latent_from_cache(
            model.clone_weights().unwrap(),
            vae.clone_weights().unwrap(),
            cache.clone(),
            Some(missing_sidecar.clone()),
            None,
            tcfg.clone(),
            None,
        )
        .is_err(),
        "new_latent_from_cache must reject sidecar missing an episode ID"
    );

    let missing_ds: Arc<dyn WorldDataset> = Arc::new(OverrideWorldDataset {
        inner: train_ds.clone(),
        episode_ids: None,
        sidecar: Some(missing_sidecar),
        action_space_override: None,
    });
    assert!(
        OmniTrainer::new_latent(
            model.clone_weights().unwrap(),
            vae.clone_weights().unwrap(),
            missing_ds,
            None,
            tcfg.clone(),
            None,
        )
        .is_err(),
        "new_latent must fail fast on sidecar missing an episode ID"
    );

    // 2. Duplicate episode ID in dataset/cache MUST be rejected.
    let dup_id = train_ds.episode_id(0).to_string();
    let dup_ds: Arc<dyn WorldDataset> = Arc::new(OverrideWorldDataset {
        inner: train_ds.clone(),
        episode_ids: Some(vec![dup_id.clone(), dup_id]),
        sidecar: Some(full_sidecar.clone()),
        action_space_override: None,
    });
    assert!(
        OmniTrainer::new_latent(
            model.clone_weights().unwrap(),
            vae.clone_weights().unwrap(),
            dup_ds,
            None,
            tcfg.clone(),
            None,
        )
        .is_err(),
        "new_latent must reject duplicate episode IDs"
    );

    // 3. Explicit empty box lists (`vec![vec![]; ep_len]`) remain valid annotated background frames.
    let mut bg_sidecar = full_sidecar;
    let ep1_len = train_ds.episode_len(1);
    bg_sidecar.episodes.insert(removed_id, vec![Vec::new(); ep1_len]);
    assert!(
        OmniTrainer::new_latent_from_cache(model, vae, cache, Some(bg_sidecar), None, tcfg, None,).is_ok(),
        "explicit empty per-frame box lists must remain valid annotated background frames"
    );
}

#[test]
fn latent_rare_class_oversample_matches_pixel_unique_frame_integer_repeats() {
    use folo_data::world::{
        FrameBox, FrameNormalize, SequenceLoader, SequenceLoaderConfig, StartPadding, WindowSampling,
        WorldBoxSidecar,
    };
    use std::collections::BTreeMap;

    // Single episode of 6 frames (5 windows with rollout_len=1: c_last = 0..=4).
    // Place boxes so unique-frame counts vs overlapping-window counts AND floor vs round diverge:
    // - class 0 (majority): frames 1, 2, 3 (3 unique frames; interior frames appear in 2 windows each => 6 window hits)
    // - class 1 (near-majority): frames 0 and 5 (2 unique boundary frames => 2 window hits;
    //   unique floor 3/2 = 1, whereas round(3/2) = 2 AND overlapping 6/2 = 3!)
    // - class 2 (rare): frame 4 (1 unique frame => unique floor 3/1 = 3!)
    let train_dir = TestDir::new("omni-latent-rare-parity");
    let base_ds = make_arena_128_ds(&train_dir, 1, 5, false, 4501);
    assert_eq!(base_ds.episode_len(0), 6);
    let ep_id = base_ds.episode_id(0).to_string();
    let bx = |c: u32| FrameBox { class_id: c, cx: 0.5, cy: 0.5, w: 0.2, h: 0.2 };
    let frames = vec![
        vec![bx(1)], // f0: class 1
        vec![bx(0)], // f1: class 0
        vec![bx(0)], // f2: class 0
        vec![bx(0)], // f3: class 0
        vec![bx(2)], // f4: class 2 (rare -> repeat 3 for windows touching f4: c_last=3 and c_last=4)
        vec![bx(1)], // f5: class 1 (count=2, max=3 -> floor(3/2)=1, must NOT be oversampled!)
    ];
    let sidecar = WorldBoxSidecar {
        classes: vec!["maj".into(), "mid".into(), "rare".into()],
        episodes: BTreeMap::from([(ep_id, frames)]),
    };
    let boxed_ds: Arc<dyn WorldDataset> = Arc::new(OverrideWorldDataset {
        inner: base_ds.clone(),
        episode_ids: None,
        sidecar: Some(sidecar.clone()),
        action_space_override: None,
    });

    // Pixel SequenceLoader reference:
    // Windows c_last=0..=4:
    // - c_last=0 (f0, f1): classes {1, 0} -> repeat 1
    // - c_last=1 (f1, f2): classes {0} -> repeat 1
    // - c_last=2 (f2, f3): classes {0} -> repeat 1
    // - c_last=3 (f3, f4): classes {0, 2} -> repeat 3
    // - c_last=4 (f4, f5): classes {2, 1} -> repeat 3
    // Total windows = 1 + 1 + 1 + 3 + 3 = 9!
    let pixel_loader = SequenceLoader::new(
        boxed_ds.clone(),
        SequenceLoaderConfig {
            batch_size: 1,
            context_len: 2,
            rollout_len: 1,
            frame_stride: 1,
            size: [128, 128],
            start_padding: StartPadding::RepeatFirst,
            sampling: WindowSampling::AllWindows,
            normalize: FrameNormalize::NegOneToOne,
            workers: 0,
            shuffle: true,
            seed: 4502,
            terminal_oversample: 1,
            rare_class_oversample: 8,
            load_boxes: true,
            ..SequenceLoaderConfig::default()
        },
    )
    .unwrap();
    assert_eq!(pixel_loader.batches_per_epoch(), 9);

    let vae = tiny_d4_vae(4503);
    let cache =
        Arc::new(folo_world::LatentEpisodeCache::build(base_ds.as_ref(), &vae, [128, 128], 4).unwrap());
    let mcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [128, 128],
        3,
        2,
        WorldActionConfig::Discrete { num_actions: 9 },
    )
    .with_latent(4, 4)
    .with_reward_done(false);
    let model = folo_omni::FoloOmniModel::new(mcfg, &mut Rng::seed(4504)).unwrap();
    let tcfg = OmniTrainConfig {
        mode: OmniTrainMode::Joint,
        epochs: 1,
        batch_size: 1,
        use_ema: false,
        self_forcing_prob: 0.0,
        terminal_oversample: 1,
        rare_class_oversample: 8,
        val_every: 0,
        seed: 4502,
        device: Device::Cpu,
        ..OmniTrainConfig::default()
    };
    let trainer =
        OmniTrainer::new_latent_from_cache(model, vae, cache, Some(sidecar), None, tcfg, None).unwrap();
    assert_eq!(
        trainer.batches_per_epoch(),
        pixel_loader.batches_per_epoch(),
        "latent loader rare-class window expansion must match pixel SequenceLoader exactly (9 windows)"
    );
}

#[test]
fn latent_joint_rejects_swapped_aux_classes_with_empty_model_names_and_bad_val_config_fails_fast() {
    let train_dir = TestDir::new("omni-latent-aux-cls-train");
    let vis_dir = TestDir::new("omni-latent-aux-cls-vis");
    let base_ds = make_arena_128_ds(&train_dir, 1, 4, false, 4601);
    let ep_id = base_ds.episode_id(0).to_string();
    let n = base_ds.episode_len(0);
    let sidecar = folo_data::world::WorldBoxSidecar {
        classes: vec!["a".into(), "b".into()],
        episodes: std::collections::BTreeMap::from([(
            ep_id,
            vec![vec![folo_data::world::FrameBox { class_id: 0, cx: 0.5, cy: 0.5, w: 0.2, h: 0.2 }]; n],
        )]),
    };

    // Synthetic 2-class vision dataset wrapped with SWAPPED class order `["b", "a"]`.
    let synth =
        folo_data::synthetic::SyntheticConfig { images: 2, imgsz: 128, seed: 4602, ..Default::default() };
    folo_data::synthetic::write_yolo(&synth, vis_dir.path(), folo_data::ImageFormat::Png).unwrap();
    let loaded_vis = folo_data::open(vis_dir.path()).unwrap();
    let base_vis: Arc<dyn folo_data::Dataset> = Arc::new(loaded_vis.split(folo_data::Split::Train).clone());
    let swapped_vis: Arc<dyn folo_data::Dataset> =
        Arc::new(RenamedVisionDataset { inner: base_vis.clone(), classes: vec!["b".into(), "a".into()] });
    let matching_vis: Arc<dyn folo_data::Dataset> =
        Arc::new(RenamedVisionDataset { inner: base_vis, classes: vec!["a".into(), "b".into()] });

    // Model with EMPTY `class_names` (num_classes = 2).
    let mcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [128, 128],
        2,
        2,
        WorldActionConfig::Discrete { num_actions: 9 },
    )
    .with_latent(4, 4)
    .with_reward_done(false);
    assert!(mcfg.class_names.is_empty());

    let vae = tiny_d4_vae(4603);
    let cache =
        Arc::new(folo_world::LatentEpisodeCache::build(base_ds.as_ref(), &vae, [128, 128], 4).unwrap());
    let tcfg = OmniTrainConfig {
        mode: OmniTrainMode::Joint,
        epochs: 1,
        batch_size: 2,
        use_ema: false,
        aux_vision_every: 1,
        val_every: 0,
        seed: 4604,
        device: Device::Cpu,
        ..OmniTrainConfig::default()
    };

    let model = folo_omni::FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(4605)).unwrap();
    let trainer = OmniTrainer::new_latent_from_cache(
        model.clone_weights().unwrap(),
        vae.clone_weights().unwrap(),
        cache.clone(),
        Some(sidecar.clone()),
        None,
        tcfg.clone(),
        None,
    )
    .unwrap();
    assert!(
        trainer.with_aux_vision_dataset(swapped_vis, None).is_err(),
        "latent Joint must reject swapped aux vision classes [b, a] vs world [a, b] even when model.class_names is empty"
    );

    let trainer_ok = OmniTrainer::new_latent_from_cache(
        model.clone_weights().unwrap(),
        vae.clone_weights().unwrap(),
        cache,
        Some(sidecar.clone()),
        None,
        tcfg.clone(),
        None,
    )
    .unwrap();
    assert!(trainer_ok.with_aux_vision_dataset(matching_vis, None).is_ok());

    // Bad val_ds action space in `new_latent` fails fast before encoding.
    let train_boxed: Arc<dyn WorldDataset> = Arc::new(OverrideWorldDataset {
        inner: base_ds.clone(),
        episode_ids: None,
        sidecar: Some(sidecar),
        action_space_override: None,
    });
    let bad_val: Arc<dyn WorldDataset> = Arc::new(OverrideWorldDataset {
        inner: base_ds,
        episode_ids: None,
        sidecar: None,
        action_space_override: Some(folo_data::world::ActionSpace::Discrete {
            names: vec!["a0".into(), "a1".into(), "a2".into(), "a3".into()],
        }),
    });
    assert!(
        OmniTrainer::new_latent(model, vae, train_boxed, Some(bad_val), tcfg, None).is_err(),
        "new_latent must reject mismatched val_ds action space"
    );
}
