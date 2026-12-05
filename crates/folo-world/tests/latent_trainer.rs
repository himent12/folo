//! Integration tests for latent-space [`WorldTrainer`], [`LatentEpisodeCache`], RAM frame caching
//! (`WorldTrainConfig::cache_ram`), and sequence augmentation (`WorldTrainConfig::augment` with
//! [`FlipActionMap`]).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use folo_api::WorldEvent;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::Split;
use folo_data::world::{
    Action, EnvConfig, EpisodeTransitions, FlipActionMap, InMemoryEpisode, InMemoryWorldDataset, Policy,
    PolicyKind, ScriptedPolicy, SequenceAugmentConfig, WorldDataset, create_env,
};
use folo_nn::Module;
use folo_test_support::TestDir;
use folo_world::{
    FlowObjectiveConfig, LatentEpisodeCache, OdeSolver, RolloutEngine, SampleConfig, SpatialCodec,
    WorldActionConfig, WorldModel, WorldModelConfig, WorldScale, WorldTrainConfig, WorldTrainer, WorldVae,
    WorldVaeConfig, load_world_weights,
};

fn state_bits(m: &dyn Module) -> Vec<(String, Vec<u32>)> {
    m.named_tensors()
        .into_iter()
        .map(|nt| (nt.name, nt.tensor.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect()))
        .collect()
}

fn assert_close_slice(got: &[f32], want: &[f32], atol: f32, rtol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
        assert!(
            (a - b).abs() <= atol + rtol * b.abs(),
            "{label}[{i}]: got {a}, want {b} (atol {atol}, rtol {rtol})"
        );
    }
}

fn synth_arena_dataset(
    episodes: usize,
    steps: usize,
    resolution: [u32; 2],
    seed: u64,
    with_rd: bool,
) -> Arc<InMemoryWorldDataset> {
    let env_cfg = EnvConfig { resolution, fps: 15.0, max_steps: steps as u32 + 4, continuous: Some(false) };
    let mut eps = Vec::with_capacity(episodes);
    let mut action_space = None;
    for ep in 0..episodes {
        let mut env = create_env("arena", env_cfg.clone()).unwrap();
        let space = env.action_space();
        action_space = Some(space.clone());
        let mut rng = folo_data::Rng::derive(&[seed, ep as u64]);
        let mut pol = ScriptedPolicy::new(PolicyKind::Random { sticky_prob: 0.25 });
        pol.reset();

        let init = env.reset(seed + ep as u64);
        let mut frames = Vec::with_capacity(steps + 1);
        let mut actions = Vec::with_capacity(steps);
        let mut rewards = with_rd.then(|| Vec::with_capacity(steps));
        let mut dones = with_rd.then(|| Vec::with_capacity(steps));
        frames.push(init.frame);
        let mut info = init.info;
        for _ in 0..steps {
            let a = pol.act("arena", &space, &info, &mut rng);
            let out = env.step(&a);
            actions.push(a.as_discrete().unwrap());
            if let Some(ref mut r) = rewards {
                r.push(out.reward);
            }
            if let Some(ref mut d) = dones {
                d.push(out.done);
            }
            frames.push(out.frame);
            info = out.info;
        }
        eps.push(InMemoryEpisode {
            id: format!("ep_{ep:03}"),
            frames,
            transitions: EpisodeTransitions {
                actions_discrete: actions,
                actions_continuous: Vec::new(),
                rewards,
                dones,
            },
            meta_json: None,
        });
    }
    Arc::new(InMemoryWorldDataset {
        split: Split::Train,
        action_space: action_space.unwrap(),
        fps: 15.0,
        resolution,
        has_rewards: with_rd,
        has_dones: with_rd,
        episodes: eps,
    })
}

fn image_to_rgb01_tensor(img: &folo_data::Image, flip_lr: bool) -> Tensor {
    let (w, h) = (img.width as usize, img.height as usize);
    let plane = w * h;
    let mut buf = vec![0.0f32; 3 * plane];
    let inv255 = 1.0f32 / 255.0;
    for y in 0..h {
        for x in 0..w {
            let dx = if flip_lr { w - 1 - x } else { x };
            let src = (y * w + x) * 3;
            let dst = y * w + dx;
            buf[dst] = img.data[src] as f32 * inv255;
            buf[plane + dst] = img.data[src + 1] as f32 * inv255;
            buf[2 * plane + dst] = img.data[src + 2] as f32 * inv255;
        }
    }
    Tensor::from_vec(buf, [1, 3, h, w]).unwrap()
}

fn tiny_vae_d4c4(seed: u64) -> WorldVae {
    let vcfg = WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4).with_latent_scale(0.5);
    let vae = WorldVae::new(vcfg, &mut Rng::seed(seed)).unwrap();
    vae.eval();
    vae
}

#[test]
fn latent_episode_cache_matches_direct_vae_encode_and_flipped_parity() {
    let ds = synth_arena_dataset(2, 5, [32, 32], 101, true);
    let vae = tiny_vae_d4c4(77);

    // Invalid build args rejected cleanly.
    assert!(LatentEpisodeCache::build(ds.as_ref(), &vae, [32, 32], 0).is_err());
    assert!(LatentEpisodeCache::build(ds.as_ref(), &vae, [30, 32], 4).is_err());

    // Chunk size 3 exercises multiple chunks + partial tail on 6-frame episodes.
    let cache = LatentEpisodeCache::build_with_flip(ds.as_ref(), &vae, [32, 32], 3, true).unwrap();
    assert_eq!(cache.len(), 2);
    assert!(!cache.is_empty());
    assert_eq!(cache.total_frames(), 12);
    assert_eq!(cache.latent_channels(), 4);
    assert_eq!(cache.latent_hw(), [8, 8]);
    assert_eq!(cache.image_size(), [32, 32]);
    assert_eq!(cache.downsample(), 4);
    assert!(cache.has_flipped());
    assert!(cache.has_rewards());
    assert!(cache.has_dones());
    assert_eq!(cache.memory_bytes(), 12 * 4 * 8 * 8 * size_of::<f32>() * 2);

    let _ng = no_grad();
    for ep in 0..ds.len() {
        for fi in 0..ds.episode_len(ep) {
            let img = ds.get_frame(ep, fi).unwrap();
            let rgb = image_to_rgb01_tensor(&img, false);
            let direct = vae.encode(&rgb).unwrap().to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
            let cached = cache.frame_tensor(ep, fi, Device::Cpu).unwrap();
            assert_eq!(cached.dims(), [1, 4, 8, 8]);
            assert_close_slice(
                &cached.to_vec::<f32>().unwrap(),
                &direct,
                1e-5,
                1e-5,
                &format!("ep {ep} frame {fi}"),
            );

            let rgb_flip = image_to_rgb01_tensor(&img, true);
            let direct_flip =
                vae.encode(&rgb_flip).unwrap().to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
            let cached_flip = cache.flipped_frame_slice(ep, fi).expect("flipped slice");
            assert_close_slice(cached_flip, &direct_flip, 1e-5, 1e-5, &format!("ep {ep} frame {fi} flipped"));
        }
    }
}

#[test]
fn latent_world_trainer_converges_and_validates_via_latent_flow_world_model() {
    let dir = TestDir::new("world-latent-conv");
    let train_ds = synth_arena_dataset(3, 8, [32, 32], 202, true);
    let val_ds = synth_arena_dataset(1, 6, [32, 32], 303, true);
    let vae = tiny_vae_d4c4(19);

    let model_cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 9 },
    )
    .with_latent_channels(4)
    .with_reward_done(true);

    let train_cfg = WorldTrainConfig {
        model: model_cfg,
        flow: FlowObjectiveConfig {
            context_noise_prob: 0.15,
            cfg_drop_prob: 0.1,
            t_zero_prob: 0.25,
            ..FlowObjectiveConfig::default()
        },
        sample: SampleConfig::new(OdeSolver::Euler, 2),
        epochs: 6,
        batch_size: 6,
        lr0: 3e-3,
        lrf: 0.1,
        warmup_iters: 2,
        use_ema: true,
        seed: 41,
        device: Device::Cpu,
        eval_every: 3,
        eval_episodes: 1,
        eval_horizon: 2,
        self_forcing_prob: 0.25,
        save_dir: Some(dir.path().to_path_buf()),
        ..WorldTrainConfig::default()
    };

    let epoch_losses = Arc::new(Mutex::new(Vec::<f32>::new()));
    let val_psnrs = Arc::new(Mutex::new(Vec::<f32>::new()));
    let el_cb = epoch_losses.clone();
    let vp_cb = val_psnrs.clone();

    let mut trainer = WorldTrainer::new_latent(train_cfg, vae, train_ds, Some(val_ds.clone()))
        .unwrap()
        .with_event_callback(move |ev| {
            if let WorldEvent::Epoch(ep) = ev {
                el_cb.lock().unwrap().push(ep.train_loss.total);
                if let Some(p) = ep.val_psnr_1step {
                    vp_cb.lock().unwrap().push(p);
                }
            }
        });

    assert!(trainer.vae().is_some());
    assert_eq!(trainer.latent_cache().expect("latent cache").len(), 3);

    let summary = trainer.train().unwrap();
    assert_eq!(summary.epochs_completed, 6);
    assert!(!summary.stopped);
    assert!(summary.steps_completed >= 6);
    assert!(summary.final_train_loss.total.is_finite());

    let losses = epoch_losses.lock().unwrap().clone();
    assert_eq!(losses.len(), 6);
    assert!(
        losses[5] < losses[0] * 0.85,
        "expected latent flow loss drop across epochs: {:.4} -> {:.4}",
        losses[0],
        losses[5]
    );

    let psnrs = val_psnrs.lock().unwrap().clone();
    assert_eq!(psnrs.len(), 2, "eval_every=3 over 6 epochs must run validation twice");
    assert!(summary.best_val_psnr.is_some_and(|p| p.is_finite() && p > 0.0));

    let best_path = dir.join("weights/best.folo");
    let last_path = dir.join("weights/last.folo");
    assert!(best_path.is_file());
    assert!(last_path.is_file());
    let (loaded_flow, loaded_meta) = load_world_weights(&best_path).unwrap();
    assert!(loaded_meta.model.latent_space);
    assert_eq!(loaded_meta.model.latent_channels, 4);
    assert!(loaded_flow.config().latent_space);

    // `into_latent_model` pairs the best trained FlowWorldModel with its frozen WorldVae for rollout.
    let latent_model = trainer.into_latent_model().unwrap();
    let mut engine = RolloutEngine::new(latent_model, SampleConfig::new(OdeSolver::Euler, 2), 99).unwrap();
    let init = vec![val_ds.episodes[0].frames[0].clone(), val_ds.episodes[0].frames[1].clone()];
    engine.reset_frames(&init, Some(99)).unwrap();
    let step = engine.step(&Action::Discrete(2)).unwrap();
    assert_eq!(step.frame.dims(), [1, 3, 32, 32]);
    assert_eq!(step.raw_latent.dims(), [1, 4, 8, 8]);
    assert!(step.frame_image_checked().unwrap().is_some());
}

#[test]
fn latent_world_trainer_bit_exact_resume_with_self_forcing_and_bptt_memory() {
    let dir = TestDir::new("world-latent-resume");
    let ds = synth_arena_dataset(2, 7, [32, 32], 505, true);
    let vae = tiny_vae_d4c4(88);

    // Run: (a) single-step + Self-Forcing, (b) recurrent BPTT + AMP, and (c) recurrent BPTT + Self-Forcing + AMP.
    for (tag, mem_ch, bptt, sf_prob, amp) in [
        ("sf", 0usize, 1usize, 0.5f32, false),
        ("bptt_amp", 8, 2, 0.0, true),
        ("bptt_sf_amp", 8, 2, 0.5, true),
    ] {
        let model_cfg = WorldModelConfig::new(
            WorldScale::TinyTest,
            [32, 32],
            2,
            WorldActionConfig::Discrete { num_actions: 9 },
        )
        .with_latent_channels(4)
        .with_memory_channels(mem_ch)
        .with_reward_done(true);

        let base_cfg = WorldTrainConfig {
            model: model_cfg,
            flow: FlowObjectiveConfig { context_noise_prob: 0.3, cfg_drop_prob: 0.1, ..Default::default() },
            sample: SampleConfig::new(OdeSolver::Euler, 2),
            epochs: 2,
            batch_size: 4,
            lr0: 1e-3,
            lrf: 0.1,
            warmup_iters: 1,
            bptt_steps: bptt,
            self_forcing_prob: sf_prob,
            amp,
            use_ema: true,
            seed: 63,
            device: Device::Cpu,
            eval_every: 0,
            ..WorldTrainConfig::default()
        };

        // Uninterrupted 2-epoch reference run (also verifies `new_latent_from_cache` parity).
        let cache = Arc::new(LatentEpisodeCache::build(ds.as_ref(), &vae, [32, 32], 4).unwrap());
        let mut ref_tr =
            WorldTrainer::new_latent_from_cache(base_cfg.clone(), vae.clone_weights().unwrap(), cache, None)
                .unwrap();
        let ref_sum = ref_tr.train().unwrap();
        assert_eq!(ref_sum.epochs_completed, 2);
        let want_live = state_bits(ref_tr.model());
        let want_ema = state_bits(ref_tr.ema_model().unwrap());

        // Split run: stop after epoch 1 -> save checkpoint -> resume_latent -> finish epoch 2.
        let run_dir = dir.join(format!("latent-{tag}"));
        let part1_cfg = WorldTrainConfig { save_dir: Some(run_dir.clone()), ..base_cfg.clone() };
        let stop = Arc::new(AtomicBool::new(false));
        let stop_cb = stop.clone();
        let mut t1 = WorldTrainer::new_latent(part1_cfg, vae.clone_weights().unwrap(), ds.clone(), None)
            .unwrap()
            .with_stop_flag(stop)
            .with_event_callback(move |ev| {
                if let WorldEvent::Epoch(ep) = ev
                    && ep.epoch == 1
                {
                    stop_cb.store(true, Ordering::Release);
                }
            });
        let s1 = t1.train().unwrap();
        assert_eq!(s1.epochs_completed, 1);
        assert!(s1.stopped);

        let ckpt = run_dir.join("weights/last.folo");
        assert!(ckpt.is_file());

        // Pixel `WorldTrainer::resume` must reject a latent checkpoint cleanly.
        assert!(WorldTrainer::resume(&ckpt, base_cfg.clone(), ds.clone(), None).is_err());

        let mut t2 =
            WorldTrainer::resume_latent(&ckpt, base_cfg, vae.clone_weights().unwrap(), ds.clone(), None)
                .unwrap();
        let s2 = t2.train().unwrap();
        assert_eq!(s2.epochs_completed, 2);
        assert_eq!(s2.steps_completed, ref_sum.steps_completed);
        assert_eq!(state_bits(t2.model()), want_live, "{tag}: resumed latent live weights must be bit-exact");
        assert_eq!(
            state_bits(t2.ema_model().unwrap()),
            want_ema,
            "{tag}: resumed latent EMA weights must be bit-exact"
        );
    }

    // Guardrail checks: pixel model rejected by `new_latent`; HSV jitter rejected in latent mode.
    let pixel_cfg = WorldTrainConfig {
        model: WorldModelConfig::new(
            WorldScale::TinyTest,
            [32, 32],
            2,
            WorldActionConfig::Discrete { num_actions: 9 },
        ),
        ..WorldTrainConfig::default()
    };
    assert!(WorldTrainer::new_latent(pixel_cfg, vae.clone_weights().unwrap(), ds.clone(), None).is_err());

    let latent_hsv_cfg = WorldTrainConfig {
        model: WorldModelConfig::new(
            WorldScale::TinyTest,
            [32, 32],
            2,
            WorldActionConfig::Discrete { num_actions: 9 },
        )
        .with_latent_channels(4),
        augment: SequenceAugmentConfig { hsv: [0.05, 0.0, 0.0], flip_lr: 0.0, flip_action_map: None },
        ..WorldTrainConfig::default()
    };
    assert!(WorldTrainer::new_latent(latent_hsv_cfg, vae, ds, None).is_err());
}

#[test]
fn cache_ram_and_sequence_augment_with_flip_action_map_and_serde_compat() {
    let dir = TestDir::new("world-ram-aug");
    let ds = synth_arena_dataset(2, 6, [32, 32], 707, true);

    // 1. Serde backwards compatibility for legacy JSON omitting `cache_ram` and `augment`.
    let legacy: WorldTrainConfig = serde_json::from_str(r#"{"epochs": 3}"#).unwrap();
    assert!(!legacy.cache_ram);
    assert_eq!(legacy.augment, SequenceAugmentConfig::default());

    let flip_perm = vec![0, 1, 2, 4, 3, 6, 5, 8, 7];
    let aug_cfg = SequenceAugmentConfig {
        hsv: [0.05, 0.1, 0.1],
        flip_lr: 0.5,
        flip_action_map: Some(FlipActionMap::Discrete { perm: flip_perm.clone() }),
    };

    // Validation rejects invalid augment configs (missing flip_action_map, bad perm, negative hsv).
    let base_model = WorldModelConfig::new(
        WorldScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 9 },
    );
    assert!(
        WorldTrainConfig {
            model: base_model.clone(),
            augment: SequenceAugmentConfig { hsv: [0.0; 3], flip_lr: 0.5, flip_action_map: None },
            ..WorldTrainConfig::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        WorldTrainConfig {
            model: base_model.clone(),
            augment: SequenceAugmentConfig { hsv: [-0.1, 0.0, 0.0], flip_lr: 0.0, flip_action_map: None },
            ..WorldTrainConfig::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        WorldTrainConfig {
            model: base_model.clone(),
            augment: SequenceAugmentConfig {
                hsv: [0.0; 3],
                flip_lr: 0.5,
                flip_action_map: Some(FlipActionMap::Discrete { perm: vec![0, 1] }),
            },
            ..WorldTrainConfig::default()
        }
        .validate()
        .is_err()
    );

    // 2. `cache_ram = true` produces bit-identical weights to `cache_ram = false`.
    let no_ram_cfg = WorldTrainConfig {
        model: base_model.clone(),
        epochs: 2,
        batch_size: 4,
        lr0: 1e-3,
        warmup_iters: 1,
        use_ema: true,
        seed: 91,
        device: Device::Cpu,
        eval_every: 0,
        cache_ram: false,
        ..WorldTrainConfig::default()
    };
    let ram_cfg = WorldTrainConfig { cache_ram: true, ..no_ram_cfg.clone() };
    let mut tr_no_ram = WorldTrainer::new(no_ram_cfg, ds.clone(), None).unwrap();
    tr_no_ram.train().unwrap();
    let mut tr_ram = WorldTrainer::new(ram_cfg.clone(), ds.clone(), None).unwrap();
    tr_ram.train().unwrap();
    assert_eq!(
        state_bits(tr_ram.model()),
        state_bits(tr_no_ram.model()),
        "cache_ram=true must be bit-identical to cache_ram=false"
    );

    // 3. `cache_ram = true` + `SequenceAugmentConfig` (HSV + horizontal flip with FlipActionMap)
    //    trains cleanly, changes weights vs un-augmented training, validates on un-augmented val_ds,
    //    and resumes bit-exactly even when `cache_ram` is toggled.
    let full_aug_cfg = WorldTrainConfig {
        augment: aug_cfg.clone(),
        eval_every: 2,
        eval_episodes: 1,
        eval_horizon: 2,
        ..ram_cfg.clone()
    };
    // JSON round-trip preserves both `cache_ram` and `augment`.
    let json = serde_json::to_string(&full_aug_cfg).unwrap();
    let decoded: WorldTrainConfig = serde_json::from_str(&json).unwrap();
    assert!(decoded.cache_ram);
    assert_eq!(decoded.augment, aug_cfg);

    let mut tr_aug_ref = WorldTrainer::new(full_aug_cfg.clone(), ds.clone(), Some(ds.clone())).unwrap();
    let aug_sum = tr_aug_ref.train().unwrap();
    assert_eq!(aug_sum.epochs_completed, 2);
    assert!(aug_sum.final_train_loss.total.is_finite());
    assert!(aug_sum.best_val_psnr.is_some_and(f32::is_finite));
    assert_ne!(
        state_bits(tr_aug_ref.model()),
        state_bits(tr_ram.model()),
        "active SequenceAugmentConfig must actually transform training batches"
    );

    // Split run with `cache_ram = false` on epoch 1 -> resume with `cache_ram = true` on epoch 2.
    let split_dir = dir.join("aug-resume");
    let part1_cfg = WorldTrainConfig {
        cache_ram: false,
        save_dir: Some(split_dir.clone()),
        eval_every: 0,
        ..full_aug_cfg.clone()
    };
    let stop = Arc::new(AtomicBool::new(false));
    let stop_cb = stop.clone();
    let mut t1 = WorldTrainer::new(part1_cfg, ds.clone(), None)
        .unwrap()
        .with_stop_flag(stop)
        .with_event_callback(move |ev| {
            if let WorldEvent::Epoch(ep) = ev
                && ep.epoch == 1
            {
                stop_cb.store(true, Ordering::Release);
            }
        });
    t1.train().unwrap();
    let ckpt = split_dir.join("weights/last.folo");

    // Resuming with changed `augment` must be rejected; toggling `cache_ram` is allowed and bit-exact.
    let bad_aug_resume =
        WorldTrainConfig { augment: SequenceAugmentConfig::default(), ..full_aug_cfg.clone() };
    assert!(WorldTrainer::resume(&ckpt, bad_aug_resume, ds.clone(), None).is_err());

    let mut t2 = WorldTrainer::resume(
        &ckpt,
        WorldTrainConfig { eval_every: 0, cache_ram: true, ..full_aug_cfg },
        ds.clone(),
        None,
    )
    .unwrap();
    t2.train().unwrap();
    assert_eq!(
        state_bits(t2.model()),
        state_bits(tr_aug_ref.model()),
        "resuming with augment + toggled cache_ram must be bit-exact"
    );

    // 4. Horizontal flip with FlipActionMap also works cleanly in latent pre-encoded training.
    let vae = tiny_vae_d4c4(44);
    let latent_flip_cfg = WorldTrainConfig {
        model: base_model.with_latent_channels(4),
        epochs: 2,
        batch_size: 4,
        lr0: 1e-3,
        warmup_iters: 1,
        use_ema: true,
        seed: 51,
        device: Device::Cpu,
        eval_every: 0,
        augment: SequenceAugmentConfig {
            hsv: [0.0; 3],
            flip_lr: 0.5,
            flip_action_map: Some(FlipActionMap::Discrete { perm: flip_perm }),
        },
        ..WorldTrainConfig::default()
    };
    let mut tr_lat_flip = WorldTrainer::new_latent(latent_flip_cfg, vae, ds, None).unwrap();
    assert!(tr_lat_flip.latent_cache().unwrap().has_flipped());
    let lf_sum = tr_lat_flip.train().unwrap();
    assert_eq!(lf_sum.epochs_completed, 2);
    assert!(lf_sum.final_train_loss.total.is_finite());
}

#[test]
fn latent_cache_resume_and_step_batch_reject_mismatched_vae_and_rgb_inputs() {
    let ds = synth_arena_dataset(6, 8, [32, 32], 77, false);
    let vae_a = tiny_vae_d4c4(10);
    let mut vae_scaled = vae_a.clone_weights().unwrap();
    vae_scaled.set_latent_scale(2.0).unwrap();
    let vae_other = tiny_vae_d4c4(20);

    let cache = Arc::new(LatentEpisodeCache::build(&*ds, &vae_a, [32, 32], 4).unwrap());
    let model_cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::from_action_space(ds.action_space()).unwrap(),
    )
    .with_latent_channels(4);
    let base_cfg = WorldTrainConfig {
        model: model_cfg.clone(),
        epochs: 1,
        batch_size: 2,
        lr0: 1e-3,
        warmup_iters: 1,
        use_ema: false,
        seed: 5,
        device: Device::Cpu,
        eval_every: 0,
        ..WorldTrainConfig::default()
    };

    // Swapping latent_scale or VAE weights on an existing cache must fail immediately.
    assert!(
        WorldTrainer::new_latent_from_cache(
            base_cfg.clone(),
            vae_scaled.clone_weights().unwrap(),
            cache.clone(),
            None
        )
        .is_err(),
        "new_latent_from_cache must reject VAE with different latent_scale"
    );
    assert!(
        WorldTrainer::new_latent_from_cache(
            base_cfg.clone(),
            vae_other.clone_weights().unwrap(),
            cache.clone(),
            None
        )
        .is_err(),
        "new_latent_from_cache must reject VAE with different weights"
    );

    // Save a latent checkpoint and verify resume_latent rejects changed latent_scale or swapped weights.
    let tmp = TestDir::new("latent-vae-fp");
    let mut tr = WorldTrainer::new_latent_from_cache(
        WorldTrainConfig { save_dir: Some(tmp.path().to_path_buf()), ..base_cfg.clone() },
        vae_a.clone_weights().unwrap(),
        cache,
        None,
    )
    .unwrap();
    tr.train().unwrap();
    let ckpt = tmp.path().join("weights/last.folo");

    let resume_cfg = WorldTrainConfig { epochs: 2, ..base_cfg.clone() };
    assert!(
        WorldTrainer::resume_latent(&ckpt, resume_cfg.clone(), vae_scaled, ds.clone(), None).is_err(),
        "resume_latent must reject VAE with different latent_scale"
    );
    assert!(
        WorldTrainer::resume_latent(&ckpt, resume_cfg, vae_other, ds.clone(), None).is_err(),
        "resume_latent must reject VAE with different weights"
    );

    // Passing a 32x32 RGB-sized batch into a latent trainer expecting 8x8 latents must fail cleanly.
    let rgb_loader = folo_data::world::SequenceLoader::new(
        ds,
        folo_data::world::SequenceLoaderConfig {
            batch_size: 2,
            context_len: 2,
            rollout_len: 1,
            size: [32, 32],
            seed: 5,
            ..folo_data::world::SequenceLoaderConfig::default()
        },
    )
    .unwrap();
    let rgb_batch = rgb_loader.epoch(0).next().unwrap().unwrap();
    assert!(
        tr.step_batch(&rgb_batch).is_err(),
        "step_batch on latent trainer must reject pixel-resolution [32, 32] batch"
    );
}
