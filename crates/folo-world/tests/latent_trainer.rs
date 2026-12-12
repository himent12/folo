//! Integration tests for latent-space [`WorldTrainer`], [`LatentEpisodeCache`], RAM frame caching
//! (`WorldTrainConfig::cache_ram`), and sequence augmentation (`FlipActionMap`).

#[path = "common/mod.rs"]
mod common;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use common::{assert_slice_close, bits, record_env_dataset};
use folo_api::WorldEvent;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::Split;
use folo_data::world::{
    Action, FlipActionMap, SequenceAugmentConfig, SequenceLoader, SequenceLoaderConfig, WorldDataset,
};
use folo_nn::Module;
use folo_test_support::TestDir;
use folo_world::{
    FlowObjectiveConfig, LatentEpisodeCache, OdeSolver, RolloutEngine, SampleConfig, SpatialCodec,
    WorldActionConfig, WorldModel, WorldModelConfig, WorldScale, WorldTrainConfig, WorldTrainer, WorldVae,
    WorldVaeConfig, load_world_weights,
};

fn state_bits(m: &dyn Module) -> Vec<(String, Vec<u32>)> {
    m.named_tensors().into_iter().map(|nt| (nt.name, bits(&nt.tensor))).collect()
}

fn image_to_rgb01(img: &folo_data::Image, flip_lr: bool) -> Tensor {
    let (w, h) = (img.width as usize, img.height as usize);
    let (plane, mut buf) = (w * h, vec![0.0f32; 3 * w * h]);
    for y in 0..h {
        for x in 0..w {
            let (src, dst) = ((y * w + x) * 3, y * w + if flip_lr { w - 1 - x } else { x });
            for c in 0..3 {
                buf[c * plane + dst] = img.data[src + c] as f32 / 255.0;
            }
        }
    }
    Tensor::from_vec(buf, [1, 3, h, w]).unwrap()
}

fn tiny_vae_d4c4(seed: u64) -> WorldVae {
    let vae = WorldVae::new(
        WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4).with_latent_scale(0.5),
        &mut Rng::seed(seed),
    )
    .unwrap();
    vae.eval();
    vae
}

#[test]
fn latent_episode_cache_matches_direct_encode_and_flipped_parity() {
    let ds = record_env_dataset("arena", 32, 2, 5, 101, Split::Train);
    let vae = tiny_vae_d4c4(77);
    assert!(LatentEpisodeCache::build(ds.as_ref(), &vae, [32, 32], 0).is_err());
    assert!(LatentEpisodeCache::build(ds.as_ref(), &vae, [30, 32], 4).is_err());

    let cache = LatentEpisodeCache::build_with_flip(ds.as_ref(), &vae, [32, 32], 3, true).unwrap();
    assert_eq!(
        (
            cache.len(),
            cache.is_empty(),
            cache.total_frames(),
            cache.latent_channels(),
            cache.latent_hw(),
            cache.image_size(),
            cache.downsample()
        ),
        (2, false, 12, 4, [8, 8], [32, 32], 4)
    );
    assert!(
        cache.has_flipped()
            && cache.has_rewards()
            && cache.has_dones()
            && cache.memory_bytes() == 12 * 4 * 64 * size_of::<f32>() * 2
    );

    let _ng = no_grad();
    for ep in 0..ds.len() {
        for fi in 0..ds.episode_len(ep) {
            let img = ds.get_frame(ep, fi).unwrap();
            let direct = vae
                .encode(&image_to_rgb01(&img, false))
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .to_vec::<f32>()
                .unwrap();
            let cached = cache.frame_tensor(ep, fi, Device::Cpu).unwrap();
            assert_eq!(cached.dims(), [1, 4, 8, 8]);
            assert_slice_close(&cached.to_vec::<f32>().unwrap(), &direct, 1e-5, 1e-5, "cached");
            let direct_f = vae
                .encode(&image_to_rgb01(&img, true))
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .to_vec::<f32>()
                .unwrap();
            assert_slice_close(cache.flipped_frame_slice(ep, fi).unwrap(), &direct_f, 1e-5, 1e-5, "flipped");
        }
    }
}

#[test]
fn latent_world_trainer_converges_validates_and_resumes_bit_exactly() {
    let dir = TestDir::new("world-latent-all");
    let train_ds = record_env_dataset("arena", 32, 3, 8, 202, Split::Train);
    let val_ds = record_env_dataset("arena", 32, 1, 6, 303, Split::Train);
    let vae = tiny_vae_d4c4(19);

    let mcfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 9 },
    )
    .with_latent_channels(4)
    .with_reward_done(true);
    let tcfg = WorldTrainConfig {
        model: mcfg,
        flow: FlowObjectiveConfig {
            context_noise_prob: 0.15,
            cfg_drop_prob: 0.1,
            t_zero_prob: 0.25,
            ..Default::default()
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
        save_dir: Some(dir.join("conv")),
        ..WorldTrainConfig::default()
    };
    let (losses, psnrs) = (Arc::new(Mutex::new(Vec::new())), Arc::new(Mutex::new(Vec::new())));
    let (lcb, pcb) = (losses.clone(), psnrs.clone());
    let mut tr = WorldTrainer::new_latent(tcfg, vae, train_ds, Some(val_ds.clone()))
        .unwrap()
        .with_event_callback(move |ev| {
            if let WorldEvent::Epoch(ep) = ev {
                lcb.lock().unwrap().push(ep.train_loss.total);
                if let Some(p) = ep.val_psnr_1step {
                    pcb.lock().unwrap().push(p);
                }
            }
        });
    assert!(tr.vae().is_some() && tr.latent_cache().unwrap().len() == 3);
    let sum = tr.train().unwrap();
    let lv = losses.lock().unwrap();
    assert!(
        sum.epochs_completed == 6
            && !sum.stopped
            && lv[5] < lv[0] * 0.85
            && psnrs.lock().unwrap().len() == 2
            && sum.best_val_psnr.is_some_and(|p| p > 0.0)
    );
    let (lf, lm) = load_world_weights(dir.join("conv/weights/best.folo")).unwrap();
    assert!(lm.model.latent_space && lm.model.latent_channels == 4 && lf.config().latent_space);
    let mut eng =
        RolloutEngine::new(tr.into_latent_model().unwrap(), SampleConfig::new(OdeSolver::Euler, 2), 99)
            .unwrap();
    eng.reset_frames(&val_ds.episodes[0].frames[..2], Some(99)).unwrap();
    let st = eng.step(&Action::Discrete(2)).unwrap();
    assert!(
        st.frame.dims() == [1, 3, 32, 32]
            && st.raw_latent.dims() == [1, 4, 8, 8]
            && st.frame_image_checked().unwrap().is_some()
    );

    // Bit-exact latent resume across SF, BPTT+AMP, and BPTT+SF+AMP.
    let rds = record_env_dataset("arena", 32, 2, 7, 505, Split::Train);
    let rvae = tiny_vae_d4c4(88);
    let cache = Arc::new(LatentEpisodeCache::build(rds.as_ref(), &rvae, [32, 32], 4).unwrap());
    for (tag, mem_ch, bptt, sf_prob, amp) in [
        ("sf", 0usize, 1usize, 0.5f32, false),
        ("bptt_amp", 8, 2, 0.0, true),
        ("bptt_sf_amp", 8, 2, 0.5, true),
    ] {
        let cfg = WorldTrainConfig {
            model: WorldModelConfig::new(
                WorldScale::TinyTest,
                [32, 32],
                2,
                WorldActionConfig::Discrete { num_actions: 9 },
            )
            .with_latent_channels(4)
            .with_memory_channels(mem_ch)
            .with_reward_done(true),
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
        let mut ref_tr = WorldTrainer::new_latent_from_cache(
            cfg.clone(),
            rvae.clone_weights().unwrap(),
            cache.clone(),
            None,
        )
        .unwrap();
        let rsum = ref_tr.train().unwrap();
        let (wl, we) = (state_bits(ref_tr.model()), state_bits(ref_tr.ema_model().unwrap()));

        let rdir = dir.join(format!("lat-{tag}"));
        let stop = Arc::new(AtomicBool::new(false));
        let scb = stop.clone();
        let s1 = WorldTrainer::new_latent(
            WorldTrainConfig { save_dir: Some(rdir.clone()), ..cfg.clone() },
            rvae.clone_weights().unwrap(),
            rds.clone(),
            None,
        )
        .unwrap()
        .with_stop_flag(stop)
        .with_event_callback(move |ev| {
            if let WorldEvent::Epoch(ep) = ev
                && ep.epoch == 1
            {
                scb.store(true, Ordering::Release);
            }
        })
        .train()
        .unwrap();
        assert!(s1.epochs_completed == 1 && s1.stopped);
        let ckpt = rdir.join("weights/last.folo");
        assert!(WorldTrainer::resume(&ckpt, cfg.clone(), rds.clone(), None).is_err());
        let mut t2 =
            WorldTrainer::resume_latent(&ckpt, cfg, rvae.clone_weights().unwrap(), rds.clone(), None)
                .unwrap();
        let s2 = t2.train().unwrap();
        assert_eq!(
            (
                s2.epochs_completed,
                s2.steps_completed,
                state_bits(t2.model()),
                state_bits(t2.ema_model().unwrap())
            ),
            (2, rsum.steps_completed, wl, we),
            "{tag}"
        );
    }

    // Guardrails: pixel model & HSV jitter rejected in latent mode.
    let pmodel = WorldModelConfig::new(
        WorldScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 9 },
    );
    assert!(
        WorldTrainer::new_latent(
            WorldTrainConfig { model: pmodel.clone(), ..Default::default() },
            rvae.clone_weights().unwrap(),
            rds.clone(),
            None
        )
        .is_err()
    );
    assert!(
        WorldTrainer::new_latent(
            WorldTrainConfig {
                model: pmodel.with_latent_channels(4),
                augment: SequenceAugmentConfig { hsv: [0.05, 0.0, 0.0], flip_lr: 0.0, flip_action_map: None },
                ..Default::default()
            },
            rvae,
            rds,
            None
        )
        .is_err()
    );
}

#[test]
fn cache_ram_augment_flip_action_map_and_vae_fingerprint_guards() {
    let dir = TestDir::new("world-ram-aug-fp");
    let ds = record_env_dataset("arena", 32, 2, 6, 707, Split::Train);

    let legacy: WorldTrainConfig = serde_json::from_str(r#"{"epochs":3}"#).unwrap();
    assert!(!legacy.cache_ram && legacy.augment == SequenceAugmentConfig::default());

    let flip_perm = vec![0, 1, 2, 4, 3, 6, 5, 8, 7];
    let aug_cfg = SequenceAugmentConfig {
        hsv: [0.05, 0.1, 0.1],
        flip_lr: 0.5,
        flip_action_map: Some(FlipActionMap::Discrete { perm: flip_perm.clone() }),
    };
    let base_model = WorldModelConfig::new(
        WorldScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 9 },
    );
    for bad_aug in [
        SequenceAugmentConfig { hsv: [0.0; 3], flip_lr: 0.5, flip_action_map: None },
        SequenceAugmentConfig { hsv: [-0.1, 0.0, 0.0], flip_lr: 0.0, flip_action_map: None },
        SequenceAugmentConfig {
            hsv: [0.0; 3],
            flip_lr: 0.5,
            flip_action_map: Some(FlipActionMap::Discrete { perm: vec![0, 1] }),
        },
    ] {
        assert!(
            WorldTrainConfig { model: base_model.clone(), augment: bad_aug, ..Default::default() }
                .validate()
                .is_err()
        );
    }

    // cache_ram=true bit-identical to cache_ram=false.
    let no_ram = WorldTrainConfig {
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
        ..Default::default()
    };
    let ram = WorldTrainConfig { cache_ram: true, ..no_ram.clone() };
    let (mut t_no, mut t_ram) = (
        WorldTrainer::new(no_ram, ds.clone(), None).unwrap(),
        WorldTrainer::new(ram.clone(), ds.clone(), None).unwrap(),
    );
    t_no.train().unwrap();
    t_ram.train().unwrap();
    assert_eq!(state_bits(t_ram.model()), state_bits(t_no.model()));

    // Augment + cache_ram serde roundtrip, active transformation, and resume with toggled cache_ram.
    let full_aug = WorldTrainConfig {
        augment: aug_cfg.clone(),
        eval_every: 2,
        eval_episodes: 1,
        eval_horizon: 2,
        ..ram
    };
    let dec: WorldTrainConfig = serde_json::from_str(&serde_json::to_string(&full_aug).unwrap()).unwrap();
    assert!(dec.cache_ram && dec.augment == aug_cfg);
    let mut t_aug = WorldTrainer::new(full_aug.clone(), ds.clone(), Some(ds.clone())).unwrap();
    let asum = t_aug.train().unwrap();
    assert!(
        asum.epochs_completed == 2
            && asum.best_val_psnr.is_some_and(f32::is_finite)
            && state_bits(t_aug.model()) != state_bits(t_ram.model())
    );

    let sdir = dir.join("aug-res");
    let stop = Arc::new(AtomicBool::new(false));
    let scb = stop.clone();
    WorldTrainer::new(
        WorldTrainConfig {
            cache_ram: false,
            save_dir: Some(sdir.clone()),
            eval_every: 0,
            ..full_aug.clone()
        },
        ds.clone(),
        None,
    )
    .unwrap()
    .with_stop_flag(stop)
    .with_event_callback(move |ev| {
        if let WorldEvent::Epoch(ep) = ev
            && ep.epoch == 1
        {
            scb.store(true, Ordering::Release);
        }
    })
    .train()
    .unwrap();
    let ckpt = sdir.join("weights/last.folo");
    assert!(
        WorldTrainer::resume(
            &ckpt,
            WorldTrainConfig { augment: SequenceAugmentConfig::default(), ..full_aug.clone() },
            ds.clone(),
            None
        )
        .is_err()
    );
    let mut t2 = WorldTrainer::resume(
        &ckpt,
        WorldTrainConfig { eval_every: 0, cache_ram: true, ..full_aug },
        ds.clone(),
        None,
    )
    .unwrap();
    t2.train().unwrap();
    assert_eq!(state_bits(t2.model()), state_bits(t_aug.model()));

    // Latent horizontal flip + VAE fingerprint mismatch & RGB step_batch rejection.
    let vae_a = tiny_vae_d4c4(10);
    let mut vae_scaled = vae_a.clone_weights().unwrap();
    vae_scaled.set_latent_scale(2.0).unwrap();
    let vae_other = tiny_vae_d4c4(20);
    let mut t_lf = WorldTrainer::new_latent(
        WorldTrainConfig {
            model: base_model.clone().with_latent_channels(4),
            epochs: 1,
            batch_size: 4,
            lr0: 1e-3,
            warmup_iters: 1,
            use_ema: false,
            seed: 51,
            device: Device::Cpu,
            eval_every: 0,
            save_dir: Some(dir.join("fp")),
            augment: SequenceAugmentConfig {
                hsv: [0.0; 3],
                flip_lr: 0.5,
                flip_action_map: Some(FlipActionMap::Discrete { perm: flip_perm }),
            },
            ..Default::default()
        },
        vae_a.clone_weights().unwrap(),
        ds.clone(),
        None,
    )
    .unwrap();
    assert!(t_lf.latent_cache().unwrap().has_flipped());
    assert!(t_lf.train().unwrap().final_train_loss.total.is_finite());

    let cache = Arc::new(LatentEpisodeCache::build(ds.as_ref(), &vae_a, [32, 32], 4).unwrap());
    let fcfg = WorldTrainConfig {
        model: base_model.with_latent_channels(4),
        epochs: 1,
        batch_size: 2,
        lr0: 1e-3,
        warmup_iters: 1,
        use_ema: false,
        seed: 5,
        device: Device::Cpu,
        eval_every: 0,
        ..Default::default()
    };
    assert!(
        WorldTrainer::new_latent_from_cache(
            fcfg.clone(),
            vae_scaled.clone_weights().unwrap(),
            cache.clone(),
            None
        )
        .is_err()
    );
    assert!(
        WorldTrainer::new_latent_from_cache(fcfg.clone(), vae_other.clone_weights().unwrap(), cache, None)
            .is_err()
    );
    let fckpt = dir.join("fp/weights/last.folo");
    assert!(
        WorldTrainer::resume_latent(
            &fckpt,
            WorldTrainConfig { epochs: 2, ..fcfg.clone() },
            vae_scaled,
            ds.clone(),
            None
        )
        .is_err()
    );
    assert!(
        WorldTrainer::resume_latent(
            &fckpt,
            WorldTrainConfig { epochs: 2, ..fcfg },
            vae_other,
            ds.clone(),
            None
        )
        .is_err()
    );
    let rgb_batch = SequenceLoader::new(
        ds,
        SequenceLoaderConfig {
            batch_size: 2,
            context_len: 2,
            rollout_len: 1,
            size: [32, 32],
            seed: 5,
            ..Default::default()
        },
    )
    .unwrap()
    .epoch(0)
    .next()
    .unwrap()
    .unwrap();
    assert!(t_lf.step_batch(&rgb_batch).is_err());
}
