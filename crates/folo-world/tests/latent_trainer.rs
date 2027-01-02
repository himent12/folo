//! Integration tests for latent-space [`WorldTrainer`], [`LatentEpisodeCache`], RAM frame caching
//! (`WorldTrainConfig::cache_ram`), and sequence augmentation (`FlipActionMap`).

#[path = "common/mod.rs"]
mod common;

use std::sync::{Arc, Mutex};

use common::{
    assert_all_err, assert_slice_close, euler, f32s, images_to_rgb01_tensor, record_env_dataset, rollout_e,
    seq_loader, state_bits, stop_after_epoch, tiny_cfg, tiny_train_cfg, tiny_vae_eval, train_state_bits,
    verify_bit_exact_resume,
};
use folo_api::WorldEvent;
use folo_core::{Device, no_grad};
use folo_data::Split;
use folo_data::world::{Action, FlipActionMap, SequenceAugmentConfig, WorldDataset};
use folo_test_support::TestDir;
use folo_world::{
    FlowObjectiveConfig, LatentEpisodeCache, SpatialCodec, WorldModel, WorldTrainConfig, WorldTrainer,
    load_world_weights,
};

#[test]
fn latent_episode_cache_and_latent_trainer_convergence_and_resume() {
    let mut cfb = WorldTrainConfig {
        model: tiny_cfg(32, 2, 9).with_latent_channels(3),
        eval_every: 0,
        ..tiny_train_cfg(32, 2, 9, 6)
    };
    cfb.sample = cfb.sample.with_color_feedback(true);
    assert!(cfb.validate().unwrap_err().to_string().contains("RGB pixel model"));

    let ds2 = record_env_dataset("arena", 32, 2, 5, 101, Split::Train);
    let vae_c = tiny_vae_eval(4, 4, 0.5, 77);
    assert!(
        LatentEpisodeCache::build(ds2.as_ref(), &vae_c, [32, 32], 0).is_err()
            && LatentEpisodeCache::build(ds2.as_ref(), &vae_c, [30, 32], 4).is_err()
    );
    let cache = LatentEpisodeCache::build_with_flip(ds2.as_ref(), &vae_c, [32, 32], 3, true).unwrap();
    assert_eq!(
        (cache.len(), cache.total_frames(), cache.latent_channels(), cache.latent_hw(), cache.has_flipped()),
        (2, 12, 4, [8, 8], true)
    );
    {
        let _ng = no_grad();
        let img = [ds2.get_frame(0, 0).unwrap()];
        assert_slice_close(
            &cache.frame_tensor(0, 0, Device::Cpu).unwrap().to_vec::<f32>().unwrap(),
            &f32s(&vae_c.encode(&images_to_rgb01_tensor(&img, false, Device::Cpu)).unwrap()),
            1e-5,
            1e-5,
            "cached",
        );
        assert_slice_close(
            cache.flipped_frame_slice(0, 0).unwrap(),
            &f32s(&vae_c.encode(&images_to_rgb01_tensor(&img, true, Device::Cpu)).unwrap()),
            1e-5,
            1e-5,
            "flipped",
        );
    }

    let dir = TestDir::new("world-latent-all");
    let train_ds = record_env_dataset("arena", 32, 3, 8, 202, Split::Train);
    let val_ds = record_env_dataset("arena", 32, 1, 6, 303, Split::Train);
    let vae = tiny_vae_eval(4, 4, 0.5, 19);
    let tcfg = WorldTrainConfig {
        model: tiny_cfg(32, 2, 9).with_latent_channels(4).with_reward_done(true),
        flow: FlowObjectiveConfig {
            context_noise_prob: 0.15,
            cfg_drop_prob: 0.1,
            t_zero_prob: 0.25,
            ..Default::default()
        },
        sample: euler(2),
        batch_size: 6,
        lr0: 3e-3,
        warmup_iters: 2,
        eval_every: 3,
        eval_episodes: 1,
        eval_horizon: 2,
        self_forcing_prob: 0.25,
        save_dir: Some(dir.join("conv")),
        ..tiny_train_cfg(32, 2, 9, 6)
    };
    let losses = Arc::new(Mutex::new(Vec::new()));
    let lcb = losses.clone();
    let mut tr = WorldTrainer::new_latent(tcfg, vae, train_ds, Some(val_ds.clone()))
        .unwrap()
        .with_event_callback(move |ev| {
            if let WorldEvent::Epoch(ep) = ev {
                lcb.lock().unwrap().push(ep.train_loss.total);
            }
        });
    let sum = tr.train().unwrap();
    let lv = losses.lock().unwrap();
    assert!(
        sum.epochs_completed == 6
            && !sum.stopped
            && lv[5] < lv[0] * 0.85
            && sum.best_val_psnr.is_some_and(|p| p > 0.0)
    );
    let (lf, lm) = load_world_weights(dir.join("conv/weights/best.folo")).unwrap();
    assert!(lm.model.latent_space && lm.model.latent_channels == 4 && lf.config().latent_space);
    let mut eng = rollout_e(tr.into_latent_model().unwrap(), euler(2), 99);
    eng.reset_frames(&val_ds.episodes[0].frames[..2], Some(99)).unwrap();
    let st = eng.step(&Action::Discrete(2)).unwrap();
    assert!(
        st.frame.dims() == [1, 3, 32, 32]
            && st.raw_latent.dims() == [1, 4, 8, 8]
            && st.frame_image_checked().unwrap().is_some()
    );

    // Bit-exact latent resume across SF and BPTT+SF+AMP + cache constructor parity.
    let rds = record_env_dataset("arena", 32, 2, 7, 505, Split::Train);
    let rvae = tiny_vae_eval(4, 4, 0.5, 88);
    let rcache = Arc::new(LatentEpisodeCache::build(rds.as_ref(), &rvae, [32, 32], 4).unwrap());
    for (tag, mem_ch, bptt, sf_prob, amp) in
        [("sf", 0usize, 1usize, 0.5f32, false), ("bptt_sf_amp", 8, 2, 0.5, true)]
    {
        let cfg = WorldTrainConfig {
            model: tiny_cfg(32, 2, 9)
                .with_latent_channels(4)
                .with_memory_channels(mem_ch)
                .with_reward_done(true),
            flow: FlowObjectiveConfig { context_noise_prob: 0.3, cfg_drop_prob: 0.1, ..Default::default() },
            sample: euler(2),
            lr0: 1e-3,
            bptt_steps: bptt,
            self_forcing_prob: sf_prob,
            amp,
            seed: 63,
            ..tiny_train_cfg(32, 2, 9, 2)
        };
        let (live, ckpt) =
            verify_bit_exact_resume(&dir.join(format!("lat-{tag}")), cfg.clone(), rds.clone(), Some(&rvae));
        assert!(WorldTrainer::resume(&ckpt, cfg.clone(), rds.clone(), None).is_err());
        if tag == "sf" {
            let mut from_cache =
                WorldTrainer::new_latent_from_cache(cfg, rvae.clone_weights().unwrap(), rcache.clone(), None)
                    .unwrap();
            from_cache.train().unwrap();
            assert_eq!(state_bits(from_cache.model()), live);
        }
    }

    let pmodel = tiny_cfg(32, 2, 9);
    assert_all_err(
        [
            WorldTrainConfig { model: pmodel.clone(), ..Default::default() },
            WorldTrainConfig {
                model: pmodel.with_latent_channels(4),
                augment: SequenceAugmentConfig { hsv: [0.05, 0.0, 0.0], ..Default::default() },
                ..Default::default()
            },
        ],
        |cfg| WorldTrainer::new_latent(cfg, rvae.clone_weights().unwrap(), rds.clone(), None),
    );
}

#[test]
fn cache_ram_augment_flip_action_map_and_vae_fingerprint_guards() {
    let dir = TestDir::new("world-ram-aug-fp");
    let ds = record_env_dataset("arena", 32, 2, 6, 707, Split::Train);
    let flip_perm = vec![0, 1, 2, 4, 3, 6, 5, 8, 7];
    let flip_aug = |hsv| SequenceAugmentConfig {
        hsv,
        flip_lr: 0.5,
        flip_action_map: Some(FlipActionMap::Discrete { perm: flip_perm.clone() }),
        ..Default::default()
    };
    let base_model = tiny_cfg(32, 2, 9);
    let no_ram = WorldTrainConfig {
        model: base_model.clone(),
        lr0: 1e-3,
        seed: 91,
        cache_ram: false,
        ..tiny_train_cfg(32, 2, 9, 2)
    };
    let ram = WorldTrainConfig { cache_ram: true, ..no_ram.clone() };
    let ram_bits = train_state_bits(ram.clone(), ds.clone(), None);
    assert_eq!(ram_bits, train_state_bits(no_ram, ds.clone(), None));

    let full_aug = WorldTrainConfig {
        augment: flip_aug([0.05, 0.1, 0.1]),
        eval_every: 2,
        eval_episodes: 1,
        eval_horizon: 2,
        ..ram
    };
    let mut t_aug = WorldTrainer::new(full_aug.clone(), ds.clone(), Some(ds.clone())).unwrap();
    let asum = t_aug.train().unwrap();
    assert!(
        asum.epochs_completed == 2
            && asum.best_val_psnr.is_some_and(f32::is_finite)
            && state_bits(t_aug.model()) != ram_bits
    );

    let sdir = dir.join("aug-res");
    stop_after_epoch(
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
        .unwrap(),
        1,
    );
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
    let vae_a = tiny_vae_eval(4, 4, 0.5, 10);
    let mut vae_scaled = vae_a.clone_weights().unwrap();
    vae_scaled.set_latent_scale(2.0).unwrap();
    let vae_other = tiny_vae_eval(4, 4, 0.5, 20);
    let fcfg = WorldTrainConfig {
        model: base_model.with_latent_channels(4),
        batch_size: 2,
        lr0: 1e-3,
        use_ema: false,
        seed: 5,
        ..tiny_train_cfg(32, 2, 9, 1)
    };
    let mut t_lf = WorldTrainer::new_latent(
        WorldTrainConfig {
            batch_size: 4,
            seed: 51,
            save_dir: Some(dir.join("fp")),
            augment: flip_aug([0.0; 3]),
            ..fcfg.clone()
        },
        vae_a.clone_weights().unwrap(),
        ds.clone(),
        None,
    )
    .unwrap();
    assert!(
        t_lf.latent_cache().unwrap().has_flipped()
            && t_lf.train().unwrap().final_train_loss.total.is_finite()
    );

    let cache = Arc::new(LatentEpisodeCache::build(ds.as_ref(), &vae_a, [32, 32], 4).unwrap());
    let fckpt = dir.join("fp/weights/last.folo");
    for (bad_vae, check_fp) in [(&vae_scaled, false), (&vae_other, true)] {
        let e = WorldTrainer::new_latent_from_cache(
            fcfg.clone(),
            bad_vae.clone_weights().unwrap(),
            cache.clone(),
            None,
        )
        .err()
        .unwrap();
        assert!(
            (!check_fp || e.to_string().contains("fingerprint mismatch"))
                && WorldTrainer::resume_latent(
                    &fckpt,
                    WorldTrainConfig { epochs: 2, ..fcfg.clone() },
                    bad_vae.clone_weights().unwrap(),
                    ds.clone(),
                    None
                )
                .is_err()
        );
    }
    assert!(t_lf.step_batch(&seq_loader(ds, 2, 2, [32, 32]).epoch(0).next().unwrap().unwrap()).is_err());
}
