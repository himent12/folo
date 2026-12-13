//! Integration tests for BPTT Self-Forcing (`bptt_steps > 1 && self_forcing_prob > 0.0`):
//! warmup gating, pixel (F32 & AMP) + latent bit-exact resume, legacy pre-PR checkpoint compat,
//! and GPU F16 AMP smoke tests.

use folo_test_support::TestDir;
use folo_world::{FlowObjectiveConfig, WorldTrainConfig, WorldTrainer};

use super::common::{
    gpu_f16, rewrite_ckpt_train_json, state_bits, stop_after_epoch, synth_disc_dataset, tiny_cfg,
    tiny_train_cfg, tiny_vae_eval, verify_bit_exact_resume,
};

#[test]
fn bptt_self_forcing_warmup_gate_pixel_and_latent_bit_exact_resume() {
    let dir = TestDir::new("world-bptt-sf");
    let ds16 = synth_disc_dataset(16, &[8, 8], true);
    let m16 = tiny_cfg(16, 2, 3).with_memory_channels(8).with_reward_done(true);

    // 1. Warmup gate: inactive when step_count < warmup_iters.
    let w_off = WorldTrainConfig {
        model: m16.clone(),
        lr0: 1e-3,
        warmup_iters: 100,
        bptt_steps: 3,
        seed: 71,
        ..tiny_train_cfg(16, 2, 3, 1)
    };
    let (mut tw0, mut tw1) = (
        WorldTrainer::new(w_off.clone(), ds16.clone(), None).unwrap(),
        WorldTrainer::new(WorldTrainConfig { self_forcing_prob: 0.75, ..w_off }, ds16.clone(), None).unwrap(),
    );
    assert_eq!(
        (tw1.train().unwrap().final_train_loss.total.to_bits(), state_bits(tw1.model())),
        (tw0.train().unwrap().final_train_loss.total.to_bits(), state_bits(tw0.model()))
    );

    // 2. Pixel (F32 + AMP) & Latent BPTT Self-Forcing activation + bit-exact resume.
    let ds32 = synth_disc_dataset(32, &[8, 8], true);
    let vae = tiny_vae_eval(4, 4, 0.5, 31);

    for (tag, latent, amp) in [("px_f32", false, false), ("px_amp", false, true), ("lat_f32", true, false)] {
        let (ds, mcfg) = if latent {
            (
                ds32.clone(),
                tiny_cfg(32, 2, 3).with_latent_channels(4).with_memory_channels(8).with_reward_done(true),
            )
        } else {
            (ds16.clone(), m16.clone())
        };
        let cfg_off = WorldTrainConfig {
            model: mcfg,
            flow: FlowObjectiveConfig { context_noise_prob: 0.15, cfg_drop_prob: 0.1, ..Default::default() },
            bptt_steps: 3,
            amp,
            seed: 73,
            ..tiny_train_cfg(16, 2, 3, 2)
        };
        let cfg_sf = WorldTrainConfig { self_forcing_prob: 0.75, ..cfg_off.clone() };
        let fl = verify_bit_exact_resume(&dir.join(tag), cfg_sf, ds.clone(), latent.then_some(&vae));
        if !amp {
            let mut off = if latent {
                WorldTrainer::new_latent(cfg_off, vae.clone_weights().unwrap(), ds, None).unwrap()
            } else {
                WorldTrainer::new(cfg_off, ds, None).unwrap()
            };
            off.train().unwrap();
            assert_ne!(fl, state_bits(off.model()), "{tag}");
        }
    }
}

#[test]
fn legacy_pre_pr_bptt_checkpoint_and_gpu_f16_amp_smoke() {
    let dir = TestDir::new("world-bptt-sf-legacy");
    let ds = synth_disc_dataset(16, &[8, 8], true);
    let tf_cfg = WorldTrainConfig {
        model: tiny_cfg(16, 2, 3).with_memory_channels(8).with_reward_done(true),
        flow: FlowObjectiveConfig { context_noise_prob: 0.15, cfg_drop_prob: 0.1, ..Default::default() },
        warmup_iters: 0,
        bptt_steps: 3,
        seed: 55,
        ..tiny_train_cfg(16, 2, 3, 3)
    };
    let mut ref_tf = WorldTrainer::new(tf_cfg.clone(), ds.clone(), None).unwrap();
    let stf = ref_tf.train().unwrap();
    let (wl, we) = (state_bits(ref_tf.model()), state_bits(ref_tf.ema_model().unwrap()));

    let ep1_dir = dir.join("ep1");
    assert_eq!(
        stop_after_epoch(
            WorldTrainer::new(
                WorldTrainConfig { save_dir: Some(ep1_dir.clone()), ..tf_cfg.clone() },
                ds.clone(),
                None
            )
            .unwrap(),
            1
        )
        .epochs_completed,
        1
    );

    let leg_ckpt = dir.join("legacy.folo");
    rewrite_ckpt_train_json(&ep1_dir.join("weights/last.folo"), &leg_ckpt, &tf_cfg, |j| {
        j.as_object_mut().unwrap().remove("bptt_self_forcing");
        j.as_object_mut().unwrap().insert("self_forcing_prob".into(), serde_json::Value::from(0.75f32));
    });

    let ep2_dir = dir.join("ep2");
    let lcfg = WorldTrainConfig { self_forcing_prob: 0.75, ..tf_cfg };
    assert_eq!(
        stop_after_epoch(
            WorldTrainer::resume(
                &leg_ckpt,
                WorldTrainConfig { save_dir: Some(ep2_dir.clone()), ..lcfg.clone() },
                ds.clone(),
                None
            )
            .unwrap(),
            2
        )
        .epochs_completed,
        2
    );
    let mut p3 = WorldTrainer::resume(ep2_dir.join("weights/last.folo"), lcfg, ds, None).unwrap();
    assert_eq!(
        (
            p3.train().unwrap().final_train_loss.total.to_bits(),
            state_bits(p3.model()),
            state_bits(p3.ema_model().unwrap())
        ),
        (stf.final_train_loss.total.to_bits(), wl, we)
    );

    // GPU F16 AMP BPTT Self-Forcing pixel (p=0.5) & latent (p=1.0) smoke.
    let Some(dev) = gpu_f16() else { return };
    for (latent, sf_p, seed) in [(false, 0.5f32, 101u64), (true, 1.0, 103)] {
        let size = if latent { 32 } else { 16 };
        let mut mcfg = tiny_cfg(size, 2, 3).with_memory_channels(8).with_reward_done(true);
        if latent {
            mcfg = mcfg.with_latent_channels(4);
        }
        let cfg = WorldTrainConfig {
            model: mcfg,
            lr0: 1e-3,
            warmup_iters: 0,
            bptt_steps: 3,
            self_forcing_prob: sf_p,
            amp: true,
            use_ema: false,
            seed,
            device: dev,
            ..tiny_train_cfg(size, 2, 3, 1)
        };
        let ds_g = synth_disc_dataset(size, &[8, 8], true);
        let mut tr = if latent {
            WorldTrainer::new_latent(cfg, tiny_vae_eval(4, 4, 0.5, 37), ds_g, None).unwrap()
        } else {
            WorldTrainer::new(cfg, ds_g, None).unwrap()
        };
        let before = state_bits(tr.model());
        assert!(tr.train().unwrap().final_train_loss.total.is_finite() && state_bits(tr.model()) != before);
    }
}
