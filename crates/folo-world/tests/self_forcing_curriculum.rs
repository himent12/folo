//! Integration tests for ramped and multi-step chained Self-Forcing curriculum in `WorldTrainer`:
//! config validation, legacy JSON/checkpoint compat, warmup gating, multi-step chaining (pixel &
//! latent, discrete & continuous), BPTT ramp, extended epochs, AMP, and GPU F16 AMP smoke tests.

#[path = "common/mod.rs"]
mod common;

use common::{
    assert_trainer_smoke, gpu_f16, state_bits, synth_cont_dataset, synth_disc_dataset, tiny_cfg,
    tiny_train_cfg, tiny_vae_eval, verify_bit_exact_resume, verify_legacy_ckpt_compat,
};
use folo_test_support::TestDir;
use folo_world::{WorldActionConfig, WorldModelConfig, WorldScale, WorldTrainConfig, WorldTrainer};

fn base_pixel_cfg(context_len: usize, action: WorldActionConfig) -> WorldTrainConfig {
    WorldTrainConfig {
        model: WorldModelConfig::new(WorldScale::TinyTest, [16, 16], context_len, action)
            .with_reward_done(true),
        self_forcing_prob: 0.8,
        ..tiny_train_cfg(16, context_len, 3, 3)
    }
}

#[test]
fn accumulation_and_bptt_errors_precede_invalid_ema_settings() {
    let mut config =
        WorldTrainConfig { grad_accum_steps: 0, bptt_steps: 0, use_ema: true, ..Default::default() };
    config.ema_power.t_0 = -1.0;
    for field in ["grad_accum_steps", "bptt_steps"] {
        assert!(
            matches!(config.validate(), Err(folo_world::WorldError::Invalid(msg)) if msg == format!("{field} must be >= 1"))
        );
        config.grad_accum_steps = 1;
    }
    config.bptt_steps = 1;
    assert!(matches!(config.validate(), Err(folo_world::WorldError::Nn(_))));
}

#[test]
fn config_validation_warmup_gate_and_legacy_checkpoint_compat() {
    let def = WorldTrainConfig::default();
    assert!((def.self_forcing_ramp_epochs, def.self_forcing_steps) == (0, 1) && def.validate().is_ok());
    let built = WorldTrainConfig::default().with_self_forcing_ramp_epochs(4).with_self_forcing_steps(2);
    assert!((built.self_forcing_ramp_epochs, built.self_forcing_steps) == (4, 2) && built.validate().is_ok());
    assert!(WorldTrainConfig::default().with_self_forcing_steps(0).validate().is_err());
    assert!(
        WorldTrainConfig::default().with_self_forcing_steps(def.model.context_len + 1).validate().is_err()
    );
    assert!(WorldTrainConfig::default().with_self_forcing_steps(def.model.context_len).validate().is_ok());
    let leg: WorldTrainConfig = serde_json::from_str("{}").unwrap();
    assert_eq!((leg.self_forcing_ramp_epochs, leg.self_forcing_steps, leg.self_forcing_prob), (0, 1, 0.0));

    // Warmup gate + legacy checkpoint without new fields.
    let dir = TestDir::new("world-sf-curriculum-compat");
    let ds = synth_disc_dataset(16, &[3, 8, 7], true);
    let w_off = WorldTrainConfig {
        epochs: 1,
        warmup_iters: 100,
        self_forcing_prob: 0.0,
        ..base_pixel_cfg(3, WorldActionConfig::Discrete { num_actions: 3 })
    };
    let w_on = WorldTrainConfig { self_forcing_prob: 1.0, ..w_off.clone() }
        .with_self_forcing_ramp_epochs(2)
        .with_self_forcing_steps(3);
    let (mut t0, mut t1) = (
        WorldTrainer::new(w_off, ds.clone(), None).unwrap(),
        WorldTrainer::new(w_on, ds.clone(), None).unwrap(),
    );
    assert_eq!(
        (t1.train().unwrap().final_train_loss.total.to_bits(), state_bits(t1.model())),
        (t0.train().unwrap().final_train_loss.total.to_bits(), state_bits(t0.model()))
    );

    let ref_cfg = WorldTrainConfig {
        epochs: 2,
        warmup_iters: 1,
        self_forcing_prob: 0.5,
        ..base_pixel_cfg(3, WorldActionConfig::Discrete { num_actions: 3 })
    };
    verify_legacy_ckpt_compat(
        dir.path(),
        ref_cfg.clone(),
        ds,
        |j| {
            let obj = j.as_object_mut().unwrap();
            obj.remove("self_forcing_ramp_epochs");
            obj.remove("self_forcing_steps");
        },
        vec![ref_cfg.clone().with_self_forcing_ramp_epochs(2), ref_cfg.with_self_forcing_steps(2)],
    );
}

#[test]
fn multistep_ramped_pixel_latent_bptt_extended_amp_and_gpu_smoke() {
    let dir = TestDir::new("world-sf-curriculum");
    let disc = synth_disc_dataset(16, &[3, 8, 7], true);
    let base_s1 = base_pixel_cfg(3, WorldActionConfig::Discrete { num_actions: 3 });

    let train_bits = |cfg| {
        let mut tr = WorldTrainer::new(cfg, disc.clone(), None).unwrap();
        let s = tr.train().unwrap();
        assert!(s.final_train_loss.total.is_finite());
        state_bits(tr.model())
    };
    let (b_off, b_imm, b_ramp) = (
        train_bits(WorldTrainConfig { self_forcing_prob: 0.0, ..base_s1.clone() }),
        train_bits(base_s1.clone()),
        train_bits(base_s1.clone().with_self_forcing_ramp_epochs(2)),
    );
    assert!(b_imm != b_off && b_ramp != b_off && b_ramp != b_imm);

    // Pixel 2-step ramped resume, 3-step discrete & continuous, extended epochs, CPU AMP 2-step resume.
    let (s2_live, _) = verify_bit_exact_resume(
        &dir.join("px-s2"),
        base_s1.clone().with_self_forcing_ramp_epochs(2).with_self_forcing_steps(2),
        disc.clone(),
        None,
    );
    assert_ne!(s2_live, b_ramp);
    assert_ne!(
        train_bits(base_s1.clone().with_self_forcing_ramp_epochs(1).with_self_forcing_steps(3)),
        s2_live
    );
    assert!(
        WorldTrainer::new(
            base_pixel_cfg(3, WorldActionConfig::Continuous { dim: 2 })
                .with_self_forcing_ramp_epochs(1)
                .with_self_forcing_steps(3),
            synth_cont_dataset(16, 2),
            None
        )
        .unwrap()
        .train()
        .unwrap()
        .final_train_loss
        .total
        .is_finite()
    );

    let ext_base = WorldTrainConfig { epochs: 2, ..base_s1.clone() }
        .with_self_forcing_ramp_epochs(2)
        .with_self_forcing_steps(2);
    let ep2_dir = dir.join("ep2");
    let s1 = WorldTrainer::new(
        WorldTrainConfig { save_dir: Some(ep2_dir.clone()), ..ext_base.clone() },
        disc.clone(),
        None,
    )
    .unwrap()
    .train()
    .unwrap();
    let ext_cfg = WorldTrainConfig { epochs: 3, ..ext_base };
    let (mut ea, mut eb) = (
        WorldTrainer::resume(ep2_dir.join("weights/last.folo"), ext_cfg.clone(), disc.clone(), None).unwrap(),
        WorldTrainer::resume(ep2_dir.join("weights/last.folo"), ext_cfg, disc.clone(), None).unwrap(),
    );
    let (sa, sb) = (ea.train().unwrap(), eb.train().unwrap());
    assert!(
        sa.epochs_completed == 3
            && sa.steps_completed > s1.steps_completed
            && sa.final_train_loss.total.to_bits() == sb.final_train_loss.total.to_bits()
            && state_bits(ea.model()) == state_bits(eb.model())
    );
    verify_bit_exact_resume(
        &dir.join("px-amp"),
        WorldTrainConfig { epochs: 2, amp: true, ..base_s1 }
            .with_self_forcing_ramp_epochs(1)
            .with_self_forcing_steps(2),
        disc.clone(),
        None,
    );

    // BPTT ramped SF resume.
    let bptt_imm = WorldTrainConfig {
        model: tiny_cfg(16, 2, 3).with_memory_channels(8).with_reward_done(true),
        bptt_steps: 3,
        self_forcing_prob: 0.9,
        seed: 79,
        ..base_pixel_cfg(2, WorldActionConfig::Discrete { num_actions: 3 })
    };
    let bptt_imm_bits = train_bits(bptt_imm.clone());
    assert_ne!(
        verify_bit_exact_resume(
            &dir.join("bptt-r"),
            bptt_imm.with_self_forcing_ramp_epochs(2),
            disc.clone(),
            None
        )
        .0,
        bptt_imm_bits
    );

    // Latent 1/2/3-step ramped SF + bit-exact resume.
    let (ds32, vae) = (synth_disc_dataset(32, &[3, 8, 7], true), tiny_vae_eval(4, 4, 0.5, 23));
    let base_lat = WorldTrainConfig {
        model: tiny_cfg(32, 3, 3).with_latent_channels(4).with_reward_done(true),
        self_forcing_prob: 0.85,
        seed: 61,
        ..base_pixel_cfg(3, WorldActionConfig::Discrete { num_actions: 3 })
    };
    let mut tl1 = WorldTrainer::new_latent(
        base_lat.clone().with_self_forcing_ramp_epochs(2),
        vae.clone_weights().unwrap(),
        ds32.clone(),
        None,
    )
    .unwrap();
    tl1.train().unwrap();
    let (lat_s2, _) = verify_bit_exact_resume(
        &dir.join("lat-s2"),
        base_lat.clone().with_self_forcing_ramp_epochs(2).with_self_forcing_steps(2),
        ds32.clone(),
        Some(&vae),
    );
    assert_ne!(lat_s2, state_bits(tl1.model()));
    let mut tl3 = WorldTrainer::new_latent(
        base_lat.with_self_forcing_ramp_epochs(1).with_self_forcing_steps(3),
        vae.clone_weights().unwrap(),
        ds32.clone(),
        None,
    )
    .unwrap();
    assert!(tl3.train().unwrap().final_train_loss.total.is_finite() && state_bits(tl3.model()) != lat_s2);

    // GPU F16 AMP 2-step pixel & latent smoke.
    let Some(dev) = gpu_f16() else { return };
    for (latent, seed) in [(false, 131u64), (true, 139)] {
        let mut cfg = WorldTrainConfig {
            epochs: 1,
            warmup_iters: 0,
            self_forcing_prob: 1.0,
            amp: true,
            use_ema: false,
            device: dev,
            seed,
            ..base_pixel_cfg(3, WorldActionConfig::Discrete { num_actions: 3 })
        }
        .with_self_forcing_steps(2);
        if latent {
            cfg.model = tiny_cfg(32, 3, 3).with_latent_channels(4).with_reward_done(true);
        }
        assert_trainer_smoke(cfg, if latent { ds32.clone() } else { disc.clone() }, latent.then_some(&vae));
    }
}
