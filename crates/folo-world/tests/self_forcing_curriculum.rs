//! Integration tests for ramped and multi-step chained Self-Forcing curriculum in `WorldTrainer`:
//! config validation, legacy JSON/checkpoint compat, warmup gating, multi-step chaining (pixel &
//! latent, discrete & continuous), BPTT ramp, extended epochs, AMP, and GPU F16 AMP smoke tests.

#[path = "common/mod.rs"]
mod common;

use common::{
    assert_trainer_smoke, assert_warmup_gates_sf, gpu_f16, synth_cont_dataset, synth_disc_dataset, tiny_cfg,
    tiny_train_cfg, tiny_vae_eval, train_state_bits, verify_bit_exact_resume, verify_legacy_ckpt_compat,
};
use folo_test_support::TestDir;
use folo_world::{WorldActionConfig, WorldModelConfig, WorldScale, WorldTrainConfig};

fn disc_cfg(context_len: usize) -> WorldTrainConfig {
    WorldTrainConfig {
        model: tiny_cfg(16, context_len, 3).with_reward_done(true),
        self_forcing_prob: 0.8,
        ..tiny_train_cfg(16, context_len, 3, 3)
    }
}

#[test]
fn self_forcing_curriculum_validation_warmup_compat_and_multistep_resume() {
    let mut bad =
        WorldTrainConfig { grad_accum_steps: 0, bptt_steps: 0, use_ema: true, ..Default::default() };
    bad.ema_power.t_0 = -1.0;
    assert!(
        matches!(bad.validate(), Err(folo_world::WorldError::Invalid(m)) if m == "grad_accum_steps must be >= 1")
    );
    bad.grad_accum_steps = 1;
    assert!(
        matches!(bad.validate(), Err(folo_world::WorldError::Invalid(m)) if m == "bptt_steps must be >= 1")
    );
    bad.bptt_steps = 1;
    assert!(matches!(bad.validate(), Err(folo_world::WorldError::Nn(_))));

    let def = WorldTrainConfig::default();
    assert!(
        def.clone().with_self_forcing_steps(0).validate().is_err()
            && def.clone().with_self_forcing_steps(def.model.context_len + 1).validate().is_err()
            && def.clone().with_self_forcing_steps(def.model.context_len).validate().is_ok()
    );

    let dir = TestDir::new("world-sf-curriculum");
    let disc = synth_disc_dataset(16, &[3, 8, 7], true);
    let w_off = WorldTrainConfig { epochs: 1, warmup_iters: 100, self_forcing_prob: 0.0, ..disc_cfg(3) };
    assert_warmup_gates_sf(
        w_off.clone(),
        WorldTrainConfig { self_forcing_prob: 1.0, ..w_off }
            .with_self_forcing_ramp_epochs(2)
            .with_self_forcing_steps(3),
        disc.clone(),
    );

    let ref_cfg = WorldTrainConfig { epochs: 2, warmup_iters: 1, self_forcing_prob: 0.5, ..disc_cfg(3) };
    verify_legacy_ckpt_compat(
        &dir.join("compat"),
        ref_cfg.clone(),
        disc.clone(),
        |j| {
            let o = j.as_object_mut().unwrap();
            o.remove("self_forcing_ramp_epochs");
            o.remove("self_forcing_steps");
        },
        vec![ref_cfg.clone().with_self_forcing_ramp_epochs(2), ref_cfg.with_self_forcing_steps(2)],
    );

    let base_s1 = disc_cfg(3);
    let run_d = |cfg| train_state_bits(cfg, disc.clone(), None);
    let (b_off, b_ramp) = (
        run_d(WorldTrainConfig { self_forcing_prob: 0.0, ..base_s1.clone() }),
        run_d(base_s1.clone().with_self_forcing_ramp_epochs(2)),
    );
    let (s2_live, _) = verify_bit_exact_resume(
        &dir.join("px-s2"),
        base_s1.clone().with_self_forcing_ramp_epochs(2).with_self_forcing_steps(2),
        disc.clone(),
        None,
    );
    assert!(b_ramp != b_off && s2_live != b_ramp);

    // Continuous 3-step ramped SF + CPU AMP 2-step resume + BPTT ramped SF resume.
    let _ = train_state_bits(
        WorldTrainConfig {
            model: WorldModelConfig::new(
                WorldScale::TinyTest,
                [16, 16],
                3,
                WorldActionConfig::Continuous { dim: 2 },
            )
            .with_reward_done(true),
            ..base_s1.clone()
        }
        .with_self_forcing_ramp_epochs(1)
        .with_self_forcing_steps(3),
        synth_cont_dataset(16, 2),
        None,
    );
    verify_bit_exact_resume(
        &dir.join("px-amp"),
        WorldTrainConfig { epochs: 2, amp: true, ..base_s1.clone() }
            .with_self_forcing_ramp_epochs(1)
            .with_self_forcing_steps(2),
        disc.clone(),
        None,
    );
    let bptt_imm = WorldTrainConfig {
        model: tiny_cfg(16, 2, 3).with_memory_channels(8).with_reward_done(true),
        bptt_steps: 3,
        self_forcing_prob: 0.9,
        seed: 79,
        ..disc_cfg(2)
    };
    verify_bit_exact_resume(
        &dir.join("bptt-r"),
        bptt_imm.with_self_forcing_ramp_epochs(2),
        disc.clone(),
        None,
    );

    // Latent 2-step ramped SF resume + GPU F16 AMP smoke.
    let (ds32, vae) = (synth_disc_dataset(32, &[3, 8, 7], true), tiny_vae_eval(4, 4, 0.5, 23));
    let base_lat = WorldTrainConfig {
        model: tiny_cfg(32, 3, 3).with_latent_channels(4).with_reward_done(true),
        self_forcing_prob: 0.85,
        seed: 61,
        ..base_s1.clone()
    };
    verify_bit_exact_resume(
        &dir.join("lat-s2"),
        base_lat.with_self_forcing_ramp_epochs(2).with_self_forcing_steps(2),
        ds32.clone(),
        Some(&vae),
    );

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
            ..base_s1.clone()
        }
        .with_self_forcing_steps(2);
        if latent {
            cfg.model = tiny_cfg(32, 3, 3).with_latent_channels(4).with_reward_done(true);
        }
        assert_trainer_smoke(cfg, if latent { ds32.clone() } else { disc.clone() }, latent.then_some(&vae));
    }
}
