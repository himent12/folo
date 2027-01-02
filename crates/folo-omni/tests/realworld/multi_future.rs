//! Integration tests for multimodal future forecasting (`MultiFutureForecaster`, antithetic
//! `(z0, -z0)` noise pairing, deterministic trajectory mode clustering, `TemporalDetectEngine`
//! state immutability, `OmniObjectiveConfig::multimodal()`, and `self_forcing_ode_steps`).

use crate::common::{prelude::*, *};

fn make_det(class: u32, cx_norm: f32, cy_norm: f32, res: [u32; 2]) -> Detection {
    let (wf, hf) = (res[0] as f32, res[1] as f32);
    det_center(class, 0.95, cx_norm * wf, cy_norm * hf, 0.06 * wf.min(hf))
}

fn mf_cfg(k: usize, src: FutureDecodeSource, seed: u64) -> MultiFutureConfig {
    MultiFutureConfig::new(k)
        .with_sample(sample_euler(2, false))
        .with_noise_strategy(FutureNoiseStrategy::Antithetic)
        .with_decode_source(src)
        .with_seed(seed)
}

fn mk_fc<M: OmniModel>(
    m: M,
    cfg: MultiFutureConfig,
    frames: &[Image],
    seed: Option<u64>,
) -> MultiFutureForecaster<M> {
    let mut fc = MultiFutureForecaster::new(m, cfg).unwrap();
    fc.reset_broadcast(frames, &[act_d(0)], seed).unwrap();
    fc
}

#[test]
fn multi_future_validation_antithetic_feedback_latent_and_gpu_plans() {
    let model = make_tiny_model(disc_act(4), 2, 8, false, 2027);
    let (frames, actions) = (test_images(32, 32, &[1, 2]), disc_acts(&[0, 1, 2]));

    // 1. Validation guards against deterministic collapse.
    for bad in [
        MultiFutureConfig::new(4).with_sample(sample_euler(4, true)),
        MultiFutureConfig::new(0),
        MultiFutureConfig::new(4).with_sample(sample_euler(1, false)),
        MultiFutureConfig::new(2).with_sample(sample_euler(2, false).with_antithetic_mean(true)),
        MultiFutureConfig::new(2).with_cluster_distance_threshold(-0.1),
    ] {
        assert!(bad.validate().is_err());
    }
    assert!(
        MultiFutureConfig::new(4)
            .with_sample(sample_euler(1, false))
            .with_allow_one_step(true)
            .validate()
            .is_ok()
    );

    // 2. Antithetic noise symmetry + decoded feedback vs raw latent_spread invariance.
    let z = sample_initial_noise(
        FutureNoiseStrategy::Antithetic,
        4,
        3,
        8,
        8,
        DType::F32,
        Device::Cpu,
        &mut Rng::seed(2025),
    )
    .unwrap();
    let (stride, vals) = (3 * 64, f32_vec(&z));
    for pair in 0..2 {
        let (a, b) = vals[2 * pair * stride..(2 * pair + 2) * stride].split_at(stride);
        assert!(a.iter().zip(b).all(|(&va, &vb)| va.to_bits() == (-vb).to_bits()));
    }

    let sample = sample_euler(2, false).with_context_noise_level(0.5);
    let cfg_fb = MultiFutureConfig::new(2)
        .with_sample(sample)
        .with_decode_frames(true)
        .with_decode_source(FutureDecodeSource::ResolvedFrame)
        .with_seed(42);
    let mut fc_fb = mk_fc(clone_w(&model), cfg_fb.clone(), &frames, Some(42));
    let plain = fc_fb.forecast(&[act_d(1)]).unwrap();
    fc_fb.set_config(cfg_fb.with_sample(sample.with_color_feedback(true))).unwrap();
    let corrected = fc_fb.forecast(&[act_d(1)]).unwrap();
    assert_eq!(plain.consensus[0].latent_spread, corrected.consensus[0].latent_spread);
    assert_ne!(
        plain.branches[0].steps[0].frame.as_ref().unwrap().data,
        corrected.branches[0].steps[0].frame.as_ref().unwrap().data
    );

    // 3. ResolvedFrame + FuturePyramid determinism + LatentOmniModel + TemporalDetectEngine immutability.
    for src in [FutureDecodeSource::ResolvedFrame, FutureDecodeSource::FuturePyramid] {
        let mut fc = mk_fc(clone_w(&model), mf_cfg(4, src, 42), &frames, Some(42));
        let (fc1, fc2) = (fc.forecast(&actions).unwrap(), fc.forecast(&actions).unwrap());
        assert!(fc1.consensus.iter().all(|c| c.latent_spread > 0.0 && c.latent_spread.is_finite()));
        assert_eq!(fc1.consensus[0].latent_spread.to_bits(), fc2.consensus[0].latent_spread.to_bits());
    }
    let mut lfc = mk_fc(
        make_tiny_latent_model(5060),
        mf_cfg(2, FutureDecodeSource::ResolvedFrame, 77).with_decode_frames(true),
        &test_images(128, 128, &[2, 5]),
        None,
    );
    let lout = lfc.forecast(&[act_d(1)]).unwrap();
    assert_eq!((lout.resolution, lout.branches[0].steps[0].frame.as_ref().unwrap().width), ([128, 128], 128));

    let mut td = td_default(clone_w(&model), &NmsConfig::default());
    td.reset(&frames[0], 77).unwrap();
    td.detect_next(&frames[1], Some(&act_d(1))).unwrap();
    let before_ctx = td.rollout_state().context.clone();
    let mut forecaster =
        MultiFutureForecaster::new(clone_w(&model), mf_cfg(4, FutureDecodeSource::ResolvedFrame, 77))
            .unwrap();
    assert_eq!(
        td.anticipate_multimodal_with_engine(&mut forecaster, &disc_acts(&[0, 2])).unwrap().horizon,
        2
    );
    assert_bits_eq(&td.rollout_state().context, &before_ctx, "live ctx unchanged");

    // 4. GPU ForwardPlans replay parity.
    if let Some(dev) = gpu() {
        let _lock = gpu_plan_lock();
        let m_gpu = clone_eval_on(&model, dev, DType::F32);
        let cfg = mf_cfg(4, FutureDecodeSource::ResolvedFrame, 99);
        let mut fc_p = mk_fc(clone_w(&m_gpu), cfg.clone(), &frames, Some(99));
        let out_a = fc_p.forecast(&actions).unwrap();
        let r0 = fc_p.plan_replays();
        let _ = fc_p.forecast(&actions).unwrap();
        assert!(r0 >= 1 && fc_p.plan_replays() - r0 == actions.len() as u64);
        let mut fc_e = MultiFutureForecaster::new(m_gpu, cfg).unwrap();
        fc_e.set_plans_enabled(false);
        fc_e.reset_broadcast(&frames, &[act_d(0)], Some(99)).unwrap();
        assert!(
            (out_a.consensus[0].latent_spread - fc_e.forecast(&actions).unwrap().consensus[0].latent_spread)
                .abs()
                < 1e-4
        );
    }
}

#[test]
fn bimodal_clustering_consensus_multimodal_preset_and_sf_ode_steps() {
    let res = [64u32, 64];
    let mk_steps = |dir: f32, off: f32, rew: f32, dp: f32| -> Vec<FutureStepSample> {
        (1..=3)
            .map(|h| FutureStepSample {
                horizon: h,
                detections: vec![make_det(0, 0.50 + dir * 0.30 * (h as f32 / 3.0) + off, 0.50, res)],
                reward: Some(rew),
                done_prob: Some(dp),
                frame: None,
            })
            .collect()
    };
    let mut branches = Vec::with_capacity(8);
    for (i, (&lo, &ro)) in
        [-0.015f32, -0.005, 0.005, 0.015].iter().zip(&[-0.012f32, -0.004, 0.004, 0.012]).enumerate()
    {
        branches.push(FutureBranch { branch_id: 2 * i, steps: mk_steps(-1.0, lo, 1.0, 0.05) });
        branches.push(FutureBranch { branch_id: 2 * i + 1, steps: mk_steps(1.0, ro, -1.0, 0.25) });
    }
    assert_eq!(trajectory_distance(&branches[0], &branches[0], res), 0.0);
    assert!(trajectory_distance(&branches[0], &branches[1], res) > 0.35);

    let modes = cluster_trajectories(&branches, res, 0.10);
    assert!(
        modes.len() == 2
            && (modes[0].probability - 0.5).abs() < 1e-12
            && modes[0].member_branches == vec![0, 2, 4, 6]
            && modes[1].member_branches == vec![1, 3, 5, 7]
    );
    let consensus = compute_horizon_consensus(&branches, &[0.1, 0.2, 0.3], res);
    assert!(
        (consensus[2].classes[0].mean_centroid[0] - 0.50).abs() < 1e-3
            && consensus[2].classes[0].centroid_std[0] > 0.25
            && (consensus[2].reward_std.unwrap() - 1.0).abs() < 1e-12
    );

    // Order-invariance + empty-branch distance.
    let rev: Vec<_> = branches.iter().rev().cloned().collect();
    assert_eq!(cluster_trajectories(&rev, res, 0.10).len(), 2);
    assert!(
        (trajectory_distance(&FutureBranch { branch_id: 9, steps: Vec::new() }, &branches[0], res) - 1.0)
            .abs()
            < 1e-12
    );

    // OmniObjectiveConfig::multimodal() + self_forcing_ode_steps=2 (BPTT=1 & BPTT=2).
    let mm = OmniObjectiveConfig::multimodal();
    mm.validate().unwrap();
    assert!(!mm.x1_loss_weighting && mm.t_zero_prob == 0.0 && mm.flow_straightness_weight == 0.0);
    let ds_dir = TestDir::new("omni-multimodal-sf-ds");
    let ds = make_arena_world_ds(&ds_dir, 2, 8, true, 4043);
    for (bptt, sf_steps) in [(1, 2), (2, 1)] {
        let tcfg = set_fields!(OmniTrainConfig::default(); epochs = 1, batch_size = 2, warmup_epochs = 0.0, use_ema = false, bptt_steps = bptt, self_forcing_prob = 1.0, self_forcing_steps = sf_steps, self_forcing_ode_steps = 2, val_every = 0, objective = mm.clone(), seed = 4045 + bptt as u64);
        let s = OmniTrainer::new_world(make_tiny_arena_model(4051, 2), ds.clone(), None, tcfg, None)
            .unwrap()
            .run_steps(1, None, None)
            .unwrap();
        assert!(s.final_train_loss.is_finite() && s.steps_completed == 1);
    }
}
