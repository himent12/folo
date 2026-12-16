//! Integration tests for multimodal future forecasting (`MultiFutureForecaster`, antithetic
//! `(z0, -z0)` noise pairing, deterministic trajectory mode clustering, `TemporalDetectEngine`
//! state immutability, `OmniObjectiveConfig::multimodal()`, and `self_forcing_ode_steps`).

use crate::common;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_data::world::{Action, FrameBox};
use folo_omni::{
    FutureBranch, FutureDecodeSource, FutureNoiseStrategy, FutureStepSample, MultiFutureConfig,
    MultiFutureForecaster, OmniObjective, OmniObjectiveConfig, OmniTrainConfig, OmniTrainer,
    TemporalDetectEngine, cluster_trajectories, compute_horizon_consensus, sample_initial_noise,
    trajectory_distance,
};
use folo_test_support::TestDir;
use folo_vision::boxes::Xyxy;
use folo_vision::nms::{Detection, NmsConfig};
use folo_world::{OdeSolver, SampleConfig, WorldActionConfig};

use common::{
    assert_bits_eq, clone_eval_on, gpu, gpu_plan_lock, make_arena_world_ds, make_test_image,
    make_tiny_arena_model, make_tiny_latent_model, make_tiny_model, to_cpu_f32,
};

fn disc_action_cfg() -> WorldActionConfig {
    WorldActionConfig::Discrete { num_actions: 4 }
}

fn make_det(class: u32, cx_norm: f32, cy_norm: f32, res: [u32; 2]) -> Detection {
    let wf = res[0] as f32;
    let hf = res[1] as f32;
    let hw = 0.06 * wf;
    let hh = 0.06 * hf;
    let cx = cx_norm * wf;
    let cy = cy_norm * hf;
    Detection { bbox: Xyxy::new(cx - hw, cy - hh, cx + hw, cy + hh), score: 0.95, class }
}

#[test]
fn multi_future_config_validation_rejects_deterministic_collapse() {
    let model = make_tiny_model(disc_action_cfg(), 2, 8, false, 1101);

    // Averaging an external antithetic pair would duplicate each point forecast.
    let point = SampleConfig::new(OdeSolver::Euler, 2).with_antithetic_mean(true);
    let paired = MultiFutureConfig::new(2).with_sample(point);
    assert!(paired.validate().is_err());
    paired.with_noise_strategy(FutureNoiseStrategy::Independent).validate().unwrap();
    MultiFutureConfig::new(1).with_sample(point).validate().unwrap();

    // Reject deterministic_init = true.
    let bad_det = MultiFutureConfig::new(4)
        .with_sample(SampleConfig::new(OdeSolver::Euler, 4).with_deterministic_init(true));
    assert!(bad_det.validate().is_err());
    assert!(MultiFutureForecaster::new(model.clone_weights().unwrap(), bad_det).is_err());

    // Reject num_futures == 0.
    let bad_k0 = MultiFutureConfig::new(0);
    assert!(bad_k0.validate().is_err());

    // Reject 1-step ODE when num_futures > 1 unless allow_one_step == true.
    let bad_1step = MultiFutureConfig::new(4)
        .with_sample(SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(false));
    assert!(bad_1step.validate().is_err());
    assert!(MultiFutureForecaster::new(model.clone_weights().unwrap(), bad_1step.clone()).is_err());

    // Explicit opt-in allow_one_step == true succeeds.
    let ok_opt_in = bad_1step.with_allow_one_step(true);
    assert!(ok_opt_in.validate().is_ok());
    assert!(MultiFutureForecaster::new(model.clone_weights().unwrap(), ok_opt_in).is_ok());

    // num_futures == 1 with num_steps == 1 (stochastic) is allowed without override.
    let ok_single = MultiFutureConfig::new(1)
        .with_sample(SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(false));
    assert!(ok_single.validate().is_ok());

    // Reject negative / non-finite cluster threshold and invalid iou_alpha.
    assert!(MultiFutureConfig::new(2).with_cluster_distance_threshold(-0.1).validate().is_err());
    assert!(MultiFutureConfig::new(2).with_cluster_distance_threshold(f64::NAN).validate().is_err());
    assert!(MultiFutureConfig::new(2).with_iou_alpha(1.5).validate().is_err());
}

#[test]
fn decoded_forecast_frames_include_feedback_while_spread_uses_raw_endpoints() {
    let model = make_tiny_model(disc_action_cfg(), 2, 8, false, 2027);
    let frames = [make_test_image(32, 32, 1), make_test_image(32, 32, 2)];
    let sample =
        SampleConfig::new(OdeSolver::Euler, 2).with_deterministic_init(false).with_context_noise_level(0.5);
    for source in [FutureDecodeSource::ResolvedFrame, FutureDecodeSource::FuturePyramid] {
        let cfg = MultiFutureConfig::new(2)
            .with_sample(sample)
            .with_decode_frames(true)
            .with_decode_source(source)
            .with_seed(42);
        let mut fc = MultiFutureForecaster::new(model.clone_weights().unwrap(), cfg.clone()).unwrap();
        fc.reset_broadcast(&frames, &[Action::Discrete(0)], Some(42)).unwrap();
        let actions = [Action::Discrete(1)];
        let plain = fc.forecast(&actions).unwrap();
        fc.set_config(cfg.with_sample(sample.with_color_feedback(true))).unwrap();
        let corrected = fc.forecast(&actions).unwrap();
        // The same noise and inputs give the same first raw latents. Only
        // the returned images and the next context receive the correction.
        assert_eq!(plain.consensus[0].latent_spread, corrected.consensus[0].latent_spread);
        for (a, b) in plain.branches.iter().zip(&corrected.branches) {
            let raw = &a.steps[0].frame.as_ref().unwrap().data;
            let shown = &b.steps[0].frame.as_ref().unwrap().data;
            assert_ne!(raw, shown);
            // The 0.06435 RGB RMS bound allows at most 15 byte levels per channel.
            assert!(raw.iter().zip(shown).all(|(&x, &y)| x.abs_diff(y) <= 15));
        }
    }
}

#[test]
fn antithetic_noise_symmetry_and_forward_plans_replay() {
    // Verify exact antithetic negation `z[2i + 1] == -z[2i]` for even and odd K.
    let mut rng_even = Rng::seed(2025);
    let z_even = sample_initial_noise(
        FutureNoiseStrategy::Antithetic,
        4,
        3,
        8,
        8,
        DType::F32,
        Device::Cpu,
        &mut rng_even,
    )
    .unwrap();
    assert_eq!(z_even.dims(), &[4, 3, 8, 8]);
    let vals = to_cpu_f32(&z_even);
    let stride = 3 * 8 * 8;
    for pair in 0..2 {
        let a = &vals[(2 * pair) * stride..(2 * pair + 1) * stride];
        let b = &vals[(2 * pair + 1) * stride..(2 * pair + 2) * stride];
        for (&va, &vb) in a.iter().zip(b) {
            assert_eq!(va.to_bits(), (-vb).to_bits(), "antithetic pair must be exact negation");
        }
    }

    let mut rng_odd = Rng::seed(2026);
    let z_odd = sample_initial_noise(
        FutureNoiseStrategy::Antithetic,
        5,
        3,
        4,
        4,
        DType::F32,
        Device::Cpu,
        &mut rng_odd,
    )
    .unwrap();
    assert_eq!(z_odd.dims(), &[5, 3, 4, 4]);
    let odd_vals = to_cpu_f32(&z_odd);
    let odd_stride = 3 * 4 * 4;
    for (&va, &vb) in odd_vals[0..odd_stride].iter().zip(&odd_vals[odd_stride..2 * odd_stride]) {
        assert_eq!(va.to_bits(), (-vb).to_bits());
    }

    // End-to-end CPU forecast parity across ResolvedFrame and FuturePyramid decode sources.
    let model = make_tiny_model(disc_action_cfg(), 2, 8, false, 2027);
    let frames = [make_test_image(32, 32, 1), make_test_image(32, 32, 2)];
    let actions = [Action::Discrete(0), Action::Discrete(1), Action::Discrete(2)];

    for decode_source in [FutureDecodeSource::ResolvedFrame, FutureDecodeSource::FuturePyramid] {
        let cfg = MultiFutureConfig::new(4)
            .with_sample(SampleConfig::new(OdeSolver::Euler, 2).with_deterministic_init(false))
            .with_noise_strategy(FutureNoiseStrategy::Antithetic)
            .with_decode_source(decode_source)
            .with_seed(42);
        let mut forecaster = MultiFutureForecaster::new(model.clone_weights().unwrap(), cfg).unwrap();
        forecaster.reset_broadcast(&frames, &[Action::Discrete(0)], Some(42)).unwrap();

        let fc1 = forecaster.forecast(&actions).unwrap();
        let fc2 = forecaster.forecast(&actions).unwrap();
        assert_eq!(fc1.num_futures, 4);
        assert_eq!(fc1.horizon, 3);
        assert_eq!(fc1.branches.len(), 4);
        assert_eq!(fc1.consensus.len(), 3);
        assert!(fc1.consensus.iter().all(|c| c.latent_spread > 0.0 && c.latent_spread.is_finite()));
        let prob_sum: f64 = fc1.modes.iter().map(|m| m.probability).sum();
        assert!((prob_sum - 1.0).abs() < 1e-12);
        // Repeating forecast from the same reset root must be deterministic.
        assert_eq!(fc1.modes.len(), fc2.modes.len());
        for (c1, c2) in fc1.consensus.iter().zip(&fc2.consensus) {
            assert_eq!(c1.latent_spread.to_bits(), c2.latent_spread.to_bits());
        }
    }

    // Optional GPU test: confirm Antithetic noise reuses BatchedOmniRolloutEngine ForwardPlans
    // (100% replays after first step recording) and matches eager CPU/GPU behavior.
    if let Some(dev) = gpu() {
        let _lock = gpu_plan_lock();
        let m_gpu = clone_eval_on(&model, dev, DType::F32);
        let cfg = MultiFutureConfig::new(4)
            .with_sample(SampleConfig::new(OdeSolver::Euler, 2).with_deterministic_init(false))
            .with_noise_strategy(FutureNoiseStrategy::Antithetic)
            .with_decode_source(FutureDecodeSource::ResolvedFrame)
            .with_seed(99);
        let mut fc_planned = MultiFutureForecaster::new(m_gpu.clone_weights().unwrap(), cfg.clone()).unwrap();
        fc_planned.reset_broadcast(&frames, &[Action::Discrete(0)], Some(99)).unwrap();
        let out_a = fc_planned.forecast(&actions).unwrap();
        let replays_after_first = fc_planned.plan_replays();
        assert!(
            replays_after_first >= 1,
            "expected >= 1 GPU plan replay across 3-step antithetic rollout, got {replays_after_first} (refusal={:?})",
            fc_planned.engine().plan_refusal()
        );
        // Second 3-step forecast must replay 100% of steps from the cached plan.
        let _ = fc_planned.forecast(&actions).unwrap();
        assert_eq!(
            fc_planned.plan_replays() - replays_after_first,
            actions.len() as u64,
            "expected 100% GPU plan replays on subsequent antithetic forecast (refusal={:?})",
            fc_planned.engine().plan_refusal()
        );

        let mut fc_eager = MultiFutureForecaster::new(m_gpu, cfg).unwrap();
        fc_eager.set_plans_enabled(false);
        fc_eager.reset_broadcast(&frames, &[Action::Discrete(0)], Some(99)).unwrap();
        let out_b = fc_eager.forecast(&actions).unwrap();
        assert_eq!(fc_eager.plan_replays(), 0);
        for (ca, cb) in out_a.consensus.iter().zip(&out_b.consensus) {
            assert!(
                (ca.latent_spread - cb.latent_spread).abs() < 1e-4,
                "planned vs eager latent_spread drifted: {} vs {}",
                ca.latent_spread,
                cb.latent_spread
            );
        }
    }
}

#[test]
fn synthetic_bimodal_50_50_clustering_and_consensus() {
    let res = [64u32, 64];
    // Interleave 4 Left-turning branches and 4 Right-turning branches with small jitter.
    let left_offsets = [-0.015f32, -0.005, 0.005, 0.015];
    let right_offsets = [-0.012f32, -0.004, 0.004, 0.012];
    let mut branches = Vec::with_capacity(8);

    for i in 0..4 {
        let dl = left_offsets[i];
        let dr = right_offsets[i];
        let left_steps: Vec<FutureStepSample> = (1..=3)
            .map(|h| {
                let frac = h as f32 / 3.0;
                FutureStepSample {
                    horizon: h,
                    detections: vec![make_det(0, 0.50 - 0.30 * frac + dl, 0.50, res)],
                    reward: Some(1.0),
                    done_prob: Some(0.05),
                    frame: None,
                }
            })
            .collect();
        let right_steps: Vec<FutureStepSample> = (1..=3)
            .map(|h| {
                let frac = h as f32 / 3.0;
                FutureStepSample {
                    horizon: h,
                    detections: vec![make_det(0, 0.50 + 0.30 * frac + dr, 0.50, res)],
                    reward: Some(-1.0),
                    done_prob: Some(0.25),
                    frame: None,
                }
            })
            .collect();
        branches.push(FutureBranch { branch_id: 2 * i, steps: left_steps });
        branches.push(FutureBranch { branch_id: 2 * i + 1, steps: right_steps });
    }

    // Distance symmetry & identity.
    assert_eq!(trajectory_distance(&branches[0], &branches[0], res), 0.0);
    let d01 = trajectory_distance(&branches[0], &branches[1], res);
    let d10 = trajectory_distance(&branches[1], &branches[0], res);
    assert_eq!(d01.to_bits(), d10.to_bits());
    assert!(d01 > 0.35, "left vs right trajectory distance should be large, got {d01}");

    let modes = cluster_trajectories(&branches, res, 0.10);
    assert_eq!(modes.len(), 2, "expected exact bimodal 50/50 split");
    assert_eq!(modes[0].mode_id, 0);
    assert_eq!(modes[1].mode_id, 1);
    assert!((modes[0].probability - 0.5).abs() < 1e-12);
    assert!((modes[1].probability - 0.5).abs() < 1e-12);
    assert_eq!(modes[0].member_branches, vec![0, 2, 4, 6]);
    assert_eq!(modes[1].member_branches, vec![1, 3, 5, 7]);
    assert!(modes[0].intra_mode_spread < 0.02);
    assert!(modes[1].intra_mode_spread < 0.02);
    assert!(modes[0].member_branches.contains(&modes[0].medoid_branch));
    assert!(modes[1].member_branches.contains(&modes[1].medoid_branch));

    let consensus = compute_horizon_consensus(&branches, &[0.1, 0.2, 0.3], res);
    assert_eq!(consensus.len(), 3);
    let final_c = &consensus[2];
    assert_eq!(final_c.horizon, 3);
    assert_eq!(final_c.classes.len(), 1);
    assert_eq!(final_c.classes[0].class_id, 0);
    assert!((final_c.classes[0].presence_prob - 1.0).abs() < 1e-12);
    assert!((final_c.classes[0].mean_centroid[0] - 0.50).abs() < 1e-3);
    assert!(final_c.classes[0].centroid_std[0] > 0.25);
    assert!((final_c.reward_mean.unwrap() - 0.0).abs() < 1e-12);
    assert!((final_c.reward_std.unwrap() - 1.0).abs() < 1e-12);
    assert!((final_c.done_prob_mean.unwrap() - 0.15).abs() < 1e-6);
    assert!((final_c.latent_spread - 0.3).abs() < 1e-12);
}

#[test]
fn temporal_detect_anticipate_multimodal_preserves_live_state() {
    let model = make_tiny_model(disc_action_cfg(), 2, 8, false, 3031);
    let nms = NmsConfig::default();
    let mut temporal = TemporalDetectEngine::new(model.clone_weights().unwrap(), nms.clone(), 0.5).unwrap();
    let mut twin = TemporalDetectEngine::new(model.clone_weights().unwrap(), nms, 0.5).unwrap();

    let f0 = make_test_image(32, 32, 5);
    let f1 = make_test_image(32, 32, 9);
    let f2 = make_test_image(32, 32, 13);

    temporal.reset(&f0, 77).unwrap();
    twin.reset(&f0, 77).unwrap();
    temporal.detect_next(&f1, Some(&Action::Discrete(1))).unwrap();
    twin.detect_next(&f1, Some(&Action::Discrete(1))).unwrap();

    let before_ctx = temporal.rollout_state().context.clone();
    let before_mem = temporal.latest_memory().unwrap().clone();
    let before_step = temporal.rollout_state().step;
    let before_counter = temporal.rollout_state().philox_counter;

    let fc_cfg = MultiFutureConfig::new(4)
        .with_sample(SampleConfig::new(OdeSolver::Euler, 2).with_deterministic_init(false))
        .with_noise_strategy(FutureNoiseStrategy::Antithetic)
        .with_decode_source(FutureDecodeSource::ResolvedFrame)
        .with_seed(77);
    let mut forecaster = MultiFutureForecaster::new(model, fc_cfg).unwrap();

    let forecast = temporal
        .anticipate_multimodal_with_engine(&mut forecaster, &[Action::Discrete(0), Action::Discrete(2)])
        .unwrap();
    assert_eq!(forecast.num_futures, 4);
    assert_eq!(forecast.horizon, 2);
    assert_eq!(forecast.branches.len(), 4);
    assert_eq!(forecast.consensus.len(), 2);

    // Live TemporalDetectEngine state must be 100% untouched.
    assert_bits_eq(&temporal.rollout_state().context, &before_ctx, "live context");
    assert_bits_eq(temporal.latest_memory().unwrap(), &before_mem, "live memory");
    assert_eq!(temporal.rollout_state().step, before_step);
    assert_eq!(temporal.rollout_state().philox_counter, before_counter);

    // Next live detection must match the untouched twin identically.
    let out_a = temporal.detect_next(&f2, Some(&Action::Discrete(3))).unwrap();
    let out_b = twin.detect_next(&f2, Some(&Action::Discrete(3))).unwrap();
    assert_eq!(out_a.frame_index, out_b.frame_index);
    assert_eq!(out_a.used_prior, out_b.used_prior);
    assert_eq!(out_a.detections.len(), out_b.detections.len());
    assert_eq!(out_a.reward.map(f32::to_bits), out_b.reward.map(f32::to_bits));
}

#[test]
fn multimodal_objective_preset_and_self_forcing_ode_steps_smoke() {
    // 1. Verify OmniObjectiveConfig::multimodal() exact preset values & legacy presets untouched.
    let mm = OmniObjectiveConfig::multimodal();
    mm.validate().unwrap();
    assert_eq!(mm.t_zero_prob, 0.0);
    assert_eq!(mm.logit_mean, 0.0);
    assert_eq!(mm.logit_std, 1.0);
    assert!(!mm.x1_loss_weighting);
    assert_eq!(mm.flow_straightness_weight, 0.0);
    assert_eq!(mm.shortcut_consistency_weight, 0.0);
    assert_eq!(mm.l1_loss_weight, 0.0);
    assert_eq!(mm.edge_loss_weight, 0.0);
    assert_eq!(mm.laplacian_flow_weight, 0.0);

    let def = OmniObjectiveConfig::default();
    assert_eq!(def.t_zero_prob, 0.20);
    assert!(def.x1_loss_weighting);
    assert_eq!(OmniObjectiveConfig::sota().motion_flow_weight, 2.0);
    assert_eq!(OmniObjectiveConfig::sota_v2().laplacian_flow_weight, 0.25);

    // 2. Tiny objective forward + backward smoke under OmniObjectiveConfig::multimodal().
    let model = make_tiny_arena_model(4041, 2);
    let obj = OmniObjective::new(mm.clone()).unwrap();
    let mut rng = Rng::seed(4042);
    let x1 = Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut rng);
    let ctx = Tensor::randn([2, 6, 32, 32], 0.0, 0.5, &mut rng);
    let act = Tensor::from_vec(vec![0u32, 1, 2, 3], [2, 2]).unwrap();
    let boxes = vec![
        vec![FrameBox { class_id: 0, cx: 0.5, cy: 0.5, w: 0.2, h: 0.2 }],
        vec![FrameBox { class_id: 1, cx: 0.3, cy: 0.6, w: 0.2, h: 0.2 }],
    ];
    let (loss, _) = obj
        .compute_joint_step(
            &model,
            None,
            &x1,
            &ctx,
            &act,
            None,
            None,
            Some(&boxes),
            Some(&boxes),
            None,
            &mut rng,
        )
        .unwrap();
    assert!(loss.values().is_finite(), "multimodal objective loss must be finite: {:?}", loss.values());
    let grads = loss.total.backward().unwrap();
    assert!(!grads.is_empty());

    // 3. Verify OmniTrainConfig::self_forcing_ode_steps default, serde default, validation, and
    //    multi-step stochastic Self-Forcing (ode_steps = 2) smoke for both bptt=1 and bptt=2.
    let default_tcfg = OmniTrainConfig::default();
    assert_eq!(default_tcfg.self_forcing_ode_steps, 1);
    let from_empty_json: OmniTrainConfig = serde_json::from_str("{}").unwrap();
    assert_eq!(from_empty_json.self_forcing_ode_steps, 1);

    let mut invalid_tcfg = default_tcfg.clone();
    invalid_tcfg.self_forcing_ode_steps = 0;
    assert!(invalid_tcfg.validate(model.config()).is_err());

    let ds_dir = TestDir::new("omni-multimodal-sf-ds");
    let ds = make_arena_world_ds(&ds_dir, 2, 8, true, 4043);
    for bptt_steps in [1usize, 2] {
        let out_dir = TestDir::new(&format!("omni-multimodal-sf-bptt{bptt_steps}"));
        let tcfg = OmniTrainConfig {
            epochs: 1,
            batch_size: 2,
            warmup_epochs: 0.0,
            use_ema: false,
            bptt_steps,
            self_forcing_prob: 1.0,
            self_forcing_steps: 1,
            self_forcing_ode_steps: 2,
            val_every: 0,
            objective: mm.clone(),
            seed: 4044 + bptt_steps as u64,
            ..OmniTrainConfig::default()
        };
        let mut trainer = OmniTrainer::new_world(
            make_tiny_arena_model(4050 + bptt_steps as u64, 2),
            ds.clone(),
            None,
            tcfg,
            Some(out_dir.path().to_path_buf()),
        )
        .unwrap();
        let summary = trainer.run_steps(1, None, None).unwrap();
        assert!(summary.final_train_loss.is_finite());
        assert_eq!(summary.steps_completed, 1);
    }

    // 4. Multi-step Self-Forcing (self_forcing_steps = 2) with multi-step ODE (ode_steps = 2).
    let out_sf2 = TestDir::new("omni-multimodal-sf2-ode2");
    let tcfg_sf2 = OmniTrainConfig {
        epochs: 1,
        batch_size: 2,
        warmup_epochs: 0.0,
        use_ema: false,
        bptt_steps: 1,
        self_forcing_prob: 1.0,
        self_forcing_steps: 2,
        self_forcing_ode_steps: 2,
        val_every: 0,
        objective: mm,
        seed: 4060,
        ..OmniTrainConfig::default()
    };
    let mut trainer_sf2 = OmniTrainer::new_world(
        make_tiny_arena_model(4061, 2),
        ds,
        None,
        tcfg_sf2,
        Some(out_sf2.path().to_path_buf()),
    )
    .unwrap();
    let summary_sf2 = trainer_sf2.run_steps(1, None, None).unwrap();
    assert!(summary_sf2.final_train_loss.is_finite());
    assert_eq!(summary_sf2.steps_completed, 1);
}

#[test]
fn review_regressions_seed_precedence_clustering_order_unequal_horizons_and_latent() {
    // 1. set_config(cfg.with_seed(...)) propagates the new seed to subsequent forecasts and
    //    reset_broadcast(..., None) uses cfg.seed.
    let model = make_tiny_model(disc_action_cfg(), 2, 8, false, 5051);
    let frames = [make_test_image(32, 32, 3), make_test_image(32, 32, 6)];
    let actions = [Action::Discrete(0), Action::Discrete(1)];
    let cfg_a = MultiFutureConfig::new(4)
        .with_sample(SampleConfig::new(OdeSolver::Euler, 2).with_deterministic_init(false))
        .with_seed(101);
    let mut fc = MultiFutureForecaster::new(model, cfg_a.clone()).unwrap();
    fc.reset_broadcast(&frames, &[Action::Discrete(0)], None).unwrap();
    let out_a = fc.forecast(&actions).unwrap();

    fc.set_config(cfg_a.clone().with_seed(909)).unwrap();
    let out_b = fc.forecast(&actions).unwrap();
    assert_ne!(
        out_a.consensus[0].latent_spread.to_bits(),
        out_b.consensus[0].latent_spread.to_bits(),
        "set_config(with_seed) must update active forecast draws"
    );

    fc.reset_broadcast(&frames, &[Action::Discrete(0)], None).unwrap();
    let out_b_after_none_reset = fc.forecast(&actions).unwrap();
    assert_eq!(
        out_b.consensus[0].latent_spread.to_bits(),
        out_b_after_none_reset.consensus[0].latent_spread.to_bits(),
        "reset_broadcast(..., None) must use updated cfg.seed"
    );

    // 2. Tied clustering distances must be strictly invariant to input slice order and always
    //    return sorted member_branches.
    let res = [64u32, 64];
    let mk_branch = |id: usize, cx: f32| FutureBranch {
        branch_id: id,
        steps: vec![FutureStepSample {
            horizon: 1,
            detections: vec![make_det(0, cx, 0.5, res)],
            reward: None,
            done_prob: None,
            frame: None,
        }],
    };
    let forward = vec![mk_branch(0, 0.25), mk_branch(1, 0.375), mk_branch(2, 0.50)];
    let reversed = vec![mk_branch(2, 0.50), mk_branch(1, 0.375), mk_branch(0, 0.25)];
    let modes_fwd = cluster_trajectories(&forward, res, 0.13);
    let modes_rev = cluster_trajectories(&reversed, res, 0.13);
    assert_eq!(modes_fwd.len(), modes_rev.len());
    for (a, b) in modes_fwd.iter().zip(&modes_rev) {
        assert_eq!(a.mode_id, b.mode_id);
        assert_eq!(a.medoid_branch, b.medoid_branch);
        assert_eq!(a.member_branches, b.member_branches);
        assert!(a.member_branches.windows(2).all(|w| w[0] <= w[1]), "member_branches must be sorted");
    }
    assert_eq!(modes_fwd[0].member_branches, vec![0, 1]);

    // 3. Unequal horizons (empty vs non-empty) must NOT collapse pairwise distance to 0.0.
    let empty_branch = FutureBranch { branch_id: 9, steps: Vec::new() };
    let non_empty = mk_branch(1, 0.50);
    assert!((trajectory_distance(&empty_branch, &non_empty, res) - 1.0).abs() < 1e-12);
    let unequal_modes = cluster_trajectories(&[empty_branch, non_empty], res, 0.15);
    assert_eq!(unequal_modes.len(), 2, "empty branch must not merge with non-empty trajectory");

    // 4. LatentOmniModel end-to-end with MultiFutureForecaster (ResolvedFrame + decode_frames
    //    and FuturePyramid).
    let latent_frames = [make_test_image(128, 128, 2), make_test_image(128, 128, 5)];
    for (src, decode_frames) in
        [(FutureDecodeSource::ResolvedFrame, true), (FutureDecodeSource::FuturePyramid, false)]
    {
        let latent_model = make_tiny_latent_model(5060);
        let lcfg = MultiFutureConfig::new(2)
            .with_sample(SampleConfig::new(OdeSolver::Euler, 2).with_deterministic_init(false))
            .with_decode_source(src)
            .with_decode_frames(decode_frames)
            .with_seed(77);
        let mut lfc = MultiFutureForecaster::new(latent_model, lcfg).unwrap();
        lfc.reset_broadcast(&latent_frames, &[Action::Discrete(0)], None).unwrap();
        let out = lfc.forecast(&[Action::Discrete(1)]).unwrap();
        assert_eq!(out.resolution, [128, 128]);
        assert_eq!(out.branches.len(), 2);
        assert!(out.consensus[0].latent_spread.is_finite());
        assert_eq!(out.branches[0].steps[0].frame.is_some(), decode_frames);
        if let Some(ref img) = out.branches[0].steps[0].frame {
            assert_eq!([img.width, img.height], [128, 128]);
        }
    }
}
