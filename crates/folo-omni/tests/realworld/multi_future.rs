//! Integration tests for multimodal future forecasting (`MultiFutureForecaster`, antithetic
//! `(z0, -z0)` noise pairing, deterministic trajectory mode clustering, `TemporalDetectEngine`
//! state immutability, `OmniObjectiveConfig::multimodal()`, and `self_forcing_ode_steps`).

use crate::common::*;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_data::world::Action;
use folo_omni::{
    FutureBranch, FutureDecodeSource, FutureNoiseStrategy, FutureStepSample, MultiFutureConfig,
    MultiFutureForecaster, OmniObjective, OmniObjectiveConfig, OmniTrainConfig, OmniTrainer,
    TemporalDetectEngine, cluster_trajectories, compute_horizon_consensus, sample_initial_noise,
    trajectory_distance,
};
use folo_test_support::TestDir;
use folo_vision::nms::{Detection, NmsConfig};
use folo_world::WorldActionConfig;

fn disc_action_cfg() -> WorldActionConfig {
    WorldActionConfig::Discrete { num_actions: 4 }
}

fn make_det(class: u32, cx_norm: f32, cy_norm: f32, res: [u32; 2]) -> Detection {
    let (wf, hf) = (res[0] as f32, res[1] as f32);
    det_xyxy(
        (cx_norm - 0.06) * wf,
        (cy_norm - 0.06) * hf,
        (cx_norm + 0.06) * wf,
        (cy_norm + 0.06) * hf,
        0.95,
        class,
    )
}

#[test]
fn multi_future_config_validation_rejects_deterministic_collapse() {
    let model = make_tiny_model(disc_action_cfg(), 2, 8, false, 1101);
    let point = sample_euler(2, false).with_antithetic_mean(true);
    let paired = MultiFutureConfig::new(2).with_sample(point);
    assert!(paired.validate().is_err());
    paired.with_noise_strategy(FutureNoiseStrategy::Independent).validate().unwrap();
    MultiFutureConfig::new(1).with_sample(point).validate().unwrap();

    for bad in [
        MultiFutureConfig::new(4).with_sample(sample_euler(4, true)),
        MultiFutureConfig::new(0),
        MultiFutureConfig::new(4).with_sample(sample_euler(1, false)),
        MultiFutureConfig::new(2).with_cluster_distance_threshold(-0.1),
        MultiFutureConfig::new(2).with_cluster_distance_threshold(f64::NAN),
        MultiFutureConfig::new(2).with_iou_alpha(1.5),
    ] {
        assert!(
            bad.validate().is_err()
                && MultiFutureForecaster::new(model.clone_weights().unwrap(), bad).is_err()
        );
    }

    let ok_opt_in = MultiFutureConfig::new(4).with_sample(sample_euler(1, false)).with_allow_one_step(true);
    assert!(
        ok_opt_in.validate().is_ok()
            && MultiFutureForecaster::new(model.clone_weights().unwrap(), ok_opt_in).is_ok()
    );
    assert!(MultiFutureConfig::new(1).with_sample(sample_euler(1, false)).validate().is_ok());
}

#[test]
fn decoded_forecast_frames_include_feedback_while_spread_uses_raw_endpoints() {
    let model = make_tiny_model(disc_action_cfg(), 2, 8, false, 2027);
    let frames = test_images(32, 32, &[1, 2]);
    let sample = sample_euler(2, false).with_context_noise_level(0.5);
    for source in [FutureDecodeSource::ResolvedFrame, FutureDecodeSource::FuturePyramid] {
        let cfg = MultiFutureConfig::new(2)
            .with_sample(sample)
            .with_decode_frames(true)
            .with_decode_source(source)
            .with_seed(42);
        let mut fc = MultiFutureForecaster::new(model.clone_weights().unwrap(), cfg.clone()).unwrap();
        fc.reset_broadcast(&frames, &[Action::Discrete(0)], Some(42)).unwrap();
        let plain = fc.forecast(&[Action::Discrete(1)]).unwrap();
        fc.set_config(cfg.with_sample(sample.with_color_feedback(true))).unwrap();
        let corrected = fc.forecast(&[Action::Discrete(1)]).unwrap();
        assert_eq!(plain.consensus[0].latent_spread, corrected.consensus[0].latent_spread);
        for (a, b) in plain.branches.iter().zip(&corrected.branches) {
            let (raw, shown) =
                (&a.steps[0].frame.as_ref().unwrap().data, &b.steps[0].frame.as_ref().unwrap().data);
            assert!(raw != shown && raw.iter().zip(shown).all(|(&x, &y)| x.abs_diff(y) <= 15));
        }
    }
}

#[test]
fn antithetic_noise_symmetry_and_forward_plans_replay() {
    for (k, side, seed, pairs) in [(4, 8, 2025, 2), (5, 4, 2026, 1)] {
        let z = sample_initial_noise(
            FutureNoiseStrategy::Antithetic,
            k,
            3,
            side,
            side,
            DType::F32,
            Device::Cpu,
            &mut Rng::seed(seed),
        )
        .unwrap();
        assert_eq!(z.dims(), &[k, 3, side, side]);
        let (stride, vals) = (3 * side * side, to_cpu_f32(&z));
        for pair in 0..pairs {
            let (a, b) = vals[2 * pair * stride..(2 * pair + 2) * stride].split_at(stride);
            assert!(a.iter().zip(b).all(|(&va, &vb)| va.to_bits() == (-vb).to_bits()));
        }
    }

    let model = make_tiny_model(disc_action_cfg(), 2, 8, false, 2027);
    let frames = test_images(32, 32, &[1, 2]);
    let actions = disc_acts(&[0, 1, 2]);

    for decode_source in [FutureDecodeSource::ResolvedFrame, FutureDecodeSource::FuturePyramid] {
        let cfg = MultiFutureConfig::new(4)
            .with_sample(sample_euler(2, false))
            .with_noise_strategy(FutureNoiseStrategy::Antithetic)
            .with_decode_source(decode_source)
            .with_seed(42);
        let mut fc = MultiFutureForecaster::new(model.clone_weights().unwrap(), cfg).unwrap();
        fc.reset_broadcast(&frames, &[Action::Discrete(0)], Some(42)).unwrap();
        let (fc1, fc2) = (fc.forecast(&actions).unwrap(), fc.forecast(&actions).unwrap());
        assert_eq!((fc1.num_futures, fc1.horizon, fc1.branches.len(), fc1.consensus.len()), (4, 3, 4, 3));
        assert!(fc1.consensus.iter().all(|c| c.latent_spread > 0.0 && c.latent_spread.is_finite()));
        assert!((fc1.modes.iter().map(|m| m.probability).sum::<f64>() - 1.0).abs() < 1e-12);
        assert_eq!(fc1.modes.len(), fc2.modes.len());
        assert!(
            fc1.consensus
                .iter()
                .zip(&fc2.consensus)
                .all(|(a, b)| a.latent_spread.to_bits() == b.latent_spread.to_bits())
        );
    }

    if let Some(dev) = gpu() {
        let _lock = gpu_plan_lock();
        let m_gpu = clone_eval_on(&model, dev, DType::F32);
        let cfg = MultiFutureConfig::new(4)
            .with_sample(sample_euler(2, false))
            .with_noise_strategy(FutureNoiseStrategy::Antithetic)
            .with_decode_source(FutureDecodeSource::ResolvedFrame)
            .with_seed(99);
        let mut fc_planned = MultiFutureForecaster::new(m_gpu.clone_weights().unwrap(), cfg.clone()).unwrap();
        fc_planned.reset_broadcast(&frames, &[Action::Discrete(0)], Some(99)).unwrap();
        let out_a = fc_planned.forecast(&actions).unwrap();
        let r0 = fc_planned.plan_replays();
        assert!(r0 >= 1, "refusal={:?}", fc_planned.engine().plan_refusal());
        let _ = fc_planned.forecast(&actions).unwrap();
        assert_eq!(fc_planned.plan_replays() - r0, actions.len() as u64);

        let mut fc_eager = MultiFutureForecaster::new(m_gpu, cfg).unwrap();
        fc_eager.set_plans_enabled(false);
        fc_eager.reset_broadcast(&frames, &[Action::Discrete(0)], Some(99)).unwrap();
        let out_b = fc_eager.forecast(&actions).unwrap();
        assert_eq!(fc_eager.plan_replays(), 0);
        assert!(
            out_a
                .consensus
                .iter()
                .zip(&out_b.consensus)
                .all(|(a, b)| (a.latent_spread - b.latent_spread).abs() < 1e-4)
        );
    }
}

#[test]
fn synthetic_bimodal_50_50_clustering_and_consensus() {
    let res = [64u32, 64];
    let left_offsets = [-0.015f32, -0.005, 0.005, 0.015];
    let right_offsets = [-0.012f32, -0.004, 0.004, 0.012];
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
    for i in 0..4 {
        branches.push(FutureBranch { branch_id: 2 * i, steps: mk_steps(-1.0, left_offsets[i], 1.0, 0.05) });
        branches
            .push(FutureBranch { branch_id: 2 * i + 1, steps: mk_steps(1.0, right_offsets[i], -1.0, 0.25) });
    }

    assert_eq!(trajectory_distance(&branches[0], &branches[0], res), 0.0);
    let d01 = trajectory_distance(&branches[0], &branches[1], res);
    assert!(d01.to_bits() == trajectory_distance(&branches[1], &branches[0], res).to_bits() && d01 > 0.35);

    let modes = cluster_trajectories(&branches, res, 0.10);
    assert_eq!(modes.len(), 2);
    for (idx, want_members) in [(0, vec![0, 2, 4, 6]), (1, vec![1, 3, 5, 7])] {
        assert!(
            modes[idx].mode_id == idx
                && (modes[idx].probability - 0.5).abs() < 1e-12
                && modes[idx].member_branches == want_members
                && modes[idx].intra_mode_spread < 0.02
                && modes[idx].member_branches.contains(&modes[idx].medoid_branch)
        );
    }

    let consensus = compute_horizon_consensus(&branches, &[0.1, 0.2, 0.3], res);
    let fc = &consensus[2];
    assert!(
        consensus.len() == 3
            && fc.horizon == 3
            && fc.classes.len() == 1
            && fc.classes[0].class_id == 0
            && (fc.classes[0].presence_prob - 1.0).abs() < 1e-12
            && (fc.classes[0].mean_centroid[0] - 0.50).abs() < 1e-3
            && fc.classes[0].centroid_std[0] > 0.25
            && fc.reward_mean.unwrap().abs() < 1e-12
            && (fc.reward_std.unwrap() - 1.0).abs() < 1e-12
            && (fc.done_prob_mean.unwrap() - 0.15).abs() < 1e-6
            && (fc.latent_spread - 0.3).abs() < 1e-12
    );
}

#[test]
fn temporal_detect_anticipate_multimodal_preserves_live_state() {
    let model = make_tiny_model(disc_action_cfg(), 2, 8, false, 3031);
    let mut temporal =
        TemporalDetectEngine::new(model.clone_weights().unwrap(), NmsConfig::default(), 0.5).unwrap();
    let mut twin =
        TemporalDetectEngine::new(model.clone_weights().unwrap(), NmsConfig::default(), 0.5).unwrap();
    let [f0, f1, f2] = [make_test_image(32, 32, 5), make_test_image(32, 32, 9), make_test_image(32, 32, 13)];

    temporal.reset(&f0, 77).unwrap();
    twin.reset(&f0, 77).unwrap();
    temporal.detect_next(&f1, Some(&Action::Discrete(1))).unwrap();
    twin.detect_next(&f1, Some(&Action::Discrete(1))).unwrap();

    let (before_ctx, before_mem, before_step, before_counter) = (
        temporal.rollout_state().context.clone(),
        temporal.latest_memory().unwrap().clone(),
        temporal.rollout_state().step,
        temporal.rollout_state().philox_counter,
    );
    let fc_cfg = MultiFutureConfig::new(4)
        .with_sample(sample_euler(2, false))
        .with_noise_strategy(FutureNoiseStrategy::Antithetic)
        .with_decode_source(FutureDecodeSource::ResolvedFrame)
        .with_seed(77);
    let mut forecaster = MultiFutureForecaster::new(model, fc_cfg).unwrap();
    let forecast = temporal.anticipate_multimodal_with_engine(&mut forecaster, &disc_acts(&[0, 2])).unwrap();
    assert_eq!(
        (forecast.num_futures, forecast.horizon, forecast.branches.len(), forecast.consensus.len()),
        (4, 2, 4, 2)
    );

    assert_bits_eq(&temporal.rollout_state().context, &before_ctx, "live context");
    assert_bits_eq(temporal.latest_memory().unwrap(), &before_mem, "live memory");
    assert_eq!(
        (temporal.rollout_state().step, temporal.rollout_state().philox_counter),
        (before_step, before_counter)
    );

    let (oa, ob) = (
        temporal.detect_next(&f2, Some(&Action::Discrete(3))).unwrap(),
        twin.detect_next(&f2, Some(&Action::Discrete(3))).unwrap(),
    );
    assert_eq!(
        (oa.frame_index, oa.used_prior, oa.detections.len(), oa.reward.map(f32::to_bits)),
        (ob.frame_index, ob.used_prior, ob.detections.len(), ob.reward.map(f32::to_bits))
    );
}

#[test]
fn multimodal_objective_preset_and_self_forcing_ode_steps_smoke() {
    let mm = OmniObjectiveConfig::multimodal();
    mm.validate().unwrap();
    assert_eq!(
        (
            mm.t_zero_prob,
            mm.logit_mean,
            mm.logit_std,
            mm.x1_loss_weighting,
            mm.flow_straightness_weight,
            mm.shortcut_consistency_weight,
            mm.l1_loss_weight,
            mm.edge_loss_weight,
            mm.laplacian_flow_weight
        ),
        (0.0, 0.0, 1.0, false, 0.0, 0.0, 0.0, 0.0, 0.0)
    );
    let def = OmniObjectiveConfig::default();
    assert!(
        def.t_zero_prob == 0.20
            && def.x1_loss_weighting
            && OmniObjectiveConfig::sota().motion_flow_weight == 2.0
            && OmniObjectiveConfig::sota_v2().laplacian_flow_weight == 0.25
    );

    let model = make_tiny_arena_model(4041, 2);
    let obj = OmniObjective::new(mm.clone()).unwrap();
    let mut rng = Rng::seed(4042);
    let x1 = Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut rng);
    let ctx = Tensor::randn([2, 6, 32, 32], 0.0, 0.5, &mut rng);
    let act = Tensor::from_vec(vec![0u32, 1, 2, 3], [2, 2]).unwrap();
    let boxes = vec![vec![mk_box(0, 0.5, 0.5, 0.2, 0.2)], vec![mk_box(1, 0.3, 0.6, 0.2, 0.2)]];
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
    assert!(loss.values().is_finite() && !loss.total.backward().unwrap().is_empty());

    let default_tcfg = OmniTrainConfig::default();
    assert_eq!(
        (
            default_tcfg.self_forcing_ode_steps,
            serde_json::from_str::<OmniTrainConfig>("{}").unwrap().self_forcing_ode_steps
        ),
        (1, 1)
    );
    assert!(OmniTrainConfig { self_forcing_ode_steps: 0, ..default_tcfg }.validate(model.config()).is_err());

    let ds_dir = TestDir::new("omni-multimodal-sf-ds");
    let ds = make_arena_world_ds(&ds_dir, 2, 8, true, 4043);
    for (bptt_steps, self_forcing_steps, seed, model_seed, label) in [
        (1, 1, 4045, 4051, "omni-multimodal-sf-bptt1"),
        (2, 1, 4046, 4052, "omni-multimodal-sf-bptt2"),
        (1, 2, 4060, 4061, "omni-multimodal-sf2-ode2"),
    ] {
        let out_dir = TestDir::new(label);
        let tcfg = OmniTrainConfig {
            epochs: 1,
            batch_size: 2,
            warmup_epochs: 0.0,
            use_ema: false,
            bptt_steps,
            self_forcing_prob: 1.0,
            self_forcing_steps,
            self_forcing_ode_steps: 2,
            val_every: 0,
            objective: mm.clone(),
            seed,
            ..OmniTrainConfig::default()
        };
        let mut trainer = OmniTrainer::new_world(
            make_tiny_arena_model(model_seed, 2),
            ds.clone(),
            None,
            tcfg,
            Some(out_dir.path().to_path_buf()),
        )
        .unwrap();
        let summary = trainer.run_steps(1, None, None).unwrap();
        assert!(summary.final_train_loss.is_finite() && summary.steps_completed == 1);
    }
}

#[test]
fn review_regressions_seed_precedence_clustering_order_unequal_horizons_and_latent() {
    let model = make_tiny_model(disc_action_cfg(), 2, 8, false, 5051);
    let frames = test_images(32, 32, &[3, 6]);
    let actions = disc_acts(&[0, 1]);
    let cfg_a = MultiFutureConfig::new(4).with_sample(sample_euler(2, false)).with_seed(101);
    let mut fc = MultiFutureForecaster::new(model, cfg_a.clone()).unwrap();
    fc.reset_broadcast(&frames, &[Action::Discrete(0)], None).unwrap();
    let out_a = fc.forecast(&actions).unwrap();

    fc.set_config(cfg_a.with_seed(909)).unwrap();
    let out_b = fc.forecast(&actions).unwrap();
    assert_ne!(out_a.consensus[0].latent_spread.to_bits(), out_b.consensus[0].latent_spread.to_bits());
    fc.reset_broadcast(&frames, &[Action::Discrete(0)], None).unwrap();
    assert_eq!(
        out_b.consensus[0].latent_spread.to_bits(),
        fc.forecast(&actions).unwrap().consensus[0].latent_spread.to_bits()
    );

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
    let (modes_fwd, modes_rev) =
        (cluster_trajectories(&forward, res, 0.13), cluster_trajectories(&reversed, res, 0.13));
    assert_eq!(modes_fwd.len(), modes_rev.len());
    for (a, b) in modes_fwd.iter().zip(&modes_rev) {
        assert_eq!(
            (a.mode_id, a.medoid_branch, &a.member_branches),
            (b.mode_id, b.medoid_branch, &b.member_branches)
        );
        assert!(a.member_branches.windows(2).all(|w| w[0] <= w[1]));
    }
    assert_eq!(modes_fwd[0].member_branches, vec![0, 1]);

    let empty_branch = FutureBranch { branch_id: 9, steps: Vec::new() };
    let non_empty = mk_branch(1, 0.50);
    assert!((trajectory_distance(&empty_branch, &non_empty, res) - 1.0).abs() < 1e-12);
    assert_eq!(cluster_trajectories(&[empty_branch, non_empty], res, 0.15).len(), 2);

    let latent_frames = test_images(128, 128, &[2, 5]);
    for (src, decode_frames) in
        [(FutureDecodeSource::ResolvedFrame, true), (FutureDecodeSource::FuturePyramid, false)]
    {
        let lcfg = MultiFutureConfig::new(2)
            .with_sample(sample_euler(2, false))
            .with_decode_source(src)
            .with_decode_frames(decode_frames)
            .with_seed(77);
        let mut lfc = MultiFutureForecaster::new(make_tiny_latent_model(5060), lcfg).unwrap();
        lfc.reset_broadcast(&latent_frames, &[Action::Discrete(0)], None).unwrap();
        let out = lfc.forecast(&[Action::Discrete(1)]).unwrap();
        assert_eq!(
            (out.resolution, out.branches.len(), out.branches[0].steps[0].frame.is_some()),
            ([128, 128], 2, decode_frames)
        );
        assert!(out.consensus[0].latent_spread.is_finite());
        if let Some(ref img) = out.branches[0].steps[0].frame {
            assert_eq!([img.width, img.height], [128, 128]);
        }
    }
}
