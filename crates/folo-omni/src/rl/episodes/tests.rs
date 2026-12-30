//! Unit tests for `rl::episodes` internal helpers.

use folo_world::SymlogTwoHot;

use super::*;
use crate::rl::config::OmniActorCriticConfig;

#[test]
fn replay_matches_context_windows_across_resets_and_chunk_boundary() {
    use crate::rl::extract_rl_features_from_ctx_mode;
    use crate::{OmniModelConfig, OmniScale};
    use folo_api::OmniPlanObjective;
    use folo_nn::Module;

    let _ng = no_grad();
    let mut rng = Rng::seed(23);
    let mcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        2,
        3,
        WorldActionConfig::Discrete { num_actions: 2 },
    )
    .with_o2o_head(true);
    let mut model = FoloOmniModel::new(mcfg, &mut rng).unwrap();
    model.set_head_mode(HeadMode::O2o).unwrap();
    model.eval();
    let ac = OmniActorCriticConfig::for_model_geospatial(model.config());
    let mut cfg = OmniRlTrainConfig::default();
    cfg.nms.conf = 0.0;
    cfg.objectives.push(OmniPlanObjective::KeepVisible { class_name: "0".into(), bonus: 0.5 });
    let scorer = ObjectAwareBranchScorer::for_model(cfg.objectives.clone(), &model).unwrap();
    let mut ep = OmniRlEpisode {
        num_frames: 34,
        frame_shape: [3, 32, 32],
        frames: (0..34 * 3 * 32 * 32).map(|_| rng.uniform(-1.0, 1.0)).collect(),
        actions_discrete: vec![0; 33],
        actions_continuous: vec![],
        rewards: Some((0..33).map(|i| i as f32).collect()),
        dones: vec![DoneFlag::Running; 33],
    };
    (ep.dones[30], ep.dones[32]) = (DoneFlag::Terminated, DoneFlag::Truncated);
    let cached =
        build_cached_episode(&model, ep, ac.feature_dim, ac.feature_mode, &scorer, &cfg, 1.0).unwrap();
    let coords = [(0, 0), (0, 31), (0, 32), (0, 33)];
    let windows = pack_context_tensors(&[&cached.episode], &coords, 3, Device::Cpu, DType::F32).unwrap();
    let ref_f = extract_rl_features_from_ctx_mode(
        &model.extract_perception_context(&windows).unwrap(),
        None,
        ac.feature_mode,
    )
    .unwrap();
    for ((_, t), row) in
        coords.into_iter().zip(ref_f.as_tensor().to_vec::<f32>().unwrap().chunks_exact(ac.feature_dim))
    {
        assert!(cached.feature_slice(t).iter().zip(row).all(|(a, b)| (a - b).abs() < 1e-4), "frame {t}");
    }
    let scores = cached.scored_rewards.unwrap();
    assert!(scores.len() == 33 && scores.iter().enumerate().all(|(t, &v)| v == t as f32 + 0.5));
}

fn dummy_cached(num_frames: usize, fdim: usize, mode: OmniRlFeatureMode, rews: Vec<f32>) -> CachedRlEpisode {
    let t_len = num_frames - 1;
    let ep = OmniRlEpisode {
        num_frames,
        frame_shape: [1, 1, 1],
        frames: vec![0.0; num_frames],
        actions_discrete: vec![0; t_len],
        actions_continuous: Vec::new(),
        rewards: Some(rews.clone()),
        dones: vec![DoneFlag::Running; t_len],
    };
    CachedRlEpisode::new(ep, vec![0.5; num_frames * fdim], fdim, mode, Some(rews), 1.0)
}

/// Give the first target critic a random output layer, so its values depend on the features.
fn perturb_critics(ac: &OmniActorCritic) {
    let tensors = ac.active_target_critics_module().named_tensors();
    let w = &tensors.iter().find(|nt| nt.name == "0.out.weight").unwrap().tensor;
    let mut rng = Rng::seed(7);
    let vals = (0..w.numel()).map(|_| rng.uniform(-0.5, 0.5)).collect();
    w.copy_from(&Tensor::from_vec(vals, w.dims()).unwrap()).unwrap();
}

#[test]
fn offline_q_targets_use_one_step_and_value_traces_keep_sample_order() {
    let fdim = 6;
    let mut cached = dummy_cached(3, fdim, OmniRlFeatureMode::GeoSpatial, vec![1.0, 100.0]);
    (cached.episode.actions_discrete, cached.episode.dones[1]) = (vec![1, 0], DoneFlag::Terminated);
    let q_cfg = OmniActorCriticConfig {
        feature_dim: fdim,
        action: WorldActionConfig::Discrete { num_actions: 2 },
        hidden_dim: 8,
        num_layers: 1,
        num_critics: 1,
        twohot: SymlogTwoHot::new(21, 10.0).unwrap(),
        feature_mode: OmniRlFeatureMode::GeoSpatial,
        use_q_critic: true,
        ..Default::default()
    };
    let q_ac = OmniActorCritic::new(q_cfg.clone(), &mut Rng::seed(1)).unwrap();
    let v_ac =
        OmniActorCritic::new(OmniActorCriticConfig { use_q_critic: false, ..q_cfg }, &mut Rng::seed(1))
            .unwrap();

    let _ng = no_grad();
    cached.features[fdim..2 * fdim].fill(-1.0);
    [&q_ac, &v_ac].into_iter().for_each(perturb_critics);
    let obs = Tensor::from_slice(&cached.features, [3, fdim]).unwrap();
    let vals = q_ac.predict_target_value(&obs).unwrap().to_vec::<f32>().unwrap();
    assert!(vals[1].abs() > 1e-3 && (vals[1] - vals[0]).abs() > 1e-3);
    let mut truncated = cached.clone();
    truncated.episode.dones[0] = DoneFlag::Truncated;
    let sample_b = |eps: &[CachedRlEpisode], ac: &OmniActorCritic| {
        let draw = OfflineCriticDraw::sample(eps, ac, 32, 0.95, Device::Cpu, &mut Rng::seed(7));
        let draw = draw.unwrap().unwrap();
        let host = draw.bootstrap().to_vec();
        draw.finish(eps, &host, 0.9, 0.95).unwrap()
    };
    let batch = sample_b(&[cached.clone(), truncated], &q_ac);
    for (act, tgt) in batch
        .discrete_actions
        .unwrap()
        .to_vec::<u32>()
        .unwrap()
        .into_iter()
        .zip(batch.targets.to_vec::<f32>().unwrap())
    {
        assert!((tgt - if act == 1 { 1.0 + 0.9 * vals[1] } else { 100.0 }).abs() < 1e-4);
    }

    let vals = v_ac.predict_target_value(&obs).unwrap().to_vec::<f32>().unwrap();
    let mut short = dummy_cached(2, fdim, OmniRlFeatureMode::GeoSpatial, vec![-2.0]);
    short.features[..fdim].fill(0.0);
    short.episode.dones[0] = DoneFlag::Truncated;
    let batch = sample_b(&[cached, short], &v_ac);
    let mut seen = [false; 3];
    for (row, tgt) in
        batch.feats.to_vec::<f32>().unwrap().chunks_exact(fdim).zip(batch.targets.to_vec::<f32>().unwrap())
    {
        let (idx, exp) = match row[0] {
            0.5 => (0, 1.0 + 0.9 * (0.05 * vals[1] + 0.95 * 100.0)),
            -1.0 => (1, 100.0),
            0.0 => (2, -2.0 + 0.9 * vals[0]),
            _ => unreachable!(),
        };
        seen[idx] = true;
        assert!((tgt - exp).abs() < 1e-4);
    }
    assert!(seen.into_iter().all(|s| s));
}

#[test]
fn long_value_traces_span_chunks_and_match_whole_episode_returns() {
    let (fdim, frames, lambda) = (4, 900, 0.95);
    let mode = OmniRlFeatureMode::LegacyPool;
    let episodes = [0, 1].map(|e| {
        let rewards = (0..frames - 1).map(|t| ((t * 7 + e * 3) % 11) as f32 * 0.1).collect();
        let mut cached = dummy_cached(frames, fdim, mode, rewards);
        cached.features = (0..frames * fdim).map(|i| ((i + e) % 13) as f32 * 0.1 - 0.6).collect();
        cached
    });
    let cfg = OmniActorCriticConfig { feature_dim: fdim, hidden_dim: 8, num_layers: 1, ..Default::default() };
    let ac = OmniActorCritic::new(cfg, &mut Rng::seed(1)).unwrap();
    perturb_critics(&ac);

    let _ng = no_grad();
    let draw = OfflineCriticDraw::sample(&episodes, &ac, 32, lambda, Device::Cpu, &mut Rng::seed(7));
    let draw = draw.unwrap().unwrap();
    let (coords, host) = (draw.coords.clone(), draw.bootstrap().to_vec());
    assert_eq!(host.len(), 2);
    assert_eq!(host[0].dims(), [TRACE_CHUNK]);
    let targets = draw.finish(&episodes, &host, 0.9, lambda).unwrap().targets.to_vec::<f32>().unwrap();
    let returns = episodes.each_ref().map(|cached| {
        let obs = Tensor::from_slice(&cached.features, [frames, fdim]).unwrap();
        let values = ac.predict_target_value(&obs).unwrap().to_vec::<f32>().unwrap();
        let rewards = cached.scored_rewards.as_ref().unwrap();
        compute_lambda_returns(rewards, &cached.episode.dones, &values, 0.9, lambda).unwrap()
    });
    for (&(e, t), got) in coords.iter().zip(targets) {
        let want = returns[e][t];
        assert!((got - want).abs() < 1e-4, "episode {e} step {t}: {got} vs {want}");
    }
}

#[test]
fn prioritized_sampling_exact_global_proportion_and_mode_guard() {
    let ep_short = dummy_cached(2, 4, OmniRlFeatureMode::LegacyPool, vec![0.0]);
    let mut ep_long = dummy_cached(20, 4, OmniRlFeatureMode::LegacyPool, vec![0.0; 19]);
    let mut rng = Rng::seed(42);
    let coords =
        sample_prioritized_transition_coords(&[ep_short.clone(), ep_long.clone()], 4000, 0.6, &mut rng);
    assert!((120..=280).contains(&coords.iter().filter(|&&(e, _)| e == 0).count()));
    ep_long.transition_priorities[5] = 9.0;
    let skew = sample_prioritized_transition_coords(&[ep_short.clone(), ep_long], 4000, 1.0, &mut rng);
    assert!((1100..=1500).contains(&skew.iter().filter(|&&(e, t)| e == 1 && t == 5).count()));
    assert!(
        pack_cached_features_tensor(&[ep_short], &[(0, 0)], 4, OmniRlFeatureMode::GeoSpatial, Device::Cpu)
            .is_err()
    );
}

#[test]
fn pixel_identity_lut_matches_codec_encode_bit_for_bit() {
    let mut rgb = Vec::with_capacity(256 * 3);
    for v in 0..=255u8 {
        rgb.extend_from_slice(&[v, 255 - v, v.wrapping_mul(37)]);
    }
    let mut fast = vec![0.0f32; 256 * 3];
    pack_rgb_neg_one(&rgb, 16, 16, &mut fast);
    let mut zero_one = vec![0.0f32; 256 * 3];
    let lut01 = &crate::engine::helpers::U8_TO_ZERO_ONE_LUT;
    let (r, rest) = zero_one.split_at_mut(256);
    let (g, b) = rest.split_at_mut(256);
    for (idx, px) in rgb.as_chunks::<3>().0.iter().enumerate() {
        r[idx] = lut01[px[0] as usize];
        g[idx] = lut01[px[1] as usize];
        b[idx] = lut01[px[2] as usize];
    }
    let reference = folo_world::PIXEL_IDENTITY_CODEC
        .encode(&Tensor::from_vec(zero_one, [1, 3, 16, 16]).unwrap())
        .unwrap()
        .to_vec::<f32>()
        .unwrap();
    assert_eq!(fast.len(), reference.len());
    for (i, (a, b)) in fast.iter().zip(&reference).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "pixel mismatch at index {i}: {a} vs {b}");
    }
}

#[test]
fn collect_env_episodes_cached_episode_matches_build_cached_episode_bit_for_bit() {
    use crate::rl::{OmniActorCritic, OmniActorCriticConfig, OmniRlTrainer};
    use crate::{OmniModelConfig, OmniScale};
    use folo_api::OmniPlanObjective;
    use folo_data::world::{EnvConfig, create_env};

    for (mode, use_o2o, use_p2, need_dets, ctx_len, mem_ch) in [
        (OmniRlFeatureMode::LegacyPool, false, false, false, 4, 4),
        (OmniRlFeatureMode::GeoSpatial, false, false, true, 4, 4),
        (OmniRlFeatureMode::GeoSpatial, true, true, true, 3, 0),
        (OmniRlFeatureMode::ObjectRelations, false, false, true, 4, 4),
        (OmniRlFeatureMode::ObjectRelations, true, false, false, 1, 0),
    ] {
        let mut rng = Rng::seed(7001 + ctx_len as u64);
        let mcfg = OmniModelConfig::new(
            OmniScale::TinyTest,
            [32, 32],
            4,
            ctx_len,
            WorldActionConfig::Discrete { num_actions: 9 },
        )
        .with_class_names(vec!["player".into(), "star".into(), "bouncer".into(), "wall".into()])
        .with_memory_channels(mem_ch)
        .with_o2o_head(use_o2o)
        .with_p2_head(use_p2);
        mcfg.validate().unwrap();
        let mut model = FoloOmniModel::new(mcfg.clone(), &mut rng).unwrap();
        if use_o2o {
            model.set_head_mode(HeadMode::O2o).unwrap();
        }
        let ac_cfg = OmniActorCriticConfig::for_model_mode(&mcfg, mode)
            .with_hidden_dim(16)
            .with_num_layers(1)
            .with_num_critics(1);
        let ac = OmniActorCritic::new(ac_cfg, &mut rng).unwrap();
        let mut objectives = vec![OmniPlanObjective::NeuralReward { weight: 1.0 }];
        if need_dets {
            objectives.push(OmniPlanObjective::KeepVisible { class_name: "star".into(), bonus: 0.75 });
        }
        let mut tcfg = OmniRlTrainConfig::default()
            .with_batch_size(2)
            .with_imagination_horizon(1)
            .with_offline_critic_weight(0.5)
            .with_objectives(objectives)
            .with_seed(808);
        tcfg.nms.conf = 0.0;

        let mut env = create_env(
            "arena",
            EnvConfig { resolution: [32, 32], fps: 15.0, max_steps: 10, continuous: Some(false) },
        )
        .unwrap();
        let seed_ep = OmniRlEpisode {
            num_frames: 2,
            frame_shape: [3, 32, 32],
            frames: vec![0.0; 2 * 3 * 32 * 32],
            actions_discrete: vec![0],
            actions_continuous: Vec::new(),
            rewards: Some(vec![0.0]),
            dones: vec![DoneFlag::Running],
        };
        let mut tr =
            OmniRlTrainer::from_episodes(model, ac, env.action_space(), tcfg, vec![seed_ep]).unwrap();
        let rep = tr.collect_env_episodes(env.as_mut(), 2, 5, true, None).unwrap();
        assert_eq!(rep.episodes_collected, 2);
        assert_eq!(tr.episodes.len(), 3);

        for ep_idx in 1..3 {
            let collected = &tr.episodes[ep_idx];
            let rebuilt = build_cached_episode(
                tr.world_model(),
                collected.episode.clone(),
                collected.feature_dim,
                collected.feature_mode,
                &tr.scorer,
                &tr.cfg,
                collected.priority,
            )
            .unwrap();
            assert_eq!(collected.features.len(), rebuilt.features.len(), "mode={mode:?} ep={ep_idx}");
            for (j, (a, b)) in collected.features.iter().zip(&rebuilt.features).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "feature bit mismatch mode={mode:?} o2o={use_o2o} p2={use_p2} dets={need_dets} ep={ep_idx} idx={j}: {a} vs {b}"
                );
            }
            assert_eq!(
                collected.scored_rewards.as_ref().map(|v| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>()),
                rebuilt.scored_rewards.as_ref().map(|v| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>()),
                "scored_rewards bit mismatch mode={mode:?} o2o={use_o2o} p2={use_p2} dets={need_dets}"
            );
            assert_eq!(collected.transition_priorities, rebuilt.transition_priorities);
        }
    }
}

#[test]
fn collect_env_episodes_bounds_capacity_on_early_termination_with_huge_max_steps() {
    use crate::rl::{OmniActorCritic, OmniActorCriticConfig, OmniRlTrainer};
    use crate::{OmniModelConfig, OmniScale};
    use folo_data::world::{Action, ActionSpace, EnvConfig, Environment, StepInfo, StepOut, create_env};

    struct OneStepEnv(Box<dyn Environment>);
    impl Environment for OneStepEnv {
        fn name(&self) -> &'static str {
            self.0.name()
        }
        fn action_space(&self) -> ActionSpace {
            self.0.action_space()
        }
        fn resolution(&self) -> [u32; 2] {
            self.0.resolution()
        }
        fn fps(&self) -> f32 {
            self.0.fps()
        }
        fn reset(&mut self, seed: u64) -> StepOut {
            self.0.reset(seed)
        }
        fn step(&mut self, action: &Action) -> StepOut {
            let mut out = self.0.step(action);
            out.done = DoneFlag::Terminated;
            out
        }
        fn render(&self) -> folo_data::Image {
            self.0.render()
        }
        fn state_info(&self) -> StepInfo {
            self.0.state_info()
        }
        fn clone_box(&self) -> Box<dyn Environment> {
            Box::new(Self(self.0.clone_box()))
        }
    }

    let mut rng = Rng::seed(7101);
    let mcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        4,
        4,
        WorldActionConfig::Discrete { num_actions: 9 },
    )
    .with_class_names(vec!["player".into(), "star".into(), "bouncer".into(), "wall".into()])
    .with_memory_channels(4);
    let model = FoloOmniModel::new(mcfg.clone(), &mut rng).unwrap();
    let ac = OmniActorCritic::new(
        OmniActorCriticConfig::for_model_mode(&mcfg, OmniRlFeatureMode::GeoSpatial)
            .with_hidden_dim(16)
            .with_num_layers(1)
            .with_num_critics(1),
        &mut Rng::seed(7102),
    )
    .unwrap();
    let mut env = OneStepEnv(
        create_env(
            "arena",
            EnvConfig { resolution: [32, 32], fps: 15.0, max_steps: 10, continuous: Some(false) },
        )
        .unwrap(),
    );
    let seed_ep = OmniRlEpisode {
        num_frames: 2,
        frame_shape: [3, 32, 32],
        frames: vec![0.0; 2 * 3 * 32 * 32],
        actions_discrete: vec![0],
        actions_continuous: Vec::new(),
        rewards: Some(vec![0.0]),
        dones: vec![DoneFlag::Running],
    };
    let mut tr = OmniRlTrainer::from_episodes(
        model,
        ac,
        env.action_space(),
        OmniRlTrainConfig::default().with_batch_size(2).with_seed(7103),
        vec![seed_ep],
    )
    .unwrap();
    // Large max_steps must not overflow capacity arithmetic or leave huge over-allocated vectors
    // inside persistent replay after immediate termination.
    let rep = tr.collect_env_episodes(&mut env, 1, 100_000, true, None).unwrap();
    assert_eq!(rep.transitions_collected, 1);
    let cached = &tr.episodes[1];
    assert_eq!(cached.episode.num_frames, 2);
    assert!(
        cached.episode.frames.capacity() <= cached.episode.frames.len() + cached.episode.frame_elems(),
        "oversized frames cap {} vs len {}",
        cached.episode.frames.capacity(),
        cached.episode.frames.len()
    );
    assert!(
        cached.features.capacity() <= cached.features.len() + cached.feature_dim,
        "oversized features cap {} vs len {}",
        cached.features.capacity(),
        cached.features.len()
    );
}

#[test]
fn collect_env_episodes_gpu_batched_readback_matches_build_cached_episode_f32_and_f16() {
    use crate::rl::{OmniActorCritic, OmniActorCriticConfig, OmniRlTrainer};
    use crate::{OmniModelConfig, OmniScale};
    use folo_data::world::{EnvConfig, create_env};
    use folo_nn::Module;

    let Ok(ctx) = folo_gpu::GpuContext::shared() else {
        return;
    };
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        return;
    }
    let Ok(gpu_dev) = folo_gpu::init() else {
        return;
    };
    let mut dtypes = vec![DType::F32];
    if ctx.caps().shader_f16 {
        dtypes.push(DType::F16);
    }

    for dt in dtypes {
        let tol = if dt == DType::F16 { 5e-2f32 } else { 1e-3f32 };
        for mode in [OmniRlFeatureMode::GeoSpatial, OmniRlFeatureMode::ObjectRelations] {
            let mut rng = Rng::seed(7201);
            let mcfg = OmniModelConfig::new(
                OmniScale::TinyTest,
                [32, 32],
                4,
                4,
                WorldActionConfig::Discrete { num_actions: 9 },
            )
            .with_class_names(vec!["player".into(), "star".into(), "bouncer".into(), "wall".into()])
            .with_memory_channels(4);
            let mut model = FoloOmniModel::new(mcfg.clone(), &mut rng).unwrap();
            model.to_device(gpu_dev).unwrap();
            if dt == DType::F16 {
                model.to_dtype(DType::F16).unwrap();
            }
            let ac = OmniActorCritic::new(
                OmniActorCriticConfig::for_model_mode(&mcfg, mode)
                    .with_hidden_dim(16)
                    .with_num_layers(1)
                    .with_num_critics(1),
                &mut Rng::seed(7202),
            )
            .unwrap();
            let mut env = create_env(
                "arena",
                EnvConfig { resolution: [32, 32], fps: 15.0, max_steps: 10, continuous: Some(false) },
            )
            .unwrap();
            let tcfg = OmniRlTrainConfig::default()
                .with_device(gpu_dev)
                .with_batch_size(2)
                .with_imagination_horizon(2)
                .with_offline_critic_weight(0.5)
                .with_seed(7203);
            let seed_ep = OmniRlEpisode {
                num_frames: 2,
                frame_shape: [3, 32, 32],
                frames: vec![0.0; 2 * 3 * 32 * 32],
                actions_discrete: vec![0],
                actions_continuous: Vec::new(),
                rewards: Some(vec![0.0]),
                dones: vec![DoneFlag::Running],
            };
            let mut tr =
                OmniRlTrainer::from_episodes(model, ac, env.action_space(), tcfg, vec![seed_ep]).unwrap();
            let rep = tr.collect_env_episodes(env.as_mut(), 1, 4, true, None).unwrap();
            assert_eq!(rep.episodes_collected, 1);
            let collected = &tr.episodes[1];
            let rebuilt = build_cached_episode(
                tr.world_model(),
                collected.episode.clone(),
                collected.feature_dim,
                collected.feature_mode,
                &tr.scorer,
                &tr.cfg,
                collected.priority,
            )
            .unwrap();
            assert_eq!(collected.features.len(), rebuilt.features.len());
            for (j, (&a, &b)) in collected.features.iter().zip(&rebuilt.features).enumerate() {
                assert!(a.is_finite() && b.is_finite(), "non-finite GPU feature {dt:?} {mode:?}[{j}]");
                assert!(
                    (a - b).abs() <= tol + 1e-3 * b.abs(),
                    "GPU feature mismatch {dt:?} {mode:?}[{j}]: {a} vs {b} (tol={tol})"
                );
            }
        }
    }
}
