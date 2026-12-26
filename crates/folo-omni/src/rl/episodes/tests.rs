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
    let model_cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        2,
        3,
        WorldActionConfig::Discrete { num_actions: 2 },
    )
    .with_o2o_head(true);
    let mut model = FoloOmniModel::new(model_cfg, &mut rng).unwrap();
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
    let reference = extract_rl_features_from_ctx_mode(
        &model.extract_perception_context(&windows).unwrap(),
        None,
        ac.feature_mode,
    )
    .unwrap();
    for ((_, t), row) in
        coords.into_iter().zip(reference.as_tensor().to_vec::<f32>().unwrap().chunks_exact(ac.feature_dim))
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
    for ac in [&q_ac, &v_ac] {
        let weight = ac
            .active_target_critics_module()
            .named_tensors()
            .into_iter()
            .find(|nt| nt.name == "0.out.weight")
            .unwrap()
            .tensor;
        let mut rng = Rng::seed(7);
        let values = (0..weight.numel()).map(|_| rng.uniform(-0.5, 0.5)).collect();
        weight.copy_from(&Tensor::from_vec(values, weight.dims()).unwrap()).unwrap();
    }
    let obs = Tensor::from_slice(&cached.features, [3, fdim]).unwrap();
    let vals = q_ac.predict_target_value(&obs).unwrap().to_vec::<f32>().unwrap();
    assert!(vals[1].abs() > 1e-3 && (vals[1] - vals[0]).abs() > 1e-3);
    let mut truncated = cached.clone();
    truncated.episode.dones[0] = DoneFlag::Truncated;
    let batch = sample_offline_critic_batch(
        &[cached.clone(), truncated],
        &q_ac,
        32,
        0.9,
        0.95,
        Device::Cpu,
        &mut Rng::seed(7),
    )
    .unwrap()
    .unwrap();
    for (action, target) in batch
        .discrete_actions
        .unwrap()
        .to_vec::<u32>()
        .unwrap()
        .into_iter()
        .zip(batch.targets.to_vec::<f32>().unwrap())
    {
        assert!((target - if action == 1 { 1.0 + 0.9 * vals[1] } else { 100.0 }).abs() < 1e-4);
    }

    let vals = v_ac.predict_target_value(&obs).unwrap().to_vec::<f32>().unwrap();
    let mut short = dummy_cached(2, fdim, OmniRlFeatureMode::GeoSpatial, vec![-2.0]);
    short.features[..fdim].fill(0.0);
    short.episode.dones[0] = DoneFlag::Truncated;
    let batch =
        sample_offline_critic_batch(&[cached, short], &v_ac, 32, 0.9, 0.95, Device::Cpu, &mut Rng::seed(7))
            .unwrap()
            .unwrap();
    let mut seen = [false; 3];
    for (row, target) in
        batch.feats.to_vec::<f32>().unwrap().chunks_exact(fdim).zip(batch.targets.to_vec::<f32>().unwrap())
    {
        let (idx, expected) = match row[0] {
            0.5 => (0, 1.0 + 0.9 * (0.05 * vals[1] + 0.95 * 100.0)),
            -1.0 => (1, 100.0),
            0.0 => (2, -2.0 + 0.9 * vals[0]),
            _ => unreachable!(),
        };
        seen[idx] = true;
        assert!((target - expected).abs() < 1e-4);
    }
    assert!(seen.into_iter().all(|s| s));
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
    let coords_skew = sample_prioritized_transition_coords(&[ep_short.clone(), ep_long], 4000, 1.0, &mut rng);
    assert!((1100..=1500).contains(&coords_skew.iter().filter(|&&(e, t)| e == 1 && t == 5).count()));
    assert!(
        pack_cached_features_tensor(&[ep_short], &[(0, 0)], 4, OmniRlFeatureMode::GeoSpatial, Device::Cpu)
            .is_err()
    );
}
