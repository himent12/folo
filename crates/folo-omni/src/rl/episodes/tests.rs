//! Unit tests for `rl::episodes` internal helpers.

use folo_world::SymlogTwoHot;

use super::*;
use crate::rl::config::OmniActorCriticConfig;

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
fn offline_q_critic_uses_1step_expected_sarsa_not_off_policy_lambda() {
    let fdim = 6;
    let cached = dummy_cached(3, fdim, OmniRlFeatureMode::GeoSpatial, vec![1.0, 100.0]);
    let q_cfg = OmniActorCriticConfig {
        feature_dim: fdim,
        action: WorldActionConfig::Discrete { num_actions: 2 },
        hidden_dim: 8,
        num_layers: 1,
        num_critics: 1,
        twohot: SymlogTwoHot::new(21, 10.0).unwrap(),
        feature_mode: OmniRlFeatureMode::GeoSpatial,
        use_q_critic: true,
        ..OmniActorCriticConfig::default()
    };
    let v_cfg = OmniActorCriticConfig { use_q_critic: false, ..q_cfg.clone() };
    let q_ac = OmniActorCritic::new(q_cfg, &mut Rng::seed(1)).unwrap();
    let v_ac = OmniActorCritic::new(v_cfg, &mut Rng::seed(1)).unwrap();

    let q_tgts = sample_offline_critic_batch(
        std::slice::from_ref(&cached),
        &q_ac,
        32,
        0.9,
        0.95,
        Device::Cpu,
        &mut Rng::seed(7),
    )
    .unwrap()
    .unwrap()
    .targets
    .to_vec::<f32>()
    .unwrap();
    assert!(q_tgts.iter().any(|&v| (v - 1.0).abs() < 1e-4), "Q-critic t=0 must be 1.0: {q_tgts:?}");
    assert!(q_tgts.iter().all(|&v| (v - 1.0).abs() < 1e-4 || (v - 100.0).abs() < 1e-3));

    let v_tgts = sample_offline_critic_batch(&[cached], &v_ac, 32, 0.9, 0.95, Device::Cpu, &mut Rng::seed(7))
        .unwrap()
        .unwrap()
        .targets
        .to_vec::<f32>()
        .unwrap();
    assert!(
        v_tgts.iter().any(|&v| (v - 86.5).abs() < 1e-3),
        "V-critic t=0 must use lambda=0.95 (86.5): {v_tgts:?}"
    );
}

#[test]
fn prioritized_sampling_exact_global_proportion_and_mode_guard() {
    let ep_short = dummy_cached(2, 4, OmniRlFeatureMode::LegacyPool, vec![0.0]);
    let mut ep_long = dummy_cached(20, 4, OmniRlFeatureMode::LegacyPool, vec![0.0; 19]);
    let eps = [ep_short.clone(), ep_long.clone()];
    let mut rng = Rng::seed(42);
    let coords = sample_prioritized_transition_coords(&eps, 4000, 0.6, &mut rng);
    let ep0_hits = coords.iter().filter(|&&(e, _)| e == 0).count();
    assert!((120..=280).contains(&ep0_hits), "expected ~200 hits for 1/20 transition, got {ep0_hits}");

    ep_long.transition_priorities[5] = 9.0;
    let coords_skew = sample_prioritized_transition_coords(&[ep_short.clone(), ep_long], 4000, 1.0, &mut rng);
    let hot_hits = coords_skew.iter().filter(|&&(e, t)| e == 1 && t == 5).count();
    assert!((1100..=1500).contains(&hot_hits), "expected ~1285 hot hits (9/28), got {hot_hits}");

    assert!(
        pack_cached_features_tensor(&[ep_short], &[(0, 0)], 4, OmniRlFeatureMode::GeoSpatial, Device::Cpu)
            .is_err()
    );
}
