//! Mathematical unit tests for DreamerV3 survival-weighted TD(λ) returns,
//! `ReturnNormalizer`, and `.folo` (`folo.task = "omni-rl"`) round-trip persistence.

use folo_core::rng::Rng;
use folo_core::{Device, Tensor, no_grad};
use folo_data::world::ActionSpace;
use folo_nn::Module;
use folo_test_support::TestDir;
use folo_world::{SymlogTwoHot, WorldActionConfig};

use folo_omni::{
    OMNI_RL_FAMILY, OMNI_RL_FORMAT_SPEC, OMNI_RL_TASK, OmniActorCritic, OmniActorCriticConfig, OmniCriticAgg,
    ReturnNormalizer, compute_imagination_lambda_returns, compute_survival_weights,
    inspect_omni_actor_critic_meta, load_omni_actor_critic, load_omni_actor_critic_from_bytes,
    omni_rl_task_kind, save_omni_actor_critic, write_omni_actor_critic_to_bytes,
};

use super::assert_close;

#[test]
fn imagination_lambda_returns_and_survival_weights_exact() {
    // Horizon H = 3, Batch B = 2:
    // Branch 0 stays alive (alive = 1.0); Branch 1 has partial survival [0.5, 0.0, 1.0].
    let rewards = vec![vec![1.0, 2.0], vec![3.0, 4.0], vec![5.0, 6.0]];
    let alives = vec![vec![1.0, 0.5], vec![1.0, 0.0], vec![1.0, 1.0]];
    let v = vec![vec![10.0, 20.0], vec![11.0, 21.0], vec![12.0, 22.0], vec![13.0, 23.0]];

    // 1. TD(0) (`lambda = 0.0`): G_h = r_h + gamma * alive_h * V(s_{h+1})
    let gamma = 0.9f32;
    let td0 = compute_imagination_lambda_returns(&rewards, &alives, &v, gamma, 0.0).unwrap();
    assert_eq!(td0.len(), 3);
    assert!((td0[0][0] - (1.0 + 0.9 * 1.0 * 11.0)).abs() < 1e-5);
    assert!((td0[1][0] - (3.0 + 0.9 * 1.0 * 12.0)).abs() < 1e-5);
    assert!((td0[2][0] - (5.0 + 0.9 * 1.0 * 13.0)).abs() < 1e-5);
    assert!((td0[0][1] - (2.0 + 0.9 * 0.5 * 21.0)).abs() < 1e-5);
    assert!((td0[1][1] - 4.0).abs() < 1e-6, "alive=0 cuts bootstrap cleanly");
    assert!((td0[2][1] - (6.0 + 0.9 * 1.0 * 23.0)).abs() < 1e-5);

    // 2. Monte Carlo (`lambda = 1.0`) with terminal bootstrap V(s_H):
    let mc = compute_imagination_lambda_returns(&rewards, &alives, &v, gamma, 1.0).unwrap();
    let b0_h2 = 5.0 + 0.9 * 13.0;
    let b0_h1 = 3.0 + 0.9 * b0_h2;
    let b0_h0 = 1.0 + 0.9 * b0_h1;
    assert!((mc[2][0] - b0_h2).abs() < 1e-4);
    assert!((mc[1][0] - b0_h1).abs() < 1e-4);
    assert!((mc[0][0] - b0_h0).abs() < 1e-4);

    // Branch 1 terminates at h=1 (alive=0.0): G_1 = 4.0, G_0 = 2.0 + 0.9 * 0.5 * 4.0 = 3.8.
    assert!((mc[1][1] - 4.0).abs() < 1e-6);
    assert!((mc[0][1] - (2.0 + 0.9 * 0.5 * 4.0)).abs() < 1e-5);

    // 3. Intermediate `lambda = 0.95`: exact backward recursion check.
    let lam = 0.95f64;
    let td_lam = compute_imagination_lambda_returns(&rewards, &alives, &v, gamma, lam as f32).unwrap();
    let g2 = 5.0 + 0.9 * 13.0;
    let g1 = 3.0 + 0.9 * ((1.0 - lam) * 12.0 + lam * g2);
    let g0 = 1.0 + 0.9 * ((1.0 - lam) * 11.0 + lam * g1);
    assert!((f64::from(td_lam[0][0]) - g0).abs() < 1e-4);
    assert!((f64::from(td_lam[1][0]) - g1).abs() < 1e-4);
    assert!((f64::from(td_lam[2][0]) - g2).abs() < 1e-4);

    // 4. Survival weights: w_0 = 1, w_h = prod_{k<h} (gamma * alive_k)
    let sw = compute_survival_weights(&alives, gamma).unwrap();
    assert!((sw[0][0] - 1.0).abs() < 1e-6);
    assert!((sw[1][0] - 0.9).abs() < 1e-6);
    assert!((sw[2][0] - 0.81).abs() < 1e-6);
    assert!((sw[0][1] - 1.0).abs() < 1e-6);
    assert!((sw[1][1] - 0.45).abs() < 1e-6);
    assert!((sw[2][1] - 0.0).abs() < 1e-6);

    // 5. Empty horizon and invalid input guards.
    assert!(compute_imagination_lambda_returns(&[], &[], &[], gamma, 0.95).unwrap().is_empty());
    assert!(compute_imagination_lambda_returns(&rewards, &alives, &v, 1.5, 0.95).is_err());
    assert!(compute_imagination_lambda_returns(&rewards, &alives, &v, gamma, -0.1).is_err());
    assert!(compute_imagination_lambda_returns(&rewards, &alives[..2], &v, gamma, 0.95).is_err());
    assert!(compute_imagination_lambda_returns(&rewards, &alives, &v[..3], gamma, 0.95).is_err());
    let mut bad_alives = alives.clone();
    bad_alives[0][0] = 1.2;
    assert!(compute_imagination_lambda_returns(&rewards, &bad_alives, &v, gamma, 0.95).is_err());
}

#[test]
fn return_normalizer_percentiles_floor_scale_invariance_and_ema() {
    let mut norm = ReturnNormalizer::new(0.9, 1.0).unwrap();
    assert!(!norm.initialized);
    assert_eq!(norm.scale(), 1.0);

    // Near-constant values must clamp to `floor = 1.0` so noise is not amplified.
    let tiny = vec![5.0, 5.01, 5.02, 5.03, 5.04];
    let s0 = norm.update(&tiny).unwrap();
    assert!(norm.initialized);
    assert_eq!(s0, 1.0);

    // Exact scale invariance on wide return distributions (100x scaling -> identical advantages).
    let base: Vec<f32> = (0..101).map(|i| i as f32).collect(); // 5th = 5.0, 95th = 95.0 -> span = 90.0
    let scaled: Vec<f32> = base.iter().map(|&x| x * 100.0).collect(); // span = 9000.0
    let mut n1 = ReturnNormalizer::new(0.95, 1.0).unwrap();
    let mut n2 = ReturnNormalizer::new(0.95, 1.0).unwrap();
    let s1 = n1.update(&base).unwrap();
    let s2 = n2.update(&scaled).unwrap();
    assert!((s1 - 90.0).abs() < 1e-4);
    assert!((s2 - 9000.0).abs() < 1e-2);
    let baseline1 = vec![50.0; base.len()];
    let baseline2 = vec![5000.0; scaled.len()];
    let adv1 = n1.normalize_advantages(&base, &baseline1).unwrap();
    let adv2 = n2.normalize_advantages(&scaled, &baseline2).unwrap();
    for (a, b) in adv1.iter().zip(&adv2) {
        assert!((a - b).abs() < 1e-5, "scale invariance mismatch: {a} vs {b}");
    }

    // EMA convergence toward a new distribution range [100, 300] (span 180).
    let shifted: Vec<f32> = (0..101).map(|i| 100.0 + 2.0 * (i as f32)).collect();
    for _ in 0..140 {
        n1.update(&shifted).unwrap();
    }
    assert!((n1.ema_lo - 110.0).abs() < 1.0, "ema_lo={} failed to converge to ~110", n1.ema_lo);
    assert!((n1.ema_hi - 290.0).abs() < 1.0, "ema_hi={} failed to converge to ~290", n1.ema_hi);
    assert!((n1.scale() - 180.0).abs() < 1.5);

    // Invalid inputs rejected.
    assert!(ReturnNormalizer::new(1.0, 1.0).is_err());
    assert!(ReturnNormalizer::new(0.9, 0.0).is_err());
    assert!(n1.update(&[]).is_err());
    assert!(n1.update(&[1.0, f32::NAN]).is_err());
}

#[test]
fn omni_rl_folo_roundtrip_discrete_and_continuous_bytes_and_disk() {
    let dir = TestDir::new("omni-rl-io");
    let cases: [(WorldActionConfig, ActionSpace, OmniCriticAgg, &str); 2] = [
        (
            WorldActionConfig::Discrete { num_actions: 5 },
            ActionSpace::Discrete {
                names: vec!["noop".into(), "up".into(), "down".into(), "l".into(), "r".into()],
            },
            OmniCriticAgg::Min,
            "discrete.folo",
        ),
        (
            WorldActionConfig::Continuous { dim: 3 },
            ActionSpace::Continuous {
                dim: 3,
                low: vec![-1.0, 0.0, -2.0],
                high: vec![1.0, 2.0, 2.0],
                names: vec!["steer".into(), "gas".into(), "yaw".into()],
            },
            OmniCriticAgg::Mean,
            "continuous.folo",
        ),
    ];

    for (act_cfg, space, agg, fname) in cases {
        let mut rng = Rng::seed(42);
        let cfg = OmniActorCriticConfig {
            feature_dim: 24,
            action: act_cfg,
            hidden_dim: 32,
            num_layers: 2,
            num_critics: 3,
            critic_agg: agg,
            twohot: SymlogTwoHot::new(21, 10.0).unwrap(),
            unimix: 0.02,
            log_std_min: -4.0,
            log_std_max: 1.5,
            ..OmniActorCriticConfig::default()
        };
        let mut model = OmniActorCritic::new(cfg.clone(), &mut rng).unwrap();

        // Perturb critic and target_critic distinctly so round-trip verifies BOTH namespaces independently.
        {
            let _ng = no_grad();
            for nt in model.critics.named_tensors() {
                if nt.name.ends_with(".out.weight") {
                    nt.tensor.copy_from(&Tensor::randn(nt.tensor.dims(), 0.0, 0.25, &mut rng)).unwrap();
                }
            }
            model.ema_update_targets(0.35).unwrap();
        }
        model.return_normalizer.update(&[-12.0, 0.0, 8.0, 25.0, 40.0]).unwrap();
        model.eval();

        // 1. In-memory bytes round-trip (wasm32-clean path).
        let bytes =
            write_omni_actor_critic_to_bytes(&model, &space, Some(serde_json::json!({"iter": 7}))).unwrap();
        let (loaded_bytes, meta_bytes) = load_omni_actor_critic_from_bytes(bytes, Device::Cpu).unwrap();
        assert_eq!(meta_bytes.family, OMNI_RL_FAMILY);
        assert_eq!(meta_bytes.spec, 1);
        assert_eq!(OMNI_RL_FORMAT_SPEC, 2);
        assert_eq!(meta_bytes.config, cfg);
        assert_eq!(meta_bytes.action_space, space);
        assert_eq!(loaded_bytes.return_normalizer, model.return_normalizer);
        assert_eq!(omni_rl_task_kind().to_string(), OMNI_RL_TASK);

        // 2. Native disk atomic save / inspect / load round-trip.
        let path = dir.path().join(fname);
        save_omni_actor_critic(&path, &model, &space, None).unwrap();
        let inspected = inspect_omni_actor_critic_meta(&path).unwrap();
        assert_eq!(inspected, meta_bytes);
        let (loaded_disk, _) = load_omni_actor_critic(&path, Device::Cpu).unwrap();

        // Verify bit-identical actor, live critic, and target critic outputs!
        let feats = Tensor::randn([4, 24], 0.0, 1.0, &mut rng);
        for loaded in [&loaded_bytes, &loaded_disk] {
            let v_orig = model.predict_value(&feats).unwrap();
            let v_load = loaded.predict_value(&feats).unwrap();
            assert_close(&v_orig, &v_load, 0.0, 0.0, "live critic value parity");

            let tv_orig = model.predict_target_value(&feats).unwrap();
            let tv_load = loaded.predict_target_value(&feats).unwrap();
            assert_close(&tv_orig, &tv_load, 0.0, 0.0, "target critic value parity");

            let ent_orig = model.forward_actor(&feats).unwrap().entropy().unwrap();
            let ent_load = loaded.forward_actor(&feats).unwrap().entropy().unwrap();
            assert_close(&ent_orig, &ent_load, 0.0, 0.0, "actor entropy parity");

            // Target critics must stay frozen (`requires_grad == false`).
            for nt in loaded.target_critics.named_tensors() {
                assert!(!nt.tensor.requires_grad(), "target critic `{}` should be frozen", nt.name);
            }
        }
    }

    // Wrong `folo.task` (e.g. a FoloOmniModel file) must be rejected cleanly.
    let omni_model = super::make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 1, 0, 5);
    let omni_meta =
        folo_omni::OmniWeightsMeta::new(omni_model.config().clone(), folo_world::OdeSolver::Euler, 1, None)
            .unwrap();
    let omni_bytes = folo_omni::write_omni_weights_to_bytes(&omni_model, &omni_meta, None).unwrap();
    assert!(
        load_omni_actor_critic_from_bytes(omni_bytes, Device::Cpu).is_err(),
        "loading a folo.task=omni file as omni-rl must fail"
    );
}
