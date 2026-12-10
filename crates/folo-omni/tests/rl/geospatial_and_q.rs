//! Rigorous mathematical, finite-difference `grad_check`, GPU/CPU parity, and `.folo` IO tests
//! for `OmniRlFeatureMode::GeoSpatial`, TD-MPC2 `simnorm`, discrete distributional
//! `OmniQCriticEnsemble`, and Zero-Variance Exact Discrete Expected-Q Soft Policy Gradients.

use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{Device, Tensor, no_grad};
use folo_data::world::ActionSpace;
use folo_nn::Module;
use folo_test_support::TestDir;
use folo_world::{SampleConfig, SymlogTwoHot, WorldActionConfig};

use folo_omni::rl::{
    OmniRlFeatureMode, expected_q_actor_loss, extract_rl_features_from_ctx_mode,
    extract_rl_features_from_future_mode, extract_rl_features_from_state_mode, simnorm,
};
use folo_omni::{
    FoloOmniModel, FuturePyramid, OmniActorCritic, OmniActorCriticConfig, OmniCriticAgg, OmniError,
    OmniModelConfig, OmniPerceptionContext, OmniRolloutEngine, OmniScale, inspect_omni_actor_critic_meta,
    load_omni_actor_critic, load_omni_actor_critic_from_bytes, save_omni_actor_critic,
    write_omni_actor_critic_to_bytes,
};

use super::{assert_close, gpu, make_test_image, make_tiny_model};

fn map_omni_err(e: OmniError) -> folo_core::Error {
    folo_core::Error::InvalidArgument { op: "rl_geospatial_q_grad_check", msg: e.to_string() }
}

fn check_param_grads(params: &[Tensor], loss_fn: impl Fn() -> Tensor, eps: f32, atol: f32, rtol: f32) {
    let loss = loss_fn();
    let grads = loss.backward().unwrap();
    for (p_idx, p) in params.iter().enumerate() {
        let g = grads.get(p).expect("parameter must receive gradient").to_vec::<f32>().unwrap();
        let orig = p.to_vec::<f32>().unwrap();
        let step = (orig.len() / 4).max(1);
        for elem in (0..orig.len()).step_by(step) {
            let mut plus = orig.clone();
            plus[elem] += eps;
            let mut minus = orig.clone();
            minus[elem] -= eps;
            let f_plus = {
                let _ng = no_grad();
                p.copy_from(&Tensor::from_vec(plus, p.dims()).unwrap()).unwrap();
                loss_fn().item::<f32>().unwrap()
            };
            let f_minus = {
                let _ng = no_grad();
                p.copy_from(&Tensor::from_vec(minus, p.dims()).unwrap()).unwrap();
                loss_fn().item::<f32>().unwrap()
            };
            {
                let _ng = no_grad();
                p.copy_from(&Tensor::from_vec(orig.clone(), p.dims()).unwrap()).unwrap();
            }
            let num = (f_plus - f_minus) / (2.0 * eps);
            let ana = g[elem];
            assert!(
                (ana - num).abs() <= atol + rtol * ana.abs().max(num.abs()),
                "param[{p_idx}][{elem}]: analytic={ana}, numeric={num}"
            );
        }
    }
}

fn synthetic_ctx(n3: Tensor, s3: Tensor, delta_n3: Tensor, n5: Tensor) -> OmniPerceptionContext {
    let b = n3.dims()[0];
    OmniPerceptionContext {
        n4: n3.clone(),
        s4: s3.clone(),
        s5: s3.clone(),
        scene_vec: Tensor::zeros([b, 4]),
        n3,
        n5,
        s3,
        delta_n3,
    }
}

#[test]
fn geospatial_exact_moments_dipoles_quadrants_pairwise_and_resolutions() {
    // 1. Exact analytical verification on a 4x4 s3 grid and 1x1 n5 grid (matching 32x32 TinyTest).
    let (b, cn3, nc, cn5) = (1usize, 2usize, 3usize, 2usize);
    let n3 = Tensor::zeros([b, cn3, 4, 4]);
    let mut s3_data = vec![0.0f32; nc * 4 * 4];
    // Class 0 localized at top-left (y=0, x=0) => (u=-1, v=-1), m_0 = 1.0
    s3_data[0] = 1.0;
    // Class 1 localized at bottom-right (y=3, x=3) => (u=+1, v=+1), m_1 = 1.0
    s3_data[16 + 15] = 1.0;
    // Class 2 completely absent => m_2 = 0.0 -> zero moments & zero pairwise terms!
    let s3 = Tensor::from_vec(s3_data, [b, nc, 4, 4]).unwrap();

    // Motion dipole: channel 0 moves RIGHT (-1 at x=0, +1 at x=3); channel 1 moves LEFT (+1 at x=0, -1 at x=3).
    let mut dn3_data = vec![0.0f32; cn3 * 4 * 4];
    dn3_data[0] = -1.0; // ch0 (y=0, x=0, u=-1)
    dn3_data[3] = 1.0; // ch0 (y=0, x=3, u=+1) -> u*dn3 = (-1)(-1) + (1)(1) = +2 => mean = +2/16 = +0.125
    dn3_data[16] = 1.0; // ch1 (y=0, x=0, u=-1)
    dn3_data[16 + 3] = -1.0; // ch1 (y=0, x=3, u=+1) -> u*dn3 = -2 => mean = -0.125
    let delta_n3 = Tensor::from_vec(dn3_data, [b, cn3, 4, 4]).unwrap();

    // 1x1 n5 grid to verify single-cell quadrant broadcast!
    let n5 = Tensor::from_vec(vec![0.75f32, -0.5], [b, cn5, 1, 1]).unwrap();

    let ctx = synthetic_ctx(n3, s3, delta_n3, n5);
    let f_leg = extract_rl_features_from_ctx_mode(&ctx, None, OmniRlFeatureMode::LegacyPool).unwrap();
    let f_geo = extract_rl_features_from_ctx_mode(&ctx, None, OmniRlFeatureMode::GeoSpatial).unwrap();

    let leg_dim = 3 * cn3 + 2 * nc + 2 * cn5;
    let pairs = 3 * 2 / 2; // 3 pairs: (0,1), (0,2), (1,2)
    let geo_dim = leg_dim + 4 * nc + 3 * cn3 + 4 * nc + 4 * cn5 + 3 * pairs;
    assert_eq!(f_leg.feature_dim(), leg_dim);
    assert_eq!(f_geo.feature_dim(), geo_dim);

    let leg_v = f_leg.as_tensor().to_vec::<f32>().unwrap();
    let geo_v = f_geo.as_tensor().to_vec::<f32>().unwrap();

    // Prefix of GeoSpatial MUST match LegacyPool bit-for-bit!
    assert_eq!(&geo_v[..leg_dim], &leg_v[..]);

    // LegacyPool GAP(|delta_n3|) cannot distinguish rightward ch0 vs leftward ch1!
    let gap_abs_dn3_off = 2 * cn3 + 2 * nc;
    assert!((leg_v[gap_abs_dn3_off] - leg_v[gap_abs_dn3_off + 1]).abs() < 1e-6);

    // Inspect exact GeoSpatial extension layout:
    let mut off = leg_dim;
    // (a) Moments: [mu_x(nc), mu_y(nc), sigma_x(nc), sigma_y(nc)]
    let mu_x = &geo_v[off..off + nc];
    off += nc;
    let mu_y = &geo_v[off..off + nc];
    off += nc;
    let sigma_x = &geo_v[off..off + nc];
    off += nc;
    let sigma_y = &geo_v[off..off + nc];
    off += nc;
    assert!((mu_x[0] - (-1.0)).abs() < 1e-4, "class 0 mu_x={}", mu_x[0]);
    assert!((mu_y[0] - (-1.0)).abs() < 1e-4, "class 0 mu_y={}", mu_y[0]);
    assert!((mu_x[1] - 1.0).abs() < 1e-4, "class 1 mu_x={}", mu_x[1]);
    assert!((mu_y[1] - 1.0).abs() < 1e-4, "class 1 mu_y={}", mu_y[1]);
    assert!(mu_x[2].abs() < 1e-6 && mu_y[2].abs() < 1e-6, "absent class 2 moments must be 0");
    assert!(sigma_x[0] < 2e-3 && sigma_y[0] < 2e-3, "point mass class 0 spread ~sqrt(1e-6)");
    assert!(sigma_x[2].abs() < 1e-6 && sigma_y[2].abs() < 1e-6, "absent class 2 spread must be 0");

    // (b) Signed motion dipoles: [mean_dn3(cn3), dipole_x(cn3), dipole_y(cn3)]
    let mean_dn3 = &geo_v[off..off + cn3];
    off += cn3;
    let dipole_x = &geo_v[off..off + cn3];
    off += cn3;
    let _dipole_y = &geo_v[off..off + cn3];
    off += cn3;
    assert!(mean_dn3[0].abs() < 1e-6 && mean_dn3[1].abs() < 1e-6);
    assert!((dipole_x[0] - 0.125).abs() < 1e-5, "rightward dipole_x={}", dipole_x[0]);
    assert!((dipole_x[1] - (-0.125)).abs() < 1e-5, "leftward dipole_x={}", dipole_x[1]);

    // (c) 2x2 Quadrants on s3 [TL, TR, BL, BR] (each len nc): class 0 in TL (1/4=0.25), class 1 in BR (0.25).
    let q_s3 = &geo_v[off..off + 4 * nc];
    off += 4 * nc;
    assert!((q_s3[0] - 0.25).abs() < 1e-6, "s3 TL class 0");
    assert!(q_s3[nc].abs() < 1e-6 && q_s3[2 * nc].abs() < 1e-6 && q_s3[3 * nc].abs() < 1e-6);
    assert!((q_s3[3 * nc + 1] - 0.25).abs() < 1e-6, "s3 BR class 1");

    // 2x2 Quadrants on 1x1 n5: single cell [0.75, -0.5] broadcast identically across all 4 quadrants.
    let q_n5 = &geo_v[off..off + 4 * cn5];
    off += 4 * cn5;
    for q in 0..4 {
        assert!((q_n5[q * cn5] - 0.75).abs() < 1e-6);
        assert!((q_n5[q * cn5 + 1] - (-0.5)).abs() < 1e-6);
    }

    // (d) Pairwise relational geometry: [rel_dx(3), rel_dy(3), rel_dist(3)] for (0,1), (0,2), (1,2).
    let rel_dx = &geo_v[off..off + pairs];
    off += pairs;
    let rel_dy = &geo_v[off..off + pairs];
    off += pairs;
    let rel_dist = &geo_v[off..off + pairs];
    off += pairs;
    assert_eq!(off, geo_dim);
    assert!((rel_dx[0] - 2.0).abs() < 1e-4, "pair (0,1) dx={}", rel_dx[0]);
    assert!((rel_dy[0] - 2.0).abs() < 1e-4, "pair (0,1) dy={}", rel_dy[0]);
    assert!((rel_dist[0] - (8.0f32).sqrt()).abs() < 1e-4, "pair (0,1) dist={}", rel_dist[0]);
    // Pairs involving absent class 2 must be gated to 0.
    assert!(rel_dx[1].abs() < 1e-6 && rel_dy[1].abs() < 1e-6 && rel_dist[1].abs() < 1e-6);
    assert!(rel_dx[2].abs() < 1e-6 && rel_dy[2].abs() < 1e-6 && rel_dist[2].abs() < 1e-6);

    // 2. Verify resolution-independence across 32x32, 64x64, nc=1 (0 pairs), nc=15 (capped at K=12),
    //    mem_ch=0/8, AND exact parity between `ctx_mode` and `future_mode`!
    for (size, nc_case, mem_ch) in [([32, 32], 1usize, 0usize), ([32, 32], 15, 8), ([64, 64], 4, 4)] {
        let mcfg = OmniModelConfig::new(
            OmniScale::TinyTest,
            size,
            nc_case,
            2,
            WorldActionConfig::Discrete { num_actions: 4 },
        )
        .with_memory_channels(mem_ch)
        .with_reward_done(true)
        .with_object_prior(true);
        let model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(17 + nc_case as u64)).unwrap();
        model.eval();

        let ac_geo = OmniActorCriticConfig::for_model_geospatial(&mcfg);
        let want_dim =
            OmniActorCriticConfig::feature_dim_for_model_mode(&mcfg, OmniRlFeatureMode::GeoSpatial);
        assert_eq!(ac_geo.feature_dim, want_dim);
        assert_eq!(ac_geo.feature_mode, OmniRlFeatureMode::GeoSpatial);

        let ctx_in = Tensor::randn([2, 6, size[1], size[0]], 0.0, 0.5, &mut Rng::seed(21));
        let mem = (mem_ch > 0)
            .then(|| Tensor::randn([2, mem_ch, size[1] / 8, size[0] / 8], 0.0, 0.4, &mut Rng::seed(22)));
        let pctx = model.extract_perception_context(&ctx_in).unwrap();
        let fc =
            extract_rl_features_from_ctx_mode(&pctx, mem.as_ref(), OmniRlFeatureMode::GeoSpatial).unwrap();
        assert_eq!(fc.feature_dim(), want_dim);

        let prev_n3 = pctx.n3.sub(&pctx.delta_n3).unwrap();
        let fp = FuturePyramid { f3: pctx.n3.clone(), f4: pctx.n4.clone(), f5: pctx.n5.clone() };
        let ff = extract_rl_features_from_future_mode(
            &model,
            &fp,
            Some(&prev_n3),
            mem.as_ref(),
            OmniRlFeatureMode::GeoSpatial,
        )
        .unwrap();
        assert_close(ff.as_tensor(), fc.as_tensor(), 1e-5, 1e-5, "GeoSpatial ctx vs future parity");
    }

    // 3. Odd 3x3 grid works cleanly with exact symmetric quadrants.
    let odd_ctx = synthetic_ctx(
        Tensor::randn([2, 3, 3, 3], 0.0, 0.5, &mut Rng::seed(31)),
        Tensor::randn([2, 2, 3, 3], 0.0, 0.5, &mut Rng::seed(32)).sigmoid().unwrap(),
        Tensor::randn([2, 3, 3, 3], 0.0, 0.5, &mut Rng::seed(33)),
        Tensor::randn([2, 4, 3, 3], 0.0, 0.5, &mut Rng::seed(34)),
    );
    let f_odd = extract_rl_features_from_ctx_mode(&odd_ctx, None, OmniRlFeatureMode::GeoSpatial).unwrap();
    assert_eq!(f_odd.batch_size(), 2);
    assert!(f_odd.as_tensor().to_vec::<f32>().unwrap().iter().all(|v| v.is_finite()));
}

#[test]
fn finite_difference_grad_check_geospatial_simnorm_q_critic_and_expected_q() {
    let gc = GradCheck { eps: 5e-3, atol: 5e-3, rtol: 3e-2, max_checks: 32, seed: 2026 };

    // 1. GeoSpatial feature pooling finite-difference grad_check wrt s3, delta_n3, and n5!
    {
        let mut rng = Rng::seed(5001);
        let n3 = Tensor::randn([2, 2, 4, 4], 0.0, 0.5, &mut rng);
        // Keep a clear margin above the runner-up max in each (b, c) map so central differences
        // at eps = 2e-3 do not straddle the non-smooth `max([2, 3])` argmax switch.
        let mut s3_vals =
            Tensor::randn([2, 3, 4, 4], 0.0, 0.4, &mut rng).sigmoid().unwrap().to_vec::<f32>().unwrap();
        for bc in 0..6 {
            let slice = &mut s3_vals[bc * 16..(bc + 1) * 16];
            let (max_i, _) = slice.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).unwrap();
            slice[max_i] += 0.25;
        }
        let s3 = Tensor::from_vec(s3_vals, [2, 3, 4, 4]).unwrap();
        let dn3 = Tensor::randn([2, 2, 4, 4], 0.0, 0.5, &mut rng);
        let n5 = Tensor::randn([2, 2, 2, 2], 0.0, 0.5, &mut rng);
        let f_dim = extract_rl_features_from_ctx_mode(
            &synthetic_ctx(n3.clone(), s3.clone(), dn3.clone(), n5.clone()),
            None,
            OmniRlFeatureMode::GeoSpatial,
        )
        .unwrap()
        .feature_dim();
        let proj = Tensor::randn([2, f_dim], 0.0, 0.4, &mut rng);
        let gc_geo = GradCheck { eps: 2e-3, atol: 3e-3, rtol: 2e-2, max_checks: 48, seed: 2026 };

        grad_check_with(
            |ins| {
                let ctx = synthetic_ctx(n3.clone(), ins[0].clone(), ins[1].clone(), ins[2].clone());
                let f = extract_rl_features_from_ctx_mode(&ctx, None, OmniRlFeatureMode::GeoSpatial)
                    .map_err(map_omni_err)?;
                f.as_tensor().mul(&proj)?.sum_all()
            },
            &[s3, dn3, n5],
            &gc_geo,
        )
        .expect("GeoSpatial pooling grad_check");
    }

    // 2. TD-MPC2 SimNorm simplex invariant + finite-difference grad_check.
    {
        let mut rng = Rng::seed(5002);
        let x = Tensor::randn([3, 16], 0.0, 0.8, &mut rng);
        let y = simnorm(&x, 4).unwrap();
        // L1 norm per sample equals `groups` (= 4.0) identically!
        let l1 = y.abs().unwrap().sum(1, false).unwrap().to_vec::<f32>().unwrap();
        for &v in &l1 {
            assert!((v - 4.0).abs() < 1e-5, "SimNorm L1 norm must equal groups=4, got {v}");
        }
        let w = Tensor::randn([3, 16], 0.0, 0.5, &mut rng);
        grad_check_with(
            |ins| {
                let s = simnorm(&ins[0], 4).map_err(map_omni_err)?;
                s.mul(&w)?.sum_all()
            },
            std::slice::from_ref(&x),
            &gc,
        )
        .expect("SimNorm grad_check");
    }

    // 3. OmniQCriticEnsemble + SimNorm + gather_action_q_logits + twohot_loss grad_check.
    {
        let mut rng = Rng::seed(5003);
        let cfg = OmniActorCriticConfig {
            feature_dim: 8,
            action: WorldActionConfig::Discrete { num_actions: 4 },
            hidden_dim: 16,
            num_layers: 2,
            num_critics: 2,
            critic_agg: OmniCriticAgg::Min,
            twohot: SymlogTwoHot::new(15, 8.0).unwrap(),
            simnorm_groups: 4,
            use_q_critic: true,
            ..OmniActorCriticConfig::default()
        };
        let ac = OmniActorCritic::new(cfg, &mut rng).unwrap();
        // Zero-init Q-critics must start at exact 0.0 for all (s, a)!
        let feats = Tensor::randn([3, 8], 0.0, 0.7, &mut rng);
        let q0 = ac.predict_q_values(&feats).unwrap().to_vec::<f32>().unwrap();
        assert!(q0.iter().all(|v| v.abs() < 1e-6), "zero-init Q-critic must start at 0.0");

        // Perturb Q output heads so non-trivial gradients flow through every parameter.
        {
            let _ng = no_grad();
            for nt in ac.active_critics_module().named_tensors() {
                if nt.name.ends_with(".out.weight") {
                    nt.tensor.copy_from(&Tensor::randn(nt.tensor.dims(), 0.0, 0.25, &mut rng)).unwrap();
                }
            }
        }
        let act_idx = Tensor::from_vec(vec![0u32, 2, 3], [3, 1]).unwrap();
        let targets = Tensor::from_vec(vec![-2.0f32, 0.5, 4.5], [3]).unwrap();
        let weights = Tensor::from_vec(vec![1.0f32, 0.75, 1.25], [3]).unwrap();

        grad_check_with(
            |ins| {
                let q_list = ac.forward_q_critic_logits(&ins[0]).map_err(map_omni_err)?;
                let g0 = ac.gather_action_q_logits(&q_list[0], &act_idx).map_err(map_omni_err)?;
                let g1 = ac.gather_action_q_logits(&q_list[1], &act_idx).map_err(map_omni_err)?;
                let l0 = ac.twohot_loss_from_logits(&g0, &targets, Some(&weights)).map_err(map_omni_err)?;
                let l1 = ac.twohot_loss_from_logits(&g1, &targets, Some(&weights)).map_err(map_omni_err)?;
                l0.add(&l1)?.mul_scalar(0.5)
            },
            std::slice::from_ref(&feats),
            &gc,
        )
        .expect("OmniQCriticEnsemble input grad_check");

        check_param_grads(
            &ac.critic_parameters(),
            || {
                let q_list = ac.forward_q_critic_logits(&feats).unwrap();
                let g0 = ac.gather_action_q_logits(&q_list[0], &act_idx).unwrap();
                let g1 = ac.gather_action_q_logits(&q_list[1], &act_idx).unwrap();
                let l0 = ac.twohot_loss_from_logits(&g0, &targets, Some(&weights)).unwrap();
                let l1 = ac.twohot_loss_from_logits(&g1, &targets, Some(&weights)).unwrap();
                l0.add(&l1).unwrap().mul_scalar(0.5).unwrap()
            },
            1e-3,
            3e-3,
            2e-2,
        );
    }

    // 4. Zero-Variance Exact Discrete Expected-Q Soft Policy Gradient grad_check (unclipped + clipped).
    {
        let mut rng = Rng::seed(5004);
        let cfg = OmniActorCriticConfig {
            feature_dim: 8,
            action: WorldActionConfig::Discrete { num_actions: 4 },
            hidden_dim: 16,
            num_layers: 2,
            num_critics: 2,
            simnorm_groups: 4,
            use_q_critic: true,
            unimix: 0.02,
            ..OmniActorCriticConfig::default()
        };
        let ac = OmniActorCritic::new(cfg, &mut rng).unwrap();
        let feats = Tensor::randn([3, 8], 0.0, 0.7, &mut rng);
        let q_vals = Tensor::randn([3, 4], 0.0, 1.5, &mut rng);
        let weights = Tensor::from_vec(vec![1.0f32, 0.8, 1.2], [3]).unwrap();

        // 4a. Unclipped Exact Expected-Q Soft PG (hold baseline `pi_fixed` constant across finite-diff
        // perturbations since `E_{a~pi}[Q - E_{pi}[Q]] == 0` identically if `pi_base` varies with theta).
        let pi_fixed = {
            let _ng = no_grad();
            ac.forward_actor(&feats).unwrap().discrete_probs().unwrap().detach()
        };
        grad_check_with(
            |ins| {
                let dist = ac.forward_actor(&ins[0]).map_err(map_omni_err)?;
                let (loss, _) = expected_q_actor_loss(
                    &dist,
                    &q_vals,
                    Some(&pi_fixed),
                    2.0,
                    0.05,
                    0.0,
                    true,
                    Some(&weights),
                )
                .map_err(map_omni_err)?;
                Ok(loss)
            },
            std::slice::from_ref(&feats),
            &gc,
        )
        .expect("Expected-Q unclipped actor input grad_check");

        check_param_grads(
            &ac.actor.parameters(),
            || {
                let dist = ac.forward_actor(&feats).unwrap();
                expected_q_actor_loss(&dist, &q_vals, Some(&pi_fixed), 2.0, 0.05, 0.0, true, Some(&weights))
                    .unwrap()
                    .0
            },
            1e-3,
            3e-3,
            2e-2,
        );

        // 4b. PPO-clipped Exact Expected-Q with distinct `pi_old` (away from clip kinks).
        let pi_old = Tensor::from_vec(
            vec![0.25f32, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25],
            [3, 4],
        )
        .unwrap();
        check_param_grads(
            &ac.actor.parameters(),
            || {
                let dist = ac.forward_actor(&feats).unwrap();
                expected_q_actor_loss(&dist, &q_vals, Some(&pi_old), 1.5, 0.02, 0.2, false, Some(&weights))
                    .unwrap()
                    .0
            },
            1e-3,
            3e-3,
            2e-2,
        );
    }
}

#[test]
fn gpu_vs_cpu_parity_geospatial_simnorm_q_critic_and_expected_q() {
    let Some(dev) = gpu() else {
        return;
    };
    let sample_1 = SampleConfig { num_steps: 1, ..SampleConfig::default() };
    let model_cpu = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, 601);
    let mut model_gpu = model_cpu.clone_weights().unwrap();
    model_gpu.to_device(dev).unwrap();
    model_gpu.eval();

    let ac_cfg = OmniActorCriticConfig::sota_for_model(model_cpu.config())
        .with_hidden_dim(32)
        .with_num_layers(2)
        .with_num_critics(2)
        .with_twohot(SymlogTwoHot::new(31, 10.0).unwrap());
    let mut rng = Rng::seed(602);
    let ac_cpu = OmniActorCritic::new(ac_cfg, &mut rng).unwrap();
    {
        let _ng = no_grad();
        for nt in ac_cpu.active_critics_module().named_tensors() {
            if nt.name.ends_with(".out.weight") {
                nt.tensor.copy_from(&Tensor::randn(nt.tensor.dims(), 0.0, 0.25, &mut rng)).unwrap();
            }
        }
    }
    ac_cpu.eval();
    let mut ac_gpu = ac_cpu.clone_weights().unwrap();
    ac_gpu.to_device(dev).unwrap();
    ac_gpu.eval();

    let frames = vec![make_test_image(32, 32, 3), make_test_image(32, 32, 8)];
    let mut eng_cpu = OmniRolloutEngine::new(model_cpu, sample_1, 11).unwrap();
    let mut eng_gpu = OmniRolloutEngine::new(model_gpu, sample_1, 11).unwrap();
    eng_cpu.reset_frames(&frames, Some(11)).unwrap();
    eng_gpu.reset_frames(&frames, Some(11)).unwrap();

    // 1. GeoSpatial features GPU vs CPU parity.
    let f_cpu = extract_rl_features_from_state_mode(
        eng_cpu.omni_model(),
        eng_cpu.state(),
        OmniRlFeatureMode::GeoSpatial,
    )
    .unwrap();
    let f_gpu = extract_rl_features_from_state_mode(
        eng_gpu.omni_model(),
        eng_gpu.state(),
        OmniRlFeatureMode::GeoSpatial,
    )
    .unwrap();
    assert_close(f_gpu.as_tensor(), f_cpu.as_tensor(), 3e-3, 3e-3, "GPU vs CPU GeoSpatial features");

    // 2. Q-values, expected V(s), per-member values, and Expected-Q loss GPU vs CPU parity.
    let q_cpu = ac_cpu.predict_q_values(f_cpu.as_tensor()).unwrap();
    let q_gpu = ac_gpu.predict_q_values(f_gpu.as_tensor()).unwrap();
    assert_close(&q_gpu, &q_cpu, 4e-3, 4e-3, "GPU vs CPU Q-values");

    let v_cpu = ac_cpu.predict_value(f_cpu.as_tensor()).unwrap();
    let v_gpu = ac_gpu.predict_value(f_gpu.as_tensor()).unwrap();
    assert_close(&v_gpu, &v_cpu, 4e-3, 4e-3, "GPU vs CPU expected V(s)");

    let d_cpu = ac_cpu.forward_actor(f_cpu.as_tensor()).unwrap();
    let d_gpu = ac_gpu.forward_actor(f_gpu.as_tensor()).unwrap();
    let (l_cpu, e_cpu) = expected_q_actor_loss(&d_cpu, &q_cpu, None, 1.5, 0.01, 0.0, true, None).unwrap();
    let (l_gpu, e_gpu) = expected_q_actor_loss(&d_gpu, &q_gpu, None, 1.5, 0.01, 0.0, true, None).unwrap();
    assert_close(&l_gpu, &l_cpu, 5e-3, 5e-3, "GPU vs CPU expected-Q loss");
    assert_close(&e_gpu, &e_cpu, 3e-3, 3e-3, "GPU vs CPU expected-Q entropy");

    // 3. `select_action` seamlessly uses GeoSpatial mode on both CPU and GPU!
    let space = ActionSpace::Discrete { names: vec!["a0".into(), "a1".into(), "a2".into(), "a3".into()] };
    let a_cpu =
        ac_cpu.select_action(eng_cpu.omni_model(), eng_cpu.state(), &space, true, &mut Rng::seed(1)).unwrap();
    let a_gpu =
        ac_gpu.select_action(eng_gpu.omni_model(), eng_gpu.state(), &space, true, &mut Rng::seed(1)).unwrap();
    assert_eq!(a_cpu, a_gpu);
}

#[test]
fn folo_io_roundtrip_geospatial_q_critic_simnorm_and_legacy_v1_compat() {
    let dir = TestDir::new("omni-rl-sota-io");
    let space = ActionSpace::Discrete {
        names: vec!["noop".into(), "up".into(), "down".into(), "left".into(), "right".into()],
    };
    let mut rng = Rng::seed(707);
    let cfg = OmniActorCriticConfig {
        feature_dim: 40,
        action: WorldActionConfig::Discrete { num_actions: 5 },
        hidden_dim: 32,
        num_layers: 2,
        num_critics: 2,
        critic_agg: OmniCriticAgg::Min,
        twohot: SymlogTwoHot::new(21, 10.0).unwrap(),
        unimix: 0.02,
        feature_mode: OmniRlFeatureMode::GeoSpatial,
        simnorm_groups: 8,
        use_q_critic: true,
        ..OmniActorCriticConfig::default()
    };
    assert!(cfg.arch_name().contains("-geo-sn8-q"));

    let mut model = OmniActorCritic::new(cfg.clone(), &mut rng).unwrap();
    {
        let _ng = no_grad();
        for nt in model.active_critics_module().named_tensors() {
            if nt.name.ends_with(".out.weight") {
                nt.tensor.copy_from(&Tensor::randn(nt.tensor.dims(), 0.0, 0.3, &mut rng)).unwrap();
            }
        }
        model.ema_update_targets(0.4).unwrap();
    }
    model.return_normalizer.update(&[-5.0, 0.0, 3.0, 12.0]).unwrap();
    model.eval();

    // 1. In-memory bytes round-trip (wasm32-clean path) — v2 fields bump spec to 2.
    let bytes = write_omni_actor_critic_to_bytes(&model, &space, None).unwrap();
    let (loaded_bytes, meta_bytes) = load_omni_actor_critic_from_bytes(bytes, Device::Cpu).unwrap();
    assert_eq!(meta_bytes.spec, folo_omni::OMNI_RL_FORMAT_SPEC);
    assert_eq!(meta_bytes.config, cfg);
    assert_eq!(meta_bytes.config.feature_mode, OmniRlFeatureMode::GeoSpatial);
    assert_eq!(meta_bytes.config.simnorm_groups, 8);
    assert!(meta_bytes.config.use_q_critic);

    // 2. Disk round-trip + header inspect.
    let path = dir.path().join("sota_q.folo");
    save_omni_actor_critic(&path, &model, &space, None).unwrap();
    let inspected = inspect_omni_actor_critic_meta(&path).unwrap();
    assert_eq!(inspected, meta_bytes);
    let (loaded_disk, _) = load_omni_actor_critic(&path, Device::Cpu).unwrap();

    let feats = Tensor::randn([4, 40], 0.0, 1.0, &mut rng);
    for loaded in [&loaded_bytes, &loaded_disk] {
        assert_close(
            &loaded.predict_q_values(&feats).unwrap(),
            &model.predict_q_values(&feats).unwrap(),
            0.0,
            0.0,
            "live Q-critic parity",
        );
        assert_close(
            &loaded.predict_target_q_values(&feats).unwrap(),
            &model.predict_target_q_values(&feats).unwrap(),
            0.0,
            0.0,
            "target Q-critic parity",
        );
        assert_close(
            &loaded.predict_value(&feats).unwrap(),
            &model.predict_value(&feats).unwrap(),
            0.0,
            0.0,
            "expected V(s) parity",
        );
        for nt in loaded.active_target_critics_module().named_tensors() {
            assert!(!nt.tensor.requires_grad(), "target Q-critic `{}` must remain frozen", nt.name);
        }
    }

    // 3. Explicit v1 JSON backward-compatibility check (old metadata omits feature_mode/simnorm_groups/use_q_critic).
    let v1_json = serde_json::json!({
        "feature_dim": 16,
        "action": { "kind": "discrete", "num_actions": 3 },
        "hidden_dim": 32,
        "num_layers": 2,
        "num_critics": 2,
        "critic_agg": "min",
        "unimix": 0.01
    });
    let parsed_v1: OmniActorCriticConfig = serde_json::from_value(v1_json).unwrap();
    assert_eq!(parsed_v1.feature_mode, OmniRlFeatureMode::LegacyPool);
    assert_eq!(parsed_v1.simnorm_groups, 0);
    assert!(!parsed_v1.use_q_critic);
    parsed_v1.validate().unwrap();

    // 4. Config validation rejects invalid simnorm_groups and continuous use_q_critic.
    assert!(cfg.clone().with_simnorm_groups(7).validate().is_err());
    let bad_cont_q = OmniActorCriticConfig {
        feature_dim: 16,
        action: WorldActionConfig::Continuous { dim: 2 },
        use_q_critic: true,
        ..OmniActorCriticConfig::default()
    };
    assert!(bad_cont_q.validate().is_err());
}
