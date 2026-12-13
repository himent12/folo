//! Tests for `OmniActorCritic` (`LegacyPool` & `GeoSpatial`), TD-MPC2 `simnorm`, discrete
//! `OmniQCriticEnsemble`, Expected-Q Soft PG, `SymlogTwoHot`, DreamerV3 TD(λ) & `ReturnNormalizer`,
//! finite-difference `grad_check`, GPU vs CPU parity, and `.folo` (`omni-rl` v1 & v2) IO.

use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{Device, Tensor, no_grad};
use folo_data::world::{Action, ActionSpace};
use folo_nn::Module;
use folo_test_support::TestDir;
use folo_world::{SymlogTwoHot, WorldActionConfig};

use folo_omni::rl::{
    OmniRlFeatureMode, expected_q_actor_loss, extract_rl_features_from_ctx_mode,
    extract_rl_features_from_future_mode, extract_rl_features_from_state_mode, simnorm,
};
use folo_omni::{
    BatchedOmniRolloutEngine, FoloOmniModel, FuturePyramid, OMNI_RL_FAMILY, OMNI_RL_TASK, OmniActorCritic,
    OmniActorCriticConfig, OmniActorCriticMeta, OmniCriticAgg, OmniRolloutEngine, ReturnNormalizer,
    compute_imagination_lambda_returns, compute_survival_weights, extract_rl_features_from_batched_state,
    extract_rl_features_from_ctx, extract_rl_features_from_future, extract_rl_features_from_state,
    inspect_omni_actor_critic_meta, load_omni_actor_critic, load_omni_actor_critic_from_bytes,
    omni_rl_task_kind, save_omni_actor_critic, write_omni_actor_critic_to_bytes,
};

use super::{
    assert_close, check_param_grads, disc_space, gpu, make_test_image, make_tiny_model, map_err,
    perturb_critic_out_weights, sample_1_det, small_sota_ac_cfg, synthetic_ctx, tiny_disc_cfg,
};

#[test]
fn feature_extraction_geospatial_moments_zero_init_and_twohot_parity() {
    let sample_1 = sample_1_det();
    // 1. LegacyPool layouts, state/ctx/future/batched parity, zero-init invariants.
    for mem_ch in [0usize, 8] {
        let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, mem_ch, 11);
        let ac_cfg = OmniActorCriticConfig::for_model(model.config())
            .with_hidden_dim(32)
            .with_num_layers(2)
            .with_num_critics(2);
        ac_cfg.validate().unwrap();
        let expected_dim = OmniActorCriticConfig::feature_dim_for_model(model.config());
        assert_eq!(ac_cfg.feature_dim, expected_dim);

        let mut eng = OmniRolloutEngine::new(model, sample_1, 7).unwrap();
        eng.reset_frames(&[make_test_image(32, 32, 0), make_test_image(32, 32, 1)], Some(7)).unwrap();
        let step = eng.step(&Action::Discrete(1)).unwrap();
        let st = eng.state();
        let f_st = extract_rl_features_from_state(eng.omni_model(), st).unwrap();
        let pctx = eng.omni_model().extract_perception_context(&st.context).unwrap();
        let f_ctx = extract_rl_features_from_ctx(&pctx, st.memory.as_ref()).unwrap();
        assert_close(f_st.as_tensor(), f_ctx.as_tensor(), 1e-5, 1e-5, "state vs ctx");
        assert_eq!(
            extract_rl_features_from_future(
                eng.omni_model(),
                step.future_pyramid.as_ref().unwrap(),
                None,
                st.memory.as_ref()
            )
            .unwrap()
            .as_tensor()
            .dims(),
            &[1, expected_dim]
        );

        let mut bat = BatchedOmniRolloutEngine::new(
            make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, mem_ch, 11),
            sample_1,
            4,
            7,
        )
        .unwrap();
        bat.reset_from_rollout_state(st).unwrap();
        let f_bat = extract_rl_features_from_batched_state(bat.omni_model(), bat.state(), Some(2)).unwrap();
        assert_close(&f_bat.as_tensor().narrow(0, 0, 1).unwrap(), f_st.as_tensor(), 1e-5, 1e-5, "batched[0]");

        let ac = OmniActorCritic::new(ac_cfg, &mut Rng::seed(99)).unwrap();
        assert!(ac.predict_value(f_st.as_tensor()).unwrap().to_vec::<f32>().unwrap()[0].abs() < 1e-6);
        assert!(
            (ac.forward_actor(f_st.as_tensor()).unwrap().entropy().unwrap().to_vec::<f32>().unwrap()[0]
                - 4.0f32.ln())
            .abs()
                < 0.05
        );
    }

    // 2. GeoSpatial exact moments, dipoles, 2x2 quadrants, pairwise relational geometry & resolution invariance.
    let (cn3, nc, cn5) = (2usize, 3usize, 2usize);
    let mut s3_data = vec![0.0f32; nc * 16];
    s3_data[0] = 1.0;
    s3_data[31] = 1.0;
    let mut dn3_data = vec![0.0f32; cn3 * 16];
    dn3_data[0] = -1.0;
    dn3_data[3] = 1.0;
    dn3_data[16] = 1.0;
    dn3_data[19] = -1.0;
    let ctx = synthetic_ctx(
        Tensor::zeros([1, cn3, 4, 4]),
        Tensor::from_vec(s3_data, [1, nc, 4, 4]).unwrap(),
        Tensor::from_vec(dn3_data, [1, cn3, 4, 4]).unwrap(),
        Tensor::from_vec(vec![0.75f32, -0.5], [1, cn5, 1, 1]).unwrap(),
    );
    let f_leg = extract_rl_features_from_ctx_mode(&ctx, None, OmniRlFeatureMode::LegacyPool).unwrap();
    let f_geo = extract_rl_features_from_ctx_mode(&ctx, None, OmniRlFeatureMode::GeoSpatial).unwrap();
    let leg_dim = 3 * cn3 + 2 * nc + 2 * cn5;
    let pairs = 3;
    let geo_dim = leg_dim + 4 * nc + 3 * cn3 + 4 * nc + 4 * cn5 + 3 * pairs;
    let (lv, gv) = (f_leg.as_tensor().to_vec::<f32>().unwrap(), f_geo.as_tensor().to_vec::<f32>().unwrap());
    assert!(f_leg.feature_dim() == leg_dim && f_geo.feature_dim() == geo_dim && gv[..leg_dim] == lv[..]);
    let mut off = leg_dim;
    let (mx, my, sx) = (&gv[off..off + nc], &gv[off + nc..off + 2 * nc], &gv[off + 2 * nc..off + 3 * nc]);
    assert!(
        (mx[0] + 1.0).abs() < 1e-4
            && (my[0] + 1.0).abs() < 1e-4
            && (mx[1] - 1.0).abs() < 1e-4
            && (my[1] - 1.0).abs() < 1e-4
            && mx[2].abs() < 1e-6
            && sx[0] < 2e-3
    );
    off += 4 * nc;
    assert!((gv[off + cn3] - 0.125).abs() < 1e-5 && (gv[off + cn3 + 1] + 0.125).abs() < 1e-5);
    off += 3 * cn3;
    assert!((gv[off] - 0.25).abs() < 1e-6 && (gv[off + 3 * nc + 1] - 0.25).abs() < 1e-6);
    off += 4 * nc;
    for q in 0..4 {
        assert!((gv[off + q * cn5] - 0.75).abs() < 1e-6 && (gv[off + q * cn5 + 1] + 0.5).abs() < 1e-6);
    }
    off += 4 * cn5;
    assert!(
        (gv[off] - 2.0).abs() < 1e-4
            && (gv[off + pairs] - 2.0).abs() < 1e-4
            && (gv[off + 2 * pairs] - 8.0f32.sqrt()).abs() < 1e-4
            && gv[off + 1].abs() < 1e-6
    );

    // The two targets have a centroid to the right of the anchor. The nearer
    // target is to its left, so the local relation must point left. Class 2 is absent.
    let mut s3 = vec![0.0_f32; nc * 16];
    for i in [5, 16 + 4, 16 + 7] {
        s3[i] = 1.0;
    }
    let mut local = ctx.clone();
    local.s3 = Tensor::from_vec(s3, [1, nc, 4, 4]).unwrap();
    local.s4 = Tensor::zeros([1, nc, 2, 2]);
    local.s5 = Tensor::zeros([1, nc, 1, 1]);
    let f = extract_rl_features_from_ctx_mode(&local, None, OmniRlFeatureMode::ObjectRelations).unwrap();
    let values = f.as_tensor().to_vec::<f32>().unwrap();
    assert_eq!(values.len(), 8 * nc + 3 * pairs);
    assert!(values[8 * nc] < -1.0);
    for row in values[8 * nc..].chunks_exact(pairs) {
        assert_eq!(&row[1..], &[0.0, 0.0]);
    }
    // Class 2 is visible only in the bottom right of P4, as with a wide paddle.
    let mut s4 = vec![0.0_f32; nc * 4];
    s4[2 * 4 + 3] = 1.0;
    local.s4 = Tensor::from_vec(s4, [1, nc, 2, 2]).unwrap();
    let f = extract_rl_features_from_ctx_mode(&local, None, OmniRlFeatureMode::ObjectRelations).unwrap();
    let v = f.as_tensor().to_vec::<f32>().unwrap();
    assert!(v[2] > 0.5 && v[nc + 2] > 0.5 && v[8 * nc] < -1.0);

    for (size, nc_c, mem_ch) in [([32, 32], 1usize, 0usize), ([32, 32], 15, 8), ([64, 64], 4, 4)] {
        let mcfg = tiny_disc_cfg(size, nc_c, 2, 4).with_memory_channels(mem_ch);
        let m = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(17 + nc_c as u64)).unwrap();
        m.eval();
        let ctx_in = Tensor::randn([2, 6, size[1], size[0]], 0.0, 0.5, &mut Rng::seed(21));
        let mem = (mem_ch > 0)
            .then(|| Tensor::randn([2, mem_ch, size[1] / 8, size[0] / 8], 0.0, 0.4, &mut Rng::seed(22)));
        let pctx = m.extract_perception_context(&ctx_in).unwrap();
        let fc =
            extract_rl_features_from_ctx_mode(&pctx, mem.as_ref(), OmniRlFeatureMode::GeoSpatial).unwrap();
        assert_eq!(fc.feature_dim(), OmniActorCriticConfig::for_model_geospatial(&mcfg).feature_dim);
        let fp = FuturePyramid { f3: pctx.n3.clone(), f4: pctx.n4.clone(), f5: pctx.n5.clone() };
        let ff = extract_rl_features_from_future_mode(
            &m,
            &fp,
            Some(&pctx.n3.sub(&pctx.delta_n3).unwrap()),
            mem.as_ref(),
            OmniRlFeatureMode::GeoSpatial,
        )
        .unwrap();
        assert_close(ff.as_tensor(), fc.as_tensor(), 1e-5, 1e-5, "geo ctx vs future");
    }
    let odd_ctx = synthetic_ctx(
        Tensor::randn([2, 3, 3, 3], 0.0, 0.5, &mut Rng::seed(31)),
        Tensor::randn([2, 2, 3, 3], 0.0, 0.5, &mut Rng::seed(32)).sigmoid().unwrap(),
        Tensor::randn([2, 3, 3, 3], 0.0, 0.5, &mut Rng::seed(33)),
        Tensor::randn([2, 4, 3, 3], 0.0, 0.5, &mut Rng::seed(34)),
    );
    assert!(
        extract_rl_features_from_ctx_mode(&odd_ctx, None, OmniRlFeatureMode::GeoSpatial)
            .unwrap()
            .as_tensor()
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .all(|v| v.is_finite())
    );

    // 3. SymlogTwoHot cached methods parity.
    let mut rng = Rng::seed(123);
    let twohot = SymlogTwoHot::new(31, 12.0).unwrap();
    let ac = OmniActorCritic::new(
        OmniActorCriticConfig {
            feature_dim: 8,
            action: WorldActionConfig::Discrete { num_actions: 3 },
            hidden_dim: 16,
            num_layers: 1,
            num_critics: 2,
            critic_agg: OmniCriticAgg::Min,
            twohot,
            ..Default::default()
        },
        &mut rng,
    )
    .unwrap();
    let logits = Tensor::randn([5, 31], 0.0, 0.8, &mut rng);
    let targets = Tensor::from_vec(vec![-50.0f32, -1.5, 0.0, 3.25, 120.0], [5]).unwrap();
    assert_close(
        &ac.decode_critic_logits(&logits).unwrap(),
        &twohot.decode_expectation(&logits).unwrap(),
        1e-5,
        1e-5,
        "twohot decode",
    );
    assert_close(
        &ac.twohot_loss_from_logits(&logits, &targets, None).unwrap(),
        &twohot.loss(&logits, &targets).unwrap(),
        1e-5,
        1e-5,
        "twohot loss",
    );
}

#[test]
fn finite_difference_grad_checks_actors_critics_geospatial_simnorm_and_expected_q() {
    let gc = GradCheck { eps: 5e-3, atol: 5e-3, rtol: 3e-2, max_checks: 24, seed: 77 };

    // 1. Discrete & continuous actors + twin V-critics.
    let mut rng = Rng::seed(1001);
    let ac_d = OmniActorCritic::new(
        OmniActorCriticConfig {
            feature_dim: 6,
            action: WorldActionConfig::Discrete { num_actions: 4 },
            hidden_dim: 8,
            num_layers: 2,
            num_critics: 2,
            unimix: 0.05,
            twohot: SymlogTwoHot::new(15, 8.0).unwrap(),
            ..Default::default()
        },
        &mut rng,
    )
    .unwrap();
    perturb_critic_out_weights(&ac_d.critics, 0.2, &mut rng);
    let feats6 = Tensor::randn([3, 6], 0.0, 0.7, &mut rng);
    let act_idx = Tensor::from_vec(vec![0u32, 2, 3], [3, 1]).unwrap();
    let adv = Tensor::from_vec(vec![0.8f32, -0.5, 1.2], [3]).unwrap();
    let d_loss = |f: &Tensor| {
        let dist = ac_d.forward_actor(f).map_err(|e| map_err("d_act", e))?;
        adv.mul(&dist.log_prob_discrete(&act_idx).map_err(|e| map_err("lp", e))?)?
            .mean_all()?
            .neg()?
            .sub(&dist.entropy().map_err(|e| map_err("ent", e))?.mean_all()?.mul_scalar(0.05)?)
    };
    grad_check_with(|ins| d_loss(&ins[0]), std::slice::from_ref(&feats6), &gc).unwrap();
    check_param_grads(&ac_d.actor.parameters(), || d_loss(&feats6).unwrap(), 1e-3, 3e-3, 2e-2);

    let targets = Tensor::from_vec(vec![-2.5f32, 0.4, 6.0], [3]).unwrap();
    let slow_v = Tensor::from_vec(vec![-1.0f32, 0.2, 3.0], [3]).unwrap();
    let weights = Tensor::from_vec(vec![1.0f32, 0.8, 0.6], [3]).unwrap();
    let c_loss = |f: &Tensor| {
        let ls = ac_d.forward_critic_logits(f).map_err(|e| map_err("crit", e))?;
        let l0 =
            ac_d.twohot_loss_from_logits(&ls[0], &targets, Some(&weights)).map_err(|e| map_err("c0", e))?;
        let r0 =
            ac_d.twohot_loss_from_logits(&ls[0], &slow_v, Some(&weights)).map_err(|e| map_err("r0", e))?;
        let l1 =
            ac_d.twohot_loss_from_logits(&ls[1], &targets, Some(&weights)).map_err(|e| map_err("c1", e))?;
        let r1 =
            ac_d.twohot_loss_from_logits(&ls[1], &slow_v, Some(&weights)).map_err(|e| map_err("r1", e))?;
        l0.add(&r0)?.add(&l1)?.add(&r1)?.mul_scalar(0.5)
    };
    grad_check_with(|ins| c_loss(&ins[0]), std::slice::from_ref(&feats6), &gc).unwrap();
    check_param_grads(&ac_d.critics.parameters(), || c_loss(&feats6).unwrap(), 1e-3, 3e-3, 2e-2);

    // Continuous actor
    let space_c = ActionSpace::Continuous {
        dim: 2,
        low: vec![-2.0, -1.0],
        high: vec![2.0, 3.0],
        names: vec!["x".into(), "y".into()],
    };
    let ac_c = OmniActorCritic::new(
        OmniActorCriticConfig {
            feature_dim: 6,
            action: WorldActionConfig::Continuous { dim: 2 },
            hidden_dim: 8,
            num_layers: 2,
            num_critics: 2,
            ..Default::default()
        },
        &mut rng,
    )
    .unwrap();
    let raw_u = Tensor::randn([3, 2], 0.0, 0.6, &mut rng);
    let cont_loss = |f: &Tensor| {
        let dist = ac_c.forward_actor(f).map_err(|e| map_err("c_act", e))?;
        adv.mul(&dist.log_prob_continuous_raw(&raw_u, &space_c).map_err(|e| map_err("clp", e))?)?
            .mean_all()?
            .neg()?
            .sub(&dist.entropy().map_err(|e| map_err("cent", e))?.mean_all()?.mul_scalar(0.1)?)
    };
    grad_check_with(|ins| cont_loss(&ins[0]), std::slice::from_ref(&feats6), &gc).unwrap();
    check_param_grads(&ac_c.actor.parameters(), || cont_loss(&feats6).unwrap(), 1e-3, 3e-3, 2e-2);

    // 2. GeoSpatial pooling + SimNorm + Q-Critic + Expected-Q (unclipped + PPO-clipped).
    let n3 = Tensor::randn([2, 2, 4, 4], 0.0, 0.5, &mut rng);
    let mut s3_v =
        Tensor::randn([2, 3, 4, 4], 0.0, 0.4, &mut rng).sigmoid().unwrap().to_vec::<f32>().unwrap();
    for bc in 0..6 {
        let sl = &mut s3_v[bc * 16..(bc + 1) * 16];
        let mi = sl.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).unwrap().0;
        sl[mi] += 0.25;
    }
    let (s3, dn3, n5) = (
        Tensor::from_vec(s3_v, [2, 3, 4, 4]).unwrap(),
        Tensor::randn([2, 2, 4, 4], 0.0, 0.5, &mut rng),
        Tensor::randn([2, 2, 2, 2], 0.0, 0.5, &mut rng),
    );
    let fdim = extract_rl_features_from_ctx_mode(
        &synthetic_ctx(n3.clone(), s3.clone(), dn3.clone(), n5.clone()),
        None,
        OmniRlFeatureMode::GeoSpatial,
    )
    .unwrap()
    .feature_dim();
    let proj = Tensor::randn([2, fdim], 0.0, 0.4, &mut rng);
    grad_check_with(
        |ins| {
            extract_rl_features_from_ctx_mode(
                &synthetic_ctx(n3.clone(), ins[0].clone(), ins[1].clone(), ins[2].clone()),
                None,
                OmniRlFeatureMode::GeoSpatial,
            )
            .map_err(|e| map_err("geo", e))?
            .as_tensor()
            .mul(&proj)?
            .sum_all()
        },
        &[s3, dn3, n5],
        &GradCheck { eps: 2e-3, atol: 3e-3, rtol: 2e-2, max_checks: 32, seed: 2026 },
    )
    .unwrap();

    let x_sn = Tensor::randn([3, 16], 0.0, 0.8, &mut rng);
    assert!(
        simnorm(&x_sn, 4)
            .unwrap()
            .abs()
            .unwrap()
            .sum(1, false)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .all(|&v| (v - 4.0).abs() < 1e-5)
    );
    let w_sn = Tensor::randn([3, 16], 0.0, 0.5, &mut rng);
    grad_check_with(
        |ins| simnorm(&ins[0], 4).map_err(|e| map_err("sn", e))?.mul(&w_sn)?.sum_all(),
        std::slice::from_ref(&x_sn),
        &gc,
    )
    .unwrap();

    let ac_q = OmniActorCritic::new(
        OmniActorCriticConfig {
            feature_dim: 8,
            action: WorldActionConfig::Discrete { num_actions: 4 },
            hidden_dim: 16,
            num_layers: 2,
            num_critics: 2,
            twohot: SymlogTwoHot::new(15, 8.0).unwrap(),
            simnorm_groups: 4,
            use_q_critic: true,
            unimix: 0.02,
            ..Default::default()
        },
        &mut rng,
    )
    .unwrap();
    let feats8 = Tensor::randn([3, 8], 0.0, 0.7, &mut rng);
    assert!(ac_q.predict_q_values(&feats8).unwrap().to_vec::<f32>().unwrap().iter().all(|v| v.abs() < 1e-6));
    perturb_critic_out_weights(ac_q.active_critics_module(), 0.25, &mut rng);
    let q_loss = |f: &Tensor| {
        let ql = ac_q.forward_q_critic_logits(f).map_err(|e| map_err("ql", e))?;
        let g0 = ac_q.gather_action_q_logits(&ql[0], &act_idx).map_err(|e| map_err("g0", e))?;
        let g1 = ac_q.gather_action_q_logits(&ql[1], &act_idx).map_err(|e| map_err("g1", e))?;
        ac_q.twohot_loss_from_logits(&g0, &targets, Some(&weights))
            .map_err(|e| map_err("l0", e))?
            .add(&ac_q.twohot_loss_from_logits(&g1, &targets, Some(&weights)).map_err(|e| map_err("l1", e))?)?
            .mul_scalar(0.5)
    };
    grad_check_with(|ins| q_loss(&ins[0]), std::slice::from_ref(&feats8), &gc).unwrap();
    check_param_grads(&ac_q.critic_parameters(), || q_loss(&feats8).unwrap(), 1e-3, 3e-3, 2e-2);

    let q_vals = Tensor::randn([3, 4], 0.0, 1.5, &mut rng);
    let pi_fixed = {
        let _ng = no_grad();
        ac_q.forward_actor(&feats8).unwrap().discrete_probs().unwrap().detach()
    };
    grad_check_with(
        |ins| {
            Ok(expected_q_actor_loss(
                &ac_q.forward_actor(&ins[0]).map_err(|e| map_err("eq", e))?,
                &q_vals,
                Some(&pi_fixed),
                2.0,
                0.05,
                0.0,
                true,
                Some(&weights),
            )
            .map_err(|e| map_err("eql", e))?
            .0)
        },
        std::slice::from_ref(&feats8),
        &gc,
    )
    .unwrap();
    check_param_grads(
        &ac_q.actor.parameters(),
        || {
            expected_q_actor_loss(
                &ac_q.forward_actor(&feats8).unwrap(),
                &q_vals,
                Some(&pi_fixed),
                2.0,
                0.05,
                0.0,
                true,
                Some(&weights),
            )
            .unwrap()
            .0
        },
        1e-3,
        3e-3,
        2e-2,
    );
    let pi_old = Tensor::full([3, 4], 0.25);
    check_param_grads(
        &ac_q.actor.parameters(),
        || {
            expected_q_actor_loss(
                &ac_q.forward_actor(&feats8).unwrap(),
                &q_vals,
                Some(&pi_old),
                1.5,
                0.02,
                0.2,
                false,
                Some(&weights),
            )
            .unwrap()
            .0
        },
        1e-3,
        3e-3,
        2e-2,
    );
}

#[test]
fn gpu_vs_cpu_parity_legacy_and_geospatial_q_critic() {
    let Some(dev) = gpu() else { return };
    let sample_1 = sample_1_det();
    let frames = vec![make_test_image(32, 32, 2), make_test_image(32, 32, 5)];

    for (act_cfg, space, sota) in [
        (WorldActionConfig::Discrete { num_actions: 4 }, disc_space(4), false),
        (
            WorldActionConfig::Continuous { dim: 2 },
            ActionSpace::Continuous {
                dim: 2,
                low: vec![-1.0, -2.0],
                high: vec![1.0, 2.0],
                names: vec!["x".into(), "y".into()],
            },
            false,
        ),
        (WorldActionConfig::Discrete { num_actions: 4 }, disc_space(4), true),
    ] {
        let m_cpu = make_tiny_model(act_cfg, 2, 8, 55);
        let mut m_gpu = m_cpu.clone_weights().unwrap();
        m_gpu.to_device(dev).unwrap();
        m_gpu.eval();
        let ac_cfg = if sota {
            small_sota_ac_cfg(m_cpu.config(), 32, 2, 2, 31)
        } else {
            OmniActorCriticConfig::for_model(m_cpu.config())
                .with_hidden_dim(32)
                .with_num_layers(2)
                .with_num_critics(2)
        };
        let mut rng = Rng::seed(77);
        let ac_cpu = OmniActorCritic::new(ac_cfg, &mut rng).unwrap();
        perturb_critic_out_weights(ac_cpu.active_critics_module(), 0.25, &mut rng);
        ac_cpu.eval();
        let mut ac_gpu = ac_cpu.clone_weights().unwrap();
        ac_gpu.to_device(dev).unwrap();
        ac_gpu.eval();

        let (mut ec, mut eg) = (
            OmniRolloutEngine::new(m_cpu, sample_1, 9).unwrap(),
            OmniRolloutEngine::new(m_gpu, sample_1, 9).unwrap(),
        );
        ec.reset_frames(&frames, Some(9)).unwrap();
        eg.reset_frames(&frames, Some(9)).unwrap();
        let mode = if sota { OmniRlFeatureMode::GeoSpatial } else { OmniRlFeatureMode::LegacyPool };
        let fc = extract_rl_features_from_state_mode(ec.omni_model(), ec.state(), mode).unwrap();
        let fg = extract_rl_features_from_state_mode(eg.omni_model(), eg.state(), mode).unwrap();
        assert_close(fg.as_tensor(), fc.as_tensor(), 3e-3, 3e-3, "features");
        assert_close(
            &ac_gpu.predict_value(fg.as_tensor()).unwrap(),
            &ac_cpu.predict_value(fc.as_tensor()).unwrap(),
            4e-3,
            4e-3,
            "value",
        );
        let (dc, dg) =
            (ac_cpu.forward_actor(fc.as_tensor()).unwrap(), ac_gpu.forward_actor(fg.as_tensor()).unwrap());
        assert_close(&dg.entropy().unwrap(), &dc.entropy().unwrap(), 3e-3, 3e-3, "entropy");
        if sota {
            let layout = OmniRlFeatureMode::ObjectRelations;
            let cpu = extract_rl_features_from_state_mode(ec.omni_model(), ec.state(), layout).unwrap();
            let gpu = extract_rl_features_from_state_mode(eg.omni_model(), eg.state(), layout).unwrap();
            assert_close(gpu.as_tensor(), cpu.as_tensor(), 3e-3, 3e-3, "object relations");
            let (qc, qg) = (
                ac_cpu.predict_q_values(fc.as_tensor()).unwrap(),
                ac_gpu.predict_q_values(fg.as_tensor()).unwrap(),
            );
            assert_close(&qg, &qc, 4e-3, 4e-3, "q_vals");
            let (lc, _) = expected_q_actor_loss(&dc, &qc, None, 1.5, 0.01, 0.0, true, None).unwrap();
            let (lg, _) = expected_q_actor_loss(&dg, &qg, None, 1.5, 0.01, 0.0, true, None).unwrap();
            assert_close(&lg, &lc, 5e-3, 5e-3, "expected_q");
            assert_eq!(
                ac_cpu.select_action(ec.omni_model(), ec.state(), &space, true, &mut Rng::seed(1)).unwrap(),
                ac_gpu.select_action(eg.omni_model(), eg.state(), &space, true, &mut Rng::seed(1)).unwrap()
            );
        } else {
            let (gc, gg) = (dc.greedy_actions(&space).unwrap(), dg.greedy_actions(&space).unwrap());
            assert_close(
                &dg.log_prob_actions(&gg, &space).unwrap(),
                &dc.log_prob_actions(&gc, &space).unwrap(),
                3e-3,
                3e-3,
                "log_prob",
            );
        }
    }
}

#[test]
fn returns_normalizer_and_folo_v1_v2_roundtrip_io() {
    // 1. TD(lambda) & survival weights exact math + guards.
    let rewards = vec![vec![1.0, 2.0], vec![3.0, 4.0], vec![5.0, 6.0]];
    let alives = vec![vec![1.0, 0.5], vec![1.0, 0.0], vec![1.0, 1.0]];
    let v = vec![vec![10.0, 20.0], vec![11.0, 21.0], vec![12.0, 22.0], vec![13.0, 23.0]];
    let td0 = compute_imagination_lambda_returns(&rewards, &alives, &v, 0.9, 0.0).unwrap();
    assert!((td0[0][0] - 10.9).abs() < 1e-5 && (td0[1][1] - 4.0).abs() < 1e-6);
    let mc = compute_imagination_lambda_returns(&rewards, &alives, &v, 0.9, 1.0).unwrap();
    let g2 = 5.0 + 0.9 * 13.0;
    assert!(
        (mc[0][0] - (1.0 + 0.9 * (3.0 + 0.9 * g2))).abs() < 1e-4
            && (mc[0][1] - (2.0 + 0.9 * 0.5 * 4.0)).abs() < 1e-5
    );
    let td95 = compute_imagination_lambda_returns(&rewards, &alives, &v, 0.9, 0.95).unwrap();
    let g1 = 3.0 + 0.9 * (0.05 * 12.0 + 0.95 * f64::from(g2));
    assert!((f64::from(td95[0][0]) - (1.0 + 0.9 * (0.05 * 11.0 + 0.95 * g1))).abs() < 1e-4);
    let sw = compute_survival_weights(&alives, 0.9).unwrap();
    assert!((sw[2][0] - 0.81).abs() < 1e-6 && (sw[1][1] - 0.45).abs() < 1e-6 && sw[2][1].abs() < 1e-6);
    assert!(compute_imagination_lambda_returns(&[], &[], &[], 0.9, 0.95).unwrap().is_empty());
    assert!(compute_imagination_lambda_returns(&rewards, &alives, &v, 1.5, 0.95).is_err());
    assert!(compute_imagination_lambda_returns(&rewards, &alives[..2], &v, 0.9, 0.95).is_err());

    // 2. ReturnNormalizer percentiles, floor, scale invariance, EMA & guards.
    let mut norm = ReturnNormalizer::new(0.9, 1.0).unwrap();
    assert_eq!(norm.update(&[5.0, 5.01, 5.02, 5.03, 5.04]).unwrap(), 1.0);
    let base: Vec<f32> = (0..101).map(|i| i as f32).collect();
    let scaled: Vec<f32> = base.iter().map(|&x| x * 100.0).collect();
    let (mut n1, mut n2) =
        (ReturnNormalizer::new(0.95, 1.0).unwrap(), ReturnNormalizer::new(0.95, 1.0).unwrap());
    assert!(
        (n1.update(&base).unwrap() - 90.0).abs() < 1e-4
            && (n2.update(&scaled).unwrap() - 9000.0).abs() < 1e-2
    );
    for (a, b) in n1
        .normalize_advantages(&base, &vec![50.0; 101])
        .unwrap()
        .iter()
        .zip(n2.normalize_advantages(&scaled, &vec![5000.0; 101]).unwrap())
    {
        assert!((a - b).abs() < 1e-5);
    }
    let shifted: Vec<f32> = (0..101).map(|i| 100.0 + 2.0 * i as f32).collect();
    for _ in 0..140 {
        n1.update(&shifted).unwrap();
    }
    assert!((n1.ema_lo - 110.0).abs() < 1.0 && (n1.ema_hi - 290.0).abs() < 1.0);
    assert!(
        ReturnNormalizer::new(1.0, 1.0).is_err()
            && n1.update(&[]).is_err()
            && n1.update(&[f32::NAN]).is_err()
    );

    // 3. .folo v1 (discrete + continuous) and v2 (GeoSpatial + SimNorm + Q-Critic) bytes & disk round-trip + spec validation.
    let dir = TestDir::new("omni-rl-io");
    let d_space = ActionSpace::Discrete {
        names: vec!["noop".into(), "up".into(), "down".into(), "l".into(), "r".into()],
    };
    let c_space = ActionSpace::Continuous {
        dim: 3,
        low: vec![-1.0, 0.0, -2.0],
        high: vec![1.0, 2.0, 2.0],
        names: vec!["s".into(), "g".into(), "y".into()],
    };
    let cases = [
        (
            OmniActorCriticConfig {
                feature_dim: 24,
                action: WorldActionConfig::Discrete { num_actions: 5 },
                hidden_dim: 32,
                num_layers: 2,
                num_critics: 3,
                critic_agg: OmniCriticAgg::Min,
                twohot: SymlogTwoHot::new(21, 10.0).unwrap(),
                ..Default::default()
            },
            d_space.clone(),
            1u32,
            "v1_disc.folo",
        ),
        (
            OmniActorCriticConfig {
                feature_dim: 24,
                action: WorldActionConfig::Continuous { dim: 3 },
                hidden_dim: 32,
                num_layers: 2,
                num_critics: 3,
                critic_agg: OmniCriticAgg::Mean,
                twohot: SymlogTwoHot::new(21, 10.0).unwrap(),
                ..Default::default()
            },
            c_space,
            1,
            "v1_cont.folo",
        ),
        (
            OmniActorCriticConfig {
                feature_dim: 40,
                action: WorldActionConfig::Discrete { num_actions: 5 },
                hidden_dim: 32,
                num_layers: 2,
                num_critics: 2,
                twohot: SymlogTwoHot::new(21, 10.0).unwrap(),
                feature_mode: OmniRlFeatureMode::GeoSpatial,
                simnorm_groups: 8,
                use_q_critic: true,
                ..Default::default()
            },
            d_space.clone(),
            2,
            "v2_q.folo",
        ),
    ];
    for (cfg, space, want_spec, fname) in cases {
        let mut rng = Rng::seed(42);
        let mut model = OmniActorCritic::new(cfg.clone(), &mut rng).unwrap();
        perturb_critic_out_weights(model.active_critics_module(), 0.25, &mut rng);
        model.ema_update_targets(0.35).unwrap();
        model.return_normalizer.update(&[-12.0, 0.0, 8.0, 25.0, 40.0]).unwrap();
        model.eval();

        let bytes =
            write_omni_actor_critic_to_bytes(&model, &space, Some(serde_json::json!({"iter": 7}))).unwrap();
        let (lb, meta_b) = load_omni_actor_critic_from_bytes(bytes, Device::Cpu).unwrap();
        assert_eq!(
            (meta_b.family.as_str(), meta_b.spec, omni_rl_task_kind().to_string().as_str()),
            (OMNI_RL_FAMILY, want_spec, OMNI_RL_TASK)
        );
        assert_eq!(
            (&meta_b.config, &meta_b.action_space, &lb.return_normalizer),
            (&cfg, &space, &model.return_normalizer)
        );
        let path = dir.path().join(fname);
        save_omni_actor_critic(&path, &model, &space, None).unwrap();
        assert_eq!(inspect_omni_actor_critic_meta(&path).unwrap(), meta_b);
        let (ld, _) = load_omni_actor_critic(&path, Device::Cpu).unwrap();
        let feats = Tensor::randn([4, cfg.feature_dim], 0.0, 1.0, &mut rng);
        for loaded in [&lb, &ld] {
            assert_close(
                &loaded.predict_value(&feats).unwrap(),
                &model.predict_value(&feats).unwrap(),
                0.0,
                0.0,
                "val",
            );
            assert_close(
                &loaded.forward_actor(&feats).unwrap().entropy().unwrap(),
                &model.forward_actor(&feats).unwrap().entropy().unwrap(),
                0.0,
                0.0,
                "ent",
            );
            if cfg.use_q_critic {
                assert_close(
                    &loaded.predict_q_values(&feats).unwrap(),
                    &model.predict_q_values(&feats).unwrap(),
                    0.0,
                    0.0,
                    "q",
                );
                assert_close(
                    &loaded.predict_target_q_values(&feats).unwrap(),
                    &model.predict_target_q_values(&feats).unwrap(),
                    0.0,
                    0.0,
                    "tq",
                );
            } else {
                assert_close(
                    &loaded.predict_target_value(&feats).unwrap(),
                    &model.predict_target_value(&feats).unwrap(),
                    0.0,
                    0.0,
                    "tv",
                );
            }
            assert!(
                loaded
                    .active_target_critics_module()
                    .named_tensors()
                    .iter()
                    .all(|nt| !nt.tensor.requires_grad())
            );
        }
    }

    // Legacy v1 JSON compat + spec validation + wrong folo.task rejection.
    let v1: OmniActorCriticConfig = serde_json::from_value(serde_json::json!({"feature_dim":16,"action":{"kind":"discrete","num_actions":3},"hidden_dim":32,"num_layers":2,"num_critics":2,"critic_agg":"min","unimix":0.01})).unwrap();
    assert!(
        v1.feature_mode == OmniRlFeatureMode::LegacyPool
            && v1.simnorm_groups == 0
            && !v1.use_q_critic
            && v1.validate().is_ok()
    );
    let sp3 = disc_space(3);
    let mk_meta = |spec: u32, config: OmniActorCriticConfig| OmniActorCriticMeta {
        family: OMNI_RL_FAMILY.into(),
        spec,
        config,
        action_space: sp3.clone(),
        return_normalizer: ReturnNormalizer::default(),
    };
    assert!(mk_meta(2, v1.clone()).validate().is_ok());
    for v2_cfg in [
        v1.clone().with_feature_mode(OmniRlFeatureMode::GeoSpatial),
        v1.clone().with_simnorm_groups(4),
        v1.clone().with_q_critic(true),
    ] {
        assert!(mk_meta(1, v2_cfg).validate().is_err());
    }
    assert!(mk_meta(3, v1).validate().is_err());

    let om = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 1, 0, 5);
    let ometa =
        folo_omni::OmniWeightsMeta::new(om.config().clone(), folo_world::OdeSolver::Euler, 1, None).unwrap();
    assert!(
        load_omni_actor_critic_from_bytes(
            folo_omni::write_omni_weights_to_bytes(&om, &ometa, None).unwrap(),
            Device::Cpu
        )
        .is_err()
    );
}
