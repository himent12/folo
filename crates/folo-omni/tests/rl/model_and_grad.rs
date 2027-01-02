//! Tests for `OmniActorCritic` (`LegacyPool` & `GeoSpatial` & `ObjectRelations`), TD-MPC2 `simnorm`,
//! discrete `OmniQCriticEnsemble`, Expected-Q Soft PG, `SymlogTwoHot`, DreamerV3 TD(λ) & `ReturnNormalizer`,
//! finite-difference `grad_check`, GPU vs CPU parity, and `.folo` (`omni-rl` v1 & v2) IO.

use folo_core::testing::{GradCheck, grad_check_with};
use folo_omni::rl::{
    expected_q_actor_loss, extract_rl_features_from_ctx_mode, extract_rl_features_from_future_mode,
    extract_rl_features_from_state_mode, simnorm,
};
use folo_world::SymlogTwoHot;

use super::*;

fn base_ac_cfg(
    feature_dim: usize,
    action: WorldActionConfig,
    hidden_dim: usize,
    num_layers: usize,
    num_critics: usize,
    twohot: Option<(usize, f32)>,
) -> OmniActorCriticConfig {
    let mut c = set_fields!(OmniActorCriticConfig::default(); feature_dim = feature_dim, action = action, hidden_dim = hidden_dim, num_layers = num_layers, num_critics = num_critics);
    if let Some((bins, bound)) = twohot {
        c.twohot = SymlogTwoHot::new(bins, bound).unwrap();
    }
    c
}

#[test]
fn feature_extraction_geospatial_object_relations_and_twohot_parity() {
    // 1. LegacyPool state/ctx/batched parity & zero-init invariants.
    let model = make_tiny_model(disc_act(4), 2, 8, 11);
    let ac_cfg = OmniActorCriticConfig::for_model(model.config())
        .with_hidden_dim(32)
        .with_num_layers(2)
        .with_num_critics(2);
    let mut eng = rollout_reset(model, &test_images(32, 32, &[0, 1]), 1, true, 7);
    let _ = eng.step(&act_d(1)).unwrap();
    let st = eng.state();
    let f_st = extract_rl_features_from_state(eng.omni_model(), st).unwrap();
    let pctx = eng.omni_model().extract_perception_context(&st.context).unwrap();
    close(
        f_st.as_tensor(),
        extract_rl_features_from_ctx(&pctx, st.memory.as_ref()).unwrap().as_tensor(),
        1e-5,
        "state vs ctx",
    );
    let ac = new_ac(ac_cfg, 99);
    assert!(f32_vec(&ac.predict_value(f_st.as_tensor()).unwrap())[0].abs() < 1e-6);
    assert!(
        (f32_vec(&ac.forward_actor(f_st.as_tensor()).unwrap().entropy().unwrap())[0] - 4.0f32.ln()).abs()
            < 0.05
    );

    // 2. GeoSpatial & ObjectRelations exact moments, dipoles & ctx-vs-future parity.
    let (cn3, nc, cn5, pairs) = (2usize, 3usize, 2usize, 3usize);
    let (mut s3_data, mut dn3_data) = (vec![0.0f32; nc * 16], vec![0.0f32; cn3 * 16]);
    (s3_data[0], s3_data[31]) = (1.0, 1.0);
    (dn3_data[0], dn3_data[3], dn3_data[16], dn3_data[19]) = (-1.0, 1.0, 1.0, -1.0);
    let ctx = synthetic_ctx(
        Tensor::zeros([1, cn3, 4, 4]),
        t_f32(&s3_data, [1, nc, 4, 4]),
        t_f32(&dn3_data, [1, cn3, 4, 4]),
        t_f32(&[0.75, -0.5], [1, cn5, 1, 1]),
    );
    let f_leg = extract_rl_features_from_ctx_mode(&ctx, None, OmniRlFeatureMode::LegacyPool).unwrap();
    let f_geo = extract_rl_features_from_ctx_mode(&ctx, None, OmniRlFeatureMode::GeoSpatial).unwrap();
    let (leg_dim, lv, gv) =
        (3 * cn3 + 2 * nc + 2 * cn5, to_cpu_f32(f_leg.as_tensor()), to_cpu_f32(f_geo.as_tensor()));
    assert!(
        gv[..leg_dim] == lv[..] && (gv[leg_dim] + 1.0).abs() < 1e-4 && (gv[leg_dim + 1] - 1.0).abs() < 1e-4
    );

    let mut s3 = vec![0.0_f32; nc * 16];
    for i in [5, 16 + 4, 16 + 7] {
        s3[i] = 1.0;
    }
    let mut local = ctx;
    (local.s3, local.s4, local.s5) =
        (t_f32(&s3, [1, nc, 4, 4]), Tensor::zeros([1, nc, 2, 2]), Tensor::zeros([1, nc, 1, 1]));
    let values = to_cpu_f32(
        extract_rl_features_from_ctx_mode(&local, None, OmniRlFeatureMode::ObjectRelations)
            .unwrap()
            .as_tensor(),
    );
    assert!(values.len() == 8 * nc + 3 * pairs && values[8 * nc] < -1.0);

    let fp = FuturePyramid { f3: pctx.n3.clone(), f4: pctx.n4.clone(), f5: pctx.n5.clone() };
    let ff = extract_rl_features_from_future_mode(
        eng.omni_model(),
        &fp,
        Some(&pctx.n3.sub(&pctx.delta_n3).unwrap()),
        st.memory.as_ref(),
        OmniRlFeatureMode::GeoSpatial,
    )
    .unwrap();
    close(
        ff.as_tensor(),
        extract_rl_features_from_ctx_mode(&pctx, st.memory.as_ref(), OmniRlFeatureMode::GeoSpatial)
            .unwrap()
            .as_tensor(),
        1e-5,
        "geo future",
    );
}

fn check_in_and_params(
    params: &[Tensor],
    feats: &Tensor,
    gc: &GradCheck,
    loss: impl Fn(&Tensor) -> folo_core::Result<Tensor>,
) {
    grad_check_with(|ins| loss(&ins[0]), std::slice::from_ref(feats), gc).unwrap();
    check_param_grads(params, || loss(feats).unwrap(), 1e-3, 3e-3, 2e-2);
}

#[test]
fn finite_difference_grad_checks_actors_critics_geospatial_simnorm_and_expected_q() {
    let gc = GradCheck { eps: 5e-3, atol: 5e-3, rtol: 3e-2, max_checks: 24, seed: 77 };
    let mut rng = Rng::seed(1001);

    // 1. Discrete & continuous actors + twin V-critics.
    let ac_d = OmniActorCritic::new(
        set_fields!(base_ac_cfg(6, disc_act(4), 8, 2, 2, Some((15, 8.0))); unimix = 0.05),
        &mut rng,
    )
    .unwrap();
    perturb_critic_out_weights(&ac_d.critics, 0.2, &mut rng);
    let (feats6, act_idx, adv) =
        (randn([3, 6], 0.7, &mut rng), t_u32(&[0, 2, 3], [3, 1]), t_f32(&[0.8, -0.5, 1.2], [3]));
    check_in_and_params(&ac_d.actor.parameters(), &feats6, &gc, |f| {
        let dist = ac_d.forward_actor(f).map_err(|e| map_err("d_act", e))?;
        adv.mul(&dist.log_prob_discrete(&act_idx).map_err(|e| map_err("lp", e))?)?
            .mean_all()?
            .neg()?
            .sub(&dist.entropy().map_err(|e| map_err("ent", e))?.mean_all()?.mul_scalar(0.05)?)
    });

    let (targets, slow_v, weights) =
        (t_f32(&[-2.5, 0.4, 6.0], [3]), t_f32(&[-1.0, 0.2, 3.0], [3]), t_f32(&[1.0, 0.8, 0.6], [3]));
    check_in_and_params(&ac_d.critics.parameters(), &feats6, &gc, |f| {
        let ls = ac_d.forward_critic_logits(f).map_err(|e| map_err("crit", e))?;
        ls.iter()
            .flat_map(|l| [&targets, &slow_v].into_iter().map(move |tgt| (l, tgt)))
            .try_fold(None, |acc: Option<Tensor>, (l, tgt)| {
                let term =
                    ac_d.twohot_loss_from_logits(l, tgt, Some(&weights)).map_err(|e| map_err("twohot", e))?;
                Ok::<_, folo_core::Error>(Some(match acc {
                    Some(prev) => prev.add(&term)?,
                    None => term,
                }))
            })?
            .unwrap()
            .mul_scalar(0.5)
    });

    let space_c = ActionSpace::Continuous {
        dim: 2,
        low: vec![-2.0, -1.0],
        high: vec![2.0, 3.0],
        names: vec!["x".into(), "y".into()],
    };
    let ac_c = OmniActorCritic::new(base_ac_cfg(6, cont_act(2), 8, 2, 2, None), &mut rng).unwrap();
    let raw_u = randn([3, 2], 0.6, &mut rng);
    check_in_and_params(&ac_c.actor.parameters(), &feats6, &gc, |f| {
        let dist = ac_c.forward_actor(f).map_err(|e| map_err("c_act", e))?;
        adv.mul(&dist.log_prob_continuous_raw(&raw_u, &space_c).map_err(|e| map_err("clp", e))?)?
            .mean_all()?
            .neg()?
            .sub(&dist.entropy().map_err(|e| map_err("cent", e))?.mean_all()?.mul_scalar(0.1)?)
    });

    // 2. GeoSpatial pooling + SimNorm + Q-Critic + Expected-Q (unclipped & PPO-clipped).
    let n3 = randn([2, 2, 4, 4], 0.5, &mut rng);
    let mut s3_v = f32_vec(&randn([2, 3, 4, 4], 0.4, &mut rng).sigmoid().unwrap());
    for sl in s3_v.as_chunks_mut::<16>().0 {
        let mi = sl.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).unwrap().0;
        sl[mi] += 0.25;
    }
    let (s3, dn3, n5) =
        (t_f32(&s3_v, [2, 3, 4, 4]), randn([2, 2, 4, 4], 0.5, &mut rng), randn([2, 2, 2, 2], 0.5, &mut rng));
    let geo = |s: &Tensor, d: &Tensor, n: &Tensor| {
        extract_rl_features_from_ctx_mode(
            &synthetic_ctx(n3.clone(), s.clone(), d.clone(), n.clone()),
            None,
            OmniRlFeatureMode::GeoSpatial,
        )
    };
    let proj = randn([2, geo(&s3, &dn3, &n5).unwrap().feature_dim()], 0.4, &mut rng);
    grad_check_with(
        |ins| {
            geo(&ins[0], &ins[1], &ins[2]).map_err(|e| map_err("geo", e))?.as_tensor().mul(&proj)?.sum_all()
        },
        &[s3, dn3, n5],
        &GradCheck { eps: 2e-3, atol: 3e-3, rtol: 2e-2, max_checks: 32, seed: 2026 },
    )
    .unwrap();

    let (x_sn, w_sn) = (randn([3, 16], 0.8, &mut rng), randn([3, 16], 0.5, &mut rng));
    assert!(
        to_cpu_f32(&simnorm(&x_sn, 4).unwrap().abs().unwrap().sum(1, false).unwrap())
            .iter()
            .all(|&v| (v - 4.0).abs() < 1e-5)
    );
    grad_check_with(
        |ins| simnorm(&ins[0], 4).map_err(|e| map_err("sn", e))?.mul(&w_sn)?.sum_all(),
        std::slice::from_ref(&x_sn),
        &gc,
    )
    .unwrap();

    let ac_q = OmniActorCritic::new(set_fields!(base_ac_cfg(8, disc_act(4), 16, 2, 2, Some((15, 8.0))); simnorm_groups = 4, use_q_critic = true, unimix = 0.02), &mut rng).unwrap();
    let feats8 = randn([3, 8], 0.7, &mut rng);
    assert!(f32_vec(&ac_q.predict_q_values(&feats8).unwrap()).iter().all(|v| v.abs() < 1e-6));
    perturb_critic_out_weights(ac_q.active_critics_module(), 0.25, &mut rng);
    check_in_and_params(&ac_q.critic_parameters(), &feats8, &gc, |f| {
        let ql = ac_q.forward_q_critic_logits(f).map_err(|e| map_err("ql", e))?;
        let loss_one = |q: &Tensor| {
            ac_q.twohot_loss_from_logits(
                &ac_q.gather_action_q_logits(q, &act_idx).map_err(|e| map_err("gq", e))?,
                &targets,
                Some(&weights),
            )
            .map_err(|e| map_err("lq", e))
        };
        loss_one(&ql[0])?.add(&loss_one(&ql[1])?)?.mul_scalar(0.5)
    });

    let q_vals = randn([3, 4], 1.5, &mut rng);
    let pi_fixed =
        folo_core::with_no_grad(|| ac_q.forward_actor(&feats8).unwrap().discrete_probs().unwrap().detach());
    let eq_loss = |f: &Tensor, pi: &Tensor, scale: f32, ent: f32, clip: f32, norm: bool| {
        Ok(expected_q_actor_loss(
            &ac_q.forward_actor(f).map_err(|e| map_err("eq", e))?,
            &q_vals,
            Some(pi),
            scale,
            ent,
            clip,
            norm,
            Some(&weights),
        )
        .map_err(|e| map_err("eql", e))?
        .0)
    };
    check_in_and_params(&ac_q.actor.parameters(), &feats8, &gc, |f| {
        eq_loss(f, &pi_fixed, 2.0, 0.05, 0.0, true)
    });
    check_param_grads(
        &ac_q.actor.parameters(),
        || eq_loss(&feats8, &Tensor::full([3, 4], 0.25), 1.5, 0.02, 0.2, false).unwrap(),
        1e-3,
        3e-3,
        2e-2,
    );
}

#[test]
fn gpu_vs_cpu_parity_and_returns_normalizer_folo_v1_v2_io() {
    // 1. TD(lambda), survival weights & ReturnNormalizer exact math.
    let (rewards, alives, v) = (
        vec![vec![1.0, 2.0], vec![3.0, 4.0], vec![5.0, 6.0]],
        vec![vec![1.0, 0.5], vec![1.0, 0.0], vec![1.0, 1.0]],
        vec![vec![10.0, 20.0], vec![11.0, 21.0], vec![12.0, 22.0], vec![13.0, 23.0]],
    );
    let td0 = compute_imagination_lambda_returns(&rewards, &alives, &v, 0.9, 0.0).unwrap();
    let mc = compute_imagination_lambda_returns(&rewards, &alives, &v, 0.9, 1.0).unwrap();
    let sw = compute_survival_weights(&alives, 0.9).unwrap();
    assert!(
        (td0[0][0] - 10.9).abs() < 1e-5
            && (mc[0][1] - (2.0 + 0.9 * 0.5 * 4.0)).abs() < 1e-5
            && (sw[2][0] - 0.81).abs() < 1e-6
            && sw[2][1].abs() < 1e-6
    );
    assert!(compute_imagination_lambda_returns(&rewards, &alives, &v, 1.5, 0.95).is_err());

    let base: Vec<f32> = (0..101).map(|i| i as f32).collect();
    let scaled: Vec<f32> = base.iter().map(|&x| x * 100.0).collect();
    let (mut n1, mut n2) =
        (ReturnNormalizer::new(0.95, 1.0).unwrap(), ReturnNormalizer::new(0.95, 1.0).unwrap());
    assert!(
        (n1.update(&base).unwrap() - 90.0).abs() < 1e-4
            && (n2.update(&scaled).unwrap() - 9000.0).abs() < 1e-2
    );
    assert!(
        n1.normalize_advantages(&base, &vec![50.0; 101])
            .unwrap()
            .iter()
            .zip(n2.normalize_advantages(&scaled, &vec![5000.0; 101]).unwrap())
            .all(|(a, b)| (a - b).abs() < 1e-5)
    );

    // 2. .folo v1 & v2 bytes/disk roundtrip + spec validation + wrong task rejection.
    let dir = TestDir::new("omni-rl-io");
    for (cfg, space, want_spec, fname) in [
        (
            set_fields!(base_ac_cfg(24, disc_act(5), 32, 2, 3, Some((21, 10.0))); critic_agg = OmniCriticAgg::Min),
            disc_space(5),
            1u32,
            "v1_disc.folo",
        ),
        (
            set_fields!(base_ac_cfg(40, disc_act(5), 32, 2, 2, Some((21, 10.0))); feature_mode = OmniRlFeatureMode::GeoSpatial, simnorm_groups = 8, use_q_critic = true),
            disc_space(5),
            2,
            "v2_q.folo",
        ),
    ] {
        let mut rng = Rng::seed(42);
        let mut model = OmniActorCritic::new(cfg.clone(), &mut rng).unwrap();
        perturb_critic_out_weights(model.active_critics_module(), 0.25, &mut rng);
        model.ema_update_targets(0.35).unwrap();
        model.return_normalizer.update(&[-12.0, 0.0, 8.0, 25.0, 40.0]).unwrap();
        model.eval();
        let (lb, meta_b) = load_omni_actor_critic_from_bytes(
            write_omni_actor_critic_to_bytes(&model, &space, None).unwrap(),
            Device::Cpu,
        )
        .unwrap();
        assert_eq!(
            (meta_b.spec, &meta_b.config, &lb.return_normalizer),
            (want_spec, &cfg, &model.return_normalizer)
        );
        let path = dir.path().join(fname);
        save_omni_actor_critic(&path, &model, &space, None).unwrap();
        assert_eq!(inspect_omni_actor_critic_meta(&path).unwrap(), meta_b);
        let (ld, _) = load_omni_actor_critic(&path, Device::Cpu).unwrap();
        let feats = randn([4, cfg.feature_dim], 1.0, &mut rng);
        close(&ld.predict_value(&feats).unwrap(), &model.predict_value(&feats).unwrap(), 0.0, fname);
        assert!(
            ld.active_target_critics_module().named_tensors().iter().all(|nt| !nt.tensor.requires_grad())
        );
    }
    let om = make_tiny_model(disc_act(4), 1, 0, 5);
    assert!(
        load_omni_actor_critic_from_bytes(
            write_omni_weights_to_bytes(
                &om,
                &OmniWeightsMeta::new(om.config().clone(), OdeSolver::Euler, 1, None).unwrap(),
                None
            )
            .unwrap(),
            Device::Cpu
        )
        .is_err()
    );

    // 3. GPU vs CPU parity (LegacyPool continuous + SOTA GeoSpatial/ObjectRelations Q-critic).
    let Some(dev) = gpu() else { return };
    let frames = test_images(32, 32, &[2, 5]);
    for (act_cfg, space, sota) in
        [(cont_act(2), cont_space(2, -1.0, 2.0), false), (disc_act(4), disc_space(4), true)]
    {
        let m_cpu = make_tiny_model(act_cfg, 2, 8, 55);
        let m_gpu = clone_eval_on(&m_cpu, dev, DType::F32);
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
        let ac_gpu = to_dev_eval(ac_cpu.clone_weights().unwrap(), dev);
        let (ec, eg) = (rollout_reset(m_cpu, &frames, 1, true, 9), rollout_reset(m_gpu, &frames, 1, true, 9));
        let mode = if sota { OmniRlFeatureMode::GeoSpatial } else { OmniRlFeatureMode::LegacyPool };
        let (fc, fg) = (
            extract_rl_features_from_state_mode(ec.omni_model(), ec.state(), mode).unwrap(),
            extract_rl_features_from_state_mode(eg.omni_model(), eg.state(), mode).unwrap(),
        );
        let (dc, dg) =
            (ac_cpu.forward_actor(fc.as_tensor()).unwrap(), ac_gpu.forward_actor(fg.as_tensor()).unwrap());
        pairs_close(
            &[
                (fg.as_tensor(), fc.as_tensor(), "feats"),
                (&dg.entropy().unwrap(), &dc.entropy().unwrap(), "ent"),
            ],
            3e-3,
        );
        close(
            &ac_gpu.predict_value(fg.as_tensor()).unwrap(),
            &ac_cpu.predict_value(fc.as_tensor()).unwrap(),
            4e-3,
            "val",
        );
        if sota {
            let (qc, qg) = (
                ac_cpu.predict_q_values(fc.as_tensor()).unwrap(),
                ac_gpu.predict_q_values(fg.as_tensor()).unwrap(),
            );
            close(&qg, &qc, 4e-3, "q_vals");
            assert_eq!(
                ac_cpu.select_action(ec.omni_model(), ec.state(), &space, true, &mut Rng::seed(1)).unwrap(),
                ac_gpu.select_action(eg.omni_model(), eg.state(), &space, true, &mut Rng::seed(1)).unwrap()
            );
        }
    }
}
