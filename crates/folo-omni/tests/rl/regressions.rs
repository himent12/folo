//! Regression tests for `folo_omni::rl`: `LatentOmniModel` device transfer, offline critic
//! reward scaling, continuous tanh-Jacobian precision, non-finite `.folo` guards, `prev_n3`
//! provenance, Dyna resize, F16 frozen world model, and shared imagination perception parity.

use folo_omni::rl::simnorm;
use folo_world::{WorldVae, WorldVaeConfig, symlog_f32};

use super::*;

#[test]
fn latent_device_f16_wm_offline_grounding_and_dyna_resize() {
    // 1. LatentOmniModel device transfer (CPU & GPU).
    let dir = TestDir::new("omni-rl-latent-device");
    let ds = make_arena_world_ds(&dir, 2, 4, false, 101);
    let classes = super::common::arena_classes();
    for dev in super::devices() {
        let mut rng = Rng::seed(202);
        let vae = WorldVae::new(WorldVaeConfig::new(4, 4).with_base_channels(8), &mut rng).unwrap();
        let mcfg = tiny_disc_cfg([128, 128], classes.len(), 2, 9)
            .with_class_names(classes.clone())
            .with_latent(4, 4);
        let omni = crate::common::perturbed_model(mcfg.clone(), &mut rng);
        let mut tr = OmniRlTrainer::with_actor_critic(
            LatentOmniModel::new(omni, vae).unwrap(),
            new_ac(small_ac_cfg(&mcfg, 24, 1, 2, 21), 203),
            ds.action_space().clone(),
            rl_cfg(2, 2, 1, 204).with_device(dev),
            ds.as_ref(),
        )
        .unwrap();
        assert!(
            tr.world_model().omni().device() == dev
                && tr.world_model().vae().device() == dev
                && !tr.world_model().is_training()
        );
        super::assert_finite_training(&tr.train().unwrap(), 2);
    }

    // 2. Offline critic grounding applies exact ObjectAwareBranchScorer 10x reward scale.
    let mcfg = tiny_disc_cfg([32, 32], 2, 1, 2).with_class_names(vec!["player".into(), "star".into()]);
    let m_rew = new_model(mcfg.clone(), 301);
    with_named_params(&m_rew, |n, p| {
        if n == "dynamics.reward_done_head.reward_out.weight" {
            p.copy_from(&Tensor::zeros(p.dims())).unwrap();
        } else if n == "dynamics.reward_done_head.reward_out.bias" {
            p.copy_from(&Tensor::full(p.dims(), symlog_f32(1.0))).unwrap();
        }
    });
    let mut ep = make_ep(4, 0.25, vec![0, 1, 0], Some(vec![1.0; 3]));
    ep.dones = vec![DoneFlag::Terminated; 3];
    let ac_cfg = small_ac_cfg(&mcfg, 24, 1, 2, 31);
    let mut bcfg = rl_cfg(25, 4, 1, 303)
        .with_td_lambda(0.0, 0.0)
        .with_lrs(1e-3, 3e-2)
        .with_objectives(vec![OmniPlanObjective::NeuralReward { weight: 10.0 }]);
    bcfg.critic_slow_reg = 0.0;
    let run_off = |w: f32| {
        *OmniRlTrainer::from_episodes(
            clone_w(&m_rew),
            new_ac(ac_cfg.clone(), 302),
            disc_space(2),
            bcfg.clone().with_offline_critic_weight(w),
            vec![ep.clone()],
        )
        .unwrap()
        .train()
        .unwrap()
        .mean_critic_values
        .last()
        .unwrap()
    };
    assert!((run_off(0.0) - 10.0).abs() < 1.5 && (run_off(10.0) - 10.0).abs() < 1.5);

    // 3. Dyna collect validates action space & resizes 64x64 -> 32x32.
    let amcfg = tiny_arena_model_cfg(2, 0);
    let mut tr = OmniRlTrainer::new(
        new_perturbed_model(amcfg.clone(), 802),
        small_ac_cfg(&amcfg, 24, 1, 2, 21),
        rl_cfg(2, 2, 1, 804),
        ds.as_ref(),
    )
    .unwrap();
    assert_err_invalid(tr.collect_env_episodes(make_env("drive", 32, 4, true).as_mut(), 1, 3, true, None));
    let mut hi_env = arena_env(64, 6);
    assert_eq!(tr.collect_env_episodes(hi_env.as_mut(), 1, 4, false, None).unwrap().episodes_collected, 1);

    // 4. Frozen F16 world model on F16 GPU (LegacyPool & GeoSpatial+Q).
    if let Some(dev) = gpu()
        && folo_core::backend::computes_f16(dev)
    {
        let fmcfg = tiny_disc_cfg([32, 32], 2, 2, 3).with_class_names(vec!["player".into(), "star".into()]);
        let (sp3, fep) = (disc_space(3), make_synthetic_episode(4, 3, 0.2));
        for (geo_q, use_fp) in [(false, true), (true, true)] {
            let mut m = new_perturbed_model(fmcfg.clone(), 9101);
            m.to_dtype(DType::F16).unwrap();
            let ac_c = if geo_q {
                small_sota_ac_cfg(&fmcfg, 24, 1, 2, 21).with_simnorm_groups(4)
            } else {
                small_ac_cfg(&fmcfg, 24, 1, 2, 21)
            };
            let rep = OmniRlTrainer::from_episodes(
                m,
                new_ac(ac_c, 9102),
                sp3.clone(),
                rl_sota_cfg(2, 2, 2, 9103).with_use_future_pyramid_features(use_fp).with_device(dev),
                vec![fep.clone()],
            )
            .unwrap()
            .train()
            .unwrap();
            super::assert_finite_training(&rep, 2);
        }
    }
}

#[test]
fn validation_guards_continuous_precision_and_provenance() {
    let mut rng = Rng::seed(401);
    // 1. Continuous tanh-Jacobian softplus at |u|=10 & interior precision near +-1.
    let mk_cont = |b: usize, d: usize, ls: f32| OmniPolicyDist::Continuous {
        mean: Tensor::zeros([b, d]),
        log_std: Tensor::full([b, d], ls),
        log_std_min: -5.0,
        log_std_max: 2.0,
    };
    let s1 = ActionSpace::Continuous { dim: 1, low: vec![-1.0], high: vec![1.0], names: vec!["x".into()] };
    let lp3 = f32_vec(
        &mk_cont(3, 1, 0.0).log_prob_continuous_raw(&t_f32(&[10.0, -10.0, 0.0], [3, 1]), &s1).unwrap(),
    );
    let half_ln_2pi = 0.5 * (2.0 * std::f64::consts::PI).ln();
    let want_10 =
        (-50.0 - half_ln_2pi - 2.0 * (std::f64::consts::LN_2 - 10.0 - (-20.0f64).exp().ln_1p())) as f32;
    assert!(
        (lp3[0] - want_10).abs() < 1e-4
            && (lp3[1] - want_10).abs() < 1e-4
            && (lp3[2] + half_ln_2pi as f32).abs() < 1e-5
    );
    let d1 = mk_cont(1, 1, -2.0);
    let near_hi: f32 = 0.999_999_5;
    let exact_u = (0.5 * ((f64::from(near_hi) + 1.0) / (1.0 - f64::from(near_hi))).ln()) as f32;
    let v_t = f32_vec(&d1.log_prob_continuous(&t_f32(&[near_hi], [1, 1]), &s1).unwrap())[0];
    let v_r = f32_vec(&d1.log_prob_continuous_raw(&t_f32(&[exact_u], [1, 1]), &s1).unwrap())[0];
    assert!((v_t - v_r).abs() < 1e-3 && d1.log_prob_continuous(&t_f32(&[1.0001], [1, 1]), &s1).is_err());

    // 2. SimNorm, ReturnNormalizer overflow, non-finite .folo & prev_n3 invalidation on context mutation.
    let x28 = Tensor::randn([2, 8], 0.0, 1.0, &mut rng);
    assert!(simnorm(&x28, 8).is_err() && simnorm(&x28, 3).is_err() && simnorm(&x28, 0).is_ok());
    let mut rn = ReturnNormalizer::new(0.1, 1.0).unwrap();
    rn.update(&[-10.0, 10.0]).unwrap();
    let rn_prev = rn.clone();
    assert!(rn.update(&[-3.0e38, 3.0e38]).is_err() && rn == rn_prev);

    let m = new_ac(
        set_fields!(OmniActorCriticConfig::default(); feature_dim = 16, action = disc_act(3), hidden_dim = 16, num_layers = 1, num_critics = 2),
        1001,
    );
    let p = &m.actor.named_tensors()[0].tensor;
    let mut v = f32_vec(p);
    v[0] = f32::NAN;
    copy_no_grad(p, &t_f32(&v, p.dims()));
    assert_err_invalid(load_omni_actor_critic_from_bytes(
        write_omni_actor_critic_to_bytes(&m, &disc_space(3), None).unwrap(),
        Device::Cpu,
    ));

    let (ma, mb) = (make_tiny_model(disc_act(3), 2, 8, 601), make_tiny_model(disc_act(3), 2, 8, 602));
    let ea = rollout_reset(clone_w(&ma), &test_images(32, 32, &[1, 7]), 1, true, 1);
    let sa = ea.fork_state();
    let ref_f = |m: &FoloOmniModel, ctx: &Tensor, mem: Option<&Tensor>| {
        extract_rl_features_from_ctx(&m.extract_perception_context(ctx).unwrap(), mem).unwrap()
    };
    close(
        extract_rl_features_from_state(&mb, &sa).unwrap().as_tensor(),
        ref_f(&mb, &sa.context, sa.memory.as_ref()).as_tensor(),
        1e-5,
        "cross-model",
    );
    copy_no_grad(&sa.context, &randn(sa.context.dims(), 0.5, &mut Rng::seed(603)));
    close(
        extract_rl_features_from_state(ea.omni_model(), &sa).unwrap().as_tensor(),
        ref_f(ea.omni_model(), &sa.context, sa.memory.as_ref()).as_tensor(),
        1e-5,
        "mut ctx",
    );
}

#[test]
fn shared_imagination_perception_matches_unshared_training_bitwise() {
    struct UnsharedOmni(FoloOmniModel);
    impl Module for UnsharedOmni {
        fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
            self.0.visit_children(f);
        }
        fn set_training(&self, training: bool) {
            self.0.set_training(training);
        }
        fn is_training(&self) -> bool {
            self.0.is_training()
        }
    }
    delegate_omni_model!(UnsharedOmni, 0);

    let make_rand_ep = |n: usize, seed: u64, acts_d: Vec<u32>, acts_c: Vec<f32>, rewards: Vec<f32>| {
        let mut ep = make_ep(n, 0.0, acts_d, Some(rewards));
        ep.frames = f32_vec(&randn([n, 3, 32, 32], 0.4, &mut Rng::seed(seed)));
        ep.actions_continuous = acts_c;
        ep
    };
    let assert_parity = |wm: FoloOmniModel,
                         ac_cfg: OmniActorCriticConfig,
                         space: ActionSpace,
                         tcfg: OmniRlTrainConfig,
                         eps: Vec<OmniRlEpisode>| {
        let init_ac = new_ac(ac_cfg, 501);
        let init_wm_bits = snapshot_tensor_bits(&wm);
        let mut shared = OmniRlTrainer::from_episodes(
            clone_w(&wm),
            init_ac.clone_weights().unwrap(),
            space.clone(),
            tcfg.clone(),
            eps.clone(),
        )
        .unwrap();
        let mut unshared = OmniRlTrainer::from_episodes(UnsharedOmni(wm), init_ac, space, tcfg, eps).unwrap();
        let (rep_s, rep_u) = (shared.train().unwrap(), unshared.train().unwrap());
        assert_eq!(rep_s, rep_u);
        let ((wm_s, ac_s), (_, ac_u)) = (shared.into_parts(), unshared.into_parts());
        assert_named_bits_eq(&snapshot_tensor_bits(&ac_s), &snapshot_tensor_bits(&ac_u), "ac parity");
        assert_named_bits_eq(&snapshot_tensor_bits(&wm_s), &init_wm_bits, "wm frozen");
    };

    // Discrete ObjectRelations Q-critic+ranked+PER+offline + Continuous LegacyPool+BC.
    let m2 = new_perturbed_model(
        tiny_disc_cfg([32, 32], 2, 2, 3)
            .with_memory_channels(8)
            .with_class_names(vec!["actor".into(), "target".into()]),
        711,
    );
    let mut tcfg2 = rl_cfg(2, 3, 3, 713)
        .with_sample(SampleConfig::new(OdeSolver::Euler, 2))
        .with_use_future_pyramid_features(false)
        .with_prioritized_replay_alpha(0.5)
        .with_offline_critic_weight(0.25)
        .with_objectives(vec![
            OmniPlanObjective::NeuralReward { weight: 1.0 },
            OmniPlanObjective::Approach {
                actor_class: "actor".into(),
                target_class: "target".into(),
                weight: 0.5,
            },
        ])
        .with_nms(nms_conf(0.05));
    tcfg2.rank_actions = true;
    assert_parity(
        m2.clone_weights().unwrap(),
        small_mode_ac_cfg(m2.config(), OmniRlFeatureMode::ObjectRelations, 24, 2).with_q_critic(true),
        disc_space(3),
        tcfg2,
        vec![make_rand_ep(4, 712, vec![0, 2, 1], Vec::new(), vec![0.1, 0.4, -0.2])],
    );

    let m3 = new_perturbed_model(OmniModelConfig::new(OmniScale::TinyTest, [32, 32], 2, 1, cont_act(2)), 721);
    assert_parity(
        m3.clone_weights().unwrap(),
        small_ac_cfg(m3.config(), 24, 1, 2, 21),
        cont_space(2, -1.0, 1.0),
        rl_cfg(2, 2, 3, 723)
            .with_sample(SampleConfig::new(OdeSolver::Euler, 1))
            .with_use_future_pyramid_features(false)
            .with_bc_weight(0.1),
        vec![make_rand_ep(4, 722, Vec::new(), vec![-0.4, 0.3, 0.2, -0.1, 0.5, 0.0], vec![0.3, -0.1, 0.2])],
    );
}
