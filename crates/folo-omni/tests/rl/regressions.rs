//! Regression tests for `folo_omni::rl`: `LatentOmniModel` device transfer, offline critic
//! reward scaling, malformed `ActionSpace` / `SimNorm` / `ReturnNormalizer` / non-finite `.folo`
//! guards, continuous tanh-Jacobian & endpoint precision, `prev_n3` & channel validation, Dyna
//! resize, and F16 frozen world model.

use folo_omni::rl::simnorm;
use folo_world::{PlannerConfig, SymlogTwoHot, WorldVae, WorldVaeConfig, symlog_f32};

use super::*;

#[test]
fn invalid_action_precedes_invalid_unimix() {
    let config = OmniActorCriticConfig { action: disc_act(0), unimix: 1.0, ..Default::default() };
    assert!(matches!(config.validate(), Err(folo_omni::OmniError::World(_))));
}

#[test]
fn latent_device_transfer_f16_frozen_wm_offline_grounding_and_dyna_resize() {
    // 1. LatentOmniModel moved to device + eval before dataset encoding (CPU & GPU).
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
        let ac = new_ac(small_ac_cfg(&mcfg, 24, 1, 2, 21), 203);
        let mut tr = OmniRlTrainer::with_actor_critic(
            LatentOmniModel::new(omni, vae).unwrap(),
            ac,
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
        let rep = tr.train().unwrap();
        super::assert_finite_training(&rep, 2);
    }

    // 2. Offline critic grounding applies exact ObjectAwareBranchScorer reward scale (10x) & unrewarded object objectives.
    let mcfg = tiny_disc_cfg([32, 32], 2, 1, 2).with_class_names(vec!["player".into(), "star".into()]);
    let m_rew = new_model(mcfg.clone(), 301);
    with_named_params(&m_rew, |n, p| {
        if n == "dynamics.reward_done_head.reward_out.weight" {
            p.copy_from(&Tensor::zeros(p.dims())).unwrap();
        } else if n == "dynamics.reward_done_head.reward_out.bias" {
            p.copy_from(&Tensor::full(p.dims(), symlog_f32(1.0))).unwrap();
        }
    });
    let ep = OmniRlEpisode {
        num_frames: 4,
        frame_shape: [3, 32, 32],
        frames: vec![0.25; 4 * 3 * 32 * 32],
        actions_discrete: vec![0, 1, 0],
        actions_continuous: Vec::new(),
        rewards: Some(vec![1.0; 3]),
        dones: vec![DoneFlag::Terminated; 3],
    };
    let sp2 = disc_space(2);
    let ac_cfg = small_ac_cfg(&mcfg, 24, 1, 2, 31);
    let mut bcfg = rl_cfg(25, 4, 1, 303)
        .with_td_lambda(0.0, 0.0)
        .with_lrs(1e-3, 3e-2)
        .with_objectives(vec![OmniPlanObjective::NeuralReward { weight: 10.0 }]);
    bcfg.critic_slow_reg = 0.0;
    let run_off = |w: f32| {
        *OmniRlTrainer::from_episodes(
            m_rew.clone_weights().unwrap(),
            new_ac(ac_cfg.clone(), 302),
            sp2.clone(),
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
    let mut unrew = ep;
    unrew.rewards = None;
    let rep_obj = OmniRlTrainer::from_episodes(
        m_rew,
        new_ac(ac_cfg, 305),
        sp2,
        rl_cfg(2, 2, 1, 304)
            .with_offline_critic_weight(0.5)
            .with_objectives(vec![OmniPlanObjective::KeepVisible { class_name: "star".into(), bonus: 2.0 }])
            .with_nms(NmsConfig { conf: 0.05, ..Default::default() }),
        vec![unrew],
    )
    .unwrap()
    .train()
    .unwrap();
    assert!(rep_obj.final_critic_loss.is_finite() && rep_obj.final_actor_loss.is_finite());

    // 3. Dyna collect validates action space & resizes mismatched env resolution (64x64 -> 32x32).
    let amcfg = tiny_arena_model_cfg(2, 0);
    let am = new_perturbed_model(amcfg.clone(), 802);
    let mut tr =
        OmniRlTrainer::new(am, small_ac_cfg(&amcfg, 24, 1, 2, 21), rl_cfg(2, 2, 1, 804), ds.as_ref())
            .unwrap();
    let mut wrong_env = make_env("drive", 32, 4, true);
    assert_err_invalid(tr.collect_env_episodes(wrong_env.as_mut(), 1, 3, true, None));
    let mut hi_env = super::arena_env(64, 6);
    assert_eq!(tr.collect_env_episodes(hi_env.as_mut(), 1, 4, false, None).unwrap().episodes_collected, 1);
    let pcfg = OmniPlannerConfig::new(PlannerConfig::cem(1, 3, 1, 1).with_seed(5), neural_obj());
    assert_eq!(
        tr.collect_env_episodes(hi_env.as_mut(), 1, 3, true, Some(&pcfg)).unwrap().total_pool_episodes,
        4
    );
    assert!(tr.train_iterations(2).unwrap().final_critic_loss.is_finite());

    // 4. Frozen F16 world model on F16 GPU works for LegacyPool & GeoSpatial+Q, use_future_pyramid_features F/T.
    if let Some(dev) = gpu()
        && folo_core::backend::computes_f16(dev)
    {
        let fmcfg = tiny_disc_cfg([32, 32], 2, 2, 3).with_class_names(vec!["player".into(), "star".into()]);
        let (sp3, fep) = (disc_space(3), make_synthetic_episode(4, 3, 0.2));
        for (geo_q, use_fp) in [(false, false), (false, true), (true, false), (true, true)] {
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
    // 1. Malformed ActionSpaces rejected cleanly without panicking across PolicyDist & ActorCritic.
    let mk_cont = |b: usize, d: usize, ls: f32| OmniPolicyDist::Continuous {
        mean: Tensor::zeros([b, d]),
        log_std: Tensor::full([b, d], ls),
        log_std_min: -5.0,
        log_std_max: 2.0,
    };
    let cont_dist = mk_cont(2, 2, 0.0);
    let disc_dist = OmniPolicyDist::Discrete { logits: Tensor::zeros([2, 3]), unimix: 0.01 };
    let c2 = |low: Vec<f32>| ActionSpace::Continuous {
        dim: 2,
        names: vec!["x".into(), "y".into()],
        low,
        high: vec![1.0, 1.0],
    };
    let bad_cont = [
        ActionSpace::Continuous { dim: 0, names: vec![], low: vec![], high: vec![] },
        c2(vec![-1.0]),
        c2(vec![2.0, -1.0]),
        c2(vec![1.0, -1.0]),
        c2(vec![f32::NAN, -1.0]),
    ];
    let bad_disc = [
        ActionSpace::Discrete { names: vec![] },
        ActionSpace::Discrete { names: vec!["a".into(), "  ".into()] },
    ];
    let (z22, ca, da) =
        (Tensor::zeros([2, 2]), vec![Action::Continuous(vec![0.0, 0.0]); 2], vec![Action::Discrete(0); 2]);
    for b in &bad_cont {
        assert_err_invalid(cont_dist.log_prob_continuous_raw(&z22, b));
        assert_err_invalid(cont_dist.log_prob_continuous(&z22, b));
        assert_err_invalid(cont_dist.log_prob_actions(&ca, b));
        assert_err_invalid(cont_dist.greedy_actions(b));
    }
    for b in &bad_disc {
        assert_err_invalid(disc_dist.log_prob_actions(&da, b));
        assert_err_invalid(disc_dist.greedy_actions(b));
    }
    let m_c = make_tiny_model(cont_act(2), 1, 0, 402);
    let ac_c = OmniActorCritic::new(OmniActorCriticConfig::for_model(m_c.config()), &mut rng).unwrap();
    let e_c = rollout_reset(m_c, &[make_test_image(32, 32, 0)], 1, true, 1);
    for b in bad_cont.iter().chain(&bad_disc) {
        assert_err_invalid(ac_c.select_action(e_c.omni_model(), e_c.state(), b, true, &mut rng));
    }

    // 2. Continuous tanh-Jacobian softplus at large |u|=10 & interior precision near +-1 & symmetric [0,1] endpoints.
    let s1 = ActionSpace::Continuous { dim: 1, low: vec![-1.0], high: vec![1.0], names: vec!["x".into()] };
    let lp3 = mk_cont(3, 1, 0.0)
        .log_prob_continuous_raw(&Tensor::from_vec(vec![10.0f32, -10.0, 0.0], [3, 1]).unwrap(), &s1)
        .unwrap()
        .to_vec::<f32>()
        .unwrap();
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
    let lp1 = |d: &OmniPolicyDist, v: f32, sp: &ActionSpace| {
        d.log_prob_continuous(&t_f32(&[v], [1, 1]), sp).unwrap().to_vec::<f32>().unwrap()[0]
    };
    let v_t = lp1(&d1, near_hi, &s1);
    let v_r =
        d1.log_prob_continuous_raw(&t_f32(&[exact_u], [1, 1]), &s1).unwrap().to_vec::<f32>().unwrap()[0];
    let (v_lo, v_hi) = (lp1(&d1, -1.0, &s1), lp1(&d1, 1.0, &s1));
    assert!((v_t - v_r).abs() < 1e-3 && v_lo.is_finite() && (v_lo - v_hi).abs() < 1e-3 && v_hi < v_t);
    let unit_s = ActionSpace::Continuous { dim: 1, low: vec![0.0], high: vec![1.0], names: vec!["t".into()] };
    let d1_std = mk_cont(1, 1, 0.0);
    assert!((lp1(&d1_std, 0.0, &unit_s) - lp1(&d1_std, 1.0, &unit_s)).abs() < 1e-4);
    for oob in [1.0001f32, -1.0001, f32::NAN] {
        assert!(d1.log_prob_continuous(&t_f32(&[oob], [1, 1]), &s1).is_err());
    }

    // 3. SimNorm, PPO, gather_action_q_logits, ReturnNormalizer overflow, non-finite .folo, degenerate meta, OOB episode, action-space swap.
    assert!(OmniActorCriticConfig::default().with_hidden_dim(8).with_simnorm_groups(8).validate().is_err());
    let x28 = Tensor::randn([2, 8], 0.0, 1.0, &mut rng);
    assert!(
        simnorm(&x28, 8).is_err()
            && simnorm(&x28, 3).is_err()
            && simnorm(&Tensor::zeros([0, 8]), 4).is_err()
            && simnorm(&Tensor::from_vec(vec![1u32; 8], [2, 4]).unwrap(), 2).is_err()
            && simnorm(&x28, 0).is_ok()
    );
    assert!(
        OmniRlTrainConfig::default().with_ppo(2, 0.0).validate().is_err()
            && OmniRlTrainConfig::default().with_ppo(2, 0.2).validate().is_ok()
    );
    let ac_q = OmniActorCritic::new(
        set_fields!(OmniActorCriticConfig::default(); feature_dim = 8, action = disc_act(3), hidden_dim = 16, num_layers = 1, num_critics = 1, twohot = SymlogTwoHot::new(15, 8.0).unwrap(), use_q_critic = true),
        &mut rng,
    )
    .unwrap();
    assert!(
        ac_q.gather_action_q_logits(
            &Tensor::zeros([0, 3, 15]),
            &Tensor::from_vec(Vec::<u32>::new(), [0, 1]).unwrap()
        )
        .is_err()
    );

    assert!(
        set_fields!(ReturnNormalizer::default(); ema_lo = -3.0e38, ema_hi = 3.0e38, initialized = true)
            .validate()
            .is_err()
    );
    let mut rn = ReturnNormalizer::new(0.1, 1.0).unwrap();
    rn.update(&[-10.0, 10.0]).unwrap();
    let rn_prev = rn.clone();
    assert!(rn.update(&[-3.0e38, 3.0e38]).is_err() && rn == rn_prev);

    let (dir, sp3) = (TestDir::new("omni-rl-nan-io"), disc_space(3));
    for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let m = new_ac(
            set_fields!(OmniActorCriticConfig::default(); feature_dim = 16, action = disc_act(3), hidden_dim = 16, num_layers = 1, num_critics = 2),
            1001,
        );
        let p = &m.actor.named_tensors()[0].tensor;
        let mut v = p.to_vec::<f32>().unwrap();
        v[0] = bad_val;
        copy_no_grad(p, &Tensor::from_vec(v, p.dims()).unwrap());
        assert_err_invalid(load_omni_actor_critic_from_bytes(
            write_omni_actor_critic_to_bytes(&m, &sp3, None).unwrap(),
            Device::Cpu,
        ));
        let path = dir.path().join("bad.folo");
        save_omni_actor_critic(&path, &m, &sp3, None).unwrap();
        assert_err_invalid(load_omni_actor_critic(&path, Device::Cpu));
    }

    let mc1 = make_tiny_model(cont_act(1), 2, 0, 8401);
    let ac1 =
        new_ac(OmniActorCriticConfig::for_model(mc1.config()).with_hidden_dim(16).with_num_layers(1), 8402);
    assert!(
        OmniActorCriticMeta {
            family: OMNI_RL_FAMILY.into(),
            spec: OMNI_RL_FORMAT_SPEC,
            config: ac1.config().clone(),
            action_space: ActionSpace::Continuous {
                dim: 1,
                low: vec![0.5],
                high: vec![0.5],
                names: vec!["x".into()]
            },
            return_normalizer: ReturnNormalizer::default()
        }
        .validate()
        .is_err()
    );
    let oob_ep = OmniRlEpisode {
        num_frames: 3,
        frame_shape: [3, 32, 32],
        frames: vec![0.0; 3 * 3 * 32 * 32],
        actions_discrete: vec![],
        actions_continuous: vec![0.25, 1.5],
        rewards: Some(vec![0.0, 0.0]),
        dones: vec![DoneFlag::Running, DoneFlag::Terminated],
    };
    assert!(
        OmniRlTrainer::from_episodes(mc1, ac1, s1, rl_cfg(1, 2, 2, 0).with_bc_weight(0.5), vec![oob_ep])
            .is_err()
    );

    let ds_dir = TestDir::new("omni-rl-r2-swap");
    let ds = make_arena_world_ds(&ds_dir, 2, 5, false, 8201);
    let ActionSpace::Discrete { mut names } = ds.action_space().clone() else { unreachable!() };
    names.swap(0, 1);
    let m9 = make_tiny_model(disc_act(9), 2, 4, 8202);
    let ac9 =
        new_ac(OmniActorCriticConfig::for_model(m9.config()).with_hidden_dim(16).with_num_layers(1), 8203);
    assert!(
        OmniRlTrainer::with_actor_critic(
            m9,
            ac9,
            ActionSpace::Discrete { names },
            rl_cfg(1, 2, 2, 0),
            ds.as_ref()
        )
        .is_err()
    );

    // 4. prev_n3 invalidation on model swap & in-place context mutation + future channel validation.
    let (ma, mb) = (make_tiny_model(disc_act(3), 2, 8, 601), make_tiny_model(disc_act(3), 2, 8, 602));
    let frames = test_images(32, 32, &[1, 7]);
    let ea = rollout_reset(ma.clone_weights().unwrap(), &frames, 1, true, 1);
    let sa = ea.fork_state();
    let ref_feats = |m: &FoloOmniModel, ctx: &Tensor, mem: Option<&Tensor>| {
        extract_rl_features_from_ctx(&m.extract_perception_context(ctx).unwrap(), mem).unwrap()
    };
    close(
        extract_rl_features_from_state(&mb, &sa).unwrap().as_tensor(),
        ref_feats(&mb, &sa.context, sa.memory.as_ref()).as_tensor(),
        1e-5,
        "cross-model",
    );
    copy_no_grad(&sa.context, &Tensor::randn(sa.context.dims(), 0.0, 0.5, &mut Rng::seed(603)));
    close(
        extract_rl_features_from_state(ea.omni_model(), &sa).unwrap().as_tensor(),
        ref_feats(ea.omni_model(), &sa.context, sa.memory.as_ref()).as_tensor(),
        1e-5,
        "mut ctx",
    );
    let mut ba = batched_eng(ma, 2, 1, true, 1);
    ba.reset_broadcast(&frames, &[], Some(1)).unwrap();
    let bsa = ba.fork_state();
    copy_no_grad(&bsa.context, &Tensor::randn(bsa.context.dims(), 0.0, 0.5, &mut Rng::seed(604)));
    close(
        extract_rl_features_from_batched_state(ba.omni_model(), &bsa, Some(2)).unwrap().as_tensor(),
        ref_feats(ba.omni_model(), &bsa.context, bsa.memory.as_ref()).as_tensor(),
        1e-5,
        "bat mut",
    );
    let pctx = mb.extract_perception_context(&sa.context).unwrap();
    let bad_fp = FuturePyramid {
        f3: pctx.n3.clone(),
        f4: pctx.n4.clone(),
        f5: Tensor::zeros([1, mb.config().scale.spec().neck[2] + 4, 1, 1]),
    };
    assert_err_invalid(extract_rl_features_from_future(&mb, &bad_fp, None, None));
    assert_err_invalid(extract_rl_features_from_future(
        &mb,
        &FuturePyramid { f3: pctx.n3, f4: pctx.n4, f5: pctx.n5 },
        None,
        Some(&Tensor::zeros([1, 12, 4, 4])),
    ));
}

#[test]
fn shared_imagination_perception_matches_unshared_training_bitwise() {
    // Transparent wrapper bypassing concrete FoloOmniModel downcasting to exercise the exact unshared path.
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

    let make_ep =
        |n: usize, seed: u64, acts_d: Vec<u32>, acts_c: Vec<f32>, rewards: Vec<f32>| OmniRlEpisode {
            num_frames: n,
            frame_shape: [3, 32, 32],
            frames: Tensor::randn([n, 3, 32, 32], 0.0, 0.4, &mut Rng::seed(seed)).to_vec::<f32>().unwrap(),
            actions_discrete: acts_d,
            actions_continuous: acts_c,
            rewards: Some(rewards),
            dones: vec![DoneFlag::Running; n - 1],
        };
    let assert_parity = |wm: FoloOmniModel,
                         ac_cfg: OmniActorCriticConfig,
                         space: ActionSpace,
                         tcfg: OmniRlTrainConfig,
                         eps: Vec<OmniRlEpisode>| {
        let init_ac = new_ac(ac_cfg, 501);
        let (init_ac_bits, init_wm_bits) = (snapshot_tensor_bits(&init_ac), snapshot_tensor_bits(&wm));
        let mut shared = OmniRlTrainer::from_episodes(
            wm.clone_weights().unwrap(),
            init_ac.clone_weights().unwrap(),
            space.clone(),
            tcfg.clone(),
            eps.clone(),
        )
        .unwrap();
        let mut unshared = OmniRlTrainer::from_episodes(UnsharedOmni(wm), init_ac, space, tcfg, eps).unwrap();

        let (rep_s, rep_u) = (shared.train().unwrap(), unshared.train().unwrap());
        assert_eq!(rep_s, rep_u);
        assert!(
            rep_s.actor_steps > 0
                && rep_s.critic_steps > 0
                && rep_s.final_actor_loss.is_finite()
                && rep_s.final_critic_loss.is_finite()
        );

        let (wm_s, ac_s) = shared.into_parts();
        let (_, ac_u) = unshared.into_parts();
        let ac_s_bits = snapshot_tensor_bits(&ac_s);
        assert_named_bits_eq(&ac_s_bits, &snapshot_tensor_bits(&ac_u), "ac parity");
        assert_eq!(ac_s_bits.len(), init_ac_bits.len());
        for ((n, _), (m, _)) in ac_s_bits.iter().zip(&init_ac_bits) {
            assert_eq!(n, m);
        }
        let changed = |pfx: &[&str]| {
            ac_s_bits
                .iter()
                .zip(&init_ac_bits)
                .any(|((n, a), (_, b))| pfx.iter().any(|p| n.starts_with(p)) && a != b)
        };
        assert!(changed(&["actor."]) && changed(&["critics.", "q_critics."]));
        assert!(wm_s.named_tensors().iter().all(|nt| !nt.tensor.requires_grad()));
        assert_named_bits_eq(&snapshot_tensor_bits(&wm_s), &init_wm_bits, "world model frozen");
    };

    // 1. Discrete GeoSpatial + recurrent memory + context_len=2 + PER + offline grounding.
    let m1 = new_perturbed_model(
        tiny_disc_cfg([32, 32], 3, 2, 4).with_memory_channels(8).with_class_names(vec![
            "a".into(),
            "b".into(),
            "c".into(),
        ]),
        701,
    );
    let ac1 = small_mode_ac_cfg(m1.config(), OmniRlFeatureMode::GeoSpatial, 24, 2);
    let ep1 = make_ep(5, 702, vec![0, 1, 2, 3], Vec::new(), vec![0.2, -0.3, 0.5, 0.1]);
    let tcfg1 = rl_cfg(2, 2, 3, 703)
        .with_sample(SampleConfig::new(OdeSolver::Euler, 2))
        .with_use_future_pyramid_features(false)
        .with_prioritized_replay_alpha(0.5)
        .with_offline_critic_weight(0.25);
    assert_parity(m1, ac1, disc_space(4), tcfg1, vec![ep1]);

    // 2. Discrete ObjectRelations + detection objective + Q-critic + ranked groups.
    let m2 = new_perturbed_model(
        tiny_disc_cfg([32, 32], 2, 2, 3).with_class_names(vec!["actor".into(), "target".into()]),
        711,
    );
    let ac2 = small_mode_ac_cfg(m2.config(), OmniRlFeatureMode::ObjectRelations, 24, 2).with_q_critic(true);
    let ep2 = make_ep(4, 712, vec![0, 2, 1], Vec::new(), vec![0.1, 0.4, -0.2]);
    let mut tcfg2 = rl_cfg(2, 3, 3, 713)
        .with_sample(SampleConfig::new(OdeSolver::Euler, 1))
        .with_use_future_pyramid_features(false)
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
    assert_parity(m2, ac2, disc_space(3), tcfg2, vec![ep2]);

    // 3. Continuous LegacyPool + context_len=1 + BC anchor.
    let m3 = new_perturbed_model(OmniModelConfig::new(OmniScale::TinyTest, [32, 32], 2, 1, cont_act(2)), 721);
    let ac3 = small_ac_cfg(m3.config(), 24, 1, 2, 21);
    let ep3 = make_ep(4, 722, Vec::new(), vec![-0.4, 0.3, 0.2, -0.1, 0.5, 0.0], vec![0.3, -0.1, 0.2]);
    let tcfg3 = rl_cfg(2, 2, 3, 723)
        .with_sample(SampleConfig::new(OdeSolver::Euler, 1))
        .with_use_future_pyramid_features(false)
        .with_bc_weight(0.1);
    assert_parity(m3, ac3, cont_space(2, -1.0, 1.0), tcfg3, vec![ep3]);
}
