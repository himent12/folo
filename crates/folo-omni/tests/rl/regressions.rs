//! Regression tests for `folo_omni::rl`: `LatentOmniModel` device transfer, offline critic
//! reward scaling, malformed `ActionSpace` / `SimNorm` / `ReturnNormalizer` / non-finite `.folo`
//! guards, continuous tanh-Jacobian & endpoint precision, `prev_n3` & channel validation, Dyna
//! resize, and F16 frozen world model.

use folo_api::OmniPlanObjective;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::{Action, ActionSpace, DoneFlag, EnvConfig, create_env};
use folo_nn::Module;
use folo_test_support::TestDir;
use folo_vision::nms::NmsConfig;
use folo_world::{
    PlannerConfig, PlannerKind, SymlogTwoHot, WorldActionConfig, WorldVae, WorldVaeConfig, symlog_f32,
};

use folo_omni::rl::simnorm;
use folo_omni::{
    BatchedOmniRolloutEngine, FoloOmniModel, FuturePyramid, LatentOmniModel, OMNI_RL_FAMILY,
    OMNI_RL_FORMAT_SPEC, OmniActorCritic, OmniActorCriticConfig, OmniActorCriticMeta, OmniError,
    OmniModelConfig, OmniPlannerConfig, OmniPolicyDist, OmniRlEpisode, OmniRlTrainConfig, OmniRlTrainer,
    OmniRolloutEngine, OmniScale, ReturnNormalizer, extract_rl_features_from_batched_state,
    extract_rl_features_from_ctx, extract_rl_features_from_future, extract_rl_features_from_state,
    load_omni_actor_critic, load_omni_actor_critic_from_bytes, save_omni_actor_critic,
    write_omni_actor_critic_to_bytes,
};

use super::{
    assert_close, gpu, make_arena_world_ds, make_synthetic_episode, make_test_image, make_tiny_model,
    perturb_zero_inits, sample_1_det, tiny_arena_model_cfg,
};

#[test]
fn latent_device_transfer_f16_frozen_wm_offline_grounding_and_dyna_resize() {
    let sample_1 = sample_1_det();
    // 1. LatentOmniModel moved to device + eval before dataset encoding (CPU & GPU).
    let dir = TestDir::new("omni-rl-latent-device");
    let ds = make_arena_world_ds(&dir, 2, 4, false, 101);
    let classes = super::common::arena_classes();
    let mut devs = vec![Device::Cpu];
    if let Some(d) = gpu() {
        devs.push(d);
    }
    for dev in devs {
        let mut rng = Rng::seed(202);
        let vae = WorldVae::new(WorldVaeConfig::new(4, 4).with_base_channels(8), &mut rng).unwrap();
        let mcfg = OmniModelConfig::new(
            OmniScale::TinyTest,
            [128, 128],
            classes.len(),
            2,
            WorldActionConfig::Discrete { num_actions: 9 },
        )
        .with_class_names(classes.clone())
        .with_latent(4, 4);
        let omni = FoloOmniModel::new(mcfg.clone(), &mut rng).unwrap();
        perturb_zero_inits(&omni, &mut rng);
        let ac = OmniActorCritic::new(
            OmniActorCriticConfig::for_model(&mcfg)
                .with_hidden_dim(24)
                .with_num_layers(1)
                .with_num_critics(2)
                .with_twohot(SymlogTwoHot::new(21, 10.0).unwrap()),
            &mut Rng::seed(203),
        )
        .unwrap();
        let mut tr = OmniRlTrainer::with_actor_critic(
            LatentOmniModel::new(omni, vae).unwrap(),
            ac,
            ds.action_space().clone(),
            OmniRlTrainConfig::default()
                .with_iterations(2)
                .with_batch_size(2)
                .with_imagination_horizon(1)
                .with_sample(sample_1)
                .with_seed(204)
                .with_device(dev),
            ds.as_ref(),
        )
        .unwrap();
        assert!(
            tr.world_model().omni().device() == dev
                && tr.world_model().vae().device() == dev
                && !tr.world_model().is_training()
        );
        let rep = tr.train().unwrap();
        assert!(
            rep.iterations_completed == 2
                && rep.final_critic_loss.is_finite()
                && rep.final_actor_loss.is_finite()
        );
    }

    // 2. Offline critic grounding applies exact ObjectAwareBranchScorer reward scale (10x) & unrewarded object objectives.
    let mcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        2,
        1,
        WorldActionConfig::Discrete { num_actions: 2 },
    )
    .with_class_names(vec!["player".into(), "star".into()]);
    let m_rew = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(301)).unwrap();
    {
        let _ng = no_grad();
        for (n, p) in m_rew.named_parameters() {
            if n == "dynamics.reward_done_head.reward_out.weight" {
                p.copy_from(&Tensor::zeros(p.dims())).unwrap();
            } else if n == "dynamics.reward_done_head.reward_out.bias" {
                p.copy_from(&Tensor::full(p.dims(), symlog_f32(1.0))).unwrap();
            }
        }
    }
    let ep = OmniRlEpisode {
        num_frames: 4,
        frame_shape: [3, 32, 32],
        frames: vec![0.25; 4 * 3 * 32 * 32],
        actions_discrete: vec![0, 1, 0],
        actions_continuous: Vec::new(),
        rewards: Some(vec![1.0; 3]),
        dones: vec![DoneFlag::Terminated; 3],
    };
    let sp2 = ActionSpace::Discrete { names: vec!["a0".into(), "a1".into()] };
    let ac_cfg = OmniActorCriticConfig::for_model(&mcfg)
        .with_hidden_dim(24)
        .with_num_layers(1)
        .with_num_critics(2)
        .with_twohot(SymlogTwoHot::new(31, 10.0).unwrap());
    let mut bcfg = OmniRlTrainConfig::default()
        .with_iterations(25)
        .with_batch_size(4)
        .with_imagination_horizon(1)
        .with_td_lambda(0.0, 0.0)
        .with_lrs(1e-3, 3e-2)
        .with_objectives(vec![OmniPlanObjective::NeuralReward { weight: 10.0 }])
        .with_sample(sample_1)
        .with_seed(303);
    bcfg.critic_slow_reg = 0.0;
    let v_imag = *OmniRlTrainer::from_episodes(
        m_rew.clone_weights().unwrap(),
        OmniActorCritic::new(ac_cfg.clone(), &mut Rng::seed(302)).unwrap(),
        sp2.clone(),
        bcfg.clone().with_offline_critic_weight(0.0),
        vec![ep.clone()],
    )
    .unwrap()
    .train()
    .unwrap()
    .mean_critic_values
    .last()
    .unwrap();
    let v_off = *OmniRlTrainer::from_episodes(
        m_rew.clone_weights().unwrap(),
        OmniActorCritic::new(ac_cfg.clone(), &mut Rng::seed(302)).unwrap(),
        sp2.clone(),
        bcfg.with_offline_critic_weight(10.0),
        vec![ep.clone()],
    )
    .unwrap()
    .train()
    .unwrap()
    .mean_critic_values
    .last()
    .unwrap();
    assert!((v_imag - 10.0).abs() < 1.5 && (v_off - 10.0).abs() < 1.5);
    let mut unrew = ep;
    unrew.rewards = None;
    let rep_obj = OmniRlTrainer::from_episodes(
        m_rew,
        OmniActorCritic::new(ac_cfg, &mut Rng::seed(305)).unwrap(),
        sp2,
        OmniRlTrainConfig::default()
            .with_iterations(2)
            .with_batch_size(2)
            .with_imagination_horizon(1)
            .with_offline_critic_weight(0.5)
            .with_objectives(vec![OmniPlanObjective::KeepVisible { class_name: "star".into(), bonus: 2.0 }])
            .with_nms(NmsConfig { conf: 0.05, ..Default::default() })
            .with_sample(sample_1)
            .with_seed(304),
        vec![unrew],
    )
    .unwrap()
    .train()
    .unwrap();
    assert!(rep_obj.final_critic_loss.is_finite() && rep_obj.final_actor_loss.is_finite());

    // 3. Dyna collect validates action space & resizes mismatched env resolution (64x64 -> 32x32).
    let amcfg = tiny_arena_model_cfg(2, 0);
    let am = FoloOmniModel::new(amcfg.clone(), &mut Rng::seed(802)).unwrap();
    perturb_zero_inits(&am, &mut Rng::seed(803));
    let mut tr = OmniRlTrainer::new(
        am,
        OmniActorCriticConfig::for_model(&amcfg)
            .with_hidden_dim(24)
            .with_num_layers(1)
            .with_num_critics(2)
            .with_twohot(SymlogTwoHot::new(21, 10.0).unwrap()),
        OmniRlTrainConfig::default()
            .with_iterations(2)
            .with_batch_size(2)
            .with_imagination_horizon(1)
            .with_sample(sample_1)
            .with_seed(804),
        ds.as_ref(),
    )
    .unwrap();
    let mut wrong_env = create_env(
        "drive",
        EnvConfig { resolution: [32, 32], fps: 15.0, max_steps: 4, continuous: Some(true) },
    )
    .unwrap();
    assert!(matches!(
        tr.collect_env_episodes(wrong_env.as_mut(), 1, 3, true, None),
        Err(OmniError::Invalid(_))
    ));
    let mut hi_env = create_env(
        "arena",
        EnvConfig { resolution: [64, 64], fps: 15.0, max_steps: 6, continuous: Some(false) },
    )
    .unwrap();
    assert_eq!(tr.collect_env_episodes(hi_env.as_mut(), 1, 4, false, None).unwrap().episodes_collected, 1);
    let pcfg = OmniPlannerConfig::new(
        PlannerConfig {
            kind: PlannerKind::Cem,
            horizon: 1,
            num_samples: 3,
            num_elites: 1,
            iterations: 1,
            seed: 5,
            ..Default::default()
        },
        vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
    );
    assert_eq!(
        tr.collect_env_episodes(hi_env.as_mut(), 1, 3, true, Some(&pcfg)).unwrap().total_pool_episodes,
        4
    );
    assert!(tr.train_iterations(2).unwrap().final_critic_loss.is_finite());

    // 4. Frozen F16 world model on F16 GPU works for LegacyPool & GeoSpatial+Q, use_future_pyramid_features F/T.
    if let Some(dev) = gpu()
        && folo_core::backend::computes_f16(dev)
    {
        let fmcfg = OmniModelConfig::new(
            OmniScale::TinyTest,
            [32, 32],
            2,
            2,
            WorldActionConfig::Discrete { num_actions: 3 },
        )
        .with_class_names(vec!["player".into(), "star".into()]);
        let sp3 = ActionSpace::Discrete { names: vec!["a0".into(), "a1".into(), "a2".into()] };
        let fep = make_synthetic_episode(4, 3, 0.2);
        for (geo_q, use_fp) in [(false, false), (false, true), (true, false), (true, true)] {
            let mut rng = Rng::seed(9101);
            let mut m = FoloOmniModel::new(fmcfg.clone(), &mut rng).unwrap();
            perturb_zero_inits(&m, &mut rng);
            m.to_dtype(DType::F16).unwrap();
            let ac_c = if geo_q {
                OmniActorCriticConfig::sota_for_model(&fmcfg)
                    .with_hidden_dim(24)
                    .with_num_layers(1)
                    .with_num_critics(2)
                    .with_simnorm_groups(4)
                    .with_twohot(SymlogTwoHot::new(21, 10.0).unwrap())
            } else {
                OmniActorCriticConfig::for_model(&fmcfg)
                    .with_hidden_dim(24)
                    .with_num_layers(1)
                    .with_num_critics(2)
                    .with_twohot(SymlogTwoHot::new(21, 10.0).unwrap())
            };
            let rep = OmniRlTrainer::from_episodes(
                m,
                OmniActorCritic::new(ac_c, &mut Rng::seed(9102)).unwrap(),
                sp3.clone(),
                OmniRlTrainConfig::sota()
                    .with_iterations(2)
                    .with_batch_size(2)
                    .with_imagination_horizon(2)
                    .with_use_future_pyramid_features(use_fp)
                    .with_sample(sample_1)
                    .with_seed(9103)
                    .with_device(dev),
                vec![fep.clone()],
            )
            .unwrap()
            .train()
            .unwrap();
            assert!(
                rep.iterations_completed == 2
                    && rep.final_critic_loss.is_finite()
                    && rep.final_actor_loss.is_finite()
            );
        }
    }
}

#[test]
fn validation_guards_continuous_precision_and_provenance() {
    let mut rng = Rng::seed(401);
    let sample_1 = sample_1_det();
    // 1. Malformed ActionSpaces rejected cleanly without panicking across PolicyDist & ActorCritic.
    let cont_dist = OmniPolicyDist::Continuous {
        mean: Tensor::zeros([2, 2]),
        log_std: Tensor::zeros([2, 2]),
        log_std_min: -5.0,
        log_std_max: 2.0,
    };
    let disc_dist = OmniPolicyDist::Discrete { logits: Tensor::zeros([2, 3]), unimix: 0.01 };
    let bad_cont = [
        ActionSpace::Continuous { dim: 0, names: vec![], low: vec![], high: vec![] },
        ActionSpace::Continuous {
            dim: 2,
            names: vec!["x".into(), "y".into()],
            low: vec![-1.0],
            high: vec![1.0, 1.0],
        },
        ActionSpace::Continuous {
            dim: 2,
            names: vec!["x".into(), "y".into()],
            low: vec![2.0, -1.0],
            high: vec![1.0, 1.0],
        },
        ActionSpace::Continuous {
            dim: 2,
            names: vec!["x".into(), "y".into()],
            low: vec![1.0, -1.0],
            high: vec![1.0, 1.0],
        },
        ActionSpace::Continuous {
            dim: 2,
            names: vec!["x".into(), "y".into()],
            low: vec![f32::NAN, -1.0],
            high: vec![1.0, 1.0],
        },
    ];
    let bad_disc = [
        ActionSpace::Discrete { names: vec![] },
        ActionSpace::Discrete { names: vec!["a".into(), "  ".into()] },
    ];
    let (z22, ca, da) =
        (Tensor::zeros([2, 2]), vec![Action::Continuous(vec![0.0, 0.0]); 2], vec![Action::Discrete(0); 2]);
    for b in &bad_cont {
        assert!(matches!(cont_dist.log_prob_continuous_raw(&z22, b), Err(OmniError::Invalid(_))));
        assert!(matches!(cont_dist.log_prob_continuous(&z22, b), Err(OmniError::Invalid(_))));
        assert!(matches!(cont_dist.log_prob_actions(&ca, b), Err(OmniError::Invalid(_))));
        assert!(matches!(cont_dist.greedy_actions(b), Err(OmniError::Invalid(_))));
    }
    for b in &bad_disc {
        assert!(matches!(disc_dist.log_prob_actions(&da, b), Err(OmniError::Invalid(_))));
        assert!(matches!(disc_dist.greedy_actions(b), Err(OmniError::Invalid(_))));
    }
    let m_c = make_tiny_model(WorldActionConfig::Continuous { dim: 2 }, 1, 0, 402);
    let ac_c = OmniActorCritic::new(OmniActorCriticConfig::for_model(m_c.config()), &mut rng).unwrap();
    let mut e_c = OmniRolloutEngine::new(m_c, sample_1, 1).unwrap();
    e_c.reset_frames(&[make_test_image(32, 32, 0)], Some(1)).unwrap();
    for b in bad_cont.iter().chain(&bad_disc) {
        assert!(matches!(
            ac_c.select_action(e_c.omni_model(), e_c.state(), b, true, &mut rng),
            Err(OmniError::Invalid(_))
        ));
    }

    // 2. Continuous tanh-Jacobian softplus at large |u|=10 & interior precision near +-1 & symmetric [0,1] endpoints.
    let s1 = ActionSpace::Continuous { dim: 1, low: vec![-1.0], high: vec![1.0], names: vec!["x".into()] };
    let d3 = OmniPolicyDist::Continuous {
        mean: Tensor::zeros([3, 1]),
        log_std: Tensor::zeros([3, 1]),
        log_std_min: -5.0,
        log_std_max: 2.0,
    };
    let lp3 = d3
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

    let d1 = OmniPolicyDist::Continuous {
        mean: Tensor::zeros([1, 1]),
        log_std: Tensor::full([1, 1], -2.0),
        log_std_min: -5.0,
        log_std_max: 2.0,
    };
    let near_hi: f32 = 0.999_999_5;
    let exact_u = (0.5 * ((f64::from(near_hi) + 1.0) / (1.0 - f64::from(near_hi))).ln()) as f32;
    let v_t = d1
        .log_prob_continuous(&Tensor::from_slice(&[near_hi], [1, 1]).unwrap(), &s1)
        .unwrap()
        .to_vec::<f32>()
        .unwrap()[0];
    let v_r = d1
        .log_prob_continuous_raw(&Tensor::from_slice(&[exact_u], [1, 1]).unwrap(), &s1)
        .unwrap()
        .to_vec::<f32>()
        .unwrap()[0];
    let v_lo = d1
        .log_prob_continuous(&Tensor::from_slice(&[-1.0f32], [1, 1]).unwrap(), &s1)
        .unwrap()
        .to_vec::<f32>()
        .unwrap()[0];
    let v_hi = d1
        .log_prob_continuous(&Tensor::from_slice(&[1.0f32], [1, 1]).unwrap(), &s1)
        .unwrap()
        .to_vec::<f32>()
        .unwrap()[0];
    assert!((v_t - v_r).abs() < 1e-3 && v_lo.is_finite() && (v_lo - v_hi).abs() < 1e-3 && v_hi < v_t);
    let unit_s = ActionSpace::Continuous { dim: 1, low: vec![0.0], high: vec![1.0], names: vec!["t".into()] };
    let d1_std = OmniPolicyDist::Continuous {
        mean: Tensor::zeros([1, 1]),
        log_std: Tensor::zeros([1, 1]),
        log_std_min: -5.0,
        log_std_max: 2.0,
    };
    let v0 = d1_std
        .log_prob_continuous(&Tensor::from_slice(&[0.0f32], [1, 1]).unwrap(), &unit_s)
        .unwrap()
        .to_vec::<f32>()
        .unwrap()[0];
    let v1 = d1_std
        .log_prob_continuous(&Tensor::from_slice(&[1.0f32], [1, 1]).unwrap(), &unit_s)
        .unwrap()
        .to_vec::<f32>()
        .unwrap()[0];
    assert!((v0 - v1).abs() < 1e-4);
    for oob in [1.0001f32, -1.0001, f32::NAN] {
        assert!(d1.log_prob_continuous(&Tensor::from_slice(&[oob], [1, 1]).unwrap(), &s1).is_err());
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
        OmniActorCriticConfig {
            feature_dim: 8,
            action: WorldActionConfig::Discrete { num_actions: 3 },
            hidden_dim: 16,
            num_layers: 1,
            num_critics: 1,
            twohot: SymlogTwoHot::new(15, 8.0).unwrap(),
            use_q_critic: true,
            ..Default::default()
        },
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
        ReturnNormalizer { ema_lo: -3.0e38, ema_hi: 3.0e38, initialized: true, ..Default::default() }
            .validate()
            .is_err()
    );
    let mut rn = ReturnNormalizer::new(0.1, 1.0).unwrap();
    rn.update(&[-10.0, 10.0]).unwrap();
    let rn_prev = rn.clone();
    assert!(rn.update(&[-3.0e38, 3.0e38]).is_err() && rn == rn_prev);

    let dir = TestDir::new("omni-rl-nan-io");
    let sp3 = ActionSpace::Discrete { names: vec!["a0".into(), "a1".into(), "a2".into()] };
    for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let m = OmniActorCritic::new(
            OmniActorCriticConfig {
                feature_dim: 16,
                action: WorldActionConfig::Discrete { num_actions: 3 },
                hidden_dim: 16,
                num_layers: 1,
                num_critics: 2,
                ..Default::default()
            },
            &mut Rng::seed(1001),
        )
        .unwrap();
        {
            let _ng = no_grad();
            let p = &m.actor.named_tensors()[0].tensor;
            let mut v = p.to_vec::<f32>().unwrap();
            v[0] = bad_val;
            p.copy_from(&Tensor::from_vec(v, p.dims()).unwrap()).unwrap();
        }
        assert!(matches!(
            load_omni_actor_critic_from_bytes(
                write_omni_actor_critic_to_bytes(&m, &sp3, None).unwrap(),
                Device::Cpu
            ),
            Err(OmniError::Invalid(_))
        ));
        let p = dir.path().join("bad.folo");
        save_omni_actor_critic(&p, &m, &sp3, None).unwrap();
        assert!(matches!(load_omni_actor_critic(&p, Device::Cpu), Err(OmniError::Invalid(_))));
    }

    let mc1 = make_tiny_model(WorldActionConfig::Continuous { dim: 1 }, 2, 0, 8401);
    let ac1 = OmniActorCritic::new(
        OmniActorCriticConfig::for_model(mc1.config()).with_hidden_dim(16).with_num_layers(1),
        &mut Rng::seed(8402),
    )
    .unwrap();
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
        OmniRlTrainer::from_episodes(
            mc1,
            ac1,
            s1,
            OmniRlTrainConfig {
                iterations: 1,
                batch_size: 2,
                imagination_horizon: 2,
                bc_weight: 0.5,
                ..Default::default()
            },
            vec![oob_ep]
        )
        .is_err()
    );

    let ds_dir = TestDir::new("omni-rl-r2-swap");
    let ds = make_arena_world_ds(&ds_dir, 2, 5, false, 8201);
    let ActionSpace::Discrete { mut names } = ds.action_space().clone() else { unreachable!() };
    names.swap(0, 1);
    let m9 = make_tiny_model(WorldActionConfig::Discrete { num_actions: 9 }, 2, 4, 8202);
    let ac9 = OmniActorCritic::new(
        OmniActorCriticConfig::for_model(m9.config()).with_hidden_dim(16).with_num_layers(1),
        &mut Rng::seed(8203),
    )
    .unwrap();
    assert!(
        OmniRlTrainer::with_actor_critic(
            m9,
            ac9,
            ActionSpace::Discrete { names },
            OmniRlTrainConfig { iterations: 1, batch_size: 2, imagination_horizon: 2, ..Default::default() },
            ds.as_ref()
        )
        .is_err()
    );

    // 4. prev_n3 invalidation on model swap & in-place context mutation + future channel validation.
    let (ma, mb) = (
        make_tiny_model(WorldActionConfig::Discrete { num_actions: 3 }, 2, 8, 601),
        make_tiny_model(WorldActionConfig::Discrete { num_actions: 3 }, 2, 8, 602),
    );
    let frames = vec![make_test_image(32, 32, 1), make_test_image(32, 32, 7)];
    let mut ea = OmniRolloutEngine::new(ma.clone_weights().unwrap(), sample_1, 1).unwrap();
    ea.reset_frames(&frames, Some(1)).unwrap();
    let sa = ea.fork_state();
    assert_close(
        extract_rl_features_from_state(&mb, &sa).unwrap().as_tensor(),
        extract_rl_features_from_ctx(
            &mb.extract_perception_context(&sa.context).unwrap(),
            sa.memory.as_ref(),
        )
        .unwrap()
        .as_tensor(),
        1e-5,
        1e-5,
        "cross-model",
    );
    {
        let _ng = no_grad();
        sa.context.copy_from(&Tensor::randn(sa.context.dims(), 0.0, 0.5, &mut Rng::seed(603))).unwrap();
    }
    assert_close(
        extract_rl_features_from_state(ea.omni_model(), &sa).unwrap().as_tensor(),
        extract_rl_features_from_ctx(
            &ea.omni_model().extract_perception_context(&sa.context).unwrap(),
            sa.memory.as_ref(),
        )
        .unwrap()
        .as_tensor(),
        1e-5,
        1e-5,
        "mut ctx",
    );
    let mut ba = BatchedOmniRolloutEngine::new(ma, sample_1, 2, 1).unwrap();
    ba.reset_broadcast(&frames, &[], Some(1)).unwrap();
    let bsa = ba.fork_state();
    {
        let _ng = no_grad();
        bsa.context.copy_from(&Tensor::randn(bsa.context.dims(), 0.0, 0.5, &mut Rng::seed(604))).unwrap();
    }
    assert_close(
        extract_rl_features_from_batched_state(ba.omni_model(), &bsa, Some(2)).unwrap().as_tensor(),
        extract_rl_features_from_ctx(
            &ba.omni_model().extract_perception_context(&bsa.context).unwrap(),
            bsa.memory.as_ref(),
        )
        .unwrap()
        .as_tensor(),
        1e-5,
        1e-5,
        "bat mut",
    );
    let pctx = mb.extract_perception_context(&sa.context).unwrap();
    let bad_fp = FuturePyramid {
        f3: pctx.n3.clone(),
        f4: pctx.n4.clone(),
        f5: Tensor::zeros([1, mb.config().scale.spec().neck[2] + 4, 1, 1]),
    };
    assert!(matches!(extract_rl_features_from_future(&mb, &bad_fp, None, None), Err(OmniError::Invalid(_))));
    assert!(matches!(
        extract_rl_features_from_future(
            &mb,
            &FuturePyramid { f3: pctx.n3, f4: pctx.n4, f5: pctx.n5 },
            None,
            Some(&Tensor::zeros([1, 12, 4, 4]))
        ),
        Err(OmniError::Invalid(_))
    ));
}
