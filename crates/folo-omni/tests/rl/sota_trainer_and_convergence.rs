//! End-to-end tests for SOTA `OmniRlTrainer` (`GeoSpatial` + `SimNorm` + `Q-critic` + Exact
//! Expected-Q + PPO + Epistemic Curiosity + Prioritized Replay + MPC Expert Distillation +
//! `FuturePyramid` imagination) and spatial navigation convergence proof.

use folo_api::OmniPlanObjective;
use folo_core::rng::Rng;
use folo_core::{Device, Tensor, no_grad};
use folo_data::world::{
    Action, ActionSpace, DoneFlag, EnvConfig, WorldDataset, WorldSynthConfig, create_env, open_world,
    write_world_synth,
};
use folo_nn::Module;
use folo_nn::optim::{AdamW, GradAccumulator, Optimizer, StandardGroups};
use folo_test_support::TestDir;
use folo_vision::nms::NmsConfig;
use folo_world::{PlannerConfig, PlannerKind, SymlogTwoHot, WorldActionConfig};

use folo_omni::rl::{OmniRlFeatureMode, expected_q_actor_loss, extract_rl_features_from_ctx_mode};
use folo_omni::{
    FoloOmniModel, OmniActorCritic, OmniActorCriticConfig, OmniModelConfig, OmniPlannerConfig, OmniRlEpisode,
    OmniRlTrainConfig, OmniRlTrainer, OmniRolloutEngine, OmniScale,
};

use super::{
    gpu, make_arena_world_ds, perturb_zero_inits, sample_1_det, synthetic_ctx, tiny_arena_model_cfg,
    wire_reward_favors_action_2,
};

#[test]
fn sota_trainer_discrete_continuous_curiosity_per_and_mpc_distillation() {
    let sample_1 = sample_1_det();
    // 1. SOTA discrete trainer (GeoSpatial + SimNorm + Q-Critic + PPO + Curiosity + PER + FuturePyramid) on CPU & GPU AMP.
    let dir = TestDir::new("omni-rl-sota-arena");
    let ds = make_arena_world_ds(&dir, 4, 10, false, 901);
    let mut devs = vec![(Device::Cpu, false)];
    if let Some(d) = gpu() {
        devs.push((d, true));
    }
    for (dev, amp) in devs {
        let mcfg = tiny_arena_model_cfg(2, 0);
        let mut rng = Rng::seed(902);
        let model = FoloOmniModel::new(mcfg.clone(), &mut rng).unwrap();
        perturb_zero_inits(&model, &mut rng);
        let ac_cfg = OmniActorCriticConfig::sota_for_model(&mcfg)
            .with_hidden_dim(32)
            .with_num_layers(2)
            .with_num_critics(2)
            .with_twohot(SymlogTwoHot::new(31, 10.0).unwrap());
        let train_cfg = OmniRlTrainConfig::sota()
            .with_iterations(4)
            .with_batch_size(4)
            .with_imagination_horizon(3)
            .with_lrs(2e-3, 2e-3)
            .with_offline_critic_weight(0.5)
            .with_bc_weight(0.1)
            .with_objectives(vec![
                OmniPlanObjective::Approach {
                    actor_class: "player".into(),
                    target_class: "star".into(),
                    weight: 2.0,
                },
                OmniPlanObjective::NeuralReward { weight: 1.0 },
            ])
            .with_sample(sample_1)
            .with_nms(NmsConfig { conf: 0.05, ..NmsConfig::default() })
            .with_amp(amp)
            .with_seed(903)
            .with_device(dev);
        let mut tr = OmniRlTrainer::new(model, ac_cfg, train_cfg, ds.as_ref()).unwrap();
        let rep = tr.train().unwrap();
        assert!(
            rep.iterations_completed == 4
                && rep.actor_steps >= 8
                && rep.critic_steps >= 8
                && rep.final_critic_loss.is_finite()
                && rep.final_actor_loss.is_finite()
        );
        if dev.is_cpu() {
            let mut env = create_env(
                "arena",
                EnvConfig { resolution: [32, 32], fps: 15.0, max_steps: 6, continuous: Some(false) },
            )
            .unwrap();
            assert_eq!(
                tr.collect_env_episodes(env.as_mut(), 1, 4, false, None).unwrap().episodes_collected,
                1
            );
            let pcfg = OmniPlannerConfig::new(
                PlannerConfig {
                    kind: PlannerKind::Cem,
                    horizon: 2,
                    num_samples: 4,
                    num_elites: 2,
                    iterations: 1,
                    seed: 7,
                    ..Default::default()
                },
                vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
            );
            assert_eq!(
                tr.collect_env_episodes(env.as_mut(), 1, 4, true, Some(&pcfg)).unwrap().episodes_collected,
                1
            );
            let (wm, ac) = tr.into_parts();
            let mut eng = OmniRolloutEngine::new(wm, sample_1, 1).unwrap();
            let r = env.reset(55);
            eng.reset_frames(&[r.frame.clone(), r.frame], Some(1)).unwrap();
            assert!(
                matches!(ac.select_action(eng.omni_model(), eng.state(), &env.action_space(), true, &mut Rng::seed(2)).unwrap(), Action::Discrete(i) if i < 9)
            );
        }
    }

    // 2. SOTA continuous trainer (GeoSpatial + SimNorm + PPO + FuturePyramid).
    let cdir = TestDir::new("omni-rl-sota-cont");
    write_world_synth(
        &WorldSynthConfig {
            environment: "drive".into(),
            episodes: 2,
            val_fraction: 0.0,
            resolution: [32, 32],
            max_steps: 6,
            seed: 951,
            include_boxes: false,
            ..Default::default()
        },
        cdir.path(),
    )
    .unwrap();
    let loaded = open_world(cdir.path()).unwrap();
    let cmcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        2,
        2,
        WorldActionConfig::from_action_space(loaded.train.action_space()).unwrap(),
    );
    let cm = FoloOmniModel::new(cmcfg.clone(), &mut Rng::seed(952)).unwrap();
    perturb_zero_inits(&cm, &mut Rng::seed(953));
    let cac = OmniActorCriticConfig::sota_for_model(&cmcfg)
        .with_hidden_dim(32)
        .with_num_layers(2)
        .with_num_critics(2)
        .with_twohot(SymlogTwoHot::new(21, 10.0).unwrap());
    assert!(
        !cac.use_q_critic && cac.feature_mode == OmniRlFeatureMode::GeoSpatial && cac.simnorm_groups == 8
    );
    let crep = OmniRlTrainer::new(
        cm,
        cac,
        OmniRlTrainConfig::sota()
            .with_iterations(3)
            .with_batch_size(2)
            .with_imagination_horizon(2)
            .with_sample(sample_1)
            .with_seed(954),
        &loaded.train,
    )
    .unwrap()
    .train()
    .unwrap();
    assert!(
        crep.iterations_completed == 3
            && crep.actor_steps >= 6
            && crep.critic_steps >= 6
            && crep.final_actor_loss.is_finite()
    );

    // 3. Epistemic curiosity + PER focus high-surprise states.
    let mcfg3 = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        2,
        1,
        WorldActionConfig::Discrete { num_actions: 3 },
    )
    .with_class_names(vec!["a".into(), "b".into()]);
    let m3 = FoloOmniModel::new(mcfg3.clone(), &mut Rng::seed(1101)).unwrap();
    {
        let _ng = no_grad();
        for (n, p) in m3.named_parameters() {
            if n.contains("reward_done_head.reward_out.") {
                p.copy_from(&Tensor::zeros(p.dims())).unwrap();
            }
        }
    }
    let ep_a = OmniRlEpisode {
        num_frames: 4,
        frame_shape: [3, 32, 32],
        frames: vec![0.0; 4 * 3 * 32 * 32],
        actions_discrete: vec![0, 1, 2],
        actions_continuous: Vec::new(),
        rewards: None,
        dones: vec![DoneFlag::Running; 3],
    };
    let ep_b =
        OmniRlEpisode { frames: vec![0.8; 4 * 3 * 32 * 32], actions_discrete: vec![2, 1, 0], ..ep_a.clone() };
    let sp3 = ActionSpace::Discrete { names: vec!["a0".into(), "a1".into(), "a2".into()] };
    let ac3 = OmniActorCritic::new(
        OmniActorCriticConfig::for_model_geospatial(&mcfg3)
            .with_hidden_dim(24)
            .with_num_layers(1)
            .with_num_critics(2)
            .with_simnorm_groups(4)
            .with_q_critic(true)
            .with_twohot(SymlogTwoHot::new(21, 10.0).unwrap()),
        &mut Rng::seed(1102),
    )
    .unwrap();
    {
        let _ng = no_grad();
        for nt in ac3.active_critics_module().named_tensors() {
            if nt.name == "0.out.bias" || nt.name == "1.out.bias" {
                let mut b = vec![0.0f32; nt.tensor.numel()];
                for ch in b.chunks_mut(21) {
                    if nt.name.starts_with('0') {
                        *ch.last_mut().unwrap() = 4.0;
                    } else {
                        ch[0] = 4.0;
                    }
                }
                nt.tensor.copy_from(&Tensor::from_vec(b, nt.tensor.dims()).unwrap()).unwrap();
            }
        }
    }
    let bcfg = OmniRlTrainConfig::default()
        .with_iterations(2)
        .with_batch_size(4)
        .with_imagination_horizon(1)
        .with_td_lambda(0.0, 0.0)
        .with_offline_critic_weight(0.0)
        .with_prioritized_replay_alpha(0.6)
        .with_sample(sample_1)
        .with_seed(1103);
    assert!(
        OmniRlTrainer::from_episodes(
            m3.clone_weights().unwrap(),
            ac3.clone_weights().unwrap(),
            sp3.clone(),
            bcfg.clone().with_curiosity_beta(0.0),
            vec![ep_a.clone(), ep_b.clone()]
        )
        .unwrap()
        .train()
        .unwrap()
        .mean_imagined_returns[0]
            .abs()
            < 1e-4
    );
    let mut tr_cur =
        OmniRlTrainer::from_episodes(m3, ac3, sp3, bcfg.with_curiosity_beta(0.2), vec![ep_a, ep_b]).unwrap();
    assert_eq!(tr_cur.episode_priorities(), vec![1.0, 1.0]);
    assert!(
        tr_cur.train().unwrap().mean_imagined_returns[0] > 0.1
            && tr_cur.episode_priorities().iter().any(|&p| (p - 1.0).abs() > 1e-3)
    );

    // 4. MPC expert distillation steers GeoSpatial Q-actor decisively to Action 2 (> 75%).
    let mcfg4 = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        2,
        1,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_class_names(vec!["a".into(), "b".into()]);
    let m4 = FoloOmniModel::new(mcfg4.clone(), &mut Rng::seed(1201)).unwrap();
    wire_reward_favors_action_2(&m4);
    let ep4 = OmniRlEpisode {
        num_frames: 4,
        frame_shape: [3, 32, 32],
        frames: vec![0.2; 4 * 3 * 32 * 32],
        actions_discrete: vec![0, 1, 3],
        actions_continuous: Vec::new(),
        rewards: None,
        dones: vec![DoneFlag::Running; 3],
    };
    let sp4 = ActionSpace::Discrete { names: vec!["a0".into(), "a1".into(), "a2".into(), "a3".into()] };
    let ac4 = OmniActorCritic::new(
        OmniActorCriticConfig::sota_for_model(&mcfg4)
            .with_hidden_dim(32)
            .with_num_layers(1)
            .with_num_critics(2)
            .with_twohot(SymlogTwoHot::new(21, 10.0).unwrap()),
        &mut Rng::seed(1202),
    )
    .unwrap();
    let pcfg4 = OmniPlannerConfig::new(
        PlannerConfig::exhaustive(1).with_seed(5),
        vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
    );
    let mut tr4 = OmniRlTrainer::from_episodes(
        m4,
        ac4,
        sp4.clone(),
        OmniRlTrainConfig::sota()
            .with_iterations(8)
            .with_batch_size(4)
            .with_imagination_horizon(1)
            .with_lrs(3e-2, 3e-2)
            .with_offline_critic_weight(0.0)
            .with_mpc_distill(2.0, 1, pcfg4)
            .with_mpc_distill_batch_size(2)
            .with_sample(sample_1)
            .with_seed(1203),
        vec![ep4],
    )
    .unwrap();
    assert!(tr4.train().unwrap().final_actor_loss.is_finite());
    let (wm4, tac4) = tr4.into_parts();
    let dist4 = tac4
        .forward_actor(
            tac4.extract_features_from_ctx(
                &wm4.extract_perception_context(&Tensor::full([1, 3, 32, 32], 0.2)).unwrap(),
                None,
            )
            .unwrap()
            .as_tensor(),
        )
        .unwrap();
    assert!(
        dist4.discrete_probs().unwrap().to_vec::<f32>().unwrap()[2] > 0.75
            && dist4.greedy_actions(&sp4).unwrap()[0] == Action::Discrete(2)
    );
}

#[test]
fn spatial_navigation_convergence_geospatial_q_ppo_beats_legacy_reinforce() {
    let coords = [(1usize, 1usize), (1, 6), (6, 1), (6, 6), (3, 2), (5, 4), (2, 5), (4, 3)];
    let mut pairs = Vec::new();
    for &p in &coords {
        for &t in &coords {
            if p == t {
                continue;
            }
            let (dx, dy) = (t.0 as isize - p.0 as isize, t.1 as isize - p.1 as isize);
            let opt = if dx.abs() >= dy.abs() {
                u32::from(dx >= 0)
            } else if dy < 0 {
                2
            } else {
                3
            };
            pairs.push((p, t, opt));
        }
    }
    let n = pairs.len();
    let mut s3_buf = vec![0.0f32; n * 2 * 64];
    for (i, &((px, py), (tx, ty), _)) in pairs.iter().enumerate() {
        s3_buf[i * 128 + py * 8 + px] = 1.0;
        s3_buf[i * 128 + 64 + ty * 8 + tx] = 1.0;
    }
    let pctx = synthetic_ctx(
        Tensor::zeros([n, 2, 8, 8]),
        Tensor::from_vec(s3_buf, [n, 2, 8, 8]).unwrap(),
        Tensor::zeros([n, 2, 8, 8]),
        Tensor::zeros([n, 2, 2, 2]),
    );
    let f_leg = extract_rl_features_from_ctx_mode(&pctx, None, OmniRlFeatureMode::LegacyPool).unwrap();
    let f_geo = extract_rl_features_from_ctx_mode(&pctx, None, OmniRlFeatureMode::GeoSpatial).unwrap();
    let opt_actions: Vec<u32> = pairs.iter().map(|p| p.2).collect();
    let space = ActionSpace::Discrete { names: vec!["l".into(), "r".into(), "u".into(), "d".into()] };

    let train_and_eval = |feats: &Tensor, is_sota: bool| -> (f32, f32) {
        let mut rng = Rng::seed(4201);
        let cfg = OmniActorCriticConfig {
            feature_dim: feats.dims()[1],
            action: WorldActionConfig::Discrete { num_actions: 4 },
            hidden_dim: 32,
            num_layers: 2,
            num_critics: 2,
            twohot: SymlogTwoHot::new(21, 5.0).unwrap(),
            feature_mode: if is_sota { OmniRlFeatureMode::GeoSpatial } else { OmniRlFeatureMode::LegacyPool },
            simnorm_groups: if is_sota { 8 } else { 0 },
            use_q_critic: is_sota,
            ..Default::default()
        };
        let ac = OmniActorCritic::new(cfg, &mut rng).unwrap();
        let mut ao = AdamW::new(StandardGroups::from_module(&ac.actor).into_groups(5e-3, 0.9, 0.0)).unwrap();
        let mut co =
            AdamW::new(StandardGroups::from_module(ac.active_critics_module()).into_groups(5e-3, 0.9, 0.0))
                .unwrap();
        let (mut aa, mut ca) =
            (GradAccumulator::new(&ac.actor.parameters()), GradAccumulator::new(&ac.critic_parameters()));
        for _ in 0..150 {
            let sampled = {
                let _ng = no_grad();
                ac.forward_actor(feats).unwrap().sample_actions(&space, &mut rng).unwrap()
            };
            let (ids, rews): (Vec<u32>, Vec<f32>) = sampled
                .iter()
                .enumerate()
                .map(|(i, a)| {
                    let Action::Discrete(id) = *a else { unreachable!() };
                    (id, if id == opt_actions[i] { 1.0 } else { -1.0 })
                })
                .unzip();
            let (act_t, rew_t) =
                (Tensor::from_vec(ids, [n, 1]).unwrap(), Tensor::from_vec(rews, [n]).unwrap());
            if !is_sota {
                let v_b = {
                    let _ng = no_grad();
                    ac.predict_value(feats).unwrap().detach()
                };
                let ls = ac.forward_critic_logits(feats).unwrap();
                let cl = ac
                    .twohot_loss_from_logits(&ls[0], &rew_t, None)
                    .unwrap()
                    .add(&ac.twohot_loss_from_logits(&ls[1], &rew_t, None).unwrap())
                    .unwrap()
                    .mul_scalar(0.5)
                    .unwrap();
                ca.add(&cl.backward().unwrap()).unwrap();
                co.step(&ca).unwrap();
                ca.zero();
                let dist = ac.forward_actor(feats).unwrap();
                let al = rew_t
                    .sub(&v_b)
                    .unwrap()
                    .detach()
                    .mul(&dist.log_prob_discrete(&act_t).unwrap())
                    .unwrap()
                    .mean_all()
                    .unwrap()
                    .neg()
                    .unwrap()
                    .sub(&dist.entropy().unwrap().mean_all().unwrap().mul_scalar(1e-2).unwrap())
                    .unwrap();
                aa.add(&al.backward().unwrap()).unwrap();
                ao.step(&aa).unwrap();
                aa.zero();
            } else {
                for _ in 0..3 {
                    let ql = ac.forward_q_critic_logits(feats).unwrap();
                    let cl = ac
                        .twohot_loss_from_logits(
                            &ac.gather_action_q_logits(&ql[0], &act_t).unwrap(),
                            &rew_t,
                            None,
                        )
                        .unwrap()
                        .add(
                            &ac.twohot_loss_from_logits(
                                &ac.gather_action_q_logits(&ql[1], &act_t).unwrap(),
                                &rew_t,
                                None,
                            )
                            .unwrap(),
                        )
                        .unwrap()
                        .mul_scalar(0.5)
                        .unwrap();
                    ca.add(&cl.backward().unwrap()).unwrap();
                    co.step(&ca).unwrap();
                    ca.zero();
                }
                let (qd, po) = {
                    let _ng = no_grad();
                    (
                        ac.predict_q_values(feats).unwrap().detach(),
                        ac.forward_actor(feats).unwrap().discrete_probs().unwrap().detach(),
                    )
                };
                for _ in 0..3 {
                    let al = expected_q_actor_loss(
                        &ac.forward_actor(feats).unwrap(),
                        &qd,
                        Some(&po),
                        1.0,
                        0.15,
                        0.2,
                        true,
                        None,
                    )
                    .unwrap()
                    .0;
                    aa.add(&al.backward().unwrap()).unwrap();
                    ao.step(&aa).unwrap();
                    aa.zero();
                }
            }
        }
        let _ng = no_grad();
        let greedy = ac.forward_actor(feats).unwrap().greedy_actions(&space).unwrap();
        let correct =
            greedy.iter().enumerate().filter(|&(i, a)| *a == Action::Discrete(opt_actions[i])).count();
        (correct as f32 / n as f32, (2.0 * correct as f32 - n as f32) / n as f32)
    };

    let (leg_acc, leg_ret) = train_and_eval(f_leg.as_tensor(), false);
    let (geo_acc, geo_ret) = train_and_eval(f_geo.as_tensor(), true);
    assert!(leg_acc <= 0.40 && geo_acc >= 0.95 && geo_ret >= 0.90 && geo_ret > leg_ret + 1.2);
}
