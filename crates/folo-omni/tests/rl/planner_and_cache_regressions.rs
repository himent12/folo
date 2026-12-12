//! Regression tests for chunked `BeamSearch`, survival-weighted policy priors,
//! `FuturePyramid` without `object_prior`, terminal curiosity gating, Q-critic root PER,
//! and `GeoSpatial` negative `s3` clamping / GPU cache reclaim.

use folo_api::OmniPlanObjective;
use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad};
use folo_data::world::{Action, ActionSpace};
use folo_nn::Module;
use folo_world::{BatchedNoiseMode, PlannerConfig, PlannerKind, SymlogTwoHot, WorldActionConfig};

use folo_omni::rl::{OmniRlFeatureMode, extract_rl_features_from_ctx_mode};
use folo_omni::{
    BatchedOmniRolloutEngine, FoloOmniModel, OmniActorCritic, OmniActorCriticConfig, OmniModelConfig,
    OmniPlanner, OmniPlannerConfig, OmniRlTrainConfig, OmniRlTrainer, OmniScale,
};

use super::{
    assert_close, gpu, make_synthetic_episode, make_test_image, make_tiny_model, perturb_zero_inits,
    sample_1_det, synthetic_ctx,
};

#[test]
fn beam_chunked_survival_curiosity_gating_q_per_and_geospatial_cache() {
    let sample_1 = sample_1_det();
    let frames = vec![make_test_image(32, 32, 0), make_test_image(32, 32, 1)];
    // 1. Chunked BeamSearch with beam_width (5) > batch_size (2) matches in-place (batch_size=15).
    let csp = ActionSpace::Continuous {
        dim: 2,
        low: vec![-1.0, -1.0],
        high: vec![1.0, 1.0],
        names: vec!["x".into(), "y".into()],
    };
    let cm = make_tiny_model(WorldActionConfig::Continuous { dim: 2 }, 2, 4, 8101);
    let cac = OmniActorCritic::new(
        OmniActorCriticConfig::for_model(cm.config()).with_hidden_dim(16).with_num_layers(1),
        &mut Rng::seed(8102),
    )
    .unwrap();
    cac.eval();
    let bcfg = OmniPlannerConfig::new(
        PlannerConfig {
            kind: PlannerKind::BeamSearch,
            horizon: 3,
            beam_width: 5,
            continuous_branch_factor: 3,
            init_std: 0.4,
            discount: 0.95,
            survival_weighting: true,
            noise_mode: BatchedNoiseMode::Shared,
            seed: 8103,
            ..Default::default()
        },
        vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
    )
    .with_policy_prior_weight(0.2)
    .with_value_weight(1.0);
    let rf = OmniPlanner::from_engine(
        BatchedOmniRolloutEngine::new(cm.clone_weights().unwrap(), sample_1, 15, 8104).unwrap(),
        csp.clone(),
        bcfg.clone(),
    )
    .unwrap()
    .with_actor_critic(cac.clone_weights().unwrap())
    .unwrap()
    .plan_from_context_frames(&frames)
    .unwrap();
    let rs =
        OmniPlanner::from_engine(BatchedOmniRolloutEngine::new(cm, sample_1, 2, 8104).unwrap(), csp, bcfg)
            .unwrap()
            .with_actor_critic(cac)
            .unwrap()
            .plan_from_context_frames(&frames)
            .unwrap();
    assert!(
        rf.action_sequence == rs.action_sequence && (rf.expected_return - rs.expected_return).abs() < 1e-4
    );

    // 2. Survival weighting prevents dead branches from accumulating step-1 continuous log-density.
    let dmcfg =
        OmniModelConfig::new(OmniScale::TinyTest, [32, 32], 2, 1, WorldActionConfig::Continuous { dim: 1 });
    let dm = FoloOmniModel::new(dmcfg.clone(), &mut Rng::seed(1105)).unwrap();
    {
        let _ng = no_grad();
        let p: std::collections::HashMap<_, _> = dm.named_parameters().into_iter().collect();
        for z in [
            "dynamics.reward_done_head.reward_out.weight",
            "dynamics.reward_done_head.reward_out.bias",
            "dynamics.cond_embed.time_fc2.weight",
            "dynamics.cond_embed.time_fc2.bias",
            "dynamics.cond_embed.tau_fc2.weight",
            "dynamics.cond_embed.tau_fc2.bias",
            "dynamics.cond_embed.action.fc1.bias",
            "dynamics.cond_embed.action.fc2.bias",
            "dynamics.cond_embed.out_fc1.bias",
            "dynamics.cond_embed.out_fc2.bias",
            "dynamics.reward_done_head.fc1.bias",
        ] {
            if let Some(t) = p.get(z) {
                t.copy_from(&Tensor::zeros(t.dims())).unwrap();
            }
        }
        let mut w = vec![0.0f32; p["dynamics.cond_embed.action.fc1.weight"].numel()];
        w[0] = 20.0;
        p["dynamics.cond_embed.action.fc1.weight"]
            .copy_from(&Tensor::from_vec(w, p["dynamics.cond_embed.action.fc1.weight"].dims()).unwrap())
            .unwrap();
        for k in [
            "dynamics.cond_embed.action.fc2.weight",
            "dynamics.cond_embed.out_fc1.weight",
            "dynamics.cond_embed.out_fc2.weight",
        ] {
            let mut v = vec![0.0f32; p[k].numel()];
            v[0] = 1.0;
            p[k].copy_from(&Tensor::from_vec(v, p[k].dims()).unwrap()).unwrap();
        }
        let fc1 = &p["dynamics.reward_done_head.fc1.weight"];
        let mut fw = vec![0.0f32; fc1.numel()];
        fw[2 * dmcfg.scale.spec().dynamics[3] + 2 * dmcfg.scale.spec().dynamics[0]] = 1.0;
        fc1.copy_from(&Tensor::from_vec(fw, fc1.dims()).unwrap()).unwrap();
        let dw = &p["dynamics.reward_done_head.done_out.weight"];
        let [r, c] = [dw.dims()[0], dw.dims()[1]];
        let mut dv = vec![0.0f32; r * c];
        dv[0] = -40.0;
        dv[c] = 40.0;
        dw.copy_from(&Tensor::from_vec(dv, [r, c]).unwrap()).unwrap();
        p["dynamics.reward_done_head.done_out.bias"]
            .copy_from(&Tensor::from_vec(vec![10.0f32, -10.0], [2]).unwrap())
            .unwrap();
    }
    dm.eval();
    let s1 = ActionSpace::Continuous { dim: 1, low: vec![-1.0], high: vec![1.0], names: vec!["x".into()] };
    let nac = OmniActorCritic::new(
        OmniActorCriticConfig::for_model(&dmcfg).with_hidden_dim(16).with_num_layers(1),
        &mut Rng::seed(1106),
    )
    .unwrap();
    {
        let _ng = no_grad();
        for nt in nac.actor.named_tensors() {
            if nt.name == "mean_out.weight" || nt.name == "log_std_out.weight" {
                nt.tensor.copy_from(&Tensor::zeros(nt.tensor.dims())).unwrap();
            } else if nt.name == "mean_out.bias" {
                nt.tensor.copy_from(&Tensor::from_vec(vec![0.05f32], [1]).unwrap()).unwrap();
            } else if nt.name == "log_std_out.bias" {
                nt.tensor.copy_from(&Tensor::from_vec(vec![-2.0f32], [1]).unwrap()).unwrap();
            }
        }
    }
    nac.eval();
    let mk_surv = |sw: bool| {
        OmniPlannerConfig::new(
            PlannerConfig {
                kind: PlannerKind::BeamSearch,
                horizon: 2,
                beam_width: 4,
                continuous_branch_factor: 6,
                init_std: 0.25,
                terminal_penalty: 0.0,
                survival_weighting: sw,
                noise_mode: BatchedNoiseMode::Shared,
                seed: 9,
                ..Default::default()
            },
            vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
        )
        .with_policy_prior_weight(1.0)
        .with_value_weight(0.0)
    };
    let img0 = [make_test_image(32, 32, 0)];
    let Action::Continuous(au) =
        OmniPlanner::new(dm.clone_weights().unwrap(), sample_1, s1.clone(), mk_surv(false))
            .unwrap()
            .with_actor_critic(nac.clone_weights().unwrap())
            .unwrap()
            .plan_from_context_frames(&img0)
            .unwrap()
            .best_action
    else {
        unreachable!()
    };
    let Action::Continuous(as_) = OmniPlanner::new(dm, sample_1, s1, mk_surv(true))
        .unwrap()
        .with_actor_critic(nac)
        .unwrap()
        .plan_from_context_frames(&img0)
        .unwrap()
        .best_action
    else {
        unreachable!()
    };
    assert!(au[0] > 0.0 && as_[0] < 0.0);

    // 3. FuturePyramid h=1 without object_prior + terminal curiosity gating + Q-critic root PER.
    let np_cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        2,
        2,
        WorldActionConfig::Discrete { num_actions: 3 },
    )
    .with_object_prior(false);
    let np_m = FoloOmniModel::new(np_cfg.clone(), &mut Rng::seed(9301)).unwrap();
    perturb_zero_inits(&np_m, &mut Rng::seed(9302));
    let np_ac = OmniActorCritic::new(
        OmniActorCriticConfig::sota_for_model(&np_cfg)
            .with_hidden_dim(24)
            .with_num_layers(1)
            .with_num_critics(2)
            .with_simnorm_groups(4)
            .with_twohot(SymlogTwoHot::new(21, 10.0).unwrap()),
        &mut Rng::seed(9303),
    )
    .unwrap();
    assert!(
        OmniRlTrainer::from_episodes(
            np_m,
            np_ac,
            ActionSpace::Discrete { names: vec!["a0".into(), "a1".into(), "a2".into()] },
            OmniRlTrainConfig::sota()
                .with_iterations(2)
                .with_batch_size(2)
                .with_imagination_horizon(2)
                .with_use_future_pyramid_features(true)
                .with_sample(sample_1)
                .with_seed(9304),
            vec![make_synthetic_episode(4, 3, 0.3)]
        )
        .unwrap()
        .train()
        .unwrap()
        .final_actor_loss
        .is_finite()
    );

    let m2cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        2,
        1,
        WorldActionConfig::Discrete { num_actions: 2 },
    );
    let mk_done_m = |bias: [f32; 2]| {
        let m = FoloOmniModel::new(m2cfg.clone(), &mut Rng::seed(9501)).unwrap();
        let _ng = no_grad();
        for (n, p) in m.named_parameters() {
            if n == "dynamics.reward_done_head.done_out.bias" {
                p.copy_from(&Tensor::from_vec(bias.to_vec(), p.dims()).unwrap()).unwrap();
            } else if n.contains("reward_done_head.reward_out.")
                || n == "dynamics.reward_done_head.done_out.weight"
            {
                p.copy_from(&Tensor::zeros(p.dims())).unwrap();
            }
        }
        m
    };
    let sp2 = ActionSpace::Discrete { names: vec!["a0".into(), "a1".into()] };
    let ac_cur = OmniActorCritic::new(
        OmniActorCriticConfig::for_model(&m2cfg)
            .with_hidden_dim(16)
            .with_num_layers(1)
            .with_num_critics(2)
            .with_twohot(SymlogTwoHot::new(21, 10.0).unwrap()),
        &mut Rng::seed(9502),
    )
    .unwrap();
    {
        let _ng = no_grad();
        for nt in ac_cur.critics.named_tensors() {
            if nt.name == "0.out.bias" || nt.name == "1.out.bias" {
                let mut b = vec![0.0f32; nt.tensor.numel()];
                if nt.name.starts_with('0') {
                    *b.last_mut().unwrap() = 5.0;
                } else {
                    b[0] = 5.0;
                }
                nt.tensor.copy_from(&Tensor::from_vec(b, nt.tensor.dims()).unwrap()).unwrap();
            }
        }
    }
    let ccfg = OmniRlTrainConfig::default()
        .with_iterations(1)
        .with_batch_size(2)
        .with_imagination_horizon(1)
        .with_td_lambda(0.0, 0.0)
        .with_offline_critic_weight(0.0)
        .with_curiosity_beta(0.5)
        .with_sample(sample_1)
        .with_seed(9503);
    assert!(
        OmniRlTrainer::from_episodes(
            mk_done_m([-20.0, 20.0]),
            ac_cur.clone_weights().unwrap(),
            sp2.clone(),
            ccfg.clone(),
            vec![make_synthetic_episode(3, 2, 0.1)]
        )
        .unwrap()
        .train()
        .unwrap()
        .mean_imagined_returns[0]
            .abs()
            < 1e-3
    );
    assert!(
        OmniRlTrainer::from_episodes(
            mk_done_m([20.0, -20.0]),
            ac_cur,
            sp2.clone(),
            ccfg,
            vec![make_synthetic_episode(3, 2, 0.1)]
        )
        .unwrap()
        .train()
        .unwrap()
        .mean_imagined_returns[0]
            > 0.2
    );

    // Q-critic root PER uses |G_0 - Q_target(s_0, a_0)|, not V_target(s_0) == 0.
    let ac_per = OmniActorCritic::new(
        OmniActorCriticConfig::for_model(&m2cfg)
            .with_hidden_dim(16)
            .with_num_layers(1)
            .with_num_critics(1)
            .with_q_critic(true)
            .with_twohot(SymlogTwoHot::new(21, 5.0).unwrap()),
        &mut Rng::seed(9602),
    )
    .unwrap();
    {
        let _ng = no_grad();
        for nt in ac_per.actor.named_tensors() {
            if nt.name == "out.weight" || nt.name == "out.bias" {
                nt.tensor.copy_from(&Tensor::zeros(nt.tensor.dims())).unwrap();
            }
        }
        for nt in ac_per.active_target_critics_module().named_tensors() {
            if nt.name == "0.out.bias" {
                let mut b = vec![0.0f32; 42];
                b[20] = 8.0;
                b[21] = 8.0;
                nt.tensor.copy_from(&Tensor::from_vec(b, nt.tensor.dims()).unwrap()).unwrap();
            }
        }
    }
    let mut pcfg = OmniRlTrainConfig::default()
        .with_iterations(1)
        .with_batch_size(2)
        .with_imagination_horizon(1)
        .with_td_lambda(0.0, 0.0)
        .with_offline_critic_weight(0.0)
        .with_prioritized_replay_alpha(0.6)
        .with_sample(sample_1)
        .with_seed(9603);
    pcfg.critic_slow_reg = 0.0;
    let mut tr_per = OmniRlTrainer::from_episodes(
        mk_done_m([20.0, -20.0]),
        ac_per,
        sp2,
        pcfg,
        vec![make_synthetic_episode(3, 2, 0.0)],
    )
    .unwrap();
    tr_per.train().unwrap();
    assert!(tr_per.episode_priorities()[0] > 2.0);

    // 4. GeoSpatial clamps negative s3 & caches grids across GPU release_memory().
    let neg_ctx = synthetic_ctx(
        Tensor::zeros([1, 2, 4, 4]),
        Tensor::full([1, 3, 4, 4], -0.5),
        Tensor::zeros([1, 2, 4, 4]),
        Tensor::zeros([1, 2, 2, 2]),
    );
    let vals = extract_rl_features_from_ctx_mode(&neg_ctx, None, OmniRlFeatureMode::GeoSpatial)
        .unwrap()
        .as_tensor()
        .to_vec::<f32>()
        .unwrap();
    assert!(vals[16..28].iter().all(|&v| v == 0.0));
    if let Some(dev) = gpu() {
        let mut r = Rng::seed(9702);
        let c = synthetic_ctx(
            Tensor::randn([2, 2, 4, 4], 0.0, 0.5, &mut r).to_device(dev).unwrap(),
            Tensor::randn([2, 4, 4, 4], 0.0, 0.5, &mut r).sigmoid().unwrap().to_device(dev).unwrap(),
            Tensor::randn([2, 2, 4, 4], 0.0, 0.5, &mut r).to_device(dev).unwrap(),
            Tensor::randn([2, 2, 2, 2], 0.0, 0.5, &mut r).to_device(dev).unwrap(),
        );
        let g1 = extract_rl_features_from_ctx_mode(&c, None, OmniRlFeatureMode::GeoSpatial).unwrap();
        if let Some(gctx) = folo_gpu::context_for(dev) {
            gctx.release_memory().unwrap();
        }
        let g2 = extract_rl_features_from_ctx_mode(&c, None, OmniRlFeatureMode::GeoSpatial).unwrap();
        assert_close(g1.as_tensor(), g2.as_tensor(), 0.0, 0.0, "geo gpu release");
    }
}
