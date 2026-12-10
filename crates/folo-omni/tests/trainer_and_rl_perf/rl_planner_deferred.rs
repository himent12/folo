//! Device-resident `OmniRlTrainer` imagination loop and `OmniPlanner` batched readback parity tests
//! (covering CPU & GPU V/Q-critics, CEM/BeamSearch, partial chunks with `action_repeat = 2`,
//! `value_weight = 0.0`, and `F16` odd-length `B = 1, H = 3` readbacks).

use folo_api::OmniPlanObjective;
use folo_core::rng::Rng;
use folo_core::{DType, Device};
use folo_data::world::Action;
use folo_nn::Module;
use folo_omni::{
    BatchedOmniRolloutEngine, OmniActorCritic, OmniActorCriticConfig, OmniPlanner, OmniPlannerConfig,
    OmniRlTrainConfig, OmniRlTrainer,
};
use folo_test_support::TestDir;
use folo_world::{
    OdeSolver, PlannerConfig, PlannerKind, SampleConfig, SymlogTwoHot, WorldValueHead, WorldValueHeadConfig,
};

use super::{arena_classes, gpu, make_arena_world_ds, make_tiny_arena_model, max_abs_diff_slices};

#[test]
fn omni_rl_trainer_and_planner_deferred_readback_parity() {
    let dir = TestDir::new("omni-w4-rl-planner-parity");
    let ds = make_arena_world_ds(&dir, 3, 10, 4501);

    let mk_rl_trainer = |device: Device,
                         use_q_critic: bool,
                         batch_size: usize,
                         horizon: usize,
                         iterations: usize,
                         model_f16: bool,
                         objectives: Vec<OmniPlanObjective>| {
        let mut model = make_tiny_arena_model(4502, 2);
        if model_f16 {
            model.to_dtype(DType::F16).unwrap();
        }
        let mcfg = model.config().clone();
        let ac_cfg = OmniActorCriticConfig::for_model(&mcfg)
            .with_hidden_dim(24)
            .with_num_layers(2)
            .with_num_critics(2)
            .with_q_critic(use_q_critic)
            .with_twohot(SymlogTwoHot::new(21, 10.0).unwrap());
        let rl_cfg = OmniRlTrainConfig::default()
            .with_iterations(iterations)
            .with_batch_size(batch_size)
            .with_imagination_horizon(horizon)
            .with_lrs(2e-3, 2e-3)
            .with_curiosity_beta(0.15)
            .with_prioritized_replay_alpha(0.6)
            .with_objectives(objectives)
            .with_sample(SampleConfig {
                solver: OdeSolver::Euler,
                num_steps: 1,
                cfg_scale: 1.0,
                deterministic_init: true,
                ..SampleConfig::default()
            })
            .with_seed(4503)
            .with_device(device);
        OmniRlTrainer::new(model, ac_cfg, rl_cfg, ds.as_ref()).unwrap()
    };

    let neural_only = vec![OmniPlanObjective::NeuralReward { weight: 1.0 }];
    // Adding a zero-bonus `KeepVisible` forces `scorer.needs_detections() == true` (the
    // immediate per-step `extract_active_scores` reference path) with mathematically identical
    // step rewards and done probabilities, giving an exact same-device parity reference!
    let immediate_ref = vec![
        OmniPlanObjective::NeuralReward { weight: 1.0 },
        OmniPlanObjective::KeepVisible { class_name: arena_classes()[0].clone(), bonus: 0.0 },
    ];

    // 1. CPU determinism & exact deferred-vs-immediate reference parity for both V-critic and Q-critic!
    for use_q in [false, true] {
        let mut r_def = mk_rl_trainer(Device::Cpu, use_q, 3, 4, 3, false, neural_only.clone());
        let mut r_ref = mk_rl_trainer(Device::Cpu, use_q, 3, 4, 3, false, immediate_ref.clone());
        let rep_def = r_def.train().unwrap();
        let rep_ref = r_ref.train().unwrap();
        assert_eq!(rep_def.iterations_completed, 3);
        assert!(rep_def.final_critic_loss.is_finite() && rep_def.final_actor_loss.is_finite());
        assert!(
            max_abs_diff_slices(&rep_def.critic_losses, &rep_ref.critic_losses) < 1e-6,
            "use_q={use_q}: CPU deferred vs immediate RL critic losses drifted"
        );
        assert!(
            max_abs_diff_slices(&rep_def.actor_losses, &rep_ref.actor_losses) < 1e-6,
            "use_q={use_q}: CPU deferred vs immediate RL actor losses drifted"
        );
        assert!(
            (rep_def.final_imagined_return - rep_ref.final_imagined_return).abs() < 1e-6,
            "use_q={use_q}: CPU deferred vs immediate imagined return drifted"
        );
    }

    // 2. GPU deferred reward/done/curiosity/target-V readback parity:
    //    (a) Exact `< 1e-6` same-device GPU deferred vs immediate `extract_active_scores` parity
    //        (losses, imagined returns, AND every updated Actor-Critic parameter!),
    //    (b) Cross-device GPU vs CPU parity (both V-critic and Q-critic),
    //    (c) `F16` odd-length (`B = 1, H = 3`, 6-byte `[3, 1]` F16 reward tensor) deferred parity.
    let Some(dev) = gpu() else { return };
    let has_f16 = folo_gpu::context_for(dev).is_some_and(|c| c.caps().shader_f16);
    for use_q in [false, true] {
        let mut cpu_t = mk_rl_trainer(Device::Cpu, use_q, 3, 4, 3, false, neural_only.clone());
        let mut gpu_def = mk_rl_trainer(dev, use_q, 3, 4, 3, false, neural_only.clone());
        let mut gpu_ref = mk_rl_trainer(dev, use_q, 3, 4, 3, false, immediate_ref.clone());
        let rep_cpu = cpu_t.train().unwrap();
        let rep_gpu_def = gpu_def.train().unwrap();
        let rep_gpu_ref = gpu_ref.train().unwrap();

        assert!(rep_gpu_def.final_critic_loss.is_finite() && rep_gpu_def.final_actor_loss.is_finite());
        assert!(
            max_abs_diff_slices(&rep_gpu_def.critic_losses, &rep_gpu_ref.critic_losses) < 1e-6,
            "use_q={use_q}: GPU deferred vs immediate RL critic_losses drifted: def={:?} ref={:?}",
            rep_gpu_def.critic_losses,
            rep_gpu_ref.critic_losses
        );
        assert!(
            max_abs_diff_slices(&rep_gpu_def.actor_losses, &rep_gpu_ref.actor_losses) < 1e-6,
            "use_q={use_q}: GPU deferred vs immediate RL actor_losses drifted: def={:?} ref={:?}",
            rep_gpu_def.actor_losses,
            rep_gpu_ref.actor_losses
        );
        assert!(
            (rep_gpu_def.final_imagined_return - rep_gpu_ref.final_imagined_return).abs() < 1e-6,
            "use_q={use_q}: GPU deferred vs immediate imagined return drifted: def={} ref={}",
            rep_gpu_def.final_imagined_return,
            rep_gpu_ref.final_imagined_return
        );
        for (a, b) in
            gpu_def.actor_critic().named_tensors().iter().zip(gpu_ref.actor_critic().named_tensors())
        {
            let va = a.tensor.to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
            let vb = b.tensor.to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
            let diff = max_abs_diff_slices(&va, &vb);
            assert!(
                diff < 1e-6,
                "use_q={use_q}: GPU deferred vs immediate RL param `{}` drifted by {diff}",
                a.name
            );
        }
        let c_diff = max_abs_diff_slices(&rep_cpu.critic_losses, &rep_gpu_def.critic_losses);
        let a_diff = max_abs_diff_slices(&rep_cpu.actor_losses, &rep_gpu_def.actor_losses);
        assert!(
            c_diff < 5e-3 && a_diff < 5e-3,
            "use_q={use_q}: GPU vs CPU RL drift too large: critic_diff={c_diff}, actor_diff={a_diff} (cpu={:?} vs gpu={:?})",
            rep_cpu.critic_losses,
            rep_gpu_def.critic_losses
        );
        let ret_diff = (rep_cpu.final_imagined_return - rep_gpu_def.final_imagined_return).abs();
        assert!(
            ret_diff < 5e-3,
            "use_q={use_q}: GPU vs CPU imagined return drift={ret_diff} (cpu={}, gpu={})",
            rep_cpu.final_imagined_return,
            rep_gpu_def.final_imagined_return
        );
    }

    if has_f16 {
        let mut f16_def = mk_rl_trainer(dev, false, 1, 3, 2, true, neural_only.clone());
        let mut f16_ref = mk_rl_trainer(dev, false, 1, 3, 2, true, immediate_ref.clone());
        let rep_def = f16_def.train().unwrap();
        let rep_ref = f16_ref.train().unwrap();
        assert!(rep_def.final_critic_loss.is_finite() && rep_def.final_actor_loss.is_finite());
        assert!(
            max_abs_diff_slices(&rep_def.critic_losses, &rep_ref.critic_losses) < 1e-6
                && max_abs_diff_slices(&rep_def.actor_losses, &rep_ref.actor_losses) < 1e-6
                && (rep_def.final_imagined_return - rep_ref.final_imagined_return).abs() < 1e-6,
            "F16 B=1 H=3 GPU deferred vs immediate RL drifted: def={rep_def:?} ref={rep_ref:?}"
        );
        for (a, b) in
            f16_def.actor_critic().named_tensors().iter().zip(f16_ref.actor_critic().named_tensors())
        {
            let va = a.tensor.to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
            let vb = b.tensor.to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
            let diff = max_abs_diff_slices(&va, &vb);
            assert!(diff < 1e-6, "F16 B=1 H=3 GPU RL param `{}` drifted by {diff}", a.name);
        }
    }

    // 3. Direct reference check on `OmniPlanner` deferred horizon scoring (CEM + WorldValueHead,
    //    CEM + ActorCritic, BeamSearch + ActorCritic, partial chunks `num_samples = 5` on
    //    `batch_size = 4` with `action_repeat = 2`, `value_weight = 0.0`, and `F16` odd-length
    //    `B = 1, H = 3`): exact `< 1e-6` GPU deferred vs immediate parity AND GPU vs CPU parity!
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
    let init_frames = [ds.get_frame(0, 0).unwrap(), ds.get_frame(0, 1).unwrap()];
    let action_space = ds.action_space().clone();

    struct PlannerCase {
        label: &'static str,
        kind: PlannerKind,
        horizon: usize,
        action_repeat: usize,
        num_samples: usize,
        num_elites: usize,
        engine_batch_size: usize,
        with_vh: bool,
        with_ac: bool,
        value_weight: f32,
        policy_prior_fraction: Option<f32>,
        model_f16: bool,
    }

    let run_planner = |device: Device, case: &PlannerCase, objectives: Vec<OmniPlanObjective>| {
        let mut model = make_tiny_arena_model(4510, 2);
        let mcfg = model.config().clone();
        if !device.is_cpu() {
            model.to_device(device).unwrap();
            if case.model_f16 {
                model.to_dtype(DType::F16).unwrap();
            }
        }
        model.eval();
        let mut pcfg = OmniPlannerConfig::new(
            PlannerConfig {
                kind: case.kind,
                horizon: case.horizon,
                action_repeat: case.action_repeat,
                num_samples: case.num_samples,
                num_elites: case.num_elites,
                iterations: 1,
                beam_width: 2,
                max_branches: 1000,
                seed: 4511,
                ..PlannerConfig::default()
            },
            objectives,
        )
        .with_value_weight(case.value_weight);
        if let Some(ppf) = case.policy_prior_fraction {
            pcfg = pcfg.with_policy_prior_fraction(ppf);
        }
        let engine = BatchedOmniRolloutEngine::new(model, sample_cfg, case.engine_batch_size, 4512).unwrap();
        if case.model_f16 {
            assert_eq!(engine.dtype(), DType::F16);
        }
        let mut planner = OmniPlanner::from_engine(engine, action_space.clone(), pcfg).unwrap();
        if case.with_vh {
            let mut vh = WorldValueHead::new(
                WorldValueHeadConfig::new(mcfg.latent_channels).with_channels(vec![8, 16]),
                &mut Rng::seed(4513),
            )
            .unwrap();
            if !device.is_cpu() {
                vh.to_device(device).unwrap();
            }
            vh.eval();
            planner = planner.with_value_head(vh).unwrap();
        }
        if case.with_ac {
            let ac_cfg = OmniActorCriticConfig::for_model(&mcfg)
                .with_hidden_dim(16)
                .with_num_layers(1)
                .with_num_critics(2)
                .with_twohot(SymlogTwoHot::new(15, 10.0).unwrap());
            let mut ac = OmniActorCritic::new(ac_cfg, &mut Rng::seed(4514)).unwrap();
            if !device.is_cpu() {
                ac.to_device(device).unwrap();
            }
            ac.eval();
            planner = planner.with_actor_critic(ac).unwrap();
        }
        planner.plan_from_context_frames_with_actions(&init_frames, &[Action::Discrete(0)]).unwrap()
    };

    let planner_cases = [
        PlannerCase {
            label: "CEM+WorldValueHead",
            kind: PlannerKind::Cem,
            horizon: 3,
            action_repeat: 1,
            num_samples: 6,
            num_elites: 2,
            engine_batch_size: 6,
            with_vh: true,
            with_ac: false,
            value_weight: 0.5,
            policy_prior_fraction: None,
            model_f16: false,
        },
        PlannerCase {
            label: "CEM+ActorCritic",
            kind: PlannerKind::Cem,
            horizon: 3,
            action_repeat: 1,
            num_samples: 6,
            num_elites: 2,
            engine_batch_size: 6,
            with_vh: false,
            with_ac: true,
            value_weight: 0.5,
            policy_prior_fraction: None,
            model_f16: false,
        },
        PlannerCase {
            label: "BeamSearch+ActorCritic",
            kind: PlannerKind::BeamSearch,
            horizon: 3,
            action_repeat: 1,
            num_samples: 6,
            num_elites: 2,
            engine_batch_size: 6,
            with_vh: false,
            with_ac: true,
            value_weight: 0.5,
            policy_prior_fraction: None,
            model_f16: false,
        },
        PlannerCase {
            label: "CEM partial-chunk repeat=2 + WorldValueHead",
            kind: PlannerKind::Cem,
            horizon: 2,
            action_repeat: 2,
            num_samples: 5,
            num_elites: 2,
            engine_batch_size: 4,
            with_vh: true,
            with_ac: false,
            value_weight: 0.5,
            policy_prior_fraction: None,
            model_f16: false,
        },
        PlannerCase {
            label: "CEM partial-chunk repeat=2 value_weight=0",
            kind: PlannerKind::Cem,
            horizon: 2,
            action_repeat: 2,
            num_samples: 5,
            num_elites: 2,
            engine_batch_size: 4,
            with_vh: true,
            with_ac: false,
            value_weight: 0.0,
            policy_prior_fraction: None,
            model_f16: false,
        },
        PlannerCase {
            label: "CEM F16 odd-length B=1 H=3",
            kind: PlannerKind::Cem,
            horizon: 3,
            action_repeat: 1,
            num_samples: 1,
            num_elites: 1,
            engine_batch_size: 1,
            with_vh: false,
            with_ac: true,
            value_weight: 0.5,
            policy_prior_fraction: Some(0.0),
            model_f16: true,
        },
    ];

    for case in &planner_cases {
        if case.model_f16 && !has_f16 {
            continue;
        }
        let p_gpu_def = run_planner(dev, case, neural_only.clone());
        let p_gpu_ref = run_planner(dev, case, immediate_ref.clone());
        assert!(p_gpu_def.expected_return.is_finite());
        assert!(
            (p_gpu_def.expected_return - p_gpu_ref.expected_return).abs() < 1e-6,
            "{}: GPU deferred vs immediate planner expected_return drifted: def={} ref={}",
            case.label,
            p_gpu_def.expected_return,
            p_gpu_ref.expected_return
        );
        assert!(
            (p_gpu_def.survival_prob - p_gpu_ref.survival_prob).abs() < 1e-6,
            "{}: GPU deferred vs immediate planner survival_prob drifted: def={} ref={}",
            case.label,
            p_gpu_def.survival_prob,
            p_gpu_ref.survival_prob
        );
        if !case.model_f16 {
            let p_cpu = run_planner(Device::Cpu, case, neural_only.clone());
            assert!(p_cpu.expected_return.is_finite());
            let diff = (p_cpu.expected_return - p_gpu_def.expected_return).abs();
            assert!(
                diff < 5e-3,
                "{}: GPU vs CPU planner expected_return drifted by {diff} (cpu={}, gpu={})",
                case.label,
                p_cpu.expected_return,
                p_gpu_def.expected_return
            );
            assert!(
                (p_cpu.survival_prob - p_gpu_def.survival_prob).abs() < 5e-3,
                "{}: GPU vs CPU planner survival_prob drifted",
                case.label
            );
        }
    }
}
