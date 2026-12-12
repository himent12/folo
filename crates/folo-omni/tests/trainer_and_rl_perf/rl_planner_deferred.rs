//! Device-resident `OmniRlTrainer` imagination loop and `OmniPlanner` batched readback parity tests.

use folo_api::OmniPlanObjective;
use folo_core::rng::Rng;
use folo_core::{DType, Device};
use folo_data::world::Action;
use folo_nn::Module;
use folo_omni::{
    BatchedOmniRolloutEngine, OmniActorCritic, OmniActorCriticConfig, OmniPlanner, OmniPlannerConfig,
    OmniRlTrainConfig, OmniRlTrainReport, OmniRlTrainer,
};
use folo_test_support::TestDir;
use folo_world::{
    OdeSolver, PlannerConfig, PlannerKind, SampleConfig, SymlogTwoHot, WorldValueHead, WorldValueHeadConfig,
};

use super::common::{
    arena_classes, assert_named_tensors_close, gpu, make_arena_world_ds, make_tiny_arena_model, max_abs_diff,
};

fn assert_rl_reports_close(a: &OmniRlTrainReport, b: &OmniRlTrainReport, tol: f32, label: &str) {
    assert!(a.final_critic_loss.is_finite() && a.final_actor_loss.is_finite());
    assert!(max_abs_diff(&a.critic_losses, &b.critic_losses) < tol, "{label}: critic drift");
    assert!(max_abs_diff(&a.actor_losses, &b.actor_losses) < tol, "{label}: actor drift");
    assert!((a.final_imagined_return - b.final_imagined_return).abs() < tol, "{label}: return drift");
}

#[test]
fn omni_rl_trainer_and_planner_deferred_readback_parity() {
    let dir = TestDir::new("omni-w4-rl-planner-parity");
    let ds = make_arena_world_ds(&dir, 3, 10, true, 4501);

    let mk_rl = |device: Device,
                 use_q: bool,
                 bs: usize,
                 h: usize,
                 iters: usize,
                 f16: bool,
                 objs: Vec<OmniPlanObjective>| {
        let mut model = make_tiny_arena_model(4502, 2);
        if f16 {
            model.to_dtype(DType::F16).unwrap();
        }
        let ac_cfg = OmniActorCriticConfig::for_model(model.config())
            .with_hidden_dim(24)
            .with_num_layers(2)
            .with_num_critics(2)
            .with_q_critic(use_q)
            .with_twohot(SymlogTwoHot::new(21, 10.0).unwrap());
        let rl_cfg = OmniRlTrainConfig::default()
            .with_iterations(iters)
            .with_batch_size(bs)
            .with_imagination_horizon(h)
            .with_lrs(2e-3, 2e-3)
            .with_curiosity_beta(0.15)
            .with_prioritized_replay_alpha(0.6)
            .with_objectives(objs)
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
    let immediate_ref = vec![
        OmniPlanObjective::NeuralReward { weight: 1.0 },
        OmniPlanObjective::KeepVisible { class_name: arena_classes()[0].clone(), bonus: 0.0 },
    ];

    for use_q in [false, true] {
        let rep_def = mk_rl(Device::Cpu, use_q, 3, 4, 3, false, neural_only.clone()).train().unwrap();
        let rep_ref = mk_rl(Device::Cpu, use_q, 3, 4, 3, false, immediate_ref.clone()).train().unwrap();
        assert_eq!(rep_def.iterations_completed, 3);
        assert_rl_reports_close(&rep_def, &rep_ref, 1e-6, &format!("cpu q={use_q}"));
    }

    let Some(dev) = gpu() else { return };
    let has_f16 = folo_gpu::context_for(dev).is_some_and(|c| c.caps().shader_f16);
    for use_q in [false, true] {
        let rep_cpu = mk_rl(Device::Cpu, use_q, 3, 4, 3, false, neural_only.clone()).train().unwrap();
        let (mut gpu_def, mut gpu_ref) = (
            mk_rl(dev, use_q, 3, 4, 3, false, neural_only.clone()),
            mk_rl(dev, use_q, 3, 4, 3, false, immediate_ref.clone()),
        );
        let (rep_def, rep_ref) = (gpu_def.train().unwrap(), gpu_ref.train().unwrap());
        assert_rl_reports_close(&rep_def, &rep_ref, 1e-6, &format!("gpu def vs ref q={use_q}"));
        assert_named_tensors_close(
            &gpu_def.actor_critic().named_tensors(),
            &gpu_ref.actor_critic().named_tensors(),
            1e-6,
            "gpu rl params",
        );
        assert_rl_reports_close(&rep_cpu, &rep_def, 5e-3, &format!("gpu vs cpu q={use_q}"));
    }
    if has_f16 {
        let (mut f16_def, mut f16_ref) = (
            mk_rl(dev, false, 1, 3, 2, true, neural_only.clone()),
            mk_rl(dev, false, 1, 3, 2, true, immediate_ref.clone()),
        );
        assert_rl_reports_close(&f16_def.train().unwrap(), &f16_ref.train().unwrap(), 1e-6, "f16 B=1 H=3");
        assert_named_tensors_close(
            &f16_def.actor_critic().named_tensors(),
            &f16_ref.actor_critic().named_tensors(),
            1e-6,
            "f16 rl params",
        );
    }

    // Planner deferred horizon scoring parity (CEM/BeamSearch, VH/AC, partial chunks, repeat=2, vw=0, F16 B=1 H=3).
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
    let init_frames = [ds.get_frame(0, 0).unwrap(), ds.get_frame(0, 1).unwrap()];
    let action_space = ds.action_space().clone();

    let cases: &[(
        &str,
        PlannerKind,
        usize,
        usize,
        usize,
        usize,
        usize,
        bool,
        bool,
        f32,
        Option<f32>,
        bool,
    )] = &[
        ("CEM+VH", PlannerKind::Cem, 3, 1, 6, 2, 6, true, false, 0.5, None, false),
        ("CEM+AC", PlannerKind::Cem, 3, 1, 6, 2, 6, false, true, 0.5, None, false),
        ("Beam+AC", PlannerKind::BeamSearch, 3, 1, 6, 2, 6, false, true, 0.5, None, false),
        ("CEM partial rep2", PlannerKind::Cem, 2, 2, 5, 2, 4, true, false, 0.5, None, false),
        ("CEM partial vw0", PlannerKind::Cem, 2, 2, 5, 2, 4, true, false, 0.0, None, false),
        ("CEM F16 B1 H3", PlannerKind::Cem, 3, 1, 1, 1, 1, false, true, 0.5, Some(0.0), true),
    ];

    for &(label, kind, horizon, repeat, num_samples, num_elites, bs, with_vh, with_ac, vw, ppf, f16) in cases
    {
        if f16 && !has_f16 {
            continue;
        }
        let run = |device: Device, objs: Vec<OmniPlanObjective>| {
            let mut m = make_tiny_arena_model(4510, 2);
            let mcfg = m.config().clone();
            if !device.is_cpu() {
                m.to_device(device).unwrap();
                if f16 {
                    m.to_dtype(DType::F16).unwrap();
                }
            }
            m.eval();
            let mut pcfg = OmniPlannerConfig::new(
                PlannerConfig {
                    kind,
                    horizon,
                    action_repeat: repeat,
                    num_samples,
                    num_elites,
                    iterations: 1,
                    beam_width: 2,
                    max_branches: 1000,
                    seed: 4511,
                    ..PlannerConfig::default()
                },
                objs,
            )
            .with_value_weight(vw);
            if let Some(p) = ppf {
                pcfg = pcfg.with_policy_prior_fraction(p);
            }
            let eng = BatchedOmniRolloutEngine::new(m, sample_cfg, bs, 4512).unwrap();
            if f16 {
                assert_eq!(eng.dtype(), DType::F16);
            }
            let mut pl = OmniPlanner::from_engine(eng, action_space.clone(), pcfg).unwrap();
            if with_vh {
                let mut vh = WorldValueHead::new(
                    WorldValueHeadConfig::new(mcfg.latent_channels).with_channels(vec![8, 16]),
                    &mut Rng::seed(4513),
                )
                .unwrap();
                if !device.is_cpu() {
                    vh.to_device(device).unwrap();
                }
                vh.eval();
                pl = pl.with_value_head(vh).unwrap();
            }
            if with_ac {
                let mut ac = OmniActorCritic::new(
                    OmniActorCriticConfig::for_model(&mcfg)
                        .with_hidden_dim(16)
                        .with_num_layers(1)
                        .with_num_critics(2)
                        .with_twohot(SymlogTwoHot::new(15, 10.0).unwrap()),
                    &mut Rng::seed(4514),
                )
                .unwrap();
                if !device.is_cpu() {
                    ac.to_device(device).unwrap();
                }
                ac.eval();
                pl = pl.with_actor_critic(ac).unwrap();
            }
            pl.plan_from_context_frames_with_actions(&init_frames, &[Action::Discrete(0)]).unwrap()
        };
        let (p_def, p_ref) = (run(dev, neural_only.clone()), run(dev, immediate_ref.clone()));
        assert!(p_def.expected_return.is_finite());
        assert!((p_def.expected_return - p_ref.expected_return).abs() < 1e-6, "{label}: def vs ref return");
        assert!((p_def.survival_prob - p_ref.survival_prob).abs() < 1e-6, "{label}: def vs ref survival");
        if !f16 {
            let p_cpu = run(Device::Cpu, neural_only.clone());
            assert!(
                (p_cpu.expected_return - p_def.expected_return).abs() < 5e-3,
                "{label}: cpu vs gpu return"
            );
            assert!((p_cpu.survival_prob - p_def.survival_prob).abs() < 5e-3, "{label}: cpu vs gpu survival");
        }
    }
}
