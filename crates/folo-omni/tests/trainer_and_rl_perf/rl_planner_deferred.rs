//! Device-resident `OmniRlTrainer` imagination loop and `OmniPlanner` batched readback parity tests.

use super::common::{prelude::*, *};
use folo_world::{PlannerConfig, PlannerKind, WorldValueHead, WorldValueHeadConfig};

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
        let ac_cfg = small_ac_cfg(model.config(), 24, 2, 2, 21).with_q_critic(use_q);
        let cfg = rl_cfg(iters, bs, h, 4503)
            .with_lrs(2e-3, 2e-3)
            .with_curiosity_beta(0.15)
            .with_prioritized_replay_alpha(0.6)
            .with_objectives(objs)
            .with_device(device);
        OmniRlTrainer::new(model, ac_cfg, cfg, ds.as_ref()).unwrap()
    };

    let neural_only = neural_obj();
    // A zero bonus decodes boxes alongside the scores without changing the objective. The planner's step-by-step
    // reference is in `engine_and_planner/mpc_reference.rs`.
    let with_boxes = vec![
        OmniPlanObjective::NeuralReward { weight: 1.0 },
        OmniPlanObjective::KeepVisible { class_name: arena_classes()[0].clone(), bonus: 0.0 },
    ];
    let run_rl_pair = |dev, use_q, bs, h, iters, f16, lbl: &str| {
        let (mut d, mut r) = (
            mk_rl(dev, use_q, bs, h, iters, f16, neural_only.clone()),
            mk_rl(dev, use_q, bs, h, iters, f16, with_boxes.clone()),
        );
        let (rd, rr) = (d.train().unwrap(), r.train().unwrap());
        assert_rl_reports_close(&rd, &rr, 1e-6, lbl);
        if !dev.is_cpu() {
            assert_named_tensors_close(
                &d.actor_critic().named_tensors(),
                &r.actor_critic().named_tensors(),
                1e-6,
                lbl,
            );
        }
        rd
    };

    let cpu_reps: Vec<_> = [false, true]
        .into_iter()
        .map(|q| {
            let r = run_rl_pair(Device::Cpu, q, 3, 4, 3, false, &format!("cpu q={q}"));
            assert_eq!(r.iterations_completed, 3);
            r
        })
        .collect();

    let Some(dev) = gpu() else { return };
    let has_f16 = gpu_supports_f16(dev);
    for (q, rep_cpu) in [false, true].into_iter().zip(&cpu_reps) {
        let rep_def = run_rl_pair(dev, q, 3, 4, 3, false, &format!("gpu q={q}"));
        assert_rl_reports_close(rep_cpu, &rep_def, 5e-3, &format!("gpu vs cpu q={q}"));
    }
    if has_f16 {
        let _ = run_rl_pair(dev, false, 1, 3, 2, true, "f16 B=1 H=3");
    }

    // Planner deferred horizon scoring parity (CEM/BeamSearch, VH/AC, partial chunks, repeat=2, vw=0, F16 B=1 H=3).
    let init_frames = [ds.get_frame(0, 0).unwrap(), ds.get_frame(0, 1).unwrap()];
    let action_space = ds.action_space().clone();

    type DeferredCase =
        (&'static str, PlannerKind, usize, usize, usize, usize, usize, bool, bool, f32, Option<f32>, bool);
    let cases: &[DeferredCase] = &[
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
            let dt = if !device.is_cpu() && f16 { DType::F16 } else { DType::F32 };
            let m = clone_eval_on(&make_tiny_arena_model(4510, 2), device, dt);
            let mcfg = m.config().clone();
            let mut pcfg = OmniPlannerConfig::new(
                set_fields!(PlannerConfig::default(); kind = kind, horizon = horizon, action_repeat = repeat, num_samples = num_samples, num_elites = num_elites, iterations = 1, beam_width = 2, max_branches = 1000, seed = 4511),
                objs,
            )
            .with_value_weight(vw);
            if let Some(p) = ppf {
                pcfg = pcfg.with_policy_prior_fraction(p);
            }
            let eng = batched_eng(m, bs, 1, true, 4512);
            if f16 {
                assert_eq!(eng.dtype(), DType::F16);
            }
            let mut pl = OmniPlanner::from_engine(eng, action_space.clone(), pcfg).unwrap();
            if with_vh {
                let vh = WorldValueHead::new(
                    WorldValueHeadConfig::new(mcfg.latent_channels).with_channels(vec![8, 16]),
                    &mut Rng::seed(4513),
                )
                .unwrap();
                pl = pl.with_value_head(to_dev_eval(vh, device)).unwrap();
            }
            if with_ac {
                pl = pl
                    .with_actor_critic(to_dev_eval(new_ac(small_ac_cfg(&mcfg, 16, 1, 2, 15), 4514), device))
                    .unwrap();
            }
            pl.plan_from_context_frames_with_actions(&init_frames, &[Action::Discrete(0)]).unwrap()
        };
        let (p_def, p_ref) = (run(dev, neural_only.clone()), run(dev, with_boxes.clone()));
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
