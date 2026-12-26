//! Integration tests for PR `omni/twolane-looped-kalman`:
//! two-lane batched opposite-noise GPU parity, looped bidirectional Perception <-> Dynamics bridge,
//! Gaussian information-filter temporal box fusion (`kalman_fusion`), and QMC Halton sampling.

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad};
use folo_data::world::Action;
use folo_nn::Module;
use folo_vision::nms::NmsConfig;
use folo_world::sampler::trajectory_midpoint;
use folo_world::{OdeSolver, PlannerConfig, PlannerKind, SampleConfig, WorldActionConfig};

use folo_omni::{
    CHI2_4DOF_99, CalibratedDetection, GaussianBox, KalmanBoxFusionConfig, MAX_BRIDGE_LOOPS, OmniModelConfig,
    OmniPlanner, OmniPlannerConfig, TemporalFusionSource, dfl_box_uncertainty, fuse_temporal_detections,
    fuse_temporal_gaussian_boxes, sample_next_frame_omni, sample_next_frame_omni_ensemble,
};

use super::*;

#[test]
fn twolane_gpu_antithetic_matches_sequential_reference_f32_and_f16() {
    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    let _ng = no_grad();

    let disc = make_mem_gated_model(WorldActionConfig::Discrete { num_actions: 4 }, 7101);
    let cont = make_mem_gated_model(WorldActionConfig::Continuous { dim: 2 }, 7102);
    let mut rng = Rng::seed(7103);
    let ctx_cpu = Tensor::randn([1, 6, 32, 32], 0.0, 0.35, &mut rng).clamp(-1.0, 1.0).unwrap();
    let z0_cpu = Tensor::randn([1, 3, 32, 32], 0.0, 0.7, &mut rng);
    let mem_cpu = Tensor::randn([1, 8, 4, 4], 0.0, 0.25, &mut rng);
    let act_d_cpu = Tensor::from_slice(&[1u32, 3], [1, 2]).unwrap();
    let act_c_cpu = Tensor::from_slice(&[0.25f32, -0.4, -0.1, 0.6], [1, 2, 2]).unwrap();

    let solvers = [
        ("euler1", SampleConfig::new(OdeSolver::Euler, 1)),
        ("euler2_tau", SampleConfig::new(OdeSolver::Euler, 2).with_context_noise_level(0.12)),
        ("midpoint2", SampleConfig::new(OdeSolver::Midpoint, 2)),
        ("heun2", SampleConfig::new(OdeSolver::Heun, 2)),
        ("euler1_color", SampleConfig::new(OdeSolver::Euler, 1).with_color_feedback(true)),
    ];

    for (dt_lbl, dt, tol) in [("f32", DType::F32, 2e-4f32), ("f16", DType::F16, 1.5e-2f32)] {
        if dt == DType::F16 && !gpu_supports_f16(dev) {
            continue;
        }
        for (kind, base, act_cpu) in [("disc", &disc, &act_d_cpu), ("cont", &cont, &act_c_cpu)] {
            let m = clone_eval_on(base, dev, dt);
            let ctx = ctx_cpu.to_dtype(dt).unwrap().to_device(dev).unwrap();
            let z0 = z0_cpu.to_dtype(dt).unwrap().to_device(dev).unwrap();
            let z0_neg = z0.mul_scalar(-1.0).unwrap();
            let mem = mem_cpu.to_dtype(dt).unwrap().to_device(dev).unwrap();
            let act = if act_cpu.dtype().is_float() {
                act_cpu.to_dtype(dt).unwrap().to_device(dev).unwrap()
            } else {
                act_cpu.to_device(dev).unwrap()
            };
            let pctx = m.extract_perception_context(&ctx).unwrap();

            for (name, base_cfg) in &solvers {
                if kind == "cont" && *name == "euler1_color" {
                    continue;
                }
                let pair_cfg = base_cfg.with_antithetic_mean(true);
                let paired =
                    sample_next_frame_omni(&m, &ctx, &act, &z0, Some(&mem), Some(&pctx), &pair_cfg, true)
                        .unwrap();
                let pos =
                    sample_next_frame_omni(&m, &ctx, &act, &z0, Some(&mem), Some(&pctx), base_cfg, true)
                        .unwrap();
                let neg =
                    sample_next_frame_omni(&m, &ctx, &act, &z0_neg, Some(&mem), Some(&pctx), base_cfg, true)
                        .unwrap();
                let raw_ref = trajectory_midpoint(&pos.raw_frame, &neg.raw_frame).unwrap();
                let frame_ref = pair_cfg.finish_frame(raw_ref.clone(), &ctx, true).unwrap().0;
                let (fp_p, fp_n, fp_got) = (
                    pos.future_pyramid.unwrap(),
                    neg.future_pyramid.unwrap(),
                    paired.future_pyramid.unwrap(),
                );
                for (lbl, got, want) in [
                    ("raw", &paired.raw_frame, &raw_ref),
                    ("frame", &paired.frame, &frame_ref),
                    (
                        "reward",
                        paired.reward.as_ref().unwrap(),
                        &trajectory_midpoint(pos.reward.as_ref().unwrap(), neg.reward.as_ref().unwrap())
                            .unwrap(),
                    ),
                    (
                        "done",
                        paired.done_logits.as_ref().unwrap(),
                        &trajectory_midpoint(
                            pos.done_logits.as_ref().unwrap(),
                            neg.done_logits.as_ref().unwrap(),
                        )
                        .unwrap(),
                    ),
                    (
                        "mem",
                        paired.memory.as_ref().unwrap(),
                        &trajectory_midpoint(pos.memory.as_ref().unwrap(), neg.memory.as_ref().unwrap())
                            .unwrap(),
                    ),
                    ("f3", &fp_got.f3, &trajectory_midpoint(&fp_p.f3, &fp_n.f3).unwrap()),
                    ("f4", &fp_got.f4, &trajectory_midpoint(&fp_p.f4, &fp_n.f4).unwrap()),
                    ("f5", &fp_got.f5, &trajectory_midpoint(&fp_p.f5, &fp_n.f5).unwrap()),
                ] {
                    assert!(max_and_mean_abs_diff(got, want).0 <= tol, "{dt_lbl}_{kind}_{name} {lbl}");
                }
            }
        }

        let (mut planned, mut eager) = rollout_pair(
            &disc,
            dev,
            dt,
            SampleConfig::new(OdeSolver::Midpoint, 2).with_antithetic_mean(true),
            99,
        );
        let frames = test_images(32, 32, &[5, 19]);
        planned.reset_frames(&frames, Some(99)).unwrap();
        eager.reset_frames(&frames, Some(99)).unwrap();
        for step in 0..4u32 {
            let a = Action::Discrete(step % 4);
            let (sp, se) = (planned.step(&a).unwrap(), eager.step(&a).unwrap());
            assert_close(&sp.frame, &se.frame, tol, tol, &format!("{dt_lbl} plan frame {step}"));
            assert_close(&sp.future_pyramid.unwrap().f3, &se.future_pyramid.unwrap().f3, tol, tol, "plan f3");
        }
        assert_eq!(planned.plan_replays(), 2, "{dt_lbl} refusal={:?}", planned.plan_refusal());
    }
}

#[test]
fn bridge_loops_config_serde_folo_io_zero_extra_params_and_step0_identity() {
    let base_cfg = tiny_disc_cfg([32, 32], 3, 2, 4).with_memory_channels(8);
    assert_eq!(base_cfg.bridge_loops, 1);
    assert_json_omits_and_roundtrips(&base_cfg, &["bridge_loops"]);

    for bad in [
        base_cfg.clone().with_bridge_loops(0),
        base_cfg.clone().with_bridge_loops(MAX_BRIDGE_LOOPS + 1),
        base_cfg.clone().with_object_prior(false).with_bridge_loops(2),
        base_cfg.clone().with_predictive_fusion(false).with_bridge_loops(2),
    ] {
        assert!(bad.validate().is_err());
    }

    let loop_cfg = base_cfg.clone().with_bridge_loops(3);
    assert!(
        loop_cfg.validate().is_ok()
            && !base_cfg.same_architecture(&loop_cfg)
            && serde_json::to_string(&loop_cfg).unwrap().contains("\"bridge_loops\":3")
    );

    let (m1, m3) = (new_model(base_cfg, 7201), new_model(loop_cfg, 7201));
    assert_eq!(m1.num_parameters(), m3.num_parameters());
    let (loaded, loaded_meta) = roundtrip_omni_bytes(&m3, OdeSolver::Euler, 1, None);
    assert_eq!((loaded.config().bridge_loops, loaded_meta.model.bridge_loops), (3, 3));

    let mut rng = Rng::seed(7202);
    let (ctx, x_t, t0, tau) = (
        Tensor::randn([2, 6, 32, 32], 0.0, 0.4, &mut rng),
        Tensor::zeros([2, 3, 32, 32]),
        Tensor::zeros([2]),
        Tensor::zeros([2]),
    );
    let (act, mem) = (
        Tensor::from_slice(&[0u32, 1, 2, 3], [2, 2]).unwrap(),
        Tensor::randn([2, 8, 4, 4], 0.0, 0.2, &mut rng),
    );
    let _ng = no_grad();
    let pctx = m3.extract_perception_context(&ctx).unwrap();
    let eq1 = m1.refine_bridge_equilibrium(&pctx, &x_t, &ctx, &t0, &tau, &act, Some(&mem)).unwrap();
    let eq3 = m3.refine_bridge_equilibrium(&pctx, &x_t, &ctx, &t0, &tau, &act, Some(&mem)).unwrap();
    assert_eq!((eq1.loops_executed, eq3.loops_executed), (1, 3));
    for (a, b, lbl) in [
        (&eq3.neck.n3, &pctx.n3, "n3"),
        (&eq3.neck.n4, &pctx.n4, "n4"),
        (&eq3.neck.n5, &pctx.n5, "n5"),
        (&eq3.future_pyramid.f3, &eq1.future_pyramid.f3, "f3"),
    ] {
        assert_bits_eq(a, b, lbl);
    }
}

#[test]
fn bridge_loops_finite_difference_grad_check_and_iterative_refinement() {
    let mut rng = Rng::seed(7301);
    let model = perturbed_model(
        tiny_disc_cfg([32, 32], 3, 2, 4).with_memory_channels(4).with_bridge_loops(2),
        &mut rng,
    );
    model.train();

    let (ctx_in, x_t, t0, tau) = (
        Tensor::randn([1, 6, 32, 32], 0.0, 0.35, &mut rng),
        Tensor::zeros([1, 3, 32, 32]),
        Tensor::zeros([1]),
        Tensor::zeros([1]),
    );
    let (act, mem) =
        (Tensor::from_slice(&[1u32, 2], [1, 2]).unwrap(), Tensor::randn([1, 4, 4, 4], 0.0, 0.25, &mut rng));
    let base_ctx = {
        let _ng = no_grad();
        model.extract_perception_context(&ctx_in).unwrap()
    };
    let (eq1, eq2, eq3) = {
        let _ng = no_grad();
        let run = |k| {
            model
                .refine_bridge_equilibrium_with_loops(
                    &base_ctx,
                    &x_t,
                    &ctx_in,
                    &t0,
                    &tau,
                    &act,
                    Some(&mem),
                    k,
                )
                .unwrap()
        };
        (run(1), run(2), run(3))
    };
    assert!(
        max_and_mean_abs_diff(&eq2.neck.n3, &eq1.neck.n3).0 > 1e-4
            && max_and_mean_abs_diff(&eq3.neck.n3, &eq2.neck.n3).0 > 1e-5
    );

    let (head_eq, eq_out) = model.forward_vision_equilibrium(&ctx_in, &act, &tau, Some(&mem), true).unwrap();
    assert_eq!(eq_out.loops_executed, 2);
    assert_all_finite(&head_eq.box_raw, "head_eq.box_raw");
    assert_all_finite(&head_eq.cls_raw, "head_eq.cls_raw");

    let make_loss = |n3_leaf: &Tensor| -> Tensor {
        let mut pctx = base_ctx.clone();
        pctx.n3 = n3_leaf.clone();
        let eq = model
            .refine_bridge_equilibrium_with_loops(&pctx, &x_t, &ctx_in, &t0, &tau, &act, Some(&mem), 2)
            .unwrap();
        sq_mean_sum(&[&eq.neck.n3, &eq.neck.n4, &eq.neck.n5, &eq.future_pyramid.f3])
    };
    let n3_leaf = base_ctx.n3.detach().requires_grad_();
    let grads = make_loss(&n3_leaf).backward().unwrap();

    let mut targets: Vec<(&str, Tensor)> = vec![("input.n3", n3_leaf.clone())];
    for key in [
        "object_prior.spatial_proj.weight",
        "object_prior.cond_fc2.weight",
        "predictive_gate.p3.gamma",
        "predictive_gate.p3.gate_conv.weight",
        "future_adapter.film.proj.weight",
        "detect_head.cls.p3.out.weight",
    ] {
        targets.push((key, find_param(&model, key)));
    }
    let eps = 2e-3f32;
    for (name, param) in targets {
        let ana = to_cpu_f32(grads.get(&param).unwrap_or_else(|| panic!("missing grad {name}")));
        assert!(ana.iter().all(|v| v.is_finite()));
        let (idx, &g_ana) = ana.iter().enumerate().max_by(|a, b| a.1.abs().total_cmp(&b.1.abs())).unwrap();
        assert!(g_ana.abs() > 1e-6);
        let orig = to_cpu_f32(&param);
        let eval_at = |delta: f32| -> f32 {
            let mut v = orig.clone();
            v[idx] += delta;
            let _ng = no_grad();
            param.copy_from(&Tensor::from_slice(&v, param.dims()).unwrap()).unwrap();
            make_loss(&n3_leaf).to_vec::<f32>().unwrap()[0]
        };
        let (lp, lm) = (eval_at(eps), eval_at(-eps));
        {
            let _ng = no_grad();
            param.copy_from(&Tensor::from_slice(&orig, param.dims()).unwrap()).unwrap();
        }
        let g_num = (lp - lm) / (2.0 * eps);
        assert!(
            (g_ana - g_num).abs() <= 3e-2 * g_ana.abs().max(g_num.abs()) + 5e-4,
            "{name}[{idx}]: {g_ana} vs {g_num}"
        );
    }
}

#[test]
fn kalman_temporal_box_fusion_integrates_with_omni_dfl_head_and_rollout() {
    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 7401);
    let _ng = no_grad();
    let img = Tensor::randn([1, 3, 32, 32], 0.0, 0.5, &mut Rng::seed(7402)).clamp(-1.0, 1.0).unwrap();
    let (_, stds) = dfl_box_uncertainty(&model.forward_vision(&img).unwrap().0, 0).unwrap();
    assert!(!stds.is_empty());

    let obs_det = det_xyxy(8.0, 8.0, 20.0, 20.0, 0.35, 0);
    let pred_det = det_xyxy(10.0, 9.0, 22.0, 21.0, 0.85, 0);
    let cfg = KalmanBoxFusionConfig::default().with_tau_gate(CHI2_4DOF_99);
    let out = fuse_temporal_gaussian_boxes(
        &[GaussianBox::from_std(obs_det, stds[0], 1.5).unwrap()],
        &[GaussianBox::from_std(pred_det, [1.5; 4], 1.5).unwrap()],
        &cfg,
    )
    .unwrap();
    assert!(out.matched_count == 1 && matches!(out.boxes[0].source, TemporalFusionSource::Fused { .. }));

    let teleport = det_xyxy(200.0, 200.0, 212.0, 212.0, 0.92, 0);
    let out2 = fuse_temporal_detections(&[teleport], &[pred_det], Some(0.02), &cfg).unwrap();
    assert!(
        out2.matched_count == 0
            && out2.gated_out_count == 1
            && out2.detections().iter().any(|d| d.bbox == teleport.bbox)
    );
}

#[test]
fn omni_planner_qmc_sampling_backward_compat_and_continuous_cem_mppi() {
    let model = make_tiny_model(WorldActionConfig::Continuous { dim: 2 }, 2, 4, false, 7501);
    let space = cont_space(2, -1.0, 1.0);
    let frames = test_images(32, 32, &[3, 9]);
    let scfg = sample_euler(1, true);

    let base_pcfg = OmniPlannerConfig::new(PlannerConfig::cem(2, 8, 3, 2).with_seed(42), neural_obj())
        .with_nms(NmsConfig::default());
    assert!(!base_pcfg.qmc_sampling);
    assert_json_omits_and_roundtrips(&base_pcfg, &["qmc_sampling"]);

    for kind in [PlannerKind::Cem, PlannerKind::Mppi] {
        let cfg_mc = OmniPlannerConfig {
            planner: PlannerConfig { kind, ..base_pcfg.planner.clone() },
            qmc_sampling: false,
            ..base_pcfg.clone()
        };
        let cfg_qmc = cfg_mc.clone().with_qmc_sampling(true);
        let run = |c: OmniPlannerConfig| {
            OmniPlanner::new(model.clone_weights().unwrap(), scfg, space.clone(), c)
                .unwrap()
                .plan_from_context_frames(&frames)
                .unwrap()
        };
        let (r_mc1, r_mc2, r_qmc1, r_qmc2) =
            (run(cfg_mc.clone()), run(cfg_mc), run(cfg_qmc.clone()), run(cfg_qmc));
        assert!(r_mc1.best_action == r_mc2.best_action && r_qmc1.best_action == r_qmc2.best_action);
        assert!(
            r_qmc1.action_sequence.len() == 2
                && r_qmc1.expected_return.is_finite()
                && r_qmc1.imagined_steps == r_mc1.imagined_steps
        );
        let Action::Continuous(vals) = &r_qmc1.best_action else { panic!("expected continuous action") };
        assert!(vals.len() == 2 && vals.iter().all(|&v| v.is_finite() && (-1.0..=1.0).contains(&v)));
    }
}

#[test]
fn review_regressions_bridge_serde_ensemble_and_kalman_gating() {
    let mut bad_cfg = tiny_disc_cfg([32, 32], 3, 2, 4);
    bad_cfg.bridge_loops = 0;
    let bad_json = serde_json::to_string(&bad_cfg).unwrap();
    assert!(bad_json.contains("\"bridge_loops\":0"));
    let decoded: OmniModelConfig = serde_json::from_str(&bad_json).unwrap();
    assert!(decoded.bridge_loops == 0 && decoded.validate().is_err());

    let mut rng = Rng::seed(7601);
    let model = perturbed_model(
        tiny_disc_cfg([32, 32], 3, 2, 4)
            .with_object_prior(true)
            .with_predictive_fusion(true)
            .with_bridge_loops(2),
        &mut rng,
    );
    model.eval();
    let (ctx, act, z0, scfg) = (
        Tensor::randn([1, 6, 32, 32], 0.0, 0.4, &mut rng),
        Tensor::from_slice(&[1u32], [1]).unwrap(),
        Tensor::zeros([1, 3, 32, 32]),
        sample_euler(1, true),
    );
    let _ng = no_grad();
    let single = sample_next_frame_omni(&model, &ctx, &act, &z0, None, None, &scfg, true).unwrap();
    let ens = sample_next_frame_omni_ensemble(&model, &ctx, &act, None, None, &scfg, 1, 1, true).unwrap();
    assert_close(&ens.mean_frame, &single.frame, 1e-5, 1e-5, "ensemble K=1 bridge_loops=2 parity");

    let mk_g =
        |x1, y1, x2, y2, s| GaussianBox::from_std(det_xyxy(x1, y1, x2, y2, s, 0), [1.5; 4], 1.5).unwrap();
    let fused = fuse_temporal_gaussian_boxes(
        &[mk_g(10.5, 10.0, 22.5, 22.0, 0.90), mk_g(150.0, 150.0, 165.0, 165.0, 0.80)],
        &[mk_g(10.0, 10.0, 22.0, 22.0, 0.85)],
        &KalmanBoxFusionConfig::default().with_tau_gate(CHI2_4DOF_99),
    )
    .unwrap();
    assert!(fused.matched_count == 1 && fused.gated_out_count == 0);
    assert!(
        fused.boxes.iter().any(|b| matches!(
            b.source,
            TemporalFusionSource::ObservedOnly { obs_index: 1, gated_out: false }
        ))
    );

    for bad_score in [-5.0f32, 1.5, f32::INFINITY, f32::NAN] {
        let cal = CalibratedDetection {
            det: det_xyxy(0.0, 0.0, 10.0, 10.0, 0.5, 0),
            raw_score: 0.5,
            calibrated_score: bad_score,
            dfl_entropy: 0.1,
            box_std_px: [1.0; 4],
            ensemble_agreement: None,
            reliable: true,
        };
        assert!(GaussianBox::from_calibrated(&cal, 1.0).is_err());
    }
}
