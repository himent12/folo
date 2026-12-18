//! Integration tests for PR `omni/twolane-looped-kalman`:
//! 1. Two-lane batched opposite-noise GPU execution parity vs sequential antithetic rollouts.
//! 2. Looped bidirectional Perception ↔ Dynamics equilibrium bridge (`bridge_loops`), zero extra
//!    parameters, step-0 bit identity, `.folo` round-trip, and central finite-difference `grad_check`.
//! 3. Precision-weighted Gaussian information-filter temporal box fusion (`kalman_fusion`).
//! 4. Quasi-Monte-Carlo (randomized Halton) continuous action sampling in `OmniPlanner` (CEM/MPPI).

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad};
use folo_data::world::Action;
use folo_nn::Module;
use folo_vision::boxes::Xyxy;
use folo_vision::nms::{Detection, NmsConfig};
use folo_world::sampler::trajectory_midpoint;
use folo_world::{OdeSolver, PlannerConfig, PlannerKind, SampleConfig, WorldActionConfig};

use folo_omni::{
    CHI2_4DOF_99, CalibratedDetection, FoloOmniModel, GaussianBox, KalmanBoxFusionConfig, MAX_BRIDGE_LOOPS,
    OmniModelConfig, OmniPlanner, OmniPlannerConfig, OmniRolloutEngine, OmniScale, OmniWeightsMeta,
    TemporalFusionSource, dfl_box_uncertainty, fuse_temporal_detections, fuse_temporal_gaussian_boxes,
    load_omni_weights_from_bytes, sample_next_frame_omni, sample_next_frame_omni_ensemble,
    write_omni_weights_to_bytes,
};

use super::{
    assert_all_finite, assert_bits_eq, assert_close, clone_eval_on, cont_space, gpu, gpu_plan_lock,
    gpu_supports_f16, make_test_image, make_tiny_model, max_and_mean_abs_diff, neural_obj,
    perturb_zero_inits, tiny_disc_cfg, to_cpu_f32,
};

fn make_mem_gated_model(action: WorldActionConfig, seed: u64) -> FoloOmniModel {
    let mut rng = Rng::seed(seed);
    let cfg = OmniModelConfig::new(OmniScale::TinyTest, [32, 32], 3, 2, action)
        .with_class_names(vec!["actor".into(), "target".into(), "hazard".into()])
        .with_memory_channels(8)
        .with_memory_object_gating(true)
        .with_reward_done(true)
        .with_object_prior(true)
        .with_predictive_fusion(true);
    let model = FoloOmniModel::new(cfg, &mut rng).unwrap();
    perturb_zero_inits(&model, &mut rng);
    model.eval();
    model
}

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

                // Explicit sequential reference: two independent B=1 solves on +z0 and -z0 + midpoint.
                let pos =
                    sample_next_frame_omni(&m, &ctx, &act, &z0, Some(&mem), Some(&pctx), base_cfg, true)
                        .unwrap();
                let neg =
                    sample_next_frame_omni(&m, &ctx, &act, &z0_neg, Some(&mem), Some(&pctx), base_cfg, true)
                        .unwrap();
                let raw_ref = trajectory_midpoint(&pos.raw_frame, &neg.raw_frame).unwrap();
                let frame_ref = pair_cfg.finish_frame(raw_ref.clone(), &ctx, true).unwrap().0;
                let rew_ref =
                    trajectory_midpoint(pos.reward.as_ref().unwrap(), neg.reward.as_ref().unwrap()).unwrap();
                let done_ref =
                    trajectory_midpoint(pos.done_logits.as_ref().unwrap(), neg.done_logits.as_ref().unwrap())
                        .unwrap();
                let mem_ref =
                    trajectory_midpoint(pos.memory.as_ref().unwrap(), neg.memory.as_ref().unwrap()).unwrap();
                let (fp_p, fp_n, fp_got) = (
                    pos.future_pyramid.unwrap(),
                    neg.future_pyramid.unwrap(),
                    paired.future_pyramid.unwrap(),
                );
                let f3_ref = trajectory_midpoint(&fp_p.f3, &fp_n.f3).unwrap();
                let f4_ref = trajectory_midpoint(&fp_p.f4, &fp_n.f4).unwrap();
                let f5_ref = trajectory_midpoint(&fp_p.f5, &fp_n.f5).unwrap();

                let tag = format!("{dt_lbl}_{kind}_{name}");
                for (lbl, got, want) in [
                    ("raw", &paired.raw_frame, &raw_ref),
                    ("frame", &paired.frame, &frame_ref),
                    ("reward", paired.reward.as_ref().unwrap(), &rew_ref),
                    ("done", paired.done_logits.as_ref().unwrap(), &done_ref),
                    ("mem", paired.memory.as_ref().unwrap(), &mem_ref),
                    ("f3", &fp_got.f3, &f3_ref),
                    ("f4", &fp_got.f4, &f4_ref),
                    ("f5", &fp_got.f5, &f5_ref),
                ] {
                    let (max_d, _) = max_and_mean_abs_diff(got, want);
                    assert!(max_d <= tol, "{tag} {lbl}: max_abs_diff {max_d:.6e} > tol {tol:.6e}");
                }
            }
        }

        // Verify OmniRolloutEngine ForwardPlans replays with two-lane GPU antithetic.
        let scfg = SampleConfig::new(OdeSolver::Midpoint, 2).with_antithetic_mean(true);
        let frames = [make_test_image(32, 32, 5), make_test_image(32, 32, 19)];
        let mut planned = OmniRolloutEngine::new(clone_eval_on(&disc, dev, dt), scfg, 99).unwrap();
        let mut eager = OmniRolloutEngine::new(clone_eval_on(&disc, dev, dt), scfg, 99).unwrap();
        eager.set_plans_enabled(false);
        planned.reset_frames(&frames, Some(99)).unwrap();
        eager.reset_frames(&frames, Some(99)).unwrap();
        for step in 0..4u32 {
            let a = Action::Discrete(step % 4);
            let (sp, se) = (planned.step(&a).unwrap(), eager.step(&a).unwrap());
            assert_close(&sp.frame, &se.frame, tol, tol, &format!("{dt_lbl} plan frame step {step}"));
            assert_close(
                &sp.future_pyramid.unwrap().f3,
                &se.future_pyramid.unwrap().f3,
                tol,
                tol,
                &format!("{dt_lbl} plan f3 step {step}"),
            );
        }
        assert_eq!(planned.plan_replays(), 2, "{dt_lbl} refusal={:?}", planned.plan_refusal());
    }
}

#[test]
fn bridge_loops_config_serde_folo_io_zero_extra_params_and_step0_identity() {
    let base_cfg = tiny_disc_cfg([32, 32], 3, 2, 4).with_memory_channels(8);
    assert_eq!(base_cfg.bridge_loops, 1);

    // Omitted on serde when == 1, and legacy JSON without `bridge_loops` defaults to 1.
    let json_default = serde_json::to_string(&base_cfg).unwrap();
    assert!(
        !json_default.contains("bridge_loops"),
        "default bridge_loops=1 should be omitted: {json_default}"
    );
    let round_default: OmniModelConfig = serde_json::from_str(&json_default).unwrap();
    assert_eq!(round_default.bridge_loops, 1);

    // Validation bounds & prerequisites.
    assert!(base_cfg.clone().with_bridge_loops(0).validate().is_err());
    assert!(base_cfg.clone().with_bridge_loops(MAX_BRIDGE_LOOPS + 1).validate().is_err());
    assert!(base_cfg.clone().with_object_prior(false).with_bridge_loops(2).validate().is_err());
    assert!(base_cfg.clone().with_predictive_fusion(false).with_bridge_loops(2).validate().is_err());

    let loop_cfg = base_cfg.clone().with_bridge_loops(3);
    assert!(loop_cfg.validate().is_ok());
    assert!(!base_cfg.same_architecture(&loop_cfg));
    let json_loop = serde_json::to_string(&loop_cfg).unwrap();
    assert!(json_loop.contains("\"bridge_loops\":3"));

    // ZERO extra parameters and `.folo` spec-1 round-trip.
    let m1 = FoloOmniModel::new(base_cfg, &mut Rng::seed(7201)).unwrap();
    let m3 = FoloOmniModel::new(loop_cfg.clone(), &mut Rng::seed(7201)).unwrap();
    assert_eq!(m1.num_parameters(), m3.num_parameters(), "bridge_loops must add ZERO parameters");

    let meta = OmniWeightsMeta::new(loop_cfg, OdeSolver::Euler, 1, None).unwrap();
    let bytes = write_omni_weights_to_bytes(&m3, &meta, None).unwrap();
    let (loaded, loaded_meta) = load_omni_weights_from_bytes(bytes).unwrap();
    assert_eq!(loaded.config().bridge_loops, 3);
    assert_eq!(loaded_meta.model.bridge_loops, 3);

    // Exact step-0 identity at fresh init (gamma == 0, spatial_proj == 0, cond_fc2 == 0).
    let mut rng = Rng::seed(7202);
    let ctx = Tensor::randn([2, 6, 32, 32], 0.0, 0.4, &mut rng);
    let x_t = Tensor::zeros([2, 3, 32, 32]);
    let t0 = Tensor::zeros([2]);
    let tau = Tensor::zeros([2]);
    let act = Tensor::from_slice(&[0u32, 1, 2, 3], [2, 2]).unwrap();
    let mem = Tensor::randn([2, 8, 4, 4], 0.0, 0.2, &mut rng);
    let _ng = no_grad();
    let pctx = m3.extract_perception_context(&ctx).unwrap();
    let eq1 = m1.refine_bridge_equilibrium(&pctx, &x_t, &ctx, &t0, &tau, &act, Some(&mem)).unwrap();
    let eq3 = m3.refine_bridge_equilibrium(&pctx, &x_t, &ctx, &t0, &tau, &act, Some(&mem)).unwrap();
    assert_eq!(eq1.loops_executed, 1);
    assert_eq!(eq3.loops_executed, 3);
    assert_bits_eq(&eq3.neck.n3, &pctx.n3, "step-0 n3 bit identity");
    assert_bits_eq(&eq3.neck.n4, &pctx.n4, "step-0 n4 bit identity");
    assert_bits_eq(&eq3.neck.n5, &pctx.n5, "step-0 n5 bit identity");
    assert_bits_eq(&eq3.future_pyramid.f3, &eq1.future_pyramid.f3, "step-0 f3 bit identity");
}

#[test]
fn bridge_loops_finite_difference_grad_check_and_iterative_refinement() {
    let mut rng = Rng::seed(7301);
    let cfg = tiny_disc_cfg([32, 32], 3, 2, 4).with_memory_channels(4).with_bridge_loops(2);
    let model = FoloOmniModel::new(cfg, &mut rng).unwrap();
    perturb_zero_inits(&model, &mut rng);
    model.train();

    let ctx_in = Tensor::randn([1, 6, 32, 32], 0.0, 0.35, &mut rng);
    let x_t = Tensor::zeros([1, 3, 32, 32]);
    let t0 = Tensor::zeros([1]);
    let tau = Tensor::zeros([1]);
    let act = Tensor::from_slice(&[1u32, 2], [1, 2]).unwrap();
    let mem = Tensor::randn([1, 4, 4, 4], 0.0, 0.25, &mut rng);

    // Perturbed weights must make loops=2 and loops=3 genuinely refine features relative to loops=1.
    let base_ctx = {
        let _ng = no_grad();
        model.extract_perception_context(&ctx_in).unwrap()
    };
    let (eq1, eq2, eq3) = {
        let _ng = no_grad();
        (
            model
                .refine_bridge_equilibrium_with_loops(
                    &base_ctx,
                    &x_t,
                    &ctx_in,
                    &t0,
                    &tau,
                    &act,
                    Some(&mem),
                    1,
                )
                .unwrap(),
            model
                .refine_bridge_equilibrium_with_loops(
                    &base_ctx,
                    &x_t,
                    &ctx_in,
                    &t0,
                    &tau,
                    &act,
                    Some(&mem),
                    2,
                )
                .unwrap(),
            model
                .refine_bridge_equilibrium_with_loops(
                    &base_ctx,
                    &x_t,
                    &ctx_in,
                    &t0,
                    &tau,
                    &act,
                    Some(&mem),
                    3,
                )
                .unwrap(),
        )
    };
    assert!(max_and_mean_abs_diff(&eq2.neck.n3, &eq1.neck.n3).0 > 1e-4, "loops=2 should refine n3");
    assert!(max_and_mean_abs_diff(&eq3.neck.n3, &eq2.neck.n3).0 > 1e-5, "loops=3 should refine n3 further");

    // End-to-end forward_vision_equilibrium returns finite detections + refined bridge state.
    let (head_eq, eq_out) = model.forward_vision_equilibrium(&ctx_in, &act, &tau, Some(&mem), true).unwrap();
    assert_eq!(eq_out.loops_executed, 2);
    assert_all_finite(&head_eq.box_raw, "head_eq.box_raw");
    assert_all_finite(&head_eq.cls_raw, "head_eq.cls_raw");

    // Analytical autograd vs central finite-difference gradient check for bridge_loops = 2!
    let make_loss = |n3_leaf: &Tensor| -> Tensor {
        let mut pctx = base_ctx.clone();
        pctx.n3 = n3_leaf.clone();
        let eq = model
            .refine_bridge_equilibrium_with_loops(&pctx, &x_t, &ctx_in, &t0, &tau, &act, Some(&mem), 2)
            .unwrap();
        let l_n = eq
            .neck
            .n3
            .square()
            .unwrap()
            .mean_all()
            .unwrap()
            .add(&eq.neck.n4.square().unwrap().mean_all().unwrap())
            .unwrap()
            .add(&eq.neck.n5.square().unwrap().mean_all().unwrap())
            .unwrap();
        let l_f = eq.future_pyramid.f3.square().unwrap().mean_all().unwrap();
        l_n.add(&l_f).unwrap()
    };

    let n3_leaf = base_ctx.n3.detach().requires_grad_();
    let loss = make_loss(&n3_leaf);
    let grads = loss.backward().unwrap();

    // Check input `n3_leaf` and key bridge parameter tensors via central finite differences.
    let named = model.named_parameters();
    let targets: Vec<(&str, Tensor)> = [
        ("input.n3", n3_leaf.clone()),
        (
            "object_prior.spatial_proj.weight",
            named.iter().find(|(n, _)| n == "object_prior.spatial_proj.weight").unwrap().1.clone(),
        ),
        (
            "object_prior.cond_fc2.weight",
            named.iter().find(|(n, _)| n == "object_prior.cond_fc2.weight").unwrap().1.clone(),
        ),
        (
            "predictive_gate.p3.gamma",
            named.iter().find(|(n, _)| n == "predictive_gate.p3.gamma").unwrap().1.clone(),
        ),
        (
            "predictive_gate.p3.gate_conv.weight",
            named.iter().find(|(n, _)| n == "predictive_gate.p3.gate_conv.weight").unwrap().1.clone(),
        ),
        (
            "future_adapter.film.proj.weight",
            named.iter().find(|(n, _)| n == "future_adapter.film.proj.weight").unwrap().1.clone(),
        ),
        (
            "detect_head.cls.p3.out.weight",
            named.iter().find(|(n, _)| n == "detect_head.cls.p3.out.weight").unwrap().1.clone(),
        ),
    ]
    .into_iter()
    .collect();

    let eps = 2e-3f32;
    for (name, param) in targets {
        let ana = to_cpu_f32(grads.get(&param).unwrap_or_else(|| panic!("missing grad for {name}")));
        assert!(ana.iter().all(|v| v.is_finite()), "{name}: non-finite analytic grad");
        // Probe the element with largest analytic gradient magnitude for high SNR finite-diff check.
        let (idx, &g_ana) = ana.iter().enumerate().max_by(|a, b| a.1.abs().total_cmp(&b.1.abs())).unwrap();
        assert!(g_ana.abs() > 1e-6, "{name}: expected non-zero gradient through looped bridge, got {g_ana}");

        let orig = to_cpu_f32(&param);
        let mut plus = orig.clone();
        plus[idx] += eps;
        let mut minus = orig.clone();
        minus[idx] -= eps;

        let eval_at = |vals: &[f32]| -> f32 {
            let _ng = no_grad();
            param.copy_from(&Tensor::from_slice(vals, param.dims()).unwrap()).unwrap();
            make_loss(&n3_leaf).to_vec::<f32>().unwrap()[0]
        };
        let lp = eval_at(&plus);
        let lm = eval_at(&minus);
        {
            let _ng = no_grad();
            param.copy_from(&Tensor::from_slice(&orig, param.dims()).unwrap()).unwrap();
        }
        let g_num = (lp - lm) / (2.0 * eps);
        let err = (g_ana - g_num).abs();
        let tol = 3e-2 * g_ana.abs().max(g_num.abs()) + 5e-4;
        assert!(
            err <= tol,
            "finite-diff grad mismatch for {name}[{idx}]: analytic={g_ana:.6e} numeric={g_num:.6e} err={err:.6e} > tol={tol:.6e}"
        );
    }
}

#[test]
fn kalman_temporal_box_fusion_integrates_with_omni_dfl_head_and_rollout() {
    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 7401);
    let _ng = no_grad();
    let img = Tensor::randn([1, 3, 32, 32], 0.0, 0.5, &mut Rng::seed(7402)).clamp(-1.0, 1.0).unwrap();
    let (head, _, _) = model.forward_vision(&img).unwrap();
    let (_, stds) = dfl_box_uncertainty(&head, 0).unwrap();
    assert!(!stds.is_empty());

    // Pair DFL spread from real OmniDetectHead with an anticipated FuturePyramid detection.
    let obs_det = Detection { bbox: Xyxy::new(8.0, 8.0, 20.0, 20.0), score: 0.35, class: 0 };
    let pred_det = Detection { bbox: Xyxy::new(10.0, 9.0, 22.0, 21.0), score: 0.85, class: 0 };
    let obs_g = GaussianBox::from_std(obs_det, stds[0], 1.5).unwrap();
    let pred_g = GaussianBox::from_std(pred_det, [1.5; 4], 1.5).unwrap();
    let cfg = KalmanBoxFusionConfig::default().with_tau_gate(CHI2_4DOF_99);
    let out = fuse_temporal_gaussian_boxes(&[obs_g], &[pred_g], &cfg).unwrap();
    assert_eq!(out.matched_count, 1);
    assert!(matches!(out.boxes[0].source, TemporalFusionSource::Fused { .. }));

    // Also verify plain detection API with teleport outlier rejection.
    let teleport = Detection { bbox: Xyxy::new(200.0, 200.0, 212.0, 212.0), score: 0.92, class: 0 };
    let out2 = fuse_temporal_detections(&[teleport], &[pred_det], Some(0.02), &cfg).unwrap();
    assert_eq!(out2.matched_count, 0);
    assert_eq!(out2.gated_out_count, 1);
    assert!(out2.detections().iter().any(|d| d.bbox == teleport.bbox));
}

#[test]
fn omni_planner_qmc_sampling_backward_compat_and_continuous_cem_mppi() {
    let model = make_tiny_model(WorldActionConfig::Continuous { dim: 2 }, 2, 4, false, 7501);
    let space = cont_space(2, -1.0, 1.0);
    let frames = [make_test_image(32, 32, 3), make_test_image(32, 32, 9)];
    let scfg = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);

    // Default config omits `qmc_sampling` on serde and defaults to false on legacy JSON.
    let base_pcfg = OmniPlannerConfig::new(
        PlannerConfig {
            kind: PlannerKind::Cem,
            horizon: 2,
            num_samples: 8,
            num_elites: 3,
            iterations: 2,
            seed: 42,
            ..PlannerConfig::default()
        },
        neural_obj(),
    )
    .with_nms(NmsConfig::default());
    assert!(!base_pcfg.qmc_sampling);
    let json = serde_json::to_string(&base_pcfg).unwrap();
    assert!(!json.contains("qmc_sampling"), "default qmc_sampling=false must be omitted: {json}");
    let round: OmniPlannerConfig = serde_json::from_str(&json).unwrap();
    assert!(!round.qmc_sampling);

    // Run both CEM and MPPI with `qmc_sampling = false` (deterministic baseline) and `true` (Halton QMC).
    for kind in [PlannerKind::Cem, PlannerKind::Mppi] {
        let cfg_mc = OmniPlannerConfig {
            planner: PlannerConfig { kind, ..base_pcfg.planner.clone() },
            qmc_sampling: false,
            ..base_pcfg.clone()
        };
        let cfg_qmc = cfg_mc.clone().with_qmc_sampling(true);

        let mut p_mc1 =
            OmniPlanner::new(model.clone_weights().unwrap(), scfg, space.clone(), cfg_mc.clone()).unwrap();
        let mut p_mc2 =
            OmniPlanner::new(model.clone_weights().unwrap(), scfg, space.clone(), cfg_mc).unwrap();
        let mut p_qmc1 =
            OmniPlanner::new(model.clone_weights().unwrap(), scfg, space.clone(), cfg_qmc.clone()).unwrap();
        let mut p_qmc2 =
            OmniPlanner::new(model.clone_weights().unwrap(), scfg, space.clone(), cfg_qmc).unwrap();

        let r_mc1 = p_mc1.plan_from_context_frames(&frames).unwrap();
        let r_mc2 = p_mc2.plan_from_context_frames(&frames).unwrap();
        let r_qmc1 = p_qmc1.plan_from_context_frames(&frames).unwrap();
        let r_qmc2 = p_qmc2.plan_from_context_frames(&frames).unwrap();

        assert_eq!(r_mc1.best_action, r_mc2.best_action, "{kind:?} MC determinism");
        assert_eq!(r_qmc1.best_action, r_qmc2.best_action, "{kind:?} QMC determinism");
        assert_eq!(r_qmc1.action_sequence.len(), 2);
        assert!(r_qmc1.expected_return.is_finite());
        assert_eq!(r_qmc1.imagined_steps, r_mc1.imagined_steps, "{kind:?} same rollout budget");
        if let Action::Continuous(vals) = &r_qmc1.best_action {
            assert_eq!(vals.len(), 2);
            assert!(vals.iter().all(|&v| v.is_finite() && (-1.0..=1.0).contains(&v)));
        } else {
            panic!("expected continuous action");
        }
    }
}

#[test]
fn review_regressions_bridge_serde_ensemble_and_kalman_gating() {
    // 1. `bridge_loops == 0` must survive JSON round-trip and still fail validation.
    let mut bad_cfg = tiny_disc_cfg([32, 32], 3, 2, 4);
    bad_cfg.bridge_loops = 0;
    let bad_json = serde_json::to_string(&bad_cfg).unwrap();
    assert!(bad_json.contains("\"bridge_loops\":0"), "bridge_loops=0 must not be omitted: {bad_json}");
    let decoded: OmniModelConfig = serde_json::from_str(&bad_json).unwrap();
    assert_eq!(decoded.bridge_loops, 0);
    assert!(decoded.validate().is_err());

    // 2. `sample_next_frame_omni_ensemble` (K=1, deterministic) must match `sample_next_frame_omni`
    //    when `bridge_loops > 1`.
    let mut rng = Rng::seed(7601);
    let cfg = tiny_disc_cfg([32, 32], 3, 2, 4)
        .with_object_prior(true)
        .with_predictive_fusion(true)
        .with_bridge_loops(2);
    let model = FoloOmniModel::new(cfg, &mut rng).unwrap();
    perturb_zero_inits(&model, &mut rng);
    model.eval();
    let ctx = Tensor::randn([1, 6, 32, 32], 0.0, 0.4, &mut rng);
    let act = Tensor::from_slice(&[1u32], [1]).unwrap();
    let z0 = Tensor::zeros([1, 3, 32, 32]);
    let scfg = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
    let _ng = no_grad();
    let single = sample_next_frame_omni(&model, &ctx, &act, &z0, None, None, &scfg, true).unwrap();
    let ens = sample_next_frame_omni_ensemble(&model, &ctx, &act, None, None, &scfg, 1, 1, true).unwrap();
    assert_close(&ens.mean_frame, &single.frame, 1e-5, 1e-5, "ensemble K=1 bridge_loops=2 parity");

    // 3. Unmatched same-class observation when all same-class priors are matched to other objects
    //    must report `gated_out: false` and `gated_out_count == 0`.
    let pred = GaussianBox::from_std(
        Detection { bbox: Xyxy::new(10.0, 10.0, 22.0, 22.0), score: 0.85, class: 0 },
        [1.5; 4],
        1.5,
    )
    .unwrap();
    let obs_match = GaussianBox::from_std(
        Detection { bbox: Xyxy::new(10.5, 10.0, 22.5, 22.0), score: 0.90, class: 0 },
        [1.5; 4],
        1.5,
    )
    .unwrap();
    let obs_new = GaussianBox::from_std(
        Detection { bbox: Xyxy::new(150.0, 150.0, 165.0, 165.0), score: 0.80, class: 0 },
        [1.5; 4],
        1.5,
    )
    .unwrap();
    let kcfg = KalmanBoxFusionConfig::default().with_tau_gate(CHI2_4DOF_99);
    let fused = fuse_temporal_gaussian_boxes(&[obs_match, obs_new], &[pred], &kcfg).unwrap();
    assert_eq!(fused.matched_count, 1);
    assert_eq!(fused.gated_out_count, 0, "new same-class obs must not be counted as gated out");
    assert!(
        fused.boxes.iter().any(|b| matches!(
            b.source,
            TemporalFusionSource::ObservedOnly { obs_index: 1, gated_out: false }
        ))
    );

    // 4. `GaussianBox::from_calibrated` rejects out-of-range or non-finite `calibrated_score`.
    for bad_score in [-5.0f32, 1.5, f32::INFINITY, f32::NAN] {
        let cal = CalibratedDetection {
            det: Detection { bbox: Xyxy::new(0.0, 0.0, 10.0, 10.0), score: 0.5, class: 0 },
            raw_score: 0.5,
            calibrated_score: bad_score,
            dfl_entropy: 0.1,
            box_std_px: [1.0; 4],
            ensemble_agreement: None,
            reliable: true,
        };
        assert!(
            GaussianBox::from_calibrated(&cal, 1.0).is_err(),
            "expected error for calibrated_score={bad_score}"
        );
    }
}
