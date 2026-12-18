//! Integration tests for Wave 2B fused WGSL kernel wiring (`group_norm_film_act` &
//! `qk_rmsnorm_rope2d`) and opt-in PR #1208 frontier layers (`bridge_step_mod` & `diff_attn`).

use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{DType, Tensor, no_grad};
use folo_data::world::Action;
use folo_nn::Module;
use folo_nn::optim::{AdamW, GradAccumulator, MuSgd, Optimizer, StandardGroups};
use folo_world::sampler::trajectory_midpoint;
use folo_world::{OdeSolver, SampleConfig, WorldActionConfig};

use folo_omni::{
    FoloOmniModel, OmniModelConfig, OmniRolloutEngine, OmniScale, OmniWeightsMeta, fused_omni_ops_enabled,
    load_omni_weights_from_bytes, sample_next_frame_omni, set_fused_omni_ops_enabled,
    write_omni_weights_to_bytes,
};

use super::{
    assert_all_finite, assert_bits_eq, assert_close, clone_eval_on, gpu, gpu_plan_lock, gpu_supports_f16,
    make_test_image, max_and_mean_abs_diff, perturb_zero_inits, tiny_disc_cfg, to_cpu_f32,
};

struct FusedOpsGuard(bool);

impl FusedOpsGuard {
    fn set(on: bool) -> Self {
        Self(set_fused_omni_ops_enabled(on))
    }
}

impl Drop for FusedOpsGuard {
    fn drop(&mut self) {
        set_fused_omni_ops_enabled(self.0);
    }
}

fn perturb_all_frontier_inits(model: &FoloOmniModel, rng: &mut Rng) {
    perturb_zero_inits(model, rng);
    let _ng = no_grad();
    for (name, p) in model.named_parameters() {
        if name.starts_with("bridge_step_mod.") && name.contains(".proj.") {
            p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.08, rng)).unwrap();
        }
    }
}

#[test]
fn fused_wgsl_parity_single_twolane_diff_attn_and_forward_plans_gpu() {
    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    let _ng = no_grad();

    let mut rng = Rng::seed(8101);
    let ctx_cpu = Tensor::randn([1, 6, 32, 32], 0.0, 0.35, &mut rng).clamp(-1.0, 1.0).unwrap();
    let z0_cpu = Tensor::randn([1, 3, 32, 32], 0.0, 0.65, &mut rng);
    let mem_cpu = Tensor::randn([1, 8, 4, 4], 0.0, 0.25, &mut rng);
    let act_cpu = Tensor::from_slice(&[0u32, 2], [1, 2]).unwrap();

    for diff_attn in [false, true] {
        let cfg = tiny_disc_cfg([32, 32], 3, 2, 4)
            .with_memory_channels(8)
            .with_memory_object_gating(true)
            .with_diff_attn(diff_attn);
        let base = FoloOmniModel::new(cfg, &mut Rng::seed(8102 + diff_attn as u64)).unwrap();
        perturb_zero_inits(&base, &mut Rng::seed(8105));
        base.eval();

        for (dt_lbl, dt, tol_single, tol_ode) in
            [("f32", DType::F32, 2e-4f32, 2e-4f32), ("f16", DType::F16, 1.5e-2f32, 1e-1f32)]
        {
            if dt == DType::F16 && !gpu_supports_f16(dev) {
                continue;
            }
            let model = clone_eval_on(&base, dev, dt);
            let ctx = ctx_cpu.to_dtype(dt).unwrap().to_device(dev).unwrap();
            let z0 = z0_cpu.to_dtype(dt).unwrap().to_device(dev).unwrap();
            let mem = mem_cpu.to_dtype(dt).unwrap().to_device(dev).unwrap();
            let act = act_cpu.to_device(dev).unwrap();
            let t0 =
                Tensor::from_slice(&[0.25f32], [1]).unwrap().to_dtype(dt).unwrap().to_device(dev).unwrap();
            let tau0 = Tensor::zeros([1]).to_dtype(dt).unwrap().to_device(dev).unwrap();

            // 1. Perception + single-pass velocity + Midpoint x2 (4 UNet evals) parity: fused vs unfused.
            let (pctx_u, vel_u, out_s_u, out_a_u, dispatches_u) = {
                let _g = FusedOpsGuard::set(false);
                assert!(!fused_omni_ops_enabled());
                let pctx = model.extract_perception_context(&ctx).unwrap();
                let vel = model
                    .predict_velocity_omni(&z0, &ctx, &t0, &tau0, &act, Some(&mem), Some(&pctx), true)
                    .unwrap();
                let scfg = SampleConfig::new(OdeSolver::Midpoint, 2);
                let gctx = folo_gpu::context_for(dev).unwrap();
                gctx.trace_begin();
                let s = sample_next_frame_omni(&model, &ctx, &act, &z0, Some(&mem), Some(&pctx), &scfg, true)
                    .unwrap();
                let n_disp = gctx.trace_end().len();
                let acfg = scfg.with_antithetic_mean(true);
                let a = sample_next_frame_omni(&model, &ctx, &act, &z0, Some(&mem), Some(&pctx), &acfg, true)
                    .unwrap();
                (pctx, vel, s, a, n_disp)
            };
            let (pctx_f, vel_f, out_s_f, out_a_f, dispatches_f) = {
                let _g = FusedOpsGuard::set(true);
                assert!(fused_omni_ops_enabled());
                let pctx = model.extract_perception_context(&ctx).unwrap();
                let vel = model
                    .predict_velocity_omni(&z0, &ctx, &t0, &tau0, &act, Some(&mem), Some(&pctx), true)
                    .unwrap();
                let scfg = SampleConfig::new(OdeSolver::Midpoint, 2);
                let gctx = folo_gpu::context_for(dev).unwrap();
                gctx.trace_begin();
                let s = sample_next_frame_omni(&model, &ctx, &act, &z0, Some(&mem), Some(&pctx), &scfg, true)
                    .unwrap();
                let n_disp = gctx.trace_end().len();
                let acfg = scfg.with_antithetic_mean(true);
                let a = sample_next_frame_omni(&model, &ctx, &act, &z0, Some(&mem), Some(&pctx), &acfg, true)
                    .unwrap();
                (pctx, vel, s, a, n_disp)
            };
            let tag = format!("diff={diff_attn}_{dt_lbl}");
            assert_close(&pctx_f.n3, &pctx_u.n3, tol_single, tol_single, &format!("{tag} n3"));
            assert_close(
                &vel_f.velocity,
                &vel_u.velocity,
                tol_single,
                tol_single,
                &format!("{tag} velocity"),
            );
            for (lbl, got, want) in [
                ("single frame", &out_s_f.frame, &out_s_u.frame),
                ("single raw", &out_s_f.raw_frame, &out_s_u.raw_frame),
                ("single reward", out_s_f.reward.as_ref().unwrap(), out_s_u.reward.as_ref().unwrap()),
                ("single done", out_s_f.done_logits.as_ref().unwrap(), out_s_u.done_logits.as_ref().unwrap()),
                ("single mem", out_s_f.memory.as_ref().unwrap(), out_s_u.memory.as_ref().unwrap()),
                (
                    "single f3",
                    &out_s_f.future_pyramid.as_ref().unwrap().f3,
                    &out_s_u.future_pyramid.as_ref().unwrap().f3,
                ),
                ("anti frame", &out_a_f.frame, &out_a_u.frame),
                ("anti raw", &out_a_f.raw_frame, &out_a_u.raw_frame),
                ("anti reward", out_a_f.reward.as_ref().unwrap(), out_a_u.reward.as_ref().unwrap()),
                ("anti mem", out_a_f.memory.as_ref().unwrap(), out_a_u.memory.as_ref().unwrap()),
                (
                    "anti f3",
                    &out_a_f.future_pyramid.as_ref().unwrap().f3,
                    &out_a_u.future_pyramid.as_ref().unwrap().f3,
                ),
            ] {
                assert_close(got, want, tol_ode, tol_ode, &format!("{tag} {lbl}"));
                let (_, mean_d) = max_and_mean_abs_diff(got, want);
                let mean_tol = tol_ode * 0.25;
                assert!(mean_d <= mean_tol, "{tag} {lbl}: mean_abs_diff {mean_d:.6e} > tol {mean_tol:.6e}");
            }

            // Fused qk_rmsnorm_rope2d cuts dispatches in DiffMultiHeadAttention (2 fewer per layer per ODE eval).
            if diff_attn {
                assert!(
                    dispatches_f < dispatches_u,
                    "{tag}: expected fused qk_rmsnorm_rope2d to reduce dispatches ({dispatches_f} vs {dispatches_u})"
                );
            } else {
                assert!(
                    dispatches_f <= dispatches_u,
                    "{tag}: expected fused adagn_act dispatches ({dispatches_f}) <= unfused ({dispatches_u})"
                );
            }

            // 2. Two-lane antithetic parity against sequential (+z0, -z0) + trajectory_midpoint under fused ops.
            {
                let _g = FusedOpsGuard::set(true);
                let scfg = SampleConfig::new(OdeSolver::Midpoint, 2);
                let neg = sample_next_frame_omni(
                    &model,
                    &ctx,
                    &act,
                    &z0.mul_scalar(-1.0).unwrap(),
                    Some(&mem),
                    Some(&pctx_f),
                    &scfg,
                    true,
                )
                .unwrap();
                let raw_ref = trajectory_midpoint(&out_s_f.raw_frame, &neg.raw_frame).unwrap();
                let (d_anti, _) = max_and_mean_abs_diff(&out_a_f.raw_frame, &raw_ref);
                assert!(
                    d_anti <= tol_single,
                    "{tag} antithetic vs sequential: {d_anti:.6e} > {tol_single:.6e}"
                );
            }

            // 3. ForwardPlans bit-identical replay with fused WGSL ops enabled (both single and two-lane).
            {
                let _g = FusedOpsGuard::set(true);
                let frames = [make_test_image(32, 32, 7), make_test_image(32, 32, 19)];
                for &anti in &[false, true] {
                    let scfg = SampleConfig::new(OdeSolver::Euler, 2).with_antithetic_mean(anti);
                    let mut planned =
                        OmniRolloutEngine::new(clone_eval_on(&base, dev, dt), scfg, 77).unwrap();
                    let mut eager = OmniRolloutEngine::new(clone_eval_on(&base, dev, dt), scfg, 77).unwrap();
                    eager.set_plans_enabled(false);
                    planned.reset_frames(&frames, Some(77)).unwrap();
                    eager.reset_frames(&frames, Some(77)).unwrap();
                    for step in 0..4u32 {
                        let a = Action::Discrete(step % 4);
                        let (sp, se) = (planned.step(&a).unwrap(), eager.step(&a).unwrap());
                        assert_bits_eq(
                            &sp.frame,
                            &se.frame,
                            &format!("{tag} anti={anti} plan frame step {step}"),
                        );
                    }
                    assert_eq!(
                        planned.plan_replays(),
                        2,
                        "{tag} anti={anti} refusal={:?}",
                        planned.plan_refusal()
                    );
                }
            }
        }
    }
}

#[test]
fn bridge_step_mod_serde_folo_io_identity_grads_optim_and_gpu_parity() {
    let base_cfg = tiny_disc_cfg([32, 32], 3, 2, 4).with_memory_channels(4);
    assert!(!base_cfg.bridge_step_mod);

    // Default JSON omits `bridge_step_mod` for 100% backward compatibility.
    let json_default = serde_json::to_string(&base_cfg).unwrap();
    assert!(
        !json_default.contains("bridge_step_mod"),
        "default JSON must omit bridge_step_mod: {json_default}"
    );
    let parsed: OmniModelConfig = serde_json::from_str(&json_default).unwrap();
    assert!(!parsed.bridge_step_mod);

    // Validation requires `bridge_loops > 1`.
    assert!(base_cfg.clone().with_bridge_step_mod(true).validate().is_err());

    let loop_cfg = base_cfg.clone().with_bridge_loops(3);
    let mod_cfg = loop_cfg.clone().with_bridge_step_mod(true);
    assert!(mod_cfg.validate().is_ok());
    assert!(!loop_cfg.same_architecture(&mod_cfg));
    assert!(serde_json::to_string(&mod_cfg).unwrap().contains("\"bridge_step_mod\":true"));

    // Zero-init identity at step 0: identical bit-for-bit outputs to unmodulated bridge_loops=3.
    let m_loop = FoloOmniModel::new(loop_cfg, &mut Rng::seed(8201)).unwrap();
    let m_mod = FoloOmniModel::new(mod_cfg.clone(), &mut Rng::seed(8201)).unwrap();
    assert!(m_mod.bridge_step_mod.is_some());
    assert!(m_mod.num_parameters() > m_loop.num_parameters());

    let mut rng = Rng::seed(8202);
    let ctx = Tensor::randn([1, 6, 32, 32], 0.0, 0.35, &mut rng);
    let x_t = Tensor::zeros([1, 3, 32, 32]);
    let t0 = Tensor::zeros([1]);
    let tau = Tensor::zeros([1]);
    let act = Tensor::from_slice(&[0u32, 1], [1, 2]).unwrap();
    let mem = Tensor::randn([1, 4, 4, 4], 0.0, 0.2, &mut rng);
    {
        let _ng = no_grad();
        let pctx = m_mod.extract_perception_context(&ctx).unwrap();
        let eq = m_mod.refine_bridge_equilibrium(&pctx, &x_t, &ctx, &t0, &tau, &act, Some(&mem)).unwrap();
        assert_eq!(eq.loops_executed, 3);
        assert_bits_eq(&eq.neck.n3, &pctx.n3, "bridge_step_mod step-0 n3 bit identity");
        assert_bits_eq(&eq.neck.n4, &pctx.n4, "bridge_step_mod step-0 n4 bit identity");
        assert_bits_eq(&eq.neck.n5, &pctx.n5, "bridge_step_mod step-0 n5 bit identity");
    }

    // Perturb weights -> loops genuinely differ and `.folo` byte round-trip is bit-exact.
    perturb_all_frontier_inits(&m_mod, &mut rng);
    let meta = OmniWeightsMeta::new(mod_cfg, OdeSolver::Euler, 1, None).unwrap();
    let bytes = write_omni_weights_to_bytes(&m_mod, &meta, None).unwrap();
    let (loaded, loaded_meta) = load_omni_weights_from_bytes(bytes).unwrap();
    assert!(loaded.config().bridge_step_mod && loaded_meta.model.bridge_step_mod);
    let eq_orig = {
        let _ng = no_grad();
        let pctx = m_mod.extract_perception_context(&ctx).unwrap();
        m_mod.refine_bridge_equilibrium(&pctx, &x_t, &ctx, &t0, &tau, &act, Some(&mem)).unwrap()
    };
    let eq_loaded = {
        let _ng = no_grad();
        let pctx = loaded.extract_perception_context(&ctx).unwrap();
        loaded.refine_bridge_equilibrium(&pctx, &x_t, &ctx, &t0, &tau, &act, Some(&mem)).unwrap()
    };
    assert_bits_eq(&eq_orig.neck.n3, &eq_loaded.neck.n3, "bridge_step_mod .folo round-trip n3");

    // Autograd gradients + StandardGroups + MuSgd / AdamW step.
    m_mod.train();
    let pctx = m_mod.extract_perception_context(&ctx).unwrap();
    let eq_g = m_mod.refine_bridge_equilibrium(&pctx, &x_t, &ctx, &t0, &tau, &act, Some(&mem)).unwrap();
    let loss = eq_g
        .neck
        .n3
        .square()
        .unwrap()
        .mean_all()
        .unwrap()
        .add(&eq_g.neck.n4.square().unwrap().mean_all().unwrap())
        .unwrap()
        .add(&eq_g.neck.n5.square().unwrap().mean_all().unwrap())
        .unwrap();
    let grads = loss.backward().unwrap();
    let mut mod_param_count = 0usize;
    for (name, p) in m_mod.named_parameters() {
        if name.starts_with("bridge_step_mod.") {
            let g = grads.get(&p).unwrap_or_else(|| panic!("missing grad for {name}"));
            assert_all_finite(g, &name);
            assert!(to_cpu_f32(g).iter().any(|v| v.abs() > 0.0), "zero grad for {name}");
            mod_param_count += 1;
        }
    }
    assert_eq!(mod_param_count, 9, "expected 3 scales x 3 params in BridgeStepModulator");

    // Verify finite-difference grad_check through BridgeStepModulator::modulate_neck.
    let sm = m_mod.bridge_step_mod.as_ref().unwrap();
    let n3_in = Tensor::randn([1, 48, 4, 4], 0.0, 0.4, &mut rng);
    let opts = GradCheck { eps: 1e-3, atol: 3e-3, rtol: 2e-2, max_checks: 16, seed: 8209 };
    grad_check_with(
        |vs| {
            sm.n3
                .modulate_4d(&vs[0], 1)
                .map_err(|e| folo_core::Error::InvalidArgument { op: "gc", msg: e.to_string() })
        },
        std::slice::from_ref(&n3_in),
        &opts,
    )
    .unwrap();

    // StandardGroups + MuSgd & AdamW step cleanly.
    let mut acc = GradAccumulator::new(&m_mod.parameters());
    acc.add(&grads).unwrap();
    let mut musgd = MuSgd::new(StandardGroups::from_module(&m_mod).into_groups(1e-3, 0.9, 1e-2)).unwrap();
    musgd.step(&acc).unwrap();
    let mut adamw = AdamW::new(StandardGroups::from_module(&m_mod).into_groups(1e-3, 0.9, 1e-2)).unwrap();
    adamw.step(&acc).unwrap();

    // CPU vs GPU parity.
    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    let _ng = no_grad();
    let m_gpu = clone_eval_on(&loaded, dev, DType::F32);
    let ctx_g = ctx.to_device(dev).unwrap();
    let x_g = x_t.to_device(dev).unwrap();
    let t_g = t0.to_device(dev).unwrap();
    let tau_g = tau.to_device(dev).unwrap();
    let act_g = act.to_device(dev).unwrap();
    let mem_g = mem.to_device(dev).unwrap();
    let pctx_g = m_gpu.extract_perception_context(&ctx_g).unwrap();
    let eq_gpu =
        m_gpu.refine_bridge_equilibrium(&pctx_g, &x_g, &ctx_g, &t_g, &tau_g, &act_g, Some(&mem_g)).unwrap();
    assert_close(&eq_gpu.neck.n3, &eq_loaded.neck.n3, 2e-4, 2e-4, "bridge_step_mod cpu vs gpu n3");
}

#[test]
fn diff_attn_serde_folo_io_windowed_grads_standard_groups_and_gpu_parity() {
    let base_cfg = tiny_disc_cfg([32, 32], 3, 2, 4).with_memory_channels(4);
    assert!(!base_cfg.diff_attn);

    // Default JSON omits `diff_attn` for 100% backward compatibility.
    let json_default = serde_json::to_string(&base_cfg).unwrap();
    assert!(!json_default.contains("diff_attn"), "default JSON must omit diff_attn: {json_default}");
    let parsed: OmniModelConfig = serde_json::from_str(&json_default).unwrap();
    assert!(!parsed.diff_attn);

    // Validate all four scales support `diff_attn`.
    for scale in OmniScale::ALL {
        let c = OmniModelConfig::new(scale, [64, 64], 3, 2, WorldActionConfig::Discrete { num_actions: 4 })
            .with_diff_attn(true);
        c.validate().unwrap_or_else(|e| panic!("scale {scale} diff_attn validate failed: {e}"));
    }

    let diff_cfg = base_cfg.clone().with_diff_attn(true);
    assert!(!base_cfg.same_architecture(&diff_cfg));
    assert!(serde_json::to_string(&diff_cfg).unwrap().contains("\"diff_attn\":true"));

    let mut rng = Rng::seed(8301);
    let model = FoloOmniModel::new(diff_cfg.clone(), &mut rng).unwrap();
    perturb_zero_inits(&model, &mut rng);

    // StandardGroups puts DiffMultiHeadAttention `lambda_*`, `q_norm`, `k_norm`, `subln` in `bn` (no decay).
    let sg = StandardGroups::from_module(&model);
    let bn_names: Vec<&str> = sg.bn.iter().map(|(n, _)| n.as_str()).collect();
    for expected in [
        "dynamics.mid.attn.0.attn.lambda_q1",
        "dynamics.mid.attn.0.attn.lambda_k1",
        "dynamics.mid.attn.0.attn.lambda_q2",
        "dynamics.mid.attn.0.attn.lambda_k2",
        "dynamics.mid.attn.0.attn.subln.weight",
    ] {
        assert!(bn_names.contains(&expected), "expected `{expected}` in StandardGroups.bn, got {bn_names:?}");
    }

    // `.folo` byte round-trip (including diff_attn sentinel validation).
    let meta = OmniWeightsMeta::new(diff_cfg, OdeSolver::Euler, 1, None).unwrap();
    let bytes = write_omni_weights_to_bytes(&model, &meta, None).unwrap();
    let (loaded, loaded_meta) = load_omni_weights_from_bytes(bytes).unwrap();
    assert!(loaded.config().diff_attn && loaded_meta.model.diff_attn);

    let x_t = Tensor::randn([1, 3, 32, 32], 0.0, 0.5, &mut rng);
    let ctx = Tensor::randn([1, 6, 32, 32], 0.0, 0.35, &mut rng);
    let t = Tensor::from_slice(&[0.25f32], [1]).unwrap();
    let tau = Tensor::zeros([1]);
    let act = Tensor::from_slice(&[1u32, 2], [1, 2]).unwrap();
    let mem = Tensor::randn([1, 4, 4, 4], 0.0, 0.2, &mut rng);

    let out_orig = {
        let _ng = no_grad();
        model.predict_velocity_omni(&x_t, &ctx, &t, &tau, &act, Some(&mem), None, true).unwrap()
    };
    let out_loaded = {
        let _ng = no_grad();
        loaded.predict_velocity_omni(&x_t, &ctx, &t, &tau, &act, Some(&mem), None, true).unwrap()
    };
    assert_bits_eq(&out_orig.velocity, &out_loaded.velocity, "diff_attn .folo round-trip velocity");

    // Autograd gradients + MuSgd / AdamW step.
    model.train();
    let out_g = model.predict_velocity_omni(&x_t, &ctx, &t, &tau, &act, Some(&mem), None, false).unwrap();
    let grads = out_g.velocity.square().unwrap().mean_all().unwrap().backward().unwrap();
    for key in [
        "dynamics.mid.attn.0.attn.lambda_q1",
        "dynamics.mid.attn.0.attn.lambda_k1",
        "dynamics.mid.attn.0.attn.qkv.weight",
        "dynamics.mid.attn.0.attn.subln.weight",
        "dynamics.mid.attn.0.attn.out_proj.weight",
    ] {
        let (_, p) = model.named_parameters().into_iter().find(|(n, _)| n == key).unwrap();
        let g = grads.get(&p).unwrap_or_else(|| panic!("missing grad for {key}"));
        assert_all_finite(g, key);
        assert!(to_cpu_f32(g).iter().any(|v| v.abs() > 0.0), "zero grad for {key}");
    }
    let mut acc = GradAccumulator::new(&model.parameters());
    acc.add(&grads).unwrap();
    let mut musgd = MuSgd::new(StandardGroups::from_module(&model).into_groups(1e-3, 0.9, 1e-2)).unwrap();
    musgd.step(&acc).unwrap();
    let mut adamw = AdamW::new(StandardGroups::from_module(&model).into_groups(1e-3, 0.9, 1e-2)).unwrap();
    adamw.step(&acc).unwrap();

    // Windowed 2-D Differential Attention (`attn_window = 2` on 4x4 bottleneck grid) works on CPU & GPU.
    let win_cfg = tiny_disc_cfg([32, 32], 3, 2, 4).with_diff_attn(true).with_attn_window(2);
    let win_model = FoloOmniModel::new(win_cfg, &mut Rng::seed(8305)).unwrap();
    perturb_zero_inits(&win_model, &mut Rng::seed(8306));
    win_model.eval();
    let win_cpu = {
        let _ng = no_grad();
        win_model.predict_velocity_omni(&x_t, &ctx, &t, &tau, &act, None, None, false).unwrap()
    };
    assert_all_finite(&win_cpu.velocity, "diff_attn windowed cpu");

    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    let _ng = no_grad();
    let m_gpu = clone_eval_on(&loaded, dev, DType::F32);
    let out_gpu = m_gpu
        .predict_velocity_omni(
            &x_t.to_device(dev).unwrap(),
            &ctx.to_device(dev).unwrap(),
            &t.to_device(dev).unwrap(),
            &tau.to_device(dev).unwrap(),
            &act.to_device(dev).unwrap(),
            Some(&mem.to_device(dev).unwrap()),
            None,
            true,
        )
        .unwrap();
    assert_close(&out_gpu.velocity, &out_loaded.velocity, 3e-4, 3e-4, "diff_attn cpu vs gpu velocity");

    let win_gpu = clone_eval_on(&win_model, dev, DType::F32);
    let win_out_gpu = win_gpu
        .predict_velocity_omni(
            &x_t.to_device(dev).unwrap(),
            &ctx.to_device(dev).unwrap(),
            &t.to_device(dev).unwrap(),
            &tau.to_device(dev).unwrap(),
            &act.to_device(dev).unwrap(),
            None,
            None,
            false,
        )
        .unwrap();
    assert_close(&win_out_gpu.velocity, &win_cpu.velocity, 3e-4, 3e-4, "diff_attn windowed cpu vs gpu");
}

#[test]
fn review_regressions_plan_toggle_qk_norm_none_and_grad_checkpoint() {
    let mut rng = Rng::seed(8401);
    let cfg = tiny_disc_cfg([32, 32], 3, 2, 4)
        .with_memory_channels(8)
        .with_bridge_loops(2)
        .with_bridge_step_mod(true)
        .with_diff_attn(true);
    let mut ckpt_model = FoloOmniModel::new(cfg.clone(), &mut rng).unwrap();
    perturb_all_frontier_inits(&ckpt_model, &mut rng);
    ckpt_model.set_grad_checkpoint(true);
    ckpt_model.train();

    // 1. DiffAttn + bridge_step_mod + activation checkpointing backward gradients stay finite & non-zero.
    let x_t = Tensor::randn([1, 3, 32, 32], 0.0, 0.4, &mut rng);
    let ctx = Tensor::randn([1, 6, 32, 32], 0.0, 0.4, &mut rng);
    let t = Tensor::from_slice(&[0.5f32], [1]).unwrap();
    let tau = Tensor::from_slice(&[0.0f32], [1]).unwrap();
    let act = Tensor::from_slice(&[1u32, 2], [1, 2]).unwrap();
    let mem = Tensor::randn([1, 8, 4, 4], 0.0, 0.2, &mut rng);
    let out_ckpt =
        ckpt_model.predict_velocity_omni(&x_t, &ctx, &t, &tau, &act, Some(&mem), None, false).unwrap();
    let grads = out_ckpt.velocity.square().unwrap().mean_all().unwrap().backward().unwrap();
    for key in [
        "dynamics.mid.attn.0.attn.lambda_q1",
        "dynamics.mid.attn.0.attn.qkv.weight",
        "bridge_step_mod.n3.proj.weight",
    ] {
        let (_, p) = ckpt_model.named_parameters().into_iter().find(|(n, _)| n == key).unwrap();
        let g = grads.get(&p).unwrap_or_else(|| panic!("missing checkpointed grad for {key}"));
        assert_all_finite(g, key);
        assert!(to_cpu_f32(g).iter().any(|v| v.abs() > 0.0), "zero checkpointed grad for {key}");
    }

    // 2. DiffBottleneckAttnBlock::forward_windowed rejects invalid shift >= window even on small grids.
    let small_blk = folo_omni::model::DiffBottleneckAttnBlock::new(32, 2, 8, 0, &mut rng).unwrap();
    let small_rope = folo_nn::RoPE2d::new(8, 8, 8).unwrap();
    let small_x = Tensor::randn([1, 32, 2, 2], 0.0, 0.5, &mut rng);
    assert!(small_blk.forward_windowed(&small_x, &small_rope, 4, 4).is_err());

    // 3. GPU: qk_norm=false DiffBottleneckAttnBlock must NOT silently apply unweighted RMSNorm,
    // and toggling set_fused_omni_ops_enabled on a reused OmniRolloutEngine must isolate ForwardPlans.
    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    let _fused_guard = FusedOpsGuard::set(true);
    let _ng = no_grad();

    let mut no_qk_cpu = folo_omni::model::DiffBottleneckAttnBlock::new(32, 2, 8, 0, &mut rng).unwrap();
    no_qk_cpu.attn.q_norm = None;
    no_qk_cpu.attn.k_norm = None;
    let x_blk = Tensor::randn([1, 32, 4, 4], 0.0, 1.5, &mut rng);
    let rope_cpu = folo_nn::RoPE2d::new(8, 8, 8).unwrap();
    let y_blk_cpu = no_qk_cpu.forward(&x_blk, &rope_cpu).unwrap();
    let mut no_qk_gpu = folo_omni::model::DiffBottleneckAttnBlock::new(32, 2, 8, 0, &mut rng).unwrap();
    no_qk_gpu.attn.q_norm = None;
    no_qk_gpu.attn.k_norm = None;
    for ((_, dst), (_, src)) in no_qk_gpu.named_parameters().iter().zip(no_qk_cpu.named_parameters().iter()) {
        dst.copy_from(src).unwrap();
    }
    no_qk_gpu.to_device(dev).unwrap();
    let mut rope_gpu = folo_nn::RoPE2d::new(8, 8, 8).unwrap();
    rope_gpu.to_device(dev).unwrap();
    let y_blk_gpu = no_qk_gpu.forward(&x_blk.to_device(dev).unwrap(), &rope_gpu).unwrap();
    assert_close(&y_blk_gpu, &y_blk_cpu, 2e-4, 2e-4, "diff_attn qk_norm=None gpu vs cpu");

    // Reused OmniRolloutEngine with bridge_step_mod + diff_attn: toggling fused ops must miss old plan.
    let gpu_m = clone_eval_on(&ckpt_model, dev, DType::F32);
    let mut eng = OmniRolloutEngine::new(gpu_m, SampleConfig::new(OdeSolver::Euler, 2), 8409).unwrap();
    let init = [make_test_image(32, 32, 0), make_test_image(32, 32, 1)];
    eng.reset_frames(&init, Some(8409)).unwrap();
    for a in [Action::Discrete(0), Action::Discrete(1), Action::Discrete(2), Action::Discrete(3)] {
        assert_all_finite(&eng.step(&a).unwrap().frame, "fused rollout");
    }
    let replays_fused = eng.plan_replays();
    assert!(
        replays_fused >= 2,
        "expected ForwardPlans replays in fused mode, refusal={:?}",
        eng.plan_refusal()
    );
    set_fused_omni_ops_enabled(false);
    let _ = eng.step(&Action::Discrete(0)).unwrap();
    assert_eq!(eng.plan_replays(), replays_fused, "toggling fused omni ops must not replay stale plan");
    for a in [Action::Discrete(1), Action::Discrete(2), Action::Discrete(3)] {
        assert_all_finite(&eng.step(&a).unwrap().frame, "unfused rollout");
    }
    assert!(eng.plan_replays() > replays_fused, "unfused mode should cache and replay its own plan");
}
