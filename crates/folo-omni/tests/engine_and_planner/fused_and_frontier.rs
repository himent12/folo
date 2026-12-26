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
    FoloOmniModel, OmniModelConfig, OmniRolloutEngine, OmniScale, fused_omni_ops_enabled,
    sample_next_frame_omni, set_fused_omni_ops_enabled,
};

use super::*;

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
    with_named_params(model, |name, p| {
        if name.starts_with("bridge_step_mod.") && name.contains(".proj.") {
            p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.08, rng)).unwrap();
        }
    });
}

fn step_both_optimizers(model: &FoloOmniModel, grads: &folo_core::Grads) {
    let mut acc = GradAccumulator::new(&model.parameters());
    acc.add(grads).unwrap();
    MuSgd::new(StandardGroups::from_module(model).into_groups(1e-3, 0.9, 1e-2)).unwrap().step(&acc).unwrap();
    AdamW::new(StandardGroups::from_module(model).into_groups(1e-3, 0.9, 1e-2)).unwrap().step(&acc).unwrap();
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
        let base = new_model(cfg, 8102 + diff_attn as u64);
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

            let run_pass = |fused: bool| {
                let _g = FusedOpsGuard::set(fused);
                assert_eq!(fused_omni_ops_enabled(), fused);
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
                let a = sample_next_frame_omni(
                    &model,
                    &ctx,
                    &act,
                    &z0,
                    Some(&mem),
                    Some(&pctx),
                    &scfg.with_antithetic_mean(true),
                    true,
                )
                .unwrap();
                (pctx, vel, s, a, n_disp)
            };
            let (pctx_u, vel_u, out_s_u, out_a_u, dispatches_u) = run_pass(false);
            let (pctx_f, vel_f, out_s_f, out_a_f, dispatches_f) = run_pass(true);

            let tag = format!("diff={diff_attn}_{dt_lbl}");
            assert_close(&pctx_f.n3, &pctx_u.n3, tol_single, tol_single, &format!("{tag} n3"));
            assert_close(&vel_f.velocity, &vel_u.velocity, tol_single, tol_single, &format!("{tag} vel"));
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
                assert!(max_and_mean_abs_diff(got, want).1 <= tol_ode * 0.25);
            }
            assert!(if diff_attn { dispatches_f < dispatches_u } else { dispatches_f <= dispatches_u });

            {
                let _g = FusedOpsGuard::set(true);
                let neg = sample_next_frame_omni(
                    &model,
                    &ctx,
                    &act,
                    &z0.mul_scalar(-1.0).unwrap(),
                    Some(&mem),
                    Some(&pctx_f),
                    &SampleConfig::new(OdeSolver::Midpoint, 2),
                    true,
                )
                .unwrap();
                let raw_ref = trajectory_midpoint(&out_s_f.raw_frame, &neg.raw_frame).unwrap();
                assert!(max_and_mean_abs_diff(&out_a_f.raw_frame, &raw_ref).0 <= tol_single);

                let frames = test_images(32, 32, &[7, 19]);
                for anti in [false, true] {
                    let (mut planned, mut eager) = rollout_pair(
                        &base,
                        dev,
                        dt,
                        SampleConfig::new(OdeSolver::Euler, 2).with_antithetic_mean(anti),
                        77,
                    );
                    planned.reset_frames(&frames, Some(77)).unwrap();
                    eager.reset_frames(&frames, Some(77)).unwrap();
                    for step in 0..4u32 {
                        let a = Action::Discrete(step % 4);
                        assert_bits_eq(
                            &planned.step(&a).unwrap().frame,
                            &eager.step(&a).unwrap().frame,
                            &format!("{tag} anti={anti} step {step}"),
                        );
                    }
                    assert_eq!(planned.plan_replays(), 2, "refusal={:?}", planned.plan_refusal());
                }
            }
        }
    }
}

#[test]
fn bridge_step_mod_serde_folo_io_identity_grads_optim_and_gpu_parity() {
    let base_cfg = tiny_disc_cfg([32, 32], 3, 2, 4).with_memory_channels(4);
    assert!(!base_cfg.bridge_step_mod);
    assert_json_omits_and_roundtrips(&base_cfg, &["bridge_step_mod"]);
    assert!(base_cfg.clone().with_bridge_step_mod(true).validate().is_err());

    let loop_cfg = base_cfg.with_bridge_loops(3);
    let mod_cfg = loop_cfg.clone().with_bridge_step_mod(true);
    assert!(mod_cfg.validate().is_ok() && !loop_cfg.same_architecture(&mod_cfg));
    assert!(serde_json::to_string(&mod_cfg).unwrap().contains("\"bridge_step_mod\":true"));

    let (m_loop, m_mod) = (new_model(loop_cfg, 8201), new_model(mod_cfg, 8201));
    assert!(m_mod.bridge_step_mod.is_some() && m_mod.num_parameters() > m_loop.num_parameters());

    let mut rng = Rng::seed(8202);
    let (ctx, x_t, t0, tau) = (
        Tensor::randn([1, 6, 32, 32], 0.0, 0.35, &mut rng),
        Tensor::zeros([1, 3, 32, 32]),
        Tensor::zeros([1]),
        Tensor::zeros([1]),
    );
    let (act, mem) =
        (Tensor::from_slice(&[0u32, 1], [1, 2]).unwrap(), Tensor::randn([1, 4, 4, 4], 0.0, 0.2, &mut rng));
    {
        let _ng = no_grad();
        let pctx = m_mod.extract_perception_context(&ctx).unwrap();
        let eq = m_mod.refine_bridge_equilibrium(&pctx, &x_t, &ctx, &t0, &tau, &act, Some(&mem)).unwrap();
        assert_eq!(eq.loops_executed, 3);
        for (a, b, lbl) in
            [(&eq.neck.n3, &pctx.n3, "n3"), (&eq.neck.n4, &pctx.n4, "n4"), (&eq.neck.n5, &pctx.n5, "n5")]
        {
            assert_bits_eq(a, b, lbl);
        }
    }

    perturb_all_frontier_inits(&m_mod, &mut rng);
    let (loaded, loaded_meta) = roundtrip_omni_bytes(&m_mod, OdeSolver::Euler, 1, None);
    assert!(loaded.config().bridge_step_mod && loaded_meta.model.bridge_step_mod);
    let run_eq = |m: &FoloOmniModel| {
        let _ng = no_grad();
        m.refine_bridge_equilibrium(
            &m.extract_perception_context(&ctx).unwrap(),
            &x_t,
            &ctx,
            &t0,
            &tau,
            &act,
            Some(&mem),
        )
        .unwrap()
    };
    let (eq_orig, eq_loaded) = (run_eq(&m_mod), run_eq(&loaded));
    assert_bits_eq(&eq_orig.neck.n3, &eq_loaded.neck.n3, "bridge_step_mod roundtrip n3");

    m_mod.train();
    let eq_g = m_mod
        .refine_bridge_equilibrium(
            &m_mod.extract_perception_context(&ctx).unwrap(),
            &x_t,
            &ctx,
            &t0,
            &tau,
            &act,
            Some(&mem),
        )
        .unwrap();
    let grads = sq_mean_sum(&[&eq_g.neck.n3, &eq_g.neck.n4, &eq_g.neck.n5]).backward().unwrap();
    let mut mod_param_count = 0usize;
    for (name, p) in m_mod.named_parameters() {
        if name.starts_with("bridge_step_mod.") {
            assert_grad_nonzero(&grads, &p, 0.0, &name);
            mod_param_count += 1;
        }
    }
    assert_eq!(mod_param_count, 9);

    let sm = m_mod.bridge_step_mod.as_ref().unwrap();
    let n3_in = Tensor::randn([1, 48, 4, 4], 0.0, 0.4, &mut rng);
    grad_check_with(
        |vs| sm.n3.modulate_4d(&vs[0], 1).map_err(|e| map_err("gc", e)),
        std::slice::from_ref(&n3_in),
        &GradCheck { eps: 1e-3, atol: 3e-3, rtol: 2e-2, max_checks: 16, seed: 8209 },
    )
    .unwrap();
    step_both_optimizers(&m_mod, &grads);

    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    let _ng = no_grad();
    let m_gpu = clone_eval_on(&loaded, dev, DType::F32);
    let mv = |t: &Tensor| t.to_device(dev).unwrap();
    let (ctx_g, eq_gpu) = {
        let c = mv(&ctx);
        let p = m_gpu.extract_perception_context(&c).unwrap();
        let e = m_gpu
            .refine_bridge_equilibrium(&p, &mv(&x_t), &c, &mv(&t0), &mv(&tau), &mv(&act), Some(&mv(&mem)))
            .unwrap();
        (c, e)
    };
    let _ = ctx_g;
    assert_close(&eq_gpu.neck.n3, &eq_loaded.neck.n3, 2e-4, 2e-4, "bridge_step_mod cpu vs gpu n3");
}

#[test]
fn diff_attn_serde_folo_io_windowed_grads_standard_groups_and_gpu_parity() {
    let base_cfg = tiny_disc_cfg([32, 32], 3, 2, 4).with_memory_channels(4);
    assert!(!base_cfg.diff_attn);
    assert_json_omits_and_roundtrips(&base_cfg, &["diff_attn"]);
    for scale in OmniScale::ALL {
        OmniModelConfig::new(scale, [64, 64], 3, 2, WorldActionConfig::Discrete { num_actions: 4 })
            .with_diff_attn(true)
            .validate()
            .unwrap();
    }

    let diff_cfg = base_cfg.clone().with_diff_attn(true);
    assert!(
        !base_cfg.same_architecture(&diff_cfg)
            && serde_json::to_string(&diff_cfg).unwrap().contains("\"diff_attn\":true")
    );

    let mut rng = Rng::seed(8301);
    let model = perturbed_model(diff_cfg, &mut rng);
    let bn_names: Vec<String> = StandardGroups::from_module(&model).bn.into_iter().map(|(n, _)| n).collect();
    for expected in [
        "dynamics.mid.attn.0.attn.lambda_q1",
        "dynamics.mid.attn.0.attn.lambda_k1",
        "dynamics.mid.attn.0.attn.lambda_q2",
        "dynamics.mid.attn.0.attn.lambda_k2",
        "dynamics.mid.attn.0.attn.subln.weight",
    ] {
        assert!(bn_names.iter().any(|n| n == expected));
    }

    let (loaded, loaded_meta) = roundtrip_omni_bytes(&model, OdeSolver::Euler, 1, None);
    assert!(loaded.config().diff_attn && loaded_meta.model.diff_attn);

    let (x_t, ctx) = (
        Tensor::randn([1, 3, 32, 32], 0.0, 0.5, &mut rng),
        Tensor::randn([1, 6, 32, 32], 0.0, 0.35, &mut rng),
    );
    let (t, tau, act, mem) = (
        Tensor::from_slice(&[0.25f32], [1]).unwrap(),
        Tensor::zeros([1]),
        Tensor::from_slice(&[1u32, 2], [1, 2]).unwrap(),
        Tensor::randn([1, 4, 4, 4], 0.0, 0.2, &mut rng),
    );
    let (out_orig, out_loaded) = {
        let _ng = no_grad();
        (
            model.predict_velocity_omni(&x_t, &ctx, &t, &tau, &act, Some(&mem), None, true).unwrap(),
            loaded.predict_velocity_omni(&x_t, &ctx, &t, &tau, &act, Some(&mem), None, true).unwrap(),
        )
    };
    assert_bits_eq(&out_orig.velocity, &out_loaded.velocity, "diff_attn roundtrip velocity");

    model.train();
    let grads = model
        .predict_velocity_omni(&x_t, &ctx, &t, &tau, &act, Some(&mem), None, false)
        .unwrap()
        .velocity
        .square()
        .unwrap()
        .mean_all()
        .unwrap()
        .backward()
        .unwrap();
    assert_param_grads_nonzero(
        &model,
        &grads,
        &[
            "dynamics.mid.attn.0.attn.lambda_q1",
            "dynamics.mid.attn.0.attn.lambda_k1",
            "dynamics.mid.attn.0.attn.qkv.weight",
            "dynamics.mid.attn.0.attn.subln.weight",
            "dynamics.mid.attn.0.attn.out_proj.weight",
        ],
        0.0,
    );
    step_both_optimizers(&model, &grads);

    let win_model =
        new_model(tiny_disc_cfg([32, 32], 3, 2, 4).with_diff_attn(true).with_attn_window(2), 8305);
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
    let mv = |x: &Tensor| x.to_device(dev).unwrap();
    let out_gpu = clone_eval_on(&loaded, dev, DType::F32)
        .predict_velocity_omni(
            &mv(&x_t),
            &mv(&ctx),
            &mv(&t),
            &mv(&tau),
            &mv(&act),
            Some(&mv(&mem)),
            None,
            true,
        )
        .unwrap();
    assert_close(&out_gpu.velocity, &out_loaded.velocity, 3e-4, 3e-4, "diff_attn cpu vs gpu");
    let win_out_gpu = clone_eval_on(&win_model, dev, DType::F32)
        .predict_velocity_omni(&mv(&x_t), &mv(&ctx), &mv(&t), &mv(&tau), &mv(&act), None, None, false)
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
    let mut ckpt_model = FoloOmniModel::new(cfg, &mut rng).unwrap();
    perturb_all_frontier_inits(&ckpt_model, &mut rng);
    ckpt_model.set_grad_checkpoint(true);
    ckpt_model.train();

    let (x_t, ctx) = (
        Tensor::randn([1, 3, 32, 32], 0.0, 0.4, &mut rng),
        Tensor::randn([1, 6, 32, 32], 0.0, 0.4, &mut rng),
    );
    let (t, tau, act, mem) = (
        Tensor::from_slice(&[0.5f32], [1]).unwrap(),
        Tensor::zeros([1]),
        Tensor::from_slice(&[1u32, 2], [1, 2]).unwrap(),
        Tensor::randn([1, 8, 4, 4], 0.0, 0.2, &mut rng),
    );
    let grads = ckpt_model
        .predict_velocity_omni(&x_t, &ctx, &t, &tau, &act, Some(&mem), None, false)
        .unwrap()
        .velocity
        .square()
        .unwrap()
        .mean_all()
        .unwrap()
        .backward()
        .unwrap();
    assert_param_grads_nonzero(
        &ckpt_model,
        &grads,
        &[
            "dynamics.mid.attn.0.attn.lambda_q1",
            "dynamics.mid.attn.0.attn.qkv.weight",
            "bridge_step_mod.n3.proj.weight",
        ],
        0.0,
    );

    let small_blk = folo_omni::model::DiffBottleneckAttnBlock::new(32, 2, 8, 0, &mut rng).unwrap();
    let small_rope = folo_nn::RoPE2d::new(8, 8, 8).unwrap();
    assert!(
        small_blk
            .forward_windowed(&Tensor::randn([1, 32, 2, 2], 0.0, 0.5, &mut rng), &small_rope, 4, 4)
            .is_err()
    );

    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    let _fused_guard = FusedOpsGuard::set(true);
    let _ng = no_grad();

    let mut no_qk_cpu = folo_omni::model::DiffBottleneckAttnBlock::new(32, 2, 8, 0, &mut rng).unwrap();
    (no_qk_cpu.attn.q_norm, no_qk_cpu.attn.k_norm) = (None, None);
    let x_blk = Tensor::randn([1, 32, 4, 4], 0.0, 1.5, &mut rng);
    let y_blk_cpu = no_qk_cpu.forward(&x_blk, &folo_nn::RoPE2d::new(8, 8, 8).unwrap()).unwrap();
    let mut no_qk_gpu = folo_omni::model::DiffBottleneckAttnBlock::new(32, 2, 8, 0, &mut rng).unwrap();
    (no_qk_gpu.attn.q_norm, no_qk_gpu.attn.k_norm) = (None, None);
    for ((_, dst), (_, src)) in no_qk_gpu.named_parameters().iter().zip(no_qk_cpu.named_parameters().iter()) {
        dst.copy_from(src).unwrap();
    }
    no_qk_gpu.to_device(dev).unwrap();
    let mut rope_gpu = folo_nn::RoPE2d::new(8, 8, 8).unwrap();
    rope_gpu.to_device(dev).unwrap();
    assert_close(
        &no_qk_gpu.forward(&x_blk.to_device(dev).unwrap(), &rope_gpu).unwrap(),
        &y_blk_cpu,
        2e-4,
        2e-4,
        "qk_norm=None",
    );

    let mut eng = OmniRolloutEngine::new(
        clone_eval_on(&ckpt_model, dev, DType::F32),
        SampleConfig::new(OdeSolver::Euler, 2),
        8409,
    )
    .unwrap();
    eng.reset_frames(&test_frames(32, 32, 2), Some(8409)).unwrap();
    for a in disc_acts(&[0, 1, 2, 3]) {
        assert_all_finite(&eng.step(&a).unwrap().frame, "fused rollout");
    }
    let replays_fused = eng.plan_replays();
    assert!(replays_fused >= 2);
    set_fused_omni_ops_enabled(false);
    let _ = eng.step(&Action::Discrete(0)).unwrap();
    assert_eq!(eng.plan_replays(), replays_fused);
    for a in disc_acts(&[1, 2, 3]) {
        assert_all_finite(&eng.step(&a).unwrap().frame, "unfused rollout");
    }
    assert!(eng.plan_replays() > replays_fused);
}
