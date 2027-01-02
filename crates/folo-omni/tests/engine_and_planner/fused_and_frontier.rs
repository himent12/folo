//! Integration tests for Wave 2B fused WGSL kernel wiring (`group_norm_film_act` &
//! `qk_rmsnorm_rope2d`) and opt-in frontier layers (`bridge_step_mod` & `diff_attn`).

use folo_core::testing::{GradCheck, grad_check_with};
use folo_nn::optim::{AdamW, GradAccumulator, MuSgd, Optimizer, StandardGroups};
use folo_world::sampler::trajectory_midpoint;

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

fn perturb_frontier(model: &FoloOmniModel, rng: &mut Rng) {
    perturb_zero_inits(model, rng);
    with_named_params(model, |name, p| {
        if name.starts_with("bridge_step_mod.") && name.contains(".proj.") {
            p.copy_from(&randn(p.dims(), 0.08, rng)).unwrap();
        }
    });
}

fn rand_vel_inputs(
    mem_ch: usize,
    t_val: f32,
    act_vals: &[u32],
    x_std: f32,
    rng: &mut Rng,
) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor) {
    (
        if x_std == 0.0 { Tensor::zeros([1, 3, 32, 32]) } else { randn([1, 3, 32, 32], x_std, rng) },
        randn([1, 6, 32, 32], 0.35, rng),
        t_f32(&[t_val], [1]),
        Tensor::zeros([1]),
        t_u32(act_vals, [1, 2]),
        randn([1, mem_ch, 4, 4], 0.2, rng),
    )
}

#[test]
fn fused_wgsl_parity_single_twolane_diff_attn_and_forward_plans_gpu() {
    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    let _ng = no_grad();
    let mut rng = Rng::seed(8101);
    let (ctx_cpu, z0_cpu, mem_cpu, act_cpu) = (
        randn_clamped([1, 6, 32, 32], 0.35, &mut rng),
        randn([1, 3, 32, 32], 0.65, &mut rng),
        randn([1, 8, 4, 4], 0.25, &mut rng),
        t_u32(&[0, 2], [1, 2]),
    );

    for diff_attn in [false, true] {
        let base = new_model(
            tiny_disc_cfg([32, 32], 3, 2, 4)
                .with_memory_channels(8)
                .with_memory_object_gating(true)
                .with_diff_attn(diff_attn),
            8102 + diff_attn as u64,
        );
        perturb_zero_inits(&base, &mut Rng::seed(8105));
        base.eval();

        for dt in gpu_dtypes(dev) {
            let (tol_s, tol_ode) = if dt == DType::F32 { (2e-4f32, 2e-4f32) } else { (1.5e-2, 1e-1) };
            let model = clone_eval_on(&base, dev, dt);
            let (ctx, z0, mem, act) = (
                to_dev_dt(&ctx_cpu, dev, dt),
                to_dev_dt(&z0_cpu, dev, dt),
                to_dev_dt(&mem_cpu, dev, dt),
                to_dev_dt(&act_cpu, dev, dt),
            );
            let scfg = SampleConfig::new(OdeSolver::Midpoint, 2);

            let run_pass = |fused: bool| {
                let _g = FusedOpsGuard::set(fused);
                let pctx = model.extract_perception_context(&ctx).unwrap();
                let gctx = folo_gpu::context_for(dev).unwrap();
                gctx.trace_begin();
                let s = sample_next_frame_omni(&model, &ctx, &act, &z0, Some(&mem), Some(&pctx), &scfg, true)
                    .unwrap();
                let n_disp = gctx.trace_end().len();
                let s_ant = sample_next_frame_omni(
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
                (pctx, s, s_ant, n_disp)
            };
            let ((pctx_u, su, au, du), (pctx_f, sf, af, df)) = (run_pass(false), run_pass(true));
            close(&pctx_f.n3, &pctx_u.n3, tol_s, "pctx");
            pairs_close(
                &[
                    (&sf.frame, &su.frame, "s frame"),
                    (sf.memory.as_ref().unwrap(), su.memory.as_ref().unwrap(), "s mem"),
                    (&af.frame, &au.frame, "a frame"),
                ],
                tol_ode,
            );
            assert!(if diff_attn { df < du } else { df <= du });

            let _g = FusedOpsGuard::set(true);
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
            assert!(
                max_and_mean_abs_diff(
                    &af.raw_frame,
                    &trajectory_midpoint(&sf.raw_frame, &neg.raw_frame).unwrap()
                )
                .0 <= tol_s
            );

            let (mut planned, mut eager) = rollout_pair(
                &base,
                dev,
                dt,
                SampleConfig::new(OdeSolver::Euler, 2).with_antithetic_mean(true),
                77,
            );
            let frames = test_images(32, 32, &[7, 19]);
            planned.reset_frames(&frames, Some(77)).unwrap();
            eager.reset_frames(&frames, Some(77)).unwrap();
            for step in 0..4u32 {
                assert_bits_eq(
                    &planned.step(&act_d(step % 4)).unwrap().frame,
                    &eager.step(&act_d(step % 4)).unwrap().frame,
                    "plan",
                );
            }
            assert_eq!(planned.plan_replays(), 2, "refusal={:?}", planned.plan_refusal());
        }
    }
}

#[test]
fn bridge_step_mod_diff_attn_grad_check_io_checkpoint_and_gpu_parity() {
    let base_cfg = tiny_disc_cfg([32, 32], 3, 2, 4).with_memory_channels(4);
    assert!(base_cfg.clone().with_bridge_step_mod(true).validate().is_err());
    assert_json_omits_and_roundtrips(&base_cfg, &["bridge_step_mod", "diff_attn"]);

    // 1. bridge_step_mod zero-init identity, finite-diff grad check, .folo round-trip & optimizers.
    let mod_cfg = base_cfg.clone().with_bridge_loops(3).with_bridge_step_mod(true);
    let m_mod = new_model(mod_cfg, 8201);
    let mut rng = Rng::seed(8202);
    let (x_t, ctx, t0, tau, act, mem) = rand_vel_inputs(4, 0.0, &[0, 1], 0.0, &mut rng);
    folo_core::with_no_grad(|| {
        let pctx = m_mod.extract_perception_context(&ctx).unwrap();
        let eq = m_mod.refine_bridge_equilibrium(&pctx, &x_t, &ctx, &t0, &tau, &act, Some(&mem)).unwrap();
        assert_eq!(eq.loops_executed, 3);
        assert_bits_eq(&eq.neck.n3, &pctx.n3, "zero-init eq n3");
    });
    perturb_frontier(&m_mod, &mut rng);
    let (loaded_mod, _) = roundtrip_omni_bytes(&m_mod, OdeSolver::Euler, 1, None);
    assert!(loaded_mod.config().bridge_step_mod);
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
    assert_param_grads_nonzero(
        &m_mod,
        &grads,
        &["bridge_step_mod.n3.proj.weight", "bridge_step_mod.n5.proj.weight"],
        0.0,
    );
    let sm = m_mod.bridge_step_mod.as_ref().unwrap();
    grad_check_with(
        |vs| sm.n3.modulate_4d(&vs[0], 1).map_err(|e| map_err("gc", e)),
        &[randn([1, 48, 4, 4], 0.4, &mut rng)],
        &GradCheck { eps: 1e-3, atol: 3e-3, rtol: 2e-2, max_checks: 16, seed: 8209 },
    )
    .unwrap();

    // 2. diff_attn + grad_checkpoint + StandardGroups no-decay + windowed + MuSgd/AdamW step.
    let mut ckpt_m = FoloOmniModel::new(
        tiny_disc_cfg([32, 32], 3, 2, 4)
            .with_memory_channels(8)
            .with_bridge_loops(2)
            .with_bridge_step_mod(true)
            .with_diff_attn(true),
        &mut rng,
    )
    .unwrap();
    perturb_frontier(&ckpt_m, &mut rng);
    let bn_names: Vec<String> = StandardGroups::from_module(&ckpt_m).bn.into_iter().map(|(n, _)| n).collect();
    assert!(
        bn_names.iter().any(|n| n == "dynamics.mid.attn.0.attn.lambda_q1")
            && bn_names.iter().any(|n| n == "dynamics.mid.attn.0.attn.subln.weight")
    );
    ckpt_m.set_grad_checkpoint(true);
    let (x8, ctx8, t8, tau8, act8, mem8) = rand_vel_inputs(8, 0.5, &[1, 2], 0.4, &mut rng);
    let d_grads =
        sq_mean_sum(&[&vel_step(&ckpt_m, &x8, &ctx8, &t8, &tau8, &act8, Some(&mem8), None, false).velocity])
            .backward()
            .unwrap();
    assert_param_grads_nonzero(
        &ckpt_m,
        &d_grads,
        &[
            "dynamics.mid.attn.0.attn.lambda_q1",
            "dynamics.mid.attn.0.attn.qkv.weight",
            "bridge_step_mod.n3.proj.weight",
        ],
        0.0,
    );
    let mut acc = GradAccumulator::new(&ckpt_m.parameters());
    acc.add(&d_grads).unwrap();
    MuSgd::new(StandardGroups::from_module(&ckpt_m).into_groups(1e-3, 0.9, 1e-2))
        .unwrap()
        .step(&acc)
        .unwrap();
    AdamW::new(StandardGroups::from_module(&ckpt_m).into_groups(1e-3, 0.9, 1e-2))
        .unwrap()
        .step(&acc)
        .unwrap();

    // 3. GPU parity for bridge_step_mod, diff_attn (global + windowed), qk_norm=None, and live fused toggle.
    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    let _ng = no_grad();
    let win_m =
        new_perturbed_model(tiny_disc_cfg([32, 32], 3, 2, 4).with_diff_attn(true).with_attn_window(2), 8305);
    win_m.eval();
    let mv = |t: &Tensor| t.to_device(dev).unwrap();
    close(
        &vel_step(
            &clone_eval_on(&win_m, dev, DType::F32),
            &mv(&x8),
            &mv(&ctx8),
            &mv(&t8),
            &mv(&tau8),
            &mv(&act8),
            None,
            None,
            false,
        )
        .velocity,
        &vel_step(&win_m, &x8, &ctx8, &t8, &tau8, &act8, None, None, false).velocity,
        3e-4,
        "diff_attn win",
    );

    let _fg = FusedOpsGuard::set(true);
    let mut eng =
        rollout_reset(clone_eval_on(&ckpt_m, dev, DType::F32), &test_frames(32, 32, 2), 2, false, 8409);
    disc_acts(&[0, 1, 2, 3]).iter().for_each(|a| assert_all_finite(&eng.step(a).unwrap().frame, "fused"));
    let r_fused = eng.plan_replays();
    set_fused_omni_ops_enabled(false);
    let _ = eng.step(&act_d(0)).unwrap();
    assert!(r_fused >= 2 && eng.plan_replays() == r_fused);
    disc_acts(&[1, 2, 3]).iter().for_each(|a| assert_all_finite(&eng.step(a).unwrap().frame, "unfused"));
    assert!(eng.plan_replays() > r_fused);
}
