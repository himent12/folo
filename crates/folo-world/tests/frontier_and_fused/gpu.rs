//! Real GPU parity, dispatch-count verification, and `ForwardPlans::run_many` bit-identical replay
//! tests for fused WGSL `adagn_act` & `qk_rmsnorm_rope2d` and frontier `DiTWorldModel` upgrades.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::world::Action;
use folo_nn::{Module, RoPE2d};
use folo_world::model::set_fused_world_ops_override;
use folo_world::{
    AdaGnResBlock, BottleneckAttnBlock, DiTBlock, OdeSolver, SampleConfig, WorldModel, WorldVae,
    WorldVaeConfig,
};

use crate::common::*;

#[test]
fn gpu_fused_adagn_act_flow_world_model_parity_trace_and_plans() {
    let Some(dev) = gpu() else { return };
    let (_guard, mut rng) = (FusedGuard, Rng::seed(4101));
    let cfg = tiny_cfg(32, 2, 5).with_reward_done(true);
    let base_cpu = flow_raw(cfg.clone(), 11);
    perturb_layers(&base_cpu, 12, 0.15, &["film.proj.", "out_film.proj.", "out_conv."]);

    let (x_c, ctx_c) = (
        Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut rng),
        Tensor::randn([2, 6, 32, 32], 0.0, 0.5, &mut rng),
    );
    let (t_c, tau_c, act_c) =
        (t_f32(&[0.25, 0.75], [2]), t_f32(&[0.0, 0.2], [2]), t_u32(&[1, 3, 2, 4], [2, 2]));

    for &dt in gpu_dtypes(dev) {
        let model = prep_gpu(clone_flow_model(&base_cpu, Device::Cpu), dev, dt, true);
        let (xg, ctxg, tg, taug, actg) = gpu_vel_inputs(dev, dt, &x_c, &ctx_c, &t_c, &tau_c, &act_c, false);
        {
            let _ng = no_grad();
            set_fused_world_ops_override(Some(false));
            let y_u = model.predict_velocity(&xg, &ctxg, &tg, &taug, &actg).unwrap();
            set_fused_world_ops_override(Some(true));
            let y_f = model.predict_velocity(&xg, &ctxg, &tg, &taug, &actg).unwrap();
            assert_max_diff_le(
                &y_f.velocity,
                &y_u.velocity,
                if dt == DType::F16 { 3e-2 } else { 1e-4 },
                &format!("FlowWorldModel adagn_act {dt}"),
            );
            assert_max_diff_le(
                y_f.reward.as_ref().unwrap(),
                y_u.reward.as_ref().unwrap(),
                if dt == DType::F16 { 3e-3 } else { 1e-4 },
                &format!("FlowWorldModel reward {dt}"),
            );
        }

        let blk = AdaGnResBlock::new(16, 24, 32, 8, &mut Rng::seed(501)).unwrap();
        perturb_layers(&blk, 502, 0.2, &["film.proj."]);
        let blk = prep_gpu(blk, dev, dt, false);
        let (xb, cb) = (
            to_gpu_dt(&Tensor::randn([2, 16, 16, 16], 0.0, 0.5, &mut rng), dev, dt, false),
            to_gpu_dt(&Tensor::randn([2, 32], 0.0, 0.5, &mut rng), dev, dt, false),
        );
        assert_fused_vs_unfused(
            false,
            if dt == DType::F16 { 3e-3 } else { 1e-4 },
            &format!("AdaGnResBlock {dt}"),
            || blk.forward(&xb, &cb).unwrap(),
        );
        assert_rollout_plan_replays(
            model,
            SampleConfig::new(OdeSolver::Euler, 2),
            &synth_images(32, &[1, 2]),
            &[1, 2, 1, 2],
            77,
            2,
            &format!("FlowWorldModel {dt}"),
        );
    }

    let (pctx, pdev) = private_gpu_ctx(8);
    let trace_model = flow_raw(cfg, 21);
    perturb_layers(&trace_model, 22, 0.15, &["film.proj.", "out_film.proj.", "out_conv."]);
    let trace_model = prep_gpu(trace_model, pdev, DType::F32, true);
    let [xp, ctxp, tp, taup] = trace_inputs(32, pdev, &mut rng);
    let actp = to_dev(&t_u32(&[1, 2], [1, 2]), pdev);
    let _ng = no_grad();
    set_fused_world_ops_override(Some(true));
    pctx.trace_begin();
    let _ = trace_model.predict_velocity(&xp, &ctxp, &tp, &taup, &actp).unwrap();
    let adagn_count = pctx.trace_end().iter().filter(|o| o.name == "adagn_act").count();
    assert!(adagn_count >= 15 && pctx.kernels_without_registry().is_empty(), "adagn_count={adagn_count}");
    assert_velocity_plan_replay(&trace_model, [&xp, &ctxp, &tp, &taup, &actp], "flow_adagn_plan");
}

#[test]
fn gpu_fused_qk_rmsnorm_rope2d_dit_and_mha_parity_trace_and_plans() {
    let Some(dev) = gpu() else { return };
    let (_guard, mut rng) = (FusedGuard, Rng::seed(4202));

    let cfg_diff = tiny_dit_cfg(16, 2, 5).with_dims(64, 2, 4).with_diff_attn(true).with_reward_done(true);
    let base_diff = dit_raw(cfg_diff.clone(), 31);
    perturb_layers(&base_diff, 32, 0.15, &["adaln.proj.", "final_film.proj.", "final_proj."]);
    let cfg_std = tiny_dit_cfg(16, 2, 5).with_dims(64, 2, 4);
    let base_std = dit_raw(cfg_std.clone(), 33);
    perturb_layers(&base_std, 34, 0.15, &["adaln.proj.", "final_film.proj.", "final_proj."]);

    let (x_c, ctx_c) = (
        Tensor::randn([2, 3, 16, 16], 0.0, 0.5, &mut rng),
        Tensor::randn([2, 6, 16, 16], 0.0, 0.5, &mut rng),
    );
    let (t_c, tau_c, act_c) =
        (t_f32(&[0.25, 0.75], [2]), t_f32(&[0.0, 0.25], [2]), t_u32(&[0, 1, 2, 3], [2, 2]));

    for &dt in gpu_dtypes(dev) {
        let (model_tol, block_tol) = if dt == DType::F16 { (2e-2, 3e-3) } else { (1e-4, 1e-4) };
        let (xg, ctxg, tg, taug, actg) = gpu_vel_inputs(dev, dt, &x_c, &ctx_c, &t_c, &tau_c, &act_c, false);

        let dblk = DiTBlock::new_configured(64, 64, 4, 128, true, 0, 0, &mut Rng::seed(601)).unwrap();
        perturb_layers(&dblk, 602, 0.2, &["adaln.proj."]);
        let (dblk, rope_g) =
            (prep_gpu(dblk, dev, dt, false), prep_gpu(RoPE2d::new(8, 8, 8).unwrap(), dev, dt, false));
        let (xtok, ctok) = (
            to_gpu_dt(&Tensor::randn([2, 16, 64], 0.0, 0.5, &mut rng), dev, dt, false),
            to_gpu_dt(&Tensor::randn([2, 64], 0.0, 0.5, &mut rng), dev, dt, false),
        );
        assert_fused_vs_unfused(false, block_tol, &format!("DiTBlock diff_attn {dt}"), || {
            dblk.forward(&xtok, &ctok, &rope_g, 4, 4).unwrap()
        });

        for (base, force_mha, tag) in [(&base_diff, false, "DiT diff_attn"), (&base_std, true, "DiT std mha")]
        {
            let gm = prep_gpu(clone_dit_model(base, Device::Cpu), dev, dt, true);
            assert_fused_vs_unfused(force_mha, model_tol, &format!("{tag} {dt}"), || {
                gm.predict_velocity(&xg, &ctxg, &tg, &taug, &actg).unwrap().velocity
            });
        }
    }

    let (pctx, pdev) = private_gpu_ctx(9);
    let [xp, ctxp, tp, taup] = trace_inputs(16, pdev, &mut rng);
    let actp = to_dev(&t_u32(&[1, 2], [1, 2]), pdev);
    let (_ng, has_8) = (no_grad(), pctx.caps().max_storage_buffers >= 8);
    let trace_vel = |m: &folo_world::DiTWorldModel, mem: Option<&Tensor>, fused: bool| {
        set_fused_world_ops_override(Some(fused));
        pctx.trace_begin();
        let out = m.predict_velocity_with_memory(&xp, &ctxp, &tp, &taup, &actp, mem).unwrap();
        (out, pctx.trace_end())
    };
    for (base, depth, min_drop, expect_qk, plan_tag) in [
        (&base_diff, cfg_diff.depth, 6 * cfg_diff.depth, true, "dit_qk_rope_plan"),
        (&base_std, cfg_std.depth, 5 * cfg_std.depth, false, "dit_std_norm_res_plan"),
    ] {
        let tm = prep_gpu(clone_dit_model(base, Device::Cpu), pdev, DType::F32, true);
        let ((_, u_ops), (_, f_ops)) = (trace_vel(&tm, None, false), trace_vel(&tm, None, true));
        if expect_qk {
            assert_eq!(f_ops.iter().filter(|o| o.name == "qk_rmsnorm_rope2d").count(), 2 * depth);
        }
        let nr = f_ops.iter().filter(|o| o.name == "norm_res_fwd").count();
        if has_8 {
            assert_eq!(nr, 2 * depth, "{plan_tag}: expected pipelined norm_res_fwd");
            assert!(f_ops.len() + min_drop <= u_ops.len(), "{plan_tag}: u={} f={}", u_ops.len(), f_ops.len());
        } else {
            assert_eq!(nr, 0);
        }
        assert!(pctx.kernels_without_registry().is_empty());
        assert_velocity_plan_replay(&tm, [&xp, &ctxp, &tp, &taup, &actp], plan_tag);
    }

    // Single-stream (`mhc_streams == 0`) looped DiT (`loop_steps = 2`) with and without midpoint
    // spatial memory exercises both `!is_last_loop` pipelined handoff branches and `gated_res_add`.
    for mem_ch in [0usize, 8] {
        let mut lcfg = tiny_dit_cfg(16, 2, 5).with_dims(64, 2, 4).with_loop_steps(2);
        if mem_ch > 0 {
            lcfg = lcfg.with_memory_channels(mem_ch);
        }
        let lbase = dit_raw(lcfg, 800 + mem_ch as u64);
        perturb_layers(
            &lbase,
            810 + mem_ch as u64,
            0.15,
            &["adaln.proj.", "final_film.proj.", "final_proj.", "loop_mod.proj.", "fuse_out."],
        );
        let ltrace = prep_gpu(clone_dit_model(&lbase, Device::Cpu), pdev, DType::F32, true);
        let lmem = (mem_ch > 0).then(|| to_dev(&Tensor::randn([1, mem_ch, 8, 8], 0.0, 0.3, &mut rng), pdev));
        let ((lu, _), (lf, lops)) =
            (trace_vel(&ltrace, lmem.as_ref(), false), trace_vel(&ltrace, lmem.as_ref(), true));
        assert_max_diff_le(&lf.velocity, &lu.velocity, 2e-4, &format!("loop2 mem={mem_ch} vel"));
        if let (Some(mf), Some(mu)) = (lf.memory_out.as_ref(), lu.memory_out.as_ref()) {
            assert_max_diff_le(mf, mu, 2e-4, &format!("loop2 mem={mem_ch} mem_out"));
        }
        if has_8 {
            assert!(
                lops.iter().any(|o| o.name == "norm_res_fwd")
                    && lops.iter().any(|o| o.name == "gated_res_add"),
                "loop2 mem={mem_ch}: expected norm_res_fwd and gated_res_add"
            );
        }
        assert!(pctx.kernels_without_registry().is_empty());
        if mem_ch == 0 {
            assert_velocity_plan_replay(&ltrace, [&xp, &ctxp, &tp, &taup, &actp], "dit_loop2_plan");
        }
    }

    // Non-square (grid_h = 3 != grid_w = 5) fused-vs-unfused parity + WorldVae fused adagn_act parity.
    let (gh_ns, gw_ns) = (3usize, 5usize);
    let ns_block = DiTBlock::new_configured(32, 32, 2, 64, true, 0, 0, &mut Rng::seed(701)).unwrap();
    perturb_layers(&ns_block, 704, 0.1, &["adaln.proj."]);
    let (ns_block, rope_diff_ns) = (
        prep_gpu(ns_block, dev, DType::F32, true),
        prep_gpu(RoPE2d::new(8, 8, 8).unwrap(), dev, DType::F32, false),
    );
    let (x_ns, c_ns) = (
        to_dev(&Tensor::randn([2, gh_ns * gw_ns, 32], 0.0, 0.5, &mut rng), dev),
        to_dev(&Tensor::randn([2, 32], 0.0, 0.5, &mut rng), dev),
    );
    assert_fused_vs_unfused(false, 1e-4, "non-square DiTBlock diff_attn", || {
        ns_block.forward(&x_ns, &c_ns, &rope_diff_ns, gh_ns, gw_ns).unwrap()
    });

    let (bn, rope_bn_ns) = (
        prep_gpu(BottleneckAttnBlock::new(32, 2, 8, &mut Rng::seed(702)).unwrap(), dev, DType::F32, true),
        prep_gpu(RoPE2d::new(16, 8, 8).unwrap(), dev, DType::F32, false),
    );
    let x_bn = to_dev(&Tensor::randn([2, 32, gh_ns, gw_ns], 0.0, 0.5, &mut rng), dev);
    assert_fused_vs_unfused(true, 1e-4, "non-square BottleneckAttnBlock", || {
        bn.forward(&x_bn, &rope_bn_ns).unwrap()
    });

    let vae = prep_gpu(
        WorldVae::new(WorldVaeConfig::new(4, 4).with_base_channels(16).with_groups(4), &mut Rng::seed(703))
            .unwrap(),
        dev,
        DType::F32,
        true,
    );
    let rgb = to_dev(&rand_rgb([2, 3, 16, 16], 0.2, &mut rng), dev);
    let run_vae = |fused: bool| {
        set_fused_world_ops_override(Some(fused));
        let (mu, lv) = vae.encode_dist(&rgb).unwrap();
        (mu.clone(), lv, vae.decode_unscaled(&mu).unwrap())
    };
    let ((mu_u, lv_u, dec_u), (mu_f, lv_f, dec_f)) = (run_vae(false), run_vae(true));
    assert_max_diff_le(&mu_f, &mu_u, 1e-4, "WorldVae mu");
    assert_max_diff_le(&lv_f, &lv_u, 1e-4, "WorldVae logvar");
    assert_max_diff_le(&dec_f, &dec_u, 1e-4, "WorldVae dec");
}

#[test]
fn gpu_dit_frontier_all_features_parity_amp_and_rollout_plans() {
    let Some(dev) = gpu() else { return };
    let mut rng = Rng::seed(4303);
    let cfg = tiny_dit_cfg(16, 2, 5)
        .with_dims(64, 2, 4)
        .with_diff_attn(true)
        .with_mhc_streams(3)
        .with_loop_steps(2)
        .with_memory_channels(8)
        .with_reward_done(true);
    let cpu_model = dit_raw(cfg, 61);
    perturb_layers(
        &cpu_model,
        62,
        0.1,
        &["adaln.proj.", "final_film.proj.", "final_proj.", "loop_mod.proj.", "dyn.alpha_", "fuse_out."],
    );
    let gpu_model = clone_dit_model(&cpu_model, dev);
    assert_gpu_world_model_parity(
        &cpu_model,
        &gpu_model,
        dev,
        16,
        Some([2, 8, 8, 8]),
        &t_u32(&[1, 3, 2, 4], [2, 2]),
        4e-3,
        1e-2,
        &mut rng,
    );

    let _guard = FusedGuard;
    set_fused_world_ops_override(Some(true));
    let mut eng = assert_rollout_plan_replays(
        gpu_model,
        SampleConfig::new(OdeSolver::Euler, 2),
        &synth_images(16, &[1, 2]),
        &[0, 1, 2, 3],
        91,
        2,
        "frontier DiT F32",
    );
    let replays_fused = eng.plan_replays();
    set_fused_world_ops_override(Some(false));
    let _ = eng.step(&Action::Discrete(0)).unwrap();
    assert_eq!(eng.plan_replays(), replays_fused, "toggling fused-ops override must not replay stale plan");
    for a in disc_acts(&[1, 2, 3]) {
        let _ = eng.step(&a).unwrap();
    }
    assert!(eng.plan_replays() > replays_fused);
    set_fused_world_ops_override(None);

    if gpu_f16().is_some() {
        let gf16 = prep_gpu(clone_dit_model(&cpu_model, Device::Cpu), dev, DType::F16, false);
        assert_rollout_plan_replays(
            gf16,
            SampleConfig::new(OdeSolver::Euler, 2),
            &synth_images(16, &[3, 4]),
            &[0, 1, 2],
            92,
            1,
            "frontier DiT F16",
        );

        let gamp = clone_dit_model(&cpu_model, dev);
        let obj = flow_without_cfg_dropout(0.0);
        let (xa, ca, aa, ra, da) = (
            to_dev(&Tensor::randn([2, 3, 16, 16], 0.0, 0.5, &mut rng), dev),
            to_dev(&Tensor::randn([2, 6, 16, 16], 0.0, 0.5, &mut rng), dev),
            to_dev(&t_u32(&[0, 1, 2, 3], [2, 2]), dev),
            to_dev(&t_f32(&[0.5, -0.5], [2]), dev),
            to_dev(&t_u8(&[0, 1], [2]), dev),
        );
        let (lval, grads) = with_autocast(true, || {
            let l = obj.compute_loss(&gamp, &xa, &ca, &aa, Some(&ra), Some(&da), &mut Rng::seed(93)).unwrap();
            (l.total_value, l.total.backward().unwrap())
        });
        assert!(lval.is_finite());
        assert_all_grads_finite(&gamp, &grads, None, "frontier AMP");
    }

    let (gpu_inf, _ng) = (clone_dit_model(&cpu_model, dev), no_grad());
    let (xc, ctxc, tc, tauc, actc) = (
        Tensor::randn([1, 3, 16, 16], 0.0, 0.5, &mut rng),
        Tensor::randn([1, 6, 16, 16], 0.0, 0.5, &mut rng),
        t_f32(&[0.5], [1]),
        t_f32(&[0.0], [1]),
        t_u32(&[1, 2], [1, 2]),
    );
    let yc = cpu_model.predict_velocity(&xc, &ctxc, &tc, &tauc, &actc).unwrap();
    let (xg, ctxg, tg, taug, actg) = gpu_vel_inputs(dev, DType::F32, &xc, &ctxc, &tc, &tauc, &actc, false);
    let yg = gpu_inf.predict_velocity(&xg, &ctxg, &tg, &taug, &actg).unwrap();
    assert_close(&yg.velocity, &yc.velocity, 3e-3, 3e-3, "frontier DiT no_grad CPU vs GPU");

    // Pure F32 and pure F16 (no autocast) GPU `grad_checkpoint` parity with nonzero modulation:
    // verifies checkpointed forward (`with_no_grad`) and backward recomputation (`with_grad`) agree
    // on both outputs and parameter gradients.
    drop(_ng);
    let ckpt_base = dit_raw(tiny_dit_cfg(16, 2, 5).with_dims(64, 2, 4), 888);
    perturb_layers(&ckpt_base, 889, 0.2, &["adaln.proj.", "final_film.proj.", "final_proj."]);
    for &dt in gpu_dtypes(dev) {
        let mut m_ref = prep_gpu(clone_dit_model(&ckpt_base, Device::Cpu), dev, dt, false);
        let mut m_ck = prep_gpu(clone_dit_model(&ckpt_base, Device::Cpu), dev, dt, false);
        m_ref.train();
        m_ck.train();
        m_ref.set_grad_checkpoint(false);
        m_ck.set_grad_checkpoint(true);
        let (x_in, ctx_in, t_in, tau_in, act_in) =
            gpu_vel_inputs(dev, dt, &xc, &ctxc, &tc, &tauc, &actc, false);
        let x_ref = x_in.detach().requires_grad_();
        let x_ck = x_in.detach().requires_grad_();
        let y_ref = m_ref.predict_velocity(&x_ref, &ctx_in, &t_in, &tau_in, &act_in).unwrap();
        let y_ck = m_ck.predict_velocity(&x_ck, &ctx_in, &t_in, &tau_in, &act_in).unwrap();
        let tol = if dt == DType::F16 { 1e-2 } else { 1e-5 };
        assert_close(&y_ck.velocity, &y_ref.velocity, tol, tol, &format!("dit grad_ckpt {dt} out"));
        let g_ref = sq_mean_sum(&[&y_ref.velocity]).backward().unwrap();
        let g_ck = sq_mean_sum(&[&y_ck.velocity]).backward().unwrap();
        assert_close(
            g_ck.get(&x_ck).unwrap(),
            g_ref.get(&x_ref).unwrap(),
            tol,
            tol,
            &format!("dit grad_ckpt {dt} dx"),
        );
        assert_param_grads_close(&m_ref, &m_ck, &g_ref, &g_ck, tol, false, &format!("dit grad_ckpt {dt}"));
    }
}
