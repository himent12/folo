//! Real GPU parity, dispatch-count verification, and `ForwardPlans::run_many` bit-identical replay
//! tests for fused WGSL `adagn_act` & `qk_rmsnorm_rope2d` and frontier `DiTWorldModel` upgrades.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::world::Action;
use folo_nn::{Module, RoPE2d};
use folo_world::model::{set_force_mha_qk_rope_override, set_fused_world_ops_override};
use folo_world::{
    AdaGnResBlock, BottleneckAttnBlock, DiTBlock, DiTWorldModel, FlowWorldModel, OdeSolver, SampleConfig,
    WorldModel, WorldVae, WorldVaeConfig,
};

use crate::common::*;

struct FusedGuard;
impl Drop for FusedGuard {
    fn drop(&mut self) {
        set_fused_world_ops_override(None);
        set_force_mha_qk_rope_override(false);
    }
}

/// Runs `eval_fn` once unfused and once fused (optionally forcing MHA QK-RoPE) and asserts max diff `<= tol`.
#[track_caller]
fn assert_fused_vs_unfused(force_mha: bool, tol: f32, label: &str, mut eval_fn: impl FnMut() -> Tensor) {
    let _ng = no_grad();
    if force_mha {
        set_force_mha_qk_rope_override(false);
    }
    set_fused_world_ops_override(Some(false));
    let unfused = eval_fn();
    set_fused_world_ops_override(Some(true));
    if force_mha {
        set_force_mha_qk_rope_override(true);
    }
    let fused = eval_fn();
    if force_mha {
        set_force_mha_qk_rope_override(false);
    }
    assert_max_diff_le(&fused, &unfused, tol, label);
}

#[test]
fn gpu_fused_adagn_act_flow_world_model_parity_trace_and_plans() {
    let Some(dev) = gpu() else { return };
    let (_guard, mut rng) = (FusedGuard, Rng::seed(4101));
    let cfg = tiny_cfg(32, 2, 5).with_reward_done(true);
    let base_cpu = FlowWorldModel::new(cfg.clone(), &mut Rng::seed(11)).unwrap();
    perturb_layers(&base_cpu, 12, 0.15, &["film.proj.", "out_film.proj.", "out_conv."]);

    let (x_c, ctx_c) = (
        Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut rng),
        Tensor::randn([2, 6, 32, 32], 0.0, 0.5, &mut rng),
    );
    let (t_c, tau_c, act_c) =
        (t_f32(&[0.25, 0.75], [2]), t_f32(&[0.0, 0.2], [2]), t_u32(&[1, 3, 2, 4], [2, 2]));

    for &dt in gpu_dtypes(dev) {
        let mut model = FlowWorldModel::new(cfg.clone(), &mut Rng::seed(99)).unwrap();
        copy_module_tensors(&model, &base_cpu);
        if dt != DType::F32 {
            model.to_dtype(dt).unwrap();
        }
        model.to_device(dev).unwrap();
        model.eval();

        let (xg, ctxg, tg, taug, actg) = (
            to_gpu_dt(&x_c, dev, dt, false),
            to_gpu_dt(&ctx_c, dev, dt, false),
            to_gpu_dt(&t_c, dev, dt, false),
            to_gpu_dt(&tau_c, dev, dt, false),
            to_dev(&act_c, dev),
        );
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

        let mut blk = AdaGnResBlock::new(16, 24, 32, 8, &mut Rng::seed(501)).unwrap();
        perturb_layers(&blk, 502, 0.2, &["film.proj."]);
        if dt != DType::F32 {
            blk.to_dtype(dt).unwrap();
        }
        blk.to_device(dev).unwrap();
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
    let mut trace_model = FlowWorldModel::new(cfg, &mut Rng::seed(21)).unwrap();
    perturb_layers(&trace_model, 22, 0.15, &["film.proj.", "out_film.proj.", "out_conv."]);
    trace_model.to_device(pdev).unwrap();
    trace_model.eval();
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
    let base_diff = DiTWorldModel::new(cfg_diff.clone(), &mut Rng::seed(31)).unwrap();
    perturb_layers(&base_diff, 32, 0.15, &["adaln.proj.", "final_film.proj.", "final_proj."]);
    let base_std =
        DiTWorldModel::new(tiny_dit_cfg(16, 2, 5).with_dims(64, 2, 4), &mut Rng::seed(33)).unwrap();
    perturb_layers(&base_std, 34, 0.15, &["adaln.proj.", "final_film.proj.", "final_proj."]);

    let (x_c, ctx_c) = (
        Tensor::randn([2, 3, 16, 16], 0.0, 0.5, &mut rng),
        Tensor::randn([2, 6, 16, 16], 0.0, 0.5, &mut rng),
    );
    let (t_c, tau_c, act_c) =
        (t_f32(&[0.25, 0.75], [2]), t_f32(&[0.0, 0.25], [2]), t_u32(&[0, 1, 2, 3], [2, 2]));

    for &dt in gpu_dtypes(dev) {
        let (model_tol, block_tol) = if dt == DType::F16 { (2e-2, 3e-3) } else { (1e-4, 1e-4) };
        let (xg, ctxg, tg, taug, actg) = (
            to_gpu_dt(&x_c, dev, dt, false),
            to_gpu_dt(&ctx_c, dev, dt, false),
            to_gpu_dt(&t_c, dev, dt, false),
            to_gpu_dt(&tau_c, dev, dt, false),
            to_dev(&act_c, dev),
        );

        let mut dblk = DiTBlock::new_configured(64, 64, 4, 128, true, 0, 0, &mut Rng::seed(601)).unwrap();
        perturb_layers(&dblk, 602, 0.2, &["adaln.proj."]);
        let mut rope_g = RoPE2d::new(8, 8, 8).unwrap();
        if dt != DType::F32 {
            dblk.to_dtype(dt).unwrap();
            rope_g.to_dtype(dt).unwrap();
        }
        dblk.to_device(dev).unwrap();
        rope_g.to_device(dev).unwrap();
        let (xtok, ctok) = (
            to_gpu_dt(&Tensor::randn([2, 16, 64], 0.0, 0.5, &mut rng), dev, dt, false),
            to_gpu_dt(&Tensor::randn([2, 64], 0.0, 0.5, &mut rng), dev, dt, false),
        );
        assert_fused_vs_unfused(false, block_tol, &format!("DiTBlock diff_attn {dt}"), || {
            dblk.forward(&xtok, &ctok, &rope_g, 4, 4).unwrap()
        });

        for (base, force_mha, tag) in [(&base_diff, false, "DiT diff_attn"), (&base_std, true, "DiT std mha")]
        {
            let mut gm = clone_dit_model(base, Device::Cpu);
            if dt != DType::F32 {
                gm.to_dtype(dt).unwrap();
            }
            gm.to_device(dev).unwrap();
            gm.eval();
            assert_fused_vs_unfused(force_mha, model_tol, &format!("{tag} {dt}"), || {
                gm.predict_velocity(&xg, &ctxg, &tg, &taug, &actg).unwrap().velocity
            });
        }
    }

    let (pctx, pdev) = private_gpu_ctx(9);
    let trace_dit = clone_dit_model(&base_diff, pdev);
    trace_dit.eval();
    let [xp, ctxp, tp, taup] = trace_inputs(16, pdev, &mut rng);
    let actp = to_dev(&t_u32(&[1, 2], [1, 2]), pdev);
    let _ng = no_grad();
    set_fused_world_ops_override(Some(false));
    pctx.trace_begin();
    let _ = trace_dit.predict_velocity(&xp, &ctxp, &tp, &taup, &actp).unwrap();
    let unfused_ops = pctx.trace_end();
    set_fused_world_ops_override(Some(true));
    pctx.trace_begin();
    let _ = trace_dit.predict_velocity(&xp, &ctxp, &tp, &taup, &actp).unwrap();
    let fused_ops = pctx.trace_end();
    assert_eq!(fused_ops.iter().filter(|o| o.name == "qk_rmsnorm_rope2d").count(), 2 * cfg_diff.depth);
    assert!(
        fused_ops.len() + 2 * cfg_diff.depth <= unfused_ops.len()
            && pctx.kernels_without_registry().is_empty()
    );
    assert_velocity_plan_replay(&trace_dit, [&xp, &ctxp, &tp, &taup, &actp], "dit_qk_rope_plan");

    // Non-square (grid_h = 3 != grid_w = 5) fused-vs-unfused parity + WorldVae fused adagn_act parity.
    let (gh_ns, gw_ns) = (3usize, 5usize);
    let mut ns_block = DiTBlock::new_configured(32, 32, 2, 64, true, 0, 0, &mut Rng::seed(701)).unwrap();
    perturb_layers(&ns_block, 704, 0.1, &["adaln.proj."]);
    ns_block.to_device(dev).unwrap();
    ns_block.eval();
    let mut rope_diff_ns = RoPE2d::new(8, 8, 8).unwrap();
    rope_diff_ns.to_device(dev).unwrap();
    let (x_ns, c_ns) = (
        to_dev(&Tensor::randn([2, gh_ns * gw_ns, 32], 0.0, 0.5, &mut rng), dev),
        to_dev(&Tensor::randn([2, 32], 0.0, 0.5, &mut rng), dev),
    );
    assert_fused_vs_unfused(false, 1e-4, "non-square DiTBlock diff_attn", || {
        ns_block.forward(&x_ns, &c_ns, &rope_diff_ns, gh_ns, gw_ns).unwrap()
    });

    let mut bn = BottleneckAttnBlock::new(32, 2, 8, &mut Rng::seed(702)).unwrap();
    bn.to_device(dev).unwrap();
    bn.eval();
    let mut rope_bn_ns = RoPE2d::new(16, 8, 8).unwrap();
    rope_bn_ns.to_device(dev).unwrap();
    let x_bn = to_dev(&Tensor::randn([2, 32, gh_ns, gw_ns], 0.0, 0.5, &mut rng), dev);
    assert_fused_vs_unfused(true, 1e-4, "non-square BottleneckAttnBlock", || {
        bn.forward(&x_bn, &rope_bn_ns).unwrap()
    });

    let mut vae =
        WorldVae::new(WorldVaeConfig::new(4, 4).with_base_channels(16).with_groups(4), &mut Rng::seed(703))
            .unwrap();
    vae.to_device(dev).unwrap();
    vae.eval();
    let rgb = to_dev(&Tensor::randn([2, 3, 16, 16], 0.5, 0.2, &mut rng).clamp(0.0, 1.0).unwrap(), dev);
    set_fused_world_ops_override(Some(false));
    let (mu_u, lv_u) = vae.encode_dist(&rgb).unwrap();
    let dec_u = vae.decode_unscaled(&mu_u).unwrap();
    set_fused_world_ops_override(Some(true));
    let (mu_f, lv_f) = vae.encode_dist(&rgb).unwrap();
    let dec_f = vae.decode_unscaled(&mu_f).unwrap();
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
    let cpu_model = DiTWorldModel::new(cfg, &mut Rng::seed(61)).unwrap();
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

    let Some(_) = gpu_f16() else { return };
    let mut gf16 = clone_dit_model(&cpu_model, Device::Cpu);
    gf16.to_dtype(DType::F16).unwrap();
    gf16.to_device(dev).unwrap();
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
    assert_all_grads_finite(&gamp, &grads, false, "frontier AMP");

    let (gpu_inf, _ng) = (clone_dit_model(&cpu_model, dev), no_grad());
    let (xc, ctxc, tc, tauc, actc) = (
        Tensor::randn([1, 3, 16, 16], 0.0, 0.5, &mut rng),
        Tensor::randn([1, 6, 16, 16], 0.0, 0.5, &mut rng),
        t_f32(&[0.5], [1]),
        t_f32(&[0.0], [1]),
        t_u32(&[1, 2], [1, 2]),
    );
    let yc = cpu_model.predict_velocity(&xc, &ctxc, &tc, &tauc, &actc).unwrap();
    let yg = gpu_inf
        .predict_velocity(
            &to_dev(&xc, dev),
            &to_dev(&ctxc, dev),
            &to_dev(&tc, dev),
            &to_dev(&tauc, dev),
            &to_dev(&actc, dev),
        )
        .unwrap();
    assert_close(&yg.velocity, &yc.velocity, 3e-3, 3e-3, "frontier DiT no_grad CPU vs GPU");
}
