//! Real GPU parity, dispatch-count verification, and `ForwardPlans::run_many` bit-identical replay
//! tests for fused WGSL `adagn_act` & `qk_rmsnorm_rope2d` and frontier `DiTWorldModel` upgrades.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::world::Action;
use folo_nn::{Module, RoPE2d};
use folo_world::model::{set_force_mha_qk_rope_override, set_fused_world_ops_override};
use folo_world::{
    AdaGnResBlock, BottleneckAttnBlock, DiTBlock, DiTWorldModel, FlowObjective, FlowObjectiveConfig,
    FlowWorldModel, OdeSolver, RolloutEngine, SampleConfig, WorldActionConfig, WorldModel, WorldModelConfig,
    WorldScale, WorldVae, WorldVaeConfig,
};

use crate::common::{
    assert_close, assert_gpu_world_model_parity, clone_dit_model, f32s, gpu, gpu_f16, perturb_layers,
    synth_image, tiny_dit_cfg,
};

fn to_gpu_dt(t: &Tensor, dev: Device, dt: DType, req: bool) -> Tensor {
    let mut g = t.detach().to_device(dev).unwrap();
    if dt != g.dtype() {
        g = g.to_dtype(dt).unwrap();
    }
    if req { g.requires_grad_() } else { g }
}

struct FusedGuard;
impl Drop for FusedGuard {
    fn drop(&mut self) {
        set_fused_world_ops_override(None);
        set_force_mha_qk_rope_override(false);
    }
}

fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
    f32s(a).into_iter().zip(f32s(b)).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

#[test]
fn gpu_fused_adagn_act_flow_world_model_parity_trace_and_plans() {
    let Some(dev) = gpu() else { return };
    let _guard = FusedGuard;
    let has_f16 = folo_core::backend::computes_f16(dev);
    let dtypes: &[DType] = if has_f16 { &[DType::F32, DType::F16] } else { &[DType::F32] };
    let mut rng = Rng::seed(4101);

    let cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 5 },
    )
    .with_reward_done(true);

    let base_cpu = FlowWorldModel::new(cfg.clone(), &mut Rng::seed(11)).unwrap();
    perturb_layers(&base_cpu, 12, 0.15, &["film.proj.", "out_film.proj.", "out_conv."]);

    let x_c = Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut rng);
    let ctx_c = Tensor::randn([2, 6, 32, 32], 0.0, 0.5, &mut rng);
    let t_c = Tensor::from_slice(&[0.25f32, 0.75], [2]).unwrap();
    let tau_c = Tensor::from_slice(&[0.0f32, 0.2], [2]).unwrap();
    let act_c = Tensor::from_slice(&[1u32, 3, 2, 4], [2, 2]).unwrap();

    for &dt in dtypes {
        let mut model = FlowWorldModel::new(cfg.clone(), &mut Rng::seed(99)).unwrap();
        crate::common::copy_module_tensors(&model, &base_cpu);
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
            act_c.to_device(dev).unwrap(),
        );

        let _ng = no_grad();
        set_fused_world_ops_override(Some(false));
        let y_unfused = model.predict_velocity(&xg, &ctxg, &tg, &taug, &actg).unwrap();
        set_fused_world_ops_override(Some(true));
        let y_fused = model.predict_velocity(&xg, &ctxg, &tg, &taug, &actg).unwrap();

        let tol = if dt == DType::F16 { 3e-2 } else { 1e-4 };
        let err = max_abs_diff(&y_fused.velocity, &y_unfused.velocity);
        assert!(err <= tol, "FlowWorldModel adagn_act {dt} max_err={err} > {tol}");
        let r_tol = if dt == DType::F16 { 3e-3 } else { 1e-4 };
        let r_err = max_abs_diff(y_fused.reward.as_ref().unwrap(), y_unfused.reward.as_ref().unwrap());
        assert!(r_err <= r_tol, "FlowWorldModel reward {dt} max_err={r_err} > {r_tol}");

        // Single-block AdaGnResBlock fused vs unfused parity (`F32 <= 1e-4`, `F16 <= 3e-3`).
        let mut blk = AdaGnResBlock::new(16, 24, 32, 8, &mut Rng::seed(501)).unwrap();
        perturb_layers(&blk, 502, 0.2, &["film.proj."]);
        if dt != DType::F32 {
            blk.to_dtype(dt).unwrap();
        }
        blk.to_device(dev).unwrap();
        let xb = to_gpu_dt(&Tensor::randn([2, 16, 16, 16], 0.0, 0.5, &mut rng), dev, dt, false);
        let cb = to_gpu_dt(&Tensor::randn([2, 32], 0.0, 0.5, &mut rng), dev, dt, false);
        set_fused_world_ops_override(Some(false));
        let yb_u = blk.forward(&xb, &cb).unwrap();
        set_fused_world_ops_override(Some(true));
        let yb_f = blk.forward(&xb, &cb).unwrap();
        let b_tol = if dt == DType::F16 { 3e-3 } else { 1e-4 };
        let b_err = max_abs_diff(&yb_f, &yb_u);
        assert!(b_err <= b_tol, "AdaGnResBlock adagn_act {dt} max_err={b_err} > {b_tol}");

        // ForwardPlans bit-identical replay via RolloutEngine.
        let mut engine = RolloutEngine::new(model, SampleConfig::new(OdeSolver::Euler, 2), 77).unwrap();
        engine.reset_frames(&[synth_image(32, 32, 1), synth_image(32, 32, 2)], Some(77)).unwrap();
        let mut frames = Vec::new();
        for a in [Action::Discrete(1), Action::Discrete(2), Action::Discrete(1), Action::Discrete(2)] {
            frames.push(engine.step(&a).unwrap().frame);
        }
        assert!(engine.plan_replays() >= 2, "FlowWorldModel {dt} refusal={:?}", engine.plan_refusal());
        assert!(f32s(&frames[3]).iter().all(|v| v.is_finite()));
    }

    // Isolated dispatch trace on private GPU context: confirm `adagn_act` runs & `ForwardPlans` is bit-identical.
    let pctx = folo_gpu::GpuContext::new().unwrap();
    let pdev = Device::Gpu(8);
    folo_gpu::register(pctx.clone(), pdev).unwrap();
    let mut trace_model = FlowWorldModel::new(cfg, &mut Rng::seed(21)).unwrap();
    perturb_layers(&trace_model, 22, 0.15, &["film.proj.", "out_film.proj.", "out_conv."]);
    trace_model.to_device(pdev).unwrap();
    trace_model.eval();

    let (xp, ctxp, tp, taup, actp) = (
        Tensor::randn([1, 3, 32, 32], 0.0, 0.5, &mut rng).to_device(pdev).unwrap(),
        Tensor::randn([1, 6, 32, 32], 0.0, 0.5, &mut rng).to_device(pdev).unwrap(),
        Tensor::from_slice(&[0.5f32], [1]).unwrap().to_device(pdev).unwrap(),
        Tensor::from_slice(&[0.0f32], [1]).unwrap().to_device(pdev).unwrap(),
        Tensor::from_slice(&[1u32, 2], [1, 2]).unwrap().to_device(pdev).unwrap(),
    );

    let _ng = no_grad();
    set_fused_world_ops_override(Some(true));
    pctx.trace_begin();
    let _ = trace_model.predict_velocity(&xp, &ctxp, &tp, &taup, &actp).unwrap();
    let ops = pctx.trace_end();
    let adagn_count = ops.iter().filter(|o| o.name == "adagn_act").count();
    assert!(adagn_count >= 15, "expected fused adagn_act dispatches, got {adagn_count}");
    assert!(pctx.kernels_without_registry().is_empty());

    let plans = folo_gpu::ForwardPlans::new();
    plans.set_enabled(true);
    let mut snaps = Vec::new();
    for _ in 0..4 {
        let outs = plans
            .run_many(
                &[1],
                &[&xp, &ctxp, &tp, &taup, &actp],
                &|v| {
                    for nt in trace_model.named_tensors() {
                        v(&nt.tensor);
                    }
                },
                |ins| {
                    let y = trace_model.predict_velocity(ins[0], ins[1], ins[2], ins[3], ins[4]).map_err(
                        |e| folo_core::Error::InvalidArgument { op: "flow_adagn_plan", msg: e.to_string() },
                    )?;
                    Ok::<Vec<Tensor>, folo_core::Error>(vec![y.velocity])
                },
            )
            .unwrap();
        snaps.push(outs[0].to_vec::<f32>().unwrap());
    }
    assert!(plans.replays() >= 2 && snaps[0] == snaps[3], "ForwardPlans bit-identical replay failed");
}

#[test]
fn gpu_fused_qk_rmsnorm_rope2d_dit_and_mha_parity_trace_and_plans() {
    let Some(dev) = gpu() else { return };
    let _guard = FusedGuard;
    let has_f16 = folo_core::backend::computes_f16(dev);
    let dtypes: &[DType] = if has_f16 { &[DType::F32, DType::F16] } else { &[DType::F32] };
    let mut rng = Rng::seed(4202);

    let cfg_diff = tiny_dit_cfg(16, 2, 5).with_dims(64, 2, 4).with_diff_attn(true).with_reward_done(true);
    let base_diff = DiTWorldModel::new(cfg_diff.clone(), &mut Rng::seed(31)).unwrap();
    perturb_layers(&base_diff, 32, 0.15, &["adaln.proj.", "final_film.proj.", "final_proj."]);

    let cfg_std = tiny_dit_cfg(16, 2, 5).with_dims(64, 2, 4);
    let base_std = DiTWorldModel::new(cfg_std.clone(), &mut Rng::seed(33)).unwrap();
    perturb_layers(&base_std, 34, 0.15, &["adaln.proj.", "final_film.proj.", "final_proj."]);

    let x_c = Tensor::randn([2, 3, 16, 16], 0.0, 0.5, &mut rng);
    let ctx_c = Tensor::randn([2, 6, 16, 16], 0.0, 0.5, &mut rng);
    let t_c = Tensor::from_slice(&[0.25f32, 0.75], [2]).unwrap();
    let tau_c = Tensor::from_slice(&[0.0f32, 0.25], [2]).unwrap();
    let act_c = Tensor::from_slice(&[0u32, 1, 2, 3], [2, 2]).unwrap();

    for &dt in dtypes {
        // Full-model velocity divides `delta` by `max(1 - t, 0.05)` (4x at t=0.75 -> 1 F16 ULP = 7.8e-3).
        let model_tol = if dt == DType::F16 { 2e-2 } else { 1e-4 };
        let block_tol = if dt == DType::F16 { 3e-3 } else { 1e-4 };
        let (xg, ctxg, tg, taug, actg) = (
            to_gpu_dt(&x_c, dev, dt, false),
            to_gpu_dt(&ctx_c, dev, dt, false),
            to_gpu_dt(&t_c, dev, dt, false),
            to_gpu_dt(&tau_c, dev, dt, false),
            act_c.to_device(dev).unwrap(),
        );

        // 0. Single-block DiTBlock DiffAttn parity (`F32 <= 1e-4`, `F16 <= 3e-3`).
        let mut dblk = DiTBlock::new_configured(64, 64, 4, 128, true, 0, 0, &mut Rng::seed(601)).unwrap();
        perturb_layers(&dblk, 602, 0.2, &["adaln.proj."]);
        let mut rope_g = RoPE2d::new(8, 8, 8).unwrap();
        if dt != DType::F32 {
            dblk.to_dtype(dt).unwrap();
            rope_g.to_dtype(dt).unwrap();
        }
        dblk.to_device(dev).unwrap();
        rope_g.to_device(dev).unwrap();
        let xtok = to_gpu_dt(&Tensor::randn([2, 16, 64], 0.0, 0.5, &mut rng), dev, dt, false);
        let ctok = to_gpu_dt(&Tensor::randn([2, 64], 0.0, 0.5, &mut rng), dev, dt, false);
        {
            let _ng = no_grad();
            set_fused_world_ops_override(Some(false));
            let y_u = dblk.forward(&xtok, &ctok, &rope_g, 4, 4).unwrap();
            set_fused_world_ops_override(Some(true));
            let y_f = dblk.forward(&xtok, &ctok, &rope_g, 4, 4).unwrap();
            let err = max_abs_diff(&y_f, &y_u);
            assert!(
                err <= block_tol,
                "DiTBlock diff_attn qk_rmsnorm_rope2d {dt} max_err={err} > {block_tol}"
            );
        }

        // 1. DiTWorldModel with DiffMultiHeadAttention (`qk_rmsnorm_rope2d` active by default on GPU).
        let mut gdiff = clone_dit_model(&base_diff, Device::Cpu);
        if dt != DType::F32 {
            gdiff.to_dtype(dt).unwrap();
        }
        gdiff.to_device(dev).unwrap();
        gdiff.eval();

        {
            let _ng = no_grad();
            set_fused_world_ops_override(Some(false));
            let y_u = gdiff.predict_velocity(&xg, &ctxg, &tg, &taug, &actg).unwrap();
            set_fused_world_ops_override(Some(true));
            let y_f = gdiff.predict_velocity(&xg, &ctxg, &tg, &taug, &actg).unwrap();
            let err = max_abs_diff(&y_f.velocity, &y_u.velocity);
            assert!(err <= model_tol, "DiT diff_attn qk_rmsnorm_rope2d {dt} max_err={err} > {model_tol}");
        }

        // 2. Standard DiTWorldModel exercising the 7-buffer WebGPU `qk_rmsnorm_rope2d` path.
        let mut gstd = clone_dit_model(&base_std, Device::Cpu);
        if dt != DType::F32 {
            gstd.to_dtype(dt).unwrap();
        }
        gstd.to_device(dev).unwrap();
        gstd.eval();

        {
            let _ng = no_grad();
            set_force_mha_qk_rope_override(false);
            set_fused_world_ops_override(Some(false));
            let y_u = gstd.predict_velocity(&xg, &ctxg, &tg, &taug, &actg).unwrap();
            set_fused_world_ops_override(Some(true));
            set_force_mha_qk_rope_override(true);
            let y_f = gstd.predict_velocity(&xg, &ctxg, &tg, &taug, &actg).unwrap();
            set_force_mha_qk_rope_override(false);
            let err = max_abs_diff(&y_f.velocity, &y_u.velocity);
            assert!(err <= model_tol, "DiT std mha qk_rmsnorm_rope2d {dt} max_err={err} > {model_tol}");
        }
    }

    // Isolated dispatch count & ForwardPlans replay for DiffAttn `qk_rmsnorm_rope2d`.
    let pctx = folo_gpu::GpuContext::new().unwrap();
    let pdev = Device::Gpu(9);
    folo_gpu::register(pctx.clone(), pdev).unwrap();
    let trace_dit = clone_dit_model(&base_diff, pdev);
    trace_dit.eval();
    let (xp, ctxp, tp, taup, actp) = (
        Tensor::randn([1, 3, 16, 16], 0.0, 0.5, &mut rng).to_device(pdev).unwrap(),
        Tensor::randn([1, 6, 16, 16], 0.0, 0.5, &mut rng).to_device(pdev).unwrap(),
        Tensor::from_slice(&[0.5f32], [1]).unwrap().to_device(pdev).unwrap(),
        Tensor::from_slice(&[0.0f32], [1]).unwrap().to_device(pdev).unwrap(),
        Tensor::from_slice(&[1u32, 2], [1, 2]).unwrap().to_device(pdev).unwrap(),
    );

    let _ng = no_grad();
    set_fused_world_ops_override(Some(false));
    pctx.trace_begin();
    let _ = trace_dit.predict_velocity(&xp, &ctxp, &tp, &taup, &actp).unwrap();
    let unfused_ops = pctx.trace_end();

    set_fused_world_ops_override(Some(true));
    pctx.trace_begin();
    let _ = trace_dit.predict_velocity(&xp, &ctxp, &tp, &taup, &actp).unwrap();
    let fused_ops = pctx.trace_end();

    let qk_rope_count = fused_ops.iter().filter(|o| o.name == "qk_rmsnorm_rope2d").count();
    assert_eq!(
        qk_rope_count,
        2 * cfg_diff.depth,
        "expected 2 qk_rmsnorm_rope2d dispatches per DiffAttn block"
    );
    assert!(
        fused_ops.len() + 2 * cfg_diff.depth <= unfused_ops.len(),
        "expected >= {} fewer dispatches (unfused={}, fused={})",
        2 * cfg_diff.depth,
        unfused_ops.len(),
        fused_ops.len()
    );
    assert!(pctx.kernels_without_registry().is_empty());

    let plans = folo_gpu::ForwardPlans::new();
    plans.set_enabled(true);
    let mut snaps = Vec::new();
    for _ in 0..4 {
        let outs = plans
            .run_many(
                &[1],
                &[&xp, &ctxp, &tp, &taup, &actp],
                &|v| {
                    for nt in trace_dit.named_tensors() {
                        v(&nt.tensor);
                    }
                },
                |ins| {
                    let y =
                        trace_dit.predict_velocity(ins[0], ins[1], ins[2], ins[3], ins[4]).map_err(|e| {
                            folo_core::Error::InvalidArgument { op: "dit_qk_rope_plan", msg: e.to_string() }
                        })?;
                    Ok::<Vec<Tensor>, folo_core::Error>(vec![y.velocity])
                },
            )
            .unwrap();
        snaps.push(outs[0].to_vec::<f32>().unwrap());
    }
    assert!(plans.replays() >= 2 && snaps[0] == snaps[3], "DiT ForwardPlans bit-identical replay failed");

    // Non-square (grid_h = 3 != grid_w = 5) fused-vs-unfused parity for DiTBlock (diff_attn) and
    // BottleneckAttnBlock (forced qk_rmsnorm_rope2d), plus WorldVae fused adagn_act parity.
    let (gh_ns, gw_ns) = (3usize, 5usize);
    let mut ns_block = DiTBlock::new_configured(32, 32, 2, 64, true, 0, 0, &mut Rng::seed(701)).unwrap();
    perturb_layers(&ns_block, 704, 0.1, &["adaln.proj."]);
    ns_block.to_device(dev).unwrap();
    ns_block.eval();
    let mut rope_diff_ns = RoPE2d::new(8, 8, 8).unwrap();
    rope_diff_ns.to_device(dev).unwrap();
    let x_ns = Tensor::randn([2, gh_ns * gw_ns, 32], 0.0, 0.5, &mut rng).to_device(dev).unwrap();
    let c_ns = Tensor::randn([2, 32], 0.0, 0.5, &mut rng).to_device(dev).unwrap();
    set_fused_world_ops_override(Some(false));
    let y_diff_u = ns_block.forward(&x_ns, &c_ns, &rope_diff_ns, gh_ns, gw_ns).unwrap();
    set_fused_world_ops_override(Some(true));
    let y_diff_f = ns_block.forward(&x_ns, &c_ns, &rope_diff_ns, gh_ns, gw_ns).unwrap();
    assert!(
        max_abs_diff(&y_diff_f, &y_diff_u) <= 1e-4,
        "non-square DiTBlock diff_attn qk_rmsnorm_rope2d parity failed"
    );

    let mut bn = BottleneckAttnBlock::new(32, 2, 8, &mut Rng::seed(702)).unwrap();
    bn.to_device(dev).unwrap();
    bn.eval();
    let mut rope_bn_ns = RoPE2d::new(16, 8, 8).unwrap();
    rope_bn_ns.to_device(dev).unwrap();
    let x_bn = Tensor::randn([2, 32, gh_ns, gw_ns], 0.0, 0.5, &mut rng).to_device(dev).unwrap();
    set_force_mha_qk_rope_override(false);
    set_fused_world_ops_override(Some(false));
    let y_bn_u = bn.forward(&x_bn, &rope_bn_ns).unwrap();
    set_fused_world_ops_override(Some(true));
    set_force_mha_qk_rope_override(true);
    let y_bn_f = bn.forward(&x_bn, &rope_bn_ns).unwrap();
    set_force_mha_qk_rope_override(false);
    assert!(
        max_abs_diff(&y_bn_f, &y_bn_u) <= 1e-4,
        "non-square BottleneckAttnBlock qk_rmsnorm_rope2d parity failed"
    );

    let mut vae_cfg = WorldVaeConfig::new(4, 4);
    vae_cfg.base_channels = 16;
    vae_cfg.groups = 4;
    let mut vae = WorldVae::new(vae_cfg, &mut Rng::seed(703)).unwrap();
    vae.to_device(dev).unwrap();
    vae.eval();
    let rgb =
        Tensor::randn([2, 3, 16, 16], 0.5, 0.2, &mut rng).clamp(0.0, 1.0).unwrap().to_device(dev).unwrap();
    set_fused_world_ops_override(Some(false));
    let (mu_u, lv_u) = vae.encode_dist(&rgb).unwrap();
    let dec_u = vae.decode_unscaled(&mu_u).unwrap();
    set_fused_world_ops_override(Some(true));
    let (mu_f, lv_f) = vae.encode_dist(&rgb).unwrap();
    let dec_f = vae.decode_unscaled(&mu_f).unwrap();
    assert!(max_abs_diff(&mu_f, &mu_u) <= 1e-4, "WorldVae encode mu adagn_act parity failed");
    assert!(max_abs_diff(&lv_f, &lv_u) <= 1e-4, "WorldVae encode logvar adagn_act parity failed");
    assert!(max_abs_diff(&dec_f, &dec_u) <= 1e-4, "WorldVae decode adagn_act parity failed");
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

    let cpu_model = DiTWorldModel::new(cfg.clone(), &mut Rng::seed(61)).unwrap();
    perturb_layers(
        &cpu_model,
        62,
        0.1,
        &["adaln.proj.", "final_film.proj.", "final_proj.", "loop_mod.proj.", "dyn.alpha_", "fuse_out."],
    );
    let gpu_model = clone_dit_model(&cpu_model, dev);

    // 1. CPU vs GPU forward & backward parity (velocity, reward, done, memory).
    assert_gpu_world_model_parity(
        &cpu_model,
        &gpu_model,
        dev,
        16,
        Some([2, 8, 8, 8]),
        &Tensor::from_slice(&[1u32, 3, 2, 4], [2, 2]).unwrap(),
        4e-3,
        1e-2,
        &mut rng,
    );

    // 2. RolloutEngine ForwardPlans replay on GPU (F32), including mode-toggle plan-key isolation.
    let _guard = FusedGuard;
    set_fused_world_ops_override(Some(true));
    let mut eng = RolloutEngine::new(gpu_model, SampleConfig::new(OdeSolver::Euler, 2), 91).unwrap();
    eng.reset_frames(&[synth_image(16, 16, 1), synth_image(16, 16, 2)], Some(91)).unwrap();
    for a in [Action::Discrete(0), Action::Discrete(1), Action::Discrete(2), Action::Discrete(3)] {
        assert!(f32s(&eng.step(&a).unwrap().frame).iter().all(|v| v.is_finite()));
    }
    let replays_fused = eng.plan_replays();
    assert!(replays_fused >= 2, "frontier DiT F32 refusal={:?}", eng.plan_refusal());
    // Toggling fused-ops override must miss the previous plan slot (not replay stale fused ops),
    // then warm/capture and replay its own plan slot.
    set_fused_world_ops_override(Some(false));
    let _ = eng.step(&Action::Discrete(0)).unwrap();
    assert_eq!(eng.plan_replays(), replays_fused, "toggling fused-ops override must not replay stale plan");
    for a in [Action::Discrete(1), Action::Discrete(2), Action::Discrete(3)] {
        let _ = eng.step(&a).unwrap();
    }
    assert!(eng.plan_replays() > replays_fused, "new override mode should cache and replay its own plan");
    set_fused_world_ops_override(None);

    // 3. F16 rollout replay + AMP training step on GPU.
    let Some(_) = gpu_f16() else { return };
    let mut gf16 = clone_dit_model(&cpu_model, Device::Cpu);
    gf16.to_dtype(DType::F16).unwrap();
    gf16.to_device(dev).unwrap();
    let mut ef16 = RolloutEngine::new(gf16, SampleConfig::new(OdeSolver::Euler, 2), 92).unwrap();
    ef16.reset_frames(&[synth_image(16, 16, 3), synth_image(16, 16, 4)], Some(92)).unwrap();
    for a in [Action::Discrete(0), Action::Discrete(1), Action::Discrete(2)] {
        assert!(f32s(&ef16.step(&a).unwrap().frame).iter().all(|v| v.is_finite()));
    }
    assert!(ef16.plan_replays() >= 1, "frontier DiT F16 refusal={:?}", ef16.plan_refusal());

    let gamp = clone_dit_model(&cpu_model, dev);
    let obj = FlowObjective::new(FlowObjectiveConfig {
        context_noise_prob: 0.0,
        cfg_drop_prob: 0.0,
        ..Default::default()
    })
    .unwrap();
    let xa = Tensor::randn([2, 3, 16, 16], 0.0, 0.5, &mut rng).to_device(dev).unwrap();
    let ca = Tensor::randn([2, 6, 16, 16], 0.0, 0.5, &mut rng).to_device(dev).unwrap();
    let aa = Tensor::from_slice(&[0u32, 1, 2, 3], [2, 2]).unwrap().to_device(dev).unwrap();
    let ra = Tensor::from_slice(&[0.5f32, -0.5], [2]).unwrap().to_device(dev).unwrap();
    let da = Tensor::from_slice(&[0u8, 1], [2]).unwrap().to_device(dev).unwrap();
    let (lval, grads) = with_autocast(true, || {
        let l = obj.compute_loss(&gamp, &xa, &ca, &aa, Some(&ra), Some(&da), &mut Rng::seed(93)).unwrap();
        (l.total_value, l.total.backward().unwrap())
    });
    assert!(lval.is_finite(), "AMP loss non-finite: {lval}");
    for (name, p) in gamp.named_parameters() {
        let g = grads.get(&p).unwrap_or_else(|| panic!("missing AMP grad for `{name}`"));
        assert!(f32s(g).iter().all(|v| v.is_finite()), "non-finite AMP grad for `{name}`");
    }

    // Sanity check CPU vs GPU F32 inference with no_grad matches closely too.
    let gpu_inf = clone_dit_model(&cpu_model, dev);
    let _ng = no_grad();
    let xc = Tensor::randn([1, 3, 16, 16], 0.0, 0.5, &mut rng);
    let ctxc = Tensor::randn([1, 6, 16, 16], 0.0, 0.5, &mut rng);
    let tc = Tensor::from_slice(&[0.5f32], [1]).unwrap();
    let tauc = Tensor::from_slice(&[0.0f32], [1]).unwrap();
    let actc = Tensor::from_slice(&[1u32, 2], [1, 2]).unwrap();
    let yc = cpu_model.predict_velocity(&xc, &ctxc, &tc, &tauc, &actc).unwrap();
    let yg = gpu_inf
        .predict_velocity(
            &xc.to_device(dev).unwrap(),
            &ctxc.to_device(dev).unwrap(),
            &tc.to_device(dev).unwrap(),
            &tauc.to_device(dev).unwrap(),
            &actc.to_device(dev).unwrap(),
        )
        .unwrap();
    assert_close(&yg.velocity, &yc.velocity, 3e-3, 3e-3, "frontier DiT no_grad CPU vs GPU");
}
