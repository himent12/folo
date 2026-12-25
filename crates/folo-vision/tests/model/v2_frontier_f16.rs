//! Tests for Tensor-Core `F16` FlashAttention, single-permute layout, and dtype-keyed PE caching
//! in `AreaAttentionBlock` (`A2`) and `AifiBlock` (`AIFI`).

use folo_core::Device;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_nn::{Forward, GradScaler, init};
use folo_vision::model::blocks::{Fuse, Init};
use folo_vision::model::v2::{
    AifiBlock, AreaAttentionBlock, DEFAULT_AREA_ATTN_AREAS, default_aifi_heads, default_area_heads,
    effective_areas,
};

use crate::*;

/// Explicit reference implementation of `AreaAttentionBlock::forward` using the original
/// double-contiguous `prep` and double-transpose output path in `F32`.
fn area_attn_double_transpose_ref(blk: &AreaAttentionBlock, x: &Tensor) -> Tensor {
    let (b, c, h, w) = x.dims4().unwrap();
    let a = effective_areas(h, w, blk.areas);
    let l = (h * w) / a;
    let hd = blk.head_dim();
    let scale = (hd as f64).powf(-0.5) as f32;
    let qkv = blk.qkv.forward(x).unwrap();
    let v_sp = qkv.narrow(1, 2 * c, c).unwrap();
    let prep = |sp: Tensor| -> Tensor {
        sp.to_dtype(DType::F32)
            .unwrap()
            .reshape([b, c, a, l])
            .unwrap()
            .transpose(1, 2)
            .unwrap()
            .contiguous()
            .unwrap()
            .reshape([b * a, blk.heads, hd, l])
            .unwrap()
            .transpose(2, 3)
            .unwrap()
            .contiguous()
            .unwrap()
    };
    let q = prep(qkv.narrow(1, 0, c).unwrap());
    let k = prep(qkv.narrow(1, c, c).unwrap());
    let v = prep(v_sp.clone());
    let o = Tensor::flash_attn_with(&q, &k, &v, scale, false, 0, true).unwrap();
    let attn = o
        .reshape([b, a, l, c])
        .unwrap()
        .transpose(2, 3)
        .unwrap()
        .transpose(1, 2)
        .unwrap()
        .contiguous()
        .unwrap()
        .reshape([b, c, h, w])
        .unwrap();
    let pe = blk.pe.forward(&v_sp).unwrap().to_dtype(DType::F32).unwrap();
    let proj = blk.proj.forward(&attn.add(&pe).unwrap()).unwrap().to_dtype(DType::F32).unwrap();
    let g1 = blk.gamma1.reshape([1, c, 1, 1]).unwrap();
    let mid = x.add(&proj.mul(&g1).unwrap()).unwrap();
    let ffn_out = blk.ffn2.forward(&blk.ffn1.forward(&mid).unwrap()).unwrap().to_dtype(DType::F32).unwrap();
    let g2 = blk.gamma2.reshape([1, c, 1, 1]).unwrap();
    mid.add(&ffn_out.mul(&g2).unwrap()).unwrap()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

#[test]
fn area_attn_and_aifi_cpu_f32_exact_parity_and_grad_check() {
    let mut rng = CoreRng::seed(901);

    // 1. Exact CPU F32 parity (< 1e-6) between single-permute AreaAttentionBlock and double-transpose ref.
    let mut aa = AreaAttentionBlock::new(16, 4, 4, &mut Init::new(&mut rng)).unwrap();
    init::copy_(&aa.gamma1, &unif(&mut rng, [16], 0.35)).unwrap();
    init::copy_(&aa.gamma2, &unif(&mut rng, [16], 0.35)).unwrap();
    aa.eval();
    for (b, h, w) in [(2usize, 4usize, 6usize), (1, 5, 5), (2, 4, 4)] {
        let x = unif(&mut rng, [b, 16, h, w], 0.5);
        let (got, want) = {
            let _g = no_grad();
            (aa.forward(&x).unwrap(), area_attn_double_transpose_ref(&aa, &x))
        };
        let d = max_abs_diff(&f32s(&got), &f32s(&want));
        assert!(d < 1e-6, "AreaAttentionBlock single-permute vs double-transpose diff {d} on {b}x16x{h}x{w}");
    }

    // Also verify after Conv+BN fusion.
    aa.fuse_().unwrap();
    let x_f = unif(&mut rng, [2, 16, 4, 6], 0.4);
    let (got_f, want_f) = {
        let _g = no_grad();
        (aa.forward(&x_f).unwrap(), area_attn_double_transpose_ref(&aa, &x_f))
    };
    let d_f = max_abs_diff(&f32s(&got_f), &f32s(&want_f));
    assert!(d_f < 1e-6, "Fused AreaAttentionBlock parity diff {d_f}");

    // 2. Finite-difference gradient check for AreaAttentionBlock (batch=2 exercises non-contiguous qkv narrow).
    let x_g = unif(&mut rng, [2, 16, 4, 4], 0.3);
    let w_g = unif(&mut rng, [2, 16, 4, 4], 0.4);
    let cfg = GradCheck { eps: 5e-3, atol: 3e-3, rtol: 2e-2, max_checks: 32, seed: 902 };
    grad_check_with(
        |v| aa.forward(&v[0]).map_err(|e| folo_core::Error::Autograd(e.to_string()))?.mul(&w_g)?.mean_all(),
        std::slice::from_ref(&x_g),
        &cfg,
    )
    .unwrap();

    // 3. Finite-difference gradient check for AifiBlock (batch=2, non-square spatial grid).
    let aifi = AifiBlock::new(16, 4, &mut Init::new(&mut rng)).unwrap();
    init::copy_(&aifi.gamma1, &unif(&mut rng, [16], 0.35)).unwrap();
    init::copy_(&aifi.gamma2, &unif(&mut rng, [16], 0.35)).unwrap();
    aifi.eval();
    let x_a = unif(&mut rng, [2, 16, 2, 3], 0.3);
    let w_a = unif(&mut rng, [2, 16, 2, 3], 0.4);
    grad_check_with(
        |v| aifi.forward(&v[0]).map_err(|e| folo_core::Error::Autograd(e.to_string()))?.mul(&w_a)?.mean_all(),
        std::slice::from_ref(&x_a),
        &cfg,
    )
    .unwrap();
}

#[test]
fn area_attn_and_aifi_gpu_f16_amp_gradscaler_and_coop_dispatch() {
    let Some((dev, ctx, _guard)) = common::gpu::gpu_tc_only() else { return };
    let mut rng = CoreRng::seed(911);

    // --- Part A: AreaAttentionBlock P4 (C=64, heads=2, hd=32, areas=4) ---
    {
        let (b, c, h, w) = (2usize, 64usize, 8usize, 8usize);
        let aa_cpu = AreaAttentionBlock::new(
            c,
            default_area_heads(c),
            DEFAULT_AREA_ATTN_AREAS,
            &mut Init::new(&mut rng),
        )
        .unwrap();
        assert_eq!(aa_cpu.head_dim(), 32);
        init::copy_(&aa_cpu.gamma1, &unif(&mut rng, [c], 0.25)).unwrap();
        init::copy_(&aa_cpu.gamma2, &unif(&mut rng, [c], 0.25)).unwrap();
        aa_cpu.train();

        let mut aa_gpu = AreaAttentionBlock::new(
            c,
            default_area_heads(c),
            DEFAULT_AREA_ATTN_AREAS,
            &mut Init::new(&mut CoreRng::seed(911)),
        )
        .unwrap();
        for (src, dst) in aa_cpu.named_tensors().into_iter().zip(aa_gpu.named_tensors()) {
            assert_eq!(src.name, dst.name);
            init::copy_(&dst.tensor, &src.tensor).unwrap();
        }
        aa_gpu.to_device(dev).unwrap();
        aa_gpu.train();

        let x_cpu = unif(&mut rng, [b, c, h, w], 0.4);
        let target_cpu = unif(&mut rng, [b, c, h, w], 0.4);
        let x_gpu_f32 = x_cpu.to_device(dev).unwrap();
        let x_gpu_f16 = x_gpu_f32.to_dtype(DType::F16).unwrap();
        let target_gpu = target_cpu.to_device(dev).unwrap();

        // CPU F32 reference forward + backward.
        let x_cpu_req = x_cpu.detach().requires_grad_();
        let y_ref = aa_cpu.forward(&x_cpu_req).unwrap();
        let loss_ref = y_ref.sub(&target_cpu).unwrap().square().unwrap().mean_all().unwrap();
        let g_ref = loss_ref.backward().unwrap();

        // GPU AMP + GradScaler(65536.0) forward + backward; verify coop_f16 dispatches and finite grads.
        let scaler = GradScaler::new();
        assert_eq!(scaler.scale(), 65536.0);
        let x_amp_req = x_gpu_f16.detach().requires_grad_();
        ctx.trace_begin();
        let y_amp = folo_core::with_autocast(true, || aa_gpu.forward(&x_amp_req)).unwrap();
        let fwd_ops = ctx.trace_end();
        assert!(
            fwd_ops.iter().any(|op| op.name == "flash_attn_fwd_coop_lse"),
            "AreaAttention AMP train must dispatch flash_attn_fwd_coop_lse; ops={:?}",
            fwd_ops.iter().map(|o| o.name).collect::<Vec<_>>()
        );
        let y_amp_cpu = f32s(&y_amp.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap());
        let fwd_err = max_abs_diff(&y_amp_cpu, &f32s(&y_ref));
        assert!(fwd_err < 3e-2, "AreaAttention AMP fwd diff vs CPU F32: {fwd_err}");

        let loss_amp = y_amp
            .to_dtype(DType::F32)
            .unwrap()
            .sub(&target_gpu)
            .unwrap()
            .square()
            .unwrap()
            .mean_all()
            .unwrap();
        let scaled_loss = loss_amp.mul_scalar(scaler.scale() as f32).unwrap();
        ctx.trace_begin();
        let g_amp = scaled_loss.backward().unwrap();
        let bwd_ops = ctx.trace_end();
        assert!(
            bwd_ops.iter().any(|op| op.name == "flash_attn_bwd_dq_scalar")
                && bwd_ops.iter().any(|op| op.name == "flash_attn_bwd_dkv_scalar"),
            "AreaAttention AMP bwd (N<=512) must dispatch flash_attn_bwd_*_scalar F16; ops={:?}",
            bwd_ops.iter().map(|o| o.name).collect::<Vec<_>>()
        );
        let inv_scale = scaler.inv_scale();
        for ((name, p_cpu), (_, p_gpu)) in
            aa_cpu.named_parameters().into_iter().zip(aa_gpu.named_parameters())
        {
            let gg = g_amp.get(&p_gpu).unwrap_or_else(|| panic!("missing AMP grad for {name}"));
            let gv: Vec<f32> = f32s(&gg.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap())
                .into_iter()
                .map(|v| v * inv_scale)
                .collect();
            assert!(
                gv.iter().all(|v| v.is_finite()),
                "non-finite AMP GradScaler grad on AreaAttention `{name}`"
            );
            let gr = f32s(g_ref.get(&p_cpu).unwrap());
            let max_ref = gr.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let d = max_abs_diff(&gv, &gr);
            let tol = 1e-4 + 5e-2 * max_ref;
            assert!(
                d < tol,
                "AreaAttention AMP GradScaler grad mismatch on `{name}`: max_diff={d} >= tol={tol} (max_ref={max_ref})"
            );
        }

        // Fused F16 inference dispatches flash_attn_fwd_coop and matches CPU F32 fused reference.
        let mut aa_cpu_f = aa_cpu;
        aa_cpu_f.eval();
        aa_cpu_f.fuse_().unwrap();
        let y_cpu_fused = {
            let _g = no_grad();
            aa_cpu_f.forward(&x_cpu).unwrap()
        };
        let mut aa_gpu_f16 = aa_cpu_f;
        aa_gpu_f16.to_device(dev).unwrap();
        aa_gpu_f16.to_dtype(DType::F16).unwrap();
        ctx.trace_begin();
        let y_f16 = {
            let _g = no_grad();
            aa_gpu_f16.forward(&x_gpu_f16).unwrap()
        };
        let inf_ops = ctx.trace_end();
        assert!(
            inf_ops.iter().any(|op| op.name == "flash_attn_fwd_coop"),
            "AreaAttention F16 inference must dispatch flash_attn_fwd_coop"
        );
        let inf_err = max_abs_diff(
            &f32s(&y_f16.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap()),
            &f32s(&y_cpu_fused),
        );
        assert!(inf_err < 3e-2, "AreaAttention F16 inference diff vs CPU F32: {inf_err}");
    }

    // --- Part B: AifiBlock P5 (C=128, heads=2, hd=64) ---
    {
        let (b, c, h, w) = (2usize, 128usize, 4usize, 4usize);
        let aifi_cpu = AifiBlock::new(c, default_aifi_heads(c), &mut Init::new(&mut rng)).unwrap();
        assert_eq!(aifi_cpu.head_dim(), 64);
        init::copy_(&aifi_cpu.gamma1, &unif(&mut rng, [c], 0.25)).unwrap();
        init::copy_(&aifi_cpu.gamma2, &unif(&mut rng, [c], 0.25)).unwrap();
        aifi_cpu.train();

        let mut aifi_gpu =
            AifiBlock::new(c, default_aifi_heads(c), &mut Init::new(&mut CoreRng::seed(912))).unwrap();
        for (src, dst) in aifi_cpu.named_tensors().into_iter().zip(aifi_gpu.named_tensors()) {
            assert_eq!(src.name, dst.name);
            init::copy_(&dst.tensor, &src.tensor).unwrap();
        }
        aifi_gpu.to_device(dev).unwrap();
        aifi_gpu.train();

        let x_cpu = unif(&mut rng, [b, c, h, w], 0.4);
        let target_cpu = unif(&mut rng, [b, c, h, w], 0.4);
        let x_gpu_f32 = x_cpu.to_device(dev).unwrap();
        let x_gpu_f16 = x_gpu_f32.to_dtype(DType::F16).unwrap();
        let target_gpu = target_cpu.to_device(dev).unwrap();

        let x_cpu_req = x_cpu.detach().requires_grad_();
        let y_ref = aifi_cpu.forward(&x_cpu_req).unwrap();
        let loss_ref = y_ref.sub(&target_cpu).unwrap().square().unwrap().mean_all().unwrap();
        let g_ref = loss_ref.backward().unwrap();

        let scaler = GradScaler::new();
        assert_eq!(scaler.scale(), 65536.0);
        let x_amp_req = x_gpu_f16.detach().requires_grad_();
        ctx.trace_begin();
        let y_amp = folo_core::with_autocast(true, || aifi_gpu.forward(&x_amp_req)).unwrap();
        let fwd_ops = ctx.trace_end();
        assert!(
            fwd_ops.iter().any(|op| op.name == "flash_attn_fwd_coop_lse"),
            "AifiBlock AMP train must dispatch flash_attn_fwd_coop_lse"
        );
        let y_amp_cpu = f32s(&y_amp.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap());
        let fwd_err = max_abs_diff(&y_amp_cpu, &f32s(&y_ref));
        assert!(fwd_err < 3e-2, "AifiBlock AMP fwd diff vs CPU F32: {fwd_err}");

        let loss_amp = y_amp
            .to_dtype(DType::F32)
            .unwrap()
            .sub(&target_gpu)
            .unwrap()
            .square()
            .unwrap()
            .mean_all()
            .unwrap();
        let scaled_loss = loss_amp.mul_scalar(scaler.scale() as f32).unwrap();
        ctx.trace_begin();
        let g_amp = scaled_loss.backward().unwrap();
        let bwd_ops = ctx.trace_end();
        assert!(
            bwd_ops.iter().any(|op| op.name == "flash_attn_bwd_dq_scalar")
                && bwd_ops.iter().any(|op| op.name == "flash_attn_bwd_dkv_scalar"),
            "AifiBlock AMP bwd (N<=512) must dispatch flash_attn_bwd_*_scalar F16"
        );
        let inv_scale = scaler.inv_scale();
        for ((name, p_cpu), (_, p_gpu)) in
            aifi_cpu.named_parameters().into_iter().zip(aifi_gpu.named_parameters())
        {
            let gg = g_amp.get(&p_gpu).unwrap_or_else(|| panic!("missing AMP grad for {name}"));
            let gv: Vec<f32> = f32s(&gg.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap())
                .into_iter()
                .map(|v| v * inv_scale)
                .collect();
            assert!(gv.iter().all(|v| v.is_finite()), "non-finite AMP GradScaler grad on AifiBlock `{name}`");
            let gr = f32s(g_ref.get(&p_cpu).unwrap());
            let max_ref = gr.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let d = max_abs_diff(&gv, &gr);
            let tol = 1e-4 + 5e-2 * max_ref;
            assert!(
                d < tol,
                "AifiBlock AMP GradScaler grad mismatch on `{name}`: max_diff={d} >= tol={tol} (max_ref={max_ref})"
            );
        }

        // F16 inference dispatches flash_attn_fwd_coop and matches CPU F32 reference.
        let mut aifi_f16 = aifi_gpu;
        aifi_f16.eval();
        aifi_f16.to_dtype(DType::F16).unwrap();
        ctx.trace_begin();
        let y_f16 = {
            let _g = no_grad();
            aifi_f16.forward(&x_gpu_f16).unwrap()
        };
        let inf_ops = ctx.trace_end();
        assert!(
            inf_ops.iter().any(|op| op.name == "flash_attn_fwd_coop"),
            "AifiBlock F16 inference must dispatch flash_attn_fwd_coop"
        );
        let inf_err = max_abs_diff(
            &f32s(&y_f16.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap()),
            &f32s(&y_ref),
        );
        assert!(inf_err < 3e-2, "AifiBlock F16 inference diff vs CPU F32: {inf_err}");
    }
}

#[test]
fn frontier_v2_forward_plans_f32_and_f16_alternating_shapes() {
    let Some((dev, ctx, _guard)) = common::gpu::gpu_with_tc(false) else { return };
    let cfg = v2_cfg("n", 4)
        .with_head(HeadMode::O2o)
        .with_iou_head(true)
        .with_wide_p5(true)
        .with_spatial_pe(true)
        .with_area_attn(true)
        .with_aifi_layers(2)
        .with_fdr_loops(1)
        .with_fdr_cls_ctx(true)
        .with_mhc_neck(true);

    let mut m_cpu = v2_model(cfg, Some(921));
    let mut rng = CoreRng::seed(922);
    if let Some(aa) = &m_cpu.backbone.area_attn {
        init::copy_(&aa.gamma1, &unif(&mut rng, [aa.channels], 0.25)).unwrap();
        init::copy_(&aa.gamma2, &unif(&mut rng, [aa.channels], 0.25)).unwrap();
    }
    for blk in m_cpu.backbone.aifi.items() {
        init::copy_(&blk.gamma1, &unif(&mut rng, [blk.channels], 0.25)).unwrap();
        init::copy_(&blk.gamma2, &unif(&mut rng, [blk.channels], 0.25)).unwrap();
    }
    randomize_bn_params(&m_cpu, 923, (0.8, 1.2), (-0.1, 0.1));
    m_cpu.fuse().unwrap();
    m_cpu.eval();

    let x_sq_cpu = rand_img_tensor(1, 64, 64, 924);
    let x_rect_cpu = rand_img_tensor(1, 64, 96, 925);
    let (ref_sq, ref_rect) = {
        let _g = no_grad();
        (m_cpu.forward(&x_sq_cpu).unwrap(), m_cpu.forward(&x_rect_cpu).unwrap())
    };

    // 1. F32 GPU ForwardPlans replay across alternating 64x64 and 64x96 shapes.
    let mut m_f32 = m_cpu.fused_eval_clone().unwrap();
    m_f32.to_device(dev).unwrap();
    m_f32.set_forward_plans(true);
    let x_sq_f32 = x_sq_cpu.to_device(dev).unwrap();
    let x_rect_f32 = x_rect_cpu.to_device(dev).unwrap();
    {
        let _g = no_grad();
        let _s1 = m_f32.forward(&x_sq_f32).unwrap();
        let _r1 = m_f32.forward(&x_rect_f32).unwrap();
        let s2 = m_f32.forward(&x_sq_f32).unwrap();
        let r2 = m_f32.forward(&x_rect_f32).unwrap();
        let replays_before = m_f32.plan_replays();
        let s3 = m_f32.forward(&x_sq_f32).unwrap();
        let r3 = m_f32.forward(&x_rect_f32).unwrap();
        assert!(m_f32.plan_refusal().is_none(), "F32 plan refusal: {:?}", m_f32.plan_refusal());
        assert_eq!(
            m_f32.plan_replays(),
            replays_before + 2,
            "expected 2 untraced F32 plan replays across alternating shapes"
        );
        assert_eq!(
            f32s(&s2.box_raw.to_device(Device::Cpu).unwrap()),
            f32s(&s3.box_raw.to_device(Device::Cpu).unwrap()),
            "F32 ForwardPlans 64x64 replay mismatch"
        );
        assert_eq!(
            f32s(&r2.box_raw.to_device(Device::Cpu).unwrap()),
            f32s(&r3.box_raw.to_device(Device::Cpu).unwrap()),
            "F32 ForwardPlans 64x96 replay mismatch"
        );
        let d_sq = max_abs_diff(&f32s(&s3.box_raw.to_device(Device::Cpu).unwrap()), &f32s(&ref_sq.box_raw));
        let d_rect =
            max_abs_diff(&f32s(&r3.box_raw.to_device(Device::Cpu).unwrap()), &f32s(&ref_rect.box_raw));
        assert!(d_sq < 2e-3 && d_rect < 2e-3, "F32 GPU vs CPU mismatch: sq={d_sq}, rect={d_rect}");
    }

    // 2. F16 GPU ForwardPlans replay across alternating 64x64 and 64x96 shapes (exercises F16 AIFI PE cache).
    if ctx.caps().shader_f16 {
        let mut m_f16 = m_cpu.fused_eval_clone().unwrap();
        m_f16.to_device(dev).unwrap();
        m_f16.to_dtype(DType::F16).unwrap();
        m_f16.set_forward_plans(true);
        let x_sq_f16 = x_sq_f32.to_dtype(DType::F16).unwrap();
        let x_rect_f16 = x_rect_f32.to_dtype(DType::F16).unwrap();
        let _g = no_grad();
        let _s1 = m_f16.forward(&x_sq_f16).unwrap();
        let _r1 = m_f16.forward(&x_rect_f16).unwrap();
        let s2 = m_f16.forward(&x_sq_f16).unwrap();
        let r2 = m_f16.forward(&x_rect_f16).unwrap();
        let replays_before = m_f16.plan_replays();
        let s3 = m_f16.forward(&x_sq_f16).unwrap();
        let r3 = m_f16.forward(&x_rect_f16).unwrap();
        assert!(m_f16.plan_refusal().is_none(), "F16 plan refusal: {:?}", m_f16.plan_refusal());
        assert_eq!(
            m_f16.plan_replays(),
            replays_before + 2,
            "expected 2 untraced F16 plan replays across alternating shapes"
        );
        let s2v = f32s(&s2.box_raw.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap());
        let s3v = f32s(&s3.box_raw.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap());
        let r2v = f32s(&r2.box_raw.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap());
        let r3v = f32s(&r3.box_raw.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap());
        assert_eq!(s2v, s3v, "F16 ForwardPlans 64x64 replay mismatch");
        assert_eq!(r2v, r3v, "F16 ForwardPlans 64x96 replay mismatch");
        assert!(s3v.iter().all(|v| v.is_finite()) && r3v.iter().all(|v| v.is_finite()));
        let d_sq = max_abs_diff(&s3v, &f32s(&ref_sq.box_raw));
        let d_rect = max_abs_diff(&r3v, &f32s(&ref_rect.box_raw));
        assert!(d_sq < 5e-2 && d_rect < 5e-2, "F16 ForwardPlans vs CPU F32 diff: sq={d_sq}, rect={d_rect}");

        // Separately trace an F16 forward (outside plan-replay checks) to confirm all 3 attention blocks use coop_f16.
        if ctx.tensor_cores() {
            ctx.trace_begin();
            let _ = m_f16.forward(&x_sq_f16).unwrap();
            let traced_ops = ctx.trace_end();
            let coop_count = traced_ops.iter().filter(|op| op.name == "flash_attn_fwd_coop").count();
            assert_eq!(coop_count, 3, "expected 1 AreaAttention + 2 AIFI coop_f16 dispatches in F16 forward");
        }
    }
}
