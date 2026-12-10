//! GPU vs CPU parity, dispatch-trace, and `ForwardPlans` tests for:
//! - Fused `rope2d` forward & backward (`F32` and `F16` inputs with both `F32` and `F16` tables),
//! - `MultiHeadAttention` with `qk_norm = true` + `RoPE2d` Tensor-Core `F16 x F16 -> F32` score matmul,
//! - `Conv2d` & `Linear` AMP `F16` forward + backward (`reduce_sum_as` bias grads, `matmul_as` weight grads,
//!   cached bias `F16` shadows, and overflow-free `F32` grad accumulation).

use folo_core::backend::ReduceOp;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Error as CoreError, Shape, Tensor, autocast, no_grad};
use folo_gpu::{ForwardPlans, GpuContext, GpuOptions};
use folo_nn::{
    Conv2d, Conv2dConfig, Forward, Linear, Module, MultiHeadAttention, MultiHeadAttentionConfig, RoPE2d,
};

fn gpu_dev() -> Option<(Device, GpuContext)> {
    let ctx = match GpuContext::shared() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("note: skipping GPU test, no adapter: {e}");
            return None;
        }
    };
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        eprintln!("note: skipping GPU test on software adapter {}", ctx.summary().name);
        return None;
    }
    let dev = folo_gpu::init().ok()?;
    Some((dev, ctx))
}

fn private_dev(ord: usize) -> Option<(Device, GpuContext)> {
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("note: skipping GPU test, no adapter: {e}");
            return None;
        }
    };
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        eprintln!("note: skipping GPU test on software adapter {}", ctx.summary().name);
        return None;
    }
    let dev = Device::Gpu(ord);
    folo_gpu::register(ctx.clone(), dev).ok()?;
    Some((dev, ctx))
}

fn f32s(t: &Tensor) -> Vec<f32> {
    let t32 = if t.dtype() == DType::F32 { t.clone() } else { t.to_dtype(DType::F32).unwrap() };
    t32.to_vec::<f32>().unwrap()
}

fn quant_f16(t: &Tensor) -> Tensor {
    t.to_dtype(DType::F16).unwrap().to_dtype(DType::F32).unwrap()
}

#[track_caller]
fn assert_close(got: &Tensor, want: &Tensor, atol: f32, rtol: f32, label: &str) {
    assert_eq!(got.dims(), want.dims(), "{label}: shape mismatch");
    let (g, w) = (f32s(got), f32s(want));
    for (i, (&a, &b)) in g.iter().zip(&w).enumerate() {
        assert!(
            a.is_finite() && b.is_finite() && (a - b).abs() <= atol + rtol * b.abs(),
            "{label}[{i}]: got {a}, want {b} (atol={atol}, rtol={rtol})"
        );
    }
}

fn trace_ops<R>(ctx: &GpuContext, f: impl FnOnce() -> R) -> (R, Vec<folo_gpu::TracedOp>) {
    ctx.trace_begin();
    let r = f();
    let ops = ctx.trace_end();
    (r, ops)
}

#[test]
fn rope2d_gpu_parity_f32_f16_tables_forward_plans_and_single_dispatch() {
    let Some((dev, ctx)) = private_dev(10) else { return };
    let has_f16 = ctx.caps().shader_f16;
    let mut rng = Rng::seed(1001);

    // Cover scalar (q=1, q=2, q=3) and vec4 (q=4, q=8, q=16) paths plus non-square grids.
    let shapes = [
        (1usize, 2usize, 2usize, 3usize, 4usize), // q=1 (scalar)
        (2, 3, 4, 5, 8),                          // q=2 (scalar)
        (1, 2, 3, 4, 12),                         // q=3 (scalar)
        (2, 4, 4, 4, 16),                         // q=4 (vec4)
        (2, 4, 8, 8, 32),                         // q=8 (vec4, Nano bottleneck size)
        (1, 4, 6, 8, 64),                         // q=16 (vec4)
    ];

    for &(b, heads, gh, gw, hd) in &shapes {
        let mut rope_cpu = RoPE2d::new(hd, gh + 2, gw + 2).unwrap();
        let x_cpu = Tensor::randn([b, heads, gh * gw, hd], 0.0, 1.0, &mut rng).requires_grad_();
        let g_cpu = Tensor::randn([b, heads, gh * gw, hd], 0.0, 1.0, &mut rng);

        // Reference F32 CPU forward + backward.
        let y_ref = rope_cpu.apply(&x_cpu, gh, gw).unwrap();
        let gx_ref =
            y_ref.mul(&g_cpu).unwrap().sum_all().unwrap().backward().unwrap().get(&x_cpu).unwrap().clone();

        // F32 GPU forward + backward + exact 1-dispatch trace.
        rope_cpu.to_device(dev).unwrap();
        let x_gpu = x_cpu.detach().to_device(dev).unwrap().requires_grad_();
        let g_gpu = g_cpu.to_device(dev).unwrap();
        let (y_gpu, fwd_ops) = trace_ops(&ctx, || rope_cpu.apply(&x_gpu, gh, gw).unwrap());
        assert_eq!(
            fwd_ops.len(),
            1,
            "F32 rope2d fwd must be 1 dispatch, got {:?}",
            fwd_ops.iter().map(|o| o.name).collect::<Vec<_>>()
        );
        assert_eq!(fwd_ops[0].name, "rope2d");
        assert_close(&y_gpu, &y_ref, 1e-5, 1e-5, &format!("rope2d f32 fwd {b}x{heads}x{gh}x{gw}x{hd}"));

        let (grads_gpu, bwd_ops) = trace_ops(&ctx, || y_gpu.backward_with(&g_gpu).unwrap());
        assert_eq!(bwd_ops.len(), 1, "F32 rope2d bwd must be 1 dispatch");
        assert_eq!(bwd_ops[0].name, "rope2d");
        assert_close(
            grads_gpu.get(&x_gpu).unwrap(),
            &gx_ref,
            1e-5,
            1e-5,
            &format!("rope2d f32 bwd {b}x{heads}x{gh}x{gw}x{hd}"),
        );

        if has_f16 {
            // Test all 3 F16 combinations: (F16 x, F32 tables), (F16 x, F16 tables), (F32 x, F16 tables).
            let x_q = quant_f16(&x_cpu.detach());
            let g_q = quant_f16(&g_cpu);

            for (label, tab_f16, x_dt) in [
                ("f16_x_f32_tab", false, DType::F16),
                ("f16_x_f16_tab", true, DType::F16),
                ("f32_x_f16_tab", true, DType::F32),
            ] {
                let mut rope_mod = RoPE2d::new(hd, gh + 2, gw + 2).unwrap();
                if tab_f16 {
                    rope_mod.to_dtype(DType::F16).unwrap();
                }
                let x_c = x_q.detach().requires_grad_();
                let y_c = rope_mod.apply(&x_c, gh, gw).unwrap();
                let gx_c = y_c.backward_with(&g_q).unwrap().get(&x_c).unwrap().clone();

                rope_mod.to_device(dev).unwrap();
                let xg = x_q.to_device(dev).unwrap().to_dtype(x_dt).unwrap().detach().requires_grad_();
                let gg = g_q.to_device(dev).unwrap().to_dtype(x_dt).unwrap();

                let (yg, fops) = trace_ops(&ctx, || rope_mod.apply(&xg, gh, gw).unwrap());
                assert_eq!(yg.dtype(), x_dt);
                assert_eq!(fops.len(), 1, "{label} fwd must be 1 dispatch");
                assert_eq!(fops[0].name, "rope2d");
                assert_close(&yg, &y_c, 3e-3, 3e-3, &format!("{label} fwd {b}x{heads}x{gh}x{gw}x{hd}"));

                let (gr, bops) = trace_ops(&ctx, || yg.backward_with(&gg).unwrap());
                assert_eq!(bops.len(), 1, "{label} bwd must be 1 dispatch");
                assert_eq!(bops[0].name, "rope2d");
                let dxg = gr.get(&xg).unwrap();
                assert_eq!(dxg.dtype(), x_dt);
                assert_close(dxg, &gx_c, 3e-3, 3e-3, &format!("{label} bwd {b}x{heads}x{gh}x{gw}x{hd}"));
            }
        }
    }

    // ForwardPlans replay check for F16 RoPE2d with both F32 and F16 tables.
    if has_f16 {
        let _g = no_grad();
        for tab_f16 in [false, true] {
            let mut rope = RoPE2d::new(32, 8, 8).unwrap();
            if tab_f16 {
                rope.to_dtype(DType::F16).unwrap();
            }
            rope.to_device(dev).unwrap();
            let x = Tensor::randn([1, 4, 64, 32], 0.0, 1.0, &mut rng)
                .to_device(dev)
                .unwrap()
                .to_dtype(DType::F16)
                .unwrap();
            let exts: Vec<Tensor> = rope.named_tensors().into_iter().map(|nt| nt.tensor).collect();
            let list_ext = |f: &mut dyn FnMut(&Tensor)| exts.iter().for_each(f);
            let plans = ForwardPlans::new();
            let mut outs = Vec::new();
            for _ in 0..4 {
                outs = plans
                    .run(&[1], &x, &list_ext, |inp| {
                        rope.apply(inp, 8, 8).map(|o| vec![o]).map_err(|e| CoreError::Autograd(e.to_string()))
                    })
                    .unwrap();
            }
            assert!(
                plans.replays() >= 2,
                "RoPE2d ForwardPlans must replay (tab_f16={tab_f16}, replays={}, refusal={:?})",
                plans.replays(),
                plans.refusal()
            );
            let eager = rope.apply(&x, 8, 8).unwrap();
            assert_close(&outs[0], &eager, 0.0, 0.0, "RoPE2d ForwardPlans replay exact");
        }
    }

    assert!(
        ctx.kernels_without_registry().is_empty(),
        "unregistered kernels: {:?}",
        ctx.kernels_without_registry()
    );
}

#[test]
fn mha_qk_norm_rope2d_f16_parity_tc_dispatch_and_forward_plans() {
    let Some((dev, ctx)) = private_dev(11) else { return };
    if !ctx.caps().shader_f16 {
        eprintln!("note: skipping F16 MHA test, adapter has no shader-f16");
        return;
    }
    let mut rng = Rng::seed(1002);
    let (b, c, gh, gw, heads) = (2usize, 128usize, 8usize, 8usize, 4usize); // hd = 32 -> q = 8 (vec4)
    let cfg = MultiHeadAttentionConfig::new(c, heads).qk_norm(true).bias(true);
    let mha_cpu = MultiHeadAttention::new(cfg, &mut rng);
    let rope_cpu = RoPE2d::new(c / heads, gh, gw).unwrap();

    let x_cpu = quant_f16(&Tensor::randn([b, c, gh, gw], 0.0, 1.0, &mut rng)).requires_grad_();
    let w_loss_cpu = quant_f16(&Tensor::randn([b, c, gh, gw], 0.0, 0.5, &mut rng));

    // F32 reference forward + backward on CPU.
    let y_ref = mha_cpu.forward_2d(&x_cpu, Some(&rope_cpu)).unwrap();
    let g_ref = y_ref.mul(&w_loss_cpu).unwrap().sum_all().unwrap().backward().unwrap();

    // 1. AMP F16 training (F32 master weights & F32 RoPE2d tables): forward + backward parity & dispatch audit.
    let mut mha_amp = MultiHeadAttention::new(cfg, &mut Rng::seed(9999));
    let mut rope_amp = RoPE2d::new(c / heads, gh, gw).unwrap();
    {
        let _g = no_grad();
        for (dst, src) in mha_amp.named_tensors().iter().zip(mha_cpu.named_tensors()) {
            dst.tensor.copy_from(&src.tensor).unwrap();
        }
    }
    mha_amp.to_device(dev).unwrap();
    rope_amp.to_device(dev).unwrap();
    let x_amp = x_cpu.detach().to_device(dev).unwrap().to_dtype(DType::F16).unwrap().requires_grad_();
    let w_loss_gpu = w_loss_cpu.to_device(dev).unwrap();

    // Warmup one call so F16 shadows of weights/biases are cached on parameters.
    {
        let _a = autocast();
        let _ = mha_amp.forward_2d(&x_amp, Some(&rope_amp)).unwrap();
    }

    let (y_amp, fwd_ops) = trace_ops(&ctx, || {
        let _a = autocast();
        mha_amp.forward_2d(&x_amp, Some(&rope_amp)).unwrap()
    });
    assert_eq!(y_amp.dtype(), DType::F16);
    assert_close(&y_amp, &y_ref, 2e-2, 2e-2, "MHA qk_norm+RoPE2d AMP fwd");

    let qkv_dispatches = fwd_ops.iter().filter(|o| o.name == "qkv_norm_rope2d_fwd_rstd").count();
    let flash_dispatches = fwd_ops.iter().filter(|o| o.name.starts_with("flash_attn_fwd_")).count();
    let cast_dispatches = fwd_ops.iter().filter(|o| o.name.starts_with("cast")).count();
    if ctx.caps().max_storage_buffers >= 5 {
        assert_eq!(flash_dispatches, 1, "expected 1 fused flash_attn_fwd_* dispatch");
    }
    if ctx.caps().max_storage_buffers >= 11 {
        assert_eq!(qkv_dispatches, 1, "expected 1 fused qkv_norm_rope2d_fwd_rstd dispatch");
        assert_eq!(
            cast_dispatches,
            0,
            "expected 0 casts in warmed AMP MHA forward with fused FlashAttention, got ops: {:?}",
            fwd_ops.iter().map(|o| (o.name, o.spec.as_str())).collect::<Vec<_>>()
        );
    }
    if ctx.tensor_cores() {
        let non_coop_gemm = fwd_ops.iter().filter(|o| o.name == "gemm").count();
        assert_eq!(non_coop_gemm, 0, "expected 0 non-coop GEMMs in TC AMP MHA forward");
        let coop_flash = fwd_ops.iter().filter(|o| o.name == "flash_attn_fwd_coop_lse").count();
        assert_eq!(coop_flash, 1, "expected TC AMP MHA forward to hit flash_attn_fwd_coop_lse");
    }

    // Backward parity + dispatch audit.
    let loss_amp = y_amp.to_dtype(DType::F32).unwrap().mul(&w_loss_gpu).unwrap().sum_all().unwrap();
    let (g_amp, bwd_ops) = trace_ops(&ctx, || loss_amp.backward().unwrap());
    assert_close(g_amp.get(&x_amp).unwrap(), g_ref.get(&x_cpu).unwrap(), 4e-2, 5e-2, "MHA AMP dx");
    for ((name, pc), (_, pg)) in mha_cpu.named_parameters().into_iter().zip(mha_amp.named_parameters()) {
        let got = g_amp.get(&pg).unwrap();
        assert_eq!(got.dtype(), DType::F32, "AMP param {name} grad must be F32");
        let want = g_ref.get(&pc).unwrap();
        let scale = f32s(want).iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(1.0);
        assert_close(got, want, 3e-2 * scale, 5e-2, &format!("MHA AMP grad {name}"));
    }
    if ctx.caps().max_storage_buffers >= 12 {
        let bwd_qkv = bwd_ops.iter().filter(|o| o.name == "qkv_norm_rope2d_bwd_dx").count();
        assert_eq!(bwd_qkv, 1, "expected 1 fused qkv_norm_rope2d_bwd_dx dispatch");
    }
    if ctx.tensor_cores() {
        let bwd_non_coop_gemm = bwd_ops.iter().filter(|o| o.name == "gemm").count();
        assert_eq!(bwd_non_coop_gemm, 0, "expected 0 non-coop GEMMs in TC AMP MHA backward");
        assert!(bwd_ops.iter().any(|o| o.name == "flash_attn_bwd_dq_coop"));
        assert!(bwd_ops.iter().any(|o| o.name == "flash_attn_bwd_dkv_coop"));
    }

    // 2. Pure-F16 inference (F16 weights + F16 RoPE2d tables, matching saved `.folo` F16 checkpoints) + ForwardPlans.
    let _g = no_grad();
    let mut mha_f16 = MultiHeadAttention::new(cfg, &mut Rng::seed(8888));
    let mut rope_f16 = RoPE2d::new(c / heads, gh, gw).unwrap();
    for (dst, src) in mha_f16.named_tensors().iter().zip(mha_cpu.named_tensors()) {
        dst.tensor.copy_from(&src.tensor).unwrap();
    }
    mha_f16.to_dtype(DType::F16).unwrap();
    rope_f16.to_dtype(DType::F16).unwrap();
    mha_f16.to_device(dev).unwrap();
    rope_f16.to_device(dev).unwrap();

    let x_f16 = x_cpu.detach().to_device(dev).unwrap().to_dtype(DType::F16).unwrap();
    let (y_f16, inf_ops) = trace_ops(&ctx, || mha_f16.forward_2d(&x_f16, Some(&rope_f16)).unwrap());
    assert_eq!(y_f16.dtype(), DType::F16);
    assert_close(&y_f16, &y_ref, 2e-2, 2e-2, "MHA pure-F16 fwd");
    if ctx.caps().max_storage_buffers >= 10 {
        assert!(
            inf_ops.len() <= 18,
            "pure-F16 BottleneckAttnBlock should stay <= 18 dispatches (was ~63!), got {}: {:?}",
            inf_ops.len(),
            inf_ops.iter().map(|o| o.name).collect::<Vec<_>>()
        );
    }

    let plans = ForwardPlans::new();
    let mut exts: Vec<Tensor> = mha_f16.named_tensors().into_iter().map(|nt| nt.tensor).collect();
    exts.extend(rope_f16.named_tensors().into_iter().map(|nt| nt.tensor));
    let list_ext = |f: &mut dyn FnMut(&Tensor)| exts.iter().for_each(f);
    let mut last = Vec::new();
    for _ in 0..4 {
        last = plans
            .run(&[7], &x_f16, &list_ext, |inp| {
                mha_f16
                    .forward_2d(inp, Some(&rope_f16))
                    .map(|o| vec![o])
                    .map_err(|e| CoreError::Autograd(e.to_string()))
            })
            .unwrap();
    }
    assert!(
        plans.replays() >= 2,
        "F16 MHA+RoPE2d ForwardPlans must replay (replays={}, refusal={:?})",
        plans.replays(),
        plans.refusal()
    );
    assert_close(&last[0], &y_f16, 0.0, 0.0, "F16 MHA+RoPE2d ForwardPlans exact");
    assert!(ctx.kernels_without_registry().is_empty());
}

#[test]
fn conv2d_and_linear_amp_parity_no_full_tensor_bias_casts_and_no_f16_overflow() {
    let Some((dev, ctx)) = private_dev(12) else { return };
    if !ctx.caps().shader_f16 {
        eprintln!("note: skipping AMP conv/linear test, adapter has no shader-f16");
        return;
    }
    let mut rng = Rng::seed(1003);

    // 1. Conv2d + Linear AMP forward & backward parity vs F32 reference.
    let conv_cpu = Conv2d::new(Conv2dConfig::new(16, 32, 3).padding(1).bias(true), &mut rng);
    let lin_cpu = Linear::new(32, 24, true, &mut rng);
    let x_cpu = quant_f16(&Tensor::randn([4, 16, 8, 8], 0.0, 0.5, &mut rng)).requires_grad_();
    let w_loss_cpu = quant_f16(&Tensor::randn([4, 64, 24], 0.0, 0.5, &mut rng));

    let run_net = |conv: &Conv2d, lin: &Linear, x: &Tensor| -> Tensor {
        let h = conv.forward(x).unwrap().silu().unwrap();
        let (b, c, hh, ww) = h.dims4().unwrap();
        let tok = h.reshape([b, c, hh * ww]).unwrap().transpose(1, 2).unwrap();
        lin.forward(&tok).unwrap()
    };

    let y_ref = run_net(&conv_cpu, &lin_cpu, &x_cpu);
    let g_ref = y_ref.mul(&w_loss_cpu).unwrap().sum_all().unwrap().backward().unwrap();

    let mut conv_gpu = Conv2d::new(Conv2dConfig::new(16, 32, 3).padding(1).bias(true), &mut Rng::seed(1));
    let mut lin_gpu = Linear::new(32, 24, true, &mut Rng::seed(2));
    {
        let _g = no_grad();
        for (d, s) in conv_gpu.named_tensors().iter().zip(conv_cpu.named_tensors()) {
            d.tensor.copy_from(&s.tensor).unwrap();
        }
        for (d, s) in lin_gpu.named_tensors().iter().zip(lin_cpu.named_tensors()) {
            d.tensor.copy_from(&s.tensor).unwrap();
        }
    }
    conv_gpu.to_device(dev).unwrap();
    lin_gpu.to_device(dev).unwrap();
    let x_gpu = x_cpu.detach().to_device(dev).unwrap().to_dtype(DType::F16).unwrap().requires_grad_();
    let w_loss_gpu = w_loss_cpu.to_device(dev).unwrap();

    // Warmup once so parameter F16 shadows (conv weight/bias, linear weight/bias) are cached.
    {
        let _a = autocast();
        let _ = run_net(&conv_gpu, &lin_gpu, &x_gpu);
    }

    let (y_amp, fwd_ops) = trace_ops(&ctx, || {
        let _a = autocast();
        run_net(&conv_gpu, &lin_gpu, &x_gpu)
    });
    assert_eq!(y_amp.dtype(), DType::F16);
    assert_close(&y_amp, &y_ref, 2e-2, 2e-2, "AMP conv+linear fwd");

    // Warmed forward must have ZERO cast dispatches (input is F16, weights & biases use cached F16 shadows!).
    let fwd_casts: Vec<_> = fwd_ops.iter().filter(|o| o.name.starts_with("cast")).map(|o| o.name).collect();
    assert!(fwd_casts.is_empty(), "expected 0 casts in warmed AMP conv+linear fwd, got {fwd_casts:?}");

    let g_up = w_loss_gpu.to_dtype(DType::F16).unwrap();
    let (g_amp, bwd_ops) = trace_ops(&ctx, || y_amp.backward_with(&g_up).unwrap());

    // Backward must have ZERO cast dispatches (conv bias & linear bias use reduce_sum_as F16->F32,
    // linear weight grad uses matmul_as F16->F32, input grad stays F16!) and ZERO non-coop GEMMs when TC on.
    let bwd_casts: Vec<_> = bwd_ops.iter().filter(|o| o.name.starts_with("cast")).map(|o| o.name).collect();
    assert!(bwd_casts.is_empty(), "expected 0 casts in AMP conv+linear bwd, got {bwd_casts:?}");
    if ctx.tensor_cores() {
        let bwd_non_coop = bwd_ops.iter().filter(|o| o.name == "gemm").count();
        assert_eq!(bwd_non_coop, 0, "expected 0 non-coop GEMMs in TC AMP conv+linear bwd");
    }

    for (label, got, want) in [
        ("conv.weight", g_amp.get(&conv_gpu.weight).unwrap(), g_ref.get(&conv_cpu.weight).unwrap()),
        (
            "conv.bias",
            g_amp.get(conv_gpu.bias.as_ref().unwrap()).unwrap(),
            g_ref.get(conv_cpu.bias.as_ref().unwrap()).unwrap(),
        ),
        ("lin.weight", g_amp.get(&lin_gpu.weight).unwrap(), g_ref.get(&lin_cpu.weight).unwrap()),
        (
            "lin.bias",
            g_amp.get(lin_gpu.bias.as_ref().unwrap()).unwrap(),
            g_ref.get(lin_cpu.bias.as_ref().unwrap()).unwrap(),
        ),
    ] {
        assert_eq!(got.dtype(), DType::F32, "{label} grad must be F32");
        let scale = f32s(want).iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(1.0);
        assert_close(got, want, 2e-2 * scale, 3e-2, label);
    }
    assert_eq!(g_amp.get(&x_gpu).unwrap().dtype(), DType::F16);
    let dx_scale = f32s(g_ref.get(&x_cpu).unwrap()).iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(1.0);
    assert_close(g_amp.get(&x_gpu).unwrap(), g_ref.get(&x_cpu).unwrap(), 2e-2 * dx_scale, 3e-2, "dx");

    // 2. Overflow-free F32 bias & weight accumulation (> F16::MAX = 65504) for both Conv2d and Linear under AMP!
    let mut lin_big = Linear::from_tensors(
        Tensor::full([8, 8], 0.25f32).requires_grad_(),
        Some(Tensor::zeros([8]).requires_grad_()),
    )
    .unwrap();
    lin_big.to_device(dev).unwrap();
    let x_big = Tensor::ones([16, 8]).to_device(dev).unwrap().to_dtype(DType::F16).unwrap().requires_grad_();
    let y_big = {
        let _a = autocast();
        lin_big.forward(&x_big).unwrap()
    };
    let g_big = Tensor::full([16, 8], 8192.0f32).to_device(dev).unwrap().to_dtype(DType::F16).unwrap();
    let gr_big = y_big.backward_with(&g_big).unwrap();
    let gb_lin = gr_big.get(lin_big.bias.as_ref().unwrap()).unwrap();
    let gw_lin = gr_big.get(&lin_big.weight).unwrap();
    assert_eq!((gb_lin.dtype(), gw_lin.dtype()), (DType::F32, DType::F32));
    assert!(
        f32s(gb_lin).iter().all(|&v| (v - 131_072.0).abs() < 1e-1),
        "Linear bias grad overflowed: {:?}",
        f32s(gb_lin)
    );
    assert!(
        f32s(gw_lin).iter().all(|&v| (v - 131_072.0).abs() < 1e-1),
        "Linear weight grad overflowed: {:?}",
        f32s(gw_lin)
    );

    let mut conv_big = Conv2d::from_tensors(
        Conv2dConfig::new(4, 4, 1).bias(true),
        Tensor::full([4, 4, 1, 1], 0.25f32).requires_grad_(),
        Some(Tensor::zeros([4]).requires_grad_()),
    )
    .unwrap();
    conv_big.to_device(dev).unwrap();
    let cx_big =
        Tensor::ones([2, 4, 4, 4]).to_device(dev).unwrap().to_dtype(DType::F16).unwrap().requires_grad_();
    let cy_big = {
        let _a = autocast();
        conv_big.forward(&cx_big).unwrap()
    };
    let cg_big = Tensor::full([2, 4, 4, 4], 4096.0f32).to_device(dev).unwrap().to_dtype(DType::F16).unwrap();
    let cgr_big = cy_big.backward_with(&cg_big).unwrap();
    let gb_conv = cgr_big.get(conv_big.bias.as_ref().unwrap()).unwrap();
    assert_eq!(gb_conv.dtype(), DType::F32);
    // 2 * 4 * 4 * 4096 = 131_072.0 > F16::MAX
    assert!(
        f32s(gb_conv).iter().all(|&v| (v - 131_072.0).abs() < 1e-1),
        "Conv2d bias grad overflowed: {:?}",
        f32s(gb_conv)
    );
    assert!(ctx.kernels_without_registry().is_empty());
}

#[test]
fn matmul_scaled_as_and_reduce_sum_as_tc_and_non_tc_parity() {
    let Some((dev_shared, ctx_shared)) = gpu_dev() else { return };
    if !ctx_shared.caps().shader_f16 {
        return;
    }
    let mut rng = Rng::seed(1004);
    let Some((dev_notc, ctx_notc)) = private_dev(13) else { return };
    ctx_notc.set_tensor_cores(false);

    for (label, dev) in [("shared", dev_shared), ("non_tc", dev_notc)] {
        // Test both small odd and aligned sizes for F16 x F16 -> F32 with scale != 1.0.
        for &(batch, m, k, n) in &[(2usize, 5usize, 7usize, 3usize), (4, 64, 32, 64), (1, 17, 16, 20)] {
            let a_c = quant_f16(&Tensor::randn([batch, m, k], 0.0, 1.0, &mut rng)).requires_grad_();
            let b_c = quant_f16(&Tensor::randn([batch, n, k], 0.0, 1.0, &mut rng)).requires_grad_();
            let g_c = quant_f16(&Tensor::randn([batch, m, n], 0.0, 1.0, &mut rng));
            let scale = (k as f64).powf(-0.5) as f32;

            let y_c = a_c.matmul_scaled_as(&b_c.transpose(-2, -1).unwrap(), scale, DType::F32).unwrap();
            let gr_c = y_c.backward_with(&g_c).unwrap();

            let a_g = a_c.detach().to_device(dev).unwrap().to_dtype(DType::F16).unwrap().requires_grad_();
            let b_g = b_c.detach().to_device(dev).unwrap().to_dtype(DType::F16).unwrap().requires_grad_();
            let g_g = g_c.to_device(dev).unwrap();

            let y_g = a_g.matmul_scaled_as(&b_g.transpose(-2, -1).unwrap(), scale, DType::F32).unwrap();
            assert_eq!(y_g.dtype(), DType::F32);
            assert_close(
                &y_g,
                &y_c,
                2e-2,
                2e-2,
                &format!("{label} matmul_scaled_as fwd {batch}x{m}x{k}x{n}"),
            );

            let gr_g = y_g.backward_with(&g_g).unwrap();
            assert_eq!(gr_g.get(&a_g).unwrap().dtype(), DType::F16);
            assert_eq!(gr_g.get(&b_g).unwrap().dtype(), DType::F16);
            assert_close(
                gr_g.get(&a_g).unwrap(),
                gr_c.get(&a_c).unwrap(),
                3e-2,
                3e-2,
                &format!("{label} da"),
            );
            assert_close(
                gr_g.get(&b_g).unwrap(),
                gr_c.get(&b_c).unwrap(),
                3e-2,
                3e-2,
                &format!("{label} db"),
            );
        }

        // Test reduce_sum_as F16 -> F32 across row, col, and multi-axis reductions.
        let x_c = quant_f16(&Tensor::randn([3, 8, 7, 9], 0.0, 1.0, &mut rng)).requires_grad_();
        let x_g = x_c.detach().to_device(dev).unwrap().to_dtype(DType::F16).unwrap().requires_grad_();
        for dims in [vec![0usize], vec![3], vec![0, 2, 3], vec![0, 1, 2, 3]] {
            let y_c = x_c.reduce_sum_as(dims.clone(), false, DType::F32).unwrap();
            let y_g = x_g.reduce_sum_as(dims.clone(), false, DType::F32).unwrap();
            assert_eq!(y_g.dtype(), DType::F32);
            assert_close(&y_g, &y_c, 2e-3, 1e-3, &format!("{label} reduce_sum_as {dims:?}"));
        }
    }

    // Extreme alpha / upstream F32 gradient scaling on shader_f16 GPU (exercises F32 pre-scaling in backward).
    let x0 = Tensor::full([2, 3], 0.5)
        .to_device(dev_shared)
        .unwrap()
        .to_dtype(DType::F16)
        .unwrap()
        .requires_grad_();
    let y0 = Tensor::full([3, 2], 0.5)
        .to_device(dev_shared)
        .unwrap()
        .to_dtype(DType::F16)
        .unwrap()
        .requires_grad_();
    let g_hi = Tensor::full([2, 2], 100_000.0).to_device(dev_shared).unwrap();
    let gr0 = x0.matmul_scaled_as(&y0, 0.0, DType::F32).unwrap().backward_with(&g_hi).unwrap();
    assert_eq!(f32s(gr0.get(&x0).unwrap()), vec![0.0; 6]);
    assert_eq!(f32s(gr0.get(&y0).unwrap()), vec![0.0; 6]);

    let x_hi = Tensor::full([2, 3], 0.25)
        .to_device(dev_shared)
        .unwrap()
        .to_dtype(DType::F16)
        .unwrap()
        .requires_grad_();
    let y_hi = Tensor::full([3, 2], 0.25)
        .to_device(dev_shared)
        .unwrap()
        .to_dtype(DType::F16)
        .unwrap()
        .requires_grad_();
    let gr_hi = x_hi.matmul_scaled_as(&y_hi, 0.125, DType::F32).unwrap().backward_with(&g_hi).unwrap();
    assert_close(gr_hi.get(&x_hi).unwrap(), &Tensor::full([2, 3], 6_250.0), 1e-1, 1e-3, "gpu alpha=0.125 gx");
    assert_close(gr_hi.get(&y_hi).unwrap(), &Tensor::full([3, 2], 6_250.0), 1e-1, 1e-3, "gpu alpha=0.125 gy");

    let x_lo = Tensor::full([2, 3], 1.0)
        .to_device(dev_shared)
        .unwrap()
        .to_dtype(DType::F16)
        .unwrap()
        .requires_grad_();
    let y_lo = Tensor::full([3, 2], 1.0)
        .to_device(dev_shared)
        .unwrap()
        .to_dtype(DType::F16)
        .unwrap()
        .requires_grad_();
    let g_lo = Tensor::full([2, 2], 1e-8).to_device(dev_shared).unwrap();
    let gr_lo = x_lo.matmul_scaled_as(&y_lo, 1024.0, DType::F32).unwrap().backward_with(&g_lo).unwrap();
    assert_close(gr_lo.get(&x_lo).unwrap(), &Tensor::full([2, 3], 2.048e-5), 2e-7, 1e-2, "gpu alpha=1024 gx");
    assert_close(gr_lo.get(&y_lo).unwrap(), &Tensor::full([3, 2], 2.048e-5), 2e-7, 1e-2, "gpu alpha=1024 gy");

    assert!(ctx_notc.kernels_without_registry().is_empty());
}

#[test]
fn reduce_sum_as_long_split_f16_to_f32_parity() {
    let Some((dev, ctx)) = private_dev(14) else { return };
    if !ctx.caps().shader_f16 {
        eprintln!("note: skipping F16 split reduce_as test, adapter has no shader-f16");
        return;
    }
    let mut rng = Rng::seed(1005);
    // Cover row split ([1, 16384], [1, 16387]) and col split ([16384, 32], [16387, 33]) with r >= 8192.
    for &(shape, dim) in
        &[(&[1usize, 16384][..], 1usize), (&[1, 16387], 1), (&[16384, 32], 0), (&[16387, 33], 0)]
    {
        let x_c = quant_f16(&Tensor::randn(shape, 0.0, 0.25, &mut rng));
        let y_c = x_c.reduce_sum_as([dim], false, DType::F32).unwrap();
        let x_g = x_c.to_device(dev).unwrap().to_dtype(DType::F16).unwrap();

        let (y_g, ops) = trace_ops(&ctx, || x_g.reduce_sum_as([dim], false, DType::F32).unwrap());
        assert_eq!(y_g.dtype(), DType::F32);
        assert_eq!(
            ops.len(),
            2,
            "expected 2-pass split reduce_as for {shape:?} dim {dim}, got {:?}",
            ops.iter().map(|o| o.name).collect::<Vec<_>>()
        );
        assert_close(&y_g, &y_c, 2e-2, 2e-3, &format!("split reduce_sum_as {shape:?} dim {dim}"));
    }
    assert!(ctx.kernels_without_registry().is_empty());
}

#[test]
fn gpu_without_shader_f16_reduce_as_and_matmul_as_fallbacks() {
    let opts = GpuOptions { enable_f16: false, ..GpuOptions::from_env() };
    let Ok(ctx) = GpuContext::with_options(&opts) else { return };
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        return;
    }
    assert!(!ctx.caps().shader_f16);
    let dev = Device::Gpu(15);
    folo_gpu::register(ctx.clone(), dev).unwrap();
    let be = folo_core::backend::backend(dev).unwrap();
    assert!(!be.computes_f16());

    let mut rng = Rng::seed(1006);
    // 1. GpuBackend::reduce_as fallback for F16->F32, F32->F16, F16->F16, and ArgMax guard.
    let x_c = quant_f16(&Tensor::randn([3, 5, 4], 0.0, 1.0, &mut rng));
    let x_f32 = x_c.to_device(dev).unwrap();
    let x_f16 = x_f32.to_dtype(DType::F16).unwrap();
    let sum_ref = x_c.sum(1, true).unwrap();
    let max_ref = x_c.max(1, true).unwrap();
    let out_shape = Shape::new(&[3, 1, 4]);

    let s_16_32 = x_f16.with_view(|v| be.reduce_as(ReduceOp::Sum, v, 1, DType::F32)).unwrap();
    assert_eq!(s_16_32.dtype(), DType::F32);
    assert_close(
        &Tensor::from_storage(s_16_32, out_shape.clone()).unwrap(),
        &sum_ref,
        1e-4,
        1e-4,
        "nof16 sum 16->32",
    );

    let s_32_16 = x_f32.with_view(|v| be.reduce_as(ReduceOp::Sum, v, 1, DType::F16)).unwrap();
    assert_eq!(s_32_16.dtype(), DType::F16);
    assert_close(
        &Tensor::from_storage(s_32_16, out_shape.clone()).unwrap(),
        &sum_ref,
        1e-2,
        1e-2,
        "nof16 sum 32->16",
    );

    let s_16_16 = x_f16.with_view(|v| be.reduce_as(ReduceOp::Max, v, 1, DType::F16)).unwrap();
    assert_eq!(s_16_16.dtype(), DType::F16);
    assert_close(
        &Tensor::from_storage(s_16_16, out_shape.clone()).unwrap(),
        &max_ref,
        1e-3,
        1e-3,
        "nof16 max 16->16",
    );

    let arg_ok = x_f16.with_view(|v| be.reduce_as(ReduceOp::ArgMax, v, 1, DType::I64)).unwrap();
    assert_eq!(arg_ok.dtype(), DType::I64);
    assert!(matches!(
        x_f16.with_view(|v| be.reduce_as(ReduceOp::ArgMax, v, 1, DType::F32)),
        Err(CoreError::DTypeMismatch { op: "reduce_as", expected: DType::I64, got: DType::F32 })
    ));

    // 2. GpuBackend::matmul_as + Tensor::matmul_scaled_as (F16 x F16 -> F32 fwd+bwd) on !computes_f16 GPU.
    let a_c = quant_f16(&Tensor::randn([2, 3, 4], 0.0, 1.0, &mut rng)).requires_grad_();
    let b_c = quant_f16(&Tensor::randn([2, 4, 5], 0.0, 1.0, &mut rng)).requires_grad_();
    let g_c = quant_f16(&Tensor::randn([2, 3, 5], 0.0, 1.0, &mut rng));
    let alpha = 0.25f32;
    let y_c = a_c.matmul_scaled_as(&b_c, alpha, DType::F32).unwrap();
    let gr_c = y_c.backward_with(&g_c).unwrap();

    let a_g = a_c.detach().to_device(dev).unwrap().to_dtype(DType::F16).unwrap().requires_grad_();
    let b_g = b_c.detach().to_device(dev).unwrap().to_dtype(DType::F16).unwrap().requires_grad_();
    let g_g = g_c.to_device(dev).unwrap();
    let y_g = a_g.matmul_scaled_as(&b_g, alpha, DType::F32).unwrap();
    assert_eq!(y_g.dtype(), DType::F32);
    assert_close(&y_g, &y_c, 1e-4, 1e-4, "nof16 matmul_scaled_as fwd");
    let gr_g = y_g.backward_with(&g_g).unwrap();
    assert_eq!(gr_g.get(&a_g).unwrap().dtype(), DType::F16);
    assert_eq!(gr_g.get(&b_g).unwrap().dtype(), DType::F16);
    assert_close(gr_g.get(&a_g).unwrap(), gr_c.get(&a_c).unwrap(), 1e-2, 1e-2, "nof16 matmul_scaled_as da");
    assert_close(gr_g.get(&b_g).unwrap(), gr_c.get(&b_c).unwrap(), 1e-2, 1e-2, "nof16 matmul_scaled_as db");

    // Direct Backend::matmul_as F16->F16 and F32->F16 fallbacks on !computes_f16 GPU.
    let m_16_16 = a_g.with_view(|va| b_g.with_view(|vb| be.matmul_as(va, vb, alpha, DType::F16))).unwrap();
    assert_eq!(m_16_16.dtype(), DType::F16);
    assert_close(
        &Tensor::from_storage(m_16_16, Shape::new(&[2, 3, 5])).unwrap(),
        &y_c,
        1e-2,
        1e-2,
        "nof16 matmul_as 16->16",
    );
    let a_f32 = a_c.detach().to_device(dev).unwrap();
    let b_f32 = b_c.detach().to_device(dev).unwrap();
    let m_32_16 =
        a_f32.with_view(|va| b_f32.with_view(|vb| be.matmul_as(va, vb, alpha, DType::F16))).unwrap();
    assert_eq!(m_32_16.dtype(), DType::F16);
    assert_close(
        &Tensor::from_storage(m_32_16, Shape::new(&[2, 3, 5])).unwrap(),
        &y_c,
        1e-2,
        1e-2,
        "nof16 matmul_as 32->16",
    );
}
