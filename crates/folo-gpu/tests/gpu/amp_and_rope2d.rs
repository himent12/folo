//! GPU vs CPU parity, dispatch-trace, and `ForwardPlans` tests for `rope2d`, `MultiHeadAttention` +
//! `qk_norm` + `RoPE2d`, AMP `Conv2d`/`Linear`, `matmul_scaled_as`, `reduce_sum_as`, and `!shader_f16`.

use folo_core::backend::ReduceOp;
use folo_core::rng::Rng;
use folo_core::{DType, Error as CoreError, Shape, Tensor, autocast, no_grad};
use folo_nn::{
    Conv2d, Conv2dConfig, Forward, Linear, Module, MultiHeadAttention, MultiHeadAttentionConfig, RoPE2d,
};

use super::{
    TEST_LOCK, assert_close, assert_plan_replays, assert_registered, copy_module_tensors, f32s, leaf,
    private_dev, private_no_f16_dev, quant_f16, shared_gpu_locked, to_dev, trace_ops,
};

#[test]
fn rope2d_gpu_parity_f32_f16_tables_forward_plans_and_single_dispatch() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev() else { return };
    let has_f16 = ctx.caps().shader_f16;
    let mut rng = Rng::seed(1001);

    let shapes = [
        (1, 2, 2, 3, 4),
        (2, 3, 4, 5, 8),
        (1, 2, 3, 4, 12),
        (2, 4, 4, 4, 16),
        (2, 4, 8, 8, 32),
        (1, 4, 6, 8, 64),
    ];
    for &(b, heads, gh, gw, hd) in &shapes {
        let mut rope_cpu = RoPE2d::new(hd, gh + 2, gw + 2).unwrap();
        let x_cpu = Tensor::randn([b, heads, gh * gw, hd], 0.0, 1.0, &mut rng).requires_grad_();
        let g_cpu = Tensor::randn([b, heads, gh * gw, hd], 0.0, 1.0, &mut rng);

        let y_ref = rope_cpu.apply(&x_cpu, gh, gw).unwrap();
        let gx_ref =
            y_ref.mul(&g_cpu).unwrap().sum_all().unwrap().backward().unwrap().get(&x_cpu).unwrap().clone();

        rope_cpu.to_device(dev).unwrap();
        let (x_gpu, g_gpu) = (leaf(&x_cpu, dev, DType::F32), to_dev(&g_cpu, dev, DType::F32));
        let (y_gpu, fwd_ops) = trace_ops(&ctx, || rope_cpu.apply(&x_gpu, gh, gw).unwrap());
        assert_eq!(fwd_ops.len(), 1, "F32 rope2d fwd must be 1 dispatch");
        assert_eq!(fwd_ops[0].name, "rope2d");
        assert_close(&y_gpu, &y_ref, 1e-5, 1e-5, &format!("rope2d f32 fwd {b}x{heads}x{gh}x{gw}x{hd}"));

        let (grads_gpu, bwd_ops) = trace_ops(&ctx, || y_gpu.backward_with(&g_gpu).unwrap());
        assert_eq!((bwd_ops.len(), bwd_ops[0].name), (1, "rope2d"));
        assert_close(
            grads_gpu.get(&x_gpu).unwrap(),
            &gx_ref,
            1e-5,
            1e-5,
            &format!("rope2d f32 bwd {b}x{heads}x{gh}x{gw}x{hd}"),
        );

        if has_f16 {
            let (x_q, g_q) = (quant_f16(&x_cpu.detach()), quant_f16(&g_cpu));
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
                let (xg, gg) = (leaf(&x_q, dev, x_dt), to_dev(&g_q, dev, x_dt));
                let (yg, fops) = trace_ops(&ctx, || rope_mod.apply(&xg, gh, gw).unwrap());
                assert_eq!((yg.dtype(), fops.len(), fops[0].name), (x_dt, 1, "rope2d"));
                assert_close(&yg, &y_c, 3e-3, 3e-3, &format!("{label} fwd {b}x{heads}x{gh}x{gw}x{hd}"));

                let (gr, bops) = trace_ops(&ctx, || yg.backward_with(&gg).unwrap());
                assert_eq!((bops.len(), bops[0].name), (1, "rope2d"));
                let dxg = gr.get(&xg).unwrap();
                assert_eq!(dxg.dtype(), x_dt);
                assert_close(dxg, &gx_c, 3e-3, 3e-3, &format!("{label} bwd {b}x{heads}x{gh}x{gw}x{hd}"));
            }
        }
    }

    if has_f16 {
        for tab_f16 in [false, true] {
            let mut rope = RoPE2d::new(32, 8, 8).unwrap();
            if tab_f16 {
                rope.to_dtype(DType::F16).unwrap();
            }
            rope.to_device(dev).unwrap();
            let x = to_dev(&Tensor::randn([1, 4, 64, 32], 0.0, 1.0, &mut rng), dev, DType::F16);
            let exts: Vec<Tensor> = rope.named_tensors().into_iter().map(|nt| nt.tensor).collect();
            assert_plan_replays(
                1,
                &exts,
                || x.clone(),
                |inp| rope.apply(inp, 8, 8).map_err(|e| CoreError::Autograd(e.to_string())),
                &format!("RoPE2d ForwardPlans tab_f16={tab_f16}"),
            );
        }
    }
    assert_registered(&ctx, "rope2d");
}

#[test]
fn mha_qk_norm_rope2d_f16_parity_tc_dispatch_and_forward_plans() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev() else { return };
    if !ctx.caps().shader_f16 {
        return;
    }
    let mut rng = Rng::seed(1002);
    let (b, c, gh, gw, heads) = (2usize, 128usize, 8usize, 8usize, 4usize);
    let cfg = MultiHeadAttentionConfig::new(c, heads).qk_norm(true).bias(true);
    let mha_cpu = MultiHeadAttention::new(cfg, &mut rng);
    let rope_cpu = RoPE2d::new(c / heads, gh, gw).unwrap();
    let x_cpu = quant_f16(&Tensor::randn([b, c, gh, gw], 0.0, 1.0, &mut rng)).requires_grad_();
    let w_loss_cpu = quant_f16(&Tensor::randn([b, c, gh, gw], 0.0, 0.5, &mut rng));
    let y_ref = mha_cpu.forward_2d(&x_cpu, Some(&rope_cpu)).unwrap();
    let g_ref = y_ref.mul(&w_loss_cpu).unwrap().sum_all().unwrap().backward().unwrap();

    // 1. AMP F16 training (F32 master weights & F32 RoPE2d tables).
    let mut mha_amp = MultiHeadAttention::new(cfg, &mut Rng::seed(9999));
    let mut rope_amp = RoPE2d::new(c / heads, gh, gw).unwrap();
    copy_module_tensors(&mha_amp, &mha_cpu);
    mha_amp.to_device(dev).unwrap();
    rope_amp.to_device(dev).unwrap();
    let x_amp = leaf(&x_cpu, dev, DType::F16);
    let w_loss_gpu = to_dev(&w_loss_cpu, dev, DType::F32);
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
    if ctx.caps().max_storage_buffers >= 5 {
        assert_eq!(fwd_ops.iter().filter(|o| o.name.starts_with("flash_attn_fwd_")).count(), 1);
    }
    if ctx.caps().max_storage_buffers >= 11 {
        assert_eq!(fwd_ops.iter().filter(|o| o.name == "qkv_norm_rope2d_fwd_rstd").count(), 1);
        assert_eq!(fwd_ops.iter().filter(|o| o.name.starts_with("cast")).count(), 0);
    }
    if ctx.tensor_cores() {
        assert_eq!(fwd_ops.iter().filter(|o| o.name == "gemm").count(), 0);
        assert_eq!(fwd_ops.iter().filter(|o| o.name == "flash_attn_fwd_coop_lse").count(), 1);
    }

    let loss_amp = y_amp.to_dtype(DType::F32).unwrap().mul(&w_loss_gpu).unwrap().sum_all().unwrap();
    let (g_amp, bwd_ops) = trace_ops(&ctx, || loss_amp.backward().unwrap());
    assert_close(g_amp.get(&x_amp).unwrap(), g_ref.get(&x_cpu).unwrap(), 4e-2, 5e-2, "MHA AMP dx");
    for ((name, pc), (_, pg)) in mha_cpu.named_parameters().into_iter().zip(mha_amp.named_parameters()) {
        let (got, want) = (g_amp.get(&pg).unwrap(), g_ref.get(&pc).unwrap());
        assert_eq!(got.dtype(), DType::F32, "AMP param {name} grad must be F32");
        let scale = f32s(want).iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(1.0);
        assert_close(got, want, 3e-2 * scale, 5e-2, &format!("MHA AMP grad {name}"));
    }
    if ctx.caps().max_storage_buffers >= 12 {
        assert_eq!(bwd_ops.iter().filter(|o| o.name == "qkv_norm_rope2d_bwd_dx").count(), 1);
    }
    if ctx.tensor_cores() {
        assert_eq!(bwd_ops.iter().filter(|o| o.name == "gemm").count(), 0);
        assert!(bwd_ops.iter().any(|o| o.name == "flash_attn_bwd_dq_scalar"));
        assert!(bwd_ops.iter().any(|o| o.name == "flash_attn_bwd_dkv_scalar"));
    }

    // 2. Pure-F16 inference + ForwardPlans.
    let _g = no_grad();
    let mut mha_f16 = MultiHeadAttention::new(cfg, &mut Rng::seed(8888));
    let mut rope_f16 = RoPE2d::new(c / heads, gh, gw).unwrap();
    copy_module_tensors(&mha_f16, &mha_cpu);
    mha_f16.to_dtype(DType::F16).unwrap();
    rope_f16.to_dtype(DType::F16).unwrap();
    mha_f16.to_device(dev).unwrap();
    rope_f16.to_device(dev).unwrap();

    let x_f16 = to_dev(&x_cpu.detach(), dev, DType::F16);
    let (y_f16, inf_ops) = trace_ops(&ctx, || mha_f16.forward_2d(&x_f16, Some(&rope_f16)).unwrap());
    assert_eq!(y_f16.dtype(), DType::F16);
    assert_close(&y_f16, &y_ref, 2e-2, 2e-2, "MHA pure-F16 fwd");
    if ctx.caps().max_storage_buffers >= 10 {
        assert!(inf_ops.len() <= 18, "pure-F16 MHA dispatches {} > 18", inf_ops.len());
    }
    let mut exts: Vec<Tensor> = mha_f16.named_tensors().into_iter().map(|nt| nt.tensor).collect();
    exts.extend(rope_f16.named_tensors().into_iter().map(|nt| nt.tensor));
    assert_plan_replays(
        7,
        &exts,
        || x_f16.clone(),
        |inp| mha_f16.forward_2d(inp, Some(&rope_f16)).map_err(|e| CoreError::Autograd(e.to_string())),
        "F16 MHA+RoPE2d ForwardPlans",
    );
    assert_registered(&ctx, "mha");
}

#[test]
fn conv2d_and_linear_amp_parity_no_full_tensor_bias_casts_and_no_f16_overflow() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev() else { return };
    if !ctx.caps().shader_f16 {
        return;
    }
    let mut rng = Rng::seed(1003);
    let conv_cpu = Conv2d::new(Conv2dConfig::new(16, 32, 3).padding(1).bias(true), &mut rng);
    let lin_cpu = Linear::new(32, 24, true, &mut rng);
    let x_cpu = quant_f16(&Tensor::randn([4, 16, 8, 8], 0.0, 0.5, &mut rng)).requires_grad_();
    let w_loss_cpu = quant_f16(&Tensor::randn([4, 64, 24], 0.0, 0.5, &mut rng));

    let run_net = |conv: &Conv2d, lin: &Linear, x: &Tensor| -> Tensor {
        let h = conv.forward(x).unwrap().silu().unwrap();
        let (b, c, hh, ww) = h.dims4().unwrap();
        lin.forward(&h.reshape([b, c, hh * ww]).unwrap().transpose(1, 2).unwrap()).unwrap()
    };
    let y_ref = run_net(&conv_cpu, &lin_cpu, &x_cpu);
    let g_ref = y_ref.mul(&w_loss_cpu).unwrap().sum_all().unwrap().backward().unwrap();

    let mut conv_gpu = Conv2d::new(Conv2dConfig::new(16, 32, 3).padding(1).bias(true), &mut Rng::seed(1));
    let mut lin_gpu = Linear::new(32, 24, true, &mut Rng::seed(2));
    copy_module_tensors(&conv_gpu, &conv_cpu);
    copy_module_tensors(&lin_gpu, &lin_cpu);
    conv_gpu.to_device(dev).unwrap();
    lin_gpu.to_device(dev).unwrap();
    let x_gpu = leaf(&x_cpu, dev, DType::F16);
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
    assert!(fwd_ops.iter().all(|o| !o.name.starts_with("cast")));

    let g_up = to_dev(&w_loss_cpu, dev, DType::F16);
    let (g_amp, bwd_ops) = trace_ops(&ctx, || y_amp.backward_with(&g_up).unwrap());
    assert!(bwd_ops.iter().all(|o| !o.name.starts_with("cast")));
    if ctx.tensor_cores() {
        assert_eq!(bwd_ops.iter().filter(|o| o.name == "gemm").count(), 0);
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
    let dx = g_amp.get(&x_gpu).unwrap();
    assert_eq!(dx.dtype(), DType::F16);
    let dx_scale = f32s(g_ref.get(&x_cpu).unwrap()).iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(1.0);
    assert_close(dx, g_ref.get(&x_cpu).unwrap(), 2e-2 * dx_scale, 3e-2, "dx");

    // 2. Overflow-free F32 bias & weight accumulation (> F16::MAX = 65504) for Linear and Conv2d.
    let mut lin_big = Linear::from_tensors(
        Tensor::full([8, 8], 0.25f32).requires_grad_(),
        Some(Tensor::zeros([8]).requires_grad_()),
    )
    .unwrap();
    lin_big.to_device(dev).unwrap();
    let x_big = leaf(&Tensor::ones([16, 8]), dev, DType::F16);
    let y_big = {
        let _a = autocast();
        lin_big.forward(&x_big).unwrap()
    };
    let gr_big = y_big.backward_with(&to_dev(&Tensor::full([16, 8], 8192.0f32), dev, DType::F16)).unwrap();
    let (gb_lin, gw_lin) =
        (gr_big.get(lin_big.bias.as_ref().unwrap()).unwrap(), gr_big.get(&lin_big.weight).unwrap());
    assert_eq!((gb_lin.dtype(), gw_lin.dtype()), (DType::F32, DType::F32));
    assert!(f32s(gb_lin).iter().all(|&v| (v - 131_072.0).abs() < 1e-1));
    assert!(f32s(gw_lin).iter().all(|&v| (v - 131_072.0).abs() < 1e-1));

    let mut conv_big = Conv2d::from_tensors(
        Conv2dConfig::new(4, 4, 1).bias(true),
        Tensor::full([4, 4, 1, 1], 0.25f32).requires_grad_(),
        Some(Tensor::zeros([4]).requires_grad_()),
    )
    .unwrap();
    conv_big.to_device(dev).unwrap();
    let cx_big = leaf(&Tensor::ones([2, 4, 4, 4]), dev, DType::F16);
    let cy_big = {
        let _a = autocast();
        conv_big.forward(&cx_big).unwrap()
    };
    let cgr_big =
        cy_big.backward_with(&to_dev(&Tensor::full([2, 4, 4, 4], 4096.0f32), dev, DType::F16)).unwrap();
    let gb_conv = cgr_big.get(conv_big.bias.as_ref().unwrap()).unwrap();
    assert_eq!(gb_conv.dtype(), DType::F32);
    assert!(f32s(gb_conv).iter().all(|&v| (v - 131_072.0).abs() < 1e-1));
    assert_registered(&ctx, "amp_conv_linear");
}

#[test]
fn matmul_scaled_as_and_reduce_sum_as_tc_and_non_tc_parity() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((_shared_lk, ctx_shared, dev_shared)) = shared_gpu_locked() else { return };
    if !ctx_shared.caps().shader_f16 {
        return;
    }
    let mut rng = Rng::seed(1004);
    let Some((dev_notc, ctx_notc)) = private_dev() else { return };
    ctx_notc.set_tensor_cores(false);

    for (label, dev) in [("shared", dev_shared), ("non_tc", dev_notc)] {
        for &(batch, m, k, n) in &[(2, 5, 7, 3), (4, 64, 32, 64), (1, 17, 16, 20)] {
            let a_c = quant_f16(&Tensor::randn([batch, m, k], 0.0, 1.0, &mut rng)).requires_grad_();
            let b_c = quant_f16(&Tensor::randn([batch, n, k], 0.0, 1.0, &mut rng)).requires_grad_();
            let g_c = quant_f16(&Tensor::randn([batch, m, n], 0.0, 1.0, &mut rng));
            let scale = (k as f64).powf(-0.5) as f32;
            let y_c = a_c.matmul_scaled_as(&b_c.transpose(-2, -1).unwrap(), scale, DType::F32).unwrap();
            let gr_c = y_c.backward_with(&g_c).unwrap();

            let (a_g, b_g, g_g) =
                (leaf(&a_c, dev, DType::F16), leaf(&b_c, dev, DType::F16), to_dev(&g_c, dev, DType::F32));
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
            assert_eq!(
                (gr_g.get(&a_g).unwrap().dtype(), gr_g.get(&b_g).unwrap().dtype()),
                (DType::F16, DType::F16)
            );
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

        let x_c = quant_f16(&Tensor::randn([3, 8, 7, 9], 0.0, 1.0, &mut rng)).requires_grad_();
        let x_g = leaf(&x_c, dev, DType::F16);
        for dims in [vec![0usize], vec![3], vec![0, 2, 3], vec![0, 1, 2, 3]] {
            let y_c = x_c.reduce_sum_as(dims.clone(), false, DType::F32).unwrap();
            let y_g = x_g.reduce_sum_as(dims.clone(), false, DType::F32).unwrap();
            assert_eq!(y_g.dtype(), DType::F32);
            assert_close(&y_g, &y_c, 2e-3, 1e-3, &format!("{label} reduce_sum_as {dims:?}"));
        }
    }

    // Extreme alpha / upstream F32 gradient scaling on shader_f16 GPU.
    for (tag, val, g_val, alpha, want, atol, rtol) in [
        ("alpha=0", 0.5f32, 100_000.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32),
        ("alpha=0.125", 0.25, 100_000.0, 0.125, 6_250.0, 1e-1, 1e-3),
        ("alpha=1024", 1.0, 1e-8, 1024.0, 2.048e-5, 2e-7, 1e-2),
    ] {
        let x = leaf(&Tensor::full([2, 3], val), dev_shared, DType::F16);
        let y = leaf(&Tensor::full([3, 2], val), dev_shared, DType::F16);
        let g = to_dev(&Tensor::full([2, 2], g_val), dev_shared, DType::F32);
        let gr = x.matmul_scaled_as(&y, alpha, DType::F32).unwrap().backward_with(&g).unwrap();
        assert_close(gr.get(&x).unwrap(), &Tensor::full([2, 3], want), atol, rtol, &format!("{tag} gx"));
        assert_close(gr.get(&y).unwrap(), &Tensor::full([3, 2], want), atol, rtol, &format!("{tag} gy"));
    }
    assert_registered(&ctx_notc, "matmul_reduce_as");
}

#[test]
fn reduce_sum_as_long_split_f16_to_f32_parity() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev() else { return };
    if !ctx.caps().shader_f16 {
        return;
    }
    let mut rng = Rng::seed(1005);
    for &(shape, dim) in
        &[(&[1usize, 16384][..], 1usize), (&[1, 16387], 1), (&[16384, 32], 0), (&[16387, 33], 0)]
    {
        let x_c = quant_f16(&Tensor::randn(shape, 0.0, 0.25, &mut rng));
        let y_c = x_c.reduce_sum_as([dim], false, DType::F32).unwrap();
        let x_g = to_dev(&x_c, dev, DType::F16);
        let (y_g, ops) = trace_ops(&ctx, || x_g.reduce_sum_as([dim], false, DType::F32).unwrap());
        assert_eq!((y_g.dtype(), ops.len()), (DType::F32, 2));
        assert_close(&y_g, &y_c, 2e-2, 2e-3, &format!("split reduce_sum_as {shape:?} dim {dim}"));
    }
    assert_registered(&ctx, "split_reduce_sum_as");
}

#[test]
fn forecast_midpoint_rounds_all_finite_half_ties_without_shader_f16() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_no_f16_dev() else { return };
    assert!(!ctx.caps().shader_f16);
    let _guard = no_grad();
    // Adjacent finite magnitudes give exact halfway cases, including at
    // every exponent transition. The views start on opposite word halves.
    const N: usize = 0x7bff;
    for sign in [0u16, 0x8000] {
        let values = (0..=N).map(|i| half::f16::from_bits(sign | i as u16)).collect::<Vec<_>>();
        let x = Tensor::from_vec(values, [N + 1]).unwrap().to_device(dev).unwrap();
        let lhs = x.narrow(0, 0, N).unwrap();
        let rhs = x.narrow(0, 1, N).unwrap();
        let (actual, ops) = trace_ops(&ctx, || folo_gpu::try_forecast_midpoint(&lhs, &rhs).unwrap().unwrap());
        assert_eq!(ops.len(), 1);
        for (i, got) in super::f16_bits(&actual).into_iter().enumerate() {
            let want = sign | (i + (i & 1)) as u16;
            assert_eq!(got, want, "sign {sign:#06x}, lower magnitude {i:#06x}");
        }
        let same = folo_gpu::try_forecast_midpoint(&rhs, &rhs).unwrap().unwrap();
        assert_eq!(super::f16_bits(&same), super::f16_bits(&rhs));
    }
}

#[test]
fn gpu_without_shader_f16_reduce_as_and_matmul_as_fallbacks() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_no_f16_dev() else { return };
    assert!(!ctx.caps().shader_f16);
    let be = folo_core::backend::backend(dev).unwrap();
    assert!(!be.computes_f16());

    let mut rng = Rng::seed(1006);
    let x_c = quant_f16(&Tensor::randn([3, 5, 4], 0.0, 1.0, &mut rng));
    let x_f32 = to_dev(&x_c, dev, DType::F32);
    let x_f16 = to_dev(&x_c, dev, DType::F16);
    let (sum_ref, max_ref, out_shape) =
        (x_c.sum(1, true).unwrap(), x_c.max(1, true).unwrap(), Shape::new(&[3, 1, 4]));

    for (tag, src, op, out_dt, want, tol) in [
        ("sum 16->32", &x_f16, ReduceOp::Sum, DType::F32, &sum_ref, 1e-4f32),
        ("sum 32->16", &x_f32, ReduceOp::Sum, DType::F16, &sum_ref, 1e-2),
        ("max 16->16", &x_f16, ReduceOp::Max, DType::F16, &max_ref, 1e-3),
    ] {
        let s = src.with_view(|v| be.reduce_as(op, v, 1, out_dt)).unwrap();
        assert_eq!(s.dtype(), out_dt);
        assert_close(&Tensor::from_storage(s, out_shape.clone()).unwrap(), want, tol, tol, tag);
    }
    assert_eq!(
        x_f16.with_view(|v| be.reduce_as(ReduceOp::ArgMax, v, 1, DType::I64)).unwrap().dtype(),
        DType::I64
    );
    assert!(matches!(
        x_f16.with_view(|v| be.reduce_as(ReduceOp::ArgMax, v, 1, DType::F32)),
        Err(CoreError::DTypeMismatch { op: "reduce_as", expected: DType::I64, got: DType::F32 })
    ));

    let a_c = quant_f16(&Tensor::randn([2, 3, 4], 0.0, 1.0, &mut rng)).requires_grad_();
    let b_c = quant_f16(&Tensor::randn([2, 4, 5], 0.0, 1.0, &mut rng)).requires_grad_();
    let g_c = quant_f16(&Tensor::randn([2, 3, 5], 0.0, 1.0, &mut rng));
    let alpha = 0.25f32;
    let y_c = a_c.matmul_scaled_as(&b_c, alpha, DType::F32).unwrap();
    let gr_c = y_c.backward_with(&g_c).unwrap();

    let (a_g, b_g, g_g) =
        (leaf(&a_c, dev, DType::F16), leaf(&b_c, dev, DType::F16), to_dev(&g_c, dev, DType::F32));
    let y_g = a_g.matmul_scaled_as(&b_g, alpha, DType::F32).unwrap();
    assert_eq!(y_g.dtype(), DType::F32);
    assert_close(&y_g, &y_c, 1e-4, 1e-4, "nof16 matmul_scaled_as fwd");
    let gr_g = y_g.backward_with(&g_g).unwrap();
    assert_eq!((gr_g.get(&a_g).unwrap().dtype(), gr_g.get(&b_g).unwrap().dtype()), (DType::F16, DType::F16));
    assert_close(gr_g.get(&a_g).unwrap(), gr_c.get(&a_c).unwrap(), 1e-2, 1e-2, "nof16 matmul_scaled_as da");
    assert_close(gr_g.get(&b_g).unwrap(), gr_c.get(&b_c).unwrap(), 1e-2, 1e-2, "nof16 matmul_scaled_as db");

    for (tag, a, b) in [
        ("nof16 matmul_as 16->16", a_g, b_g),
        (
            "nof16 matmul_as 32->16",
            to_dev(&a_c.detach(), dev, DType::F32),
            to_dev(&b_c.detach(), dev, DType::F32),
        ),
    ] {
        let m = a.with_view(|va| b.with_view(|vb| be.matmul_as(va, vb, alpha, DType::F16))).unwrap();
        assert_eq!(m.dtype(), DType::F16);
        assert_close(&Tensor::from_storage(m, Shape::new(&[2, 3, 5])).unwrap(), &y_c, 1e-2, 1e-2, tag);
    }
}
