//! GPU vs CPU parity, dispatch-trace, and `ForwardPlans` tests for `rope2d`, `MultiHeadAttention` +
//! `qk_norm` + `RoPE2d`, AMP `Conv2d`/`Linear`, `matmul_scaled_as`, `reduce_sum_as`, and `!shader_f16`.

use folo_core::backend::ReduceOp;
use folo_core::rng::Rng;
use folo_core::{DType, Error as CoreError, Tensor, autocast, no_grad};
use folo_nn::{
    Conv2d, Conv2dConfig, Forward, Linear, Module, MultiHeadAttention, MultiHeadAttentionConfig, RoPE2d,
};

use super::{
    TEST_LOCK, assert_bwd_coop_ops, assert_close, assert_close_scaled, assert_ops, assert_plan_replays,
    assert_registered, check_grad, check_grads, close, copy_module_tensors, dev_randn, f16_bits, f32s,
    from_storage_t, full_on, leaf, private_dev, private_no_f16_dev, quant_f16, shared_gpu_locked, to_dev,
    trace_ops,
};

#[test]
fn rope2d_and_mha_qk_norm_f16_parity_tc_dispatch_and_plans() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev() else { return };
    let (f16, mut rng) = (ctx.caps().shader_f16, Rng::seed(1001));

    // 1. RoPE2d parity across head dims + F16 tables + ForwardPlans.
    for &(b, h, gh, gw, hd) in &[(1, 2, 2, 3, 4), (1, 2, 3, 4, 12), (2, 4, 8, 8, 32), (1, 4, 6, 8, 64)] {
        let mut rcpu = RoPE2d::new(hd, gh + 2, gw + 2).unwrap();
        let xc = Tensor::randn([b, h, gh * gw, hd], 0.0, 1.0, &mut rng).requires_grad_();
        let gc = Tensor::randn([b, h, gh * gw, hd], 0.0, 1.0, &mut rng);
        let yr = rcpu.apply(&xc, gh, gw).unwrap();
        let gxr = yr.backward_with(&gc).unwrap().get(&xc).unwrap().clone();
        rcpu.to_device(dev).unwrap();
        let (xg, gg) = (leaf(&xc, dev, DType::F32), to_dev(&gc, dev, DType::F32));
        let yg = assert_ops(&ctx, &["rope2d"], "rope f32", || rcpu.apply(&xg, gh, gw).unwrap());
        close(&yg, &yr, 1e-5, "rope f32");
        let gr = assert_ops(&ctx, &["rope2d"], "rope bwd", || yg.backward_with(&gg).unwrap());
        close(gr.get(&xg).unwrap(), &gxr, 1e-5, "rope bwd");
        if f16 {
            let (xq, gq) = (quant_f16(&xc.detach()), quant_f16(&gc));
            for (tf16, xdt) in [(false, DType::F16), (true, DType::F16), (true, DType::F32)] {
                let mut rm = RoPE2d::new(hd, gh + 2, gw + 2).unwrap();
                if tf16 {
                    rm.to_dtype(DType::F16).unwrap();
                }
                let xcl = xq.detach().requires_grad_();
                let yc = rm.apply(&xcl, gh, gw).unwrap();
                let gxc = yc.backward_with(&gq).unwrap().get(&xcl).unwrap().clone();
                rm.to_device(dev).unwrap();
                let (xg, gg) = (leaf(&xq, dev, xdt), to_dev(&gq, dev, xdt));
                let yg = assert_ops(&ctx, &["rope2d"], "rope mix", || rm.apply(&xg, gh, gw).unwrap());
                assert_eq!(yg.dtype(), xdt);
                close(&yg, &yc, 3e-3, "rope mix");
                let gr = assert_ops(&ctx, &["rope2d"], "rope mix bwd", || yg.backward_with(&gg).unwrap());
                assert_eq!(gr.get(&xg).unwrap().dtype(), xdt);
                close(gr.get(&xg).unwrap(), &gxc, 3e-3, "rope mix bwd");
            }
        }
    }
    if f16 {
        let mut rp = RoPE2d::new(32, 8, 8).unwrap();
        rp.to_dtype(DType::F16).unwrap();
        rp.to_device(dev).unwrap();
        let x = dev_randn([1, 4, 64, 32], 1.0, dev, DType::F16, &mut rng);
        let exts: Vec<_> = rp.named_tensors().into_iter().map(|nt| nt.tensor).collect();
        assert_plan_replays(
            1,
            &exts,
            || x.clone(),
            |i| rp.apply(i, 8, 8).map_err(|e| CoreError::Autograd(e.to_string())),
            "RoPE2d plan",
        );

        // 2. MHA + qk_norm + RoPE2d AMP F16 training & pure-F16 inference + ForwardPlans.
        let cfg = MultiHeadAttentionConfig::new(128, 4).qk_norm(true).bias(true);
        let (mc, rc) = (MultiHeadAttention::new(cfg, &mut rng), RoPE2d::new(32, 8, 8).unwrap());
        let xc = quant_f16(&Tensor::randn([2, 128, 8, 8], 0.0, 1.0, &mut rng)).requires_grad_();
        let wl = quant_f16(&Tensor::randn([2, 128, 8, 8], 0.0, 0.5, &mut rng));
        let yr = mc.forward_2d(&xc, Some(&rc)).unwrap();
        let gr = yr.mul(&wl).unwrap().sum_all().unwrap().backward().unwrap();

        let (mut ma, mut ra) =
            (MultiHeadAttention::new(cfg, &mut Rng::seed(9999)), RoPE2d::new(32, 8, 8).unwrap());
        copy_module_tensors(&ma, &mc);
        ma.to_device(dev).unwrap();
        ra.to_device(dev).unwrap();
        let (xa, wlg) = (leaf(&xc, dev, DType::F16), to_dev(&wl, dev, DType::F32));
        {
            let _a = autocast();
            let _ = ma.forward_2d(&xa, Some(&ra)).unwrap();
        }
        let (ya, fops) = trace_ops(&ctx, || {
            let _a = autocast();
            ma.forward_2d(&xa, Some(&ra)).unwrap()
        });
        assert_eq!(ya.dtype(), DType::F16);
        close(&ya, &yr, 2e-2, "MHA AMP fwd");
        if ctx.caps().max_storage_buffers >= 11 {
            assert_eq!(fops.iter().filter(|o| o.name == "qkv_norm_rope2d_fwd_rstd").count(), 1);
            assert_eq!(fops.iter().filter(|o| o.name.starts_with("cast")).count(), 0);
        }
        if ctx.tensor_cores() {
            assert_eq!(fops.iter().filter(|o| o.name == "gemm").count(), 0);
            assert_eq!(fops.iter().filter(|o| o.name == "flash_attn_fwd_coop_lse").count(), 1);
        }
        let (ga, bops) = trace_ops(&ctx, || {
            ya.to_dtype(DType::F32).unwrap().mul(&wlg).unwrap().sum_all().unwrap().backward().unwrap()
        });
        check_grad(&ga, &gr, &xa, &xc, 4e-2, 5e-2, "MHA dx");
        for ((nm, pc), (_, pg)) in mc.named_parameters().into_iter().zip(ma.named_parameters()) {
            let (got, want) = (ga.get(&pg).unwrap(), gr.get(&pc).unwrap());
            assert_eq!(got.dtype(), DType::F32, "{nm}");
            assert_close_scaled(got, want, 3e-2, 5e-2, &nm);
        }
        if ctx.caps().max_storage_buffers >= 12 {
            assert_eq!(bops.iter().filter(|o| o.name == "qkv_norm_rope2d_bwd_dx").count(), 1);
        }
        if ctx.tensor_cores() {
            assert_eq!(bops.iter().filter(|o| o.name == "gemm").count(), 0);
            assert_bwd_coop_ops(&bops, "MHA");
        }

        let _ng = no_grad();
        let (mut m16, mut r16) =
            (MultiHeadAttention::new(cfg, &mut Rng::seed(8888)), RoPE2d::new(32, 8, 8).unwrap());
        copy_module_tensors(&m16, &mc);
        m16.to_dtype(DType::F16).unwrap();
        r16.to_dtype(DType::F16).unwrap();
        m16.to_device(dev).unwrap();
        r16.to_device(dev).unwrap();
        let x16 = to_dev(&xc.detach(), dev, DType::F16);
        let (y16, iops) = trace_ops(&ctx, || m16.forward_2d(&x16, Some(&r16)).unwrap());
        assert_eq!(y16.dtype(), DType::F16);
        close(&y16, &yr, 2e-2, "MHA f16");
        assert!(ctx.caps().max_storage_buffers < 10 || iops.len() <= 18);
        let mut exts: Vec<_> = m16.named_tensors().into_iter().map(|nt| nt.tensor).collect();
        exts.extend(r16.named_tensors().into_iter().map(|nt| nt.tensor));
        assert_plan_replays(
            7,
            &exts,
            || x16.clone(),
            |i| m16.forward_2d(i, Some(&r16)).map_err(|e| CoreError::Autograd(e.to_string())),
            "MHA plan",
        );
    }
    assert_registered(&ctx, "rope2d+mha");
}

#[test]
fn amp_conv_linear_matmul_reduce_as_and_no_f16() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((_slk, ctx_s, dev_s)) = shared_gpu_locked() else { return };
    let mut rng = Rng::seed(1003);

    if ctx_s.caps().shader_f16 {
        let Some((dev, ctx)) = private_dev() else { return };
        // 1. AMP Conv2d + Linear parity + zero-cast + overflow-free F32 grad accumulation (> 65504).
        let (cc, lc) = (
            Conv2d::new(Conv2dConfig::new(16, 32, 3).padding(1).bias(true), &mut rng),
            Linear::new(32, 24, true, &mut rng),
        );
        let xc = quant_f16(&Tensor::randn([4, 16, 8, 8], 0.0, 0.5, &mut rng)).requires_grad_();
        let wl = quant_f16(&Tensor::randn([4, 64, 24], 0.0, 0.5, &mut rng));
        let run = |c: &Conv2d, l: &Linear, x: &Tensor| {
            let h = c.forward(x).unwrap().silu().unwrap();
            let (b, ch, hh, ww) = h.dims4().unwrap();
            l.forward(&h.reshape([b, ch, hh * ww]).unwrap().transpose(1, 2).unwrap()).unwrap()
        };
        let yr = run(&cc, &lc, &xc);
        let gr = yr.mul(&wl).unwrap().sum_all().unwrap().backward().unwrap();
        let (mut cg, mut lg) = (
            Conv2d::new(Conv2dConfig::new(16, 32, 3).padding(1).bias(true), &mut Rng::seed(1)),
            Linear::new(32, 24, true, &mut Rng::seed(2)),
        );
        copy_module_tensors(&cg, &cc);
        copy_module_tensors(&lg, &lc);
        cg.to_device(dev).unwrap();
        lg.to_device(dev).unwrap();
        let xg = leaf(&xc, dev, DType::F16);
        {
            let _a = autocast();
            let _ = run(&cg, &lg, &xg);
        }
        let (ya, fops) = trace_ops(&ctx, || {
            let _a = autocast();
            run(&cg, &lg, &xg)
        });
        assert_eq!(ya.dtype(), DType::F16);
        close(&ya, &yr, 2e-2, "AMP conv+lin");
        assert!(fops.iter().all(|o| !o.name.starts_with("cast")));
        let wl_f16 = to_dev(&wl, dev, DType::F16);
        let (ga, bops) = trace_ops(&ctx, || ya.backward_with(&wl_f16).unwrap());
        assert!(
            bops.iter().all(|o| !o.name.starts_with("cast"))
                && (!ctx.tensor_cores() || bops.iter().all(|o| o.name != "gemm"))
        );
        for (g, w) in [
            (&cg.weight, &cc.weight),
            (cg.bias.as_ref().unwrap(), cc.bias.as_ref().unwrap()),
            (&lg.weight, &lc.weight),
            (lg.bias.as_ref().unwrap(), lc.bias.as_ref().unwrap()),
        ] {
            assert_eq!(ga.get(g).unwrap().dtype(), DType::F32);
            assert_close_scaled(ga.get(g).unwrap(), gr.get(w).unwrap(), 2e-2, 3e-2, "amp p");
        }
        assert_eq!(ga.get(&xg).unwrap().dtype(), DType::F16);
        assert_close_scaled(ga.get(&xg).unwrap(), gr.get(&xc).unwrap(), 2e-2, 3e-2, "amp dx");

        let mut lb = Linear::from_tensors(
            Tensor::full([8, 8], 0.25f32).requires_grad_(),
            Some(Tensor::zeros([8]).requires_grad_()),
        )
        .unwrap();
        lb.to_device(dev).unwrap();
        let yb = {
            let _a = autocast();
            lb.forward(&full_on([16, 8], 1.0, DType::F16, dev).requires_grad_()).unwrap()
        };
        let gb = yb.backward_with(&full_on([16, 8], 8192.0, DType::F16, dev)).unwrap();
        for p in [lb.bias.as_ref().unwrap(), &lb.weight] {
            assert!(
                gb.get(p).unwrap().dtype() == DType::F32
                    && f32s(gb.get(p).unwrap()).iter().all(|&v| (v - 131_072.0).abs() < 1e-1)
            );
        }
        let mut cb = Conv2d::from_tensors(
            Conv2dConfig::new(4, 4, 1).bias(true),
            Tensor::full([4, 4, 1, 1], 0.25f32).requires_grad_(),
            Some(Tensor::zeros([4]).requires_grad_()),
        )
        .unwrap();
        cb.to_device(dev).unwrap();
        let cy = {
            let _a = autocast();
            cb.forward(&full_on([2, 4, 4, 4], 1.0, DType::F16, dev).requires_grad_()).unwrap()
        };
        let gcb = cy
            .backward_with(&full_on([2, 4, 4, 4], 4096.0, DType::F16, dev))
            .unwrap()
            .get(cb.bias.as_ref().unwrap())
            .unwrap()
            .clone();
        assert!(gcb.dtype() == DType::F32 && f32s(&gcb).iter().all(|&v| (v - 131_072.0).abs() < 1e-1));

        // 2. matmul_scaled_as & reduce_sum_as (shared + non-TC, alpha extremes, long split reductions).
        ctx.set_tensor_cores(false);
        for d in [dev_s, dev] {
            for &(b, m, k, n) in &[(2, 5, 7, 3), (4, 64, 32, 64)] {
                let (ac, bc, gc) = (
                    quant_f16(&Tensor::randn([b, m, k], 0.0, 1.0, &mut rng)).requires_grad_(),
                    quant_f16(&Tensor::randn([b, n, k], 0.0, 1.0, &mut rng)).requires_grad_(),
                    quant_f16(&Tensor::randn([b, m, n], 0.0, 1.0, &mut rng)),
                );
                let sc = (k as f64).powf(-0.5) as f32;
                let yc = ac.matmul_scaled_as(&bc.transpose(-2, -1).unwrap(), sc, DType::F32).unwrap();
                let grc = yc.backward_with(&gc).unwrap();
                let (ag, bg, gg) =
                    (leaf(&ac, d, DType::F16), leaf(&bc, d, DType::F16), to_dev(&gc, d, DType::F32));
                let yg = ag.matmul_scaled_as(&bg.transpose(-2, -1).unwrap(), sc, DType::F32).unwrap();
                assert_eq!(yg.dtype(), DType::F32);
                close(&yg, &yc, 2e-2, "mm_as");
                let grg = yg.backward_with(&gg).unwrap();
                assert_eq!(
                    (grg.get(&ag).unwrap().dtype(), grg.get(&bg).unwrap().dtype()),
                    (DType::F16, DType::F16)
                );
                check_grads(&grg, &grc, &[(&ag, &ac), (&bg, &bc)], 3e-2, "mm_as");
            }
            let xc2 = quant_f16(&Tensor::randn([3, 8, 7, 9], 0.0, 1.0, &mut rng)).requires_grad_();
            let xg2 = leaf(&xc2, d, DType::F16);
            for dims in [vec![0usize], vec![0, 2, 3], vec![0, 1, 2, 3]] {
                let yg = xg2.reduce_sum_as(dims.clone(), false, DType::F32).unwrap();
                assert_eq!(yg.dtype(), DType::F32);
                assert_close(&yg, &xc2.reduce_sum_as(dims, false, DType::F32).unwrap(), 2e-3, 1e-3, "red_as");
            }
        }
        for (val, gv, alpha, want, at, rt) in [
            (0.5f32, 100_000.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32),
            (0.25, 100_000.0, 0.125, 6_250.0, 1e-1, 1e-3),
            (1.0, 1e-8, 1024.0, 2.048e-5, 2e-7, 1e-2),
        ] {
            let (x, y, g) = (
                full_on([2, 3], val, DType::F16, dev_s).requires_grad_(),
                full_on([3, 2], val, DType::F16, dev_s).requires_grad_(),
                full_on([2, 2], gv, DType::F32, dev_s),
            );
            let gr = x.matmul_scaled_as(&y, alpha, DType::F32).unwrap().backward_with(&g).unwrap();
            assert_close(gr.get(&x).unwrap(), &Tensor::full([2, 3], want), at, rt, "alpha gx");
            assert_close(gr.get(&y).unwrap(), &Tensor::full([3, 2], want), at, rt, "alpha gy");
        }
        for &(sh, dim) in
            &[(&[1usize, 16384][..], 1usize), (&[1, 16387], 1), (&[16384, 32], 0), (&[16387, 33], 0)]
        {
            let xc = quant_f16(&Tensor::randn(sh, 0.0, 0.25, &mut rng));
            let xg = to_dev(&xc, dev, DType::F16);
            let (yg, ops) = trace_ops(&ctx, || xg.reduce_sum_as([dim], false, DType::F32).unwrap());
            assert_eq!((yg.dtype(), ops.len()), (DType::F32, 2));
            assert_close(&yg, &xc.reduce_sum_as([dim], false, DType::F32).unwrap(), 2e-2, 2e-3, "split red");
        }
        assert_registered(&ctx, "amp+mm+red");
    }

    // 3. !shader_f16: forecast midpoint ties, reduce_as, matmul_scaled_as, matmul_as.
    let Some((dnf, cnf)) = private_no_f16_dev() else { return };
    let be = folo_core::backend::backend(dnf).unwrap();
    assert!(!cnf.caps().shader_f16 && !be.computes_f16());
    {
        let _ng = no_grad();
        const N: usize = 0x7bff;
        for sign in [0u16, 0x8000] {
            let x =
                Tensor::from_vec((0..=N).map(|i| half::f16::from_bits(sign | i as u16)).collect(), [N + 1])
                    .unwrap()
                    .to_device(dnf)
                    .unwrap();
            let (l, r) = (x.narrow(0, 0, N).unwrap(), x.narrow(0, 1, N).unwrap());
            let (act, ops) = trace_ops(&cnf, || folo_gpu::try_forecast_midpoint(&l, &r).unwrap().unwrap());
            assert_eq!(ops.len(), 1);
            for (i, got) in f16_bits(&act).into_iter().enumerate() {
                assert_eq!(got, sign | (i + (i & 1)) as u16);
            }
            assert_eq!(f16_bits(&folo_gpu::try_forecast_midpoint(&r, &r).unwrap().unwrap()), f16_bits(&r));
        }
    }
    let xc = quant_f16(&Tensor::randn([3, 5, 4], 0.0, 1.0, &mut rng));
    let (x32, x16, sref, mref) = (
        to_dev(&xc, dnf, DType::F32),
        to_dev(&xc, dnf, DType::F16),
        xc.sum(1, true).unwrap(),
        xc.max(1, true).unwrap(),
    );
    for (src, op, odt, w, tol) in [
        (&x16, ReduceOp::Sum, DType::F32, &sref, 1e-4f32),
        (&x32, ReduceOp::Sum, DType::F16, &sref, 1e-2),
        (&x16, ReduceOp::Max, DType::F16, &mref, 1e-3),
    ] {
        let s = src.with_view(|v| be.reduce_as(op, v, 1, odt)).unwrap();
        assert_eq!(s.dtype(), odt);
        close(&from_storage_t(s, &[3, 1, 4]), w, tol, "red_as !f16");
    }
    assert_eq!(
        x16.with_view(|v| be.reduce_as(ReduceOp::ArgMax, v, 1, DType::I64)).unwrap().dtype(),
        DType::I64
    );
    assert!(matches!(
        x16.with_view(|v| be.reduce_as(ReduceOp::ArgMax, v, 1, DType::F32)),
        Err(CoreError::DTypeMismatch { .. })
    ));

    let (ac, bc, gc) = (
        quant_f16(&Tensor::randn([2, 3, 4], 0.0, 1.0, &mut rng)).requires_grad_(),
        quant_f16(&Tensor::randn([2, 4, 5], 0.0, 1.0, &mut rng)).requires_grad_(),
        quant_f16(&Tensor::randn([2, 3, 5], 0.0, 1.0, &mut rng)),
    );
    let yc = ac.matmul_scaled_as(&bc, 0.25, DType::F32).unwrap();
    let grc = yc.backward_with(&gc).unwrap();
    let (ag, bg, gg) = (leaf(&ac, dnf, DType::F16), leaf(&bc, dnf, DType::F16), to_dev(&gc, dnf, DType::F32));
    let yg = ag.matmul_scaled_as(&bg, 0.25, DType::F32).unwrap();
    close(&yg, &yc, 1e-4, "mm !f16");
    let grg = yg.backward_with(&gg).unwrap();
    assert_eq!((grg.get(&ag).unwrap().dtype(), grg.get(&bg).unwrap().dtype()), (DType::F16, DType::F16));
    check_grads(&grg, &grc, &[(&ag, &ac), (&bg, &bc)], 1e-2, "mm !f16");
    for (a, b) in [(ag, bg), (to_dev(&ac.detach(), dnf, DType::F32), to_dev(&bc.detach(), dnf, DType::F32))] {
        let m = a.with_view(|va| b.with_view(|vb| be.matmul_as(va, vb, 0.25, DType::F16))).unwrap();
        assert_eq!(m.dtype(), DType::F16);
        close(&from_storage_t(m, &[2, 3, 5]), &yc, 1e-2, "mm_as !f16");
    }
}
