//! GPU parity, Tensor-Core / portable / `!shader_f16` fallback, finite-difference gradient check,
//! `ForwardPlans` replay, `GradScaler(65536)` AMP overflow safety, NaN/causal-Inf/zero-dim regression,
//! and VRAM tests for:
//! - Fused `qkv_qk_norm_rope2d` (forward + backward),
//! - Fused online-softmax `FlashAttention` (forward + backward),
//! - `MultiHeadAttention` end-to-end integration.

mod edge_cases;
mod flash_attn;

use std::sync::RwLock;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, with_no_grad};
use folo_gpu::{GpuContext, GpuOptions};
use folo_nn::{Module, RoPE2d};

/// Shared read lock for ordinary tests; `poison_uninit(true)` test acquires a write lock so injected
/// poison-fill dispatches never race concurrent `trace_ops` / `ForwardPlans` assertions.
pub(crate) static TEST_LOCK: RwLock<()> = RwLock::new(());

pub(crate) fn private_dev(ord: usize) -> Option<(Device, GpuContext)> {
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

pub(crate) fn private_dev_opts(ord: usize, opts: GpuOptions) -> Option<(Device, GpuContext)> {
    let ctx = match GpuContext::with_options(&opts) {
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

pub(crate) fn f32s(t: &Tensor) -> Vec<f32> {
    let t32 = if t.dtype() == DType::F32 { t.clone() } else { t.to_dtype(DType::F32).unwrap() };
    t32.to_vec::<f32>().unwrap()
}

pub(crate) fn quant_f16(t: &Tensor) -> Tensor {
    t.to_dtype(DType::F16).unwrap().to_dtype(DType::F32).unwrap()
}

#[track_caller]
pub(crate) fn assert_close(got: &Tensor, want: &Tensor, atol: f32, rtol: f32, label: &str) {
    assert_eq!(got.dims(), want.dims(), "{label}: shape mismatch");
    let (g, w) = (f32s(got), f32s(want));
    let mut worst = (0usize, 0.0f32, 0.0f32, 0.0f32);
    for (i, (&a, &b)) in g.iter().zip(&w).enumerate() {
        let diff = (a - b).abs();
        if (!(a.is_finite() && b.is_finite()) || diff > atol + rtol * b.abs())
            && (!a.is_finite() || !b.is_finite() || diff > worst.3)
        {
            worst = (i, a, b, diff);
        }
    }
    if worst.3 > 0.0 || !g[worst.0].is_finite() || !w[worst.0].is_finite() {
        let (i, a, b, diff) = worst;
        if !(a.is_finite() && b.is_finite()) || diff > atol + rtol * b.abs() {
            panic!("{label}[{i}]: got {a}, want {b}, diff {diff} (atol={atol}, rtol={rtol})");
        }
    }
}

pub(crate) fn trace_ops<R>(ctx: &GpuContext, f: impl FnOnce() -> R) -> (R, Vec<folo_gpu::TracedOp>) {
    ctx.trace_begin();
    let r = f();
    let ops = ctx.trace_end();
    (r, ops)
}

fn unfused_qkv_ref(
    qkv: &Tensor,
    h: usize,
    qk_norm: bool,
    wq: Option<&Tensor>,
    wk: Option<&Tensor>,
    rope: Option<(&Tensor, &Tensor, &Tensor, &Tensor)>,
) -> (Tensor, Tensor, Tensor) {
    let (b, n, three_d) = qkv.dims3().unwrap();
    let d = three_d / 3;
    let hd = d / h;
    let mut q = qkv.narrow(2, 0, d).unwrap().reshape([b, n, h, hd]).unwrap().transpose(1, 2).unwrap();
    let mut k = qkv.narrow(2, d, d).unwrap().reshape([b, n, h, hd]).unwrap().transpose(1, 2).unwrap();
    let v = qkv.narrow(2, 2 * d, d).unwrap().reshape([b, n, h, hd]).unwrap().transpose(1, 2).unwrap();
    if qk_norm {
        q = q.rms_norm(wq, 1e-6).unwrap();
        k = k.rms_norm(wk, 1e-6).unwrap();
    }
    if let Some((ch, sh, cw, sw)) = rope {
        q = q.rope2d(ch, sh, cw, sw).unwrap();
        k = k.rope2d(ch, sh, cw, sw).unwrap();
    }
    (q, k, v)
}

pub(crate) fn unfused_attn_ref(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    causal: bool,
    past_len: usize,
    out_bnhd: bool,
) -> Tensor {
    let (_, _, nq, _) = q.dims4().unwrap();
    let (_, _, nkv, _) = k.dims4().unwrap();
    let mut scores = q.mul_scalar(scale).unwrap().matmul(&k.transpose(-2, -1).unwrap()).unwrap();
    if causal {
        let mut m = vec![0.0f32; nq * nkv];
        for qi in 0..nq {
            for kj in (past_len + qi + 1).min(nkv)..nkv {
                m[qi * nkv + kj] = f32::NEG_INFINITY;
            }
        }
        scores = scores.add(&Tensor::from_vec(m, [1, 1, nq, nkv]).unwrap()).unwrap();
    }
    let out = scores.softmax(-1).unwrap().matmul(v).unwrap();
    if out_bnhd { out.transpose(1, 2).unwrap().contiguous().unwrap() } else { out }
}

/// Finite-difference gradient check on GPU (`F32`, central differences `eps = 1e-3`, `f64` dot reduction to
/// avoid `F32` `sum_all` cancellation noise).
pub(crate) fn gpu_finite_diff_check(
    inputs: &[Tensor],
    eval_weighted: impl Fn(&[Tensor]) -> Tensor,
    tol: f32,
    label: &str,
) {
    let leaves: Vec<Tensor> = inputs.iter().map(|t| t.detach().requires_grad_()).collect();
    let loss = eval_weighted(&leaves).sum_all().unwrap();
    let grads = loss.backward().unwrap();
    let eps = 1e-3f32;
    let dev = inputs[0].device();
    for (idx, leaf) in leaves.iter().enumerate() {
        let analytic = grads.get(leaf).unwrap().to_vec::<f32>().unwrap();
        let base = leaf.detach().to_vec::<f32>().unwrap();
        let shape = leaf.dims().to_vec();
        let mut max_abs = 0.0f32;
        for j in 0..base.len() {
            let mut plus = base.clone();
            plus[j] += eps;
            let mut minus = base.clone();
            minus[j] -= eps;
            let mut xs_p = leaves.iter().map(Tensor::detach).collect::<Vec<_>>();
            let mut xs_m = xs_p.clone();
            xs_p[idx] = Tensor::from_vec(plus, shape.as_slice()).unwrap().to_device(dev).unwrap();
            xs_m[idx] = Tensor::from_vec(minus, shape.as_slice()).unwrap().to_device(dev).unwrap();
            let (lp, lm) = with_no_grad(|| {
                let sp: f64 = eval_weighted(&xs_p).to_vec::<f32>().unwrap().iter().map(|&v| v as f64).sum();
                let sm: f64 = eval_weighted(&xs_m).to_vec::<f32>().unwrap().iter().map(|&v| v as f64).sum();
                (sp, sm)
            });
            let num = ((lp - lm) / (2.0 * eps as f64)) as f32;
            let err = (analytic[j] - num).abs();
            max_abs = max_abs.max(err);
            assert!(
                err <= tol,
                "{label} input[{idx}][{j}]: analytic={}, numerical={num}, diff={err} > {tol}",
                analytic[j]
            );
        }
        assert!(max_abs <= tol, "{label} input[{idx}] max_abs={max_abs} > {tol}");
    }
}

#[test]
fn qkv_qk_norm_rope2d_gpu_parity_f32_f16_and_grad_check() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev(20) else { return };
    let has_f16 = ctx.caps().shader_f16;
    let mut rng = Rng::seed(2025);

    // 1. Forward + backward parity across N, hd (including Nano hd=48, Small hd=64, odd N=1/13/36, streaming hd=160).
    let cases = [
        (1usize, 2usize, 1usize, 1usize, 16usize), // N=1, hd=16
        (1, 2, 1, 13, 32),                         // N=13, hd=32
        (2, 4, 6, 6, 48),                          // N=36 (p5_attn), hd=48 (Nano)
        (1, 4, 8, 8, 64),                          // N=64, hd=64 (Small)
        (1, 2, 12, 12, 32),                        // N=144, hd=32
        (1, 2, 16, 16, 64),                        // N=256 (BottleneckAttnBlock)
        (1, 2, 2, 3, 128),                         // hd=128
        (1, 2, 2, 2, 160),                         // hd=160 (streaming T=256)
    ];

    for &(b, h, gh, gw, hd) in &cases {
        let n = gh * gw;
        let d = h * hd;
        let qkv_cpu = Tensor::randn([b, n, 3 * d], 0.0, 1.0, &mut rng);
        let wq_cpu = Tensor::randn([hd], 1.0, 0.25, &mut rng);
        let wk_cpu = Tensor::randn([hd], 1.0, 0.25, &mut rng);
        let rope_cpu = RoPE2d::new(hd, gh, gw).unwrap();
        let (aq_cpu, ak_cpu, av_cpu) = (
            Tensor::randn([b, h, n, hd], 0.0, 0.5, &mut rng),
            Tensor::randn([b, h, n, hd], 0.0, 0.5, &mut rng),
            Tensor::randn([b, h, n, hd], 0.0, 0.5, &mut rng),
        );
        let (aq_g, ak_g, av_g) =
            (aq_cpu.to_device(dev).unwrap(), ak_cpu.to_device(dev).unwrap(), av_cpu.to_device(dev).unwrap());

        for qk_norm in [false, true] {
            for use_rope in [false, true] {
                let need_fwd_bufs = match (use_rope, qk_norm) {
                    (false, false) => 6,
                    (false, true) => 7,
                    (true, false) => 10,
                    (true, true) => 11,
                };
                let qkv_r = qkv_cpu.detach().requires_grad_();
                let wq_r = wq_cpu.detach().requires_grad_();
                let wk_r = wk_cpu.detach().requires_grad_();
                let rope_ref =
                    use_rope.then_some((&rope_cpu.cos_h, &rope_cpu.sin_h, &rope_cpu.cos_w, &rope_cpu.sin_w));
                let (qr, kr, vr) = unfused_qkv_ref(
                    &qkv_r,
                    h,
                    qk_norm,
                    qk_norm.then_some(&wq_r),
                    qk_norm.then_some(&wk_r),
                    rope_ref,
                );
                let loss_r = qr
                    .mul(&aq_cpu)
                    .unwrap()
                    .add(&kr.mul(&ak_cpu).unwrap())
                    .unwrap()
                    .add(&vr.mul(&av_cpu).unwrap())
                    .unwrap()
                    .sum_all()
                    .unwrap();
                let gr = loss_r.backward().unwrap();

                // GPU F32
                let qkv_g = qkv_cpu.detach().to_device(dev).unwrap().requires_grad_();
                let wq_g = wq_cpu.detach().to_device(dev).unwrap().requires_grad_();
                let wk_g = wk_cpu.detach().to_device(dev).unwrap().requires_grad_();
                let ch_g = rope_cpu.cos_h.to_device(dev).unwrap();
                let sh_g = rope_cpu.sin_h.to_device(dev).unwrap();
                let cw_g = rope_cpu.cos_w.to_device(dev).unwrap();
                let sw_g = rope_cpu.sin_w.to_device(dev).unwrap();
                let r_arg = use_rope.then_some((&ch_g, &sh_g, &cw_g, &sw_g, gh, gw));

                let ((qg, kg, vg), fwd_ops) = trace_ops(&ctx, || {
                    qkv_g
                        .qkv_qk_norm_rope2d(
                            h,
                            qk_norm,
                            qk_norm.then_some(&wq_g),
                            qk_norm.then_some(&wk_g),
                            1e-6,
                            1e-6,
                            r_arg,
                        )
                        .unwrap()
                });
                let tag = format!("qkv F32 b={b} h={h} {gh}x{gw} hd={hd} norm={qk_norm} rope={use_rope}");
                if ctx.caps().max_storage_buffers >= need_fwd_bufs {
                    assert_eq!(
                        fwd_ops.len(),
                        1,
                        "{tag}: expected 1 fused dispatch, got {:?}",
                        fwd_ops.iter().map(|o| o.name).collect::<Vec<_>>()
                    );
                }
                assert_close(&qg, &qr, 1e-4, 1e-4, &format!("{tag} Q"));
                assert_close(&kg, &kr, 1e-4, 1e-4, &format!("{tag} K"));
                assert_close(&vg, &vr, 1e-5, 1e-5, &format!("{tag} V"));

                let loss_g = qg
                    .mul(&aq_g)
                    .unwrap()
                    .add(&kg.mul(&ak_g).unwrap())
                    .unwrap()
                    .add(&vg.mul(&av_g).unwrap())
                    .unwrap()
                    .sum_all()
                    .unwrap();
                let gg = loss_g.backward().unwrap();
                assert_close(
                    gg.get(&qkv_g).unwrap(),
                    gr.get(&qkv_r).unwrap(),
                    2e-4,
                    2e-4,
                    &format!("{tag} dQKV"),
                );
                if qk_norm {
                    assert_close(
                        gg.get(&wq_g).unwrap(),
                        gr.get(&wq_r).unwrap(),
                        5e-4,
                        5e-4,
                        &format!("{tag} dWQ"),
                    );
                    assert_close(
                        gg.get(&wk_g).unwrap(),
                        gr.get(&wk_r).unwrap(),
                        5e-4,
                        5e-4,
                        &format!("{tag} dWK"),
                    );
                }

                // GPU F16 (with F32 weights + F16 tables, AMP layout)
                if has_f16 && hd <= 128 {
                    let qkv_16 = qkv_cpu
                        .detach()
                        .to_device(dev)
                        .unwrap()
                        .to_dtype(DType::F16)
                        .unwrap()
                        .requires_grad_();
                    let wq_32 = wq_cpu.detach().to_device(dev).unwrap().requires_grad_();
                    let wk_32 = wk_cpu.detach().to_device(dev).unwrap().requires_grad_();
                    let ch_16 = ch_g.to_dtype(DType::F16).unwrap();
                    let sh_16 = sh_g.to_dtype(DType::F16).unwrap();
                    let cw_16 = cw_g.to_dtype(DType::F16).unwrap();
                    let sw_16 = sw_g.to_dtype(DType::F16).unwrap();
                    let r16 = use_rope.then_some((&ch_16, &sh_16, &cw_16, &sw_16, gh, gw));
                    let ((q16, k16, v16), ops16) = trace_ops(&ctx, || {
                        qkv_16
                            .qkv_qk_norm_rope2d(
                                h,
                                qk_norm,
                                qk_norm.then_some(&wq_32),
                                qk_norm.then_some(&wk_32),
                                1e-6,
                                1e-6,
                                r16,
                            )
                            .unwrap()
                    });
                    if ctx.caps().max_storage_buffers >= need_fwd_bufs {
                        assert_eq!(ops16.len(), 1, "{tag} F16: expected 1 fused dispatch");
                    }
                    assert_eq!(q16.dtype(), DType::F16);
                    assert_close(&q16, &qr, 1e-2, 1e-2, &format!("{tag} F16 Q"));
                    assert_close(&k16, &kr, 1e-2, 1e-2, &format!("{tag} F16 K"));
                    assert_close(&v16, &vr, 5e-3, 5e-3, &format!("{tag} F16 V"));
                    let loss16 = q16
                        .to_dtype(DType::F32)
                        .unwrap()
                        .mul(&aq_g)
                        .unwrap()
                        .add(&k16.to_dtype(DType::F32).unwrap().mul(&ak_g).unwrap())
                        .unwrap()
                        .add(&v16.to_dtype(DType::F32).unwrap().mul(&av_g).unwrap())
                        .unwrap()
                        .sum_all()
                        .unwrap();
                    let g16 = loss16.backward().unwrap();
                    assert_close(
                        g16.get(&qkv_16).unwrap(),
                        gr.get(&qkv_r).unwrap(),
                        2e-2,
                        2e-2,
                        &format!("{tag} F16 dQKV"),
                    );
                    if qk_norm {
                        assert_eq!(g16.get(&wq_32).unwrap().dtype(), DType::F32);
                        assert_close(
                            g16.get(&wq_32).unwrap(),
                            gr.get(&wq_r).unwrap(),
                            5e-2,
                            3e-2,
                            &format!("{tag} F16 dWQ"),
                        );
                        assert_close(
                            g16.get(&wk_32).unwrap(),
                            gr.get(&wk_r).unwrap(),
                            5e-2,
                            3e-2,
                            &format!("{tag} F16 dWK"),
                        );
                    }
                }
            }
        }
    }

    // 2. Finite-difference gradient check on GPU (F32 max_abs < 1e-3).
    let (b, h, gh, gw, hd) = (1usize, 2usize, 2usize, 3usize, 16usize);
    let qkv_fd = Tensor::randn([b, gh * gw, 3 * h * hd], 0.0, 0.8, &mut rng).to_device(dev).unwrap();
    let wq_fd = Tensor::randn([hd], 1.0, 0.2, &mut rng).to_device(dev).unwrap();
    let wk_fd = Tensor::randn([hd], 1.0, 0.2, &mut rng).to_device(dev).unwrap();
    let mut r_fd = RoPE2d::new(hd, gh, gw).unwrap();
    r_fd.to_device(dev).unwrap();
    let (aq, ak, av) = (
        Tensor::randn([b, h, gh * gw, hd], 0.0, 0.5, &mut rng).to_device(dev).unwrap(),
        Tensor::randn([b, h, gh * gw, hd], 0.0, 0.5, &mut rng).to_device(dev).unwrap(),
        Tensor::randn([b, h, gh * gw, hd], 0.0, 0.5, &mut rng).to_device(dev).unwrap(),
    );
    gpu_finite_diff_check(
        &[qkv_fd, wq_fd, wk_fd],
        |xs| {
            let (q, k, v) = xs[0]
                .qkv_qk_norm_rope2d(
                    h,
                    true,
                    Some(&xs[1]),
                    Some(&xs[2]),
                    1e-6,
                    1e-6,
                    Some((&r_fd.cos_h, &r_fd.sin_h, &r_fd.cos_w, &r_fd.sin_w, gh, gw)),
                )
                .unwrap();
            q.mul(&aq).unwrap().add(&k.mul(&ak).unwrap()).unwrap().add(&v.mul(&av).unwrap()).unwrap()
        },
        1e-3,
        "gpu qkv_qk_norm_rope2d grad_check",
    );

    // 3. Non-shader_f16 fallback check (both qkv_qk_norm_rope2d and fused_qkv_flash_attn fwd+bwd in F16).
    let nf16_opts = GpuOptions { enable_f16: false, tensor_cores: false, ..GpuOptions::from_env() };
    if let Some((dev_nf16, _ctx_nf16)) = private_dev_opts(21, nf16_opts) {
        let (gh, gw, h, hd) = (2usize, 3usize, 2usize, 16usize);
        let n = gh * gw;
        let scale = (hd as f32).powf(-0.5);
        let qkv_cpu = Tensor::randn([1, n, 3 * h * hd], 0.0, 1.0, &mut rng);
        let wq_cpu = Tensor::randn([hd], 1.0, 0.2, &mut rng);
        let wk_cpu = Tensor::randn([hd], 1.0, 0.2, &mut rng);
        let rope_cpu = RoPE2d::new(hd, gh, gw).unwrap();
        let w_loss = Tensor::randn([1, n, h * hd], 0.0, 0.5, &mut rng);

        let (qr, kr, vr) = unfused_qkv_ref(&quant_f16(&qkv_cpu), h, true, Some(&wq_cpu), Some(&wk_cpu), None);
        let qkv_g = qkv_cpu.to_device(dev_nf16).unwrap().to_dtype(DType::F16).unwrap();
        let wq_g = wq_cpu.to_device(dev_nf16).unwrap();
        let wk_g = wk_cpu.to_device(dev_nf16).unwrap();
        let (qg, kg, vg) =
            qkv_g.qkv_qk_norm_rope2d(h, true, Some(&wq_g), Some(&wk_g), 1e-6, 1e-6, None).unwrap();
        assert_eq!(qg.dtype(), DType::F16);
        assert_close(&qg, &qr, 1e-2, 1e-2, "qkv !shader_f16 Q");
        assert_close(&kg, &kr, 1e-2, 1e-2, "qkv !shader_f16 K");
        assert_close(&vg, &vr, 1e-2, 1e-2, "qkv !shader_f16 V");

        // fused_qkv_flash_attn (with RoPE2d + qk_norm) forward + backward in F16 without shader_f16.
        let qkv_r = quant_f16(&qkv_cpu).requires_grad_();
        let wq_r = wq_cpu.detach().requires_grad_();
        let wk_r = wk_cpu.detach().requires_grad_();
        let out_r = qkv_r
            .fused_qkv_flash_attn(
                h,
                true,
                Some(&wq_r),
                Some(&wk_r),
                1e-6,
                1e-6,
                Some((&rope_cpu.cos_h, &rope_cpu.sin_h, &rope_cpu.cos_w, &rope_cpu.sin_w, gh, gw)),
                scale,
                false,
                true,
            )
            .unwrap();
        let gr_r = out_r.mul(&w_loss).unwrap().sum_all().unwrap().backward().unwrap();

        let qkv_f =
            qkv_cpu.to_device(dev_nf16).unwrap().to_dtype(DType::F16).unwrap().detach().requires_grad_();
        let wq_f = wq_cpu.to_device(dev_nf16).unwrap().detach().requires_grad_();
        let wk_f = wk_cpu.to_device(dev_nf16).unwrap().detach().requires_grad_();
        let mut rope_f = RoPE2d::new(hd, gh, gw).unwrap();
        rope_f.to_device(dev_nf16).unwrap();
        let out_f = qkv_f
            .fused_qkv_flash_attn(
                h,
                true,
                Some(&wq_f),
                Some(&wk_f),
                1e-6,
                1e-6,
                Some((&rope_f.cos_h, &rope_f.sin_h, &rope_f.cos_w, &rope_f.sin_w, gh, gw)),
                scale,
                false,
                true,
            )
            .unwrap();
        assert_eq!(out_f.dtype(), DType::F16);
        assert_close(&out_f, &out_r, 1e-2, 1e-2, "fused_qkv_flash_attn !shader_f16 fwd");
        let g_up = w_loss.to_device(dev_nf16).unwrap().to_dtype(DType::F16).unwrap();
        let gr_f = out_f.backward_with(&g_up).unwrap();
        assert_eq!(gr_f.get(&qkv_f).unwrap().dtype(), DType::F16);
        assert_eq!(gr_f.get(&wq_f).unwrap().dtype(), DType::F32);
        assert_eq!(gr_f.get(&wk_f).unwrap().dtype(), DType::F32);
        assert_close(
            gr_f.get(&qkv_f).unwrap(),
            gr_r.get(&qkv_r).unwrap(),
            2e-2,
            2e-2,
            "fused_qkv_flash_attn !shader_f16 dQKV",
        );
        assert_close(
            gr_f.get(&wq_f).unwrap(),
            gr_r.get(&wq_r).unwrap(),
            3e-2,
            3e-2,
            "fused_qkv_flash_attn !shader_f16 dWQ",
        );
        assert_close(
            gr_f.get(&wk_f).unwrap(),
            gr_r.get(&wk_r).unwrap(),
            3e-2,
            3e-2,
            "fused_qkv_flash_attn !shader_f16 dWK",
        );
    }

    assert!(
        ctx.kernels_without_registry().is_empty(),
        "unregistered kernels: {:?}",
        ctx.kernels_without_registry()
    );
}
