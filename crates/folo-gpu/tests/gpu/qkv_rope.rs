//! GPU parity, finite-difference gradient check, and `!shader_f16` fallback tests for
//! fused `qkv_qk_norm_rope2d` and `fused_qkv_flash_attn`.

use folo_core::rng::Rng;
use folo_core::{DType, Tensor};
use folo_nn::{Module, RoPE2d};

use super::{
    TEST_LOCK, assert_close, assert_registered, gpu_finite_diff_check, leaf, private_dev, private_no_f16_dev,
    quant_f16, to_dev, trace_ops,
};

fn unfused_qkv_ref(
    qkv: &Tensor,
    h: usize,
    qk_norm: bool,
    wq: Option<&Tensor>,
    wk: Option<&Tensor>,
    rope: Option<(&Tensor, &Tensor, &Tensor, &Tensor)>,
) -> (Tensor, Tensor, Tensor) {
    let (b, n, three_d) = qkv.dims3().unwrap();
    let (d, hd) = (three_d / 3, three_d / 3 / h);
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

#[test]
fn qkv_qk_norm_rope2d_gpu_parity_f32_f16_and_grad_check() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev() else { return };
    let has_f16 = ctx.caps().shader_f16;
    let mut rng = Rng::seed(2025);

    let cases = [
        (1, 2, 1, 1, 16),
        (1, 2, 1, 13, 32),
        (2, 4, 6, 6, 48),
        (1, 4, 8, 8, 64),
        (1, 2, 12, 12, 32),
        (1, 2, 16, 16, 64),
        (1, 2, 2, 3, 128),
        (1, 2, 2, 2, 160),
    ];
    for &(b, h, gh, gw, hd) in &cases {
        let (n, d) = (gh * gw, h * hd);
        let qkv_cpu = Tensor::randn([b, n, 3 * d], 0.0, 1.0, &mut rng);
        let (wq_cpu, wk_cpu) =
            (Tensor::randn([hd], 1.0, 0.25, &mut rng), Tensor::randn([hd], 1.0, 0.25, &mut rng));
        let rope_cpu = RoPE2d::new(hd, gh, gw).unwrap();
        let (aq_c, ak_c, av_c) = (
            Tensor::randn([b, h, n, hd], 0.0, 0.5, &mut rng),
            Tensor::randn([b, h, n, hd], 0.0, 0.5, &mut rng),
            Tensor::randn([b, h, n, hd], 0.0, 0.5, &mut rng),
        );
        let (aq_g, ak_g, av_g) =
            (to_dev(&aq_c, dev, DType::F32), to_dev(&ak_c, dev, DType::F32), to_dev(&av_c, dev, DType::F32));
        let (ch_g, sh_g, cw_g, sw_g) = (
            to_dev(&rope_cpu.cos_h, dev, DType::F32),
            to_dev(&rope_cpu.sin_h, dev, DType::F32),
            to_dev(&rope_cpu.cos_w, dev, DType::F32),
            to_dev(&rope_cpu.sin_w, dev, DType::F32),
        );

        for qk_norm in [false, true] {
            for use_rope in [false, true] {
                let need_bufs = 6 + usize::from(qk_norm) + if use_rope { 4 } else { 0 };
                let (qkv_r, wq_r, wk_r) = (
                    qkv_cpu.detach().requires_grad_(),
                    wq_cpu.detach().requires_grad_(),
                    wk_cpu.detach().requires_grad_(),
                );
                let (qr, kr, vr) = unfused_qkv_ref(
                    &qkv_r,
                    h,
                    qk_norm,
                    qk_norm.then_some(&wq_r),
                    qk_norm.then_some(&wk_r),
                    use_rope.then_some((&rope_cpu.cos_h, &rope_cpu.sin_h, &rope_cpu.cos_w, &rope_cpu.sin_w)),
                );
                let gr = qr
                    .mul(&aq_c)
                    .unwrap()
                    .add(&kr.mul(&ak_c).unwrap())
                    .unwrap()
                    .add(&vr.mul(&av_c).unwrap())
                    .unwrap()
                    .sum_all()
                    .unwrap()
                    .backward()
                    .unwrap();

                let dts: &[DType] =
                    if has_f16 && hd <= 128 { &[DType::F32, DType::F16] } else { &[DType::F32] };
                for &dt in dts {
                    let (qkv_g, wq_g, wk_g) = (
                        leaf(&qkv_cpu, dev, dt),
                        leaf(&wq_cpu, dev, DType::F32),
                        leaf(&wk_cpu, dev, DType::F32),
                    );
                    let (ch, sh, cw, sw) = (
                        to_dev(&ch_g, dev, dt),
                        to_dev(&sh_g, dev, dt),
                        to_dev(&cw_g, dev, dt),
                        to_dev(&sw_g, dev, dt),
                    );
                    let ((qg, kg, vg), ops) = trace_ops(&ctx, || {
                        qkv_g
                            .qkv_qk_norm_rope2d(
                                h,
                                qk_norm,
                                qk_norm.then_some(&wq_g),
                                qk_norm.then_some(&wk_g),
                                1e-6,
                                1e-6,
                                use_rope.then_some((&ch, &sh, &cw, &sw, gh, gw)),
                            )
                            .unwrap()
                    });
                    let tag =
                        format!("qkv {dt:?} b={b} h={h} {gh}x{gw} hd={hd} norm={qk_norm} rope={use_rope}");
                    if ctx.caps().max_storage_buffers >= need_bufs as u32 {
                        assert_eq!(ops.len(), 1, "{tag}: expected 1 fused dispatch");
                    }
                    assert_eq!(qg.dtype(), dt);
                    let (t_qk, t_v, t_dq, t_dw_a, t_dw_r) = if dt == DType::F16 {
                        (1e-2, 5e-3, 2e-2, 5e-2, 3e-2)
                    } else {
                        (1e-4, 1e-5, 2e-4, 5e-4, 5e-4)
                    };
                    assert_close(&qg, &qr, t_qk, t_qk, &format!("{tag} Q"));
                    assert_close(&kg, &kr, t_qk, t_qk, &format!("{tag} K"));
                    assert_close(&vg, &vr, t_v, t_v, &format!("{tag} V"));
                    let gg = qg
                        .to_dtype(DType::F32)
                        .unwrap()
                        .mul(&aq_g)
                        .unwrap()
                        .add(&kg.to_dtype(DType::F32).unwrap().mul(&ak_g).unwrap())
                        .unwrap()
                        .add(&vg.to_dtype(DType::F32).unwrap().mul(&av_g).unwrap())
                        .unwrap()
                        .sum_all()
                        .unwrap()
                        .backward()
                        .unwrap();
                    assert_close(
                        gg.get(&qkv_g).unwrap(),
                        gr.get(&qkv_r).unwrap(),
                        t_dq,
                        t_dq,
                        &format!("{tag} dQKV"),
                    );
                    if qk_norm {
                        assert_eq!(gg.get(&wq_g).unwrap().dtype(), DType::F32);
                        assert_close(
                            gg.get(&wq_g).unwrap(),
                            gr.get(&wq_r).unwrap(),
                            t_dw_a,
                            t_dw_r,
                            &format!("{tag} dWQ"),
                        );
                        assert_close(
                            gg.get(&wk_g).unwrap(),
                            gr.get(&wk_r).unwrap(),
                            t_dw_a,
                            t_dw_r,
                            &format!("{tag} dWK"),
                        );
                    }
                }
            }
        }
    }

    // 2. Finite-difference gradient check on GPU (F32 < 1e-3).
    let (b, h, gh, gw, hd) = (1usize, 2usize, 2usize, 3usize, 16usize);
    let qkv_fd = Tensor::randn([b, gh * gw, 3 * h * hd], 0.0, 0.8, &mut rng).to_device(dev).unwrap();
    let (wq_fd, wk_fd) = (
        Tensor::randn([hd], 1.0, 0.2, &mut rng).to_device(dev).unwrap(),
        Tensor::randn([hd], 1.0, 0.2, &mut rng).to_device(dev).unwrap(),
    );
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
        "qkv_qk_norm_rope2d grad_check",
    );

    // 3. `!shader_f16` fallback check (qkv_qk_norm_rope2d and fused_qkv_flash_attn fwd+bwd in F16).
    if let Some((dev_nf16, _)) = private_no_f16_dev() {
        let (gh, gw, h, hd) = (2usize, 3usize, 2usize, 16usize);
        let (n, scale) = (gh * gw, (hd as f32).powf(-0.5));
        let qkv_cpu = Tensor::randn([1, n, 3 * h * hd], 0.0, 1.0, &mut rng);
        let (wq_cpu, wk_cpu) =
            (Tensor::randn([hd], 1.0, 0.2, &mut rng), Tensor::randn([hd], 1.0, 0.2, &mut rng));
        let rope_cpu = RoPE2d::new(hd, gh, gw).unwrap();
        let w_loss = Tensor::randn([1, n, h * hd], 0.0, 0.5, &mut rng);

        let (qr, kr, vr) = unfused_qkv_ref(&quant_f16(&qkv_cpu), h, true, Some(&wq_cpu), Some(&wk_cpu), None);
        let (qg, kg, vg) = to_dev(&qkv_cpu, dev_nf16, DType::F16)
            .qkv_qk_norm_rope2d(
                h,
                true,
                Some(&to_dev(&wq_cpu, dev_nf16, DType::F32)),
                Some(&to_dev(&wk_cpu, dev_nf16, DType::F32)),
                1e-6,
                1e-6,
                None,
            )
            .unwrap();
        assert_eq!(qg.dtype(), DType::F16);
        assert_close(&qg, &qr, 1e-2, 1e-2, "qkv !f16 Q");
        assert_close(&kg, &kr, 1e-2, 1e-2, "qkv !f16 K");
        assert_close(&vg, &vr, 1e-2, 1e-2, "qkv !f16 V");

        let (qkv_r, wq_r, wk_r) = (
            quant_f16(&qkv_cpu).requires_grad_(),
            wq_cpu.detach().requires_grad_(),
            wk_cpu.detach().requires_grad_(),
        );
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

        let (qkv_f, wq_f, wk_f) = (
            leaf(&qkv_cpu, dev_nf16, DType::F16),
            leaf(&wq_cpu, dev_nf16, DType::F32),
            leaf(&wk_cpu, dev_nf16, DType::F32),
        );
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
        assert_close(&out_f, &out_r, 1e-2, 1e-2, "fused_qkv_flash_attn !f16 fwd");
        let gr_f = out_f.backward_with(&to_dev(&w_loss, dev_nf16, DType::F16)).unwrap();
        assert_eq!(
            (
                gr_f.get(&qkv_f).unwrap().dtype(),
                gr_f.get(&wq_f).unwrap().dtype(),
                gr_f.get(&wk_f).unwrap().dtype()
            ),
            (DType::F16, DType::F32, DType::F32)
        );
        assert_close(
            gr_f.get(&qkv_f).unwrap(),
            gr_r.get(&qkv_r).unwrap(),
            2e-2,
            2e-2,
            "fused_qkv_flash_attn !f16 dQKV",
        );
        assert_close(
            gr_f.get(&wq_f).unwrap(),
            gr_r.get(&wq_r).unwrap(),
            3e-2,
            3e-2,
            "fused_qkv_flash_attn !f16 dWQ",
        );
        assert_close(
            gr_f.get(&wk_f).unwrap(),
            gr_r.get(&wk_r).unwrap(),
            3e-2,
            3e-2,
            "fused_qkv_flash_attn !f16 dWK",
        );
    }
    assert_registered(&ctx, "qkv_rope");
}
