//! GPU parity, finite-difference gradient check, and `!shader_f16` fallback tests for
//! fused `qkv_qk_norm_rope2d` and `fused_qkv_flash_attn`.

use folo_core::rng::Rng;
use folo_core::{DType, Tensor};
use folo_nn::{Module, RoPE2d};

use super::{
    TEST_LOCK, assert_registered, check_grad, close, dev_randn, float_dtypes, gpu_finite_diff_check, leaf,
    private_dev, private_no_f16_dev, quant_f16, to_dev, trace_ops,
};

type RopeArg<'a> = (&'a Tensor, &'a Tensor, &'a Tensor, &'a Tensor, usize, usize);
fn qkv_call(
    qkv: &Tensor,
    h: usize,
    norm: bool,
    wq: Option<&Tensor>,
    wk: Option<&Tensor>,
    rope: Option<RopeArg<'_>>,
) -> (Tensor, Tensor, Tensor) {
    qkv.qkv_qk_norm_rope2d(h, norm, wq, wk, 1e-6, 1e-6, rope).unwrap()
}
fn qkv_attn(
    qkv: &Tensor,
    h: usize,
    wq: &Tensor,
    wk: &Tensor,
    r: &RoPE2d,
    (gh, gw, sc): (usize, usize, f32),
) -> Tensor {
    let rp = Some((&r.cos_h, &r.sin_h, &r.cos_w, &r.sin_w, gh, gw));
    qkv.fused_qkv_flash_attn(h, true, Some(wq), Some(wk), 1e-6, 1e-6, rp, sc, false, true).unwrap()
}
fn wsum3(q: &Tensor, k: &Tensor, v: &Tensor, [aq, ak, av]: &[Tensor; 3]) -> Tensor {
    let q3 = q.to_dtype(DType::F32).unwrap();
    let k3 = k.to_dtype(DType::F32).unwrap();
    let v3 = v.to_dtype(DType::F32).unwrap();
    q3.mul(aq).unwrap().add(&k3.mul(ak).unwrap()).unwrap().add(&v3.mul(av).unwrap()).unwrap()
}

fn unfused_qkv_ref(
    qkv: &Tensor,
    h: usize,
    qk_norm: bool,
    wq: Option<&Tensor>,
    wk: Option<&Tensor>,
    rope: Option<(&Tensor, &Tensor, &Tensor, &Tensor)>,
) -> (Tensor, Tensor, Tensor) {
    let (b, n, td) = qkv.dims3().unwrap();
    let d = td / 3;
    let sl = |o| qkv.narrow(2, o, d).unwrap().reshape([b, n, h, d / h]).unwrap().transpose(1, 2).unwrap();
    let (mut q, mut k, v) = (sl(0), sl(d), sl(2 * d));
    if qk_norm {
        (q, k) = (q.rms_norm(wq, 1e-6).unwrap(), k.rms_norm(wk, 1e-6).unwrap());
    }
    if let Some((ch, sh, cw, sw)) = rope {
        (q, k) = (q.rope2d(ch, sh, cw, sw).unwrap(), k.rope2d(ch, sh, cw, sw).unwrap());
    }
    (q, k, v)
}

#[test]
fn qkv_qk_norm_rope2d_gpu_parity_f32_f16_and_grad_check() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev() else { return };
    let (has_f16, mut rng) = (ctx.caps().shader_f16, Rng::seed(2025));
    let shapes = [
        (1, 2, 1, 1, 16),
        (1, 2, 1, 13, 32),
        (2, 4, 6, 6, 48),
        (1, 4, 8, 8, 64),
        (1, 2, 12, 12, 32),
        (1, 2, 16, 16, 64),
        (1, 2, 2, 3, 128),
        (1, 2, 2, 2, 160),
    ];
    for &(b, h, gh, gw, hd) in &shapes {
        let (n, d) = (gh * gw, h * hd);
        let qkv_cpu = Tensor::randn([b, n, 3 * d], 0.0, 1.0, &mut rng);
        let [wq_c, wk_c] = std::array::from_fn(|_| Tensor::randn([hd], 1.0, 0.25, &mut rng));
        let rope_c = RoPE2d::new(hd, gh, gw).unwrap();
        let a_c = std::array::from_fn(|_| Tensor::randn([b, h, n, hd], 0.0, 0.5, &mut rng));
        let a_g = a_c.each_ref().map(|t| to_dev(t, dev, DType::F32));
        let r_g =
            [&rope_c.cos_h, &rope_c.sin_h, &rope_c.cos_w, &rope_c.sin_w].map(|t| to_dev(t, dev, DType::F32));
        for qk_norm in [false, true] {
            for use_rope in [false, true] {
                let need = 6 + usize::from(qk_norm) + if use_rope { 4 } else { 0 };
                let [qkv_r, wq_r, wk_r] = [&qkv_cpu, &wq_c, &wk_c].map(|t| t.detach().requires_grad_());
                let rp_c = use_rope.then_some((&rope_c.cos_h, &rope_c.sin_h, &rope_c.cos_w, &rope_c.sin_w));
                let (qr, kr, vr) = unfused_qkv_ref(
                    &qkv_r,
                    h,
                    qk_norm,
                    qk_norm.then_some(&wq_r),
                    qk_norm.then_some(&wk_r),
                    rp_c,
                );
                let gr = wsum3(&qr, &kr, &vr, &a_c).sum_all().unwrap().backward().unwrap();
                for &dt in float_dtypes(has_f16 && hd <= 128) {
                    let (qkv_g, wq_g, wk_g) =
                        (leaf(&qkv_cpu, dev, dt), leaf(&wq_c, dev, DType::F32), leaf(&wk_c, dev, DType::F32));
                    let [ch, sh, cw, sw] = r_g.each_ref().map(|t| to_dev(t, dev, dt));
                    let rp = use_rope.then_some((&ch, &sh, &cw, &sw, gh, gw));
                    let ((qg, kg, vg), ops) = trace_ops(&ctx, || {
                        qkv_call(&qkv_g, h, qk_norm, qk_norm.then_some(&wq_g), qk_norm.then_some(&wk_g), rp)
                    });
                    let tag =
                        format!("qkv {dt:?} b={b} h={h} {gh}x{gw} hd={hd} norm={qk_norm} rope={use_rope}");
                    assert!(ctx.caps().max_storage_buffers < need as u32 || ops.len() == 1, "{tag}");
                    assert_eq!(qg.dtype(), dt);
                    let (t_qk, t_v, t_dq, t_dwa, t_dwr) = if dt == DType::F16 {
                        (1e-2, 5e-3, 2e-2, 5e-2, 3e-2)
                    } else {
                        (1e-4, 1e-5, 2e-4, 5e-4, 5e-4)
                    };
                    close(&qg, &qr, t_qk, &format!("{tag} Q"));
                    close(&kg, &kr, t_qk, &format!("{tag} K"));
                    close(&vg, &vr, t_v, &format!("{tag} V"));
                    let gg = wsum3(&qg, &kg, &vg, &a_g).sum_all().unwrap().backward().unwrap();
                    check_grad(&gg, &gr, &qkv_g, &qkv_r, t_dq, t_dq, &format!("{tag} dQKV"));
                    if qk_norm {
                        assert_eq!(gg.get(&wq_g).unwrap().dtype(), DType::F32);
                        check_grad(&gg, &gr, &wq_g, &wq_r, t_dwa, t_dwr, &format!("{tag} dWQ"));
                        check_grad(&gg, &gr, &wk_g, &wk_r, t_dwa, t_dwr, &format!("{tag} dWK"));
                    }
                }
            }
        }
    }

    // 2. Finite-difference gradient check on GPU (F32 < 1e-3).
    let (b, h, gh, gw, hd) = (1usize, 2usize, 2usize, 3usize, 16usize);
    let qkv_fd = dev_randn([b, gh * gw, 3 * h * hd], 0.8, dev, DType::F32, &mut rng);
    let [wq_fd, wk_fd] =
        std::array::from_fn(|_| to_dev(&Tensor::randn([hd], 1.0, 0.2, &mut rng), dev, DType::F32));
    let mut r_fd = RoPE2d::new(hd, gh, gw).unwrap();
    r_fd.to_device(dev).unwrap();
    let a_fd = std::array::from_fn(|_| dev_randn([b, h, gh * gw, hd], 0.5, dev, DType::F32, &mut rng));
    gpu_finite_diff_check(
        &[qkv_fd, wq_fd, wk_fd],
        |xs| {
            let rp = Some((&r_fd.cos_h, &r_fd.sin_h, &r_fd.cos_w, &r_fd.sin_w, gh, gw));
            let (q, k, v) = qkv_call(&xs[0], h, true, Some(&xs[1]), Some(&xs[2]), rp);
            wsum3(&q, &k, &v, &a_fd)
        },
        1e-3,
        "qkv_qk_norm_rope2d grad_check",
    );

    // 3. `!shader_f16` fallback check.
    if let Some((dev_nf, _ctx_nf)) = private_no_f16_dev() {
        let (gh, gw, h, hd) = (2usize, 3usize, 2usize, 16usize);
        let (n, sc) = (gh * gw, (hd as f32).powf(-0.5));
        let qkv_c = Tensor::randn([1, n, 3 * h * hd], 0.0, 1.0, &mut rng);
        let [wq_c, wk_c] = std::array::from_fn(|_| Tensor::randn([hd], 1.0, 0.2, &mut rng));
        let (rope_c, wl) =
            (RoPE2d::new(hd, gh, gw).unwrap(), Tensor::randn([1, n, h * hd], 0.0, 0.5, &mut rng));
        let (qr, kr, vr) = unfused_qkv_ref(&quant_f16(&qkv_c), h, true, Some(&wq_c), Some(&wk_c), None);
        let (qg, kg, vg) = qkv_call(
            &to_dev(&qkv_c, dev_nf, DType::F16),
            h,
            true,
            Some(&to_dev(&wq_c, dev_nf, DType::F32)),
            Some(&to_dev(&wk_c, dev_nf, DType::F32)),
            None,
        );
        assert_eq!(qg.dtype(), DType::F16);
        for (nm, g, r) in [("Q", &qg, &qr), ("K", &kg, &kr), ("V", &vg, &vr)] {
            close(g, r, 1e-2, &format!("qkv !f16 {nm}"));
        }
        let (qkv_r, wq_r, wk_r) = (
            quant_f16(&qkv_c).requires_grad_(),
            wq_c.detach().requires_grad_(),
            wk_c.detach().requires_grad_(),
        );
        let out_r = qkv_attn(&qkv_r, h, &wq_r, &wk_r, &rope_c, (gh, gw, sc));
        let gr_r = out_r.mul(&wl).unwrap().sum_all().unwrap().backward().unwrap();
        let (qkv_f, wq_f, wk_f) = (
            leaf(&qkv_c, dev_nf, DType::F16),
            leaf(&wq_c, dev_nf, DType::F32),
            leaf(&wk_c, dev_nf, DType::F32),
        );
        let mut rope_f = RoPE2d::new(hd, gh, gw).unwrap();
        rope_f.to_device(dev_nf).unwrap();
        let out_f = qkv_attn(&qkv_f, h, &wq_f, &wk_f, &rope_f, (gh, gw, sc));
        assert_eq!(out_f.dtype(), DType::F16);
        close(&out_f, &out_r, 1e-2, "fused_qkv_flash_attn !f16 fwd");
        let gr_f = out_f.backward_with(&to_dev(&wl, dev_nf, DType::F16)).unwrap();
        assert_eq!(
            (
                gr_f.get(&qkv_f).unwrap().dtype(),
                gr_f.get(&wq_f).unwrap().dtype(),
                gr_f.get(&wk_f).unwrap().dtype()
            ),
            (DType::F16, DType::F32, DType::F32)
        );
        check_grad(&gr_f, &gr_r, &qkv_f, &qkv_r, 2e-2, 2e-2, "fused_qkv_flash_attn !f16 dQKV");
        check_grad(&gr_f, &gr_r, &wq_f, &wq_r, 3e-2, 3e-2, "fused_qkv_flash_attn !f16 dWQ");
        check_grad(&gr_f, &gr_r, &wk_f, &wk_r, 3e-2, 3e-2, "fused_qkv_flash_attn !f16 dWK");
    }
    assert_registered(&ctx, "qkv_rope");
}
