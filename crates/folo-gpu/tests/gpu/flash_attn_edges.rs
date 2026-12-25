//! Edge-case regression tests for FlashAttention & fused QKV:
//! NaN propagation, causal-masked `Inf` zero-leakage in backward, zero-dim `poison_uninit(true)` fills,
//! backend dtype/shape validation, and `fwd_coop` large-equal-logit `no_fma`, ragged/causal+past, `-Inf`,
//! and peaked-softmax accuracy checks.

use folo_core::backend::{Backend, FlashAttnParams, QkvNormRopeParams};
use folo_core::rng::Rng;
use folo_core::{DType, Error as CoreError, Shape, Storage, Tensor};

use super::{
    PoisonGuard, TEST_LOCK, TcDevs, assert_close, assert_nan_pattern_matches, f32s, leaf, private_dev,
    to_dev, trace_ops, zeros_on,
};

#[allow(clippy::too_many_arguments)]
fn call_flash_bwd(
    be: &dyn Backend,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    o: &Tensor,
    go: &Tensor,
    lse: &Tensor,
    fp: &FlashAttnParams,
    need: [bool; 3],
) -> folo_core::Result<[Option<Storage>; 3]> {
    q.with_view(|qv| {
        k.with_view(|kv| {
            v.with_view(|vv| {
                o.with_view(|ov| {
                    go.with_view(|gv| {
                        lse.with_view(|lv| be.flash_attn_backward(qv, kv, vv, ov, gv, lv, fp, need))
                    })
                })
            })
        })
    })
}

#[test]
fn flash_attn_nan_propagation_f32_f16_tc_and_nontc() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some(tc) = TcDevs::new() else { return };
    let mut rng = Rng::seed(6060);

    for &(n, hd) in &[(20usize, 32usize), (8, 10)] {
        let (b, h, scale) = (1usize, 2usize, (hd as f32).powf(-0.5));
        let q_base = Tensor::randn([b, h, n, hd], 0.0, 0.7, &mut rng).to_vec::<f32>().unwrap();
        let k_base = Tensor::randn([b, h, n, hd], 0.0, 0.7, &mut rng).to_vec::<f32>().unwrap();
        let v_cpu = Tensor::randn([b, h, n, hd], 0.0, 0.7, &mut rng);
        let go_cpu = Tensor::randn([b, h, n, hd], 0.0, 0.5, &mut rng);

        for causal in [false, true] {
            for inject_k0 in [false, true] {
                let (mut q_v, mut k_v, row_bad) = (q_base.clone(), k_base.clone(), 3usize);
                if inject_k0 {
                    k_v[0] = f32::NAN;
                } else {
                    q_v[row_bad * hd] = f32::NAN;
                }
                let (q_c, k_c, vc) = (
                    Tensor::from_vec(q_v, [b, h, n, hd]).unwrap().requires_grad_(),
                    Tensor::from_vec(k_v, [b, h, n, hd]).unwrap().requires_grad_(),
                    v_cpu.detach().requires_grad_(),
                );
                let o_ref = Tensor::flash_attn(&q_c, &k_c, &vc, scale, causal).unwrap();
                let gr_ref = o_ref.backward_with(&go_cpu).unwrap();
                let o_ref_v = f32s(&o_ref);
                if inject_k0 {
                    assert!(o_ref_v[..n * hd].iter().all(|x| x.is_nan()));
                } else {
                    assert!(o_ref_v[row_bad * hd..(row_bad + 1) * hd].iter().all(|x| x.is_nan()));
                }

                for (name, dev, dt, is_tc, tol) in tc.parity_targets(5e-4, 3e-2) {
                    if is_tc && !hd.is_multiple_of(16) {
                        continue;
                    }
                    let tag = format!("NaN({name} hd={hd} causal={causal} k0={inject_k0})");
                    let (qg, kg, vg, gog) = (
                        leaf(&q_c, dev, dt),
                        leaf(&k_c, dev, dt),
                        leaf(&v_cpu, dev, dt),
                        to_dev(&go_cpu, dev, dt),
                    );

                    let be = folo_core::backend::backend(dev).unwrap();
                    let fp = FlashAttnParams { scale, causal, past_len: 0, out_bnhd: false, save_lse: true };
                    let (os, ls) = qg
                        .with_view(|qv| kg.with_view(|kv| vg.with_view(|vv| be.flash_attn(qv, kv, vv, &fp))))
                        .unwrap();
                    let lse_v = Tensor::from_storage(ls.unwrap(), Shape::new(&[b, h, n]))
                        .unwrap()
                        .to_vec::<f32>()
                        .unwrap();
                    let _ = Tensor::from_storage(os, Shape::new(&[b, h, n, hd])).unwrap();
                    if inject_k0 {
                        assert!(lse_v[..n].iter().all(|x| x.is_nan()), "{tag} LSE head0");
                    } else {
                        assert!(lse_v[row_bad].is_nan() && lse_v[0].is_finite(), "{tag} LSE row");
                    }
                    assert!(lse_v[n..].iter().all(|x| x.is_finite()), "{tag} LSE head1");

                    let og = Tensor::flash_attn(&qg, &kg, &vg, scale, causal).unwrap();
                    assert_nan_pattern_matches(&og, &o_ref, tol, tol, &format!("{tag} O"));
                    let gg = og.backward_with(&gog).unwrap();
                    let (dq_g, dk_g, dv_g) =
                        (gg.get(&qg).unwrap(), gg.get(&kg).unwrap(), gg.get(&vg).unwrap());
                    assert_nan_pattern_matches(
                        dq_g,
                        gr_ref.get(&q_c).unwrap(),
                        tol,
                        tol,
                        &format!("{tag} dQ"),
                    );
                    assert_nan_pattern_matches(
                        dv_g,
                        gr_ref.get(&vc).unwrap(),
                        tol,
                        tol,
                        &format!("{tag} dV"),
                    );
                    if is_tc && causal && !inject_k0 {
                        for (i, (&a, &bv)) in
                            f32s(dk_g).iter().zip(&f32s(gr_ref.get(&k_c).unwrap())).enumerate()
                        {
                            let (head, rem) = (i / (n * hd), i % (n * hd));
                            let (k_row, d) = (rem / hd, rem % hd);
                            if bv.is_nan() {
                                assert!(a.is_nan(), "{tag} dK[{i}]");
                            } else if head == 0 && k_row > row_bad && k_row < 16 && d == 0 {
                                assert!(a.is_nan() || (a - bv).abs() <= tol + tol * bv.abs());
                            } else {
                                assert!(a.is_finite() && (a - bv).abs() <= tol + tol * bv.abs());
                            }
                        }
                    } else {
                        assert_nan_pattern_matches(
                            dk_g,
                            gr_ref.get(&k_c).unwrap(),
                            tol,
                            tol,
                            &format!("{tag} dK"),
                        );
                    }

                    let flag = Tensor::zeros_with([1], DType::U32, dev).unwrap();
                    assert!(dq_g.detach().to_dtype(DType::F32).unwrap().unscale_check_(1.0, &flag).unwrap());
                    assert_ne!(flag.to_vec::<u32>().unwrap()[0], 0);
                }
            }
        }
    }
}

#[test]
fn flash_attn_causal_masked_inf_no_leakage() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some(tc) = TcDevs::new() else { return };
    let mut rng = Rng::seed(7070);

    for &(n, hd) in &[(20usize, 32usize), (8, 10)] {
        let (b, h, scale) = (1usize, 2usize, (hd as f32).powf(-0.5));
        let (q_c, k_c, v_c, go_c) = (
            Tensor::randn([b, h, n, hd], 0.0, 0.7, &mut rng),
            Tensor::randn([b, h, n, hd], 0.0, 0.7, &mut rng),
            Tensor::randn([b, h, n, hd], 0.0, 0.7, &mut rng),
            Tensor::randn([b, h, n, hd], 0.0, 0.5, &mut rng),
        );
        let mut v_inf_v = v_c.to_vec::<f32>().unwrap();
        v_inf_v[(n - 1) * hd..n * hd].fill(f32::INFINITY);
        let v_inf_c = Tensor::from_vec(v_inf_v, [b, h, n, hd]).unwrap();
        let mut go_inf_v = go_c.to_vec::<f32>().unwrap();
        go_inf_v[..hd].fill(f32::INFINITY);
        let go_inf_c = Tensor::from_vec(go_inf_v, [b, h, n, hd]).unwrap();

        let fp = FlashAttnParams { scale, causal: true, past_len: 0, out_bnhd: false, save_lse: true };
        for (name, dev, dt, is_tc, tol) in tc.parity_targets(1e-4, 2e-2) {
            if is_tc && !hd.is_multiple_of(16) {
                continue;
            }
            let tag = format!("causal_inf({name} hd={hd})");
            let be = folo_core::backend::backend(dev).unwrap();
            let (qg, kg, vg, gog) =
                (to_dev(&q_c, dev, dt), to_dev(&k_c, dev, dt), to_dev(&v_c, dev, dt), to_dev(&go_c, dev, dt));
            let (os, ls) = qg
                .with_view(|qv| kg.with_view(|kv| vg.with_view(|vv| be.flash_attn(qv, kv, vv, &fp))))
                .unwrap();
            let og = Tensor::from_storage(os, Shape::new(&[b, h, n, hd])).unwrap();
            let lse = Tensor::from_storage(ls.unwrap(), Shape::new(&[b, h, n])).unwrap();
            let [dq_s, dk_s, dv_s] =
                call_flash_bwd(be.as_ref(), &qg, &kg, &vg, &og, &gog, &lse, &fp, [true; 3]).unwrap();
            let dq_ref = Tensor::from_storage(dq_s.unwrap(), Shape::new(&[b, h, n, hd])).unwrap();
            let dk_ref = Tensor::from_storage(dk_s.unwrap(), Shape::new(&[b, h, n, hd])).unwrap();
            let dv_ref = Tensor::from_storage(dv_s.unwrap(), Shape::new(&[b, h, n, hd])).unwrap();

            let [dq_inf_s, _, _] = call_flash_bwd(
                be.as_ref(),
                &qg,
                &kg,
                &to_dev(&v_inf_c, dev, dt),
                &og,
                &gog,
                &lse,
                &fp,
                [true, false, false],
            )
            .unwrap();
            let dq_inf = Tensor::from_storage(dq_inf_s.unwrap(), Shape::new(&[b, h, n, hd])).unwrap();
            assert_close(
                &dq_inf.narrow(1, 0, 1).unwrap().narrow(2, 0, n - 1).unwrap(),
                &dq_ref.narrow(1, 0, 1).unwrap().narrow(2, 0, n - 1).unwrap(),
                tol,
                tol,
                &format!("{tag} dQ"),
            );

            let [_, dk_inf_s, dv_inf_s] = call_flash_bwd(
                be.as_ref(),
                &qg,
                &kg,
                &vg,
                &og,
                &to_dev(&go_inf_c, dev, dt),
                &lse,
                &fp,
                [false, true, !is_tc],
            )
            .unwrap();
            let dk_inf = Tensor::from_storage(dk_inf_s.unwrap(), Shape::new(&[b, h, n, hd])).unwrap();
            assert_close(
                &dk_inf.narrow(1, 0, 1).unwrap().narrow(2, 1, n - 1).unwrap(),
                &dk_ref.narrow(1, 0, 1).unwrap().narrow(2, 1, n - 1).unwrap(),
                tol,
                tol,
                &format!("{tag} dK"),
            );
            if !is_tc {
                let dv_inf = Tensor::from_storage(dv_inf_s.unwrap(), Shape::new(&[b, h, n, hd])).unwrap();
                assert_close(
                    &dv_inf.narrow(1, 0, 1).unwrap().narrow(2, 1, n - 1).unwrap(),
                    &dv_ref.narrow(1, 0, 1).unwrap().narrow(2, 1, n - 1).unwrap(),
                    tol,
                    tol,
                    &format!("{tag} dV"),
                );
            }
        }
    }
}

#[test]
fn zero_dim_poison_uninit_fills_and_backend_validation() {
    let _poison = PoisonGuard::enable();
    let Some((dev, ctx)) = private_dev() else { return };
    let be = folo_core::backend::backend(dev).unwrap();
    let dts: &[DType] = if ctx.caps().shader_f16 { &[DType::F32, DType::F16] } else { &[DType::F32] };

    for &dt in dts {
        let fp = FlashAttnParams { scale: 0.25, causal: true, past_len: 0, out_bnhd: false, save_lse: true };
        let (q, k0, v0) = (
            zeros_on([1, 2, 4, 16], dt, dev),
            zeros_on([1, 2, 0, 16], dt, dev),
            zeros_on([1, 2, 0, 16], dt, dev),
        );
        let (os, ls) =
            q.with_view(|qv| k0.with_view(|kv| v0.with_view(|vv| be.flash_attn(qv, kv, vv, &fp)))).unwrap();
        let o_t = Tensor::from_storage(os, Shape::new(&[1, 2, 4, 16])).unwrap();
        let l_t = Tensor::from_storage(ls.unwrap(), Shape::new(&[1, 2, 4])).unwrap();
        assert!(f32s(&o_t).iter().all(|&x| x == 0.0));
        assert!(l_t.to_vec::<f32>().unwrap().iter().all(|&x| x == f32::NEG_INFINITY));

        let [dq_s, dk_s, dv_s] =
            call_flash_bwd(be.as_ref(), &q, &k0, &v0, &o_t, &o_t, &l_t, &fp, [true; 3]).unwrap();
        assert!(
            f32s(&Tensor::from_storage(dq_s.unwrap(), Shape::new(&[1, 2, 4, 16])).unwrap())
                .iter()
                .all(|&x| x == 0.0)
        );
        assert_eq!((dk_s.unwrap().len(), dv_s.unwrap().len()), (0, 0));

        let (q0, l0, k4, v4) = (
            zeros_on([1, 2, 0, 16], dt, dev),
            zeros_on([1, 2, 0], DType::F32, dev),
            zeros_on([1, 2, 4, 16], dt, dev),
            zeros_on([1, 2, 4, 16], dt, dev),
        );
        let [dq0_s, dk4_s, dv4_s] =
            call_flash_bwd(be.as_ref(), &q0, &k4, &v4, &q0, &q0, &l0, &fp, [true; 3]).unwrap();
        assert_eq!(dq0_s.unwrap().len(), 0);
        assert!(
            f32s(&Tensor::from_storage(dk4_s.unwrap(), Shape::new(&[1, 2, 4, 16])).unwrap())
                .iter()
                .all(|&x| x == 0.0)
        );
        assert!(
            f32s(&Tensor::from_storage(dv4_s.unwrap(), Shape::new(&[1, 2, 4, 16])).unwrap())
                .iter()
                .all(|&x| x == 0.0)
        );

        let (qkv0, dq0, dk0, rstd0) = (
            zeros_on([0, 4, 96], dt, dev),
            zeros_on([0, 2, 4, 16], dt, dev),
            zeros_on([0, 2, 4, 16], dt, dev),
            zeros_on([2, 0, 2, 4], DType::F32, dev),
        );
        let (wq, wk) =
            (Tensor::ones([16]).to_device(dev).unwrap(), Tensor::ones([16]).to_device(dev).unwrap());
        let (dqkv_s, dwq_s, dwk_s) = qkv0
            .with_view(|qv| {
                dq0.with_view(|dqv| {
                    dk0.with_view(|dkv| {
                        rstd0.with_view(|rv| {
                            wq.with_view(|wqv| {
                                wk.with_view(|wkv| {
                                    let p = QkvNormRopeParams {
                                        num_heads: 2,
                                        qk_norm: true,
                                        w_q: Some(wqv),
                                        w_k: Some(wkv),
                                        eps_q: 1e-6,
                                        eps_k: 1e-6,
                                        rope2d: None,
                                        save_rstd: false,
                                    };
                                    be.qkv_qk_norm_rope2d_backward(
                                        qv,
                                        Some(dqv),
                                        Some(dkv),
                                        None,
                                        Some(rv),
                                        &p,
                                        [true; 3],
                                    )
                                })
                            })
                        })
                    })
                })
            })
            .unwrap();
        assert_eq!(dqkv_s.unwrap().len(), 0);
        assert!(
            f32s(&Tensor::from_storage(dwq_s.unwrap(), Shape::new(&[16])).unwrap()).iter().all(|&x| x == 0.0)
        );
        assert!(
            f32s(&Tensor::from_storage(dwk_s.unwrap(), Shape::new(&[16])).unwrap()).iter().all(|&x| x == 0.0)
        );
    }

    let (q32, v16, lse_bad) = (
        zeros_on([1, 2, 4, 16], DType::F32, dev),
        zeros_on([1, 2, 4, 16], DType::F16, dev),
        zeros_on([1, 2, 3], DType::F32, dev),
    );
    let fp = FlashAttnParams { scale: 0.25, causal: false, past_len: 0, out_bnhd: false, save_lse: false };
    assert!(matches!(
        q32.with_view(|qv| v16.with_view(|vv| be.flash_attn(qv, qv, vv, &fp))),
        Err(CoreError::DTypeMismatch { expected: DType::F32, got: DType::F16, .. })
    ));
    assert!(matches!(
        call_flash_bwd(be.as_ref(), &q32, &q32, &q32, &q32, &q32, &lse_bad, &fp, [true, false, false]),
        Err(CoreError::ShapeMismatch { .. })
    ));
}

#[allow(clippy::too_many_arguments)]
fn cpu_flash_ref(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    b: usize,
    h: usize,
    nq: usize,
    nkv: usize,
    hd: usize,
    scale: f32,
    causal: bool,
    past_len: usize,
    out_bnhd: bool,
) -> (Vec<f32>, Vec<f32>) {
    let mut o = vec![0.0f32; b * h * nq * hd];
    let mut lse = vec![f32::NEG_INFINITY; b * h * nq];
    for bi in 0..b {
        for hi in 0..h {
            let bh = bi * h + hi;
            for qi in 0..nq {
                let q_off = (bh * nq + qi) * hd;
                let max_k = if causal { (past_len + qi + 1).min(nkv) } else { nkv };
                let mut scores = Vec::with_capacity(max_k);
                let mut m = f32::NEG_INFINITY;
                let mut any_nan = false;
                for ki in 0..max_k {
                    let k_off = (bh * nkv + ki) * hd;
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += q[q_off + d] * k[k_off + d];
                    }
                    let sv = dot * scale;
                    scores.push(sv);
                    if sv.is_nan() {
                        any_nan = true;
                    } else if sv > m {
                        m = sv;
                    }
                }
                if any_nan {
                    m = f32::NAN;
                }
                let mut l = 0.0f32;
                let mut acc = vec![0.0f32; hd];
                for (ki, &sv) in scores.iter().enumerate() {
                    let p = if m.is_nan() {
                        f32::NAN
                    } else if sv == f32::NEG_INFINITY {
                        0.0
                    } else {
                        (sv - m).exp()
                    };
                    l += p;
                    let v_off = (bh * nkv + ki) * hd;
                    for d in 0..hd {
                        acc[d] += p * v[v_off + d];
                    }
                }
                let l_idx = bh * nq + qi;
                let o_off = if out_bnhd { ((bi * nq + qi) * h + hi) * hd } else { q_off };
                if l == 0.0 {
                    lse[l_idx] = f32::NEG_INFINITY;
                    o[o_off..o_off + hd].fill(0.0);
                } else {
                    lse[l_idx] = m + l.ln();
                    let inv = 1.0 / l;
                    for d in 0..hd {
                        o[o_off + d] = acc[d] * inv;
                    }
                }
            }
        }
    }
    (o, lse)
}

#[test]
fn flash_attn_fwd_coop_large_equal_logits_exact_o_and_lse() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some(tc) = TcDevs::new() else { return };
    if !tc.has_tc() {
        return;
    }
    let (dev, ctx) = (tc.dev_tc, &tc.ctx_tc);
    let be = folo_core::backend::backend(dev).unwrap();

    // Large equal logits with non-power-of-2 scale (hd=48) and power-of-2 scale (hd=64):
    // Driver FMUL+FSUB -> FFMA contraction or LOG2E pre-scaling produces huge errors in O and LSE.
    for &(label, hd, n, val, out_bnhd, save_lse) in &[
        ("hd48_n1_1000_lse", 48usize, 1usize, 1000.0f32, false, true),
        ("hd48_n1_4000_lse", 48, 1, 4000.0, false, true),
        ("hd48_n64_1000_bnhd", 48, 64, 1000.0, true, true),
        ("hd64_n1_1000_nolse", 64, 1, 1000.0, false, false),
        ("hd64_n64_1000_lse", 64, 64, 1000.0, false, true),
        ("hd32_n70_1000_bc64", 32, 70, 1000.0, true, true),
    ] {
        let scale = (hd as f32).powf(-0.5);
        let q_v = vec![val; n * hd];
        let k_v = vec![val; n * hd];
        // Distinct per-dim V values (averaged uniformly across n equal-logit keys).
        let v_v: Vec<f32> =
            (0..n * hd).map(|i| ((i % hd) as f32) * 0.125 - 2.0 + ((i / hd) % 3) as f32 * 0.25).collect();
        let (o_want, lse_want) = cpu_flash_ref(&q_v, &k_v, &v_v, 1, 1, n, n, hd, scale, false, 0, out_bnhd);

        let qg = to_dev(&Tensor::from_vec(q_v, [1, 1, n, hd]).unwrap(), dev, DType::F16);
        let kg = to_dev(&Tensor::from_vec(k_v, [1, 1, n, hd]).unwrap(), dev, DType::F16);
        let vg = to_dev(&Tensor::from_vec(v_v, [1, 1, n, hd]).unwrap(), dev, DType::F16);
        let fp = FlashAttnParams { scale, causal: false, past_len: 0, out_bnhd, save_lse };
        let ((os, ls), ops) = trace_ops(ctx, || {
            qg.with_view(|qv| kg.with_view(|kv| vg.with_view(|vv| be.flash_attn(qv, kv, vv, &fp)))).unwrap()
        });
        let want_kern = if save_lse { "flash_attn_fwd_coop_lse" } else { "flash_attn_fwd_coop" };
        assert_eq!(ops.len(), 1, "{label}: expected 1 dispatch");
        assert_eq!(ops[0].name, want_kern, "{label}: expected {want_kern}");

        let o_shape = if out_bnhd { Shape::new(&[1, n, 1, hd]) } else { Shape::new(&[1, 1, n, hd]) };
        let o_got = Tensor::from_storage(os, o_shape.clone()).unwrap();
        let o_ref = Tensor::from_vec(o_want, o_shape).unwrap();
        assert_close(&o_got, &o_ref, 5e-3, 5e-3, &format!("{label} O"));

        if save_lse {
            let lse_got =
                Tensor::from_storage(ls.unwrap(), Shape::new(&[1, 1, n])).unwrap().to_vec::<f32>().unwrap();
            let to_ord = |x: f32| {
                let b = x.to_bits();
                if b & 0x8000_0000 != 0 { !b } else { b ^ 0x8000_0000 }
            };
            for (qi, (&g, &w)) in lse_got.iter().zip(&lse_want).enumerate() {
                let ulps = to_ord(g).abs_diff(to_ord(w));
                assert!(
                    g.is_finite() && w.is_finite() && ulps <= 4,
                    "{label} LSE[{qi}]: got {g} ({:#010x}), want {w} ({:#010x}), diff {ulps} ULPs",
                    g.to_bits(),
                    w.to_bits()
                );
            }
        } else {
            assert!(ls.is_none(), "{label}: save_lse=false should not return LSE");
        }
    }
}

#[test]
fn flash_attn_fwd_coop_ragged_dims_causal_past_and_edges() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some(tc) = TcDevs::new() else { return };
    if !tc.has_tc() {
        return;
    }
    let (dev, ctx) = (tc.dev_tc, &tc.ctx_tc);
    let be = folo_core::backend::backend(dev).unwrap();
    let mut rng = Rng::seed(9191);

    // 1. All supported head_dims {16, 32, 48, 64, 96, 128} across ragged non-16/32 n_q/n_kv,
    //    BR=16/32/64, BC=32/64, out_bnhd=true/false, save_lse=true/false, and causal + past_len > 0.
    let cases = [
        (1usize, 2usize, 19usize, 37usize, 16usize, false, 0usize, true, true),
        (1, 2, 37, 71, 32, false, 0, true, false), // BC=64, ragged, out_bnhd, !save_lse
        (16, 4, 65, 131, 32, true, 19, true, true), // BR=64, BC=64, causal + past > 0
        (1, 2, 37, 71, 48, true, 11, false, true), // hd=48, ragged causal + past
        (16, 4, 65, 71, 64, true, 6, true, true),  // BR=64, BC=32, causal + past + out_bnhd
        (8, 4, 35, 67, 96, false, 0, true, false), // hd=96, BR=32, ragged, !save_lse
        (2, 4, 37, 69, 128, true, 13, true, true), // hd=128, ragged causal + past + out_bnhd
    ];
    for &(b, h, nq, nkv, hd, causal, past_len, out_bnhd, save_lse) in &cases {
        let scale = (hd as f32).powf(-0.5);
        let q_v = Tensor::randn([b, h, nq, hd], 0.0, 0.7, &mut rng).to_vec::<f32>().unwrap();
        let k_v = Tensor::randn([b, h, nkv, hd], 0.0, 0.7, &mut rng).to_vec::<f32>().unwrap();
        let v_v = Tensor::randn([b, h, nkv, hd], 0.0, 0.7, &mut rng).to_vec::<f32>().unwrap();
        let (o_want, lse_want) =
            cpu_flash_ref(&q_v, &k_v, &v_v, b, h, nq, nkv, hd, scale, causal, past_len, out_bnhd);

        let qg = to_dev(&Tensor::from_vec(q_v, [b, h, nq, hd]).unwrap(), dev, DType::F16);
        let kg = to_dev(&Tensor::from_vec(k_v, [b, h, nkv, hd]).unwrap(), dev, DType::F16);
        let vg = to_dev(&Tensor::from_vec(v_v, [b, h, nkv, hd]).unwrap(), dev, DType::F16);
        let fp = FlashAttnParams { scale, causal, past_len, out_bnhd, save_lse };
        let ((os, ls), ops) = trace_ops(ctx, || {
            qg.with_view(|qv| kg.with_view(|kv| vg.with_view(|vv| be.flash_attn(qv, kv, vv, &fp)))).unwrap()
        });
        let tag = format!(
            "ragged b={b} h={h} {nq}x{nkv} hd={hd} causal={causal} past={past_len} bnhd={out_bnhd} lse={save_lse}"
        );
        assert_eq!(ops.len(), 1, "{tag}");
        assert_eq!(
            ops[0].name,
            if save_lse { "flash_attn_fwd_coop_lse" } else { "flash_attn_fwd_coop" },
            "{tag}"
        );

        let o_shape = if out_bnhd { Shape::new(&[b, nq, h, hd]) } else { Shape::new(&[b, h, nq, hd]) };
        let o_got = Tensor::from_storage(os, o_shape.clone()).unwrap();
        assert_close(&o_got, &Tensor::from_vec(o_want, o_shape).unwrap(), 1e-2, 1e-2, &format!("{tag} O"));
        if save_lse {
            let lse_got = Tensor::from_storage(ls.unwrap(), Shape::new(&[b, h, nq])).unwrap();
            assert_close(
                &lse_got,
                &Tensor::from_vec(lse_want, [b, h, nq]).unwrap(),
                2e-2,
                2e-2,
                &format!("{tag} LSE"),
            );
        }
    }

    // 2. All -Inf logits row (O == 0, LSE == -Inf), NaN row isolation, carried -Inf m_i into full finite tiles,
    //    and interior full all-`-Inf` tiles on both BC=64 (hd=32, n=198=3*64+6) and BC=32 (hd=64, n=102=3*32+6).
    for &(hd, bc) in &[(32usize, 64usize), (64, 32)] {
        let n = 3 * bc + 6;
        let scale = (hd as f32).powf(-0.5);
        let mut q_v = Tensor::randn([1, 1, n, hd], 0.0, 0.5, &mut rng).to_vec::<f32>().unwrap();
        let k_v: Vec<f32> = (0..n * hd).map(|i| 0.25 + ((i * 7) % 11) as f32 * 0.05).collect();
        let v_v = Tensor::randn([1, 1, n, hd], 0.0, 0.7, &mut rng).to_vec::<f32>().unwrap();

        // Row 2: all -Inf logits (via q_row = -Inf against strictly positive K).
        let row_neginf = 2usize;
        q_v[row_neginf * hd..(row_neginf + 1) * hd].fill(f32::NEG_INFINITY);
        // Row 5: NaN logit in same subgroup; must not poison row 0, row 2, or row 6.
        let row_nan = 5usize;
        q_v[row_nan * hd] = f32::NAN;
        let (o_want, lse_want) = cpu_flash_ref(&q_v, &k_v, &v_v, 1, 1, n, n, hd, scale, false, 0, false);

        let qg = to_dev(&Tensor::from_vec(q_v, [1, 1, n, hd]).unwrap(), dev, DType::F16);
        let kg = to_dev(&Tensor::from_vec(k_v, [1, 1, n, hd]).unwrap(), dev, DType::F16);
        let vg = to_dev(&Tensor::from_vec(v_v.clone(), [1, 1, n, hd]).unwrap(), dev, DType::F16);
        let fp = FlashAttnParams { scale, causal: false, past_len: 0, out_bnhd: false, save_lse: true };
        let (os, ls) =
            qg.with_view(|qv| kg.with_view(|kv| vg.with_view(|vv| be.flash_attn(qv, kv, vv, &fp)))).unwrap();
        let o_got = f32s(&Tensor::from_storage(os, Shape::new(&[1, 1, n, hd])).unwrap());
        let lse_got =
            Tensor::from_storage(ls.unwrap(), Shape::new(&[1, 1, n])).unwrap().to_vec::<f32>().unwrap();

        assert!(
            o_got[row_neginf * hd..(row_neginf + 1) * hd].iter().all(|&x| x == 0.0),
            "hd={hd} n={n}: all -Inf row O must be 0.0, got {:?} (lse={})",
            &o_got[row_neginf * hd..row_neginf * hd + 4],
            lse_got[row_neginf]
        );
        assert_eq!(lse_got[row_neginf], f32::NEG_INFINITY, "hd={hd} n={n}: all -Inf row LSE must be -Inf");
        assert!(
            o_got[row_nan * hd..(row_nan + 1) * hd].iter().all(|x| x.is_nan()) && lse_got[row_nan].is_nan(),
            "hd={hd} n={n}: NaN row must propagate NaN to O and LSE"
        );
        for &r in &[0usize, 1, 3, 6, n - 1] {
            assert!(
                lse_got[r].is_finite() && (lse_got[r] - lse_want[r]).abs() <= 2e-2,
                "hd={hd} n={n} row={r}: LSE got {} want {}",
                lse_got[r],
                lse_want[r]
            );
            for d in 0..hd {
                let (g, w) = (o_got[r * hd + d], o_want[r * hd + d]);
                assert!(
                    g.is_finite() && (g - w).abs() <= 1e-2 + 1e-2 * w.abs(),
                    "hd={hd} n={n} row={r} d={d}: O got {g} want {w}"
                );
            }
        }

        // Mixed -Inf + finite keys across 3 full tiles (all_ok == true) + partial tail (all_ok == false):
        //   (a) tile 0 all -Inf -> full finite tile 1 (carried -Inf m_i) -> full tile 2 w/ one -Inf -> partial tail
        //   (b) full finite tile 0 -> full interior all -Inf tile 1 (has_m == true) -> full finite tile 2 -> tail
        let q_pos: Vec<f32> = (0..16 * hd).map(|i| 0.25 + ((i * 5) % 9) as f32 * 0.05).collect();
        let k_base: Vec<f32> = (0..n * hd).map(|i| 0.2 + ((i * 3) % 7) as f32 * 0.05).collect();
        let qmg = to_dev(&Tensor::from_vec(q_pos.clone(), [1, 1, 16, hd]).unwrap(), dev, DType::F16);

        let mut k_carried = k_base.clone();
        k_carried[..bc * hd].fill(f32::NEG_INFINITY);
        k_carried[(2 * bc + 1) * hd..(2 * bc + 2) * hd].fill(f32::NEG_INFINITY);

        let mut k_interior = k_base;
        k_interior[bc * hd..2 * bc * hd].fill(f32::NEG_INFINITY);

        for (kind, k_mix) in [("carried_neginf", k_carried), ("interior_neginf", k_interior)] {
            let (o_mw, lse_mw) = cpu_flash_ref(&q_pos, &k_mix, &v_v, 1, 1, 16, n, hd, scale, false, 0, false);
            let kmg = to_dev(&Tensor::from_vec(k_mix, [1, 1, n, hd]).unwrap(), dev, DType::F16);
            let ((osm, lsm), ops) = trace_ops(ctx, || {
                qmg.with_view(|qv| kmg.with_view(|kv| vg.with_view(|vv| be.flash_attn(qv, kv, vv, &fp))))
                    .unwrap()
            });
            assert_eq!(ops.len(), 1, "{kind} hd={hd} n={n}: expected 1 dispatch");
            assert_eq!(ops[0].name, "flash_attn_fwd_coop_lse", "{kind} hd={hd} n={n}");
            assert_close(
                &Tensor::from_storage(osm, Shape::new(&[1, 1, 16, hd])).unwrap(),
                &Tensor::from_vec(o_mw, [1, 1, 16, hd]).unwrap(),
                1e-2,
                1e-2,
                &format!("{kind} hd={hd} n={n} O"),
            );
            assert_close(
                &Tensor::from_storage(lsm.unwrap(), Shape::new(&[1, 1, 16])).unwrap(),
                &Tensor::from_vec(lse_mw, [1, 1, 16]).unwrap(),
                2e-2,
                2e-2,
                &format!("{kind} hd={hd} n={n} LSE"),
            );
        }
    }

    // 3. Peaked softmax forward accuracy (logit gap 20 -> P[1..] = exp(-20) ≈ 2.06e-9, V[0] = 0, V[1..] = 1000):
    //    32768.0 (2^15) P prescaling keeps P * 32768 in normal f16 so O matches F32 reference without underflow.
    for &(hd, nkv) in &[(32usize, 70usize), (64, 40)] {
        let nq = 16usize;
        let mut q_v = vec![0.0f32; nq * hd];
        for i in 0..nq {
            q_v[i * hd] = 1.0;
        }
        let mut k_v = vec![0.0f32; nkv * hd];
        let mut v_v = vec![0.0f32; nkv * hd];
        for j in 1..nkv {
            k_v[j * hd] = -20.0;
            v_v[j * hd] = 1000.0;
        }
        let (o_want, lse_want) = cpu_flash_ref(&q_v, &k_v, &v_v, 1, 1, nq, nkv, hd, 1.0, false, 0, false);
        let qg = to_dev(&Tensor::from_vec(q_v, [1, 1, nq, hd]).unwrap(), dev, DType::F16);
        let kg = to_dev(&Tensor::from_vec(k_v, [1, 1, nkv, hd]).unwrap(), dev, DType::F16);
        let vg = to_dev(&Tensor::from_vec(v_v, [1, 1, nkv, hd]).unwrap(), dev, DType::F16);
        let fp = FlashAttnParams { scale: 1.0, causal: false, past_len: 0, out_bnhd: false, save_lse: true };
        let (os, ls) =
            qg.with_view(|qv| kg.with_view(|kv| vg.with_view(|vv| be.flash_attn(qv, kv, vv, &fp)))).unwrap();
        let o_got = f32s(&Tensor::from_storage(os, Shape::new(&[1, 1, nq, hd])).unwrap());
        let lse_got =
            Tensor::from_storage(ls.unwrap(), Shape::new(&[1, 1, nq])).unwrap().to_vec::<f32>().unwrap();
        let want0 = o_want[0];
        assert!(want0 > 5e-5, "expected non-trivial peaked O[0], got {want0}");
        for r in 0..nq {
            assert!(
                (o_got[r * hd] - want0).abs() <= 0.05 * want0,
                "peaked fwd hd={hd} nkv={nkv} row={r}: O[0] got {} want {want0} (f16 underflow?)",
                o_got[r * hd]
            );
            assert!(
                (lse_got[r] - lse_want[r]).abs() <= 1e-5,
                "peaked fwd hd={hd} nkv={nkv} row={r}: LSE got {} want {}",
                lse_got[r],
                lse_want[r]
            );
        }
    }
}
