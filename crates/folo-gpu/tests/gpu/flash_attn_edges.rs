//! Edge-case regression tests for FlashAttention & fused QKV: NaN propagation, causal-masked `Inf`
//! zero-leakage, zero-dim `poison_uninit(true)`, backend validation, large equal logits, low finite LSE,
//! ragged/causal+past `fwd_coop`, `-Inf` tiles, peaked softmax, running max + late NaN, and `-Inf` key.

use folo_core::backend::QkvNormRopeParams;
use folo_core::rng::Rng;
use folo_core::{DType, Error as CoreError, Tensor};

use super::{
    PoisonGuard, TEST_LOCK, TcDevs, assert_all_zero, assert_nan_pattern_matches, assert_ops, call_flash_bwd,
    call_flash_fwd, check_grads, check_nan_grads, close, f32s, flash_params, float_dtypes, from_storage_t,
    full_on, gpu_vec, leaf, peaked_qkv_vecs, private_dev, to_dev, zeros_on,
};

#[track_caller]
fn close_st(s: folo_core::Storage, want: Vec<f32>, dims: &[usize], tol: f32, lbl: &str) {
    close(&from_storage_t(s, dims), &Tensor::from_vec(want, dims).unwrap(), tol, lbl);
}

fn cpu_flash_ref(
    (q, k, v): (&[f32], &[f32], &[f32]),
    (b, h, nq, nkv, hd): (usize, usize, usize, usize, usize),
    (sc, causal, past, bnhd): (f32, bool, usize, bool),
) -> (Vec<f32>, Vec<f32>) {
    let (mut o, mut lse) = (vec![0.0f32; b * h * nq * hd], vec![f32::NEG_INFINITY; b * h * nq]);
    for (bi, hi) in (0..b).flat_map(|bi| (0..h).map(move |hi| (bi, hi))) {
        let bh = bi * h + hi;
        for qi in 0..nq {
            let (qo, mk) = ((bh * nq + qi) * hd, if causal { (past + qi + 1).min(nkv) } else { nkv });
            let scores: Vec<f32> = (0..mk)
                .map(|ki| (0..hd).map(|d| q[qo + d] * k[(bh * nkv + ki) * hd + d]).sum::<f32>() * sc)
                .collect();
            let m = if scores.iter().any(|s| s.is_nan()) {
                f32::NAN
            } else {
                scores.iter().copied().fold(f32::NEG_INFINITY, f32::max)
            };
            let (mut l, mut acc) = (0.0f32, vec![0.0f32; hd]);
            for (ki, &sv) in scores.iter().enumerate() {
                let p = if m.is_nan() {
                    f32::NAN
                } else if sv == f32::NEG_INFINITY {
                    0.0
                } else {
                    (sv - m).exp()
                };
                l += p;
                let vo = (bh * nkv + ki) * hd;
                (0..hd).for_each(|d| acc[d] += p * v[vo + d]);
            }
            let (li, oo) = (bh * nq + qi, if bnhd { ((bi * nq + qi) * h + hi) * hd } else { qo });
            if l == 0.0 {
                lse[li] = f32::NEG_INFINITY;
                o[oo..oo + hd].fill(0.0);
            } else {
                lse[li] = m + l.ln();
                (0..hd).for_each(|d| o[oo + d] = acc[d] / l);
            }
        }
    }
    (o, lse)
}

#[test]
fn flash_attn_nan_causal_inf_running_max_and_neg_inf_key() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some(tc) = TcDevs::new() else { return };
    let mut rng = Rng::seed(6060);

    // 1. NaN propagation across F32 / F16 non-TC / F16 TC.
    for &(n, hd) in &[(20usize, 32usize), (8, 10)] {
        let sc = (hd as f32).powf(-0.5);
        let (qb, kb) = (
            f32s(&Tensor::randn([1, 2, n, hd], 0.0, 0.7, &mut rng)),
            f32s(&Tensor::randn([1, 2, n, hd], 0.0, 0.7, &mut rng)),
        );
        let (vc_raw, goc) = (
            Tensor::randn([1, 2, n, hd], 0.0, 0.7, &mut rng),
            Tensor::randn([1, 2, n, hd], 0.0, 0.5, &mut rng),
        );
        for (causal, k0) in [(false, false), (false, true), (true, false), (true, true)] {
            let (mut qv, mut kv) = (qb.clone(), kb.clone());
            if k0 {
                kv[0] = f32::NAN;
            } else {
                qv[3 * hd] = f32::NAN;
            }
            let (qc, kc, vc) = (
                Tensor::from_vec(qv, [1, 2, n, hd]).unwrap().requires_grad_(),
                Tensor::from_vec(kv, [1, 2, n, hd]).unwrap().requires_grad_(),
                vc_raw.detach().requires_grad_(),
            );
            let oref = Tensor::flash_attn(&qc, &kc, &vc, sc, causal).unwrap();
            let gr = oref.backward_with(&goc).unwrap();
            for (nm, dev, dt, is_tc, tol) in tc.parity_targets(5e-4, 3e-2) {
                if is_tc && !hd.is_multiple_of(16) {
                    continue;
                }
                let (qg, kg, vg, gog) =
                    (leaf(&qc, dev, dt), leaf(&kc, dev, dt), leaf(&vc_raw, dev, dt), to_dev(&goc, dev, dt));
                let be = folo_core::backend::backend(dev).unwrap();
                let (_, ls) =
                    call_flash_fwd(be.as_ref(), [&qg, &kg, &vg], &flash_params(sc, causal, 0, false, true))
                        .unwrap();
                let lv = from_storage_t(ls.unwrap(), &[1, 2, n]).to_vec::<f32>().unwrap();
                assert!(if k0 {
                    lv[..n].iter().all(|x| x.is_nan())
                } else {
                    lv[3].is_nan() && lv[0].is_finite()
                });
                assert!(lv[n..].iter().all(|x| x.is_finite()), "{nm}");
                let og = Tensor::flash_attn(&qg, &kg, &vg, sc, causal).unwrap();
                assert_nan_pattern_matches(&og, &oref, tol, tol, nm);
                let gg = og.backward_with(&gog).unwrap();
                check_nan_grads(&gg, &gr, &[(&qg, &qc), (&kg, &kc), (&vg, &vc)], tol, nm);
                let fl = zeros_on([1], DType::U32, dev);
                assert!(
                    gg.get(&qg)
                        .unwrap()
                        .detach()
                        .to_dtype(DType::F32)
                        .unwrap()
                        .unscale_check_(1.0, &fl)
                        .unwrap()
                );
                assert_ne!(fl.to_vec::<u32>().unwrap()[0], 0);
            }
        }
    }

    // 2. Causal-masked Inf zero-leakage in backward.
    for &(n, hd) in &[(20usize, 32usize), (8, 10)] {
        let sc = (hd as f32).powf(-0.5);
        let [qc, kc, vc] = [(); 3].map(|_| Tensor::randn([1, 2, n, hd], 0.0, 0.7, &mut rng));
        let goc = Tensor::randn([1, 2, n, hd], 0.0, 0.5, &mut rng);
        let (mut vi, mut gi) = (f32s(&vc), f32s(&goc));
        vi[(n - 1) * hd..n * hd].fill(f32::INFINITY);
        gi[..hd].fill(f32::INFINITY);
        let (vic, gic) =
            (Tensor::from_vec(vi, [1, 2, n, hd]).unwrap(), Tensor::from_vec(gi, [1, 2, n, hd]).unwrap());
        let fp = flash_params(sc, true, 0, false, true);
        for (nm, dev, dt, is_tc, tol) in tc.parity_targets(1e-4, 2e-2) {
            if is_tc && !hd.is_multiple_of(16) {
                continue;
            }
            let be = folo_core::backend::backend(dev).unwrap();
            let [qg, kg, vg, gog] = [&qc, &kc, &vc, &goc].map(|t| to_dev(t, dev, dt));
            let (os, ls) = call_flash_fwd(be.as_ref(), [&qg, &kg, &vg], &fp).unwrap();
            let (og, lse) = (from_storage_t(os, &[1, 2, n, hd]), from_storage_t(ls.unwrap(), &[1, 2, n]));
            let bwd = |v: &Tensor, go: &Tensor, nd| {
                call_flash_bwd(be.as_ref(), [&qg, &kg, v, &og, go, &lse], &fp, nd).unwrap()
            };
            let to_t = |d: Option<_>| from_storage_t(d.unwrap(), &[1, 2, n, hd]);
            let [dq, dk, dv] = bwd(&vg, &gog, [true; 3]).map(to_t);
            let chk = |got, w: &Tensor, st| {
                let rows = |t: &Tensor| t.narrow(1, 0, 1).unwrap().narrow(2, st, n - 1).unwrap();
                close(&rows(&to_t(got)), &rows(w), tol, nm);
            };
            chk(bwd(&to_dev(&vic, dev, dt), &gog, [true, false, false])[0].take(), &dq, 0);
            let [_, dki, dvi] = bwd(&vg, &to_dev(&gic, dev, dt), [false, true, true]);
            chk(dki, &dk, 1);
            chk(dvi, &dv, 1);
        }
    }

    // 3. Running max climbs/falls across key tiles + late NaN in last tile.
    for &(b, n, hd, causal) in &[(2usize, 150usize, 64usize, false), (1, 139, 32, true), (1, 170, 128, false)]
    {
        let (sc, dims) = ((hd as f32).powf(-0.5), [b, 2, n, hd]);
        let [qc, kc, vc] = [(); 3].map(|_| Tensor::randn(dims, 0.0, 0.7, &mut rng));
        let goc = Tensor::randn(dims, 0.0, 0.5, &mut rng);
        let mut kv = f32s(&kc);
        for (row, vals) in kv.chunks_exact_mut(hd).enumerate() {
            let gain = [0.1, 8.0, 0.5, 12.0, 0.2, 3.0][row % n / 32];
            vals.iter_mut().for_each(|x| *x *= gain);
        }
        let (qv, vv) = (f32s(&qc), f32s(&vc));
        let (qc, kc, vc) = (
            qc.requires_grad_(),
            Tensor::from_vec(kv.clone(), dims).unwrap().requires_grad_(),
            vc.requires_grad_(),
        );
        let oref = Tensor::flash_attn(&qc, &kc, &vc, sc, causal).unwrap();
        let gr = oref.backward_with(&goc).unwrap();
        let mut knan = kv.clone();
        knan[(n - 2) * hd + 3] = f32::NAN;
        for (nm, dev, dt, _, tol) in tc.parity_targets(1e-3, 5e-2) {
            let [qg, kg, vg] = [&qc, &kc, &vc].map(|t| leaf(t, dev, dt));
            let og = Tensor::flash_attn(&qg, &kg, &vg, sc, causal).unwrap();
            close(&og, &oref, tol, nm);
            check_grads(
                &og.backward_with(&to_dev(&goc, dev, dt)).unwrap(),
                &gr,
                &[(&qg, &qc), (&kg, &kc), (&vg, &vc)],
                tol,
                nm,
            );
            let (be, fp) =
                (folo_core::backend::backend(dev).unwrap(), flash_params(sc, causal, 0, false, true));
            for (k, late) in [(&kv, false), (&knan, true)] {
                let (ow, lw) = cpu_flash_ref((&qv, k, &vv), (b, 2, n, n, hd), (sc, causal, 0, false));
                let (os, ls) =
                    call_flash_fwd(be.as_ref(), [&qg, &gpu_vec(k.clone(), dims, dev, dt), &vg], &fp).unwrap();
                let (o, lse) = (from_storage_t(os, &dims), from_storage_t(ls.unwrap(), &[b, 2, n]));
                assert_nan_pattern_matches(&o, &Tensor::from_vec(ow, dims).unwrap(), tol, tol, nm);
                assert_nan_pattern_matches(&lse, &Tensor::from_vec(lw, [b, 2, n]).unwrap(), tol, tol, nm);
                assert_eq!(
                    f32s(&lse).iter().filter(|x| x.is_nan()).count(),
                    if !late {
                        0
                    } else if causal {
                        2
                    } else {
                        n
                    }
                );
            }
        }
    }

    // 4. `-Inf` key keeps dK/dV finite and zero on that key.
    for &(n, hd, causal) in &[(40usize, 64usize, false), (75, 32, true), (45, 48, false)] {
        let (sc, dims) = ((hd as f32).powf(-0.5), [1, 2, n, hd]);
        let [q, mut k, v, go] = [0.7, 0.7, 0.7, 0.5].map(|s| f32s(&Tensor::randn(dims, 0.0, s, &mut rng)));
        let q: Vec<f32> = q.iter().map(|x| x.abs() + 0.01).collect();
        k[5 * hd..6 * hd].fill(f32::NEG_INFINITY);
        for (_, dev, dt, _, _) in tc.parity_targets(0.0, 0.0) {
            let (be, fp) =
                (folo_core::backend::backend(dev).unwrap(), flash_params(sc, causal, 0, false, true));
            let [qg, kg, vg, gg] = [&q, &k, &v, &go].map(|x| gpu_vec(x.clone(), dims, dev, dt));
            let (os, ls) = call_flash_fwd(be.as_ref(), [&qg, &kg, &vg], &fp).unwrap();
            let (o, lse) = (from_storage_t(os, &dims), from_storage_t(ls.unwrap(), &[1, 2, n]));
            assert!(f32s(&o).iter().chain(&f32s(&lse)).all(|x| x.is_finite()));
            let [_, dk, dv] =
                call_flash_bwd(be.as_ref(), [&qg, &kg, &vg, &o, &gg, &lse], &fp, [false, true, true])
                    .unwrap();
            for g in [dk, dv] {
                let gv = f32s(&from_storage_t(g.unwrap(), &dims));
                assert!(gv.iter().all(|x| x.is_finite()) && gv.iter().any(|&x| x != 0.0));
                assert!(gv[5 * hd..6 * hd].iter().all(|&x| x == 0.0));
            }
        }
    }
}

#[test]
fn zero_dim_poison_uninit_fills_and_backend_validation() {
    let _poison = PoisonGuard::enable();
    let Some((dev, ctx)) = private_dev() else { return };
    let be = folo_core::backend::backend(dev).unwrap();
    for &dt in float_dtypes(ctx.caps().shader_f16) {
        let fp = flash_params(0.25, true, 0, false, true);
        let (q, k0, v0) = (
            zeros_on([1, 2, 4, 16], dt, dev),
            zeros_on([1, 2, 0, 16], dt, dev),
            zeros_on([1, 2, 0, 16], dt, dev),
        );
        let (os, ls) = call_flash_fwd(be.as_ref(), [&q, &k0, &v0], &fp).unwrap();
        let (ot, lt) = (from_storage_t(os, &[1, 2, 4, 16]), from_storage_t(ls.unwrap(), &[1, 2, 4]));
        assert_all_zero(&ot, "z-kv O");
        assert!(lt.to_vec::<f32>().unwrap().iter().all(|&x| x == f32::NEG_INFINITY));
        let [dqs, dks, dvs] =
            call_flash_bwd(be.as_ref(), [&q, &k0, &v0, &ot, &ot, &lt], &fp, [true; 3]).unwrap();
        assert_all_zero(&from_storage_t(dqs.unwrap(), &[1, 2, 4, 16]), "z-kv dQ");
        assert_eq!((dks.unwrap().len(), dvs.unwrap().len()), (0, 0));

        let (q0, l0, k4, v4) = (
            zeros_on([1, 2, 0, 16], dt, dev),
            zeros_on([1, 2, 0], DType::F32, dev),
            zeros_on([1, 2, 4, 16], dt, dev),
            zeros_on([1, 2, 4, 16], dt, dev),
        );
        let [dq0, dk4, dv4] =
            call_flash_bwd(be.as_ref(), [&q0, &k4, &v4, &q0, &q0, &l0], &fp, [true; 3]).unwrap();
        assert_eq!(dq0.unwrap().len(), 0);
        assert_all_zero(&from_storage_t(dk4.unwrap(), &[1, 2, 4, 16]), "z-q dK");
        assert_all_zero(&from_storage_t(dv4.unwrap(), &[1, 2, 4, 16]), "z-q dV");

        let (qkv0, dq0, dk0, r0) = (
            zeros_on([0, 4, 96], dt, dev),
            zeros_on([0, 2, 4, 16], dt, dev),
            zeros_on([0, 2, 4, 16], dt, dev),
            zeros_on([2, 0, 2, 4], DType::F32, dev),
        );
        let [wq, wk] = [(); 2].map(|_| full_on([16], 1.0, DType::F32, dev));
        let (dqkv, dwq, dwk) = qkv0
            .with_view(|qv| {
                dq0.with_view(|dqv| {
                    dk0.with_view(|dkv| {
                        r0.with_view(|rv| {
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
        assert_eq!(dqkv.unwrap().len(), 0);
        assert_all_zero(&from_storage_t(dwq.unwrap(), &[16]), "dwq");
        assert_all_zero(&from_storage_t(dwk.unwrap(), &[16]), "dwk");
    }
    let (q32, v16, lb) = (
        zeros_on([1, 2, 4, 16], DType::F32, dev),
        zeros_on([1, 2, 4, 16], DType::F16, dev),
        zeros_on([1, 2, 3], DType::F32, dev),
    );
    let fp = flash_params(0.25, false, 0, false, false);
    assert!(matches!(
        q32.with_view(|qv| v16.with_view(|vv| be.flash_attn(qv, qv, vv, &fp))),
        Err(CoreError::DTypeMismatch { expected: DType::F32, got: DType::F16, .. })
    ));
    assert!(matches!(
        call_flash_bwd(be.as_ref(), [&q32, &q32, &q32, &q32, &q32, &lb], &fp, [true, false, false]),
        Err(CoreError::ShapeMismatch { .. })
    ));
}

#[test]
fn flash_attn_large_equal_logits_low_lse_and_fwd_coop_edges() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some(tc) = TcDevs::new() else { return };
    let mut rng = Rng::seed(9191);

    // 1. Large equal logits exact O and LSE (ULP <= 4).
    for &(hd, n, val, bnhd, save_lse) in &[
        (48usize, 1usize, 4000.0f32, false, true),
        (64, 1, 1000.0, false, false),
        (32, 70, 1000.0, true, true),
        (128, 40, 300.0, true, true),
    ] {
        let sc = (hd as f32).powf(-0.5);
        let (qv, kv) = (vec![val; n * hd], vec![val; n * hd]);
        let vv: Vec<f32> =
            (0..n * hd).map(|i| (i % hd) as f32 * 0.125 - 2.0 + ((i / hd) % 3) as f32 * 0.25).collect();
        let (ow, lw) = cpu_flash_ref((&qv, &kv, &vv), (1, 1, n, n, hd), (sc, false, 0, bnhd));
        for (nm, dev, dt, is_tc, tol) in tc.parity_targets(1e-4, 5e-3) {
            let ctx = if dev == tc.dev_tc { &*tc.ctx_tc } else { &*tc.ctx_notc };
            let be = folo_core::backend::backend(dev).unwrap();
            let [qg, kg, vg] = [&qv, &kv, &vv].map(|v| gpu_vec(v.clone(), [1, 1, n, hd], dev, dt));
            let fp = flash_params(sc, false, 0, bnhd, save_lse);
            let kern = match (is_tc, save_lse) {
                (true, true) => "flash_attn_fwd_coop_lse",
                (true, false) => "flash_attn_fwd_coop",
                (false, true) => "flash_attn_fwd_scalar_lse",
                (false, false) => "flash_attn_fwd_scalar",
            };
            let (os, ls) =
                assert_ops(ctx, &[kern], nm, || call_flash_fwd(be.as_ref(), [&qg, &kg, &vg], &fp).unwrap());
            close_st(os, ow.clone(), &if bnhd { [1, n, 1, hd] } else { [1, 1, n, hd] }, tol, nm);
            assert_eq!(ls.is_some(), save_lse);
            if let Some(ls) = ls {
                let ord = |x: f32| {
                    let b = x.to_bits();
                    if b & 0x8000_0000 != 0 { !b } else { b ^ 0x8000_0000 }
                };
                for (&g, &w) in from_storage_t(ls, &[1, 1, n]).to_vec::<f32>().unwrap().iter().zip(&lw) {
                    assert!(g.is_finite() && w.is_finite() && ord(g).abs_diff(ord(w)) <= 4);
                }
            }
        }
    }

    // 2. Low finite LSE (-1.28e38) keeps its gradient.
    let (mut qv, mut kv) = (vec![0.0f32; 32], vec![0.0f32; 64]);
    (qv[0], kv[0], kv[32]) = (1.0, -1.5, -1.5);
    let q = Tensor::from_vec(qv, [1, 1, 1, 32]).unwrap().requires_grad_();
    let k = Tensor::from_vec(kv, [1, 1, 2, 32]).unwrap().requires_grad_();
    let v = Tensor::from_vec(vec![0.25f32; 64], [1, 1, 2, 32]).unwrap().requires_grad_();
    let go = Tensor::from_vec(vec![0.5f32; 32], [1, 1, 1, 32]).unwrap();
    let sc_hi = 2.0f32.powi(126);
    let gr = Tensor::flash_attn(&q, &k, &v, sc_hi, false).unwrap().backward_with(&go).unwrap();
    assert!(f32s(gr.get(&v).unwrap()).iter().all(|&g| g == 0.5));
    for (nm, dev, dt, _, tol) in tc.parity_targets(1e-6, 1e-3) {
        let [qg, kg, vg] = [&q, &k, &v].map(|t| leaf(t, dev, dt));
        let gg = Tensor::flash_attn(&qg, &kg, &vg, sc_hi, false)
            .unwrap()
            .backward_with(&to_dev(&go, dev, dt))
            .unwrap();
        check_grads(&gg, &gr, &[(&qg, &q), (&kg, &k), (&vg, &v)], tol, nm);
    }

    // 3. `fwd_coop` ragged dims, -Inf tiles, and peaked softmax.
    if tc.has_tc() {
        let (dev, ctx, be) = (tc.dev_tc, &*tc.ctx_tc, folo_core::backend::backend(tc.dev_tc).unwrap());
        for &(b, h, nq, nkv, hd, causal, past, bnhd, save_lse) in &[
            (1usize, 2usize, 19usize, 37usize, 16usize, false, 0usize, true, true),
            (16, 4, 65, 131, 32, true, 19, true, true),
            (1, 2, 37, 71, 48, true, 11, false, true),
            (8, 4, 35, 67, 96, false, 0, true, false),
            (2, 4, 37, 69, 128, true, 13, true, true),
        ] {
            let sc = (hd as f32).powf(-0.5);
            let qv = f32s(&Tensor::randn([b, h, nq, hd], 0.0, 0.7, &mut rng));
            let [kv, vv] = [(); 2].map(|_| f32s(&Tensor::randn([b, h, nkv, hd], 0.0, 0.7, &mut rng)));
            let (ow, lw) = cpu_flash_ref((&qv, &kv, &vv), (b, h, nq, nkv, hd), (sc, causal, past, bnhd));
            let (qg, kg, vg) = (
                gpu_vec(qv, [b, h, nq, hd], dev, DType::F16),
                gpu_vec(kv, [b, h, nkv, hd], dev, DType::F16),
                gpu_vec(vv, [b, h, nkv, hd], dev, DType::F16),
            );
            let fp = flash_params(sc, causal, past, bnhd, save_lse);
            let kern = if save_lse { "flash_attn_fwd_coop_lse" } else { "flash_attn_fwd_coop" };
            let (os, ls) = assert_ops(ctx, &[kern], "ragged", || {
                call_flash_fwd(be.as_ref(), [&qg, &kg, &vg], &fp).unwrap()
            });
            close_st(os, ow, &if bnhd { [b, nq, h, hd] } else { [b, h, nq, hd] }, 1e-2, "ragged O");
            if save_lse {
                close_st(ls.unwrap(), lw, &[b, h, nq], 2e-2, "ragged LSE");
            }
        }
        for &(hd, bc) in &[(32usize, 64usize), (64, 32)] {
            let (n, sc) = (3 * bc + 6, (hd as f32).powf(-0.5));
            let mut qv = f32s(&Tensor::randn([1, 1, n, hd], 0.0, 0.5, &mut rng));
            let kv: Vec<f32> = (0..n * hd).map(|i| 0.25 + ((i * 7) % 11) as f32 * 0.05).collect();
            let vv = f32s(&Tensor::randn([1, 1, n, hd], 0.0, 0.7, &mut rng));
            qv[2 * hd..3 * hd].fill(f32::NEG_INFINITY);
            qv[5 * hd] = f32::NAN;
            let (ow, lw) = cpu_flash_ref((&qv, &kv, &vv), (1, 1, n, n, hd), (sc, false, 0, false));
            let [qg, kg, vg] = [qv, kv, vv.clone()].map(|v| gpu_vec(v, [1, 1, n, hd], dev, DType::F16));
            let fp = flash_params(sc, false, 0, false, true);
            let (os, ls) = call_flash_fwd(be.as_ref(), [&qg, &kg, &vg], &fp).unwrap();
            let (og, lg) = (
                f32s(&from_storage_t(os, &[1, 1, n, hd])),
                from_storage_t(ls.unwrap(), &[1, 1, n]).to_vec::<f32>().unwrap(),
            );
            assert!(og[2 * hd..3 * hd].iter().all(|&x| x == 0.0) && lg[2] == f32::NEG_INFINITY);
            assert!(og[5 * hd..6 * hd].iter().all(|x| x.is_nan()) && lg[5].is_nan());
            for &r in &[0usize, 3, n - 1] {
                assert!(lg[r].is_finite() && (lg[r] - lw[r]).abs() <= 2e-2);
                assert!((0..hd).all(|d| {
                    let (g, w) = (og[r * hd + d], ow[r * hd + d]);
                    g.is_finite() && (g - w).abs() <= 1e-2 + 1e-2 * w.abs()
                }));
            }
            let qp: Vec<f32> = (0..16 * hd).map(|i| 0.25 + ((i * 5) % 9) as f32 * 0.05).collect();
            let kb: Vec<f32> = (0..n * hd).map(|i| 0.2 + ((i * 3) % 7) as f32 * 0.05).collect();
            let qmg = gpu_vec(qp.clone(), [1, 1, 16, hd], dev, DType::F16);
            let (mut kc, mut ki) = (kb.clone(), kb);
            kc[..bc * hd].fill(f32::NEG_INFINITY);
            kc[(2 * bc + 1) * hd..(2 * bc + 2) * hd].fill(f32::NEG_INFINITY);
            ki[bc * hd..2 * bc * hd].fill(f32::NEG_INFINITY);
            for (kind, km) in [("carried", kc), ("interior", ki)] {
                let (om, lm) = cpu_flash_ref((&qp, &km, &vv), (1, 1, 16, n, hd), (sc, false, 0, false));
                let kmg = gpu_vec(km, [1, 1, n, hd], dev, DType::F16);
                let (osm, lsm) = assert_ops(ctx, &["flash_attn_fwd_coop_lse"], kind, || {
                    call_flash_fwd(be.as_ref(), [&qmg, &kmg, &vg], &fp).unwrap()
                });
                close_st(osm, om, &[1, 1, 16, hd], 1e-2, kind);
                close_st(lsm.unwrap(), lm, &[1, 1, 16], 2e-2, kind);
            }
        }
        for &(hd, nkv) in &[(32usize, 70usize), (64, 40)] {
            let [qv, kv, vv, _] = peaked_qkv_vecs(16, nkv, hd, 0.0);
            let (ow, lw) = cpu_flash_ref((&qv, &kv, &vv), (1, 1, 16, nkv, hd), (1.0, false, 0, false));
            let (qg, kg, vg) = (
                gpu_vec(qv, [1, 1, 16, hd], dev, DType::F16),
                gpu_vec(kv, [1, 1, nkv, hd], dev, DType::F16),
                gpu_vec(vv, [1, 1, nkv, hd], dev, DType::F16),
            );
            let (os, ls) =
                call_flash_fwd(be.as_ref(), [&qg, &kg, &vg], &flash_params(1.0, false, 0, false, true))
                    .unwrap();
            let (og, lg) = (
                f32s(&from_storage_t(os, &[1, 1, 16, hd])),
                from_storage_t(ls.unwrap(), &[1, 1, 16]).to_vec::<f32>().unwrap(),
            );
            assert!(
                ow[0] > 5e-5
                    && (0..16)
                        .all(|r| (og[r * hd] - ow[0]).abs() <= 0.05 * ow[0] && (lg[r] - lw[r]).abs() <= 1e-5)
            );
        }
    }
}
