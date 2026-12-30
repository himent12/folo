//! Edge-case regression tests for FlashAttention & fused QKV:
//! NaN propagation, causal-masked `Inf` zero-leakage in backward, zero-dim `poison_uninit(true)` fills,
//! backend dtype/shape validation, and `fwd_coop` large-equal-logit `no_fma`, ragged/causal+past, `-Inf`,
//! and peaked-softmax accuracy checks.

use folo_core::backend::QkvNormRopeParams;
use folo_core::rng::Rng;
use folo_core::{DType, Error as CoreError, Tensor};

use super::{
    PoisonGuard, TEST_LOCK, TcDevs, assert_all_zero, assert_nan_pattern_matches, assert_ops, call_flash_bwd,
    call_flash_fwd, check_grads, check_nan_grads, close, f32s, flash_params, float_dtypes, from_storage_t,
    full_on, gpu_vec, leaf, peaked_qkv_vecs, private_dev, to_dev, zeros_on,
};

#[track_caller]
fn close_storage(s: folo_core::Storage, want: Vec<f32>, dims: &[usize], tol: f32, lbl: &str) {
    close(&from_storage_t(s, dims), &Tensor::from_vec(want, dims).unwrap(), tol, lbl);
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

        for (causal, inject_k0) in [(false, false), (false, true), (true, false), (true, true)] {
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
            let o_rv = f32s(&o_ref);
            let nan_slice = if inject_k0 { &o_rv[..n * hd] } else { &o_rv[row_bad * hd..(row_bad + 1) * hd] };
            assert!(nan_slice.iter().all(|x| x.is_nan()));

            for (name, dev, dt, is_tc, tol) in tc.parity_targets(5e-4, 3e-2) {
                if is_tc && !hd.is_multiple_of(16) {
                    continue;
                }
                let tag = format!("NaN({name} hd={hd} c={causal} k0={inject_k0})");
                let (qg, kg, vg, gog) = (
                    leaf(&q_c, dev, dt),
                    leaf(&k_c, dev, dt),
                    leaf(&v_cpu, dev, dt),
                    to_dev(&go_cpu, dev, dt),
                );

                let be = folo_core::backend::backend(dev).unwrap();
                let fp = flash_params(scale, causal, 0, false, true);
                let (os, ls) = call_flash_fwd(be.as_ref(), [&qg, &kg, &vg], &fp).unwrap();
                let lse_v = from_storage_t(ls.unwrap(), &[b, h, n]).to_vec::<f32>().unwrap();
                let _ = from_storage_t(os, &[b, h, n, hd]);
                if inject_k0 {
                    assert!(lse_v[..n].iter().all(|x| x.is_nan()), "{tag} LSE head0");
                } else {
                    assert!(lse_v[row_bad].is_nan() && lse_v[0].is_finite(), "{tag} LSE row");
                }
                assert!(lse_v[n..].iter().all(|x| x.is_finite()), "{tag} LSE head1");

                let og = Tensor::flash_attn(&qg, &kg, &vg, scale, causal).unwrap();
                assert_nan_pattern_matches(&og, &o_ref, tol, tol, &format!("{tag} O"));
                let gg = og.backward_with(&gog).unwrap();
                check_nan_grads(&gg, &gr_ref, &[(&qg, &q_c), (&kg, &k_c), (&vg, &vc)], tol, &tag);
                let flag = zeros_on([1], DType::U32, dev);
                assert!(
                    gg.get(&qg)
                        .unwrap()
                        .detach()
                        .to_dtype(DType::F32)
                        .unwrap()
                        .unscale_check_(1.0, &flag)
                        .unwrap()
                );
                assert_ne!(flag.to_vec::<u32>().unwrap()[0], 0);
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
        let [q_c, k_c, v_c] = std::array::from_fn(|_| Tensor::randn([b, h, n, hd], 0.0, 0.7, &mut rng));
        let go_c = Tensor::randn([b, h, n, hd], 0.0, 0.5, &mut rng);
        let mut v_inf_v = v_c.to_vec::<f32>().unwrap();
        v_inf_v[(n - 1) * hd..n * hd].fill(f32::INFINITY);
        let v_inf_c = Tensor::from_vec(v_inf_v, [b, h, n, hd]).unwrap();
        let mut go_inf_v = go_c.to_vec::<f32>().unwrap();
        go_inf_v[..hd].fill(f32::INFINITY);
        let go_inf_c = Tensor::from_vec(go_inf_v, [b, h, n, hd]).unwrap();

        let fp = flash_params(scale, true, 0, false, true);
        for (name, dev, dt, is_tc, tol) in tc.parity_targets(1e-4, 2e-2) {
            if is_tc && !hd.is_multiple_of(16) {
                continue;
            }
            let tag = format!("causal_inf({name} hd={hd})");
            let be = folo_core::backend::backend(dev).unwrap();
            let [qg, kg, vg, gog] = [&q_c, &k_c, &v_c, &go_c].map(|t| to_dev(t, dev, dt));
            let (os, ls) = call_flash_fwd(be.as_ref(), [&qg, &kg, &vg], &fp).unwrap();
            let (og, lse) = (from_storage_t(os, &[b, h, n, hd]), from_storage_t(ls.unwrap(), &[b, h, n]));
            let bwd = |v: &Tensor, go: &Tensor, need| {
                call_flash_bwd(be.as_ref(), [&qg, &kg, v, &og, go, &lse], &fp, need).unwrap()
            };
            let to_t = |data: Option<_>| from_storage_t(data.unwrap(), &[b, h, n, hd]);
            let [dq, dk, dv] = bwd(&vg, &gog, [true; 3]).map(to_t);
            let check_rows = |got, want: &Tensor, start, nm| {
                let rows = |t: &Tensor| t.narrow(1, 0, 1).unwrap().narrow(2, start, n - 1).unwrap();
                close(&rows(&to_t(got)), &rows(want), tol, &format!("{tag} {nm}"));
            };
            let [dq_inf, _, _] = bwd(&to_dev(&v_inf_c, dev, dt), &gog, [true, false, false]);
            check_rows(dq_inf, &dq, 0, "dQ");
            let [_, dk_inf, dv_inf] = bwd(&vg, &to_dev(&go_inf_c, dev, dt), [false, true, true]);
            check_rows(dk_inf, &dk, 1, "dK");
            check_rows(dv_inf, &dv, 1, "dV");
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
        let (o_t, l_t) = (from_storage_t(os, &[1, 2, 4, 16]), from_storage_t(ls.unwrap(), &[1, 2, 4]));
        assert_all_zero(&o_t, "flash zero-kv O");
        assert!(l_t.to_vec::<f32>().unwrap().iter().all(|&x| x == f32::NEG_INFINITY));
        let [dq_s, dk_s, dv_s] =
            call_flash_bwd(be.as_ref(), [&q, &k0, &v0, &o_t, &o_t, &l_t], &fp, [true; 3]).unwrap();
        assert_all_zero(&from_storage_t(dq_s.unwrap(), &[1, 2, 4, 16]), "flash zero-kv dQ");
        assert_eq!((dk_s.unwrap().len(), dv_s.unwrap().len()), (0, 0));

        let (q0, l0, k4, v4) = (
            zeros_on([1, 2, 0, 16], dt, dev),
            zeros_on([1, 2, 0], DType::F32, dev),
            zeros_on([1, 2, 4, 16], dt, dev),
            zeros_on([1, 2, 4, 16], dt, dev),
        );
        let [dq0_s, dk4_s, dv4_s] =
            call_flash_bwd(be.as_ref(), [&q0, &k4, &v4, &q0, &q0, &l0], &fp, [true; 3]).unwrap();
        assert_eq!(dq0_s.unwrap().len(), 0);
        assert_all_zero(&from_storage_t(dk4_s.unwrap(), &[1, 2, 4, 16]), "flash zero-q dK");
        assert_all_zero(&from_storage_t(dv4_s.unwrap(), &[1, 2, 4, 16]), "flash zero-q dV");

        let (qkv0, dq0, dk0, rstd0) = (
            zeros_on([0, 4, 96], dt, dev),
            zeros_on([0, 2, 4, 16], dt, dev),
            zeros_on([0, 2, 4, 16], dt, dev),
            zeros_on([2, 0, 2, 4], DType::F32, dev),
        );
        let (wq, wk) = (full_on([16], 1.0, DType::F32, dev), full_on([16], 1.0, DType::F32, dev));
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
        assert_all_zero(&from_storage_t(dwq_s.unwrap(), &[16]), "qkv zero-b dwq");
        assert_all_zero(&from_storage_t(dwk_s.unwrap(), &[16]), "qkv zero-b dwk");
    }
    let (q32, v16, lse_bad) = (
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
        call_flash_bwd(be.as_ref(), [&q32, &q32, &q32, &q32, &q32, &lse_bad], &fp, [true, false, false]),
        Err(CoreError::ShapeMismatch { .. })
    ));
}

fn cpu_flash_ref(
    (q, k, v): (&[f32], &[f32], &[f32]),
    (b, h, nq, nkv, hd): (usize, usize, usize, usize, usize),
    (scale, causal, past, bnhd): (f32, bool, usize, bool),
) -> (Vec<f32>, Vec<f32>) {
    let (mut o, mut lse) = (vec![0.0f32; b * h * nq * hd], vec![f32::NEG_INFINITY; b * h * nq]);
    for (bi, hi) in (0..b).flat_map(|bi| (0..h).map(move |hi| (bi, hi))) {
        let bh = bi * h + hi;
        for qi in 0..nq {
            let (q_off, max_k) = ((bh * nq + qi) * hd, if causal { (past + qi + 1).min(nkv) } else { nkv });
            let (mut scores, mut m, mut any_nan) = (Vec::with_capacity(max_k), f32::NEG_INFINITY, false);
            for ki in 0..max_k {
                let k_off = (bh * nkv + ki) * hd;
                let sv = (0..hd).map(|d| q[q_off + d] * k[k_off + d]).sum::<f32>() * scale;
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
                let v_off = (bh * nkv + ki) * hd;
                (0..hd).for_each(|d| acc[d] += p * v[v_off + d]);
            }
            let (l_idx, o_off) = (bh * nq + qi, if bnhd { ((bi * nq + qi) * h + hi) * hd } else { q_off });
            if l == 0.0 {
                lse[l_idx] = f32::NEG_INFINITY;
                o[o_off..o_off + hd].fill(0.0);
            } else {
                lse[l_idx] = m + l.ln();
                let inv = 1.0 / l;
                (0..hd).for_each(|d| o[o_off + d] = acc[d] * inv);
            }
        }
    }
    (o, lse)
}

#[test]
fn flash_attn_large_equal_logits_exact_o_and_lse() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some(tc) = TcDevs::new() else { return };

    for &(label, hd, n, val, bnhd, save_lse) in &[
        ("hd48_n1_1000_lse", 48usize, 1usize, 1000.0f32, false, true),
        ("hd48_n1_4000_lse", 48, 1, 4000.0, false, true),
        ("hd48_n64_1000_bnhd", 48, 64, 1000.0, true, true),
        ("hd64_n1_1000_nolse", 64, 1, 1000.0, false, false),
        ("hd64_n64_1000_lse", 64, 64, 1000.0, false, true),
        ("hd32_n70_1000_bc64", 32, 70, 1000.0, true, true),
        ("hd128_n1_300_lse", 128, 1, 300.0, false, true),
        ("hd128_n40_300_lse", 128, 40, 300.0, true, true),
    ] {
        let scale = (hd as f32).powf(-0.5);
        let (q_v, k_v) = (vec![val; n * hd], vec![val; n * hd]);
        let v_v: Vec<f32> =
            (0..n * hd).map(|i| ((i % hd) as f32) * 0.125 - 2.0 + ((i / hd) % 3) as f32 * 0.25).collect();
        let (o_want, lse_want) = cpu_flash_ref((&q_v, &k_v, &v_v), (1, 1, n, n, hd), (scale, false, 0, bnhd));
        for (name, dev, dt, is_tc, tol) in tc.parity_targets(1e-4, 5e-3) {
            let label = format!("{label} ({name})");
            let ctx = if dev == tc.dev_tc { &tc.ctx_tc } else { &tc.ctx_notc };
            let be = folo_core::backend::backend(dev).unwrap();
            let [qg, kg, vg] = [&q_v, &k_v, &v_v].map(|v| gpu_vec(v.clone(), [1, 1, n, hd], dev, dt));
            let fp = flash_params(scale, false, 0, bnhd, save_lse);
            let kern = match (is_tc, save_lse) {
                (true, true) => "flash_attn_fwd_coop_lse",
                (true, false) => "flash_attn_fwd_coop",
                (false, true) => "flash_attn_fwd_scalar_lse",
                (false, false) => "flash_attn_fwd_scalar",
            };
            let (os, ls) = assert_ops(ctx, &[kern], &label, || {
                call_flash_fwd(be.as_ref(), [&qg, &kg, &vg], &fp).unwrap()
            });
            let o_dims = if bnhd { [1, n, 1, hd] } else { [1, 1, n, hd] };
            close_storage(os, o_want.clone(), &o_dims, tol, &format!("{label} O"));

            assert_eq!(ls.is_some(), save_lse);
            let Some(ls) = ls else { continue };
            let lse_got = from_storage_t(ls, &[1, 1, n]).to_vec::<f32>().unwrap();
            let to_ord = |x: f32| {
                let b = x.to_bits();
                if b & 0x8000_0000 != 0 { !b } else { b ^ 0x8000_0000 }
            };
            for (qi, (&g, &w)) in lse_got.iter().zip(&lse_want).enumerate() {
                assert!(
                    g.is_finite() && w.is_finite() && to_ord(g).abs_diff(to_ord(w)) <= 4,
                    "{label} LSE[{qi}]: {g} vs {w}"
                );
            }
        }
    }
}

/// CPU and GPU agree that every finite LSE belongs to a live row, however low it is.
#[test]
fn flash_attn_low_finite_lse_keeps_its_gradient() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some(tc) = TcDevs::new() else { return };
    let (hd, scale) = (32usize, 2.0f32.powi(126));
    let mut q_v = vec![0.0f32; hd];
    q_v[0] = 1.0;
    let mut k_v = vec![0.0f32; 2 * hd];
    (k_v[0], k_v[hd]) = (-1.5, -1.5); // Both logits are -1.28e38.
    let q = Tensor::from_vec(q_v, [1, 1, 1, hd]).unwrap().requires_grad_();
    let k = Tensor::from_vec(k_v, [1, 1, 2, hd]).unwrap().requires_grad_();
    let v = Tensor::from_vec(vec![0.25f32; 2 * hd], [1, 1, 2, hd]).unwrap().requires_grad_();
    let go = Tensor::from_vec(vec![0.5f32; hd], [1, 1, 1, hd]).unwrap();
    let gr = Tensor::flash_attn(&q, &k, &v, scale, false).unwrap().backward_with(&go).unwrap();
    assert!(f32s(gr.get(&v).unwrap()).iter().all(|&g| g == 0.5));
    for (name, dev, dt, _, tol) in tc.parity_targets(1e-6, 1e-3) {
        let [qg, kg, vg] = [&q, &k, &v].map(|t| leaf(t, dev, dt));
        let og = Tensor::flash_attn(&qg, &kg, &vg, scale, false).unwrap();
        let gg = og.backward_with(&to_dev(&go, dev, dt)).unwrap();
        check_grads(&gg, &gr, &[(&qg, &q), (&kg, &k), (&vg, &v)], tol, &format!("low LSE ({name})"));
    }
}

#[test]
fn flash_attn_fwd_coop_ragged_dims_causal_past_and_edges() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some(tc) = TcDevs::new() else { return };
    if !tc.has_tc() {
        return;
    }
    let (dev, ctx, be, mut rng) =
        (tc.dev_tc, &tc.ctx_tc, folo_core::backend::backend(tc.dev_tc).unwrap(), Rng::seed(9191));

    // 1. All supported head_dims {16, 32, 48, 64, 96, 128} across ragged dims, BR/BC, causal+past, out_bnhd, save_lse.
    for &(b, h, nq, nkv, hd, causal, past, bnhd, save_lse) in &[
        (1usize, 2usize, 19usize, 37usize, 16usize, false, 0usize, true, true),
        (1, 2, 37, 71, 32, false, 0, true, false),
        (16, 4, 65, 131, 32, true, 19, true, true),
        (1, 2, 37, 71, 48, true, 11, false, true),
        (16, 4, 65, 71, 64, true, 6, true, true),
        (8, 4, 35, 67, 96, false, 0, true, false),
        (2, 4, 37, 69, 128, true, 13, true, true),
    ] {
        let scale = (hd as f32).powf(-0.5);
        let q_v = Tensor::randn([b, h, nq, hd], 0.0, 0.7, &mut rng).to_vec::<f32>().unwrap();
        let k_v = Tensor::randn([b, h, nkv, hd], 0.0, 0.7, &mut rng).to_vec::<f32>().unwrap();
        let v_v = Tensor::randn([b, h, nkv, hd], 0.0, 0.7, &mut rng).to_vec::<f32>().unwrap();
        let (o_want, lse_want) =
            cpu_flash_ref((&q_v, &k_v, &v_v), (b, h, nq, nkv, hd), (scale, causal, past, bnhd));
        let (qg, kg, vg) = (
            gpu_vec(q_v, [b, h, nq, hd], dev, DType::F16),
            gpu_vec(k_v, [b, h, nkv, hd], dev, DType::F16),
            gpu_vec(v_v, [b, h, nkv, hd], dev, DType::F16),
        );
        let fp = flash_params(scale, causal, past, bnhd, save_lse);
        let tag = format!("ragged b={b} h={h} {nq}x{nkv} hd={hd}");
        let kern = if save_lse { "flash_attn_fwd_coop_lse" } else { "flash_attn_fwd_coop" };
        let (os, ls) =
            assert_ops(ctx, &[kern], &tag, || call_flash_fwd(be.as_ref(), [&qg, &kg, &vg], &fp).unwrap());
        let o_dims = if bnhd { [b, nq, h, hd] } else { [b, h, nq, hd] };
        close_storage(os, o_want, &o_dims, 1e-2, &format!("{tag} O"));
        if save_lse {
            close_storage(ls.unwrap(), lse_want, &[b, h, nq], 2e-2, &format!("{tag} LSE"));
        }
    }

    // 2. All -Inf logits row, NaN row isolation, carried/interior -Inf tiles.
    for &(hd, bc) in &[(32usize, 64usize), (64, 32)] {
        let (n, scale) = (3 * bc + 6, (hd as f32).powf(-0.5));
        let mut q_v = Tensor::randn([1, 1, n, hd], 0.0, 0.5, &mut rng).to_vec::<f32>().unwrap();
        let k_v: Vec<f32> = (0..n * hd).map(|i| 0.25 + ((i * 7) % 11) as f32 * 0.05).collect();
        let v_v = Tensor::randn([1, 1, n, hd], 0.0, 0.7, &mut rng).to_vec::<f32>().unwrap();
        q_v[2 * hd..3 * hd].fill(f32::NEG_INFINITY);
        q_v[5 * hd] = f32::NAN;
        let (o_want, lse_want) =
            cpu_flash_ref((&q_v, &k_v, &v_v), (1, 1, n, n, hd), (scale, false, 0, false));
        let [qg, kg, vg] = [q_v, k_v, v_v.clone()].map(|v| gpu_vec(v, [1, 1, n, hd], dev, DType::F16));
        let fp = flash_params(scale, false, 0, false, true);
        let (os, ls) = call_flash_fwd(be.as_ref(), [&qg, &kg, &vg], &fp).unwrap();
        let (o_got, lse_got) = (
            f32s(&from_storage_t(os, &[1, 1, n, hd])),
            from_storage_t(ls.unwrap(), &[1, 1, n]).to_vec::<f32>().unwrap(),
        );
        assert!(o_got[2 * hd..3 * hd].iter().all(|&x| x == 0.0) && lse_got[2] == f32::NEG_INFINITY);
        assert!(o_got[5 * hd..6 * hd].iter().all(|x| x.is_nan()) && lse_got[5].is_nan());
        for &r in &[0usize, 1, 3, 6, n - 1] {
            assert!(lse_got[r].is_finite() && (lse_got[r] - lse_want[r]).abs() <= 2e-2);
            for d in 0..hd {
                let (g, w) = (o_got[r * hd + d], o_want[r * hd + d]);
                assert!(g.is_finite() && (g - w).abs() <= 1e-2 + 1e-2 * w.abs());
            }
        }

        let q_pos: Vec<f32> = (0..16 * hd).map(|i| 0.25 + ((i * 5) % 9) as f32 * 0.05).collect();
        let k_base: Vec<f32> = (0..n * hd).map(|i| 0.2 + ((i * 3) % 7) as f32 * 0.05).collect();
        let qmg = gpu_vec(q_pos.clone(), [1, 1, 16, hd], dev, DType::F16);
        let (mut k_car, mut k_int) = (k_base.clone(), k_base);
        k_car[..bc * hd].fill(f32::NEG_INFINITY);
        k_car[(2 * bc + 1) * hd..(2 * bc + 2) * hd].fill(f32::NEG_INFINITY);
        k_int[bc * hd..2 * bc * hd].fill(f32::NEG_INFINITY);
        for (kind, k_mix) in [("carried_neginf", k_car), ("interior_neginf", k_int)] {
            let (o_mw, lse_mw) =
                cpu_flash_ref((&q_pos, &k_mix, &v_v), (1, 1, 16, n, hd), (scale, false, 0, false));
            let kmg = gpu_vec(k_mix, [1, 1, n, hd], dev, DType::F16);
            let (osm, lsm) = assert_ops(ctx, &["flash_attn_fwd_coop_lse"], kind, || {
                call_flash_fwd(be.as_ref(), [&qmg, &kmg, &vg], &fp).unwrap()
            });
            close_storage(osm, o_mw, &[1, 1, 16, hd], 1e-2, &format!("{kind} O"));
            close_storage(lsm.unwrap(), lse_mw, &[1, 1, 16], 2e-2, &format!("{kind} LSE"));
        }
    }

    // 3. Peaked softmax forward accuracy.
    for &(hd, nkv) in &[(32usize, 70usize), (64, 40)] {
        let nq = 16usize;
        let (q_v, k_v, v_v, _) = peaked_qkv_vecs(nq, nkv, hd, 0.0);
        let (o_want, lse_want) =
            cpu_flash_ref((&q_v, &k_v, &v_v), (1, 1, nq, nkv, hd), (1.0, false, 0, false));
        let (qg, kg, vg) = (
            gpu_vec(q_v, [1, 1, nq, hd], dev, DType::F16),
            gpu_vec(k_v, [1, 1, nkv, hd], dev, DType::F16),
            gpu_vec(v_v, [1, 1, nkv, hd], dev, DType::F16),
        );
        let fp = flash_params(1.0, false, 0, false, true);
        let (os, ls) = call_flash_fwd(be.as_ref(), [&qg, &kg, &vg], &fp).unwrap();
        let (o_got, lse_got) = (
            f32s(&from_storage_t(os, &[1, 1, nq, hd])),
            from_storage_t(ls.unwrap(), &[1, 1, nq]).to_vec::<f32>().unwrap(),
        );
        assert!(o_want[0] > 5e-5);
        for r in 0..nq {
            assert!(
                (o_got[r * hd] - o_want[0]).abs() <= 0.05 * o_want[0]
                    && (lse_got[r] - lse_want[r]).abs() <= 1e-5
            );
        }
    }
}

/// The running maximum of a row climbs and falls by many units from one key tile to the next, and a `NaN` that
/// only the last tile holds still reaches every row that attends to it.
#[test]
fn flash_attn_running_max_and_late_nan() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some(tc) = TcDevs::new() else { return };
    let mut rng = Rng::seed(9191);

    for &(b, h, n, hd, causal) in
        &[(2usize, 2usize, 150usize, 64usize, false), (1, 2, 139, 32, true), (1, 2, 170, 128, false)]
    {
        let (scale, dims) = ((hd as f32).powf(-0.5), [b, h, n, hd]);
        let [q_c, k_c, v_c] = [(); 3].map(|_| Tensor::randn(dims, 0.0, 0.7, &mut rng));
        let go_c = Tensor::randn(dims, 0.0, 0.5, &mut rng);
        let mut k_v = f32s(&k_c);
        for (row, vals) in k_v.chunks_exact_mut(hd).enumerate() {
            let gain = [0.1, 8.0, 0.5, 12.0, 0.2, 3.0][row % n / 32];
            vals.iter_mut().for_each(|x| *x *= gain);
        }
        let (q_v, v_v) = (f32s(&q_c), f32s(&v_c));
        let (q_c, v_c) = (q_c.requires_grad_(), v_c.requires_grad_());
        let k_c = Tensor::from_vec(k_v.clone(), dims).unwrap().requires_grad_();
        let o_ref = Tensor::flash_attn(&q_c, &k_c, &v_c, scale, causal).unwrap();
        let gr = o_ref.backward_with(&go_c).unwrap();
        let bad_key = n - 2;
        let mut k_nan = k_v.clone();
        k_nan[bad_key * hd + 3] = f32::NAN;

        for (name, dev, dt, _, tol) in tc.parity_targets(1e-3, 5e-2) {
            let tag = format!("running max ({name} n={n} hd={hd} causal={causal})");
            let [qg, kg, vg] = [&q_c, &k_c, &v_c].map(|t| leaf(t, dev, dt));
            let og = Tensor::flash_attn(&qg, &kg, &vg, scale, causal).unwrap();
            close(&og, &o_ref, tol, &format!("{tag} O"));
            let gg = og.backward_with(&to_dev(&go_c, dev, dt)).unwrap();
            check_grads(&gg, &gr, &[(&qg, &q_c), (&kg, &k_c), (&vg, &v_c)], tol, &tag);

            let be = folo_core::backend::backend(dev).unwrap();
            let fp = flash_params(scale, causal, 0, false, true);
            for (k, late_nan) in [(&k_v, false), (&k_nan, true)] {
                let kt = gpu_vec(k.clone(), dims, dev, dt);
                let (o_want, lse_want) =
                    cpu_flash_ref((&q_v, k, &v_v), (b, h, n, n, hd), (scale, causal, 0, false));
                let (os, ls) = call_flash_fwd(be.as_ref(), [&qg, &kt, &vg], &fp).unwrap();
                let (o, lse) = (from_storage_t(os, &dims), from_storage_t(ls.unwrap(), &[b, h, n]));
                let tag = format!("{tag} late NaN={late_nan}");
                let o_want = Tensor::from_vec(o_want, dims).unwrap();
                let lse_want = Tensor::from_vec(lse_want, [b, h, n]).unwrap();
                assert_nan_pattern_matches(&o, &o_want, tol, tol, &format!("{tag} O"));
                assert_nan_pattern_matches(&lse, &lse_want, tol, tol, &format!("{tag} LSE"));
                let nans = f32s(&lse).iter().filter(|x| x.is_nan()).count();
                assert_eq!(
                    nans,
                    if !late_nan {
                        0
                    } else if causal {
                        n - bad_key
                    } else {
                        n
                    },
                    "{tag}"
                );
            }
        }
    }
}

/// A key at `-Inf` weighs nothing, so it adds no gradient. The queries that pad the last tile (`n % 32 != 0`) meet
/// it as `-Inf * 0 = NaN` scores, which must not count either.
#[test]
fn flash_attn_neg_inf_key_keeps_dk_dv_finite() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some(tc) = TcDevs::new() else { return };
    let mut rng = Rng::seed(4711);

    for &(n, hd, causal) in &[(40usize, 64usize, false), (75, 32, true), (45, 48, false)] {
        let (h, scale, bad_key) = (2usize, (hd as f32).powf(-0.5), 5usize);
        let dims = [1, h, n, hd];
        let [q, k, v, go] = [0.7, 0.7, 0.7, 0.5].map(|std| f32s(&Tensor::randn(dims, 0.0, std, &mut rng)));
        let q: Vec<f32> = q.iter().map(|x| x.abs() + 0.01).collect(); // So `q . k` is `-Inf`, not `NaN`.
        let mut k = k;
        k[bad_key * hd..(bad_key + 1) * hd].fill(f32::NEG_INFINITY);

        for (name, dev, dt, _, _) in tc.parity_targets(0.0, 0.0) {
            let tag = format!("-Inf key ({name} n={n} hd={hd} causal={causal})");
            let be = folo_core::backend::backend(dev).unwrap();
            let fp = flash_params(scale, causal, 0, false, true);
            let [qg, kg, vg, gg] = [&q, &k, &v, &go].map(|x| gpu_vec(x.clone(), dims, dev, dt));
            let (os, ls) = call_flash_fwd(be.as_ref(), [&qg, &kg, &vg], &fp).unwrap();
            let (o, lse) = (from_storage_t(os, &dims), from_storage_t(ls.unwrap(), &[1, h, n]));
            assert!(f32s(&o).iter().chain(&f32s(&lse)).all(|x| x.is_finite()), "{tag} O and LSE");
            let need = [false, true, true];
            let [_, dk, dv] = call_flash_bwd(be.as_ref(), [&qg, &kg, &vg, &o, &gg, &lse], &fp, need).unwrap();
            for (nm, g) in [("dK", dk), ("dV", dv)] {
                let g = f32s(&from_storage_t(g.unwrap(), &dims));
                assert!(g.iter().all(|x| x.is_finite()) && g.iter().any(|&x| x != 0.0), "{tag} {nm}");
                assert!(
                    g[bad_key * hd..(bad_key + 1) * hd].iter().all(|&x| x == 0.0),
                    "{tag} {nm} of the key"
                );
            }
        }
    }
}
