//! Edge-case regression tests for FlashAttention & fused QKV:
//! NaN propagation, causal-masked `Inf` zero-leakage in backward, zero-dim `poison_uninit(true)` fills,
//! and backend dtype/shape validation.

use folo_core::backend::{Backend, FlashAttnParams, QkvNormRopeParams};
use folo_core::rng::Rng;
use folo_core::{DType, Error as CoreError, Shape, Storage, Tensor};

use super::{
    PoisonGuard, TEST_LOCK, TcDevs, assert_close, assert_nan_pattern_matches, f32s, leaf, private_dev,
    to_dev, zeros_on,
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
