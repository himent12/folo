//! Edge-case regression tests for FlashAttention & fused QKV:
//! - NaN propagation (Q[row] and K[0], causal & non-causal, F32 / F16 non-TC / F16 TC / gen),
//! - Causal-masked `Inf` zero-leakage in backward (`V[k_future] = +Inf`, `dO[q_early] = +Inf`),
//! - Zero-dimension & absent-grad output fills under `poison_uninit(true)`, plus backend validation errors.

use folo_core::backend::{FlashAttnParams, QkvNormRopeParams};
use folo_core::rng::Rng;
use folo_core::{DType, Device, Error as CoreError, Shape, Tensor};
use folo_gpu::GpuOptions;

use super::{TEST_LOCK, assert_close, f32s, private_dev, private_dev_opts};

struct PoisonGuard;
impl PoisonGuard {
    fn on() -> Self {
        folo_gpu::poison_uninit(true);
        Self
    }
}
impl Drop for PoisonGuard {
    fn drop(&mut self) {
        folo_gpu::poison_uninit(false);
    }
}

fn assert_nan_pattern_matches(got: &Tensor, want: &Tensor, atol: f32, rtol: f32, label: &str) {
    assert_eq!(got.dims(), want.dims(), "{label}: shape mismatch");
    let (g, w) = (f32s(got), f32s(want));
    for (i, (&a, &b)) in g.iter().zip(&w).enumerate() {
        if b.is_nan() {
            assert!(a.is_nan(), "{label}[{i}]: expected NaN, got {a}");
        } else {
            assert!(
                a.is_finite() && (a - b).abs() <= atol + rtol * b.abs(),
                "{label}[{i}]: got {a}, want {b} (atol={atol}, rtol={rtol})"
            );
        }
    }
}

#[test]
fn flash_attn_nan_propagation_f32_f16_tc_and_nontc() {
    let _lk = TEST_LOCK.read().unwrap();
    let tc_opts = GpuOptions { tensor_cores: true, ..GpuOptions::from_env() };
    let Some((dev_tc, ctx_tc)) = private_dev_opts(26, tc_opts) else { return };
    let Some((dev_notc, ctx_notc)) = private_dev(27) else { return };
    ctx_notc.set_tensor_cores(false);
    let has_f16 = ctx_tc.caps().shader_f16;
    let has_tc = ctx_tc.tensor_cores();
    let mut rng = Rng::seed(6060);

    // Cover both tiled/coop (hd=32, n=20 > 16) and general streaming (hd=10, n=8) kernels.
    for &(n, hd) in &[(20usize, 32usize), (8, 10)] {
        let (b, h, scale) = (1usize, 2usize, (hd as f32).powf(-0.5));
        let q_base = Tensor::randn([b, h, n, hd], 0.0, 0.7, &mut rng).to_vec::<f32>().unwrap();
        let k_base = Tensor::randn([b, h, n, hd], 0.0, 0.7, &mut rng).to_vec::<f32>().unwrap();
        let v_cpu = Tensor::randn([b, h, n, hd], 0.0, 0.7, &mut rng);
        let go_cpu = Tensor::randn([b, h, n, hd], 0.0, 0.5, &mut rng);

        for causal in [false, true] {
            for inject_k0 in [false, true] {
                let mut q_v = q_base.clone();
                let mut k_v = k_base.clone();
                let row_bad = 3usize;
                if inject_k0 {
                    k_v[0] = f32::NAN;
                } else {
                    q_v[row_bad * hd] = f32::NAN;
                }
                let q_cpu = Tensor::from_vec(q_v, [b, h, n, hd]).unwrap().requires_grad_();
                let k_cpu = Tensor::from_vec(k_v, [b, h, n, hd]).unwrap().requires_grad_();
                let vc = v_cpu.detach().requires_grad_();
                let o_ref = Tensor::flash_attn(&q_cpu, &k_cpu, &vc, scale, causal).unwrap();
                let gr_ref = o_ref.backward_with(&go_cpu).unwrap();

                // Verify CPU baseline actually produced the expected NaNs.
                let o_ref_v = f32s(&o_ref);
                if inject_k0 {
                    assert!(o_ref_v[..n * hd].iter().all(|x| x.is_nan()));
                } else {
                    assert!(o_ref_v[row_bad * hd..(row_bad + 1) * hd].iter().all(|x| x.is_nan()));
                }

                let mut targets: Vec<(&str, Device, DType, bool, f32)> =
                    vec![("F32", dev_tc, DType::F32, false, 5e-4)];
                if has_f16 {
                    targets.push(("F16 non-TC", dev_notc, DType::F16, false, 3e-2));
                }
                if has_tc && hd.is_multiple_of(16) {
                    targets.push(("F16 TC", dev_tc, DType::F16, true, 3e-2));
                }

                for (name, dev, dt, is_tc, tol) in targets {
                    let tag = format!("NaN({name} hd={hd} causal={causal} k0={inject_k0})");
                    let qg = q_cpu.detach().to_device(dev).unwrap().to_dtype(dt).unwrap().requires_grad_();
                    let kg = k_cpu.detach().to_device(dev).unwrap().to_dtype(dt).unwrap().requires_grad_();
                    let vg = v_cpu.detach().to_device(dev).unwrap().to_dtype(dt).unwrap().requires_grad_();
                    let gog = go_cpu.to_device(dev).unwrap().to_dtype(dt).unwrap();

                    // Direct Backend::flash_attn check to verify LSE NaN propagation too.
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
                        assert!(lse_v[..n].iter().all(|x| x.is_nan()), "{tag} LSE head0 should be NaN");
                    } else {
                        assert!(lse_v[row_bad].is_nan(), "{tag} LSE[row_bad] should be NaN");
                        assert!(lse_v[0].is_finite(), "{tag} LSE[0] should stay finite");
                    }
                    assert!(lse_v[n..].iter().all(|x| x.is_finite()), "{tag} LSE head1 should stay finite");

                    // End-to-end forward + backward parity with CPU NaN pattern.
                    let og = Tensor::flash_attn(&qg, &kg, &vg, scale, causal).unwrap();
                    assert_nan_pattern_matches(&og, &o_ref, tol, tol, &format!("{tag} O"));
                    let gg = og.backward_with(&gog).unwrap();
                    let dq_g = gg.get(&qg).unwrap();
                    let dk_g = gg.get(&kg).unwrap();
                    let dv_g = gg.get(&vg).unwrap();
                    assert_nan_pattern_matches(
                        dq_g,
                        gr_ref.get(&q_cpu).unwrap(),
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
                        // In `bwd_dkv_coop`, `dS^T @ Q` executes as a 16x16 MMA over a shared `Qs` tile:
                        // rows `k <= row_bad` must be NaN, rows in later k-blocks (`k >= 16`) and head 1 must
                        // remain finite & accurate, while `row_bad < k < 16` at the NaN column `d == 0` hits
                        // IEEE `0.0 * NaN = NaN` (matching standard GEMM `dS^T @ Q`).
                        let (g, w) = (f32s(dk_g), f32s(gr_ref.get(&k_cpu).unwrap()));
                        for (i, (&a, &b_v)) in g.iter().zip(&w).enumerate() {
                            let head = i / (n * hd);
                            let rem = i % (n * hd);
                            let (k_row, d) = (rem / hd, rem % hd);
                            if b_v.is_nan() {
                                assert!(a.is_nan(), "{tag} dK[{i}]: expected NaN, got {a}");
                            } else if head == 0 && k_row > row_bad && k_row < 16 && d == 0 {
                                assert!(
                                    a.is_nan() || (a - b_v).abs() <= tol + tol * b_v.abs(),
                                    "{tag} dK[{i}]: unexpected {a} vs {b_v}"
                                );
                            } else {
                                assert!(
                                    a.is_finite() && (a - b_v).abs() <= tol + tol * b_v.abs(),
                                    "{tag} dK[{i}] (h={head} k={k_row} d={d}): got {a}, want {b_v}"
                                );
                            }
                        }
                    } else {
                        assert_nan_pattern_matches(
                            dk_g,
                            gr_ref.get(&k_cpu).unwrap(),
                            tol,
                            tol,
                            &format!("{tag} dK"),
                        );
                    }

                    // Verify GradScaler::unscale_check reliably flags the propagated NaN in dQ/dK/dV.
                    let flag = Tensor::zeros_with([1], DType::U32, dev).unwrap();
                    let dq32 = dq_g.detach().to_dtype(DType::F32).unwrap();
                    assert!(dq32.unscale_check_(1.0, &flag).unwrap());
                    assert_ne!(flag.to_vec::<u32>().unwrap()[0], 0, "{tag}: unscale_check missed NaN in dQ");
                }
            }
        }
    }
}

#[test]
fn flash_attn_causal_masked_inf_no_leakage() {
    let _lk = TEST_LOCK.read().unwrap();
    let tc_opts = GpuOptions { tensor_cores: true, ..GpuOptions::from_env() };
    let Some((dev_tc, ctx_tc)) = private_dev_opts(28, tc_opts) else { return };
    let Some((dev_notc, ctx_notc)) = private_dev(29) else { return };
    ctx_notc.set_tensor_cores(false);
    let has_f16 = ctx_tc.caps().shader_f16;
    let has_tc = ctx_tc.tensor_cores();
    let mut rng = Rng::seed(7070);

    for &(n, hd) in &[(20usize, 32usize), (8, 10)] {
        let (b, h, scale) = (1usize, 2usize, (hd as f32).powf(-0.5));
        let q_cpu = Tensor::randn([b, h, n, hd], 0.0, 0.7, &mut rng);
        let k_cpu = Tensor::randn([b, h, n, hd], 0.0, 0.7, &mut rng);
        let v_cpu = Tensor::randn([b, h, n, hd], 0.0, 0.7, &mut rng);
        let go_cpu = Tensor::randn([b, h, n, hd], 0.0, 0.5, &mut rng);

        // Positive finite values in O[0,0,0] and dO[0,0,0] so setting dO[0,0,0] = +Inf yields D[0,0,0] = +Inf.
        let mut v_inf_vec = v_cpu.to_vec::<f32>().unwrap();
        v_inf_vec[(n - 1) * hd..n * hd].fill(f32::INFINITY);
        let v_inf_cpu = Tensor::from_vec(v_inf_vec, [b, h, n, hd]).unwrap();

        let mut go_inf_vec = go_cpu.to_vec::<f32>().unwrap();
        go_inf_vec[..hd].fill(f32::INFINITY);
        let go_inf_cpu = Tensor::from_vec(go_inf_vec, [b, h, n, hd]).unwrap();

        let mut targets: Vec<(&str, Device, DType, bool, f32)> =
            vec![("F32", dev_tc, DType::F32, false, 1e-4)];
        if has_f16 {
            targets.push(("F16 non-TC", dev_notc, DType::F16, false, 2e-2));
        }
        if has_tc && hd.is_multiple_of(16) {
            targets.push(("F16 TC", dev_tc, DType::F16, true, 2e-2));
        }

        let fp = FlashAttnParams { scale, causal: true, past_len: 0, out_bnhd: false, save_lse: true };
        for (name, dev, dt, is_tc, tol) in targets {
            let tag = format!("causal_inf({name} hd={hd})");
            let be = folo_core::backend::backend(dev).unwrap();
            let qg = q_cpu.to_device(dev).unwrap().to_dtype(dt).unwrap();
            let kg = k_cpu.to_device(dev).unwrap().to_dtype(dt).unwrap();
            let vg = v_cpu.to_device(dev).unwrap().to_dtype(dt).unwrap();
            let gog = go_cpu.to_device(dev).unwrap().to_dtype(dt).unwrap();

            // Clean forward + backward baseline on the same device & dtype.
            let (os, ls) = qg
                .with_view(|qv| kg.with_view(|kv| vg.with_view(|vv| be.flash_attn(qv, kv, vv, &fp))))
                .unwrap();
            let og = Tensor::from_storage(os, Shape::new(&[b, h, n, hd])).unwrap();
            let lse = Tensor::from_storage(ls.unwrap(), Shape::new(&[b, h, n])).unwrap();
            let [dq_s, dk_s, dv_s] = qg
                .with_view(|qv| {
                    kg.with_view(|kv| {
                        vg.with_view(|vv| {
                            og.with_view(|ov| {
                                gog.with_view(|gv| {
                                    lse.with_view(|lv| {
                                        be.flash_attn_backward(qv, kv, vv, ov, gv, lv, &fp, [true; 3])
                                    })
                                })
                            })
                        })
                    })
                })
                .unwrap();
            let dq_ref = Tensor::from_storage(dq_s.unwrap(), Shape::new(&[b, h, n, hd])).unwrap();
            let dk_ref = Tensor::from_storage(dk_s.unwrap(), Shape::new(&[b, h, n, hd])).unwrap();
            let dv_ref = Tensor::from_storage(dv_s.unwrap(), Shape::new(&[b, h, n, hd])).unwrap();

            // 1. Masked future V[0, 0, n-1, :] = +Inf must NOT leak into dQ[0, 0, 0..n-1, :].
            let v_inf_g = v_inf_cpu.to_device(dev).unwrap().to_dtype(dt).unwrap();
            let [dq_inf_s, _, _] = qg
                .with_view(|qv| {
                    kg.with_view(|kv| {
                        v_inf_g.with_view(|vv| {
                            og.with_view(|ov| {
                                gog.with_view(|gv| {
                                    lse.with_view(|lv| {
                                        be.flash_attn_backward(
                                            qv,
                                            kv,
                                            vv,
                                            ov,
                                            gv,
                                            lv,
                                            &fp,
                                            [true, false, false],
                                        )
                                    })
                                })
                            })
                        })
                    })
                })
                .unwrap();
            let dq_inf = Tensor::from_storage(dq_inf_s.unwrap(), Shape::new(&[b, h, n, hd])).unwrap();
            assert_close(
                &dq_inf.narrow(1, 0, 1).unwrap().narrow(2, 0, n - 1).unwrap(),
                &dq_ref.narrow(1, 0, 1).unwrap().narrow(2, 0, n - 1).unwrap(),
                tol,
                tol,
                &format!("{tag} dQ[0..n-1] vs V[n-1]=Inf"),
            );

            // 2. Masked earlier dO[0, 0, 0, :] = +Inf must NOT leak into dK[0, 0, 1..n, :] (or scalar dV).
            let go_inf_g = go_inf_cpu.to_device(dev).unwrap().to_dtype(dt).unwrap();
            let need_dkv = [false, true, !is_tc];
            let [_, dk_inf_s, dv_inf_s] = qg
                .with_view(|qv| {
                    kg.with_view(|kv| {
                        vg.with_view(|vv| {
                            og.with_view(|ov| {
                                go_inf_g.with_view(|gv| {
                                    lse.with_view(|lv| {
                                        be.flash_attn_backward(qv, kv, vv, ov, gv, lv, &fp, need_dkv)
                                    })
                                })
                            })
                        })
                    })
                })
                .unwrap();
            let dk_inf = Tensor::from_storage(dk_inf_s.unwrap(), Shape::new(&[b, h, n, hd])).unwrap();
            assert_close(
                &dk_inf.narrow(1, 0, 1).unwrap().narrow(2, 1, n - 1).unwrap(),
                &dk_ref.narrow(1, 0, 1).unwrap().narrow(2, 1, n - 1).unwrap(),
                tol,
                tol,
                &format!("{tag} dK[1..n] vs dO[0]=Inf"),
            );
            if !is_tc {
                let dv_inf = Tensor::from_storage(dv_inf_s.unwrap(), Shape::new(&[b, h, n, hd])).unwrap();
                assert_close(
                    &dv_inf.narrow(1, 0, 1).unwrap().narrow(2, 1, n - 1).unwrap(),
                    &dv_ref.narrow(1, 0, 1).unwrap().narrow(2, 1, n - 1).unwrap(),
                    tol,
                    tol,
                    &format!("{tag} dV[1..n] vs dO[0]=Inf"),
                );
            }
        }
    }
}

#[test]
fn zero_dim_poison_uninit_fills_and_backend_validation() {
    let _lk = TEST_LOCK.write().unwrap();
    let _poison = PoisonGuard::on();
    let Some((dev, ctx)) = private_dev(30) else { return };
    let be = folo_core::backend::backend(dev).unwrap();
    let dts: Vec<DType> = if ctx.caps().shader_f16 { vec![DType::F32, DType::F16] } else { vec![DType::F32] };

    for dt in dts {
        // 1. Backend::flash_attn with q_elems > 0, n_kv == 0 -> o == 0.0, lse == -inf (never poisoned NaN).
        let q = Tensor::zeros_with([1, 2, 4, 16], dt, dev).unwrap();
        let k0 = Tensor::zeros_with([1, 2, 0, 16], dt, dev).unwrap();
        let v0 = Tensor::zeros_with([1, 2, 0, 16], dt, dev).unwrap();
        let fp = FlashAttnParams { scale: 0.25, causal: true, past_len: 0, out_bnhd: false, save_lse: true };
        let (os, ls) =
            q.with_view(|qv| k0.with_view(|kv| v0.with_view(|vv| be.flash_attn(qv, kv, vv, &fp)))).unwrap();
        let o_t = Tensor::from_storage(os, Shape::new(&[1, 2, 4, 16])).unwrap();
        let l_t = Tensor::from_storage(ls.unwrap(), Shape::new(&[1, 2, 4])).unwrap();
        assert!(f32s(&o_t).iter().all(|&x| x == 0.0), "{dt:?}: n_kv=0 o was not zero-filled");
        assert!(
            l_t.to_vec::<f32>().unwrap().iter().all(|&x| x == f32::NEG_INFINITY),
            "{dt:?}: n_kv=0 lse was not -inf-filled"
        );

        // 2. Backend::flash_attn_backward with n_q > 0, n_kv == 0 -> dq == 0.0.
        let [dq_s, dk_s, dv_s] = q
            .with_view(|qv| {
                k0.with_view(|kv| {
                    v0.with_view(|vv| {
                        o_t.with_view(|ov| {
                            l_t.with_view(|lv| be.flash_attn_backward(qv, kv, vv, ov, ov, lv, &fp, [true; 3]))
                        })
                    })
                })
            })
            .unwrap();
        let dq_t = Tensor::from_storage(dq_s.unwrap(), Shape::new(&[1, 2, 4, 16])).unwrap();
        assert!(f32s(&dq_t).iter().all(|&x| x == 0.0), "{dt:?}: n_kv=0 dq was not zero-filled");
        assert_eq!(dk_s.unwrap().len(), 0);
        assert_eq!(dv_s.unwrap().len(), 0);

        // 3. Backend::flash_attn_backward with n_q == 0, n_kv > 0 -> dk == 0.0, dv == 0.0.
        let q0 = Tensor::zeros_with([1, 2, 0, 16], dt, dev).unwrap();
        let l0 = Tensor::zeros_with([1, 2, 0], DType::F32, dev).unwrap();
        let k4 = Tensor::zeros_with([1, 2, 4, 16], dt, dev).unwrap();
        let v4 = Tensor::zeros_with([1, 2, 4, 16], dt, dev).unwrap();
        let [dq0_s, dk4_s, dv4_s] = q0
            .with_view(|qv| {
                k4.with_view(|kv| {
                    v4.with_view(|vv| {
                        l0.with_view(|lv| be.flash_attn_backward(qv, kv, vv, qv, qv, lv, &fp, [true; 3]))
                    })
                })
            })
            .unwrap();
        assert_eq!(dq0_s.unwrap().len(), 0);
        let dk4 = Tensor::from_storage(dk4_s.unwrap(), Shape::new(&[1, 2, 4, 16])).unwrap();
        let dv4 = Tensor::from_storage(dv4_s.unwrap(), Shape::new(&[1, 2, 4, 16])).unwrap();
        assert!(f32s(&dk4).iter().all(|&x| x == 0.0), "{dt:?}: n_q=0 dk was not zero-filled");
        assert!(f32s(&dv4).iter().all(|&x| x == 0.0), "{dt:?}: n_q=0 dv was not zero-filled");

        // 4. Backend::qkv_qk_norm_rope2d_backward with qkv_elems == 0, dw_q/dw_k requested -> zero-filled.
        let qkv0 = Tensor::zeros_with([0, 4, 3 * 2 * 16], dt, dev).unwrap();
        let dq0 = Tensor::zeros_with([0, 2, 4, 16], dt, dev).unwrap();
        let dk0 = Tensor::zeros_with([0, 2, 4, 16], dt, dev).unwrap();
        let rstd0 = Tensor::zeros_with([2, 0, 2, 4], DType::F32, dev).unwrap();
        let wq = Tensor::ones([16]).to_device(dev).unwrap();
        let wk = Tensor::ones([16]).to_device(dev).unwrap();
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
                                        [true, true, true],
                                    )
                                })
                            })
                        })
                    })
                })
            })
            .unwrap();
        assert_eq!(dqkv_s.unwrap().len(), 0);
        let dwq_t = Tensor::from_storage(dwq_s.unwrap(), Shape::new(&[16])).unwrap();
        let dwk_t = Tensor::from_storage(dwk_s.unwrap(), Shape::new(&[16])).unwrap();
        assert!(f32s(&dwq_t).iter().all(|&x| x == 0.0), "{dt:?}: qkv=0 dw_q was not zero-filled");
        assert!(f32s(&dwk_t).iter().all(|&x| x == 0.0), "{dt:?}: qkv=0 dw_k was not zero-filled");
    }

    // 5. Accurate DTypeMismatch & ShapeMismatch validation in GpuBackend.
    let q32 = Tensor::zeros_with([1, 2, 4, 16], DType::F32, dev).unwrap();
    let v16 = Tensor::zeros_with([1, 2, 4, 16], DType::F16, dev).unwrap();
    let fp = FlashAttnParams { scale: 0.25, causal: false, past_len: 0, out_bnhd: false, save_lse: false };
    let err_v = q32.with_view(|qv| v16.with_view(|vv| be.flash_attn(qv, qv, vv, &fp))).unwrap_err();
    assert!(
        matches!(err_v, CoreError::DTypeMismatch { expected: DType::F32, got: DType::F16, .. }),
        "expected DTypeMismatch reporting v's F16 dtype, got {err_v:?}"
    );
    let lse_bad = Tensor::zeros_with([1, 2, 3], DType::F32, dev).unwrap();
    let err_lse = q32
        .with_view(|qv| {
            lse_bad.with_view(|lv| be.flash_attn_backward(qv, qv, qv, qv, qv, lv, &fp, [true, false, false]))
        })
        .unwrap_err();
    assert!(matches!(err_lse, CoreError::ShapeMismatch { .. }), "expected ShapeMismatch, got {err_lse:?}");
}
