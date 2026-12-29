use super::*;
use crate::DType;
use crate::cpu::poison_uninit;
use crate::cpu::test_support::{assert_tensor_same, to_f32, with_threads_no_grad};
use crate::ops::qkv_bwd_composite_for_test;
use crate::rng::Rng;
use crate::testing::{GradCheck, grad_check_with};

fn to_f32_any(t: &Tensor) -> Vec<f32> {
    if t.dtype() == DType::F32 {
        to_f32(t)
    } else {
        crate::with_no_grad(|| to_f32(&t.to_dtype(DType::F32).unwrap()))
    }
}

fn make_tables(gh: usize, gw: usize, q: usize, rng: &mut Rng) -> (Tensor, Tensor, Tensor, Tensor) {
    let (th, tw) = (Tensor::randn([gh, q], 0.0, 1.0, rng), Tensor::randn([gw, q], 0.0, 1.0, rng));
    (th.cos().unwrap(), th.sin().unwrap(), tw.cos().unwrap(), tw.sin().unwrap())
}

type RefRope<'a> = (&'a [f32], &'a [f32], &'a [f32], &'a [f32], usize);

#[allow(clippy::too_many_arguments)]
fn rope2d_scalar_ref(
    x: &[f32],
    ch: &[f32],
    sh: &[f32],
    cw: &[f32],
    sw: &[f32],
    b: usize,
    heads: usize,
    gh: usize,
    gw: usize,
    d: usize,
    inverse: bool,
) -> Vec<f32> {
    let (q, plane) = (d / 4, gh * gw * d);
    let mut out = vec![0.0f32; x.len()];
    for p in 0..b * heads {
        for yi in 0..gh {
            for xi in 0..gw {
                let off = p * plane + (yi * gw + xi) * d;
                for j in 0..q {
                    let (a, bv, c) = (x[off + j], x[off + q + j], ch[yi * q + j]);
                    let s = if inverse { -sh[yi * q + j] } else { sh[yi * q + j] };
                    out[off + j] = a * c - bv * s;
                    out[off + q + j] = a * s + bv * c;
                    let (a, bv, c) = (x[off + 2 * q + j], x[off + 3 * q + j], cw[xi * q + j]);
                    let s = if inverse { -sw[xi * q + j] } else { sw[xi * q + j] };
                    out[off + 2 * q + j] = a * c - bv * s;
                    out[off + 3 * q + j] = a * s + bv * c;
                }
            }
        }
    }
    out
}

fn rms_rstd_ref(xs: &[f32], eps: f32) -> (f32, f32, f32) {
    let (mut sq, mut amax) = (0.0f32, 0.0f32);
    for &v in xs {
        sq += v * v;
        amax = amax.max(v.abs());
    }
    let (ms, eps_sqrt) = (sq / (xs.len() as f32), eps.sqrt());
    if !sq.is_nan() && (sq.is_infinite() || (ms < 1e-30 && eps < 1e-30)) && amax > 0.0 && amax.is_finite() {
        let s = amax.max(eps_sqrt) as f64;
        let usq: f64 = xs.iter().map(|&v| ((v as f64) / s).powi(2)).sum();
        let es = (eps_sqrt as f64) / s;
        let inv_rms_s = (1.0 / (usq / (xs.len() as f64) + es * es).sqrt()) as f32;
        return (((inv_rms_s as f64) / s) as f32, (1.0 / s) as f32, inv_rms_s);
    }
    (1.0 / (ms + eps).sqrt(), 0.0, 0.0)
}

#[allow(clippy::too_many_arguments)]
fn qkv_scalar_ref(
    xs: &[f32],
    b: usize,
    n: usize,
    h: usize,
    hd: usize,
    qk_norm: bool,
    wq: Option<&[f32]>,
    wk: Option<&[f32]>,
    eps_q: f32,
    eps_k: f32,
    rope: Option<RefRope<'_>>,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let (d, m, q_dim) = (h * hd, b * h * n, hd / 4);
    let (mut qo, mut ko, mut vo, mut rstd) =
        (vec![0.0; m * hd], vec![0.0; m * hd], vec![0.0; m * hd], vec![0.0; 2 * m]);
    for idx in 0..m {
        let (bi, hi, ni) = (idx / (h * n), idx / n % h, idx % n);
        let row = (bi * n + ni) * (3 * d);
        let qs = &xs[row + hi * hd..row + (hi + 1) * hd];
        let ks = &xs[row + d + hi * hd..row + d + (hi + 1) * hd];
        let vs = &xs[row + 2 * d + hi * hd..row + 2 * d + (hi + 1) * hd];
        let qd = &mut qo[idx * hd..(idx + 1) * hd];
        let kd = &mut ko[idx * hd..(idx + 1) * hd];
        vo[idx * hd..(idx + 1) * hd].copy_from_slice(vs);
        if qk_norm {
            let ((rq, siq, iq), (rk, sik, ik)) = (rms_rstd_ref(qs, eps_q), rms_rstd_ref(ks, eps_k));
            rstd[idx] = rq;
            rstd[m + idx] = rk;
            for j in 0..hd {
                let xhq = if siq == 0.0 { qs[j] * rq } else { (qs[j] * siq) * iq };
                let xhk = if sik == 0.0 { ks[j] * rk } else { (ks[j] * sik) * ik };
                qd[j] = wq.map_or(xhq, |w| xhq * w[j]);
                kd[j] = wk.map_or(xhk, |w| xhk * w[j]);
            }
        } else {
            qd.copy_from_slice(qs);
            kd.copy_from_slice(ks);
        }
        if let Some((ch, sh, cw, sw, gw)) = rope {
            let (yi, xi) = (ni / gw, ni % gw);
            for s_out in [qd, kd] {
                for j in 0..q_dim {
                    let (a, bv, c, s) = (s_out[j], s_out[q_dim + j], ch[yi * q_dim + j], sh[yi * q_dim + j]);
                    (s_out[j], s_out[q_dim + j]) = (a * c - bv * s, a * s + bv * c);
                    let (a, bv, c, s) =
                        (s_out[2 * q_dim + j], s_out[3 * q_dim + j], cw[xi * q_dim + j], sw[xi * q_dim + j]);
                    (s_out[2 * q_dim + j], s_out[3 * q_dim + j]) = (a * c - bv * s, a * s + bv * c);
                }
            }
        }
    }
    (qo, ko, vo, rstd)
}

fn assert_slice_close(got: &[f32], want: &[f32], tol: f32, tag: &str) {
    assert_eq!(got.len(), want.len(), "{tag}: len");
    for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
        if b.is_nan() {
            assert!(a.is_nan(), "{tag}[{i}]: expected NaN, got {a}");
        } else if b.is_infinite() {
            assert_eq!(a.to_bits(), b.to_bits(), "{tag}[{i}]: {a} vs {b}");
        } else {
            let err = (a - b).abs();
            assert!(err <= tol + tol * b.abs(), "{tag}[{i}]: {a} vs {b} (err={err}, tol={tol})");
        }
    }
}

#[test]
fn rope2d_bitwise_parity_all_widths_layouts_and_special_values() -> Result<()> {
    let mut rng = Rng::seed(9001);
    for &(b, heads, gh, gw, d) in &[
        (1usize, 1usize, 3usize, 5usize, 4usize),
        (1, 1, 17, 19, 12),
        (1, 1, 7, 9, 28),   // q = 7: hits 4-wide SSE + 3-scalar tail
        (1, 1, 64, 32, 64), // parallel with b=1, heads=1 (>= ROPE_PAR_MIN)
        (1, 4, 16, 16, 48),
        (2, 3, 15, 17, 64),
        (1, 2, 16, 16, 80),
        (1, 2, 16, 16, 96),
        (1, 2, 16, 16, 128),
    ] {
        let x = Tensor::randn([b, heads, gh * gw, d], 0.0, 1.3, &mut rng);
        let (ch, sh, cw, sw) = make_tables(gh, gw, d / 4, &mut rng);
        let (xv, chv, shv, cwv, swv) = (to_f32(&x), to_f32(&ch), to_f32(&sh), to_f32(&cw), to_f32(&sw));
        for inverse in [false, true] {
            let want = rope2d_scalar_ref(&xv, &chv, &shv, &cwv, &swv, b, heads, gh, gw, d, inverse);
            for threads in [1usize, 4] {
                with_threads_no_grad(threads, || -> Result<()> {
                    let got = to_f32(&rope2d_cpu(&x, &ch, &sh, &cw, &sw, inverse)?);
                    assert_eq!(got.len(), want.len());
                    for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                        assert_eq!(
                            g.to_bits(),
                            w.to_bits(),
                            "rope2d inv={inverse} t={threads} d={d} [{i}]: {g} vs {w}"
                        );
                    }
                    Ok(())
                })?;
            }
        }
    }

    // Genuine non-contiguous (non-singleton transpose + broadcast tables + strided F16) and special values.
    let (b, heads, gh, gw, d) = (2usize, 3usize, 16usize, 16usize, 64usize);
    let mut vals: Vec<f32> =
        (0..b * (gh * gw) * heads * d).map(|i| ((i % 29) as f32 - 14.0) * 0.25).collect();
    vals[0] = -0.0;
    vals[1] = 0.0;
    vals[7] = f32::INFINITY;
    vals[19] = f32::NEG_INFINITY;
    vals[33] = f32::NAN;
    let x_strided = Tensor::from_vec(vals, [b, gh * gw, heads, d])?.transpose(1, 2)?;
    assert!(!x_strided.is_contiguous());

    let (ch_b, sh_b, cw_b, sw_b) = make_tables(18, 18, 16, &mut rng);
    // Cast to F16 FIRST, then narrow/transpose/broadcast so F16 views stay genuinely strided!
    let ch16 = ch_b.to_dtype(DType::F16)?.narrow(0, 1, 1)?.broadcast_to([gh, 16])?;
    let sh16 = sh_b.to_dtype(DType::F16)?.narrow(0, 1, gh)?;
    let cw16 = cw_b.transpose(0, 1)?.contiguous()?.to_dtype(DType::F16)?.transpose(0, 1)?.narrow(0, 2, gw)?;
    let sw16 = sw_b.to_dtype(DType::F16)?.narrow(0, 2, gw)?;
    assert!(!ch16.is_contiguous() && !cw16.is_contiguous());

    let want = rope2d_scalar_ref(
        &to_f32_any(&x_strided),
        &to_f32_any(&ch16),
        &to_f32_any(&sh16),
        &to_f32_any(&cw16),
        &to_f32_any(&sw16),
        b,
        heads,
        gh,
        gw,
        d,
        true,
    );
    let got = to_f32(&rope2d_cpu(&x_strided, &ch16, &sh16, &cw16, &sw16, true)?);
    for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
        if w.is_nan() {
            assert!(g.is_nan(), "special[{i}]: expected NaN, got {g}");
        } else {
            assert_eq!(g.to_bits(), w.to_bits(), "special[{i}]: {g} vs {w}");
        }
    }

    // Internal driver also supports strided F16 primary `x` (public `Tensor::rope2d` currently checks F32
    // CPU activations via `check_float` while accepting F16 RoPE tables).
    let x16_strided =
        Tensor::randn([2, 16, 3, 32], 0.0, 1.0, &mut rng).to_dtype(DType::F16)?.transpose(1, 2)?;
    assert!(!x16_strided.is_contiguous());
    let (ch32, sh32, cw32, sw32) = make_tables(4, 4, 8, &mut rng);
    let y16 = rope2d_cpu(&x16_strided, &ch32, &sh32, &cw32, &sw32, false)?;
    assert_eq!(y16.dtype(), DType::F16);
    let y32_ref = rope2d_cpu(&x16_strided.to_dtype(DType::F32)?, &ch32, &sh32, &cw32, &sw32, false)?
        .to_dtype(DType::F16)?;
    assert_eq!(to_f32_any(&y16), to_f32_any(&y32_ref));

    // Overflowing broadcast shapes — including wrap-to-zero products (`(1 << (BITS-2)) * 4 == 0 mod 2^BITS`) —
    // must fail cleanly through BOTH public APIs instead of wrapping to empty tensors or overflowing bounds.
    let wrap_zero = 1usize << (usize::BITS - 2);
    let huge_rope = Tensor::zeros([1, 1, 1, 4]).broadcast_to([wrap_zero, 1, 1, 4])?;
    let (ch1, sh1, cw1, sw1) = make_tables(1, 1, 1, &mut rng);
    assert!(huge_rope.rope2d(&ch1, &sh1, &cw1, &sw1).is_err());
    let huge_qkv = Tensor::zeros([1, 1, 12]).broadcast_to([wrap_zero, 1, 12])?;
    assert!(huge_qkv.qkv_qk_norm_rope2d(1, false, None, None, 1e-6, 1e-6, None).is_err());
    let huge_empty = Tensor::zeros([1, 1, 0, 4]).broadcast_to([wrap_zero, 4, 0, 4])?;
    assert!(checked_f32_len(huge_empty.dims(), "rope2d", huge_empty.shape()).is_err());
    Ok(())
}

#[test]
fn qkv_forward_parity_all_modes_widths_extremes_and_grad_invariance() -> Result<()> {
    let mut rng = Rng::seed(9002);
    for &(b, h, gh, gw, hd) in &[
        (1usize, 1usize, 3usize, 4usize, 4usize),
        (2, 3, 4, 5, 12),
        (1, 2, 5, 6, 28), // q = 7: hits 4-wide + 3-scalar tail inside QKV
        (1, 4, 8, 8, 32),
        (1, 4, 16, 16, 48),
        (2, 4, 16, 16, 64),
        (1, 12, 8, 8, 64), // H > 8 head-blocking path
        (1, 2, 16, 16, 96),
        (1, 2, 16, 16, 128),
        (1, 2, 4, 4, 260), // hd > 256 and non-multiple-of-8
    ] {
        let (n, d) = (gh * gw, h * hd);
        let qkv = Tensor::randn([b, n, 3 * d], 0.0, 1.1, &mut rng);
        let wq = Tensor::randn([hd], 1.0, 0.25, &mut rng);
        let wk = Tensor::randn([hd], 1.0, 0.25, &mut rng);
        let (ch, sh, cw, sw) = make_tables(gh, gw, hd / 4, &mut rng);
        let (qv, wqv, wkv) = (to_f32(&qkv), to_f32(&wq), to_f32(&wk));
        let (chv, shv, cwv, swv) = (to_f32(&ch), to_f32(&sh), to_f32(&cw), to_f32(&sw));

        for (qk_norm, use_w, use_rope, save_rstd) in [
            (false, false, false, false),
            (false, false, true, false),
            (true, false, false, true),
            (true, true, false, false),
            (true, false, true, true),
            (true, true, true, true),
            (true, true, true, false),
        ] {
            let p = QkvCpuParams {
                b,
                n,
                h,
                hd,
                qk_norm,
                w_q: (qk_norm && use_w).then_some(&wq),
                w_k: (qk_norm && use_w).then_some(&wk),
                eps_q: 1e-6,
                eps_k: 2e-6,
                rope2d: use_rope.then_some((&ch, &sh, &cw, &sw, gh, gw)),
            };
            let wq_s = (qk_norm && use_w).then_some(&wqv[..]);
            let wk_s = (qk_norm && use_w).then_some(&wkv[..]);
            let r_s = use_rope.then_some((&chv[..], &shv[..], &cwv[..], &swv[..], gw));
            let (rq, rk, rv, rr) = qkv_scalar_ref(&qv, b, n, h, hd, qk_norm, wq_s, wk_s, 1e-6, 2e-6, r_s);

            let (gq, gk, gv, gr) = qkv_qk_norm_rope2d_cpu(&qkv, &p, save_rstd)?;
            let tag = format!("b={b},h={h},hd={hd},norm={qk_norm},w={use_w},rope={use_rope},sr={save_rstd}");
            assert_slice_close(&to_f32(&gq), &rq, 1e-5, &format!("{tag}:Q"));
            assert_slice_close(&to_f32(&gk), &rk, 1e-5, &format!("{tag}:K"));
            assert_eq!(
                to_f32(&gv).iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                rv.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            if qk_norm && save_rstd {
                assert_slice_close(&to_f32(gr.as_ref().unwrap()), &rr, 1e-5, &format!("{tag}:rstd"));
            } else {
                assert!(gr.is_none());
            }

            // Bit-exact invariance between grad-enabled / save_rstd=true and no_grad / save_rstd=false.
            let (gq_ng, gk_ng, gv_ng, _) = crate::with_no_grad(|| qkv_qk_norm_rope2d_cpu(&qkv, &p, false))?;
            assert_tensor_same(&gq, &gq_ng, &format!("{tag}:Q_ng"));
            assert_tensor_same(&gk, &gk_ng, &format!("{tag}:K_ng"));
            assert_tensor_same(&gv, &gv_ng, &format!("{tag}:V_ng"));
        }
    }

    // Non-multiple-of-4 `hd = 13` with `rope2d = None` plus strided & broadcast F16 QKV forward.
    let (b, h, n, hd) = (2, 3, 17, 13);
    let d = h * hd;
    let qkv13 = Tensor::randn([b, n, 3 * d + 5], 0.0, 1.0, &mut rng).narrow(2, 2, 3 * d)?;
    assert!(!qkv13.is_contiguous());
    let wq13 = Tensor::randn([hd], 1.0, 0.2, &mut rng);
    let p13 = QkvCpuParams {
        b,
        n,
        h,
        hd,
        qk_norm: true,
        w_q: Some(&wq13),
        w_k: None,
        eps_q: 1e-6,
        eps_k: 1e-6,
        rope2d: None,
    };
    let (rq, rk, rv, rr) =
        qkv_scalar_ref(&to_f32(&qkv13), b, n, h, hd, true, Some(&to_f32(&wq13)), None, 1e-6, 1e-6, None);
    let (gq, gk, gv, gr) = qkv_qk_norm_rope2d_cpu(&qkv13, &p13, true)?;
    assert_slice_close(&to_f32(&gq), &rq, 1e-5, "hd13 Q");
    assert_slice_close(&to_f32(&gk), &rk, 1e-5, "hd13 K");
    assert_slice_close(&to_f32(&gv), &rv, 0.0, "hd13 V");
    assert_slice_close(&to_f32(gr.as_ref().unwrap()), &rr, 1e-5, "hd13 rstd");

    // Genuine strided F16 QKV forward.
    let qkv16_s = Tensor::randn([2, 16, 3 * 2 * 16 + 4], 0.0, 0.9, &mut rng).to_dtype(DType::F16)?.narrow(
        2,
        1,
        3 * 2 * 16,
    )?;
    assert!(!qkv16_s.is_contiguous());
    let (ch4, sh4, cw4, sw4) = make_tables(4, 4, 4, &mut rng);
    let p16 = QkvCpuParams {
        b: 2,
        n: 16,
        h: 2,
        hd: 16,
        qk_norm: true,
        w_q: None,
        w_k: None,
        eps_q: 1e-5,
        eps_k: 1e-5,
        rope2d: Some((&ch4, &sh4, &cw4, &sw4, 4, 4)),
    };
    let (q16, k16, v16, _) = qkv_qk_norm_rope2d_cpu(&qkv16_s, &p16, false)?;
    let (q32, k32, v32, _) = qkv_qk_norm_rope2d_cpu(&qkv16_s.to_dtype(DType::F32)?, &p16, false)?;
    assert_eq!((q16.dtype(), k16.dtype(), v16.dtype()), (DType::F16, DType::F16, DType::F16));
    assert_slice_close(&to_f32_any(&q16), &to_f32(&q32), 2e-3, "f16 strided Q");
    assert_slice_close(&to_f32_any(&k16), &to_f32(&k32), 2e-3, "f16 strided K");
    assert_slice_close(&to_f32_any(&v16), &to_f32(&v32), 2e-3, "f16 strided V");

    // Extreme-magnitude (overflow 1e20, underflow 1e-20 with eps=0, zeros, NaN, ±Inf) across hd=32, 48, 64.
    for hd in [32usize, 48, 64] {
        let (b, h, gh, gw) = (1, 1, 2, 4);
        let (n, d) = (gh * gw, h * hd);
        let mut data = vec![0.0f32; b * n * 3 * d];
        let scales = [1e20f32, 1e-20, 0.0, 1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1e20];
        for (ni, &sc) in scales.iter().enumerate() {
            let row = ni * 3 * d;
            for j in 0..hd {
                let sign = if j % 2 == 0 { 1.0 } else { -0.5 };
                data[row + j] = if ni == 4 && j > 0 {
                    1.0
                } else if (ni == 5 || ni == 6) && j > 0 {
                    2.0
                } else {
                    sc * sign
                };
                data[row + d + j] = sc * sign;
                data[row + 2 * d + j] = j as f32;
            }
        }
        let qkv = Tensor::from_vec(data.clone(), [b, n, 3 * d])?;
        let wq = Tensor::randn([hd], 1.0, 0.1, &mut rng);
        let (ch, sh, cw, sw) = make_tables(gh, gw, hd / 4, &mut rng);
        let p = QkvCpuParams {
            b,
            n,
            h,
            hd,
            qk_norm: true,
            w_q: Some(&wq),
            w_k: None,
            eps_q: 0.0,
            eps_k: 0.0,
            rope2d: Some((&ch, &sh, &cw, &sw, gh, gw)),
        };
        let (rq, rk, rv, rr) = qkv_scalar_ref(
            &data,
            b,
            n,
            h,
            hd,
            true,
            Some(&to_f32(&wq)),
            None,
            0.0,
            0.0,
            Some((&to_f32(&ch), &to_f32(&sh), &to_f32(&cw), &to_f32(&sw), gw)),
        );
        let (gq, gk, gv, gr) = qkv_qk_norm_rope2d_cpu(&qkv, &p, true)?;
        assert_slice_close(&to_f32(&gq), &rq, 1e-5, &format!("extreme hd={hd} Q"));
        assert_slice_close(&to_f32(&gk), &rk, 1e-5, &format!("extreme hd={hd} K"));
        assert_slice_close(&to_f32(&gv), &rv, 0.0, &format!("extreme hd={hd} V"));
        assert_slice_close(&to_f32(gr.as_ref().unwrap()), &rr, 1e-5, &format!("extreme hd={hd} rstd"));
    }
    Ok(())
}

#[test]
fn qkv_backward_matches_composite_across_shapes_partial_grads_and_f16() -> Result<()> {
    let mut rng = Rng::seed(9003);
    for &(b, h, gh, gw, hd) in &[
        (1usize, 2usize, 3usize, 4usize, 4usize),
        (2, 3, 4, 5, 12),
        (1, 4, 16, 16, 48), // parallel n_blocks > 1
        (2, 4, 16, 16, 64), // parallel n_blocks > 1
        (1, 2, 16, 16, 128),
        (1, 2, 8, 8, 260), // hd > 256 + non-multiple-of-8 + parallel n_blocks > 1
        (1, 2, 4, 4, 288), // hd > 256 serial
    ] {
        let (n, d) = (gh * gw, h * hd);
        let qkv = Tensor::randn([b, n, 3 * d], 0.0, 1.0, &mut rng);
        let wq = Tensor::randn([hd], 1.0, 0.25, &mut rng);
        let wk = Tensor::randn([hd], 1.0, 0.25, &mut rng);
        let (ch, sh, cw, sw) = make_tables(gh, gw, hd / 4, &mut rng);
        let [dq, dk, dv] = [0, 1, 2].map(|_| Tensor::randn([b, h, n, hd], 0.0, 0.7, &mut rng));

        for (qk_norm, use_w, use_rope, g_mask, need) in [
            (true, true, true, [true, true, true], [true, true, true]),
            (true, true, true, [true, false, false], [true, true, false]),
            (true, true, true, [false, true, false], [true, false, true]),
            (true, true, true, [false, false, true], [true, false, false]),
            (true, true, true, [true, true, false], [false, true, true]),
            (true, false, true, [true, true, true], [true, false, false]),
            (true, true, false, [true, true, true], [true, true, true]),
            (false, false, true, [true, true, true], [true, false, false]),
            (false, false, false, [true, false, true], [true, false, false]),
            (true, true, true, [false, false, false], [true, true, true]),
        ] {
            let p = QkvCpuParams {
                b,
                n,
                h,
                hd,
                qk_norm,
                w_q: (qk_norm && use_w).then_some(&wq),
                w_k: (qk_norm && use_w).then_some(&wk),
                eps_q: 1e-6,
                eps_k: 1e-6,
                rope2d: use_rope.then_some((&ch, &sh, &cw, &sw, gh, gw)),
            };
            let (_, _, _, rstd) = qkv_qk_norm_rope2d_cpu(&qkv, &p, qk_norm)?;
            let gin = [g_mask[0].then_some(&dq), g_mask[1].then_some(&dk), g_mask[2].then_some(&dv)];
            let (g_dqkv, g_dwq, g_dwk) = qkv_qk_norm_rope2d_bwd_cpu(&qkv, &p, gin, rstd.as_ref(), need)?;
            let (w_dqkv, w_dwq, w_dwk) = qkv_bwd_composite_for_test(&qkv, &p, gin, rstd.as_ref(), need)?;

            for (name, g, w) in [("dqkv", g_dqkv, w_dqkv), ("dwq", g_dwq, w_dwq), ("dwk", g_dwk, w_dwk)] {
                match (g, w) {
                    (Some(gt), Some(wt)) => {
                        assert_eq!(gt.dtype(), wt.dtype());
                        assert_eq!(gt.dims(), wt.dims());
                        assert_slice_close(&to_f32(&gt), &to_f32(&wt), 2e-4, &format!("hd={hd}:{name}"));
                    }
                    (None, None) => {}
                    (a, b) => {
                        panic!("hd={hd}:{name}: Some/None mismatch ({:?} vs {:?})", a.is_some(), b.is_some())
                    }
                }
            }
        }
    }

    // Genuine strided F16 qkv + strided F16 grads + qk_norm=true with only dv and rstd=None.
    let (b, h, gh, gw, hd) = (2, 2, 4, 4, 16);
    let (n, d) = (gh * gw, h * hd);
    let qkv16 =
        Tensor::randn([b, n, 3 * d + 4], 0.0, 0.8, &mut rng).to_dtype(DType::F16)?.narrow(2, 2, 3 * d)?;
    assert!(!qkv16.is_contiguous());
    let wq16 = Tensor::randn([hd], 1.0, 0.2, &mut rng).to_dtype(DType::F16)?;
    let (ch, sh, cw, sw) = make_tables(gh, gw, hd / 4, &mut rng);
    let [dq16, dk16, dv16] = [0, 1, 2].map(|_| {
        let t = Tensor::randn([b, n, h, hd], 0.0, 0.5, &mut rng)
            .to_dtype(DType::F16)
            .unwrap()
            .transpose(1, 2)
            .unwrap();
        assert!(!t.is_contiguous());
        t
    });
    let p = QkvCpuParams {
        b,
        n,
        h,
        hd,
        qk_norm: true,
        w_q: Some(&wq16),
        w_k: None,
        eps_q: 1e-5,
        eps_k: 1e-5,
        rope2d: Some((&ch, &sh, &cw, &sw, gh, gw)),
    };
    let (_, _, _, rstd) = qkv_qk_norm_rope2d_cpu(&qkv16, &p, true)?;
    let gin = [Some(&dq16), Some(&dk16), Some(&dv16)];
    let (g0, g1, g2) = qkv_qk_norm_rope2d_bwd_cpu(&qkv16, &p, gin, rstd.as_ref(), [true, true, false])?;
    let (w0, w1, w2) = qkv_bwd_composite_for_test(&qkv16, &p, gin, rstd.as_ref(), [true, true, false])?;
    assert_eq!(g0.as_ref().unwrap().dtype(), DType::F16);
    assert_eq!(g1.as_ref().unwrap().dtype(), DType::F16);
    assert!(g2.is_none() && w2.is_none());
    assert_slice_close(
        &to_f32_any(g0.as_ref().unwrap()),
        &to_f32_any(w0.as_ref().unwrap()),
        5e-3,
        "f16 dqkv",
    );
    assert_slice_close(&to_f32_any(g1.as_ref().unwrap()), &to_f32_any(w1.as_ref().unwrap()), 5e-3, "f16 dwq");

    // qk_norm=true with only dv and rstd=None must not panic.
    let (g_only_v, _, _) = qkv_qk_norm_rope2d_bwd_cpu(
        &qkv16.to_dtype(DType::F32)?,
        &p,
        [None, None, Some(&dv16)],
        None,
        [true, false, false],
    )?;
    let (w_only_v, _, _) = qkv_bwd_composite_for_test(
        &qkv16.to_dtype(DType::F32)?,
        &p,
        [None, None, Some(&dv16)],
        None,
        [true, false, false],
    )?;
    assert_slice_close(
        &to_f32(g_only_v.as_ref().unwrap()),
        &to_f32(w_only_v.as_ref().unwrap()),
        1e-5,
        "only_v",
    );

    // Extreme values in backward (1e20, 1e-20, NaN, ±Inf) match composite.
    let (eb, eh, egh, egw, ehd) = (1, 1, 2, 2, 16);
    let (en, ed) = (egh * egw, eh * ehd);
    let mut edata = vec![0.0f32; en * 3 * ed];
    for (ni, &sc) in [1e20f32, 1e-20, f32::NAN, f32::INFINITY].iter().enumerate() {
        for j in 0..ehd {
            edata[ni * 3 * ed + j] = sc * if j % 2 == 0 { 1.0 } else { -0.5 };
            edata[ni * 3 * ed + ed + j] = if ni == 2 && j > 0 { 1.0 } else { sc };
            edata[ni * 3 * ed + 2 * ed + j] = 1.0;
        }
    }
    let eqkv = Tensor::from_vec(edata, [eb, en, 3 * ed])?;
    let ewq = Tensor::randn([ehd], 1.0, 0.1, &mut rng);
    let (ech, esh, ecw, esw) = make_tables(egh, egw, ehd / 4, &mut rng);
    let edq = Tensor::randn([eb, eh, en, ehd], 0.0, 0.5, &mut rng);
    let ep = QkvCpuParams {
        b: eb,
        n: en,
        h: eh,
        hd: ehd,
        qk_norm: true,
        w_q: Some(&ewq),
        w_k: None,
        eps_q: 1e-6,
        eps_k: 1e-6,
        rope2d: Some((&ech, &esh, &ecw, &esw, egh, egw)),
    };
    let (_, _, _, erstd) = qkv_qk_norm_rope2d_cpu(&eqkv, &ep, true)?;
    let (ge0, ge1, _) = qkv_qk_norm_rope2d_bwd_cpu(
        &eqkv,
        &ep,
        [Some(&edq), Some(&edq), Some(&edq)],
        erstd.as_ref(),
        [true, true, false],
    )?;
    let (we0, we1, _) = qkv_bwd_composite_for_test(
        &eqkv,
        &ep,
        [Some(&edq), Some(&edq), Some(&edq)],
        erstd.as_ref(),
        [true, true, false],
    )?;
    assert_slice_close(&to_f32(ge0.as_ref().unwrap()), &to_f32(we0.as_ref().unwrap()), 1e-4, "ext dqkv");
    assert_slice_close(&to_f32(ge1.as_ref().unwrap()), &to_f32(we1.as_ref().unwrap()), 1e-4, "ext dwq");
    Ok(())
}

#[test]
fn poison_uninit_and_concurrent_writer_never_deadlock_or_tear() -> Result<()> {
    let mut rng = Rng::seed(9004);
    let (b, h, gh, gw, hd) = (2, 4, 16, 16, 64);
    let (n, d) = (gh * gw, h * hd);
    let x = Tensor::randn([b, h, n, hd], 0.0, 1.0, &mut rng);
    let x_strided = Tensor::randn([b, n, h, hd], 0.0, 1.0, &mut rng).transpose(1, 2)?;
    assert!(!x_strided.is_contiguous());
    let qkv = Tensor::randn([b, n, 3 * d], 0.0, 1.0, &mut rng);
    let qkv_strided = Tensor::randn([1, 16, 3 * 2 * 16 + 3], 0.0, 1.0, &mut rng).narrow(2, 1, 3 * 2 * 16)?;
    assert!(!qkv_strided.is_contiguous());
    let wq = Tensor::randn([hd], 1.0, 0.2, &mut rng);
    let wk = Tensor::randn([hd], 1.0, 0.2, &mut rng);
    let (ch, sh, cw, sw) = make_tables(gh, gw, hd / 4, &mut rng);
    let p = QkvCpuParams {
        b,
        n,
        h,
        hd,
        qk_norm: true,
        w_q: Some(&wq),
        w_k: Some(&wk),
        eps_q: 1e-6,
        eps_k: 1e-6,
        rope2d: Some((&ch, &sh, &cw, &sw, gh, gw)),
    };

    // Tightly scope `poison_uninit` around serial strided + parallel contiguous kernel calls only.
    {
        struct Restore;
        impl Drop for Restore {
            fn drop(&mut self) {
                poison_uninit(false);
            }
        }
        poison_uninit(true);
        let _restore = Restore;

        let y_r = rope2d_cpu(&x, &ch, &sh, &cw, &sw, false)?;
        let y_rs = rope2d_cpu(&x_strided, &ch, &sh, &cw, &sw, true)?;
        assert!(to_f32(&y_r).iter().all(|v| v.is_finite()));
        assert!(to_f32(&y_rs).iter().all(|v| v.is_finite()));
        let (q, k, v, rstd) = qkv_qk_norm_rope2d_cpu(&qkv, &p, true)?;
        for t in [&q, &k, &v, rstd.as_ref().unwrap()] {
            assert!(to_f32(t).iter().all(|val| val.is_finite()));
        }
        let p_small = QkvCpuParams {
            b: 1,
            n: 16,
            h: 2,
            hd: 16,
            qk_norm: true,
            w_q: None,
            w_k: None,
            eps_q: 1e-6,
            eps_k: 1e-6,
            rope2d: None,
        };
        let (qs, ks, vs, _) = qkv_qk_norm_rope2d_cpu(&qkv_strided, &p_small, false)?;
        for t in [&qs, &ks, &vs] {
            assert!(to_f32(t).iter().all(|val| val.is_finite()));
        }
        let (dqkv, dwq, dwk) = qkv_qk_norm_rope2d_bwd_cpu(
            &qkv,
            &p,
            [Some(&q), None, Some(&v)],
            rstd.as_ref(),
            [true, true, true],
        )?;
        assert!(to_f32(dqkv.as_ref().unwrap()).iter().all(|val| val.is_finite()));
        assert!(to_f32(dwq.as_ref().unwrap()).iter().all(|val| val.is_finite()));
        assert!(dwk.is_none());
    }

    // Native-only concurrent writer, aliased-table, AB-BA `scale_many_`, and FIFO deadlock stress tests.
    #[cfg(not(target_arch = "wasm32"))]
    {
        use std::sync::mpsc;
        use std::time::Duration;

        use crate::no_grad;

        let _ng = no_grad();
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let deep_copy = |t: &Tensor| Tensor::from_vec(to_f32(t), t.shape().clone()).unwrap();

        // 1. Concurrent writer on QKV with `w_q` aliasing `qkv`'s storage (whole-storage update).
        //    Scale by `-2.0` so before (`+1x`), after (`~+2x`), and torn (`-1x`) outputs are all distinct.
        let aliased_before = deep_copy(&qkv);
        let wq_alias_before = aliased_before.reshape([b * n * 3 * d])?.narrow(0, 0, hd)?;
        let aliased_after = aliased_before.mul_scalar(-2.0)?;
        let wq_alias_after = aliased_after.reshape([b * n * 3 * d])?.narrow(0, 0, hd)?;
        let (q_before, _, _, _) = qkv_qk_norm_rope2d_cpu(
            &aliased_before,
            &QkvCpuParams { w_q: Some(&wq_alias_before), ..p },
            false,
        )?;
        let (q_after, _, _, _) =
            qkv_qk_norm_rope2d_cpu(&aliased_after, &QkvCpuParams { w_q: Some(&wq_alias_after), ..p }, false)?;

        let target = deep_copy(&aliased_before);
        let target_wq = target.reshape([b * n * 3 * d])?.narrow(0, 0, hd)?;
        let got_q = pool.install(|| {
            let (res, _) = rayon::join(
                || {
                    qkv_qk_norm_rope2d_cpu(&target, &QkvCpuParams { w_q: Some(&target_wq), ..p }, false)
                        .unwrap()
                        .0
                },
                || {
                    let _g = no_grad();
                    target.mul_scalar_assign(-2.0).unwrap();
                },
            );
            res
        });
        let g_bits: Vec<u32> = to_f32(&got_q).into_iter().map(f32::to_bits).collect();
        let b_bits: Vec<u32> = to_f32(&q_before).into_iter().map(f32::to_bits).collect();
        let a_bits: Vec<u32> = to_f32(&q_after).into_iter().map(f32::to_bits).collect();
        assert_ne!(b_bits, a_bits, "forward aliased references must differ");
        assert!(
            g_bits == b_bits || g_bits == a_bits,
            "aliased QKV concurrent writer produced a torn snapshot"
        );

        // 2. Concurrent writer on `qkv_qk_norm_rope2d_bwd_cpu` with `w_q` aliasing `qkv` (whole-storage update).
        let (q_b, k_b, v_b, rstd_b) = qkv_qk_norm_rope2d_cpu(
            &aliased_before,
            &QkvCpuParams { w_q: Some(&wq_alias_before), ..p },
            true,
        )?;
        let (dqkv_b, dwq_b, _) = qkv_qk_norm_rope2d_bwd_cpu(
            &aliased_before,
            &QkvCpuParams { w_q: Some(&wq_alias_before), ..p },
            [Some(&q_b), Some(&k_b), Some(&v_b)],
            rstd_b.as_ref(),
            [true, true, true],
        )?;
        let (dqkv_a, dwq_a, _) = qkv_qk_norm_rope2d_bwd_cpu(
            &aliased_after,
            &QkvCpuParams { w_q: Some(&wq_alias_after), ..p },
            [Some(&q_b), Some(&k_b), Some(&v_b)],
            rstd_b.as_ref(),
            [true, true, true],
        )?;
        let bwd_target = deep_copy(&aliased_before);
        let bwd_wq = bwd_target.reshape([b * n * 3 * d])?.narrow(0, 0, hd)?;
        let (got_dqkv, got_dwq) = pool.install(|| {
            let (res, _) = rayon::join(
                || {
                    let (dq, dw, _) = qkv_qk_norm_rope2d_bwd_cpu(
                        &bwd_target,
                        &QkvCpuParams { w_q: Some(&bwd_wq), ..p },
                        [Some(&q_b), Some(&k_b), Some(&v_b)],
                        rstd_b.as_ref(),
                        [true, true, true],
                    )
                    .unwrap();
                    (dq.unwrap(), dw.unwrap())
                },
                || {
                    let _g = no_grad();
                    bwd_target.mul_scalar_assign(-2.0).unwrap();
                },
            );
            res
        });
        let gd_bits: Vec<u32> = to_f32(&got_dqkv).into_iter().map(f32::to_bits).collect();
        let gw_bits: Vec<u32> = to_f32(&got_dwq).into_iter().map(f32::to_bits).collect();
        let bd_bits: Vec<u32> = to_f32(dqkv_b.as_ref().unwrap()).into_iter().map(f32::to_bits).collect();
        let bw_bits: Vec<u32> = to_f32(dwq_b.as_ref().unwrap()).into_iter().map(f32::to_bits).collect();
        let ad_bits: Vec<u32> = to_f32(dqkv_a.as_ref().unwrap()).into_iter().map(f32::to_bits).collect();
        let aw_bits: Vec<u32> = to_f32(dwq_a.as_ref().unwrap()).into_iter().map(f32::to_bits).collect();
        assert!(bd_bits != ad_bits || bw_bits != aw_bits, "backward aliased references must differ");
        assert!(
            (gd_bits == bd_bits && gw_bits == bw_bits) || (gd_bits == ad_bits && gw_bits == aw_bits),
            "aliased QKV backward concurrent writer produced a torn snapshot"
        );

        // 3. Concurrent writer on `rope2d` with `cos_h` aliasing `x`'s storage (>= ROPE_PAR_MIN).
        let x_big = Tensor::randn([2, 4, 256, 64], 0.0, 1.0, &mut rng); // 131,072 elems -> parallel
        let ch_alias_b = x_big.reshape([2 * 4 * 256 * 64])?.narrow(0, 0, 16 * 16)?.reshape([16, 16])?;
        let x_big_after = x_big.mul_scalar(-2.0)?;
        let ch_alias_a = x_big_after.reshape([2 * 4 * 256 * 64])?.narrow(0, 0, 16 * 16)?.reshape([16, 16])?;
        let y_before = rope2d_cpu(&x_big, &ch_alias_b, &sh, &cw, &sw, false)?;
        let y_after = rope2d_cpu(&x_big_after, &ch_alias_a, &sh, &cw, &sw, false)?;

        let t_x = deep_copy(&x_big);
        let t_ch = t_x.reshape([2 * 4 * 256 * 64])?.narrow(0, 0, 16 * 16)?.reshape([16, 16])?;
        let got_y = pool.install(|| {
            let (res, _) = rayon::join(
                || rope2d_cpu(&t_x, &t_ch, &sh, &cw, &sw, false).unwrap(),
                || {
                    let _g = no_grad();
                    t_x.mul_scalar_assign(-2.0).unwrap();
                },
            );
            res
        });
        let gy_bits: Vec<u32> = to_f32(&got_y).into_iter().map(f32::to_bits).collect();
        let yb_bits: Vec<u32> = to_f32(&y_before).into_iter().map(f32::to_bits).collect();
        let ya_bits: Vec<u32> = to_f32(&y_after).into_iter().map(f32::to_bits).collect();
        assert_ne!(yb_bits, ya_bits, "rope2d aliased references must differ");
        assert!(
            gy_bits == yb_bits || gy_bits == ya_bits,
            "aliased rope2d concurrent writer produced a torn snapshot"
        );

        // 4. AB-BA lock-order deadlock regression: QKV forward/backward locks `(wq, wk)` while a
        //    concurrent `Tensor::scale_many_(&[&wk, &wq], ...)` writes them in reverse order.
        let (tx_ab, rx_ab) = mpsc::channel();
        let (qkv_ab, wq_ab, wk_ab) = (deep_copy(&qkv), deep_copy(&wq), deep_copy(&wk));
        let (ch_ab, sh_ab, cw_ab, sw_ab) = (ch.clone(), sh.clone(), cw.clone(), sw.clone());
        let (qb_ab, kb_ab, vb_ab, rstd_ab) = (q_b.clone(), k_b.clone(), v_b.clone(), rstd_b.clone());
        std::thread::spawn(move || {
            let _g = no_grad();
            let (wq_w, wk_w) = (wq_ab.clone(), wk_ab.clone());
            let (f1, f2) = (Tensor::full([1], 1.0), Tensor::full([1], 1.0));
            let writer = std::thread::spawn(move || {
                let _g2 = no_grad();
                for _ in 0..40 {
                    let _ = Tensor::scale_many_(&[&wk_w, &wq_w], &f1, &f2).unwrap();
                }
            });
            let p_ab = QkvCpuParams {
                b,
                n,
                h,
                hd,
                qk_norm: true,
                w_q: Some(&wq_ab),
                w_k: Some(&wk_ab),
                eps_q: 1e-6,
                eps_k: 1e-6,
                rope2d: Some((&ch_ab, &sh_ab, &cw_ab, &sw_ab, gh, gw)),
            };
            for _ in 0..40 {
                let _ = qkv_qk_norm_rope2d_cpu(&qkv_ab, &p_ab, false).unwrap();
                let _ = qkv_qk_norm_rope2d_bwd_cpu(
                    &qkv_ab,
                    &p_ab,
                    [Some(&qb_ab), Some(&kb_ab), Some(&vb_ab)],
                    rstd_ab.as_ref(),
                    [true, true, true],
                )
                .unwrap();
            }
            writer.join().unwrap();
            let _ = tx_ab.send(());
        });
        rx_ab.recv_timeout(Duration::from_secs(5)).expect("AB-BA deadlock against scale_many_");

        // 5. 1-worker breadth-first FIFO Rayon pool with queued writers must not deadlock (F32, F16, backward).
        let (target_f32, target_f16) = (deep_copy(&x), x.to_dtype(DType::F16)?);
        let (qkv_fifo, wq_fifo, wk_fifo) = (deep_copy(&qkv), deep_copy(&wq), deep_copy(&wk));
        let (ch_f, sh_f, cw_f, sw_f) = (ch.clone(), sh.clone(), cw.clone(), sw.clone());
        #[allow(deprecated)]
        let fifo = rayon::ThreadPoolBuilder::new().num_threads(1).breadth_first().build().unwrap();
        let (tx, rx) = mpsc::channel();
        fifo.spawn(move || {
            let _g = no_grad();
            let p_f = QkvCpuParams {
                b,
                n,
                h,
                hd,
                qk_norm: true,
                w_q: Some(&wq_fifo),
                w_k: Some(&wk_fifo),
                eps_q: 1e-6,
                eps_k: 1e-6,
                rope2d: Some((&ch_f, &sh_f, &cw_f, &sw_f, gh, gw)),
            };
            rayon::join(
                || {
                    let _ = rope2d_cpu(&target_f32, &ch_f, &sh_f, &cw_f, &sw_f, false).unwrap();
                    let _ = rope2d_cpu(&target_f16, &ch_f, &sh_f, &cw_f, &sw_f, true).unwrap();
                    let _ = qkv_qk_norm_rope2d_bwd_cpu(
                        &qkv_fifo,
                        &p_f,
                        [Some(&q_b), Some(&k_b), Some(&v_b)],
                        rstd_b.as_ref(),
                        [true, true, true],
                    )
                    .unwrap();
                },
                || {
                    let _g2 = no_grad();
                    target_f32.mul_scalar_assign(-1.0).unwrap();
                    drop(target_f16.cell().write_unversioned());
                    qkv_fifo.mul_scalar_assign(-1.0).unwrap();
                },
            );
            let _ = tx.send(());
        });
        rx.recv_timeout(Duration::from_secs(5)).expect("1-worker FIFO deadlock");
    }
    Ok(())
}

#[test]
fn finite_difference_grad_check_avx2_widths_and_modes() -> Result<()> {
    let mut rng = Rng::seed(9005);
    let opts = GradCheck { max_checks: 16, ..GradCheck::default() };

    // Direct finite-difference check on specialized AVX2 `rope2d` widths (`d = 32, 48, 64`).
    for &d in &[32usize, 48, 64] {
        let x = Tensor::randn([1, 2, 4, d], 0.0, 1.0, &mut rng);
        let (ch, sh, cw, sw) = make_tables(2, 2, d / 4, &mut rng);
        grad_check_with(|xs| xs[0].rope2d(&ch, &sh, &cw, &sw), &[x], &opts)?;
    }

    // Direct finite-difference checks on specialized AVX2+FMA `qkv_qk_norm_rope2d` widths, flags,
    // distinct `eps_q`/`eps_k`, `H > 8` head blocking, and `hd > 256` scratch path.
    for &(h, hd, qk_norm, use_w, use_rope, eps_q, eps_k) in &[
        (2usize, 32usize, true, true, true, 1e-3f32, 1e-5f32),
        (2, 32, true, false, true, 1e-4, 1e-6),
        (2, 32, true, true, false, 1e-5, 1e-3),
        (2, 32, false, false, true, 1e-6, 1e-6),
        (2, 32, false, false, false, 1e-6, 1e-6),
        (2, 48, true, true, true, 1e-4, 1e-5),
        (2, 64, true, true, true, 1e-3, 1e-5),
        (10, 64, true, true, true, 1e-5, 1e-4), // H > 8 head-blocking path
        (1, 260, true, true, true, 1e-4, 1e-5), // hd > 256 pre-allocated scratch path
    ] {
        let (b, gh, gw) = (1usize, 2usize, 2usize);
        let (n, d) = (gh * gw, h * hd);
        let qkv = Tensor::randn([b, n, 3 * d], 0.0, 1.0, &mut rng);
        let wq = Tensor::randn([hd], 1.0, 0.25, &mut rng);
        let wk = Tensor::randn([hd], 1.0, 0.25, &mut rng);
        let (ch, sh, cw, sw) = make_tables(gh, gw, hd / 4, &mut rng);
        let [aq, ak, av] = [0, 1, 2].map(|_| Tensor::randn([b, h, n, hd], 0.0, 0.5, &mut rng));
        let r_arg = use_rope.then_some((&ch, &sh, &cw, &sw, gh, gw));
        let inputs: Vec<Tensor> = if qk_norm && use_w { vec![qkv, wq, wk] } else { vec![qkv] };
        grad_check_with(
            |xs| {
                let (wqr, wkr) = if qk_norm && use_w { (Some(&xs[1]), Some(&xs[2])) } else { (None, None) };
                let (q, k, v) = xs[0].qkv_qk_norm_rope2d(h, qk_norm, wqr, wkr, eps_q, eps_k, r_arg)?;
                q.mul(&aq)?.add(&k.mul(&ak)?)?.add(&v.mul(&av)?)
            },
            &inputs,
            &opts,
        )?;
    }
    Ok(())
}
