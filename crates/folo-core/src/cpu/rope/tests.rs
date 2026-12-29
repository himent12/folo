use super::*;
use crate::cpu::poison_uninit;
use crate::cpu::test_support::{assert_tensor_same, to_f32, with_threads_no_grad};
use crate::ops::qkv_bwd_composite_for_test;
use crate::rng::Rng;
use crate::{DType, no_grad};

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
    let (q, sign, plane) = (d / 4, if inverse { -1.0f32 } else { 1.0f32 }, gh * gw * d);
    let mut out = vec![0.0f32; x.len()];
    for p in 0..b * heads {
        for yi in 0..gh {
            for xi in 0..gw {
                let off = p * plane + (yi * gw + xi) * d;
                for j in 0..q {
                    let (a, bv, c, s) = (x[off + j], x[off + q + j], ch[yi * q + j], sh[yi * q + j] * sign);
                    out[off + j] = a * c - bv * s;
                    out[off + q + j] = a * s + bv * c;
                    let (a, bv, c, s) =
                        (x[off + 2 * q + j], x[off + 3 * q + j], cw[xi * q + j], sw[xi * q + j] * sign);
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
        (1, 1, 64, 32, 64), // parallel with b=1, heads=1!
        (1, 4, 16, 16, 48),
        (2, 3, 15, 17, 64),
        (1, 2, 16, 16, 80),
        (1, 2, 16, 16, 96),
        (1, 2, 16, 16, 128),
        (1, 1, 7, 9, 28),
    ] {
        let x = Tensor::randn([b, heads, gh * gw, d], 0.0, 1.3, &mut rng);
        let (ch, sh, cw, sw) = make_tables(gh, gw, d / 4, &mut rng);
        let (xv, chv, shv, cwv, swv) = (to_f32(&x), to_f32(&ch), to_f32(&sh), to_f32(&cw), to_f32(&sw));
        for inverse in [false, true] {
            let want = rope2d_scalar_ref(&xv, &chv, &shv, &cwv, &swv, b, heads, gh, gw, d, inverse);
            for threads in [1usize, 4] {
                with_threads_no_grad(threads, || -> Result<()> {
                    let got = to_f32(&rope2d_f32(&x, &ch, &sh, &cw, &sw, inverse)?);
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

    // Non-contiguous x + offset/F16 tables + special IEEE values (NaN, ±Inf, -0.0).
    let mut vals: Vec<f32> = (0..2 * 16 * 16 * 64).map(|i| ((i % 29) as f32 - 14.0) * 0.25).collect();
    vals[0] = -0.0;
    vals[7] = f32::INFINITY;
    vals[19] = f32::NEG_INFINITY;
    vals[33] = f32::NAN;
    let x_base = Tensor::from_vec(vals, [2, 256, 1, 64])?.transpose(1, 2)?;
    let (ch_b, sh_b, cw_b, sw_b) = make_tables(18, 18, 16, &mut rng);
    let (ch, sh, cw, sw) = (
        ch_b.narrow(0, 1, 16)?.to_dtype(DType::F16)?,
        sh_b.narrow(0, 1, 16)?.to_dtype(DType::F16)?,
        cw_b.narrow(0, 2, 16)?.to_dtype(DType::F16)?,
        sw_b.narrow(0, 2, 16)?.to_dtype(DType::F16)?,
    );
    let want = rope2d_scalar_ref(
        &to_f32_any(&x_base),
        &to_f32_any(&ch),
        &to_f32_any(&sh),
        &to_f32_any(&cw),
        &to_f32_any(&sw),
        2,
        1,
        16,
        16,
        64,
        true,
    );
    let got = to_f32(&rope2d_f32(&x_base, &ch, &sh, &cw, &sw, true)?);
    for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
        if w.is_nan() {
            assert!(g.is_nan(), "special[{i}]: expected NaN, got {g}");
        } else {
            assert_eq!(g.to_bits(), w.to_bits(), "special[{i}]: {g} vs {w}");
        }
    }
    Ok(())
}

#[test]
fn qkv_forward_parity_all_modes_widths_extremes_and_grad_invariance() -> Result<()> {
    let mut rng = Rng::seed(9002);
    for &(b, h, gh, gw, hd) in &[
        (1usize, 1usize, 3usize, 4usize, 4usize),
        (2, 3, 4, 5, 12),
        (1, 4, 8, 8, 32),
        (1, 4, 16, 16, 48),
        (2, 4, 16, 16, 64),
        (1, 12, 8, 8, 64), // H > 8 head-blocking path!
        (1, 2, 16, 16, 96),
        (1, 2, 16, 16, 128),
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
            let (wq_s, wk_s) = (
                if qk_norm && use_w { Some(&wqv[..]) } else { None },
                if qk_norm && use_w { Some(&wkv[..]) } else { None },
            );
            let r_s = use_rope.then_some((&chv[..], &shv[..], &cwv[..], &swv[..], gw));
            let (rq, rk, rv, rr) = qkv_scalar_ref(&qv, b, n, h, hd, qk_norm, wq_s, wk_s, 1e-6, 2e-6, r_s);

            let (gq, gk, gv, gr) = qkv_qk_norm_rope2d_f32(&qkv, &p, save_rstd)?;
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
            let (gq_ng, gk_ng, gv_ng, _) = crate::with_no_grad(|| qkv_qk_norm_rope2d_f32(&qkv, &p, false))?;
            assert_tensor_same(&gq, &gq_ng, &format!("{tag}:Q_ng"));
            assert_tensor_same(&gk, &gk_ng, &format!("{tag}:K_ng"));
            assert_tensor_same(&gv, &gv_ng, &format!("{tag}:V_ng"));
        }
    }

    // Extreme-magnitude (overflow 1e20, underflow 1e-20 with eps=0, zeros, NaN, ±Inf) across hd=32, 48, 64.
    for hd in [32usize, 48, 64] {
        let (b, h, gh, gw) = (1, 1, 2, 4); // 8 tokens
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
        let (gq, gk, gv, gr) = qkv_qk_norm_rope2d_f32(&qkv, &p, true)?;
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
        (1, 4, 16, 16, 48), // parallel n_blocks > 1!
        (2, 4, 16, 16, 64), // parallel n_blocks > 1!
        (1, 2, 16, 16, 128),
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
            let (_, _, _, rstd) = qkv_qk_norm_rope2d_f32(&qkv, &p, qk_norm)?;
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

    // F16 qkv + F16 grads + non-contiguous view + qk_norm=true with only dv and rstd=None.
    let (b, h, gh, gw, hd) = (2, 2, 4, 4, 16);
    let (n, d) = (gh * gw, h * hd);
    let qkv16 =
        Tensor::randn([b, n, 3 * d + 4], 0.0, 0.8, &mut rng).narrow(2, 2, 3 * d)?.to_dtype(DType::F16)?;
    let wq16 = Tensor::randn([hd], 1.0, 0.2, &mut rng).to_dtype(DType::F16)?;
    let (ch, sh, cw, sw) = make_tables(gh, gw, hd / 4, &mut rng);
    let [dq16, dk16, dv16] = [0, 1, 2].map(|_| {
        Tensor::randn([b, n, h, hd], 0.0, 0.5, &mut rng)
            .transpose(1, 2)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap()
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
    let (_, _, _, rstd) = qkv_qk_norm_rope2d_f32(&qkv16.to_dtype(DType::F32)?, &p, true)?;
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
    Ok(())
}

#[test]
fn poison_uninit_and_concurrent_writer_never_deadlock_or_tear() -> Result<()> {
    poison_uninit(true);
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            poison_uninit(false);
        }
    }
    let _restore = Restore;

    let mut rng = Rng::seed(9004);
    let (b, h, gh, gw, hd) = (2, 4, 16, 16, 64);
    let (n, d) = (gh * gw, h * hd);
    let x = Tensor::randn([b, h, n, hd], 0.0, 1.0, &mut rng);
    let qkv = Tensor::randn([b, n, 3 * d], 0.0, 1.0, &mut rng);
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

    // Exercise poison_uninit with serial non-contiguous AND parallel contiguous paths.
    let y_r = rope2d_f32(&x, &ch, &sh, &cw, &sw, false)?;
    assert!(to_f32(&y_r).iter().all(|v| v.is_finite()));
    let (q, k, v, rstd) = qkv_qk_norm_rope2d_f32(&qkv, &p, true)?;
    for t in [&q, &k, &v, rstd.as_ref().unwrap()] {
        assert!(to_f32(t).iter().all(|x| x.is_finite()));
    }
    let (dqkv, dwq, dwk) =
        qkv_qk_norm_rope2d_bwd_cpu(&qkv, &p, [Some(&q), None, Some(&v)], rstd.as_ref(), [true, true, true])?;
    assert!(to_f32(dqkv.as_ref().unwrap()).iter().all(|x| x.is_finite()));
    assert!(to_f32(dwq.as_ref().unwrap()).iter().all(|x| x.is_finite()));
    assert!(dwk.is_none());

    // Concurrent writer stress test on a 2-thread pool: verifies no deadlock and no torn snapshot.
    let before = qkv.clone();
    let after = qkv.mul_scalar(-1.0)?;
    let (q_before, _, _, _) = qkv_qk_norm_rope2d_f32(&before, &p, false)?;
    let (q_after, _, _, _) = qkv_qk_norm_rope2d_f32(&after, &p, false)?;
    let target = before.clone();
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
    let _ng = no_grad();
    let got_q = pool.install(|| {
        let (res, _) = rayon::join(
            || qkv_qk_norm_rope2d_f32(&target, &p, false).unwrap().0,
            || {
                let _g = no_grad();
                target.mul_scalar_assign(-1.0).unwrap();
            },
        );
        res
    });
    let g_bits: Vec<u32> = to_f32(&got_q).into_iter().map(f32::to_bits).collect();
    let b_bits: Vec<u32> = to_f32(&q_before).into_iter().map(f32::to_bits).collect();
    let a_bits: Vec<u32> = to_f32(&q_after).into_iter().map(f32::to_bits).collect();
    assert!(g_bits == b_bits || g_bits == a_bits, "concurrent writer produced a torn QKV snapshot");

    // 1-thread FIFO Rayon worker deadlock regression test: a queued writer on the same storage
    // must never deadlock a parallel rope2d or qkv_qk_norm_rope2d call.
    let target_r = x.clone();
    let fifo = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    fifo.install(|| {
        rayon::join(
            || {
                let _ = rope2d_f32(&target_r, &ch, &sh, &cw, &sw, false).unwrap();
            },
            || {
                let _g = no_grad();
                target_r.mul_scalar_assign(-1.0).unwrap();
            },
        );
    });
    Ok(())
}
