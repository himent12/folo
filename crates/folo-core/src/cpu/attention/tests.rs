//! Forward pass against an `f64` reference, and the bit-for-bit promises: any thread count, any tiling, with or
//! without a graph.

use super::*;
use crate::cpu::test_support::{
    assert_same_slice, assert_tensor_bits_eq, assert_tensor_same, hash_data, sparse_tensor, tensor_bits,
    to_f32, while_writing, with_poison_uninit, with_threads,
};
use crate::{no_grad, rng::Rng};

pub(super) fn params(scale: f32, causal: Option<usize>, out_bnhd: bool) -> FlashAttnParams {
    let past_len = causal.unwrap_or(0);
    FlashAttnParams { scale, causal: causal.is_some(), past_len, out_bnhd, save_lse: true }
}

pub(super) struct Reference {
    pub(super) y: Vec<f64>,
    pub(super) lse: Vec<f64>,
    pub(super) grads: [Vec<f64>; 3],
}

/// Attention and its gradients for the output gradient `grad`, by definition and in `f64`.
pub(super) fn reference([q, k, v]: [&Tensor; 3], grad: Option<&Tensor>, p: FlashAttnParams) -> Reference {
    let ((b, h, nq, d), nkv) = (q.dims4().unwrap(), k.dims4().unwrap().2);
    let wide = |t: &Tensor| to_f32(t).into_iter().map(f64::from).collect::<Vec<_>>();
    let ([qs, ks, vs], gs) = ([q, k, v].map(wide), grad.map_or(vec![0.0; b * h * nq * d], wide));
    let mut out = Reference {
        y: vec![0.0; qs.len()],
        lse: vec![0.0; b * h * nq],
        grads: [&qs, &ks, &vs].map(|x| vec![0.0; x.len()]),
    };
    let scale = f64::from(p.scale);
    for (row, lse) in out.lse.iter_mut().enumerate() {
        let (head, qi) = (row / nq, row % nq);
        let visible = if p.causal { nkv.min(p.past_len.saturating_add(qi + 1)) } else { nkv };
        let at = if p.out_bnhd { ((head / h * nq + qi) * h + head % h) * d } else { row * d };
        let (q, g) = (&qs[row * d..][..d], &gs[at..][..d]);
        let key = |x: usize| (head * nkv + x) * d;
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        let scores: Vec<f64> = (0..visible).map(|x| dot(q, &ks[key(x)..][..d]) * scale).collect();
        let peak = scores.iter().fold(f64::NEG_INFINITY, |m, &s| if s > m || s.is_nan() { s } else { m });
        let sum: f64 = scores.iter().map(|s| (s - peak).exp()).sum();
        *lse = peak + sum.ln();
        let weights: Vec<f64> = scores.iter().map(|s| (s - peak).exp() / sum).collect();
        for (x, w) in weights.iter().enumerate() {
            (0..d).for_each(|i| out.y[at + i] += w * vs[key(x) + i]);
        }
        let mean = dot(&out.y[at..][..d], g);
        for (x, w) in weights.iter().enumerate() {
            let ds = w * (dot(g, &vs[key(x)..][..d]) - mean) * scale;
            for i in 0..d {
                out.grads[0][row * d + i] += ds * ks[key(x) + i];
                out.grads[1][key(x) + i] += ds * q[i];
                out.grads[2][key(x) + i] += w * g[i];
            }
        }
    }
    out
}

/// [`assert_within`] `tol` of the largest finite element of `want`.
#[track_caller]
pub(super) fn assert_near(got: &[f32], want: &[f64], tol: f64, ctx: &str) {
    let size = want.iter().filter(|x| x.is_finite()).fold(1e-30f64, |m, x| m.max(x.abs()));
    assert_within(got, want, tol * size, ctx);
}

/// `got` is NaN or infinite where `want` is, and elsewhere differs by at most `bound`.
#[track_caller]
fn assert_within(got: &[f32], want: &[f64], bound: f64, ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: len");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let g = f64::from(g);
        let close = if w.is_finite() { (g - w).abs() <= bound } else { g == w || g.is_nan() && w.is_nan() };
        assert!(close, "{ctx}[{i}]: {g} vs {w} (bound {bound})");
    }
}

/// `(batch, heads, queries, keys, width, past_len if causal)`.
pub(super) type Case = (usize, usize, usize, usize, usize, Option<usize>);
#[rustfmt::skip]
pub(super) const CASES: &[Case] = &[
    (1, 2, 1, 1, 1, None),          (1, 2, 1, 17, 7, None),       (1, 4, 1, 64, 64, Some(63)),
    (2, 3, 1, 75, 48, Some(40)),    (1, 2, 1, 13, 160, None),     (1, 2, 2, 15, 20, Some(2)),
    (2, 3, 3, 11, 13, None),        (2, 2, 4, 7, 12, Some(3)),    (1, 4, 5, 5, 20, Some(0)),
    (1, 2, 6, 13, 5, None),         (1, 2, 7, 19, 29, Some(4)),   (1, 3, 9, 13, 36, Some(0)),
    (1, 2, 12, 12, 64, Some(20)),   (1, 2, 12, 145, 12, None),    (1, 2, 9, 45, 141, Some(32)),
    (2, 3, 100, 100, 64, None),     (1, 4, 65, 73, 24, Some(8)),  (1, 2, 36, 36, 136, None),
    (1, 1, 1, 5120, 8, None),       (1, 1, 33, 9, 3, Some(1)),    (1, 1, 70, 200, 17, Some(5)),
    (1, 1, 3, 2, 1030, None),       (1, 1, 1, 16_385, 2, None),
];

pub(super) fn inputs((b, h, nq, nkv, d, _): Case, rng: &mut Rng) -> [Tensor; 3] {
    [nq, nkv, nkv].map(|n| Tensor::randn([b, h, n, d], 0.0, 0.9, rng))
}

#[test]
fn every_shape_matches_the_f64_reference_on_every_thread_count() -> Result<()> {
    let mut rng = Rng::seed(202604);
    for &case in CASES {
        let [q, k, v] = inputs(case, &mut rng);
        for bnhd in [false, true] {
            let p = params((case.4 as f32).powf(-0.5), case.5, bnhd);
            let want = reference([&q, &k, &v], None, p);
            for simd in [false, has_simd()] {
                let ctx = format!("{case:?} bnhd={bnhd} simd={simd}");
                let run = || forward_impl([&q, &k, &v], p, simd).unwrap();
                let (y, lse) = with_threads(1, run);
                // An output is an average of values that may cancel, so its error scales with the values (up to 4).
                assert_within(&to_f32(&y), &want.y, 2e-6, &ctx);
                let lse = lse.unwrap();
                assert_near(&to_f32(&lse), &want.lse, 1e-6, &format!("{ctx} lse"));
                let (y4, lse4) = with_threads(4, run);
                assert_tensor_bits_eq(&y4, &y, &ctx);
                assert_tensor_bits_eq(&lse4.unwrap(), &lse, &ctx);
                if case.2 * case.3 < 4000 {
                    let (yp, lsep) = with_poison_uninit(run);
                    assert_tensor_bits_eq(&yp, &y, &format!("{ctx} poisoned"));
                    assert_tensor_bits_eq(&lsep.unwrap(), &lse, &format!("{ctx} poisoned lse"));
                }
            }
        }
    }
    Ok(())
}

#[test]
fn recording_a_graph_does_not_change_the_output() -> Result<()> {
    let mut rng = Rng::seed(7989);
    for d in [12, 16, 48, 64] {
        let qkv = Tensor::randn([2, 72, 6 * d + 3], 0., 0.8, &mut rng).narrow(2, 3, 6 * d)?.requires_grad_();
        let [a, b] = [0, 1].map(|_| Tensor::randn([d], 1., 0.15, &mut rng));
        let [th, tw] = [9, 8].map(|n| Tensor::randn([n, d / 4], 0., 0.5, &mut rng));
        let (ch, sh, cw, sw) = (th.cos()?, th.sin()?, tw.cos()?, tw.sin()?);
        let rope = Some((&ch, &sh, &cw, &sw, 9, 8));
        let fused =
            || qkv.fused_qkv_flash_attn(2, true, Some(&a), Some(&b), 1e-6, 1e-6, rope, 0.125, false, true);
        let q = qkv.narrow(2, 0, d)?.reshape([2, 1, 72, d])?;
        let plain = || Tensor::flash_attn_with(&q, &q, &q, 0.125, true, 0, false);
        let recorded = [fused()?, plain()?];
        assert!(recorded.iter().all(Tensor::requires_grad));
        let _guard = no_grad();
        assert_tensor_bits_eq(&fused()?, &recorded[0], "fused");
        assert_tensor_bits_eq(&plain()?, &recorded[1], "plain");
    }
    Ok(())
}

#[test]
fn decode_steps_and_chunks_equal_the_rows_of_a_full_causal_pass() -> Result<()> {
    let mut rng = Rng::seed(31);
    for (n, d) in [(21, 64), (18, 11)] {
        let [q, k, v] = inputs((1, 2, n, n, d, None), &mut rng);
        for simd in [false, has_simd()] {
            let (full, lse) = forward_impl([&q, &k, &v], params(0.2, Some(0), false), simd)?;
            let lse = lse.unwrap();
            for chunk in [1, 3, 5] {
                for start in (0..n).step_by(chunk) {
                    let m = chunk.min(n - start);
                    // A cache holds only the keys seen so far.
                    let (k, v) = (k.narrow(2, 0, start + m)?, v.narrow(2, 0, start + m)?);
                    let p = params(0.2, Some(start), false);
                    let (y, l) = forward_impl([&q.narrow(2, start, m)?, &k, &v], p, simd)?;
                    let ctx = format!("{n}x{d}, {m} from {start}, simd={simd}");
                    assert_tensor_bits_eq(&y, &full.narrow(2, start, m)?, &ctx);
                    assert_tensor_bits_eq(&l.unwrap(), &lse.narrow(2, start, m)?, &ctx);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn strided_and_aliased_inputs_match_contiguous_copies() -> Result<()> {
    let mut rng = Rng::seed(2316);
    let t = Tensor::randn([2, 72, 3, 3 * 24], 0., 1.2, &mut rng).transpose(1, 2)?;
    let [q, k, v] = [0, 1, 2].map(|i| t.narrow(3, i * 24, 24).unwrap());
    let one_key = k.narrow(2, 5, 1)?.expand([2, 3, 72, 24])?;
    for views in [[&q, &k, &v], [&q, &q, &q], [&q, &one_key, &v]] {
        let copies = views.map(|x| x.contiguous().unwrap());
        for bnhd in [false, true] {
            let p = params(-0.135, None, bnhd);
            let want = forward(copies.each_ref(), p)?;
            for threads in [1, 4] {
                let got = with_threads(threads, || forward(views, p))?;
                assert_tensor_bits_eq(&got.0, &want.0, "strided");
                assert_tensor_bits_eq(&got.1.unwrap(), want.1.as_ref().unwrap(), "strided lse");
            }
        }
    }
    Ok(())
}

#[test]
fn extreme_logits_and_non_finite_rows_stay_in_their_lane() -> Result<()> {
    let mut rng = Rng::seed(75134);
    let (nan, inf) = (f32::from_bits(0x7fc0_1234), f32::INFINITY);
    let rows = [-0.0, nan, 1e20, -1e20, inf, -inf, 1e-40, f32::MIN_POSITIVE];
    for (nq, nkv, d, causal) in [
        (64, 64, 16, None),
        (13, 19, 12, None),
        (13, 19, 20, Some(3)),
        (8, 8, 64, Some(0)),
        (9, 9, 7, Some(0)),
    ] {
        // Query `r` is `rows[r]` along the first feature, and later queries are zero.
        let entries: Vec<_> = rows.iter().take(nq).enumerate().map(|(r, &x)| (r * d, x)).collect();
        let q = sparse_tensor([1, 1, nq, d], &entries);
        let k = Tensor::randn([1, 1, nkv, d], 0., 0.5, &mut rng);
        let mut v = to_f32(&Tensor::randn([1, 1, nkv, d], 0., 0.5, &mut rng));
        if causal.is_some() {
            (v[(nkv - 1) * d], v[(nkv - 1) * d + 1]) = (nan, inf);
        }
        let v = Tensor::from_vec(v, [1, 1, nkv, d])?;
        let p = params(1.0, causal, false);
        let want = reference([&q, &k, &v], None, p);
        for simd in [false, has_simd()] {
            let ctx = format!("{nq}x{nkv}x{d} {causal:?} simd={simd}");
            let (y, lse) = forward_impl([&q, &k, &v], p, simd)?;
            assert_near(&to_f32(&y), &want.y, 1e-6, &ctx);
            assert_near(&to_f32(&lse.unwrap()), &want.lse, 1e-6, &ctx);
        }
        // Only NaN and infinite queries, and rows that see the poisoned last value, are NaN.
        let finite = want.y.chunks(d).map(|row| row.iter().all(|x| x.is_finite())).collect::<Vec<_>>();
        let sees_last = |r: usize| causal.is_some_and(|past| past + r + 1 >= nkv);
        assert!(finite.iter().enumerate().all(|(r, &ok)| ok != ([1, 4, 5].contains(&r) || sees_last(r))));
    }
    Ok(())
}

#[test]
fn edge_cases_half_uniform_empty_and_overflow() -> Result<()> {
    use crate::DType::{F16, F32};
    let mut rng = Rng::seed(57120);
    let [q, k, v] = [0, 1, 2].map(|_| Tensor::randn([1, 2, 64, 24], 0., 1., &mut rng).to_dtype(F16).unwrap());
    let [q32, k32, v32] = [&q, &k, &v].map(|x| x.to_dtype(F32).unwrap());
    let want = Tensor::flash_attn_with(&q32, &k32, &v32, 0.3, false, 0, true)?.to_dtype(F16)?;
    let got = Tensor::flash_attn_with(&q, &k, &v, 0.3, false, 0, true)?;
    assert_eq!(got.dtype(), F16);
    assert_tensor_same(&got.to_dtype(F32)?, &want.to_dtype(F32)?, "half");

    for nq in [1usize, 4, 8, 9] {
        let mut kd = vec![0.0f32; 16 * 8];
        (kd[0], kd[64]) = (-0.0, -0.0);
        let (q, k) = (Tensor::zeros([1, 1, nq, 8]), Tensor::from_vec(kd, [1, 1, 16, 8])?);
        let v = Tensor::arange(0.0, 128.0, 1.0)?.reshape([1, 1, 16, 8])?;
        let want: Vec<f32> = (0..nq * 8).map(|i| 60.0 + (i % 8) as f32).collect();
        for (scale, simd) in [(1.0, false), (-1.0, false), (1.0, has_simd()), (-1.0, has_simd())] {
            let (y, lse) = forward_impl([&q, &k, &v], params(scale, None, false), simd)?;
            assert_same_slice(&to_f32(&y), &want, "uniform");
            assert_near(&to_f32(&lse.unwrap()), &vec![16f64.ln(); nq], 1e-7, "uniform lse");
        }
    }

    for dims in [[0, 1, 8, 8], [1, 0, 8, 8], [1, 1, 8, 0]] {
        let x = Tensor::zeros(dims);
        let (y, lse) = forward([&x; 3], params(1.0, Some(0), true))?;
        assert_eq!((y.dims(), lse.unwrap().dims()), (&[dims[0], 8, dims[1], dims[3]][..], &dims[..3]));
    }
    let x = Tensor::randn([1, 1, 16, 16], 0., 1., &mut Rng::seed(3));
    let open = forward([&x; 3], params(0.25, None, false))?.0;
    assert_tensor_bits_eq(&forward([&x; 3], params(0.25, Some(usize::MAX - 2), false))?.0, &open, "past_len");
    let (y, lse) = forward([&x; 3], FlashAttnParams { save_lse: false, ..params(0.25, None, false) })?;
    assert!(lse.is_none());
    assert_tensor_bits_eq(&y, &open, "without log sums");

    let [q0, kv0] = [2, 3].map(|n| Tensor::zeros([1, 1, n, 0]));
    for (causal, visible) in [(None, [3.0, 3.0]), (Some(0), [1.0, 2.0]), (Some(1), [2.0, 3.0])] {
        let (y, lse) = forward([&q0, &kv0, &kv0], params(1.0, causal, false))?;
        assert_eq!(y.dims(), [1, 1, 2, 0]);
        assert_near(&to_f32(&lse.unwrap()), &visible.map(f64::ln), 1e-7, "log sums");
    }
    let (_, lse) = forward([&q0, &q0.narrow(2, 0, 0)?, &q0.narrow(2, 0, 0)?], params(1.0, None, false))?;
    assert_eq!(to_f32(&lse.unwrap()), [f32::NEG_INFINITY; 2]);

    let exp = |dims: [usize; 4]| Tensor::zeros([1, 1, 1, 1]).expand(dims);
    let (wide, many, one, p) = (
        exp([1, 1, 1, usize::MAX / 8])?,
        exp([1, 1, usize::MAX / 2 + 1, 1])?,
        exp([1, 1, 1, 1])?,
        params(1.0, None, false),
    );
    for [q, kv] in [[&wide, &wide], [&one, &many]] {
        assert!(matches!(forward([q, kv, kv], p), Err(Error::InvalidArgument { .. })));
        let lse = Tensor::zeros([1, 1, 1]);
        assert!(matches!(
            backward([q, kv, kv, q, q, &lse], p, [true; 3]),
            Err(Error::InvalidArgument { .. })
        ));
    }
    Ok(())
}

/// A write between two tasks, or between two views of one storage, must not show up in part of the output.
#[test]
fn concurrent_writers_never_mix_two_versions_of_an_input() -> Result<()> {
    let dims = [1, 2, 256, 96];
    let [a, b, base, q] =
        [1, 2, 1, 3].map(|seed| Tensor::from_vec(hash_data(2 * 256 * 96, seed), dims).unwrap());
    // Operands as views of the storage that is written: one contiguous, all of it, and strided thirds of it.
    type Views = fn(&Tensor, &Tensor) -> [Tensor; 3];
    let third = |x: &Tensor, i: usize| x.narrow(3, 32 * i, 32).unwrap();
    let cases: [(&str, Views); 4] = [
        ("one contiguous operand", |x, q| [q.clone(), x.clone(), q.clone()]),
        ("one contiguous view three times", |x, _| [x.clone(), x.clone(), x.clone()]),
        ("one strided view three times", |x, _| [0; 3].map(|_| x.narrow(3, 0, 32).unwrap())),
        ("three strided views", |x, _| [0, 1, 2].map(|i| x.narrow(3, 32 * i, 32).unwrap())),
    ];
    for (name, views) in cases {
        let grad = if views(&q, &q)[0].dims()[3] == 96 { q.clone() } else { third(&q, 1) };
        let p = params(0.4, None, false);
        let (o, lse) = forward(views(&q, &q).each_ref(), p)?;
        let lse = lse.unwrap();
        let run = |x: &Tensor| -> Result<[Vec<u32>; 2]> {
            let [q, k, v] = views(x, &q);
            let grads = backward([&q, &k, &v, &o, &grad, &lse], p, [true, false, true])?;
            let grads = grads.iter().flatten().flat_map(tensor_bits).collect();
            Ok([tensor_bits(&forward([&q, &k, &v], p)?.0), grads])
        };
        let want = [run(&a)?, run(&b)?];
        while_writing(&base, [&b, &a], || {
            with_threads(4, || {
                (0..40).try_for_each(|_| {
                    let got = run(&base)?;
                    for (i, pass) in ["forward", "backward"].into_iter().enumerate() {
                        assert!(want.iter().any(|want| want[i] == got[i]), "{name}: torn {pass} read");
                    }
                    Ok(())
                })
            })
        })?;
    }
    Ok(())
}

#[test]
fn queries_without_features_still_count_their_keys() -> Result<()> {
    let [q, kv] = [2, 3].map(|n| Tensor::zeros([1, 1, n, 0]));
    for (causal, visible) in [(None, [3.0, 3.0]), (Some(0), [1.0, 2.0]), (Some(1), [2.0, 3.0])] {
        let (y, lse) = forward([&q, &kv, &kv], params(1.0, causal, false))?;
        assert_eq!(y.dims(), [1, 1, 2, 0]);
        assert_near(&to_f32(&lse.unwrap()), &visible.map(f64::ln), 1e-7, "log sums");
    }
    let (_, lse) = forward([&q, &q.narrow(2, 0, 0)?, &q.narrow(2, 0, 0)?], params(1.0, None, false))?;
    assert_eq!(to_f32(&lse.unwrap()), [f32::NEG_INFINITY; 2]);
    Ok(())
}

#[test]
fn shapes_beyond_the_address_space_are_errors() -> Result<()> {
    // Views of one element, so that the shapes exist without the memory.
    let x = |dims: [usize; 4]| Tensor::zeros([1, 1, 1, 1]).expand(dims);
    let wide = x([1, 1, 1, usize::MAX / 8])?;
    let many = x([1, 1, usize::MAX / 2 + 1, 1])?;
    let p = params(1.0, None, false);
    for [q, kv] in [[&wide, &wide], [&x([1, 1, 1, 1])?, &many]] {
        assert!(matches!(forward([q, kv, kv], p), Err(Error::InvalidArgument { .. })));
        let lse = Tensor::zeros([1, 1, 1]);
        assert!(matches!(
            backward([q, kv, kv, q, q, &lse], p, [true; 3]),
            Err(Error::InvalidArgument { .. })
        ));
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[test]
fn exponential_is_within_one_ulp_and_exact_at_the_ends() {
    use std::arch::x86_64::*;
    if !has_simd() {
        return;
    }
    let exp8 = |x: [f32; 8]| {
        let mut y = [0.0; 8];
        // SAFETY: AVX2+FMA detected, and both arrays hold eight floats.
        unsafe { _mm256_storeu_ps(y.as_mut_ptr(), avx2::exp8(_mm256_loadu_ps(x.as_ptr()))) };
        y
    };
    let steps = 200_000;
    for start in (0..steps).step_by(8) {
        let x: [f32; 8] = std::array::from_fn(|i| -105.0 * ((start + i) as f32 / steps as f32));
        for (x, y) in x.into_iter().zip(exp8(x)) {
            let exact = f64::from(x).exp();
            let ulp = f64::from((exact as f32).next_up()) - f64::from(exact as f32);
            assert!((f64::from(y) - exact).abs() <= ulp, "e^{x}: {y} vs {exact}");
        }
    }
    let ends = [0.0, -0.0, f32::NEG_INFINITY, f32::MIN, -1e-40, -104.0, f32::NAN, -200.0];
    assert_same_slice(&exp8(ends), &[1.0, 1.0, 0.0, 0.0, 1.0, 0.0, f32::NAN, 0.0], "ends");
}
