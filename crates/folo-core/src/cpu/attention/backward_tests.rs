//! Gradients against the `f64` reference and finite differences, across block and part boundaries.

use super::backward::{KEYS, QUERIES, backward_impl};
use super::tests::{CASES, Case, Reference, assert_near, inputs, params, reference};
use super::{FlashAttnParams, forward, forward_impl, has_simd};
use crate::cpu::test_support::{assert_tensor_bits_eq, to_f32, with_poison_uninit, with_threads};
use crate::testing::{GradCheck, grad_check_with};
use crate::{Result, Tensor, rng::Rng};

const ALL: [bool; 3] = [true; 3];
/// Shapes that cross the query, key and part boundaries of the backward pass.
#[rustfmt::skip]
const LARGE: &[Case] = &[
    (1, 2, QUERIES + 1, KEYS + 1, 16, None), (1, 1, 2 * QUERIES, KEYS, 33, Some(KEYS - 40)),
    (1, 3, 257, 257, 64, None),              (1, 1, 200, 210, 24, Some(3)),
];

fn output_gradient(case: Case, bnhd: bool, rng: &mut Rng) -> Tensor {
    let (b, h, nq, _, d, _) = case;
    Tensor::randn(if bnhd { [b, nq, h, d] } else { [b, h, nq, d] }, 0.0, 1.0, rng)
}

/// Forward then backward, as recording does.
fn gradients(
    [q, k, v]: [&Tensor; 3],
    g: &Tensor,
    p: FlashAttnParams,
    need: [bool; 3],
    simd: bool,
) -> Result<[Option<Tensor>; 3]> {
    let (o, lse) = forward_impl([q, k, v], p, simd)?;
    backward_impl([q, k, v, &o, g, &lse.unwrap()], p, need, simd)
}

fn assert_matches(got: &[Option<Tensor>; 3], want: &Reference, tol: f64, ctx: &str) {
    for ((got, want), name) in got.iter().zip(&want.grads).zip(["dq", "dk", "dv"]) {
        assert_near(&to_f32(got.as_ref().unwrap()), want, tol, &format!("{ctx} {name}"));
    }
}

#[test]
fn every_shape_matches_the_f64_reference_on_every_thread_count() -> Result<()> {
    let mut rng = Rng::seed(41);
    for &case in CASES.iter().chain(LARGE) {
        let [q, k, v] = inputs(case, &mut rng);
        for bnhd in [false, true] {
            let (p, g) =
                (params((case.4 as f32).powf(-0.5), case.5, bnhd), output_gradient(case, bnhd, &mut rng));
            let want = reference([&q, &k, &v], Some(&g), p);
            for simd in [false, has_simd()] {
                let ctx = format!("{case:?} bnhd={bnhd} simd={simd}");
                let run = || gradients([&q, &k, &v], &g, p, ALL, simd).unwrap();
                let got = with_threads(1, run);
                assert_matches(&got, &want, 3e-6, &ctx);
                for threads in [3, 8] {
                    for (x, y) in with_threads(threads, run).iter().zip(&got) {
                        assert_tensor_bits_eq(x.as_ref().unwrap(), y.as_ref().unwrap(), &ctx);
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn asking_for_fewer_gradients_does_not_change_them() -> Result<()> {
    let mut rng = Rng::seed(42);
    let case = (1, 2, 70, 101, 20, Some(4));
    let [q, k, v] = inputs(case, &mut rng);
    let (p, g) = (params(0.2, case.5, true), output_gradient(case, true, &mut rng));
    let all = gradients([&q, &k, &v], &g, p, ALL, has_simd())?;
    for mask in 0..8 {
        let need = [0, 1, 2].map(|i| mask >> i & 1 == 1);
        // Buffers of skipped gradients are never touched, and the scratch they leave stale is never read.
        let some = with_poison_uninit(|| gradients([&q, &k, &v], &g, p, need, has_simd()))?;
        for ((some, all), need) in some.iter().zip(&all).zip(need) {
            assert_eq!(some.is_some(), need);
            if let Some(some) = some {
                assert_tensor_bits_eq(some, all.as_ref().unwrap(), &format!("{need:?}"));
            }
        }
    }
    Ok(())
}

#[test]
fn finite_differences_across_a_block_boundary() -> Result<()> {
    let mut rng = Rng::seed(43);
    for (case, bnhd) in [((1, 1, QUERIES + 2, KEYS + 3, 3, None), true), ((1, 2, 18, 21, 5, Some(4)), false)]
    {
        let x = inputs(case, &mut rng);
        let opts = GradCheck { max_checks: 24, ..GradCheck::default() };
        let (causal, past) = (case.5.is_some(), case.5.unwrap_or(0));
        grad_check_with(
            |x| Tensor::flash_attn_with(&x[0], &x[1], &x[2], 0.6, causal, past, bnhd),
            &x,
            &opts,
        )?;
    }
    Ok(())
}

/// The gradient for `q`, `k`, `v` and `g` given by element, on both kernel sets.
fn each_kernel_set(
    [nq, nkv, d]: [usize; 3],
    causal: Option<usize>,
    data: [&dyn Fn(usize, usize) -> f32; 4],
    check: impl Fn([Vec<f32>; 3], &str),
) -> Result<()> {
    let fill = |n: usize, f: &dyn Fn(usize, usize) -> f32| {
        Tensor::from_vec((0..n * d).map(|i| f(i / d, i % d)).collect(), [1, 1, n, d]).unwrap()
    };
    let [q, k, v, g] =
        [(nq, data[0]), (nkv, data[1]), (nkv, data[2]), (nq, data[3])].map(|(n, f)| fill(n, f));
    for simd in [false, has_simd()] {
        let grads = gradients([&q, &k, &v], &g, params(1.0, causal, false), ALL, simd)?;
        check(grads.map(|x| to_f32(&x.unwrap())), &format!("{nq}x{nkv}x{d} simd={simd}"));
    }
    Ok(())
}

/// One visible key has weight 1 whatever the scores are, so the output is its value: nothing flows to `q` and `k`,
/// and `dV` is the output gradient.
#[test]
fn a_lone_key_takes_the_whole_gradient_exactly() -> Result<()> {
    let one = |_: usize, _: usize| 1.0;
    // Sums over the features that cancel only if they are added in the same order everywhere.
    let cancel = |at: [usize; 3]| {
        move |_: usize, i: usize| match at.map(|x| x == i) {
            [true, ..] => 1e8,
            [_, true, _] => -1e8,
            [.., true] => 1.0,
            _ => 0.0,
        }
    };
    for nq in [1, 8, 17] {
        let exact = |[dq, dk, dv]: [Vec<f32>; 3], ctx: &str| {
            assert!(dq.iter().chain(&dk).all(|&x| x == 0.0), "{ctx}: {:?}", &dq[..4]);
            assert!(dv.iter().all(|&x| x == nq as f32), "{ctx}: {:?}", &dv[..4]);
        };
        // Scores and values that span two depth blocks of the GEMM, and values that span two vectors.
        each_kernel_set([nq, 1, 258], None, [&one, &cancel([0, 256, 257]), &one, &one], exact)?;
        each_kernel_set([nq, 1, 258], None, [&one, &one, &cancel([0, 256, 257]), &one], exact)?;
        each_kernel_set([nq, 1, 17], None, [&one, &one, &cancel([0, 1, 16]), &one], exact)?;
        // A score of -3.4e37 is low but finite, so the query is not empty.
        each_kernel_set([nq, 1, 17], None, [&one, &|_, _| -2e36, &one, &one], exact)?;
    }
    // The first row of a causal mask, with an output gradient for that row alone.
    let noise = |seed: usize| move |n: usize, i: usize| (((n * 977 + i) * 7919 + seed) % 1013) as f32 - 506.0;
    for d in [17, 300] {
        let g = |n: usize, i: usize| if n == 0 { noise(3)(n, i) } else { 0.0 };
        each_kernel_set([40, 40, d], Some(0), [&noise(0), &noise(1), &noise(2), &g], |[dq, dk, dv], ctx| {
            assert!(dq.iter().chain(&dk).all(|&x| x == 0.0), "{ctx}");
            assert!(dv.iter().enumerate().all(|(i, &x)| x == g(i / d, i % d)), "{ctx}");
        })?;
    }
    Ok(())
}

#[test]
fn a_dominant_key_takes_the_whole_gradient_exactly() -> Result<()> {
    let noise =
        |seed: usize| move |n: usize, i: usize| (((n * 977 + i) * 7919 + seed) % 1013) as f32 / 506.5 - 1.0;
    let (nq, nkv, chosen) = (9, 20, 13);
    for d in [255, 300, 512, 1024] {
        // Every query is a noisy copy of one direction, and one key is that direction, much larger.
        let q = |n: usize, i: usize| noise(5)(0, i) + 0.01 * noise(6)(n, i);
        let k = |n: usize, i: usize| if n == chosen { 1e4 * noise(5)(0, i) } else { noise(7)(n, i) };
        let g = noise(8);
        each_kernel_set([nq, nkv, d], None, [&q, &k, &noise(9), &g], |[dq, dk, dv], ctx| {
            assert!(dq.iter().chain(&dk).all(|&x| x == 0.0), "{ctx}");
            for (i, &x) in dv.iter().enumerate() {
                let want = if i / d == chosen { (0..nq).map(|n| f64::from(g(n, i % d))).sum() } else { 0.0 };
                assert!((f64::from(x) - want).abs() <= 1e-6 * nq as f64, "{ctx} dv[{i}]: {x} vs {want}");
            }
        })?;
    }
    Ok(())
}

#[test]
fn half_precision_gradients_match_the_f64_reference() -> Result<()> {
    use crate::DType::{F16, F32};
    let mut rng = Rng::seed(47);
    for case in [(1, 2, 70, 101, 20, None), (2, 1, 33, 40, 64, Some(7))] {
        let half = |x: Tensor| x.to_dtype(F16).unwrap();
        let x = inputs(case, &mut rng).map(|x| half(x).requires_grad_());
        let (p, g) = (params(0.2, case.5, false), half(output_gradient(case, false, &mut rng)));
        let y = Tensor::flash_attn_with(&x[0], &x[1], &x[2], p.scale, p.causal, p.past_len, false)?;
        let grads = y.backward_with(&g)?;
        let [q, k, v] = x.each_ref().map(|x| x.detach().to_dtype(F32).unwrap());
        let want = reference([&q, &k, &v], Some(&g.to_dtype(F32)?), p);
        for ((x, want), name) in x.iter().zip(&want.grads).zip(["dq", "dk", "dv"]) {
            let got = grads.get(x).unwrap();
            assert_eq!(got.dtype(), F16);
            // The saved output is rounded to eleven bits.
            assert_near(&to_f32(&got.to_dtype(F32)?), want, 2e-3, &format!("{case:?} {name}"));
        }
    }
    Ok(())
}

#[test]
fn strided_inputs_and_gradients_match_contiguous_copies() -> Result<()> {
    let mut rng = Rng::seed(44);
    let t = Tensor::randn([1, 60, 3, 4 * 24], 0., 0.8, &mut rng).transpose(1, 2)?;
    let [q, k, v, g] = [0, 1, 2, 3].map(|i| t.narrow(3, i * 24, 24).unwrap());
    let (p, copies) = (params(0.2, None, false), [&q, &k, &v, &g].map(|x| x.contiguous().unwrap()));
    let want = gradients([&copies[0], &copies[1], &copies[2]], &copies[3], p, ALL, has_simd())?;
    let got = gradients([&q, &k, &v], &g, p, ALL, has_simd())?;
    for (got, want) in got.iter().zip(&want) {
        assert_tensor_bits_eq(got.as_ref().unwrap(), want.as_ref().unwrap(), "strided");
    }
    Ok(())
}

#[test]
fn hidden_keys_and_dominant_logits_do_not_poison_gradients() -> Result<()> {
    let (mut rng, inf) = (Rng::seed(45), f32::INFINITY);
    let (nq, nkv, d) = (40, 45, 6);
    let edit = |x: &Tensor, edits: &[(usize, f32)]| {
        let mut data = to_f32(x);
        edits.iter().for_each(|&(i, value)| data[i] = value);
        Tensor::from_vec(data, x.shape()).unwrap()
    };
    let case = (1, 1, nq, nkv, d, Some(2));
    let [q, k, v] = inputs(case, &mut rng);
    let g = output_gradient(case, false, &mut rng);
    let p = params(0.5, case.5, false);
    // Key 30 and value 35 are visible from queries 28 and 33 on. Queries 3 and 38 are poisoned themselves.
    let q = edit(&q, &[(3 * d, f32::NAN), (38 * d + 1, inf), (5 * d, 1e12), (6 * d, -1e12)]);
    let (k, v) = (edit(&k, &[(30 * d, inf)]), edit(&v, &[(35 * d + 2, f32::NAN), (35 * d + 3, inf)]));
    let g = edit(&g, &[(20 * d, inf)]);
    let want = reference([&q, &k, &v], Some(&g), p);
    let finite = |x: &[f64]| x.chunks(d).filter(|row| row.iter().all(|x| x.is_finite())).count();
    assert_eq!((finite(&want.grads[0]), finite(&want.grads[1])), (26, 3));
    let got = gradients([&q, &k, &v], &g, p, ALL, has_simd())?;
    assert_matches(&got, &want, 3e-6, "poisoned");
    Ok(())
}

#[test]
fn queries_that_saw_no_key_have_no_gradient() -> Result<()> {
    let mut rng = Rng::seed(46);
    let case = (1, 1, 34, 50, 8, Some(1));
    let [q, k, v] = inputs(case, &mut rng);
    let (p, g) = (params(0.4, case.5, false), output_gradient(case, false, &mut rng));
    let (o, lse) = forward([&q, &k, &v], p)?;
    let dead = [0usize, 9, 33];
    // Marking queries as empty is the same as giving them no output gradient, even if they hold NaN.
    let (mut lse, mut q_nan, mut g_zero) = (to_f32(&lse.unwrap()), to_f32(&q), to_f32(&g));
    for r in dead {
        lse[r] = f32::NEG_INFINITY;
        q_nan[r * 8..][..8].fill(f32::NAN);
        g_zero[r * 8..][..8].fill(0.0);
    }
    let (lse, q_nan) = (Tensor::from_vec(lse, [1, 1, 34])?, Tensor::from_vec(q_nan, q.shape())?);
    let want = gradients([&q, &k, &v], &Tensor::from_vec(g_zero, g.shape())?, p, ALL, has_simd())?;
    let got = backward_impl([&q_nan, &k, &v, &o, &g, &lse], p, ALL, has_simd())?;
    for (got, want) in got.iter().zip(&want) {
        let want: Vec<f64> = to_f32(want.as_ref().unwrap()).into_iter().map(f64::from).collect();
        assert_near(&to_f32(got.as_ref().unwrap()), &want, 1e-7, "empty queries");
    }
    Ok(())
}

#[test]
fn empty_shapes_have_zero_gradients() -> Result<()> {
    for dims in [[0, 1, 4, 4], [1, 0, 4, 4], [1, 1, 4, 0]] {
        let (x, p) = (Tensor::zeros(dims), params(1.0, None, false));
        let grads = gradients([&x; 3], &x, p, [true, false, true], has_simd())?;
        assert!(grads[1].is_none());
        assert!([&grads[0], &grads[2]].into_iter().flatten().all(|g| g.dims() == dims));
    }
    Ok(())
}
