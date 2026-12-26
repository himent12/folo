//! CPU inference conv Winograd dispatch, transformed-weight cache, and overflow/non-finite fallback tests.

use super::CpuBackend;
use super::conv::{pointwise_pack_count, transform4_attempts, winograd_calls, winograd4_calls};
use super::sites_tests::{P3 as P, assert_sites_bits, at_tensor};
use super::test_support::{assert_bits_eq, assert_max_err, bits, sparse_tensor, to_f32};
use crate::backend::Backend;
use crate::rng::Rng;
use crate::{Conv2dParams, CpuStorage, Storage, Tensor, UnaryOp, no_grad};

fn count_with<R>(get: fn() -> [usize; 2], f: impl FnOnce() -> R) -> (R, [usize; 2]) {
    let (b, r) = (get(), f());
    let a = get();
    (r, [a[0] - b[0], a[1] - b[1]])
}
fn counting<R>(f: impl FnOnce() -> R) -> (R, [usize; 2]) {
    count_with(winograd_calls, f)
}
fn counting4<R>(f: impl FnOnce() -> R) -> (R, [usize; 2]) {
    count_with(winograd4_calls, f)
}
fn act_vec(x: &Tensor, w: &Tensor, b: Option<&Tensor>, p: &Conv2dParams, act: Option<UnaryOp>) -> Vec<f32> {
    to_f32(&x.conv2d_act(w, b, p, act).unwrap())
}
fn act_p(x: &Tensor, w: &Tensor, b: Option<&Tensor>, act: Option<UnaryOp>) -> Vec<f32> {
    act_vec(x, w, b, &P, act)
}
fn conv_act(x: &Tensor, w: &Tensor, b: &Tensor) -> (Vec<u32>, [usize; 2]) {
    counting(|| bits(&act_p(x, w, Some(b), Some(UnaryOp::Silu))))
}
fn fresh(t: &Tensor) -> Tensor {
    Tensor::from_vec(to_f32(t), t.dims().to_vec()).unwrap()
}
pub(super) fn conv_tri(
    [n, c, o, h, w, k]: [usize; 6],
    std_w: f32,
    rng: &mut Rng,
) -> (Tensor, Tensor, Tensor) {
    (
        Tensor::randn([n, c, h, w], 0.0, 1.0, rng),
        Tensor::randn([o, c, k, k], 0.0, std_w, rng),
        Tensor::randn([o], 0.0, 0.1, rng),
    )
}
fn assert_sites_64x40(got: &[f32], want: &[f32], sites: &[u32]) {
    assert_sites_bits(&bits(got), &bits(want), 64, 40, 40, sites);
}

fn check_weight_cache_writes(
    w: &Tensor,
    w2: &Tensor,
    scale: f32,
    first: &[u32],
    run: impl Fn(&Tensor) -> (Vec<u32>, usize),
) {
    w.copy_from(w2).unwrap();
    let (after_copy, c) = run(w);
    assert!(c == 1 && after_copy != first && after_copy == run(w2).0 && run(w) == (after_copy, 0));
    w.update_f32(|v| v.iter_mut().for_each(|e| *e *= scale)).unwrap();
    let (after_upd, c) = run(w);
    assert!(c == 1 && after_upd == run(&fresh(w)).0);
    w.sub_assign(w2).unwrap();
    let (after_sub, c) = run(w);
    assert!(c == 1 && after_sub == run(&fresh(w)).0);
}

#[test]
fn winograd_dispatch_cache_and_edge_cases() {
    let mut rng = Rng::seed(1);
    for (c, hw, expect_f4) in [(32usize, 32usize, false), (64, 40, true)] {
        let (x, w, b) = conv_tri([1, c, c, hw, hw, 3], 0.1, &mut rng);
        let (direct, calls) = counting(|| to_f32(&x.conv2d_with(&w, Some(&b), &P).unwrap()));
        assert_eq!(calls, [0, 0]);
        let _g = no_grad();
        let ((wino, calls4), calls) = counting(|| counting4(|| act_p(&x, &w, Some(&b), None)));
        assert_eq!((calls, calls4), ([1, 1], if expect_f4 { [1, 1] } else { [0, 0] }));
        assert_max_err(&wino, &direct, 1e-4, "wino dispatch");
        assert!(direct.iter().zip(&wino).any(|(a, b)| a.to_bits() != b.to_bits()));
    }

    // Transformed-weight cache follows writes, updates, and subviews.
    let (x, w, b) = conv_tri([2, 32, 32, 34, 33, 3], 0.1, &mut rng);
    let _g = no_grad();
    let (first, calls) = conv_act(&x, &w, &b);
    assert_eq!(calls, [1, 1]);
    assert_eq!(conv_act(&x, &w, &b), (first.clone(), [0, 1]));
    assert_eq!(conv_act(&x, &fresh(&w), &b), (first.clone(), [1, 1]));
    let w2 = Tensor::randn([32, 32, 3, 3], 0.0, 0.1, &mut rng);
    check_weight_cache_writes(&w, &w2, -2.0, &first, |wt| {
        let (out, c) = conv_act(&x, wt, &b);
        assert_eq!(c[1], 1);
        (out, c[0])
    });
    let both = Tensor::randn([64, 32, 3, 3], 0.0, 0.1, &mut rng);
    let (lo, hi) = (both.narrow(0, 0, 32).unwrap(), both.narrow(0, 32, 32).unwrap());
    let (want_lo, want_hi) = (conv_act(&x, &fresh(&lo), &b).0, conv_act(&x, &fresh(&hi), &b).0);
    for t in [1, 0] {
        assert_eq!(
            (conv_act(&x, &lo, &b), conv_act(&x, &hi, &b)),
            ((want_lo.clone(), [t, 1]), (want_hi.clone(), [t, 1]))
        );
    }

    // Rebound view does not hit stale cache.
    let (x1, w1, zeros) = (
        Tensor::ones([1, 64, 4, 4]),
        Tensor::ones([64, 64, 3, 3]),
        Storage::Cpu(CpuStorage::F32(vec![0.0; 64 * 64 * 9])),
    );
    let run_rebind = |rebind: bool| {
        counting(|| {
            x1.with_view(|xv| {
                w1.with_view(|wv| {
                    let mut wv = wv;
                    if rebind {
                        wv.storage = &zeros;
                    }
                    let Storage::Cpu(CpuStorage::F32(v)) =
                        CpuBackend.conv2d_act(xv, wv, None, &P, None).unwrap()
                    else {
                        unreachable!()
                    };
                    v
                })
            })
        })
    };
    let ((ones, c1), (zero, c2)) = (run_rebind(false), run_rebind(true));
    assert_eq!((c1, &ones[..4], ones[5], c2), ([1, 1], &[256.0, 384.0, 384.0, 256.0][..], 576.0, [1, 1]));
    assert!(zero.iter().all(|&v| v == 0.0) && run_rebind(false) == (ones, [0, 1]));

    // Bypass shapes & F(4x4) non-default padding.
    for p in [
        Conv2dParams { groups: 2, ..P },
        Conv2dParams { padding: [2, 2], dilation: [2, 2], ..P },
        Conv2dParams { stride: [2, 2], ..P },
    ] {
        let (x, w, b) = (
            Tensor::randn([1, 64, 32, 32], 0.0, 1.0, &mut rng),
            Tensor::randn([64, 64 / p.groups, 3, 3], 0.0, 0.1, &mut rng),
            Tensor::randn([64], 0.0, 0.1, &mut rng),
        );
        let direct = to_f32(&x.conv2d_with(&w, Some(&b), &p).unwrap());
        let ((got, c4), c2) = counting(|| counting4(|| act_vec(&x, &w, Some(&b), &p, None)));
        assert_eq!((c2, c4), ([0, 0], [0, 0]));
        assert_bits_eq(&got, &direct, "bypass");
    }
    let (xp, bp) =
        (Tensor::randn([1, 64, 33, 35], 0.0, 1.0, &mut rng), Tensor::randn([64], 0.0, 0.1, &mut rng));
    for padding in [[0, 0], [2, 2], [5, 5], [0, 2]] {
        let (p, w) = (Conv2dParams { padding, ..P }, Tensor::randn([64, 64, 3, 3], 0.0, 0.1, &mut rng));
        let (direct, (got, c4)) = (
            to_f32(&xp.conv2d_with(&w, Some(&bp), &p).unwrap()),
            counting4(|| act_vec(&xp, &w, Some(&bp), &p, None)),
        );
        assert_eq!(c4, [1, 1]);
        assert_max_err(&got, &direct, 2e-4, "f4 pad");
    }
}

#[test]
fn winograd_overflow_cancellation_and_nonfinite_fallbacks() {
    let _g = no_grad();
    // 1. Large finite weight falls back without NaN and caches failure.
    let (w, x_zero) = (sparse_tensor([64, 64, 3, 3], &[(0, 1e38_f32)]), Tensor::zeros([1, 64, 40, 40]));
    let direct_zero = to_f32(&x_zero.conv2d_with(&w, None, &P).unwrap());
    for pass in 0..2 {
        let before = transform4_attempts();
        let (got, c4) = counting4(|| act_p(&x_zero, &w, None, None));
        assert_eq!((transform4_attempts() - before, c4), (usize::from(pass == 0), [0, 0]));
        assert_bits_eq(&got, &direct_zero, "large weight");
    }
    let (at, before) = (at_tensor(&[0, 41, 1599]), transform4_attempts());
    let ((gt, c4t), (ga, c4a)) = (
        counting4(|| to_f32(&x_zero.conv2d_act_at_tiles(&w, None, &P, None, &at).unwrap())),
        counting4(|| to_f32(&x_zero.conv2d_act_at(&w, None, &P, None, &at).unwrap())),
    );
    assert_eq!((transform4_attempts() - before, c4t, c4a), (0, [0, 0], [0, 0]));
    assert_sites_64x40(&gt, &direct_zero, &[0, 41, 1599]);
    assert_sites_64x40(&ga, &direct_zero, &[0, 41, 1599]);
    let x_small = Tensor::full([1, 64, 40, 40], 1e-10_f32);
    let (got_s, c4s) = counting4(|| act_p(&x_small, &w, None, None));
    assert_eq!(c4s, [0, 0]);
    assert_bits_eq(&got_s, &to_f32(&x_small.conv2d_with(&w, None, &P).unwrap()), "x_small");

    // 2. Transform-domain GEMM overflow falls back per tile.
    let (w, x) = (
        sparse_tensor([64, 64, 3, 3], &[(0, 2e37_f32)]),
        sparse_tensor([1, 64, 40, 40], &[(5 * 40 + 5, 2.0)]),
    );
    let sidx = [4 * 40 + 4, 6 * 40 + 6, 0, 39 * 40 + 39];
    let at = at_tensor(&sidx);
    for (i, act) in
        [None, Some(UnaryOp::Relu), Some(UnaryOp::Silu), Some(UnaryOp::Sigmoid)].into_iter().enumerate()
    {
        let (dense, c4) = counting4(|| act_p(&x, &w, None, act));
        assert!(c4 == [usize::from(i == 0), 1] && dense.iter().all(|v| v.is_finite()));
        if act.is_none() || act == Some(UnaryOp::Relu) {
            assert_eq!((dense[4 * 40 + 4], dense[6 * 40 + 6]), (0.0, 4e37_f32));
        }
        let (st, c4t) = counting4(|| to_f32(&x.conv2d_act_at_tiles(&w, None, &P, act, &at).unwrap()));
        assert_eq!(c4t, [0, 1]);
        assert_sites_64x40(&st, &dense, &sidx);
        let (sr, c4r) = counting4(|| to_f32(&x.conv2d_act_at(&w, None, &P, act, &at).unwrap()));
        assert_eq!(c4r, [0, 0]);
        if act.is_none() || act == Some(UnaryOp::Relu) {
            assert_eq!((sr[4 * 40 + 4], sr[6 * 40 + 6]), (0.0, 4e37_f32));
        }
    }
    let (got, c4) = counting4(|| {
        act_p(
            &sparse_tensor([1, 64, 40, 40], &[(5 * 40 + 5, 3e38_f32)]),
            &Tensor::zeros([64, 64, 3, 3]),
            None,
            None,
        )
    });
    assert!(c4 == [1, 1] && got.iter().all(|&v| v.to_bits() == 0));

    // 3. Direct fallback cancellation stays finite.
    let (site, bias) = (4 * 40 + 4, Tensor::full([64], 0.5f32));
    let at1 = at_tensor(&[site as u32]);
    for (av, aw, bv, bw) in [(-2e38_f32, 1.0f32, 2e38_f32, 2.0f32), (2e38_f32, 2.0f32, -2e38_f32, 1.0f32)] {
        let w = sparse_tensor([64, 64, 3, 3], &[(0, aw), (9, bw)]);
        let x = sparse_tensor([1, 64, 40, 40], &[(3 * 40 + 3, av), (1600 + 3 * 40 + 3, bv)]);
        for (i, (bo, act)) in [(None, None), (Some(&bias), Some(UnaryOp::Silu))].into_iter().enumerate() {
            let (dense, c4) = counting4(|| act_p(&x, &w, bo, act));
            assert!(
                c4 == [usize::from(i == 0), 1]
                    && dense.iter().all(|v| v.is_finite())
                    && dense[site] == 2e38_f32
            );
            let (sparse, c4a) = counting4(|| to_f32(&x.conv2d_act_at_tiles(&w, bo, &P, act, &at1).unwrap()));
            assert_eq!(c4a, [0, 1]);
            assert_sites_64x40(&sparse, &dense, &[site as u32]);
        }
    }

    // 4. F(2x2) non-finite weight preserves inf without NaN.
    let pat = [1.0f32, 1.0, 0.0, 1.0];
    let x_entries: Vec<(usize, f32)> =
        (0..4).flat_map(|r| (0..4).map(move |c| (r * 34 + c, pat[r] * pat[c]))).collect();
    let ((got, c4), c2) = counting(|| {
        counting4(|| {
            act_vec(
                &sparse_tensor([1, 16, 34, 34], &x_entries),
                &sparse_tensor([8, 16, 3, 3], &[(4, f32::INFINITY)]),
                None,
                &Conv2dParams { padding: [0, 0], ..P },
                None,
            )
        })
    });
    assert_eq!((c2, c4, got[0]), ([1, 1], [0, 0], f32::INFINITY));
}

#[test]
fn winograd4_20x20_dispatch_and_pointwise_packed_a_cache_invalidation() {
    let mut rng = Rng::seed(42);
    for (c, o, h, w, expect_f4) in [
        (192usize, 192usize, 20usize, 20usize, true),
        (256, 64, 20, 20, true),
        (64, 64, 20, 20, false),
        (192, 192, 20, 22, false),
    ] {
        let (x, wt, b) = conv_tri([1, c, o, h, w, 3], 0.05, &mut rng);
        let direct = to_f32(&x.conv2d_with(&wt, Some(&b), &P).unwrap());
        let _g = no_grad();
        let (got, c4) = counting4(|| act_p(&x, &wt, Some(&b), None));
        assert_eq!(c4, if expect_f4 { [1, 1] } else { [0, 0] }, "{c}->{o} {h}x{w}");
        assert_max_err(&got, &direct, 2e-4, &format!("{c}->{o} {h}x{w}"));
    }

    let p1 = Conv2dParams { stride: [1, 1], padding: [0, 0], dilation: [1, 1], groups: 1 };
    let (x, w, b) = conv_tri([1, 64, 65, 20, 20, 1], 0.1, &mut rng);
    let run = |wt: &Tensor| bits(&act_vec(&x, wt, Some(&b), &p1, Some(UnaryOp::Silu)));
    let (direct_grad, before) = (run(&w), pointwise_pack_count());
    {
        let _g = no_grad();
        let first = run(&w);
        assert_eq!((pointwise_pack_count() - before, &first), (1, &direct_grad));
        let second = run(&w);
        assert_eq!((pointwise_pack_count() - before, second), (1, first.clone()));

        let w2 = Tensor::randn([65, 64, 1, 1], 0.0, 0.1, &mut rng);
        check_weight_cache_writes(&w, &w2, -0.5, &first, |wt| {
            let b0 = pointwise_pack_count();
            let y = run(wt);
            (y, pointwise_pack_count() - b0)
        });
    }
    let before_grad = pointwise_pack_count();
    let _ = run(&w);
    assert_eq!(pointwise_pack_count(), before_grad);
}
