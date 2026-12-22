//! CPU inference conv Winograd dispatch, transformed-weight cache, and overflow/non-finite fallback tests.

use super::CpuBackend;
use super::conv::{pointwise_pack_count, transform4_attempts, winograd_calls, winograd4_calls};
use crate::backend::Backend;
use crate::rng::Rng;
use crate::{Conv2dParams, CpuStorage, Storage, Tensor, UnaryOp, no_grad};

const P: Conv2dParams = Conv2dParams { stride: [1, 1], padding: [1, 1], dilation: [1, 1], groups: 1 };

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
fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}
fn to_f32(t: Tensor) -> Vec<f32> {
    t.to_vec::<f32>().unwrap()
}
fn act_vec(x: &Tensor, w: &Tensor, b: Option<&Tensor>, p: &Conv2dParams, act: Option<UnaryOp>) -> Vec<f32> {
    to_f32(x.conv2d_act(w, b, p, act).unwrap())
}
fn conv_act(x: &Tensor, w: &Tensor, b: &Tensor) -> (Vec<u32>, [usize; 2]) {
    counting(|| bits(&act_vec(x, w, Some(b), &P, Some(UnaryOp::Silu))))
}
fn fresh(t: &Tensor) -> Tensor {
    Tensor::from_vec(t.to_vec::<f32>().unwrap(), t.dims().to_vec()).unwrap()
}
fn assert_sites_64x40(got: &[f32], want: &[f32], sites: &[usize]) {
    for &s in sites {
        for oc in 0..64 {
            assert_eq!(got[oc * 1600 + s].to_bits(), want[oc * 1600 + s].to_bits());
        }
    }
}

#[test]
fn winograd_dispatch_cache_and_edge_cases() {
    let mut rng = Rng::seed(1);
    for (c, hw, expect_f4) in [(32usize, 32usize, false), (64, 40, true)] {
        let (x, w, b) = (
            Tensor::randn([1, c, hw, hw], 0.0, 1.0, &mut rng),
            Tensor::randn([c, c, 3, 3], 0.0, 0.1, &mut rng),
            Tensor::randn([c], 0.0, 0.1, &mut rng),
        );
        let (direct, calls) = counting(|| to_f32(x.conv2d_with(&w, Some(&b), &P).unwrap()));
        assert_eq!(calls, [0, 0]);
        let _g = no_grad();
        let ((wino, calls4), calls) = counting(|| counting4(|| act_vec(&x, &w, Some(&b), &P, None)));
        assert_eq!((calls, calls4), ([1, 1], if expect_f4 { [1, 1] } else { [0, 0] }));
        assert!(direct.iter().all(|v| v.is_finite()) && wino.iter().all(|v| v.is_finite()));
        assert!(direct.iter().zip(&wino).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) < 1e-4);
        assert!(direct.iter().zip(&wino).any(|(a, b)| a.to_bits() != b.to_bits()));
    }

    // Transformed-weight cache follows writes, updates, and subviews.
    let (x, w, b) = (
        Tensor::randn([2, 32, 34, 33], 0.0, 1.0, &mut rng),
        Tensor::randn([32, 32, 3, 3], 0.0, 0.1, &mut rng),
        Tensor::randn([32], 0.0, 0.1, &mut rng),
    );
    let _g = no_grad();
    let (first, calls) = conv_act(&x, &w, &b);
    assert_eq!(calls, [1, 1]);
    assert_eq!(conv_act(&x, &w, &b), (first.clone(), [0, 1]));
    assert_eq!(conv_act(&x, &fresh(&w), &b), (first.clone(), [1, 1]));
    let w2 = Tensor::randn([32, 32, 3, 3], 0.0, 0.1, &mut rng);
    w.copy_from(&w2).unwrap();
    let (after_copy, calls) = conv_act(&x, &w, &b);
    assert!(
        calls == [1, 1]
            && after_copy != first
            && after_copy == conv_act(&x, &w2, &b).0
            && conv_act(&x, &w, &b) == (after_copy, [0, 1])
    );
    w.update_f32(|v| v.iter_mut().for_each(|e| *e *= -2.0)).unwrap();
    let (after_upd, calls) = conv_act(&x, &w, &b);
    assert!(calls == [1, 1] && after_upd == conv_act(&x, &fresh(&w), &b).0);
    w.sub_assign(&w2).unwrap();
    let (after_sub, calls) = conv_act(&x, &w, &b);
    assert!(calls == [1, 1] && after_sub == conv_act(&x, &fresh(&w), &b).0);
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
        let direct = to_f32(x.conv2d_with(&w, Some(&b), &p).unwrap());
        let ((got, c4), c2) = counting(|| counting4(|| act_vec(&x, &w, Some(&b), &p, None)));
        assert_eq!((c2, c4, bits(&got)), ([0, 0], [0, 0], bits(&direct)));
    }
    let (xp, bp) =
        (Tensor::randn([1, 64, 33, 35], 0.0, 1.0, &mut rng), Tensor::randn([64], 0.0, 0.1, &mut rng));
    for padding in [[0, 0], [2, 2], [5, 5], [0, 2]] {
        let (p, w) = (Conv2dParams { padding, ..P }, Tensor::randn([64, 64, 3, 3], 0.0, 0.1, &mut rng));
        let (direct, (got, c4)) = (
            to_f32(xp.conv2d_with(&w, Some(&bp), &p).unwrap()),
            counting4(|| act_vec(&xp, &w, Some(&bp), &p, None)),
        );
        assert_eq!(c4, [1, 1]);
        assert!(
            direct.iter().all(|v| v.is_finite())
                && got.iter().all(|v| v.is_finite())
                && direct.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) < 2e-4
        );
    }
}

#[test]
fn winograd_overflow_cancellation_and_nonfinite_fallbacks() {
    let _g = no_grad();
    // 1. Large finite weight falls back without NaN and caches failure.
    let mut w_data = vec![0.0f32; 64 * 64 * 9];
    w_data[0] = 1e38_f32;
    let (w, x_zero) = (Tensor::from_vec(w_data, [64, 64, 3, 3]).unwrap(), Tensor::zeros([1, 64, 40, 40]));
    let direct_zero = to_f32(x_zero.conv2d_with(&w, None, &P).unwrap());
    for pass in 0..2 {
        let before = transform4_attempts();
        let (got, c4) = counting4(|| act_vec(&x_zero, &w, None, &P, None));
        assert_eq!(
            (transform4_attempts() - before, c4, bits(&got)),
            (usize::from(pass == 0), [0, 0], bits(&direct_zero))
        );
    }
    let (at, before) = (Tensor::from_vec(vec![0u32, 41, 1599], [3]).unwrap(), transform4_attempts());
    let ((gt, c4t), (ga, c4a)) = (
        counting4(|| to_f32(x_zero.conv2d_act_at_tiles(&w, None, &P, None, &at).unwrap())),
        counting4(|| to_f32(x_zero.conv2d_act_at(&w, None, &P, None, &at).unwrap())),
    );
    assert_eq!((transform4_attempts() - before, c4t, c4a), (0, [0, 0], [0, 0]));
    assert_sites_64x40(&gt, &direct_zero, &[0, 41, 1599]);
    assert_sites_64x40(&ga, &direct_zero, &[0, 41, 1599]);
    let x_small = Tensor::full([1, 64, 40, 40], 1e-10_f32);
    let (got_s, c4s) = counting4(|| act_vec(&x_small, &w, None, &P, None));
    assert_eq!((c4s, bits(&got_s)), ([0, 0], bits(&to_f32(x_small.conv2d_with(&w, None, &P).unwrap()))));

    // 2. Transform-domain GEMM overflow falls back per tile.
    let (mut wd, mut xd) = (vec![0.0f32; 64 * 64 * 9], vec![0.0f32; 64 * 40 * 40]);
    (wd[0], xd[5 * 40 + 5]) = (2e37_f32, 2.0_f32);
    let (w, x) =
        (Tensor::from_vec(wd, [64, 64, 3, 3]).unwrap(), Tensor::from_vec(xd, [1, 64, 40, 40]).unwrap());
    let sidx = [4 * 40 + 4, 6 * 40 + 6, 0, 39 * 40 + 39];
    let at = Tensor::from_vec(sidx.map(|s| s as u32).to_vec(), [4]).unwrap();
    for (i, act) in
        [None, Some(UnaryOp::Relu), Some(UnaryOp::Silu), Some(UnaryOp::Sigmoid)].into_iter().enumerate()
    {
        let (dense, c4) = counting4(|| act_vec(&x, &w, None, &P, act));
        assert!(c4 == [usize::from(i == 0), 1] && dense.iter().all(|v| v.is_finite()));
        if act.is_none() || act == Some(UnaryOp::Relu) {
            assert_eq!((dense[4 * 40 + 4], dense[6 * 40 + 6]), (0.0, 4e37_f32));
        }
        let (st, c4t) = counting4(|| to_f32(x.conv2d_act_at_tiles(&w, None, &P, act, &at).unwrap()));
        assert_eq!(c4t, [0, 1]);
        assert_sites_64x40(&st, &dense, &sidx);
        let (sr, c4r) = counting4(|| to_f32(x.conv2d_act_at(&w, None, &P, act, &at).unwrap()));
        assert_eq!(c4r, [0, 0]);
        if act.is_none() || act == Some(UnaryOp::Relu) {
            assert_eq!((sr[4 * 40 + 4], sr[6 * 40 + 6]), (0.0, 4e37_f32));
        }
    }
    let mut x_huge = vec![0.0f32; 64 * 40 * 40];
    x_huge[5 * 40 + 5] = 3e38_f32;
    let (got, c4) = counting4(|| {
        act_vec(
            &Tensor::from_vec(x_huge, [1, 64, 40, 40]).unwrap(),
            &Tensor::zeros([64, 64, 3, 3]),
            None,
            &P,
            None,
        )
    });
    assert!(c4 == [1, 1] && got.iter().all(|&v| v.to_bits() == 0));

    // 3. Direct fallback cancellation stays finite.
    let (site, bias) = (4 * 40 + 4, Tensor::full([64], 0.5f32));
    let at1 = Tensor::from_vec(vec![site as u32], [1]).unwrap();
    for (av, aw, bv, bw) in [(-2e38_f32, 1.0f32, 2e38_f32, 2.0f32), (2e38_f32, 2.0f32, -2e38_f32, 1.0f32)] {
        let (mut wd, mut xd) = (vec![0.0f32; 64 * 64 * 9], vec![0.0f32; 64 * 40 * 40]);
        (wd[0], wd[9], xd[3 * 40 + 3], xd[1600 + 3 * 40 + 3]) = (aw, bw, av, bv);
        let (w, x) =
            (Tensor::from_vec(wd, [64, 64, 3, 3]).unwrap(), Tensor::from_vec(xd, [1, 64, 40, 40]).unwrap());
        for (i, (bo, act)) in [(None, None), (Some(&bias), Some(UnaryOp::Silu))].into_iter().enumerate() {
            let (dense, c4) = counting4(|| act_vec(&x, &w, bo, &P, act));
            assert!(
                c4 == [usize::from(i == 0), 1]
                    && dense.iter().all(|v| v.is_finite())
                    && dense[site] == 2e38_f32
            );
            let (sparse, c4a) = counting4(|| to_f32(x.conv2d_act_at_tiles(&w, bo, &P, act, &at1).unwrap()));
            assert_eq!(c4a, [0, 1]);
            assert_sites_64x40(&sparse, &dense, &[site]);
        }
    }

    // 4. F(2x2) non-finite weight preserves inf without NaN.
    let (mut xd, mut wd) = (vec![0.0f32; 16 * 34 * 34], vec![0.0f32; 8 * 16 * 9]);
    let pat = [1.0f32, 1.0, 0.0, 1.0];
    for r in 0..4 {
        for c in 0..4 {
            xd[r * 34 + c] = pat[r] * pat[c];
        }
    }
    wd[4] = f32::INFINITY;
    let ((got, c4), c2) = counting(|| {
        counting4(|| {
            act_vec(
                &Tensor::from_vec(xd, [1, 16, 34, 34]).unwrap(),
                &Tensor::from_vec(wd, [8, 16, 3, 3]).unwrap(),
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
    // Winograd F(4x4) triggers on exact 20x20 when C*O >= 8192 and stays on F(2x2) below it or for 20x22.
    for (c, o, h, w, expect_f4) in [
        (192usize, 192usize, 20usize, 20usize, true),
        (256, 64, 20, 20, true),
        (64, 64, 20, 20, false),
        (192, 192, 20, 22, false),
    ] {
        let (x, wt, b) = (
            Tensor::randn([1, c, h, w], 0.0, 1.0, &mut rng),
            Tensor::randn([o, c, 3, 3], 0.0, 0.05, &mut rng),
            Tensor::randn([o], 0.0, 0.1, &mut rng),
        );
        let direct = to_f32(x.conv2d_with(&wt, Some(&b), &P).unwrap());
        let _g = no_grad();
        let (got, c4) = counting4(|| act_vec(&x, &wt, Some(&b), &P, None));
        assert_eq!(c4, if expect_f4 { [1, 1] } else { [0, 0] }, "{c}->{o} {h}x{w}");
        let max_err = direct.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(max_err < 2e-4, "{c}->{o} {h}x{w} max_err={max_err}");
    }

    // Cached MR-packed A weights for inference 1x1 convs: bit-exact with direct, cached across calls,
    // invalidated on every write path, and bypassed when grad is enabled.
    let p1 = Conv2dParams { stride: [1, 1], padding: [0, 0], dilation: [1, 1], groups: 1 };
    let (x, w, b) = (
        Tensor::randn([1, 64, 20, 20], 0.0, 1.0, &mut rng),
        Tensor::randn([65, 64, 1, 1], 0.0, 0.1, &mut rng),
        Tensor::randn([65], 0.0, 0.1, &mut rng),
    );
    let direct_grad = bits(&act_vec(&x, &w, Some(&b), &p1, Some(UnaryOp::Silu)));
    let before = pointwise_pack_count();
    {
        let _g = no_grad();
        let first = bits(&act_vec(&x, &w, Some(&b), &p1, Some(UnaryOp::Silu)));
        assert_eq!(pointwise_pack_count() - before, 1);
        assert_eq!(first, direct_grad);
        let second = bits(&act_vec(&x, &w, Some(&b), &p1, Some(UnaryOp::Silu)));
        assert_eq!(pointwise_pack_count() - before, 1);
        assert_eq!(second, first);

        let w2 = Tensor::randn([65, 64, 1, 1], 0.0, 0.1, &mut rng);
        w.copy_from(&w2).unwrap();
        let after_copy = bits(&act_vec(&x, &w, Some(&b), &p1, Some(UnaryOp::Silu)));
        assert_eq!(pointwise_pack_count() - before, 2);
        assert_ne!(after_copy, first);
        assert_eq!(after_copy, bits(&act_vec(&x, &w2, Some(&b), &p1, Some(UnaryOp::Silu))));

        w.update_f32(|v| v.iter_mut().for_each(|e| *e *= -0.5)).unwrap();
        let after_upd = bits(&act_vec(&x, &w, Some(&b), &p1, Some(UnaryOp::Silu)));
        assert_eq!(pointwise_pack_count() - before, 4); // +1 for w2 above, +1 for w after update
        assert_eq!(after_upd, bits(&act_vec(&x, &fresh(&w), Some(&b), &p1, Some(UnaryOp::Silu))));

        w.sub_assign(&w2).unwrap();
        let after_sub = bits(&act_vec(&x, &w, Some(&b), &p1, Some(UnaryOp::Silu)));
        assert_eq!(after_sub, bits(&act_vec(&x, &fresh(&w), Some(&b), &p1, Some(UnaryOp::Silu))));
    }
    // Re-running with grad enabled must not pack or populate the cache.
    let before_grad = pointwise_pack_count();
    let _ = act_vec(&x, &w, Some(&b), &p1, Some(UnaryOp::Silu));
    assert_eq!(pointwise_pack_count(), before_grad);
}
