//! CPU inference conv Winograd dispatch and transformed-weight cache tests.

use super::CpuBackend;
use super::conv::{transform4_attempts, winograd_calls, winograd4_calls};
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
fn inference_conv_takes_winograd() {
    let mut rng = Rng::seed(1);
    for (c, hw, expect_f4) in [(32usize, 32usize, false), (64, 40, true)] {
        let x = Tensor::randn([1, c, hw, hw], 0.0, 1.0, &mut rng);
        let w = Tensor::randn([c, c, 3, 3], 0.0, 0.1, &mut rng);
        let b = Tensor::randn([c], 0.0, 0.1, &mut rng);
        let (direct, calls) = counting(|| x.conv2d_with(&w, Some(&b), &P).unwrap().to_vec::<f32>().unwrap());
        assert_eq!(calls, [0, 0], "autograd conv ran Winograd ({c}@{hw})");
        let _g = no_grad();
        let ((wino, calls4), calls) = counting(|| counting4(|| act_vec(&x, &w, Some(&b), &P, None)));
        assert_eq!(calls, [1, 1], "inference conv did not run Winograd ({c}@{hw})");
        assert_eq!(calls4, if expect_f4 { [1, 1] } else { [0, 0] });
        assert!(direct.iter().all(|v| v.is_finite()) && wino.iter().all(|v| v.is_finite()));
        let max_err = direct.iter().zip(&wino).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(max_err < 1e-4, "Winograd vs direct differ by {max_err} ({c}@{hw})");
        assert!(direct.iter().zip(&wino).any(|(a, b)| a.to_bits() != b.to_bits()));
    }
}

#[test]
fn transformed_weights_follow_the_weights() {
    let mut rng = Rng::seed(2);
    let x = Tensor::randn([2, 32, 34, 33], 0.0, 1.0, &mut rng);
    let w = Tensor::randn([32, 32, 3, 3], 0.0, 0.1, &mut rng);
    let b = Tensor::randn([32], 0.0, 0.1, &mut rng);
    let _g = no_grad();
    let (first, calls) = conv_act(&x, &w, &b);
    assert_eq!(calls, [1, 1]);
    assert_eq!(conv_act(&x, &w, &b), (first.clone(), [0, 1]));
    assert_eq!(conv_act(&x, &fresh(&w), &b), (first.clone(), [1, 1]));

    let w2 = Tensor::randn([32, 32, 3, 3], 0.0, 0.1, &mut rng);
    w.copy_from(&w2).unwrap();
    let (after_copy, calls) = conv_act(&x, &w, &b);
    assert_eq!(calls, [1, 1]);
    assert_ne!(after_copy, first);
    assert_eq!(after_copy, conv_act(&x, &w2, &b).0);
    assert_eq!(conv_act(&x, &w, &b), (after_copy, [0, 1]));

    w.update_f32(|v| v.iter_mut().for_each(|e| *e *= -2.0)).unwrap();
    let (after_update, calls) = conv_act(&x, &w, &b);
    assert_eq!(calls, [1, 1]);
    assert_eq!(after_update, conv_act(&x, &fresh(&w), &b).0);

    w.sub_assign(&w2).unwrap();
    let (after_sub, calls) = conv_act(&x, &w, &b);
    assert_eq!(calls, [1, 1]);
    assert_eq!(after_sub, conv_act(&x, &fresh(&w), &b).0);

    let both = Tensor::randn([64, 32, 3, 3], 0.0, 0.1, &mut rng);
    let (lo, hi) = (both.narrow(0, 0, 32).unwrap(), both.narrow(0, 32, 32).unwrap());
    let (want_lo, want_hi) = (conv_act(&x, &fresh(&lo), &b).0, conv_act(&x, &fresh(&hi), &b).0);
    for transforms in [1, 0] {
        assert_eq!(conv_act(&x, &lo, &b), (want_lo.clone(), [transforms, 1]));
        assert_eq!(conv_act(&x, &hi, &b), (want_hi.clone(), [transforms, 1]));
    }
}

#[test]
fn rebound_view_does_not_use_the_cache() {
    let x = Tensor::from_vec(vec![1f32; 64 * 4 * 4], vec![1, 64, 4, 4]).unwrap();
    let w = Tensor::from_vec(vec![1f32; 64 * 64 * 9], vec![64, 64, 3, 3]).unwrap();
    let zeros = Storage::Cpu(CpuStorage::F32(vec![0.0; 64 * 64 * 9]));
    let _g = no_grad();
    let run = |rebind: bool| {
        counting(|| {
            x.with_view(|xv| {
                w.with_view(|wv| {
                    let mut wv = wv;
                    if rebind {
                        wv.storage = &zeros;
                    }
                    match CpuBackend.conv2d_act(xv, wv, None, &P, None).unwrap() {
                        Storage::Cpu(CpuStorage::F32(v)) => v,
                        s => panic!("not f32: {s:?}"),
                    }
                })
            })
        })
    };
    let (ones, calls) = run(false);
    assert_eq!(calls, [1, 1]);
    assert_eq!((&ones[..4], ones[5]), (&[256.0, 384.0, 384.0, 256.0][..], 576.0));
    let (zero, calls) = run(true);
    assert_eq!(calls, [1, 1]);
    assert!(zero.iter().all(|&v| v == 0.0));
    assert_eq!(run(false), (ones, [0, 1]));
}

#[test]
fn winograd4_public_conv_edge_cases() {
    let mut rng = Rng::seed(3);
    let _g = no_grad();
    let bypass = [
        Conv2dParams { groups: 2, ..P },
        Conv2dParams { padding: [2, 2], dilation: [2, 2], ..P },
        Conv2dParams { stride: [2, 2], ..P },
    ];
    for p in bypass {
        let x = Tensor::randn([1, 64, 32, 32], 0.0, 1.0, &mut rng);
        let w = Tensor::randn([64, 64 / p.groups, 3, 3], 0.0, 0.1, &mut rng);
        let b = Tensor::randn([64], 0.0, 0.1, &mut rng);
        let direct = x.conv2d_with(&w, Some(&b), &p).unwrap().to_vec::<f32>().unwrap();
        let ((got, calls4), calls) = counting(|| counting4(|| act_vec(&x, &w, Some(&b), &p, None)));
        assert_eq!((calls, calls4), ([0, 0], [0, 0]), "unexpected Winograd call for {p:?}");
        assert_eq!(bits(&got), bits(&direct), "bypass mismatch for {p:?}");
    }
    let x = Tensor::randn([1, 64, 33, 35], 0.0, 1.0, &mut rng);
    let b = Tensor::randn([64], 0.0, 0.1, &mut rng);
    for padding in [[0, 0], [2, 2], [5, 5], [0, 2]] {
        let p = Conv2dParams { padding, ..P };
        let w = Tensor::randn([64, 64, 3, 3], 0.0, 0.1, &mut rng);
        let direct = x.conv2d_with(&w, Some(&b), &p).unwrap().to_vec::<f32>().unwrap();
        let (got, calls4) = counting4(|| act_vec(&x, &w, Some(&b), &p, None));
        assert_eq!(calls4, [1, 1], "expected F(4x4) for padding {padding:?}");
        assert!(direct.iter().all(|v| v.is_finite()) && got.iter().all(|v| v.is_finite()));
        let max_err = direct.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(max_err < 2e-4, "F(4x4) padding {padding:?} max_err {max_err}");
    }
}

#[test]
fn winograd4_large_finite_weight_falls_back_without_nan() {
    let _g = no_grad();
    let mut w_data = vec![0.0f32; 64 * 64 * 9];
    w_data[0] = 1e38_f32;
    let w = Tensor::from_vec(w_data, [64, 64, 3, 3]).unwrap();

    let x_zero = Tensor::zeros([1, 64, 40, 40]);
    let direct_zero = x_zero.conv2d_with(&w, None, &P).unwrap().to_vec::<f32>().unwrap();
    for pass in 0..2 {
        let before = transform4_attempts();
        let (got, calls4) = counting4(|| act_vec(&x_zero, &w, None, &P, None));
        assert_eq!(transform4_attempts() - before, usize::from(pass == 0));
        assert_eq!(calls4, [0, 0]);
        assert!(got.iter().all(|&v| v.to_bits() == 0));
        assert_eq!(bits(&got), bits(&direct_zero));
    }
    let at = Tensor::from_vec(vec![0u32, 41, 1599], [3]).unwrap();
    let before = transform4_attempts();
    let (got_tiles, c4t) = counting4(|| to_f32(x_zero.conv2d_act_at_tiles(&w, None, &P, None, &at).unwrap()));
    let (got_at, c4a) = counting4(|| to_f32(x_zero.conv2d_act_at(&w, None, &P, None, &at).unwrap()));
    assert_eq!((transform4_attempts() - before, c4t, c4a), (0, [0, 0], [0, 0]));
    assert_sites_64x40(&got_tiles, &direct_zero, &[0, 41, 1599]);
    assert_sites_64x40(&got_at, &direct_zero, &[0, 41, 1599]);

    let x_small = Tensor::from_vec(vec![1e-10_f32; 64 * 40 * 40], [1, 64, 40, 40]).unwrap();
    let direct_small = to_f32(x_small.conv2d_with(&w, None, &P).unwrap());
    let (got_small, calls4) = counting4(|| act_vec(&x_small, &w, None, &P, None));
    assert_eq!(calls4, [0, 0]);
    assert!(got_small.iter().all(|v| v.is_finite()));
    assert_eq!(bits(&got_small), bits(&direct_small));
}

#[test]
fn winograd4_transform_domain_gemm_overflow_falls_back_per_tile() {
    let _g = no_grad();
    let (mut w_data, mut x_data) = (vec![0.0f32; 64 * 64 * 9], vec![0.0f32; 64 * 40 * 40]);
    (w_data[0], x_data[5 * 40 + 5]) = (2e37_f32, 2.0_f32);
    let (w, x) = (
        Tensor::from_vec(w_data, [64, 64, 3, 3]).unwrap(),
        Tensor::from_vec(x_data, [1, 64, 40, 40]).unwrap(),
    );
    let sites_idx = [4 * 40 + 4, 6 * 40 + 6, 0, 39 * 40 + 39];
    let at = Tensor::from_vec(sites_idx.map(|s| s as u32).to_vec(), [sites_idx.len()]).unwrap();
    let direct = to_f32(x.conv2d_with(&w, None, &P).unwrap());
    assert_eq!((direct[4 * 40 + 4], direct[6 * 40 + 6]), (0.0, 4e37_f32));

    for (i, act) in
        [None, Some(UnaryOp::Relu), Some(UnaryOp::Silu), Some(UnaryOp::Sigmoid)].into_iter().enumerate()
    {
        let (dense, calls4) = counting4(|| act_vec(&x, &w, None, &P, act));
        assert_eq!(calls4, [usize::from(i == 0), 1]);
        assert!(dense.iter().all(|v| v.is_finite()));
        if act.is_none() || act == Some(UnaryOp::Relu) {
            assert_eq!((dense[4 * 40 + 4], dense[6 * 40 + 6]), (0.0, 4e37_f32));
        }
        let (sparse_tiles, c4t) =
            counting4(|| to_f32(x.conv2d_act_at_tiles(&w, None, &P, act, &at).unwrap()));
        assert_eq!(c4t, [0, 1]);
        assert_sites_64x40(&sparse_tiles, &dense, &sites_idx);
        let (sparse_rf, c4rf) = counting4(|| to_f32(x.conv2d_act_at(&w, None, &P, act, &at).unwrap()));
        assert_eq!(c4rf, [0, 0]);
        if act.is_none() || act == Some(UnaryOp::Relu) {
            assert_eq!((sparse_rf[4 * 40 + 4], sparse_rf[6 * 40 + 6]), (0.0, 4e37_f32));
        }
    }

    let w_zero = Tensor::zeros([64, 64, 3, 3]);
    let mut x_huge = vec![0.0f32; 64 * 40 * 40];
    x_huge[5 * 40 + 5] = 3e38_f32;
    let x_huge = Tensor::from_vec(x_huge, [1, 64, 40, 40]).unwrap();
    let (got, calls4) = counting4(|| act_vec(&x_huge, &w_zero, None, &P, None));
    assert_eq!(calls4, [1, 1]);
    assert!(got.iter().all(|&v| v.to_bits() == 0));
}

#[test]
fn winograd4_direct_fallback_cancellation_stays_finite() {
    let _g = no_grad();
    let site = 4 * 40 + 4;
    let at = Tensor::from_vec(vec![site as u32], [1]).unwrap();
    let bias = Tensor::from_vec(vec![0.5f32; 64], [64]).unwrap();
    for (a_val, a_wt, b_val, b_wt) in
        [(-2e38_f32, 1.0f32, 2e38_f32, 2.0f32), (2e38_f32, 2.0f32, -2e38_f32, 1.0f32)]
    {
        let (mut w_data, mut x_data) = (vec![0.0f32; 64 * 64 * 9], vec![0.0f32; 64 * 40 * 40]);
        (w_data[0], w_data[9]) = (a_wt, b_wt);
        (x_data[3 * 40 + 3], x_data[1600 + 3 * 40 + 3]) = (a_val, b_val);
        let (w, x) = (
            Tensor::from_vec(w_data, [64, 64, 3, 3]).unwrap(),
            Tensor::from_vec(x_data, [1, 64, 40, 40]).unwrap(),
        );
        for (i, (b_opt, act)) in [(None, None), (Some(&bias), Some(UnaryOp::Silu))].into_iter().enumerate() {
            let (dense, calls4) = counting4(|| act_vec(&x, &w, b_opt, &P, act));
            assert_eq!(calls4, [usize::from(i == 0), 1]);
            assert!(dense.iter().all(|v| v.is_finite()) && dense[site] == 2e38_f32);
            let (sparse, c4_at) =
                counting4(|| to_f32(x.conv2d_act_at_tiles(&w, b_opt, &P, act, &at).unwrap()));
            assert_eq!(c4_at, [0, 1]);
            assert_sites_64x40(&sparse, &dense, &[site]);
        }
    }
}

#[test]
fn winograd_f2_nonfinite_weight_preserves_inf_without_nan() {
    let _g = no_grad();
    let p = Conv2dParams { padding: [0, 0], ..P };
    let mut x_data = vec![0.0f32; 16 * 34 * 34];
    let pat = [1.0f32, 1.0, 0.0, 1.0];
    for r in 0..4 {
        for c in 0..4 {
            x_data[r * 34 + c] = pat[r] * pat[c];
        }
    }
    let mut w_data = vec![0.0f32; 8 * 16 * 9];
    w_data[4] = f32::INFINITY; // w[0, 0, 1, 1]
    let x = Tensor::from_vec(x_data, [1, 16, 34, 34]).unwrap();
    let w = Tensor::from_vec(w_data, [8, 16, 3, 3]).unwrap();
    let ((got, calls4), calls) = counting(|| counting4(|| act_vec(&x, &w, None, &p, None)));
    assert_eq!(calls, [1, 1], "expected Winograd F(2x2) dispatch");
    assert_eq!(calls4, [0, 0], "expected F(2x2), not F(4x4)");
    assert_eq!(got[0], f32::INFINITY);
}
