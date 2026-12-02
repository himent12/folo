#[cfg(target_arch = "x86_64")]
use super::norm::{
    check_finite_scalar, check_sum_sq_f64_scalar, scale2_scalar, scale2_slice, unscale_check_scalar,
    unscale_check_sum_sq_scalar,
};
#[cfg(target_arch = "x86_64")]
use super::vec_ops::{axpby_scalar, muon_momentum_nesterov_scalar};
use super::*;

#[cfg(target_arch = "x86_64")]
#[track_caller]
fn assert_bits_eq(a: &[f32], b: &[f32], msg: &str) {
    assert_eq!(a.len(), b.len(), "{msg}: len");
    assert_eq!(
        a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "{msg}"
    );
}

#[cfg(target_arch = "x86_64")]
#[track_caller]
fn assert_f64_rel(a: f64, b: f64, msg: &str) {
    assert!((a - b).abs() <= 1e-12 * (1.0 + a.abs()), "{msg}: {a} vs {b}");
}

#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_kernels_match_scalar_bitwise() {
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }
    for n in [0, 1, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 257] {
        let p0: Vec<f32> = (0..n).map(|i| (i as f32) * 0.13 - 4.5).collect();
        let g0: Vec<f32> = (0..n).map(|i| (i as f32) * -0.07 + 1.25).collect();
        let b0: Vec<f32> = (0..n).map(|i| (i as f32) * 0.03 - 0.5).collect();
        let v0: Vec<f32> = (0..n).map(|i| (i as f32) * 0.02 + 0.01).collect();

        for (wd, nesterov) in [(0.0, false), (0.0, true), (5e-4, false), (5e-4, true)] {
            let c = SgdParams { lr: 0.01, mu: 0.9, wd, nesterov, cautious_wd: false };
            let ((mut ps, mut bs), (mut pv, mut bv)) = ((p0.clone(), b0.clone()), (p0.clone(), b0.clone()));
            sgd_coupled_mom_scalar(&mut ps, &g0, &mut bs, c, wd != 0.0);
            sgd_coupled_slice(&mut pv, &g0, Some(&mut bv), c);
            assert_bits_eq(&ps, &pv, &format!("sgd coupled p n={n} wd={wd} nesterov={nesterov}"));
            assert_bits_eq(&bs, &bv, &format!("sgd coupled b n={n} wd={wd} nesterov={nesterov}"));

            let (mut ps, mut pv) = (p0.clone(), p0.clone());
            let c0 = SgdParams { mu: 0.0, ..c };
            sgd_coupled_nomom_scalar(&mut ps, &g0, c0, wd != 0.0);
            sgd_coupled_slice(&mut pv, &g0, None, c0);
            assert_bits_eq(&ps, &pv, &format!("sgd coupled nomom n={n} wd={wd}"));
        }

        for (wd, cautious_wd, nesterov) in [
            (0.0, false, false),
            (0.0, false, true),
            (1e-4, false, false),
            (1e-4, false, true),
            (1e-4, true, false),
            (1e-4, true, true),
        ] {
            let c = SgdParams { lr: 0.01, mu: 0.9, wd, nesterov, cautious_wd };
            let ((mut ps, mut bs), (mut pv, mut bv)) = ((p0.clone(), b0.clone()), (p0.clone(), b0.clone()));
            sgd_decoupled_mom_scalar(&mut ps, &g0, &mut bs, c, wd != 0.0);
            sgd_decoupled_slice(&mut pv, &g0, Some(&mut bv), c);
            assert_bits_eq(
                &ps,
                &pv,
                &format!("sgd decoupled p n={n} wd={wd} c={cautious_wd} nest={nesterov}"),
            );
            assert_bits_eq(
                &bs,
                &bv,
                &format!("sgd decoupled b n={n} wd={wd} c={cautious_wd} nest={nesterov}"),
            );

            let (mut ps, mut pv) = (p0.clone(), p0.clone());
            let c0 = SgdParams { mu: 0.0, ..c };
            sgd_decoupled_nomom_scalar(&mut ps, &g0, c0, wd != 0.0);
            sgd_decoupled_slice(&mut pv, &g0, None, c0);
            assert_bits_eq(&ps, &pv, &format!("sgd decoupled nomom n={n} wd={wd} c={cautious_wd}"));
        }

        for decay in [None, Some(0.999)] {
            let c = AdamWParams {
                decay,
                b1: 0.9,
                one_minus_b1: 0.1,
                b2: 0.999,
                one_minus_b2: 0.001,
                step_size: 0.005,
                bc2_sqrt: 0.5,
                eps: 1e-8,
            };
            let (mut ps, mut ms, mut vs) = (p0.clone(), b0.clone(), v0.clone());
            let (mut pv, mut mv, mut vv) = (p0.clone(), b0.clone(), v0.clone());
            adamw_scalar(&mut ps, &g0, &mut ms, &mut vs, c);
            adamw_slice(&mut pv, &g0, &mut mv, &mut vv, c);
            assert_bits_eq(&ps, &pv, &format!("adamw p n={n} decay={decay:?}"));
            assert_bits_eq(&ms, &mv, &format!("adamw m n={n}"));
            assert_bits_eq(&vs, &vv, &format!("adamw v n={n}"));
        }

        for (a, b) in [(1.0, 1.0), (1.0, -0.02), (0.9, 1.0), (0.9, 0.1)] {
            let (mut ds, mut dv) = (p0.clone(), p0.clone());
            axpby_scalar(&mut ds, &g0, a, b);
            axpby_slice(&mut dv, &g0, a, b);
            assert_bits_eq(&ds, &dv, &format!("axpby n={n} a={a} b={b}"));
        }
        let ((mut bs, mut us), (mut bv, mut uv)) = ((b0.clone(), vec![0.0; n]), (b0.clone(), vec![0.0; n]));
        muon_momentum_nesterov_scalar(&mut bs, &g0, &mut us, 0.937, 1.0 - 0.937);
        muon_momentum_nesterov_slice(&mut bv, &g0, &mut uv, 0.937);
        assert_bits_eq(&bs, &bv, &format!("muon b n={n}"));
        assert_bits_eq(&us, &uv, &format!("muon u n={n}"));

        let (mut as_, mut av) = (p0.clone(), p0.clone());
        assert_eq!(unscale_check_scalar(&mut as_, 0.25), unscale_check_slice(&mut av, 0.25));
        assert_bits_eq(&as_, &av, &format!("unscale n={n}"));

        let (mut as_, mut av) = (p0.clone(), p0.clone());
        let ((fs, sqs), (fv, sqv)) =
            (unscale_check_sum_sq_scalar(&mut as_, 0.25), unscale_check_sum_sq_slice(&mut av, 0.25));
        assert_eq!(fs, fv);
        assert_bits_eq(&as_, &av, &format!("unscale_sum_sq buf n={n}"));
        assert_f64_rel(sqs, sqv, &format!("unscale_sum_sq n={n}"));
        assert_f64_rel(sqs, sum_sq_f64_slice(&av), &format!("sum_sq_f64 n={n}"));

        let (mut s2s, mut s2v) = (p0.clone(), p0.clone());
        scale2_scalar(&mut s2s, 1e-19, 2.5e-20);
        scale2_slice(&mut s2v, 1e-19, 2.5e-20);
        assert_bits_eq(&s2s, &s2v, &format!("scale2 n={n}"));

        assert_eq!(check_finite_scalar(&p0), check_finite_slice(&p0), "check_finite n={n}");
        let ((cfs, csqs), (cfv, csqv)) = (check_sum_sq_f64_scalar(&p0), check_sum_sq_f64_slice(&p0));
        assert_eq!(cfs, cfv, "check_sum_sq finite n={n}");
        assert_f64_rel(csqs, csqv, &format!("check_sum_sq n={n}"));
    }

    for pos in [0usize, 7, 8, 15, 31, 32, 34] {
        for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            let mut v = vec![1.0f32; 35];
            v[pos] = bad;
            assert!(!check_finite_slice(&v), "check_finite pos={pos} bad={bad}");
            assert!(!check_sum_sq_f64_slice(&v).0, "check_sum_sq pos={pos} bad={bad}");
            let mut v2 = v.clone();
            assert!(!unscale_check_slice(&mut v, 0.5), "unscale pos={pos} bad={bad}");
            assert!(!unscale_check_sum_sq_slice(&mut v2, 0.5).0, "unscale_sum_sq pos={pos} bad={bad}");
        }
    }
    let (mut ov, mut ov2) = (vec![1.0f32; 35], vec![1.0f32; 35]);
    (ov[17], ov2[17]) = (f32::MAX, f32::MAX);
    assert!(!unscale_check_slice(&mut ov, 2.0));
    assert!(!unscale_check_sum_sq_slice(&mut ov2, 2.0).0);
}

#[test]
fn scaled_sum_sq_extreme_and_nonfinite() {
    let assert_rel = |got: f64, want: f64| assert!((got - want).abs() <= 1e-12 * want, "{got} vs {want}");
    let big = ScaledSumSq::from_sq_f64(sum_sq_f64_slice(&[f32::MAX; 4]));
    assert_rel(big.norm(), 2.0 * (f32::MAX as f64));
    let tiny_val = f32::from_bits(1);
    assert_rel(ScaledSumSq::from_sq_f64(sum_sq_f64_slice(&[tiny_val; 4])).norm(), 2.0 * (tiny_val as f64));
    let huge = ScaledSumSq { scale: f64::MAX / 4.0, ssq: 1.0 };
    assert_rel(huge.merge(huge).merge(huge).merge(huge).norm(), f64::MAX / 2.0);
    let small = ScaledSumSq { scale: f64::MIN_POSITIVE, ssq: 1.0 };
    assert!(
        (small.merge(small).merge(small).merge(small).norm() - 2.0 * f64::MIN_POSITIVE).abs()
            <= 1e-12 * f64::MIN_POSITIVE
    );
    assert_eq!(
        (ScaledSumSq::ZERO.merge(big).norm(), big.merge(ScaledSumSq::ZERO).norm()),
        (big.norm(), big.norm())
    );
    let (c1, c2) = (ScaledSumSq::from_sq_f64(9.0), ScaledSumSq::from_sq_f64(16.0));
    assert!((c1.merge(c2).norm() - 5.0).abs() <= 1e-12 && (c2.merge(c1).norm() - 5.0).abs() <= 1e-12);
    let (inf, nan) = (ScaledSumSq::from_sq_f64(f64::INFINITY), ScaledSumSq::from_sq_f64(f64::NAN));
    assert_eq!((inf.merge(big).norm(), big.merge(inf).norm()), (f64::INFINITY, f64::INFINITY));
    assert!(nan.merge(inf).norm().is_nan() && inf.merge(nan).norm().is_nan());
}
