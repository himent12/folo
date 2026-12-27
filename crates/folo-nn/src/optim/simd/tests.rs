#[cfg(target_arch = "x86_64")]
use super::norm::{scale_scalar, scale2_slice, scan_finite_scalar, scan_sum_sq_f64_scalar};
#[cfg(target_arch = "x86_64")]
use super::vec_ops::{axpby_scalar, muon_momentum_nesterov_scalar};
use super::*;

#[cfg(target_arch = "x86_64")]
#[track_caller]
fn bits_eq(a: &[f32], b: &[f32], msg: &str) {
    assert_eq!(
        a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "{msg}"
    );
}

#[cfg(target_arch = "x86_64")]
#[track_caller]
fn rel_eq(a: f64, b: f64, msg: &str) {
    assert!((a - b).abs() <= 1e-12 * (1.0 + a.abs()), "{msg}: {a} vs {b}");
}

#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_kernels_match_scalar_bitwise() {
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }
    for n in [0, 1, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 257] {
        let p0: Vec<f32> = (0..n).map(|i| i as f32 * 0.13 - 4.5).collect();
        let g0: Vec<f32> = (0..n).map(|i| i as f32 * -0.07 + 1.25).collect();
        let b0: Vec<f32> = (0..n).map(|i| i as f32 * 0.03 - 0.5).collect();
        let v0: Vec<f32> = (0..n).map(|i| i as f32 * 0.02 + 0.01).collect();

        for (dec, wd, cwd, nest) in [
            (false, 0.0, false, false),
            (false, 0.0, false, true),
            (false, 5e-4, false, false),
            (false, 5e-4, false, true),
            (true, 0.0, false, false),
            (true, 0.0, false, true),
            (true, 1e-4, false, false),
            (true, 1e-4, false, true),
            (true, 1e-4, true, false),
            (true, 1e-4, true, true),
        ] {
            let c = SgdParams { lr: 0.01, mu: 0.9, wd, nesterov: nest, cautious_wd: cwd };
            let ((mut ps, mut bs), (mut pv, mut bv)) = ((p0.clone(), b0.clone()), (p0.clone(), b0.clone()));
            let (mut ns, mut nv, c0) = (p0.clone(), p0.clone(), SgdParams { mu: 0.0, ..c });
            if dec {
                sgd_scalar::<true, true>(&mut ps, &g0, &mut bs, c, wd != 0.0);
                sgd_decoupled_slice(&mut pv, &g0, Some(&mut bv), c);
                sgd_scalar::<true, false>(&mut ns, &g0, &mut [], c0, wd != 0.0);
                sgd_decoupled_slice(&mut nv, &g0, None, c0);
            } else {
                sgd_scalar::<false, true>(&mut ps, &g0, &mut bs, c, wd != 0.0);
                sgd_coupled_slice(&mut pv, &g0, Some(&mut bv), c);
                sgd_scalar::<false, false>(&mut ns, &g0, &mut [], c0, wd != 0.0);
                sgd_coupled_slice(&mut nv, &g0, None, c0);
            }
            bits_eq(&ps, &pv, &format!("sgd p n={n} dec={dec} wd={wd}"));
            bits_eq(&bs, &bv, &format!("sgd b n={n} dec={dec} wd={wd}"));
            bits_eq(&ns, &nv, &format!("sgd nomom n={n} dec={dec} wd={wd}"));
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
            let ((mut ps, mut ms, mut vs), (mut pv, mut mv, mut vv)) =
                ((p0.clone(), b0.clone(), v0.clone()), (p0.clone(), b0.clone(), v0.clone()));
            adamw_scalar(&mut ps, &g0, &mut ms, &mut vs, c);
            adamw_slice(&mut pv, &g0, &mut mv, &mut vv, c);
            bits_eq(&ps, &pv, &format!("adamw p n={n}"));
            bits_eq(&ms, &mv, &format!("adamw m n={n}"));
            bits_eq(&vs, &vv, &format!("adamw v n={n}"));
        }

        for (a, b) in [(1.0, 1.0), (1.0, -0.02), (0.9, 1.0), (0.9, 0.1)] {
            let (mut ds, mut dv) = (p0.clone(), p0.clone());
            axpby_scalar(&mut ds, &g0, a, b);
            axpby_slice(&mut dv, &g0, a, b);
            bits_eq(&ds, &dv, &format!("axpby n={n}"));
        }
        let ((mut bs, mut us), (mut bv, mut uv)) = ((b0.clone(), vec![0.0; n]), (b0.clone(), vec![0.0; n]));
        muon_momentum_nesterov_scalar(&mut bs, &g0, &mut us, 0.937, 1.0 - 0.937);
        muon_momentum_nesterov_slice(&mut bv, &g0, &mut uv, 0.937);
        bits_eq(&bs, &bv, &format!("muon b n={n}"));
        bits_eq(&us, &uv, &format!("muon u n={n}"));

        let ((mut as_, mut av), (mut qs, mut qv)) = ((p0.clone(), p0.clone()), (p0.clone(), p0.clone()));
        assert_eq!(
            unsafe { scan_finite_scalar::<true>(as_.as_mut_ptr(), as_.len(), 0.25) },
            unscale_check_slice(&mut av, 0.25)
        );
        bits_eq(&as_, &av, &format!("unscale n={n}"));
        let ((fs, sqs), (fv, sqv)) = (
            unsafe { scan_sum_sq_f64_scalar::<true, true>(qs.as_mut_ptr(), qs.len(), 0.25) },
            unscale_check_sum_sq_slice(&mut qv, 0.25),
        );
        assert_eq!(fs, fv);
        bits_eq(&qs, &qv, &format!("unscale_sum_sq buf n={n}"));
        rel_eq(sqs, sqv, &format!("unscale_sum_sq n={n}"));
        rel_eq(sqs, sum_sq_f64_slice(&qv), &format!("sum_sq_f64 n={n}"));

        let (mut s2s, mut s2v) = (p0.clone(), p0.clone());
        scale_scalar::<true>(&mut s2s, 1e-19, 2.5e-20);
        scale2_slice(&mut s2v, 1e-19, 2.5e-20);
        bits_eq(&s2s, &s2v, &format!("scale2 n={n}"));

        assert_eq!(
            unsafe { scan_finite_scalar::<false>(p0.as_ptr().cast_mut(), p0.len(), 1.0) },
            check_finite_slice(&p0)
        );
        let ((cfs, csqs), (cfv, csqv)) = (
            unsafe { scan_sum_sq_f64_scalar::<false, true>(p0.as_ptr().cast_mut(), p0.len(), 1.0) },
            check_sum_sq_f64_slice(&p0),
        );
        assert_eq!(cfs, cfv);
        rel_eq(csqs, csqv, &format!("check_sum_sq n={n}"));
    }

    for pos in [0usize, 7, 8, 15, 31, 32, 34] {
        for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            let mut v = vec![1.0f32; 35];
            v[pos] = bad;
            assert!(!check_finite_slice(&v) && !check_sum_sq_f64_slice(&v).0);
            let mut v2 = v.clone();
            assert!(!unscale_check_slice(&mut v, 0.5) && !unscale_check_sum_sq_slice(&mut v2, 0.5).0);
        }
    }
    let (mut ov, mut ov2) = (vec![1.0f32; 35], vec![1.0f32; 35]);
    (ov[17], ov2[17]) = (f32::MAX, f32::MAX);
    assert!(!unscale_check_slice(&mut ov, 2.0) && !unscale_check_sum_sq_slice(&mut ov2, 2.0).0);
}

#[test]
fn scaled_sum_sq_extreme_and_nonfinite() {
    let rel = |got: f64, want: f64| assert!((got - want).abs() <= 1e-12 * want, "{got} vs {want}");
    let big = ScaledSumSq::from_sq_f64(sum_sq_f64_slice(&[f32::MAX; 4]));
    rel(big.norm(), 2.0 * f32::MAX as f64);
    let tiny = f32::from_bits(1);
    rel(ScaledSumSq::from_sq_f64(sum_sq_f64_slice(&[tiny; 4])).norm(), 2.0 * tiny as f64);
    let huge = ScaledSumSq { scale: f64::MAX / 4.0, ssq: 1.0 };
    rel(huge.merge(huge).merge(huge).merge(huge).norm(), f64::MAX / 2.0);
    let small = ScaledSumSq { scale: f64::MIN_POSITIVE, ssq: 1.0 };
    rel(small.merge(small).merge(small).merge(small).norm(), 2.0 * f64::MIN_POSITIVE);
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
