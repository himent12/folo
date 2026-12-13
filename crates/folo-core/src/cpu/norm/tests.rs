use super::*;

fn ref_norm(
    x: &[f32],
    w: Option<&[f32]>,
    b: Option<&[f32]>,
    (outer, d): (usize, usize),
    eps: f32,
    ln: bool,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (mut y, mut mean, mut rstd) = (vec![0.0f32; outer * d], vec![0.0f32; outer], vec![0.0f32; outer]);
    for o in 0..outer {
        let row = &x[o * d..(o + 1) * d];
        let m = if ln { row.iter().map(|&v| v as f64).sum::<f64>() / d as f64 } else { 0.0 };
        let r =
            1.0 / (row.iter().map(|&v| (v as f64 - m).powi(2)).sum::<f64>() / d as f64 + eps as f64).sqrt();
        (mean[o], rstd[o]) = (m as f32, r as f32);
        for j in 0..d {
            let mut val = (row[j] as f64 - m) * r;
            if let Some(w) = w {
                val *= w[j] as f64;
            }
            if let Some(b) = b {
                val += b[j] as f64;
            }
            y[o * d + j] = val as f32;
        }
    }
    (y, mean, rstd)
}

fn ref_norm_bwd(
    x: &[f32],
    g: &[f32],
    w: Option<&[f32]>,
    mean: &[f32],
    rstd: &[f32],
    (outer, d): (usize, usize),
    ln: bool,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (mut rdx, mut rdw, mut rdb) = (vec![0.0f32; outer * d], vec![0.0f64; d], vec![0.0f64; d]);
    for o in 0..outer {
        let (m, r, mut c1, mut c2) = (if ln { mean[o] as f64 } else { 0.0 }, rstd[o] as f64, 0.0f64, 0.0f64);
        for j in 0..d {
            let (xh, gv) = ((x[o * d + j] as f64 - m) * r, g[o * d + j] as f64);
            let gw = w.map_or(gv, |w| gv * w[j] as f64);
            (c1, c2, rdw[j], rdb[j]) = (c1 + gw, c2 + gw * xh, rdw[j] + gv * xh, rdb[j] + gv);
        }
        for j in 0..d {
            let (xh, gv) = ((x[o * d + j] as f64 - m) * r, g[o * d + j] as f64);
            let gw = w.map_or(gv, |w| gv * w[j] as f64);
            rdx[o * d + j] =
                (r * (gw - if ln { (c1 + xh * c2) / d as f64 } else { xh * (c2 / d as f64) })) as f32;
        }
    }
    (rdx, rdw.into_iter().map(|v| v as f32).collect(), rdb.into_iter().map(|v| v as f32).collect())
}

fn assert_close(a: &[f32], b: &[f32], tol: f32, ctx: &str) {
    assert_eq!(a.len(), b.len(), "{ctx}: len mismatch");
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() <= tol * y.abs().max(1.0), "{ctx}[{i}]: got {x} vs {y}");
    }
}

fn assert_opt(got: Option<Vec<f32>>, want: &[f32], expect: bool, ctx: &str) {
    assert_eq!(got.is_some(), expect, "{ctx}");
    if let Some(v) = got {
        assert_close(&v, want, 2e-4, ctx);
    }
}

fn make_inputs(outer: usize, d: usize, (fx, fg, fw, fb): (f32, f32, f32, f32)) -> [Vec<f32>; 4] {
    [
        (0..outer * d).map(|i| ((i as f32) * fx).sin() * 2.5 + 0.7).collect(),
        (0..outer * d).map(|i| ((i as f32) * fg).cos() * 1.5).collect(),
        (0..d).map(|j| 0.5 + ((j as f32) * fw).sin() * 0.4).collect(),
        (0..d).map(|j| ((j as f32) * fb).cos() * 0.3).collect(),
    ]
}

#[test]
fn layer_norm_and_rms_norm_match_f64_reference() {
    let eps = 1e-5;
    for &(outer, d) in &[(1, 1), (1, 17), (1, 10_003), (5, 31), (128, 300), (0, 16)] {
        let [x, g, w, b] = make_inputs(outer, d, (0.23, 0.17, 0.11, 0.07));
        for (use_w, use_b) in [(true, true), (true, false), (false, true), (false, false)] {
            let (wo, bo) = (use_w.then_some(w.as_slice()), use_b.then_some(b.as_slice()));
            let ((y, mean, rstd), (ry, rm, rr)) =
                (layer_norm(&x, wo, bo, outer, d, eps), ref_norm(&x, wo, bo, (outer, d), eps, true));
            for (a, b, t) in [(&y, &ry, "ln fwd"), (&mean, &rm, "ln mean"), (&rstd, &rr, "ln rstd")] {
                assert_close(a, b, 1e-4, t);
            }
            let ((dx, dw, db), (rdx, rdw, rdb)) = (
                layer_norm_backward(&x, &g, wo, &mean, &rstd, outer, d, use_w, use_b),
                ref_norm_bwd(&x, &g, wo, &rm, &rr, (outer, d), true),
            );
            assert_close(&dx, &rdx, 2e-4, "ln dx");
            assert_opt(dw, &rdw, use_w, "ln dw");
            assert_opt(db, &rdb, use_b, "ln db");
        }
        for use_w in [true, false] {
            let wo = use_w.then_some(w.as_slice());
            let ((y, rstd), (ry, _, rr)) =
                (rms_norm(&x, wo, outer, d, eps), ref_norm(&x, wo, None, (outer, d), eps, false));
            for (a, b, t) in [(&y, &ry, "rms fwd"), (&rstd, &rr, "rms rstd")] {
                assert_close(a, b, 1e-4, t);
            }
            let ((dx, dw), (rdx, rdw, _)) = (
                rms_norm_backward(&x, &g, wo, &rstd, outer, d, use_w),
                ref_norm_bwd(&x, &g, wo, &[], &rr, (outer, d), false),
            );
            assert_close(&dx, &rdx, 2e-4, "rms dx");
            assert_opt(dw, &rdw, use_w, "rms dw");
        }
    }
}

fn scalar_norm_bwd<const LN: bool>(
    x: &[f32],
    g: &[f32],
    w: Option<&[f32]>,
    mean: &[f32],
    rstd: &[f32],
    (outer, d): (usize, usize),
    (need_w, need_b): (bool, bool),
) -> (Vec<f32>, Option<Vec<f32>>, Option<Vec<f32>>) {
    let (mut dx, mut dw, mut db) =
        (vec![0.0f32; outer * d], need_w.then(|| vec![0.0f32; d]), (LN && need_b).then(|| vec![0.0f32; d]));
    for o in 0..outer {
        let s = o * d;
        let (rx, rg, m, r) = (&x[s..s + d], &g[s..s + d], if LN { mean[o] } else { 0.0 }, rstd[o]);
        let c = norm_bwd_coeffs_row::<LN>(rx, rg, w, m, r, 1.0 / d as f32, false);
        norm_bwd_write_scalar::<LN>(
            rx,
            rg,
            w,
            BwdOuts { dx: &mut dx[s..s + d], dw: dw.as_deref_mut(), db: db.as_deref_mut() },
            c,
        );
    }
    (dx, dw, db)
}

type BwdTriple = (Vec<f32>, Option<Vec<f32>>, Option<Vec<f32>>);

fn check_bwd(got: BwdTriple, sc: BwdTriple, r: (&[f32], &[f32], &[f32]), (nw, nb): (bool, bool), tag: &str) {
    assert_close(&got.0, &sc.0, 1e-5, tag);
    if let (Some(a), Some(b)) = (&got.1, &sc.1) {
        assert_close(a, b, 1e-5, tag);
    }
    if let (Some(a), Some(b)) = (&got.2, &sc.2) {
        assert_close(a, b, 1e-5, tag);
    }
    assert_close(&got.0, r.0, 2e-4, tag);
    assert_opt(got.1, r.1, nw, tag);
    if !r.2.is_empty() {
        assert_opt(got.2, r.2, nb, tag);
    }
}

#[test]
fn norm_backward_all_param_combos_tails_and_grad_check() {
    use crate::{Tensor, rng::Rng};

    let ov = [f32::from_bits(0x7199_e7b6), f32::from_bits(0x7126_236b), f32::from_bits(0x6b8b_0a7b)];
    assert_eq!(rms_norm(&ov, None, 1, 3, 0.0).1[0].to_bits(), 0x0da2_4270, "rms_rstd_f64 bit-exact parity");
    for &d in &[1usize, 7, 8, 9, 15, 16, 17, 32, 33] {
        let (outer, [x, g, w, b]) = (3usize, make_inputs(3, d, (0.31, 0.19, 0.13, 0.09)));
        let ((_, mean, rln), (_, rrms)) =
            (layer_norm(&x, Some(&w), Some(&b), outer, d, 1e-5), rms_norm(&x, Some(&w), outer, d, 1e-5));
        for has_w in [false, true] {
            let wo = has_w.then_some(w.as_slice());
            let (r_ln, r_rms) = (
                ref_norm_bwd(&x, &g, wo, &mean, &rln, (outer, d), true),
                ref_norm_bwd(&x, &g, wo, &[], &rrms, (outer, d), false),
            );
            for nw in [false, true] {
                for nb in [false, true] {
                    let got = layer_norm_backward(&x, &g, wo, &mean, &rln, outer, d, nw, nb);
                    let sc = scalar_norm_bwd::<true>(&x, &g, wo, &mean, &rln, (outer, d), (nw, nb));
                    check_bwd(got, sc, (&r_ln.0, &r_ln.1, &r_ln.2), (nw, nb), "ln");
                }
                let (dx, dw) = rms_norm_backward(&x, &g, wo, &rrms, outer, d, nw);
                let sc = scalar_norm_bwd::<false>(&x, &g, wo, &[], &rrms, (outer, d), (nw, false));
                check_bwd((dx, dw, None), sc, (&r_rms.0, &r_rms.1, &[]), (nw, false), "rms");
            }
        }
    }
    let mut rng = Rng::seed(404);
    for &d in &[23usize, 32] {
        let [x, w, b] = [
            Tensor::randn([3, d], 0.0, 1.0, &mut rng).requires_grad_(),
            Tensor::randn([d], 1.0, 0.2, &mut rng).requires_grad_(),
            Tensor::randn([d], 0.0, 0.2, &mut rng).requires_grad_(),
        ];
        crate::testing::grad_check(
            |v| v[0].layer_norm(Some(&v[1]), Some(&v[2]), 1e-5),
            &[x.clone(), w.clone(), b],
        )
        .unwrap();
        crate::testing::grad_check(|v| v[0].layer_norm(None, None, 1e-5), std::slice::from_ref(&x)).unwrap();
        crate::testing::grad_check(|v| v[0].rms_norm(Some(&v[1]), 1e-5), &[x.clone(), w]).unwrap();
        crate::testing::grad_check(|v| v[0].rms_norm(None, 1e-5), &[x]).unwrap();
    }
    // Gradual-underflow signed-zero preservation: 16-lane reduction must seed from +0.0.
    let (x, eps) = (vec![0.25f32; 17], 0.9375f32);
    let mut g = vec![-f32::from_bits(1); 17];
    g[16] = -0.0;
    let (_, rrms) = rms_norm(&x, None, 1, 17, eps);
    let (dx, _) = rms_norm_backward(&x, &g, None, &rrms, 1, 17, false);
    let (sc_dx, _, _) = scalar_norm_bwd::<false>(&x, &g, None, &[], &rrms, (1, 17), (false, false));
    assert_eq!(dx[16].to_bits(), sc_dx[16].to_bits());
}
