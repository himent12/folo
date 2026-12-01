use super::*;

fn ref_norm(
    x: &[f32],
    w: Option<&[f32]>,
    b: Option<&[f32]>,
    outer: usize,
    d: usize,
    eps: f32,
    ln: bool,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (mut y, mut mean, mut rstd) = (vec![0.0f32; outer * d], vec![0.0f32; outer], vec![0.0f32; outer]);
    for o in 0..outer {
        let row = &x[o * d..(o + 1) * d];
        let m = if ln { row.iter().map(|&v| v as f64).sum::<f64>() / d as f64 } else { 0.0 };
        let var = row.iter().map(|&v| (v as f64 - m).powi(2)).sum::<f64>() / d as f64;
        let r = 1.0 / (var + eps as f64).sqrt();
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
            let adj = if ln { (c1 + xh * c2) / d as f64 } else { xh * (c2 / d as f64) };
            rdx[o * d + j] = (r * (gw - adj)) as f32;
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

#[test]
fn layer_norm_and_rms_norm_match_f64_reference() {
    let eps = 1e-5;
    for &(outer, d) in &[(1, 1), (1, 17), (1, 10_003), (5, 31), (128, 300), (0, 16)] {
        let x: Vec<f32> = (0..outer * d).map(|i| ((i as f32) * 0.23).sin() * 2.5 + 0.7).collect();
        let g: Vec<f32> = (0..outer * d).map(|i| ((i as f32) * 0.17).cos() * 1.5).collect();
        let w: Vec<f32> = (0..d).map(|j| 0.5 + ((j as f32) * 0.11).sin() * 0.4).collect();
        let b: Vec<f32> = (0..d).map(|j| ((j as f32) * 0.07).cos() * 0.3).collect();

        for (use_w, use_b) in [(true, true), (true, false), (false, true), (false, false)] {
            let (wo, bo) = (use_w.then_some(w.as_slice()), use_b.then_some(b.as_slice()));
            let ((y, mean, rstd), (ry, rm, rr)) =
                (layer_norm(&x, wo, bo, outer, d, eps), ref_norm(&x, wo, bo, outer, d, eps, true));
            assert_close(&y, &ry, 1e-4, "ln fwd");
            assert_close(&mean, &rm, 1e-4, "ln mean");
            assert_close(&rstd, &rr, 1e-4, "ln rstd");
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
                (rms_norm(&x, wo, outer, d, eps), ref_norm(&x, wo, None, outer, d, eps, false));
            assert_close(&y, &ry, 1e-4, "rms fwd");
            assert_close(&rstd, &rr, 1e-4, "rms rstd");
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
    let mut dx = vec![0.0f32; outer * d];
    let mut dw = need_w.then(|| vec![0.0f32; d]);
    let mut db = (LN && need_b).then(|| vec![0.0f32; d]);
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

#[test]
fn norm_backward_all_param_combos_tails_and_grad_check() {
    use crate::Tensor;
    use crate::rng::Rng;

    let overflow_row =
        [f32::from_bits(0x7199_e7b6), f32::from_bits(0x7126_236b), f32::from_bits(0x6b8b_0a7b)];
    let (_, rstd_ov) = rms_norm(&overflow_row, None, 1, 3, 0.0);
    assert_eq!(rstd_ov[0].to_bits(), 0x0da2_4270, "rms_rstd_f64 bit-exact parity");

    for &d in &[1usize, 7, 8, 9, 15, 16, 17, 32, 33] {
        let outer = 3usize;
        let x: Vec<f32> = (0..outer * d).map(|i| ((i as f32) * 0.31).sin() * 1.7 + 0.2).collect();
        let g: Vec<f32> = (0..outer * d).map(|i| ((i as f32) * 0.19).cos() * 1.1).collect();
        let w: Vec<f32> = (0..d).map(|j| 0.8 + ((j as f32) * 0.13).sin() * 0.3).collect();
        let b: Vec<f32> = (0..d).map(|j| ((j as f32) * 0.09).cos() * 0.2).collect();
        let ((_, mean, rstd_ln), (_, rstd_rms)) =
            (layer_norm(&x, Some(&w), Some(&b), outer, d, 1e-5), rms_norm(&x, Some(&w), outer, d, 1e-5));

        for has_w in [false, true] {
            let wo = has_w.then_some(w.as_slice());
            let (rdx_ln, rdw_ln, rdb_ln) = ref_norm_bwd(&x, &g, wo, &mean, &rstd_ln, (outer, d), true);
            let (rdx_rms, rdw_rms, _) = ref_norm_bwd(&x, &g, wo, &[], &rstd_rms, (outer, d), false);
            for need_w in [false, true] {
                for need_b in [false, true] {
                    let (dx, dw, db) =
                        layer_norm_backward(&x, &g, wo, &mean, &rstd_ln, outer, d, need_w, need_b);
                    let (sdx, sdw, sdb) =
                        scalar_norm_bwd::<true>(&x, &g, wo, &mean, &rstd_ln, (outer, d), (need_w, need_b));
                    assert_close(&dx, &sdx, 1e-5, "ln scalar dx");
                    if let (Some(a), Some(b)) = (&dw, &sdw) {
                        assert_close(a, b, 1e-5, "ln scalar dw");
                    }
                    if let (Some(a), Some(b)) = (&db, &sdb) {
                        assert_close(a, b, 1e-5, "ln scalar db");
                    }
                    assert_close(&dx, &rdx_ln, 2e-4, "ln dx");
                    assert_opt(dw, &rdw_ln, need_w, "ln dw");
                    assert_opt(db, &rdb_ln, need_b, "ln db");
                }
                let (dx, dw) = rms_norm_backward(&x, &g, wo, &rstd_rms, outer, d, need_w);
                let (sdx, sdw, _) =
                    scalar_norm_bwd::<false>(&x, &g, wo, &[], &rstd_rms, (outer, d), (need_w, false));
                assert_close(&dx, &sdx, 1e-5, "rms scalar dx");
                if let (Some(a), Some(b)) = (&dw, &sdw) {
                    assert_close(a, b, 1e-5, "rms scalar dw");
                }
                assert_close(&dx, &rdx_rms, 2e-4, "rms dx");
                assert_opt(dw, &rdw_rms, need_w, "rms dw");
            }
        }
    }

    let mut rng = Rng::seed(404);
    for &d in &[23usize, 32] {
        let x = Tensor::randn([3, d], 0.0, 1.0, &mut rng).requires_grad_();
        let w = Tensor::randn([d], 1.0, 0.2, &mut rng).requires_grad_();
        let b = Tensor::randn([d], 0.0, 0.2, &mut rng).requires_grad_();
        crate::testing::grad_check(
            |v| v[0].layer_norm(Some(&v[1]), Some(&v[2]), 1e-5),
            &[x.clone(), w.clone(), b.clone()],
        )
        .unwrap();
        crate::testing::grad_check(|v| v[0].layer_norm(None, None, 1e-5), std::slice::from_ref(&x)).unwrap();
        crate::testing::grad_check(|v| v[0].rms_norm(Some(&v[1]), 1e-5), &[x.clone(), w]).unwrap();
        crate::testing::grad_check(|v| v[0].rms_norm(None, 1e-5), &[x]).unwrap();
    }
}
