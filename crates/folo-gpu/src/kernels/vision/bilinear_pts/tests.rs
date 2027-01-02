use super::*;
use crate::kernels::{assert_clean_portable_wgsl, assert_close_slice, assert_no_const_nonfinite};
use crate::pipeline::portable_wgsl;
use crate::tests::{alloc_f32, ctx, f16_round, read_pod, unif_vec, upload_dtype, upload_pod};
use folo_core::rng::Rng;

#[test]
fn bilinear_pts_wgsl_is_portable_and_clean() {
    for ff in [false, true] {
        assert_clean_portable_wgsl(
            &BILINEAR_PTS_FWD,
            spec_f16_flags(Spec::new(), &[("FEAT_F16", ff)]),
            ff,
            &["workgroupBarrier"],
        );
    }
    for (npx, npy) in [(true, false), (false, true), (true, true)] {
        for (ff, gf) in [(false, false), (true, false), (false, true), (true, true)] {
            let s = spec_f16_flags(
                Spec::new().bool("NEED_PX", npx).bool("NEED_PY", npy),
                &[("FEAT_F16", ff), ("GRAD_F16", gf)],
            );
            assert_clean_portable_wgsl(&BILINEAR_PTS_BWD_COORDS, s, ff || gf, &["workgroupBarrier"]);
        }
    }
    for direct in [false, true] {
        let sm = portable_wgsl(&BILINEAR_PTS_BWD_MARK, Spec::new().bool("DIRECT", direct));
        assert!(
            !sm.contains("workgroupBarrier")
                && sm.contains("atomicOr")
                && !sm.contains("atomicCompareExchangeWeak")
        );
        assert_no_const_nonfinite(&sm, "bilinear_pts_bwd_mark");
        for c4 in if direct { &[false, true][..] } else { &[false] } {
            for gf in [false, true] {
                let s =
                    spec_f16_flags(Spec::new().bool("DIRECT", direct).bool("C4", *c4), &[("GRAD_F16", gf)]);
                assert!(portable_wgsl(&BILINEAR_PTS_BWD_ACCUM, s.clone()).contains("countTrailingZeros"));
                assert_clean_portable_wgsl(&BILINEAR_PTS_BWD_ACCUM, s, gf, &["workgroupBarrier"]);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn cpu_ref(
    feat: &[f32],
    px: &[f32],
    py: &[f32],
    grad_out: &[f32],
    [b, c, h, w]: [usize; 4],
    k: usize,
    pts: usize,
    stride: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let (hw, m_len, max_x, max_y) = (h * w, k * pts, (w - 1) as f32, (h - 1) as f32);
    let (mut out, mut df, mut dpx, mut dpy) = (
        vec![0.0f32; b * k * c * pts],
        vec![0.0f64; b * c * hw],
        vec![0.0f32; b * m_len],
        vec![0.0f32; b * m_len],
    );
    for bi in 0..b {
        for m in 0..m_len {
            let (ki, pi, idx) = (m / pts, m % pts, bi * m_len + m);
            let (raw_x, raw_y) = (px[idx] / stride - 0.5, py[idx] / stride - 0.5);
            let (gx, gy) = (raw_x.max(0.0).min(max_x), raw_y.max(0.0).min(max_y));
            let (x0, y0) = ((gx.floor() as usize).min(w - 1), (gy.floor() as usize).min(h - 1));
            let (x1, y1, wx1, wy1) =
                ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1), gx - x0 as f32, gy - y0 as f32);
            let (wx0, wy0, (p00, p01, p10, p11)) =
                (1.0 - wx1, 1.0 - wy1, (y0 * w + x0, y0 * w + x1, y1 * w + x0, y1 * w + x1));
            let (in_x, in_y, mut ax, mut ay) = (
                !raw_x.is_nan() && raw_x >= 0.0 && raw_x <= max_x,
                !raw_y.is_nan() && raw_y >= 0.0 && raw_y <= max_y,
                0.0f64,
                0.0f64,
            );
            for ci in 0..c {
                let (fc, oi) = ((bi * c + ci) * hw, ((bi * k + ki) * c + ci) * pts + pi);
                let (f00, f01, f10, f11, g) =
                    (feat[fc + p00], feat[fc + p01], feat[fc + p10], feat[fc + p11], grad_out[oi]);
                out[oi] = (wy0 * wx0) * f00 + (wy0 * wx1) * f01 + (wy1 * wx0) * f10 + (wy1 * wx1) * f11;
                for (p, wt) in [(p00, wy0 * wx0), (p01, wy0 * wx1), (p10, wy1 * wx0), (p11, wy1 * wx1)] {
                    df[fc + p] += f64::from(g * wt);
                }
                if in_x {
                    ax += f64::from(g) * f64::from(wy0 * (f01 - f00) + wy1 * (f11 - f10));
                }
                if in_y {
                    ay += f64::from(g) * f64::from(wx0 * (f10 - f00) + wx1 * (f11 - f01));
                }
            }
            dpx[idx] = if in_x { (ax / f64::from(stride)) as f32 } else { 0.0 };
            dpy[idx] = if in_y { (ay / f64::from(stride)) as f32 } else { 0.0 };
        }
    }
    (out, df.into_iter().map(|v| v as f32).collect(), dpx, dpy)
}

#[test]
fn bilinear_pts_raw_kernels_match_cpu_f32_and_f16() {
    let Some(ctx) = ctx().filter(|c| c.caps().max_storage_buffers >= 6) else { return };
    let mut rng = Rng::seed(5501);
    for &(b, c, h, w, k, pts, stride) in &[
        (2usize, 8usize, 6usize, 7usize, 5usize, 9usize, 8.0f32),
        (2, 16, 40, 40, 17, 9, 16.0),
        (1, 8, 60, 60, 12, 9, 8.0),
        (1, 4, 1, 1, 4, 9, 32.0),
        (2, 6, 5, 4, 13, 1, 1.0),
    ] {
        let (hw, m) = (h * w, k * pts);
        let (feat, px, py, grad) = (
            unif_vec(&mut rng, b * c * hw, -2.0, 2.0),
            unif_vec(&mut rng, b * m, -4.0, (w as f32 + 1.0) * stride),
            unif_vec(&mut rng, b * m, -4.0, (h as f32 + 1.0) * stride),
            unif_vec(&mut rng, b * k * c * pts, -1.0, 1.0),
        );
        let (pxb, pyb) = (upload_pod(&ctx, &px), upload_pod(&ctx, &py));
        let (out_b, df_b, dpx_b, dpy_b) = (
            alloc_f32(&ctx, b * k * c * pts),
            alloc_f32(&ctx, feat.len()),
            alloc_f32(&ctx, px.len()),
            alloc_f32(&ctx, py.len()),
        );
        let dts: &[DType] = if ctx.caps().shader_f16 && h > 1 && hw <= 1600 {
            &[DType::F32, DType::F16]
        } else {
            &[DType::F32]
        };
        for &dt in dts {
            let rnd = |v: &[f32]| if dt == DType::F16 { f16_round(v) } else { v.to_vec() };
            let (w_out, w_df, w_dpx, w_dpy) =
                cpu_ref(&rnd(&feat), &px, &py, &rnd(&grad), [b, c, h, w], k, pts, stride);
            let (fb, gb) = (upload_dtype(&ctx, &feat, dt), upload_dtype(&ctx, &grad, dt));
            bilinear_pts_fwd(
                &ctx,
                fb.raw(),
                pxb.raw(),
                pyb.raw(),
                out_b.raw(),
                [b, c, h, w],
                k,
                pts,
                stride,
                dt,
            )
            .unwrap();
            bilinear_pts_bwd_coords(
                &ctx,
                fb.raw(),
                pxb.raw(),
                pyb.raw(),
                gb.raw(),
                Some(dpx_b.raw()),
                Some(dpy_b.raw()),
                [b, c, h, w],
                k,
                pts,
                stride,
                [dt, dt],
            )
            .unwrap();
            bilinear_pts_bwd_feat(
                &ctx,
                pxb.raw(),
                pyb.raw(),
                gb.raw(),
                df_b.raw(),
                [b, c, h, w],
                k,
                pts,
                stride,
                dt,
            )
            .unwrap();
            let (ft, dft, dct) = if dt == DType::F16 { (2e-5, 1e-4, 1e-4) } else { (1e-5, 5e-5, 3e-5) };
            for (buf, want, tol, lbl) in [
                (out_b.raw(), &w_out[..], ft, "fwd"),
                (df_b.raw(), &w_df[..], dft, "d_feat"),
                (dpx_b.raw(), &w_dpx[..], dct, "d_px"),
                (dpy_b.raw(), &w_dpy[..], dct, "d_py"),
            ] {
                assert_close_slice(&read_pod(&ctx, buf, want.len()), want, ..=tol, lbl);
            }
        }
    }
}

#[test]
fn bilinear_pts_raw_kernels_reject_aliasing_and_match_forced_bucket_collisions() {
    let Some(ctx) = ctx().filter(|c| c.caps().max_storage_buffers >= 6) else { return };
    let bufs = [(); 5].map(|()| ctx.alloc(256).unwrap());
    let [b1, b2, b3, b4, d_out] = bufs.each_ref().map(|x| x.raw());
    let d1 = [1, 2, 2, 2];
    for out in [b1, b2] {
        assert!(matches!(
            bilinear_pts_fwd(&ctx, b1, b2, b3, out, d1, 1, 1, 1.0, DType::F32),
            Err(GpuError::Shape(_))
        ));
    }
    for (ox, oy) in [(Some(b1), None), (Some(d_out), Some(d_out))] {
        assert!(matches!(
            bilinear_pts_bwd_coords(&ctx, b1, b2, b3, b4, ox, oy, d1, 1, 1, 1.0, [DType::F32; 2]),
            Err(GpuError::Shape(_))
        ));
    }
    assert!(matches!(
        bilinear_pts_bwd_feat(&ctx, b1, b2, b3, b3, d1, 1, 1, 1.0, DType::F32),
        Err(GpuError::Shape(_))
    ));
    let (mut rng, (b, c, h, w, k, pts, stride)) =
        (Rng::seed(5599), (2usize, 8usize, 4usize, 4usize, 7usize, 9usize, 8.0f32));
    let (feat, px, py, grad) = (
        unif_vec(&mut rng, b * c * h * w, -1.5, 1.5),
        unif_vec(&mut rng, b * k * pts, -2.0, 36.0),
        unif_vec(&mut rng, b * k * pts, -2.0, 36.0),
        unif_vec(&mut rng, b * k * c * pts, -1.0, 1.0),
    );
    let (_, want_df, _, _) = cpu_ref(&feat, &px, &py, &grad, [b, c, h, w], k, pts, stride);
    let (pxb, pyb, gb) = (upload_pod(&ctx, &px), upload_pod(&ctx, &py), upload_pod(&ctx, &grad));
    for (buckets, lbl) in [(16, "direct df"), (4, "forced bucket R=4 df")] {
        let df_b = alloc_f32(&ctx, feat.len());
        bilinear_pts_bwd_feat_with_buckets(
            &ctx,
            pxb.raw(),
            pyb.raw(),
            gb.raw(),
            df_b.raw(),
            [b, c, h, w],
            k,
            pts,
            stride,
            DType::F32,
            buckets,
        )
        .unwrap();
        assert_close_slice(&read_pod(&ctx, df_b.raw(), feat.len()), &want_df, ..=5e-5, lbl);
    }
}
