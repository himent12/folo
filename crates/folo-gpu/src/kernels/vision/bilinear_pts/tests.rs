use super::*;
use crate::kernels::{assert_close_slice, assert_no_const_nonfinite};
use crate::pipeline::portable_wgsl;
use crate::tests::{ctx, f16_round, read_pod, upload_dtype, upload_pod};
use folo_core::rng::Rng;

#[test]
fn bilinear_pts_wgsl_is_portable_and_clean() {
    for ff in [false, true] {
        let s = spec_f16_flags(Spec::new(), &[("FEAT_F16", ff)]);
        let wgsl = portable_wgsl(&BILINEAR_PTS_FWD, s);
        assert!(!wgsl.contains("workgroupBarrier"), "unexpected barrier:\n{wgsl}");
        assert!(!wgsl.contains("atomic"), "unexpected atomic:\n{wgsl}");
        assert_eq!(wgsl.contains("enable f16"), ff);
        assert_no_const_nonfinite(&wgsl, "bilinear_pts_fwd");
    }
    for (npx, npy) in [(true, false), (false, true), (true, true)] {
        for (ff, gf) in [(false, false), (true, false), (false, true), (true, true)] {
            let s = spec_f16_flags(
                Spec::new().bool("NEED_PX", npx).bool("NEED_PY", npy),
                &[("FEAT_F16", ff), ("GRAD_F16", gf)],
            );
            let wgsl = portable_wgsl(&BILINEAR_PTS_BWD_COORDS, s);
            assert!(!wgsl.contains("workgroupBarrier"), "unexpected barrier:\n{wgsl}");
            assert!(!wgsl.contains("atomic"), "unexpected atomic:\n{wgsl}");
            assert_eq!(wgsl.contains("enable f16"), ff || gf);
            assert_no_const_nonfinite(&wgsl, "bilinear_pts_bwd_coords");
        }
    }
    for direct in [false, true] {
        let sm = portable_wgsl(&BILINEAR_PTS_BWD_MARK, Spec::new().bool("DIRECT", direct));
        assert!(!sm.contains("workgroupBarrier"));
        assert!(sm.contains("atomicOr"));
        assert!(!sm.contains("atomicCompareExchangeWeak"));
        assert_no_const_nonfinite(&sm, "bilinear_pts_bwd_mark");
        for c4 in [false, true] {
            if c4 && !direct {
                continue;
            }
            for gf in [false, true] {
                let s =
                    spec_f16_flags(Spec::new().bool("DIRECT", direct).bool("C4", c4), &[("GRAD_F16", gf)]);
                let sa = portable_wgsl(&BILINEAR_PTS_BWD_ACCUM, s);
                assert!(!sa.contains("workgroupBarrier"));
                assert!(sa.contains("countTrailingZeros"));
                assert!(!sa.contains("atomic"));
                assert_eq!(sa.contains("enable f16"), gf);
                assert_no_const_nonfinite(&sa, "bilinear_pts_bwd_accum");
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
    let hw = h * w;
    let m_len = k * pts;
    let mut out = vec![0.0f32; b * k * c * pts];
    let mut df = vec![0.0f64; b * c * hw];
    let mut dpx = vec![0.0f32; b * m_len];
    let mut dpy = vec![0.0f32; b * m_len];
    let max_x = (w - 1) as f32;
    let max_y = (h - 1) as f32;
    for bi in 0..b {
        for m in 0..m_len {
            let ki = m / pts;
            let pi = m % pts;
            let px_v = px[bi * m_len + m];
            let py_v = py[bi * m_len + m];
            let raw_x = px_v / stride - 0.5;
            let raw_y = py_v / stride - 0.5;
            let gx = raw_x.max(0.0).min(max_x);
            let gy = raw_y.max(0.0).min(max_y);
            let x0 = (gx.floor() as usize).min(w - 1);
            let y0 = (gy.floor() as usize).min(h - 1);
            let x1 = (x0 + 1).min(w - 1);
            let y1 = (y0 + 1).min(h - 1);
            let wx1 = gx - x0 as f32;
            let wy1 = gy - y0 as f32;
            let wx0 = 1.0 - wx1;
            let wy0 = 1.0 - wy1;
            let (p00, p01, p10, p11) = (y0 * w + x0, y0 * w + x1, y1 * w + x0, y1 * w + x1);
            let in_x = !raw_x.is_nan() && raw_x >= 0.0 && raw_x <= max_x;
            let in_y = !raw_y.is_nan() && raw_y >= 0.0 && raw_y <= max_y;
            let mut ax = 0.0f64;
            let mut ay = 0.0f64;
            for ci in 0..c {
                let fc = (bi * c + ci) * hw;
                let oi = ((bi * k + ki) * c + ci) * pts + pi;
                let (f00, f01, f10, f11) = (feat[fc + p00], feat[fc + p01], feat[fc + p10], feat[fc + p11]);
                out[oi] = (wy0 * wx0) * f00 + (wy0 * wx1) * f01 + (wy1 * wx0) * f10 + (wy1 * wx1) * f11;
                let g = grad_out[oi];
                df[fc + p00] += f64::from(g * (wy0 * wx0));
                df[fc + p01] += f64::from(g * (wy0 * wx1));
                df[fc + p10] += f64::from(g * (wy1 * wx0));
                df[fc + p11] += f64::from(g * (wy1 * wx1));
                if in_x {
                    ax += f64::from(g) * f64::from(wy0 * (f01 - f00) + wy1 * (f11 - f10));
                }
                if in_y {
                    ay += f64::from(g) * f64::from(wx0 * (f10 - f00) + wx1 * (f11 - f01));
                }
            }
            dpx[bi * m_len + m] = if in_x { (ax / f64::from(stride)) as f32 } else { 0.0 };
            dpy[bi * m_len + m] = if in_y { (ay / f64::from(stride)) as f32 } else { 0.0 };
        }
    }
    (out, df.into_iter().map(|v| v as f32).collect(), dpx, dpy)
}

#[test]
fn bilinear_pts_raw_kernels_match_cpu_f32_and_f16() {
    let Some(ctx) = ctx() else { return };
    if ctx.caps().max_storage_buffers < 6 {
        return;
    }
    let mut rng = Rng::seed(5501);
    for &(b, c, h, w, k, pts, stride) in &[
        (2usize, 8usize, 6usize, 7usize, 5usize, 9usize, 8.0f32),
        (2, 16, 40, 40, 17, 9, 16.0), // DIRECT + C4 eligible (HW=1600)
        (1, 8, 60, 60, 12, 9, 8.0),   // BUCKETED (HW=3600 > 2048)
        (1, 4, 1, 1, 4, 9, 32.0),     // 1x1 heavy collision
        (2, 6, 5, 4, 13, 1, 1.0),     // general pts=1 ([B, M, C])
    ] {
        let hw = h * w;
        let m = k * pts;
        let feat: Vec<f32> = (0..b * c * hw).map(|_| rng.uniform(-2.0, 2.0)).collect();
        let px: Vec<f32> = (0..b * m).map(|_| rng.uniform(-4.0, (w as f32 + 1.0) * stride)).collect();
        let py: Vec<f32> = (0..b * m).map(|_| rng.uniform(-4.0, (h as f32 + 1.0) * stride)).collect();
        let grad: Vec<f32> = (0..b * k * c * pts).map(|_| rng.uniform(-1.0, 1.0)).collect();
        let (w_out, w_df, w_dpx, w_dpy) = cpu_ref(&feat, &px, &py, &grad, [b, c, h, w], k, pts, stride);

        let (fb, pxb, pyb, gb) =
            (upload_pod(&ctx, &feat), upload_pod(&ctx, &px), upload_pod(&ctx, &py), upload_pod(&ctx, &grad));
        let out_b = ctx.alloc(DType::F32.bytes(w_out.len())).unwrap();
        let df_b = ctx.alloc(DType::F32.bytes(feat.len())).unwrap();
        let dpx_b = ctx.alloc(DType::F32.bytes(px.len())).unwrap();
        let dpy_b = ctx.alloc(DType::F32.bytes(py.len())).unwrap();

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
            DType::F32,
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
            [DType::F32, DType::F32],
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
            DType::F32,
        )
        .unwrap();
        assert_close_slice(&read_pod(&ctx, out_b.raw(), w_out.len()), &w_out, ..=1e-5, "bpts fwd");
        assert_close_slice(&read_pod(&ctx, df_b.raw(), feat.len()), &w_df, ..=5e-5, "bpts d_feat");
        assert_close_slice(&read_pod(&ctx, dpx_b.raw(), px.len()), &w_dpx, ..=3e-5, "bpts d_px");
        assert_close_slice(&read_pod(&ctx, dpy_b.raw(), py.len()), &w_dpy, ..=3e-5, "bpts d_py");

        if ctx.caps().shader_f16 && h > 1 && hw <= 1600 {
            let (f16, g16) = (f16_round(&feat), f16_round(&grad));
            let (w16_out, w16_df, w16_dpx, w16_dpy) =
                cpu_ref(&f16, &px, &py, &g16, [b, c, h, w], k, pts, stride);
            let (fb16, gb16) = (upload_dtype(&ctx, &feat, DType::F16), upload_dtype(&ctx, &grad, DType::F16));
            bilinear_pts_fwd(
                &ctx,
                fb16.raw(),
                pxb.raw(),
                pyb.raw(),
                out_b.raw(),
                [b, c, h, w],
                k,
                pts,
                stride,
                DType::F16,
            )
            .unwrap();
            bilinear_pts_bwd_coords(
                &ctx,
                fb16.raw(),
                pxb.raw(),
                pyb.raw(),
                gb16.raw(),
                Some(dpx_b.raw()),
                Some(dpy_b.raw()),
                [b, c, h, w],
                k,
                pts,
                stride,
                [DType::F16, DType::F16],
            )
            .unwrap();
            bilinear_pts_bwd_feat(
                &ctx,
                pxb.raw(),
                pyb.raw(),
                gb16.raw(),
                df_b.raw(),
                [b, c, h, w],
                k,
                pts,
                stride,
                DType::F16,
            )
            .unwrap();
            assert_close_slice(&read_pod(&ctx, out_b.raw(), w_out.len()), &w16_out, ..=2e-5, "bpts f16 fwd");
            assert_close_slice(&read_pod(&ctx, df_b.raw(), feat.len()), &w16_df, ..=1e-4, "bpts f16 df");
            assert_close_slice(&read_pod(&ctx, dpx_b.raw(), px.len()), &w16_dpx, ..=1e-4, "bpts f16 dpx");
            assert_close_slice(&read_pod(&ctx, dpy_b.raw(), py.len()), &w16_dpy, ..=1e-4, "bpts f16 dpy");
        }
    }
}

#[test]
fn bilinear_pts_raw_kernels_reject_aliasing_and_match_forced_bucket_collisions() {
    let Some(ctx) = ctx() else { return };
    if ctx.caps().max_storage_buffers < 6 {
        return;
    }
    // 1. Writable output aliasing checks reject before clearing or dispatching.
    let b1 = ctx.alloc(256).unwrap();
    let b2 = ctx.alloc(256).unwrap();
    let b3 = ctx.alloc(256).unwrap();
    let b4 = ctx.alloc(256).unwrap();
    assert!(matches!(
        bilinear_pts_fwd(&ctx, b1.raw(), b2.raw(), b3.raw(), b1.raw(), [1, 2, 2, 2], 1, 1, 1.0, DType::F32),
        Err(GpuError::Shape(_))
    ));
    assert!(matches!(
        bilinear_pts_fwd(&ctx, b1.raw(), b2.raw(), b3.raw(), b2.raw(), [1, 2, 2, 2], 1, 1, 1.0, DType::F32),
        Err(GpuError::Shape(_))
    ));
    assert!(matches!(
        bilinear_pts_bwd_coords(
            &ctx,
            b1.raw(),
            b2.raw(),
            b3.raw(),
            b4.raw(),
            Some(b1.raw()),
            None,
            [1, 2, 2, 2],
            1,
            1,
            1.0,
            [DType::F32, DType::F32],
        ),
        Err(GpuError::Shape(_))
    ));
    let d_out = ctx.alloc(256).unwrap();
    assert!(matches!(
        bilinear_pts_bwd_coords(
            &ctx,
            b1.raw(),
            b2.raw(),
            b3.raw(),
            b4.raw(),
            Some(d_out.raw()),
            Some(d_out.raw()),
            [1, 2, 2, 2],
            1,
            1,
            1.0,
            [DType::F32, DType::F32],
        ),
        Err(GpuError::Shape(_))
    ));
    assert!(matches!(
        bilinear_pts_bwd_feat(
            &ctx,
            b1.raw(),
            b2.raw(),
            b3.raw(),
            b3.raw(),
            [1, 2, 2, 2],
            1,
            1,
            1.0,
            DType::F32
        ),
        Err(GpuError::Shape(_))
    ));

    // 2. Forced bucket collisions (R=4 < HW=16) match DIRECT (R=16) and CPU reference.
    let mut rng = Rng::seed(5599);
    let (b, c, h, w, k, pts, stride) = (2usize, 8usize, 4usize, 4usize, 7usize, 9usize, 8.0f32);
    let feat: Vec<f32> = (0..b * c * h * w).map(|_| rng.uniform(-1.5, 1.5)).collect();
    let px: Vec<f32> = (0..b * k * pts).map(|_| rng.uniform(-2.0, 36.0)).collect();
    let py: Vec<f32> = (0..b * k * pts).map(|_| rng.uniform(-2.0, 36.0)).collect();
    let grad: Vec<f32> = (0..b * k * c * pts).map(|_| rng.uniform(-1.0, 1.0)).collect();
    let (_, want_df, _, _) = cpu_ref(&feat, &px, &py, &grad, [b, c, h, w], k, pts, stride);

    let (pxb, pyb, gb) = (upload_pod(&ctx, &px), upload_pod(&ctx, &py), upload_pod(&ctx, &grad));
    let df_direct = ctx.alloc(DType::F32.bytes(feat.len())).unwrap();
    let df_bkt = ctx.alloc(DType::F32.bytes(feat.len())).unwrap();
    bilinear_pts_bwd_feat_with_buckets(
        &ctx,
        pxb.raw(),
        pyb.raw(),
        gb.raw(),
        df_direct.raw(),
        [b, c, h, w],
        k,
        pts,
        stride,
        DType::F32,
        16,
    )
    .unwrap();
    bilinear_pts_bwd_feat_with_buckets(
        &ctx,
        pxb.raw(),
        pyb.raw(),
        gb.raw(),
        df_bkt.raw(),
        [b, c, h, w],
        k,
        pts,
        stride,
        DType::F32,
        4,
    )
    .unwrap();
    let v_dir = read_pod(&ctx, df_direct.raw(), feat.len());
    let v_bkt = read_pod(&ctx, df_bkt.raw(), feat.len());
    assert_close_slice(&v_dir, &want_df, ..=5e-5, "direct df");
    assert_close_slice(&v_bkt, &want_df, ..=5e-5, "forced bucket R=4 df");
}
