use super::*;
use crate::kernels::{assert_clean_portable_wgsl, assert_close_slice};
use crate::tests::{ctx, f16_round, read_dtype, read_pod, upload_dtype, upload_pod};
use folo_core::rng::Rng;

#[test]
fn sparse_geo_bias_wgsl_is_portable_and_clean() {
    for p_mode in [0u32, 1, 2] {
        for &(w1f, b1f, w2f) in &[(false, false, false), (true, false, false), (true, true, true)] {
            let sf = spec_f16_flags(
                Spec::new().u32("P_MODE", p_mode),
                &[("W1_F16", w1f), ("B1_F16", b1f), ("W2_F16", w2f)],
            );
            assert_clean_portable_wgsl(&SPARSE_GEO_BIAS_FWD, sf, w1f || b1f || w2f, &["select(0.0, ld_w2("]);
        }
        for &(w1f, gf) in &[(false, false), (true, false), (false, true), (true, true)] {
            let sb = spec_f16_flags(
                Spec::new().u32("P_MODE", p_mode),
                &[("W1_F16", w1f), ("B1_F16", w1f), ("W2_F16", w1f), ("GRAD_F16", gf)],
            );
            let banned = &["select(0.0, ld_w2(", "select(0.0, ld_grad("];
            assert_clean_portable_wgsl(&SPARSE_GEO_BIAS_BWD_BOXES, sb.clone(), w1f || gf, banned);
            for h_wide in [false, true] {
                assert_clean_portable_wgsl(
                    &SPARSE_GEO_BIAS_BWD_PARAMS_PART,
                    sb.clone().bool("H_WIDE", h_wide),
                    w1f || gf,
                    banned,
                );
            }
        }
    }
    for &(nw1, nb1, nw2) in &[
        (true, true, true),
        (true, false, false),
        (false, true, false),
        (false, false, true),
        (true, false, true),
    ] {
        for &f16_on in &[false, true] {
            let sr = spec_f16_flags(
                Spec::new().bool("NEED_W1", nw1).bool("NEED_B1", nb1).bool("NEED_W2", nw2),
                &[("W1_F16", nw1 && f16_on), ("B1_F16", nb1 && f16_on), ("W2_F16", nw2 && f16_on)],
            );
            assert_clean_portable_wgsl(&SPARSE_GEO_BIAS_BWD_PARAMS_REDUCE, sr, f16_on, &[]);
        }
    }
}

#[allow(clippy::type_complexity)]
fn cpu_ref(
    boxes: &[f32],
    w1: &[f32],
    b1: &[f32],
    w2: &[f32],
    grad_out: &[f32],
    [b, n, h_geo, heads]: [usize; 4],
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut out = vec![0.0f32; b * heads * n * n];
    let mut d_boxes = vec![0.0f64; b * n * 4];
    let mut d_w1 = vec![0.0f64; h_geo * 5];
    let mut d_b1 = vec![0.0f64; h_geo];
    let mut d_w2 = vec![0.0f64; heads * h_geo];

    let max_wa = |a: f64, b: f64| {
        if a > b {
            1.0
        } else if a == b {
            0.5
        } else {
            0.0
        }
    };
    let min_wa = |a: f64, b: f64| {
        if a < b {
            1.0
        } else if a == b {
            0.5
        } else {
            0.0
        }
    };

    for bi in 0..b {
        for i in 0..n {
            let off_i = (bi * n + i) * 4;
            let (x1i, y1i, x2i, y2i) = (
                f64::from(boxes[off_i]),
                f64::from(boxes[off_i + 1]),
                f64::from(boxes[off_i + 2]),
                f64::from(boxes[off_i + 3]),
            );
            let (cxi, cyi) = (0.5 * (x1i + x2i), 0.5 * (y1i + y2i));
            let (dxi_b, dyi_b) = (x2i - x1i, y2i - y1i);
            let (bwi, bhi) = (dxi_b.max(1e-3), dyi_b.max(1e-3));
            let areai = bwi * bhi;

            for j in 0..n {
                let off_j = (bi * n + j) * 4;
                let (x1j, y1j, x2j, y2j) = (
                    f64::from(boxes[off_j]),
                    f64::from(boxes[off_j + 1]),
                    f64::from(boxes[off_j + 2]),
                    f64::from(boxes[off_j + 3]),
                );
                let (cxj, cyj) = (0.5 * (x1j + x2j), 0.5 * (y1j + y2j));
                let (dxj_b, dyj_b) = (x2j - x1j, y2j - y1j);
                let (bwj, bhj) = (dxj_b.max(1e-3), dyj_b.max(1e-3));
                let areaj = bwj * bhj;

                let (dcx, dcy) = (cxi - cxj, cyi - cyj);
                let abs_dx = (dcx * dcx + 1e-6).sqrt();
                let abs_dy = (dcy * dcy + 1e-6).sqrt();
                let t0 = abs_dx / bwi + 1e-3;
                let t1 = abs_dy / bhi + 1e-3;
                let rw_raw = bwj / bwi;
                let rh_raw = bhj / bhi;
                let rw = rw_raw.clamp(1e-4, 1e4);
                let rh = rh_raw.clamp(1e-4, 1e4);

                let ix1 = x1i.max(x1j);
                let iy1 = y1i.max(y1j);
                let ix2 = x2i.min(x2j);
                let iy2 = y2i.min(y2j);
                let iw_raw = ix2 - ix1;
                let ih_raw = iy2 - iy1;
                let iw = iw_raw.max(0.0);
                let ih = ih_raw.max(0.0);
                let inter = iw * ih;
                let union_raw = areai + areaj - inter;
                let union_v = union_raw.max(1e-6);
                let iou = inter / union_v;
                let r = [t0.ln(), t1.ln(), rw.ln(), rh.ln(), iou];

                let mut a = vec![0.0f64; h_geo];
                let mut dsilu = vec![0.0f64; h_geo];
                for h in 0..h_geo {
                    let mut u = f64::from(b1[h]);
                    for k in 0..5 {
                        u += f64::from(w1[h * 5 + k]) * r[k];
                    }
                    let sig = 1.0 / (1.0 + (-u).exp());
                    a[h] = u * sig;
                    dsilu[h] = sig + u * sig * (1.0 - sig);
                }

                let mut dr = [0.0f64; 5];
                for p in 0..heads {
                    let mut y = 0.0f64;
                    for h in 0..h_geo {
                        y += f64::from(w2[p * h_geo + h]) * a[h];
                    }
                    let oi = ((bi * heads + p) * n + i) * n + j;
                    out[oi] = y as f32;
                }
                for h in 0..h_geo {
                    let mut da = 0.0f64;
                    for p in 0..heads {
                        let g = f64::from(grad_out[((bi * heads + p) * n + i) * n + j]);
                        da += g * f64::from(w2[p * h_geo + h]);
                        d_w2[p * h_geo + h] += g * a[h];
                    }
                    let du = da * dsilu[h];
                    d_b1[h] += du;
                    for k in 0..5 {
                        d_w1[h * 5 + k] += du * r[k];
                        dr[k] += du * f64::from(w1[h * 5 + k]);
                    }
                }

                let dt0 = dr[0] / t0;
                let dt1 = dr[1] / t1;
                let d_dcx = dt0 * dcx / (bwi * abs_dx);
                let d_dcy = dt1 * dcy / (bhi * abs_dy);
                let mut dbwi = -dt0 * abs_dx / (bwi * bwi);
                let mut dbhi = -dt1 * abs_dy / (bhi * bhi);
                let mut dbwj = 0.0f64;
                let mut dbhj = 0.0f64;
                if (1e-4..=1e4).contains(&rw_raw) {
                    dbwi -= dr[2] / bwi;
                    dbwj += dr[2] / bwj;
                }
                if (1e-4..=1e4).contains(&rh_raw) {
                    dbhi -= dr[3] / bhi;
                    dbhj += dr[3] / bhj;
                }
                let d_union = -dr[4] * iou / union_v;
                let d_union_raw = if union_raw >= 1e-6 { d_union } else { 0.0 };
                let d_inter = dr[4] / union_v - d_union_raw;
                dbwi += d_union_raw * bhi;
                dbhi += d_union_raw * bwi;
                dbwj += d_union_raw * bhj;
                dbhj += d_union_raw * bwj;
                let d_iw_raw = if iw_raw > 0.0 { d_inter * ih } else { 0.0 };
                let d_ih_raw = if ih_raw > 0.0 { d_inter * iw } else { 0.0 };
                let wx1 = max_wa(x1i, x1j);
                let wy1 = max_wa(y1i, y1j);
                let wx2 = min_wa(x2i, x2j);
                let wy2 = min_wa(y2i, y2j);
                let ddxi = if dxi_b >= 1e-3 { dbwi } else { 0.0 };
                let ddyi = if dyi_b >= 1e-3 { dbhi } else { 0.0 };
                let ddxj = if dxj_b >= 1e-3 { dbwj } else { 0.0 };
                let ddyj = if dyj_b >= 1e-3 { dbhj } else { 0.0 };
                d_boxes[off_i] += 0.5 * d_dcx - ddxi - d_iw_raw * wx1;
                d_boxes[off_i + 1] += 0.5 * d_dcy - ddyi - d_ih_raw * wy1;
                d_boxes[off_i + 2] += 0.5 * d_dcx + ddxi + d_iw_raw * wx2;
                d_boxes[off_i + 3] += 0.5 * d_dcy + ddyi + d_ih_raw * wy2;
                d_boxes[off_j] += -0.5 * d_dcx - ddxj - d_iw_raw * (1.0 - wx1);
                d_boxes[off_j + 1] += -0.5 * d_dcy - ddyj - d_ih_raw * (1.0 - wy1);
                d_boxes[off_j + 2] += -0.5 * d_dcx + ddxj + d_iw_raw * (1.0 - wx2);
                d_boxes[off_j + 3] += -0.5 * d_dcy + ddyj + d_ih_raw * (1.0 - wy2);
            }
        }
    }
    (
        out,
        d_boxes.into_iter().map(|v| v as f32).collect(),
        d_w1.into_iter().map(|v| v as f32).collect(),
        d_b1.into_iter().map(|v| v as f32).collect(),
        d_w2.into_iter().map(|v| v as f32).collect(),
    )
}

#[test]
fn sparse_geo_bias_raw_kernels_match_cpu_f32_and_f16() {
    let Some(ctx) = ctx() else { return };
    if ctx.caps().max_storage_buffers < 6 {
        return;
    }
    let mut rng = Rng::seed(7101);
    for &(b, n, h_geo, heads) in &[
        (1usize, 1usize, 16usize, 2usize), // N=1 singleton, heads=2 tail
        (2, 11, 16, 3),                    // P_MODE=0 odd heads=3 tail
        (2, 13, 16, 4),                    // P_MODE=0, H<=16
        (2, 37, 16, 6),                    // P_MODE=1, heads=6 tail, crosses 32-col tile boundary
        (1, 19, 24, 11),                   // P_MODE=2, odd heads=11 tail, H_WIDE=true
        (1, 9, 32, 32),                    // max H=32, max heads=32
    ] {
        let mut boxes = Vec::with_capacity(b * n * 4);
        for k in 0..b * n {
            let (x1, y1, x2, y2) = match k % 7 {
                0 => (0.0, 0.0, 0.0, 0.0),         // zero-size degenerate
                1 => (40.0, 30.0, 35.0, 28.0),     // inverted box (clamped bw/bh=1e-3)
                2 => (10.0, 10.0, 50.0, 50.0),     // tied edge candidate
                3 => (10.0, 10.0, 50.0, 50.0),     // exact duplicate box
                4 => (200.0, 200.0, 240.0, 260.0), // disjoint box
                _ => {
                    let x1 = rng.uniform(0.0, 100.0);
                    let y1 = rng.uniform(0.0, 100.0);
                    (x1, y1, x1 + rng.uniform(2.0, 80.0), y1 + rng.uniform(2.0, 80.0))
                }
            };
            boxes.extend_from_slice(&[x1, y1, x2, y2]);
        }
        let w1: Vec<f32> = (0..h_geo * 5).map(|_| rng.uniform(-0.5, 0.5)).collect();
        let b1: Vec<f32> = (0..h_geo).map(|_| rng.uniform(-0.3, 0.3)).collect();
        let w2: Vec<f32> = (0..heads * h_geo).map(|_| rng.uniform(-0.4, 0.4)).collect();
        let grad: Vec<f32> = (0..b * heads * n * n).map(|_| rng.uniform(-0.5, 0.5)).collect();
        let (w_out, w_db, w_dw1, w_db1, w_dw2) = cpu_ref(&boxes, &w1, &b1, &w2, &grad, [b, n, h_geo, heads]);

        let (bb, w1b, b1b, w2b, gb) = (
            upload_pod(&ctx, &boxes),
            upload_pod(&ctx, &w1),
            upload_pod(&ctx, &b1),
            upload_pod(&ctx, &w2),
            upload_pod(&ctx, &grad),
        );
        let out_b = ctx.alloc(DType::F32.bytes(w_out.len())).unwrap();
        let dbox_b = ctx.alloc(DType::F32.bytes(boxes.len())).unwrap();
        let dw1_b = ctx.alloc(DType::F32.bytes(w1.len())).unwrap();
        let db1_b = ctx.alloc(DType::F32.bytes(b1.len())).unwrap();
        let dw2_b = ctx.alloc(DType::F32.bytes(w2.len())).unwrap();

        sparse_geo_bias_fwd(
            &ctx,
            bb.raw(),
            w1b.raw(),
            b1b.raw(),
            w2b.raw(),
            out_b.raw(),
            [b, n, h_geo, heads],
            [DType::F32; 3],
        )
        .unwrap();
        sparse_geo_bias_bwd_boxes(
            &ctx,
            bb.raw(),
            w1b.raw(),
            b1b.raw(),
            w2b.raw(),
            gb.raw(),
            dbox_b.raw(),
            [b, n, h_geo, heads],
            [DType::F32; 4],
        )
        .unwrap();
        sparse_geo_bias_bwd_params(
            &ctx,
            bb.raw(),
            w1b.raw(),
            b1b.raw(),
            w2b.raw(),
            gb.raw(),
            Some(dw1_b.raw()),
            Some(db1_b.raw()),
            Some(dw2_b.raw()),
            [b, n, h_geo, heads],
            [DType::F32; 4],
        )
        .unwrap();
        let tag = format!("b={b} n={n} h={h_geo} p={heads}");
        assert_close_slice(&read_pod(&ctx, out_b.raw(), w_out.len()), &w_out, ..=2e-5, &format!("{tag} fwd"));
        assert_close_slice(
            &read_pod(&ctx, dbox_b.raw(), boxes.len()),
            &w_db,
            ..=2e-4,
            &format!("{tag} d_boxes"),
        );
        assert_close_slice(&read_pod(&ctx, dw1_b.raw(), w1.len()), &w_dw1, ..=2e-3, &format!("{tag} d_w1"));
        assert_close_slice(&read_pod(&ctx, db1_b.raw(), b1.len()), &w_db1, ..=1e-3, &format!("{tag} d_b1"));
        assert_close_slice(&read_pod(&ctx, dw2_b.raw(), w2.len()), &w_dw2, ..=2e-3, &format!("{tag} d_w2"));

        // Verify every partial parameter-grad subset (including single-output w2-only, b1-only, w1-only)
        // binds distinct writable buffers with zero aliasing and matches the CPU reference.
        if heads == 6 {
            for &(nw1, nb1, nw2) in &[
                (true, false, false),
                (false, true, false),
                (false, false, true),
                (true, true, false),
                (true, false, true),
                (false, true, true),
            ] {
                let p_dw1 = nw1.then(|| ctx.alloc(DType::F32.bytes(w1.len())).unwrap());
                let p_db1 = nb1.then(|| ctx.alloc(DType::F32.bytes(b1.len())).unwrap());
                let p_dw2 = nw2.then(|| ctx.alloc(DType::F32.bytes(w2.len())).unwrap());
                sparse_geo_bias_bwd_params(
                    &ctx,
                    bb.raw(),
                    w1b.raw(),
                    b1b.raw(),
                    w2b.raw(),
                    gb.raw(),
                    p_dw1.as_ref().map(|x| x.raw()),
                    p_db1.as_ref().map(|x| x.raw()),
                    p_dw2.as_ref().map(|x| x.raw()),
                    [b, n, h_geo, heads],
                    [DType::F32; 4],
                )
                .unwrap();
                if let Some(buf) = &p_dw1 {
                    assert_close_slice(&read_pod(&ctx, buf.raw(), w1.len()), &w_dw1, ..=2e-3, "part d_w1");
                }
                if let Some(buf) = &p_db1 {
                    assert_close_slice(&read_pod(&ctx, buf.raw(), b1.len()), &w_db1, ..=1e-3, "part d_b1");
                }
                if let Some(buf) = &p_dw2 {
                    assert_close_slice(&read_pod(&ctx, buf.raw(), w2.len()), &w_dw2, ..=2e-3, "part d_w2");
                }
            }
        }

        if ctx.caps().shader_f16 && heads <= 12 {
            let (w1h, b1h, w2h, gh) = (f16_round(&w1), f16_round(&b1), f16_round(&w2), f16_round(&grad));
            let (w_o16, w_db16, w_dw1_16, w_db1_16, w_dw2_16) =
                cpu_ref(&boxes, &w1h, &b1h, &w2h, &gh, [b, n, h_geo, heads]);
            let (w1b16, b1b16, w2b16, gb16) = (
                upload_dtype(&ctx, &w1, DType::F16),
                upload_dtype(&ctx, &b1, DType::F16),
                upload_dtype(&ctx, &w2, DType::F16),
                upload_dtype(&ctx, &grad, DType::F16),
            );
            let dw1_16 = ctx.alloc(DType::F16.bytes(w1.len())).unwrap();
            let db1_16 = ctx.alloc(DType::F16.bytes(b1.len())).unwrap();
            let dw2_16 = ctx.alloc(DType::F16.bytes(w2.len())).unwrap();
            sparse_geo_bias_fwd(
                &ctx,
                bb.raw(),
                w1b16.raw(),
                b1b16.raw(),
                w2b16.raw(),
                out_b.raw(),
                [b, n, h_geo, heads],
                [DType::F16; 3],
            )
            .unwrap();
            sparse_geo_bias_bwd_boxes(
                &ctx,
                bb.raw(),
                w1b16.raw(),
                b1b16.raw(),
                w2b16.raw(),
                gb16.raw(),
                dbox_b.raw(),
                [b, n, h_geo, heads],
                [DType::F16; 4],
            )
            .unwrap();
            sparse_geo_bias_bwd_params(
                &ctx,
                bb.raw(),
                w1b16.raw(),
                b1b16.raw(),
                w2b16.raw(),
                gb16.raw(),
                Some(dw1_16.raw()),
                Some(db1_16.raw()),
                Some(dw2_16.raw()),
                [b, n, h_geo, heads],
                [DType::F16; 4],
            )
            .unwrap();
            assert_close_slice(
                &read_pod(&ctx, out_b.raw(), w_o16.len()),
                &w_o16,
                ..=2e-5,
                &format!("{tag} f16 fwd"),
            );
            assert_close_slice(
                &read_pod(&ctx, dbox_b.raw(), boxes.len()),
                &w_db16,
                ..=2e-4,
                &format!("{tag} f16 d_boxes"),
            );
            for (buf, want, label) in [
                (dw1_16.raw(), &w_dw1_16[..], "f16 d_w1"),
                (db1_16.raw(), &w_db1_16[..], "f16 d_b1"),
                (dw2_16.raw(), &w_dw2_16[..], "f16 d_w2"),
            ] {
                let got = read_dtype(&ctx, buf, want.len(), DType::F16);
                assert!(got.iter().all(|v| v.is_finite()), "{tag} {label}: non-finite GPU grad");
                assert!(want.iter().all(|v| v.is_finite()), "{tag} {label}: non-finite CPU grad");
                crate::tests::assert_close(&got, want, 2e-2, 2e-3, &format!("{tag} {label}"));
            }
        }
    }
}

#[test]
fn sparse_geo_bias_raw_kernels_validate_aliasing_bounds_and_empty() {
    let Some(ctx) = ctx() else { return };
    if ctx.caps().max_storage_buffers < 6 {
        return;
    }
    let [a, b, c, d, e, f, g] = [(); 7].map(|()| ctx.alloc(1024).unwrap());
    let (a, b, c, d, e, f, g) = (a.raw(), b.raw(), c.raw(), d.raw(), e.raw(), f.raw(), g.raw());

    // Out-of-bounds h_geo / heads and writable output aliasing rejected.
    for (out, dims) in [(e, [1, 2, 0, 2]), (e, [1, 2, 33, 2]), (e, [1, 2, 16, 33]), (a, [1, 2, 4, 2])] {
        assert!(matches!(
            sparse_geo_bias_fwd(&ctx, a, b, c, d, out, dims, [DType::F32; 3]),
            Err(GpuError::Shape(_))
        ));
    }
    assert!(matches!(
        sparse_geo_bias_bwd_boxes(&ctx, a, b, c, d, e, a, [1, 2, 4, 2], [DType::F32; 4]),
        Err(GpuError::Shape(_))
    ));
    assert!(matches!(
        sparse_geo_bias_bwd_params(
            &ctx,
            a,
            b,
            c,
            d,
            e,
            Some(f),
            Some(f),
            None,
            [1, 2, 4, 2],
            [DType::F32; 4]
        ),
        Err(GpuError::Shape(_))
    ));

    // Zero-dim N=0 clears requested param outputs cleanly.
    let init = upload_pod(&ctx, &[1.5f32; 20]);
    let z = [2, 0, 4, 2];
    sparse_geo_bias_fwd(&ctx, a, b, c, d, e, z, [DType::F32; 3]).unwrap();
    sparse_geo_bias_bwd_boxes(&ctx, a, b, c, d, e, f, z, [DType::F32; 4]).unwrap();
    sparse_geo_bias_bwd_params(&ctx, a, b, c, d, e, Some(init.raw()), Some(f), Some(g), z, [DType::F32; 4])
        .unwrap();
    assert_eq!(read_pod::<f32>(&ctx, init.raw(), 20), vec![0.0; 20]);
}
