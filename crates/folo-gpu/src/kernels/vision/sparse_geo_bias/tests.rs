use super::*;
use crate::kernels::{assert_clean_portable_wgsl, assert_close_slice};
use crate::tests::{
    alloc_dt, alloc_f32, ctx, f16_round, read_dtype, read_pod, unif_vec, upload_dtype, upload_pod,
};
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
            for hw in [false, true] {
                assert_clean_portable_wgsl(
                    &SPARSE_GEO_BIAS_BWD_PARAMS_PART,
                    sb.clone().bool("H_WIDE", hw),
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
        for f16_on in [false, true] {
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
    let (mut out, mut d_boxes) = (vec![0.0f32; b * heads * n * n], vec![0.0f64; b * n * 4]);
    let (mut d_w1, mut d_b1, mut d_w2) =
        (vec![0.0f64; h_geo * 5], vec![0.0f64; h_geo], vec![0.0f64; heads * h_geo]);
    let cmp_w = |a: f64, b: f64, max: bool| {
        if a == b {
            0.5
        } else if (a > b) == max {
            1.0
        } else {
            0.0
        }
    };
    let box4 = |off: usize| {
        let [x1, y1, x2, y2] = std::array::from_fn(|k| f64::from(boxes[off + k]));
        let (dx, dy) = (x2 - x1, y2 - y1);
        let (bw, bh) = (dx.max(1e-3), dy.max(1e-3));
        ([x1, y1, x2, y2], (0.5 * (x1 + x2), 0.5 * (y1 + y2)), (dx, dy), (bw, bh), bw * bh)
    };
    for bi in 0..b {
        for i in 0..n {
            let off_i = (bi * n + i) * 4;
            let ([x1i, y1i, x2i, y2i], (cxi, cyi), (dxi_b, dyi_b), (bwi, bhi), areai) = box4(off_i);
            for j in 0..n {
                let off_j = (bi * n + j) * 4;
                let ([x1j, y1j, x2j, y2j], (cxj, cyj), (dxj_b, dyj_b), (bwj, bhj), areaj) = box4(off_j);
                let (dcx, dcy) = (cxi - cxj, cyi - cyj);
                let (abs_dx, abs_dy) = ((dcx * dcx + 1e-6).sqrt(), (dcy * dcy + 1e-6).sqrt());
                let (t0, t1, rw_raw, rh_raw) =
                    (abs_dx / bwi + 1e-3, abs_dy / bhi + 1e-3, bwj / bwi, bhj / bhi);
                let (iw_raw, ih_raw) = (x2i.min(x2j) - x1i.max(x1j), y2i.min(y2j) - y1i.max(y1j));
                let (iw, ih) = (iw_raw.max(0.0), ih_raw.max(0.0));
                let inter = iw * ih;
                let (union_raw, union_v) = (areai + areaj - inter, (areai + areaj - inter).max(1e-6));
                let iou = inter / union_v;
                let r = [t0.ln(), t1.ln(), rw_raw.clamp(1e-4, 1e4).ln(), rh_raw.clamp(1e-4, 1e4).ln(), iou];
                let (mut a, mut dsilu) = (vec![0.0f64; h_geo], vec![0.0f64; h_geo]);
                for h in 0..h_geo {
                    let u = f64::from(b1[h]) + (0..5).map(|k| f64::from(w1[h * 5 + k]) * r[k]).sum::<f64>();
                    let sig = 1.0 / (1.0 + (-u).exp());
                    (a[h], dsilu[h]) = (u * sig, sig + u * sig * (1.0 - sig));
                }
                for p in 0..heads {
                    out[((bi * heads + p) * n + i) * n + j] =
                        (0..h_geo).map(|h| f64::from(w2[p * h_geo + h]) * a[h]).sum::<f64>() as f32;
                }
                let mut dr = [0.0f64; 5];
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
                let (dt0, dt1) = (dr[0] / t0, dr[1] / t1);
                let (d_dcx, d_dcy) = (dt0 * dcx / (bwi * abs_dx), dt1 * dcy / (bhi * abs_dy));
                let (mut dbwi, mut dbhi, mut dbwj, mut dbhj) =
                    (-dt0 * abs_dx / (bwi * bwi), -dt1 * abs_dy / (bhi * bhi), 0.0, 0.0);
                if (1e-4..=1e4).contains(&rw_raw) {
                    (dbwi, dbwj) = (dbwi - dr[2] / bwi, dbwj + dr[2] / bwj);
                }
                if (1e-4..=1e4).contains(&rh_raw) {
                    (dbhi, dbhj) = (dbhi - dr[3] / bhi, dbhj + dr[3] / bhj);
                }
                let d_union_raw = if union_raw >= 1e-6 { -dr[4] * iou / union_v } else { 0.0 };
                let d_inter = dr[4] / union_v - d_union_raw;
                (dbwi, dbhi, dbwj, dbhj) = (
                    dbwi + d_union_raw * bhi,
                    dbhi + d_union_raw * bwi,
                    dbwj + d_union_raw * bhj,
                    dbhj + d_union_raw * bwj,
                );
                let (d_iw_raw, d_ih_raw) = (
                    if iw_raw > 0.0 { d_inter * ih } else { 0.0 },
                    if ih_raw > 0.0 { d_inter * iw } else { 0.0 },
                );
                let (wx1, wy1, wx2, wy2) = (
                    cmp_w(x1i, x1j, true),
                    cmp_w(y1i, y1j, true),
                    cmp_w(x2i, x2j, false),
                    cmp_w(y2i, y2j, false),
                );
                let (ddxi, ddyi, ddxj, ddyj) = (
                    if dxi_b >= 1e-3 { dbwi } else { 0.0 },
                    if dyi_b >= 1e-3 { dbhi } else { 0.0 },
                    if dxj_b >= 1e-3 { dbwj } else { 0.0 },
                    if dyj_b >= 1e-3 { dbhj } else { 0.0 },
                );
                for (k, dv) in [
                    (0, 0.5 * d_dcx - ddxi - d_iw_raw * wx1),
                    (1, 0.5 * d_dcy - ddyi - d_ih_raw * wy1),
                    (2, 0.5 * d_dcx + ddxi + d_iw_raw * wx2),
                    (3, 0.5 * d_dcy + ddyi + d_ih_raw * wy2),
                ] {
                    d_boxes[off_i + k] += dv;
                }
                for (k, dv) in [
                    (0, -0.5 * d_dcx - ddxj - d_iw_raw * (1.0 - wx1)),
                    (1, -0.5 * d_dcy - ddyj - d_ih_raw * (1.0 - wy1)),
                    (2, -0.5 * d_dcx + ddxj + d_iw_raw * (1.0 - wx2)),
                    (3, -0.5 * d_dcy + ddyj + d_ih_raw * (1.0 - wy2)),
                ] {
                    d_boxes[off_j + k] += dv;
                }
            }
        }
    }
    let f32s = |v: Vec<f64>| v.into_iter().map(|x| x as f32).collect();
    (out, f32s(d_boxes), f32s(d_w1), f32s(d_b1), f32s(d_w2))
}

#[test]
fn sparse_geo_bias_raw_kernels_match_cpu_f32_and_f16() {
    let Some(ctx) = ctx().filter(|c| c.caps().max_storage_buffers >= 6) else { return };
    let mut rng = Rng::seed(7101);
    for &(b, n, h_geo, heads) in &[
        (1usize, 1usize, 16usize, 2usize),
        (2, 11, 16, 3),
        (2, 13, 16, 4),
        (2, 37, 16, 6),
        (1, 19, 24, 11),
        (1, 9, 32, 32),
    ] {
        let mut boxes = Vec::with_capacity(b * n * 4);
        for k in 0..b * n {
            let b4 = match k % 7 {
                0 => [0.0; 4],
                1 => [40.0, 30.0, 35.0, 28.0],
                2 | 3 => [10.0, 10.0, 50.0, 50.0],
                4 => [200.0, 200.0, 240.0, 260.0],
                _ => {
                    let (x1, y1) = (rng.uniform(0.0, 100.0), rng.uniform(0.0, 100.0));
                    [x1, y1, x1 + rng.uniform(2.0, 80.0), y1 + rng.uniform(2.0, 80.0)]
                }
            };
            boxes.extend_from_slice(&b4);
        }
        let (w1, b1, w2, grad) = (
            unif_vec(&mut rng, h_geo * 5, -0.5, 0.5),
            unif_vec(&mut rng, h_geo, -0.3, 0.3),
            unif_vec(&mut rng, heads * h_geo, -0.4, 0.4),
            unif_vec(&mut rng, b * heads * n * n, -0.5, 0.5),
        );
        let (dims, bb) = ([b, n, h_geo, heads], upload_pod(&ctx, &boxes));
        let (out_b, dbox_b) = (alloc_f32(&ctx, b * heads * n * n), alloc_f32(&ctx, boxes.len()));
        let dts: &[DType] =
            if ctx.caps().shader_f16 && heads <= 12 { &[DType::F32, DType::F16] } else { &[DType::F32] };
        let tag = format!("b={b} n={n} h={h_geo} p={heads}");
        for &dt in dts {
            let rnd = |v: &[f32]| if dt == DType::F16 { f16_round(v) } else { v.to_vec() };
            let (w_out, w_db, w_dw1, w_db1, w_dw2) =
                cpu_ref(&boxes, &rnd(&w1), &rnd(&b1), &rnd(&w2), &rnd(&grad), dims);
            let (w1b, b1b, w2b, gb) = (
                upload_dtype(&ctx, &w1, dt),
                upload_dtype(&ctx, &b1, dt),
                upload_dtype(&ctx, &w2, dt),
                upload_dtype(&ctx, &grad, dt),
            );
            let (dw1_b, db1_b, dw2_b) =
                (alloc_dt(&ctx, w1.len(), dt), alloc_dt(&ctx, b1.len(), dt), alloc_dt(&ctx, w2.len(), dt));
            sparse_geo_bias_fwd(&ctx, bb.raw(), w1b.raw(), b1b.raw(), w2b.raw(), out_b.raw(), dims, [dt; 3])
                .unwrap();
            sparse_geo_bias_bwd_boxes(
                &ctx,
                bb.raw(),
                w1b.raw(),
                b1b.raw(),
                w2b.raw(),
                gb.raw(),
                dbox_b.raw(),
                dims,
                [dt; 4],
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
                dims,
                [dt; 4],
            )
            .unwrap();
            let pfx = format!("{tag} {dt:?}");
            assert_close_slice(
                &read_pod(&ctx, out_b.raw(), w_out.len()),
                &w_out,
                ..=2e-5,
                &format!("{pfx} fwd"),
            );
            assert_close_slice(
                &read_pod(&ctx, dbox_b.raw(), boxes.len()),
                &w_db,
                ..=2e-4,
                &format!("{pfx} d_boxes"),
            );
            for (buf, want, tol, lbl) in [
                (dw1_b.raw(), &w_dw1[..], 2e-3f32, "d_w1"),
                (db1_b.raw(), &w_db1[..], 1e-3, "d_b1"),
                (dw2_b.raw(), &w_dw2[..], 2e-3, "d_w2"),
            ] {
                let got = read_dtype(&ctx, buf, want.len(), dt);
                if dt == DType::F16 {
                    assert!(
                        got.iter().all(|v| v.is_finite()) && want.iter().all(|v| v.is_finite()),
                        "{pfx} {lbl}: non-finite"
                    );
                    crate::tests::assert_close(&got, want, 2e-2, 2e-3, &format!("{pfx} {lbl}"));
                } else {
                    assert_close_slice(&got, want, ..=tol, &format!("{pfx} {lbl}"));
                }
            }
            if dt == DType::F32 && heads == 6 {
                for &(nw1, nb1, nw2) in &[
                    (true, false, false),
                    (false, true, false),
                    (false, false, true),
                    (true, true, false),
                    (true, false, true),
                    (false, true, true),
                ] {
                    let (p_dw1, p_db1, p_dw2) = (
                        nw1.then(|| alloc_f32(&ctx, w1.len())),
                        nb1.then(|| alloc_f32(&ctx, b1.len())),
                        nw2.then(|| alloc_f32(&ctx, w2.len())),
                    );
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
                        dims,
                        [DType::F32; 4],
                    )
                    .unwrap();
                    for (buf, want, tol, lbl) in [
                        (p_dw1.as_ref(), &w_dw1[..], 2e-3f32, "part d_w1"),
                        (p_db1.as_ref(), &w_db1[..], 1e-3, "part d_b1"),
                        (p_dw2.as_ref(), &w_dw2[..], 2e-3, "part d_w2"),
                    ] {
                        if let Some(buf) = buf {
                            assert_close_slice(&read_pod(&ctx, buf.raw(), want.len()), want, ..=tol, lbl);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn sparse_geo_bias_raw_kernels_validate_aliasing_bounds_and_empty() {
    let Some(ctx) = ctx().filter(|c| c.caps().max_storage_buffers >= 6) else { return };
    let bufs = [(); 7].map(|()| ctx.alloc(1024).unwrap());
    let [a, b, c, d, e, f, g] = bufs.each_ref().map(|x| x.raw());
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
    let (init, z) = (upload_pod(&ctx, &[1.5f32; 20]), [2, 0, 4, 2]);
    sparse_geo_bias_fwd(&ctx, a, b, c, d, e, z, [DType::F32; 3]).unwrap();
    sparse_geo_bias_bwd_boxes(&ctx, a, b, c, d, e, f, z, [DType::F32; 4]).unwrap();
    sparse_geo_bias_bwd_params(&ctx, a, b, c, d, e, Some(init.raw()), Some(f), Some(g), z, [DType::F32; 4])
        .unwrap();
    assert_eq!(read_pod::<f32>(&ctx, init.raw(), 20), vec![0.0; 20]);
}
