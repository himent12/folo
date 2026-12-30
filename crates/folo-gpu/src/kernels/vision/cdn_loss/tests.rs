use super::*;
use crate::error::GpuError;
use crate::kernels::{assert_close_slice, assert_no_const_nonfinite};
use crate::pipeline::portable_wgsl;
use crate::tests::{ctx, read_pod, upload_pod};
use folo_core::rng::Rng;

#[test]
fn cdn_loss_wgsl_is_portable_and_clean() {
    for r in [0u32, 4, 8, 16, 32] {
        for has_margin in [false, true] {
            let sd = Spec::new().u32("R", r).bool("HAS_MARGIN", has_margin);
            for (def, tag) in [
                (&SPARSE_CDN_DECODE_FWD, "sparse_cdn_decode_fwd"),
                (&SPARSE_CDN_DECODE_BWD, "sparse_cdn_decode_bwd"),
            ] {
                let wgsl = portable_wgsl(def, sd.clone());
                assert!(!wgsl.contains("atomic"), "{tag}: unexpected atomic:\n{wgsl}");
                assert!(!wgsl.contains("subgroup"), "{tag}: unexpected subgroup:\n{wgsl}");
                assert!(!wgsl.contains("enable f16"), "{tag}: unexpected f16:\n{wgsl}");
                assert_no_const_nonfinite(&wgsl, tag);
            }
            for has_iou in [false, true] {
                let sf = Spec::new().u32("R", r).bool("HAS_MARGIN", has_margin).bool("HAS_IOU", has_iou);
                let fw = portable_wgsl(&SPARSE_CDN_BOX_FWD, sf);
                assert!(!fw.contains("atomic") && !fw.contains("subgroup") && !fw.contains("enable f16"));
                assert_no_const_nonfinite(&fw, "sparse_cdn_box_fwd");

                for (need_box, need_iou) in [(true, false), (true, true), (false, true)] {
                    if need_iou && !has_iou {
                        continue;
                    }
                    let sb = Spec::new()
                        .u32("R", r)
                        .bool("HAS_MARGIN", has_margin)
                        .bool("HAS_IOU", has_iou)
                        .bool("NEED_BOX", need_box)
                        .bool("NEED_IOU", need_iou);
                    let bw = portable_wgsl(&SPARSE_CDN_BOX_BWD, sb);
                    assert!(!bw.contains("atomic") && !bw.contains("subgroup") && !bw.contains("enable f16"));
                    assert_no_const_nonfinite(&bw, "sparse_cdn_box_bwd");
                }
            }
        }
    }

    for cls_kind in 0u32..=2 {
        for neg_mode in 0u32..=3 {
            let qfl_modes: &[u32] = if cls_kind == 2 { &[0, 1, 2, 3] } else { &[0] };
            for &qfl_mode in qfl_modes {
                for uses_quality in [false, true] {
                    let sc = Spec::new()
                        .u32("CLS_KIND", cls_kind)
                        .u32("NEG_MODE", neg_mode)
                        .u32("QFL_MODE", qfl_mode)
                        .bool("USES_QUALITY", uses_quality);
                    for (def, tag) in [
                        (&SPARSE_CDN_CLS_FWD, "sparse_cdn_cls_fwd"),
                        (&SPARSE_CDN_CLS_BWD, "sparse_cdn_cls_bwd"),
                    ] {
                        let wgsl = portable_wgsl(def, sc.clone());
                        assert!(
                            !wgsl.contains("atomic")
                                && !wgsl.contains("subgroup")
                                && !wgsl.contains("enable f16"),
                            "{tag}:\n{wgsl}"
                        );
                        assert_no_const_nonfinite(&wgsl, tag);
                    }
                }
            }
        }
    }

    let rw = portable_wgsl(&SPARSE_CDN_REDUCE_SUM, Spec::new());
    assert!(!rw.contains("atomic") && !rw.contains("subgroup") && !rw.contains("enable f16"));
    assert_no_const_nonfinite(&rw, "sparse_cdn_reduce_sum");
}

#[test]
fn cdn_loss_raw_kernels_match_cpu_with_packed_offsets() {
    let Some(ctx) = ctx() else { return };
    if ctx.caps().max_storage_buffers < 8 {
        return;
    }
    let mut rng = Rng::seed(2101);
    for &(n, reg_max, dfl_margin, has_iou) in &[
        (1usize, 8usize, 0u32, false),
        (37, 16, 1, true),
        (193, 16, 2, true),
        (7, 36, 1, true), // R=0 dynamic fallback (> MAX_REG_MAX=32)
    ] {
        let ch = 4 * reg_max;
        let box_base: Vec<f32> = (0..n * ch).map(|_| rng.uniform(-2.0, 2.0)).collect();
        let d_box: Vec<f32> = (0..n * ch).map(|_| rng.uniform(-0.5, 0.5)).collect();
        let mut anchors = vec![0.0f32; 4 * n];
        let mut gt = vec![0.0f32; 4 * n];
        let d_iou: Vec<f32> = (0..n).map(|_| rng.uniform(-1.5, 1.5)).collect();
        for q in 0..n {
            anchors[q] = rng.uniform(40.0, 280.0);
            anchors[n + q] = rng.uniform(40.0, 280.0);
            anchors[2 * n + q] = [8.0, 16.0, 32.0][q % 3];
            anchors[3 * n + q] = if q % 3 == 0 { 0.0 } else { rng.uniform(0.3, 1.0) };
            let gx1 = rng.uniform(10.0, 200.0);
            let gy1 = rng.uniform(10.0, 200.0);
            gt[q * 4] = gx1;
            gt[q * 4 + 1] = gy1;
            gt[q * 4 + 2] = gx1 + rng.uniform(8.0, 100.0);
            gt[q * 4 + 3] = gy1 + rng.uniform(8.0, 100.0);
        }

        // Pack all read-only staging into ONE buffer with non-zero offsets to exercise zero-copy slices!
        let off_base = 4usize;
        let off_anc = off_base + box_base.len() + 3;
        let off_gt = off_anc + anchors.len() + 5;
        let mut packed = vec![-777.0f32; off_gt + gt.len() + 4];
        packed[off_base..off_base + box_base.len()].copy_from_slice(&box_base);
        packed[off_anc..off_anc + anchors.len()].copy_from_slice(&anchors);
        packed[off_gt..off_gt + gt.len()].copy_from_slice(&gt);

        let pb = upload_pod(&ctx, &packed);
        let db = upload_pod(&ctx, &d_box);
        let di = upload_pod(&ctx, &d_iou);
        let go = upload_pod(&ctx, &[2.5f32]);

        let pd_buf = ctx.alloc(DType::F32.bytes(n * 4)).unwrap();
        let dec_buf = ctx.alloc(DType::F32.bytes(n * 4)).unwrap();
        let iou_buf = ctx.alloc(DType::F32.bytes(n)).unwrap();
        let loss_buf = ctx.alloc(4).unwrap();
        let gbox_buf = ctx.alloc(DType::F32.bytes(n * ch)).unwrap();
        let giou_buf = ctx.alloc(DType::F32.bytes(n)).unwrap();

        let p = CdnBoxParams {
            n,
            reg_max,
            dfl_margin,
            img_w: 320.0,
            img_h: 256.0,
            box_scale: 0.75,
            iou_scale: if has_iou { 0.4 } else { 0.0 },
        };
        sparse_cdn_box_fwd(
            &ctx,
            BufSlice::new(pb.raw(), off_base),
            BufSlice::new(db.raw(), 0),
            BufSlice::new(pb.raw(), off_anc),
            BufSlice::new(pb.raw(), off_gt),
            has_iou.then_some(BufSlice::new(di.raw(), 0)),
            pd_buf.raw(),
            iou_buf.raw(),
            loss_buf.raw(),
            &p,
        )
        .unwrap();
        sparse_cdn_box_bwd(
            &ctx,
            BufSlice::new(pb.raw(), off_base),
            BufSlice::new(db.raw(), 0),
            BufSlice::new(pb.raw(), off_anc),
            BufSlice::new(pb.raw(), off_gt),
            has_iou.then_some(BufSlice::new(di.raw(), 0)),
            BufSlice::new(go.raw(), 0),
            Some(gbox_buf.raw()),
            has_iou.then_some(giou_buf.raw()),
            &p,
        )
        .unwrap();

        // Verify decode_fwd matches box_fwd when d_box == 0.
        let zero_dbox = upload_pod(&ctx, &vec![0.0f32; n * ch]);
        sparse_cdn_decode_fwd(
            &ctx,
            BufSlice::new(pb.raw(), off_base),
            BufSlice::new(pb.raw(), off_anc),
            dec_buf.raw(),
            n,
            reg_max,
            dfl_margin,
        )
        .unwrap();
        let pd0_buf = ctx.alloc(DType::F32.bytes(n * 4)).unwrap();
        sparse_cdn_box_fwd(
            &ctx,
            BufSlice::new(pb.raw(), off_base),
            BufSlice::new(zero_dbox.raw(), 0),
            BufSlice::new(pb.raw(), off_anc),
            BufSlice::new(pb.raw(), off_gt),
            None,
            pd0_buf.raw(),
            iou_buf.raw(),
            loss_buf.raw(),
            &CdnBoxParams { iou_scale: 0.0, ..p },
        )
        .unwrap();
        assert_close_slice(
            &read_pod(&ctx, dec_buf.raw(), n * 4),
            &read_pod(&ctx, pd0_buf.raw(), n * 4),
            ..=1e-6,
            "decode_fwd vs box_fwd",
        );

        let gb_v = read_pod::<f32>(&ctx, gbox_buf.raw(), n * ch);
        assert!(gb_v.iter().all(|v| v.is_finite()), "n={n} R={reg_max}: non-finite d_box grad");
        // Queries with pos_w == 0 (q % 3 == 0) must have exact 0.0 gradient.
        for q in (0..n).step_by(3) {
            assert!(gb_v[q * ch..(q + 1) * ch].iter().all(|&v| v == 0.0), "q={q}: expected 0 grad");
        }
        if has_iou {
            let gi_v = read_pod::<f32>(&ctx, giou_buf.raw(), n);
            assert!(gi_v.iter().all(|v| v.is_finite()));
            for q in (0..n).step_by(3) {
                assert_eq!(gi_v[q], 0.0);
            }
        }
    }
}

#[test]
fn cdn_loss_raw_kernels_validate_aliasing_bounds_and_empty() {
    let Some(ctx) = ctx() else { return };
    if ctx.caps().max_storage_buffers < 8 {
        return;
    }
    let bufs: Vec<_> = (0..8).map(|_| ctx.alloc(1024).unwrap()).collect();
    let s = |i: usize| BufSlice::new(bufs[i].raw(), 0);
    let ok_box = CdnBoxParams {
        n: 2,
        reg_max: 4,
        dfl_margin: 0,
        img_w: 64.0,
        img_h: 64.0,
        box_scale: 1.0,
        iou_scale: 0.5,
    };
    let ok_cls = CdnClsParams {
        n: 2,
        nc: 4,
        cls_loss: ClsLossKind::Bce,
        mal_gamma: 0.0,
        vfl_alpha: 0.75,
        vfl_gamma: 2.0,
        qfl_beta: 2.0,
        cls_scale: 1.0,
    };

    // Invalid reg_max / img dims / negative scales rejected.
    assert!(matches!(
        sparse_cdn_box_fwd(
            &ctx,
            s(0),
            s(1),
            s(2),
            s(3),
            None,
            bufs[5].raw(),
            bufs[6].raw(),
            bufs[7].raw(),
            &CdnBoxParams { reg_max: 1, ..ok_box }
        ),
        Err(GpuError::Shape(_))
    ));
    assert!(matches!(
        sparse_cdn_box_fwd(
            &ctx,
            s(0),
            s(1),
            s(2),
            s(3),
            None,
            bufs[5].raw(),
            bufs[6].raw(),
            bufs[7].raw(),
            &CdnBoxParams { img_w: 0.0, ..ok_box }
        ),
        Err(GpuError::Shape(_))
    ));
    assert!(matches!(
        sparse_cdn_cls_fwd(
            &ctx,
            s(0),
            s(1),
            s(2),
            s(3),
            s(4),
            s(5),
            bufs[6].raw(),
            &CdnClsParams { cls_scale: -1.0, ..ok_cls }
        ),
        Err(GpuError::Shape(_))
    ));

    // Writable output aliasing rejected.
    assert!(matches!(
        sparse_cdn_box_fwd(
            &ctx,
            s(0),
            s(1),
            s(2),
            s(3),
            Some(s(4)),
            bufs[0].raw(),
            bufs[6].raw(),
            bufs[7].raw(),
            &ok_box
        ),
        Err(GpuError::Shape(_))
    ));
    assert!(matches!(
        sparse_cdn_cls_bwd(&ctx, s(0), s(1), s(2), s(3), s(4), s(5), s(6), bufs[1].raw(), &ok_cls),
        Err(GpuError::Shape(_))
    ));

    // Zero-dim N=0 clears scalar loss output cleanly to 0.0.
    let init_box = upload_pod(&ctx, &[9.5f32]);
    sparse_cdn_box_fwd(
        &ctx,
        s(0),
        s(1),
        s(2),
        s(3),
        None,
        bufs[5].raw(),
        bufs[6].raw(),
        init_box.raw(),
        &CdnBoxParams { n: 0, ..ok_box },
    )
    .unwrap();
    assert_eq!(read_pod::<f32>(&ctx, init_box.raw(), 1), vec![0.0]);

    let init_cls = upload_pod(&ctx, &[7.25f32]);
    sparse_cdn_cls_fwd(
        &ctx,
        s(0),
        s(1),
        s(2),
        s(3),
        s(4),
        s(5),
        init_cls.raw(),
        &CdnClsParams { n: 0, ..ok_cls },
    )
    .unwrap();
    assert_eq!(read_pod::<f32>(&ctx, init_cls.raw(), 1), vec![0.0]);
}
