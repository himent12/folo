//! GPU integration tests for fused IoU score fusion in `detect.wgsl` (`Tensor::detect_candidates_with_iou`)
//! and `folo_gpu::detect_decode_sites_with_iou`: parity vs CPU across alphas/nc/dtypes/`!shader_f16`,
//! ties/NaN/Inf/zero/saturated anchors, `ForwardPlans` dispatch checks, and backend validation.

use folo_core::backend::{Backend, DETECT_RECORD_WORDS};
use folo_core::rng::Rng;
use folo_core::{DType, DetectDecode, Device, Error as CoreError, Tensor};
use folo_gpu::{GpuBackend, detect_decode_sites_with_iou};

use super::{
    TEST_LOCK, assert_ops, check_replay_eq, cpu_dfl_side, dev_unif, expected_detect_winners, f32s,
    float_dtypes, full_on, gather_site_levels, gpu_vec, make_anchors, private_dev_with_buffers,
    private_no_f16_dev, rand_u, rounded, site_parts, to_dev, zeros_on,
};

type DetectRec = (u32, u32, f32, [f32; 4]);
type IouInputs<'a> = (&'a [f32], &'a [f32], Option<&'a [f32]>, &'a [f32]);

fn cpu_iou_ref(
    (bx, cl, io, anc): IouInputs<'_>,
    (b, a, nc, rm): (usize, usize, usize, usize),
    (conf, alpha): (f32, f32),
) -> Vec<Vec<DetectRec>> {
    (0..b)
        .map(|img| {
            expected_detect_winners(cl, io, (img, a, nc), (conf, alpha))
                .into_iter()
                .map(|(an, bc, bs)| {
                    let au = an as usize;
                    let d: [f32; 4] = std::array::from_fn(|s| {
                        let base = (img * 4 + s) * rm * a + au;
                        cpu_dfl_side(&(0..rm).map(|k| bx[base + k * a]).collect::<Vec<_>>()).0
                    });
                    let (ax, ay, st) = (anc[au], anc[a + au], anc[2 * a + au]);
                    (an, bc, bs, [(ax - d[0]) * st, (ay - d[1]) * st, (ax + d[2]) * st, (ay + d[3]) * st])
                })
                .collect()
        })
        .collect()
}

fn unpack_raw(words: &[u32], b: usize, slots: usize, hdr: usize) -> Vec<Vec<[u32; 7]>> {
    let stride = hdr + DETECT_RECORD_WORDS * slots;
    (0..b)
        .map(|img| {
            let row = &words[img * stride..(img + 1) * stride];
            assert!(hdr != 2 || row[1] == 0);
            let n = row[0] as usize;
            assert!(n <= slots);
            let mut v: Vec<[u32; 7]> = row[hdr..hdr + DETECT_RECORD_WORDS * n].as_chunks::<7>().0.to_vec();
            v.sort_unstable();
            v
        })
        .collect()
}

fn unpack_recs(words: &[u32], b: usize, a: usize) -> Vec<Vec<DetectRec>> {
    unpack_raw(words, b, a, 1)
        .into_iter()
        .map(|mut rows| {
            rows.sort_by_key(|r| r[0]);
            rows.into_iter()
                .map(|r| {
                    (r[0], r[1], f32::from_bits(r[2]), std::array::from_fn(|k| f32::from_bits(r[3 + k])))
                })
                .collect()
        })
        .collect()
}

fn det_words(
    bx: &Tensor,
    cl: &Tensor,
    io: Option<&Tensor>,
    anc: &Tensor,
    p: &DetectDecode,
    alpha: f32,
) -> Vec<u32> {
    Tensor::detect_candidates_with_iou(bx, cl, io, anc, p, alpha).unwrap().unwrap().to_vec::<u32>().unwrap()
}

#[track_caller]
fn assert_recs(got: &[Vec<DetectRec>], want: &[Vec<DetectRec>], lbl: &str) {
    assert_eq!(got.len(), want.len(), "{lbl}");
    for (gr, wr) in got.iter().zip(want) {
        assert_eq!(gr.len(), wr.len(), "{lbl}");
        for (g, w) in gr.iter().zip(wr) {
            assert_eq!((g.0, g.1), (w.0, w.1), "{lbl}");
            assert!((g.2 - w.2).abs() <= 2e-5, "{lbl}");
            for k in 0..4 {
                let (gb, wb) = (g.3[k], w.3[k]);
                assert!((gb.is_nan() && wb.is_nan()) || (gb - wb).abs() <= 1e-3 * (1.0 + wb.abs()), "{lbl}");
            }
        }
    }
}

#[test]
fn detect_iou_parity_edges_plans_and_validation() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev_with_buffers(5) else { return };
    let (anc_c, anc_v, a) = make_anchors(&[(8, 8, 8.0), (4, 4, 16.0), (2, 2, 32.0)]);
    let anc_g = anc_c.to_device(dev).unwrap();

    // 1. Parity across alphas / nc / dtypes / !shader_f16.
    for &dt in float_dtypes(ctx.caps().shader_f16) {
        for &nc in &[1usize, 4, 80] {
            let mut rng = Rng::seed(1000 + nc as u64 + u64::from(dt == DType::F16) * 99);
            let (bx, cl, io) = (
                rand_u([2, 64, a], -3.0, 3.0, &mut rng),
                rand_u([2, nc, a], -4.5, 2.5, &mut rng),
                rand_u([2, 1, a], -3.0, 3.0, &mut rng),
            );
            let [bv, cv, iv] = [&bx, &cl, &io].map(|t| f32s(&rounded(t, dt)));
            let [bg, cg, ig] = [&bx, &cl, &io].map(|t| to_dev(t, dev, dt));
            let p = DetectDecode { reg_max: 16, num_classes: nc, conf: 0.35 };
            for &alpha in &[0.0f32, 0.5, 0.7, 1.0] {
                let got = unpack_recs(&det_words(&bg, &cg, Some(&ig), &anc_g, &p, alpha), 2, a);
                assert_recs(
                    &got,
                    &cpu_iou_ref((&bv, &cv, Some(&iv), &anc_v), (2, a, nc, 16), (0.35, alpha)),
                    "iou parity",
                );
            }
        }
    }
    if let Some((dnf, cnf)) = private_no_f16_dev()
        && cnf.caps().max_storage_buffers >= 5
    {
        let mut rng = Rng::seed(2025);
        let (bx, cl, io) = (
            rand_u([1, 64, a], -2.0, 2.0, &mut rng),
            rand_u([1, 4, a], -3.0, 2.0, &mut rng),
            rand_u([1, 1, a], -2.0, 2.0, &mut rng),
        );
        let [bg, cg, ig, ag] = [&bx, &cl, &io, &anc_c].map(|t| t.to_device(dnf).unwrap());
        let w = det_words(
            &bg,
            &cg,
            Some(&ig),
            &ag,
            &DetectDecode { reg_max: 16, num_classes: 4, conf: 0.3 },
            0.5,
        );
        assert_recs(
            &unpack_recs(&w, 1, a),
            &cpu_iou_ref((&f32s(&bx), &f32s(&cl), Some(&f32s(&io)), &anc_v), (1, a, 4, 16), (0.3, 0.5)),
            "!f16",
        );
    }

    // 2. Ties / NaN / Inf / zero / saturated anchors.
    let (inf, ninf, nan) = (f32::INFINITY, f32::NEG_INFINITY, f32::NAN);
    let rows: [[f32; 4]; 11] = [
        [0.0, 2.0f32.powi(-22), -5.0, -5.0],
        [20.0, 25.0, -5.0, -5.0],
        [nan, 5.0, 1.0, 0.0],
        [-5.0, nan, 0.0, 2.0f32.powi(-22)],
        [3.0, 4.0, -1.0, -1.0],
        [-1.0, 2.0, 2.0, -1.0],
        [2.0, 5.0, -1.0, -1.0],
        [inf, inf, -5.0, -5.0],
        [ninf, -100.0, -90.0, -100.0],
        [-2.0, -2.0, -2.0, 3.0],
        [0.0, 2.0f32.powi(-25), -5.0, -5.0],
    ];
    let (iv, ea) = ([0.0f32, 2.0, 2.0, 0.0, nan, inf, ninf, 0.0, 0.0, 1.5, 0.0], 11usize);
    let mut cd = vec![0.0f32; 4 * ea];
    for (an, r) in rows.iter().enumerate() {
        r.iter().enumerate().for_each(|(c, &v)| cd[c * ea + an] = v);
    }
    let bd = vec![0.0f32; 16 * ea];
    let (eac, eav, _) = make_anchors(&[(1, ea, 8.0)]);
    let (eag, bg, cg, ig) = (
        eac.to_device(dev).unwrap(),
        gpu_vec(bd.clone(), [1, 16, ea], dev, DType::F32),
        gpu_vec(cd.clone(), [1, 4, ea], dev, DType::F32),
        gpu_vec(iv.to_vec(), [1, 1, ea], dev, DType::F32),
    );
    for &conf in &[0.25f32, -0.1] {
        for &alpha in &[0.0f32, 0.5, 0.7, 1.0] {
            let got = unpack_recs(
                &det_words(
                    &bg,
                    &cg,
                    Some(&ig),
                    &eag,
                    &DetectDecode { reg_max: 4, num_classes: 4, conf },
                    alpha,
                ),
                1,
                ea,
            );
            let want = cpu_iou_ref((&bd, &cd, Some(&iv), &eav), (1, ea, 4, 4), (conf, alpha));
            if (alpha - 0.7).abs() < 1e-6 {
                assert_eq!(got[0].len(), want[0].len());
                for (g, w) in got[0].iter().zip(&want[0]) {
                    assert!(g.0 == w.0 && (g.2 - w.2).abs() <= 1e-6 && (g.0 == 0 || g.0 == 3 || g.1 == w.1));
                }
            } else {
                assert_recs(&got, &want, "edge");
            }
            if conf == 0.25 && alpha == 0.5 {
                let (r0, r3) =
                    (got[0].iter().find(|r| r.0 == 0).unwrap(), got[0].iter().find(|r| r.0 == 3).unwrap());
                assert_eq!((r0.1, r0.2, r3.1), (0, 0.5, 2));
                assert!(got[0].iter().all(|r| !matches!(r.0, 2 | 4 | 6)));
            }
            assert!(!(conf == 0.25 && alpha == 1.0) || got[0].iter().find(|r| r.0 == 2).unwrap().1 == 0);
            assert!(conf != 0.25 || got[0].iter().find(|r| r.0 == 10).unwrap().1 == 0);
        }
    }
    for &dt in float_dtypes(ctx.caps().shader_f16) {
        let (bs, cs, is) = (
            zeros_on([2, 16, ea], dt, dev),
            full_on([2, 4, ea], 3.0, dt, dev),
            full_on([2, 1, ea], 3.0, dt, dev),
        );
        let dec = |c| {
            unpack_recs(
                &det_words(
                    &bs,
                    &cs,
                    Some(&is),
                    &eag,
                    &DetectDecode { reg_max: 4, num_classes: 4, conf: c },
                    0.5,
                ),
                2,
                ea,
            )
        };
        let (gz, ga) = (dec(0.9999), dec(0.01));
        assert!(gz[0].is_empty() && gz[1].is_empty() && (ga[0].len(), ga[1].len()) == (ea, ea));
    }

    // 3. ForwardPlans replay + backend validation & broadcast overflow.
    let (dt, mut rng) = (if ctx.caps().shader_f16 { DType::F16 } else { DType::F32 }, Rng::seed(31415));
    let (bx, cl, io) = (
        dev_unif([1, 64, a], -2.0, 2.0, dev, dt, &mut rng),
        dev_unif([1, 16, a], -3.0, 2.0, dev, dt, &mut rng),
        dev_unif([1, 1, a], -2.0, 2.0, dev, dt, &mut rng),
    );
    let p = DetectDecode { reg_max: 16, num_classes: 16, conf: 0.35 };
    let unp = |t: &Tensor| unpack_recs(&t.to_vec::<u32>().unwrap(), 1, a);
    let traced = assert_ops(&ctx, &["clear", "detect"], "det_iou", || {
        Tensor::detect_candidates_with_iou(&bx, &cl, Some(&io), &anc_g, &p, 0.5).unwrap().unwrap()
    });
    let eager = unp(&traced);
    check_replay_eq(
        &ctx,
        1,
        &eager,
        |ts| unp(&ts[0]),
        |plans| {
            plans.run_many(&[1u64], &[&bx, &cl, &io], &|f| f(&anc_g), |i| {
                Ok(vec![
                    Tensor::detect_candidates_with_iou(i[0], i[1], Some(i[2]), &anc_g, &p, 0.5)?.unwrap(),
                ])
            })
        },
    );

    let (be, pv, z) = (
        GpuBackend::new(ctx.clone(), dev),
        DetectDecode { reg_max: 4, num_classes: 4, conf: 0.25 },
        |s: &[usize], d| zeros_on(s, d, dev),
    );
    let (vb, vc, vi, va) = (
        z(&[1, 16, 6], DType::F32),
        z(&[1, 4, 6], DType::F32),
        z(&[1, 1, 6], DType::F32),
        z(&[3, 6], DType::F32),
    );
    let call = |bt: &Tensor, ct: &Tensor, it: Option<&Tensor>, at: &Tensor, dec: &DetectDecode, al: f32| {
        bt.with_view(|bv| {
            ct.with_view(|cv| {
                at.with_view(|av| match it {
                    Some(t) => t.with_view(|iv| be.detect_candidates_with_iou(bv, cv, Some(iv), av, dec, al)),
                    None => be.detect_candidates_with_iou(bv, cv, None, av, dec, al),
                })
            })
        })
    };
    for bad in [-0.1f32, 1.1, f32::NAN, f32::INFINITY] {
        assert!(matches!(call(&vb, &vc, Some(&vi), &va, &pv, bad), Err(CoreError::InvalidArgument { .. })));
    }
    assert!(matches!(
        call(&z(&[1, 16, 6], DType::U32), &vc, None, &va, &pv, 0.0),
        Err(CoreError::UnsupportedDType { .. })
    ));
    assert!(matches!(
        call(&vb, &z(&[1, 4, 6], DType::F16), None, &va, &pv, 0.0),
        Err(CoreError::DTypeMismatch { .. })
    ));
    assert!(matches!(
        call(&vb, &vc, Some(&zeros_on([1, 1, 6], DType::F32, Device::Cpu)), &va, &pv, 0.0),
        Err(CoreError::DeviceMismatch { .. })
    ));
    assert!(matches!(
        call(&vb, &vc, None, &va, &DetectDecode { reg_max: 0, num_classes: 4, conf: 0.25 }, 0.0),
        Err(CoreError::InvalidArgument { .. })
    ));
    assert!(matches!(
        call(&z(&[1, 17, 6], DType::F32), &vc, None, &va, &pv, 0.0),
        Err(CoreError::InvalidShape { .. })
    ));
    assert!(matches!(
        call(&vb, &z(&[1, 5, 6], DType::F32), None, &va, &pv, 0.0),
        Err(CoreError::ShapeMismatch { .. })
    ));
    let (pt, a1) = (DetectDecode { reg_max: 1, num_classes: 1, conf: 0.25 }, z(&[3, 1], DType::F32));
    let bcast = |n| {
        (
            z(&[1, 4, 1], DType::F32).broadcast_to([n, 4, 1]).unwrap(),
            z(&[1, 1, 1], DType::F32).broadcast_to([n, 1, 1]).unwrap(),
        )
    };
    let (bo, co) = bcast(usize::MAX / 5);
    assert!(matches!(call(&bo, &co, None, &a1, &pt, 0.0), Err(CoreError::InvalidShape { .. })));
    let (bb, cb) = bcast((u32::MAX as usize) / 2);
    assert!(matches!(call(&bb, &cb, None, &a1, &pt, 0.0), Err(CoreError::Backend { .. })));
}

#[test]
fn detect_decode_sites_with_iou_parity_plans_validation_and_views() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev_with_buffers(6) else { return };
    let levels = [(8usize, 8usize, 8.0f32), (4, 4, 16.0), (2, 2, 32.0)];
    let (anc_c, _, a) = make_anchors(&levels);
    let (anc_g, b, nc, rm, conf, alpha) =
        (anc_c.to_device(dev).unwrap(), 2usize, 6usize, 16usize, 0.30f32, 0.5f32);
    let pre = ((f64::from(conf)).powf(1.0 / (1.0 - f64::from(alpha))) as f32 * (1.0 - 1e-5)).max(0.0);

    for &dt in float_dtypes(ctx.caps().shader_f16) {
        let mut rng = Rng::seed(777 + u64::from(dt == DType::F16) * 19);
        let (mut clv, mut blv, mut ilv) = (Vec::new(), Vec::new(), Vec::new());
        for &(h, w, _) in &levels {
            clv.push(dev_unif([b, nc, h, w], -4.5, 2.0, dev, dt, &mut rng));
            blv.push(dev_unif([b, 4 * rm, h * w], -3.0, 3.0, dev, dt, &mut rng));
            ilv.push(dev_unif([b, 1, h * w], -3.0, 2.5, dev, dt, &mut rng));
        }
        let c3d: Vec<_> =
            clv.iter().zip(&levels).map(|(c, &(h, w, _))| c.reshape([b, nc, h * w]).unwrap()).collect();
        let cat2 = |v: &[Tensor]| Tensor::cat(&v.iter().collect::<Vec<_>>(), 2).unwrap();
        let dw = det_words(
            &cat2(&blv),
            &cat2(&c3d),
            Some(&cat2(&ilv)),
            &anc_g,
            &DetectDecode { reg_max: rm, num_classes: nc, conf },
            alpha,
        );
        let want = unpack_raw(&dw, b, a, 1);

        let (po, isites) = gather_site_levels((&clv, &blv, Some(&ilv)), &levels, (b, rm, pre, dev, dt));
        let (pr, ir, c4r, c3r): (_, Vec<_>, Vec<_>, Vec<_>) =
            (site_parts(&po), isites.iter().collect(), clv.iter().collect(), c3d.iter().collect());
        let o4 = assert_ops(
            &ctx,
            &["clear", "sites_decode_iou", "sites_decode_iou", "sites_decode_iou"],
            "sites_iou",
            || detect_decode_sites_with_iou(&pr, &ir, &c4r, rm, conf, alpha).unwrap().unwrap(),
        );
        assert_eq!(unpack_raw(&o4.to_vec::<u32>().unwrap(), b, a, 2), want);
        let o3 = detect_decode_sites_with_iou(&pr, &ir, &c3r, rm, conf, alpha).unwrap().unwrap();
        assert_eq!(unpack_raw(&o3.to_vec::<u32>().unwrap(), b, a, 2), want);
        if dt == DType::F32 {
            let ext = |f: &mut dyn FnMut(&Tensor)| {
                for (r, s, c, ..) in &po {
                    [r, s, c].into_iter().for_each(&mut *f);
                }
                isites.iter().for_each(f);
            };
            check_replay_eq(
                &ctx,
                3,
                &want,
                |ts| unpack_raw(&ts[0].to_vec::<u32>().unwrap(), b, a, 2),
                |plans| {
                    plans.run_many(&[9u64], &c4r, &ext, |i| {
                        Ok(vec![detect_decode_sites_with_iou(&pr, &ir, i, rm, conf, alpha)?.unwrap()])
                    })
                },
            );
        }
        assert!(detect_decode_sites_with_iou(&pr, &ir, &c4r, rm, conf, 1.0).unwrap().is_none());
    }

    let (rc, sc, rcc, ic, cc) = (
        Tensor::zeros([1, 16, 4]),
        zeros_on([1, 5], DType::U32, Device::Cpu),
        zeros_on([1, 8], DType::U32, Device::Cpu),
        Tensor::zeros([1, 1, 4]),
        Tensor::zeros([1, 3, 2, 2]),
    );
    let pc = [(&rc, &sc, &rcc, 2, 8.0, 0)];
    assert!(detect_decode_sites_with_iou(&pc, &[&ic], &[&cc], 4, 0.25, 0.5).unwrap().is_none());
    assert!(matches!(
        detect_decode_sites_with_iou(&pc, &[&ic], &[&cc], 4, 0.25, f32::NAN),
        Err(CoreError::InvalidArgument { .. })
    ));
    assert!(matches!(
        detect_decode_sites_with_iou(&[], &[], &[], 4, 0.25, 0.5),
        Err(CoreError::InvalidArgument { .. })
    ));

    let (rz, sz, rcz, iz, cz) = (
        zeros_on([0, 16, 4], DType::F32, dev),
        zeros_on([0, 5], DType::U32, dev),
        zeros_on([0, 8], DType::U32, dev),
        zeros_on([0, 1, 4], DType::F32, dev),
        zeros_on([0, 3, 2, 2], DType::F32, dev),
    );
    assert_eq!(
        detect_decode_sites_with_iou(&[(&rz, &sz, &rcz, 2, 8.0, 0)], &[&iz], &[&cz], 4, 0.25, 0.5)
            .unwrap()
            .unwrap()
            .dims(),
        &[0, 30]
    );

    let gu = |v: &[u32]| Tensor::from_slice(v, [1, v.len()]).unwrap().to_device(dev).unwrap();
    let half = 0.5f32.to_bits();
    let (sites, recs) = (gu(&[3, 2, 0, u32::MAX]), gu(&[1, half, u32::MAX, half, 1, half]));
    let (raw, iou, cls) = (
        zeros_on([1, 16, 4], DType::F32, dev).narrow(2, 1, 3).unwrap(),
        zeros_on([1, 1, 4], DType::F32, dev).narrow(2, 1, 3).unwrap(),
        zeros_on([1, 2, 4], DType::F32, dev).narrow(2, 1, 3).unwrap(),
    );
    let dec = |st| {
        detect_decode_sites_with_iou(&[(&raw, &sites, &recs, 3, 8.0, st)], &[&iou], &[&cls], 4, 0.25, 0.5)
    };
    assert_eq!(&dec(8).unwrap().unwrap().to_vec::<u32>().unwrap()[..5], &[1, 0, 10, 0, half]);
    assert!(dec(u32::MAX as usize).is_err());
}
