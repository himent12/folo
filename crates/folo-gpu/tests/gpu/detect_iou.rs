//! GPU integration tests for fused IoU score fusion in `detect.wgsl` (`Tensor::detect_candidates_with_iou`)
//! and `folo_gpu::detect_decode_sites_with_iou`: parity vs CPU across alphas/nc/dtypes/`!shader_f16`,
//! ties/NaN/Inf/zero/saturated anchors, `ForwardPlans` dispatch checks, and backend validation.

use folo_core::backend::{Backend, DETECT_RECORD_WORDS};
use folo_core::rng::Rng;
use folo_core::{DType, DetectDecode, Device, Error as CoreError, Tensor, with_no_grad};
use folo_gpu::{ForwardPlans, GpuBackend, GpuContext, detect_decode_sites_with_iou};

use super::{
    TEST_LOCK, assert_ops, cpu_dfl_side, dev_unif, expected_detect_winners, f32s, float_dtypes, full_on,
    gather_site_levels, gpu_vec, make_anchors, private_dev_with_buffers, private_no_f16_dev, rounded,
    site_parts, to_dev, zeros_on,
};

type DetectRec = (u32, u32, f32, [f32; 4]);

type IouRaw<'a> = (&'a [f32], &'a [f32], Option<&'a [f32]>, &'a [f32]);

fn cpu_detect_iou_ref(
    (box_raw, cls_raw, iou_raw, anchors): IouRaw<'_>,
    (b, a, nc, rm): (usize, usize, usize, usize),
    (conf, alpha): (f32, f32),
) -> Vec<Vec<DetectRec>> {
    (0..b)
        .map(|img| {
            expected_detect_winners(cls_raw, iou_raw, (img, a, nc), (conf, alpha))
                .into_iter()
                .map(|(an, bc, bs)| {
                    let au = an as usize;
                    let d: [f32; 4] = std::array::from_fn(|side| {
                        let base = (img * 4 + side) * rm * a + au;
                        cpu_dfl_side(&(0..rm).map(|k| box_raw[base + k * a]).collect::<Vec<_>>()).0
                    });
                    let (ax, ay, st) = (anchors[au], anchors[a + au], anchors[2 * a + au]);
                    (an, bc, bs, [(ax - d[0]) * st, (ay - d[1]) * st, (ax + d[2]) * st, (ay + d[3]) * st])
                })
                .collect()
        })
        .collect()
}

fn unpack_records_raw(words: &[u32], b: usize, slots: usize, header: usize) -> Vec<Vec<[u32; 7]>> {
    let stride = header + DETECT_RECORD_WORDS * slots;
    (0..b)
        .map(|img| {
            let row = &words[img * stride..(img + 1) * stride];
            if header == 2 {
                assert_eq!(row[1], 0, "unexpected site overflow bit");
            }
            let n = row[0] as usize;
            assert!(n <= slots, "count {n} > {slots}");
            let mut v: Vec<[u32; 7]> =
                row[header..header + DETECT_RECORD_WORDS * n].as_chunks::<7>().0.to_vec();
            v.sort_unstable();
            v
        })
        .collect()
}

fn unpack_gpu_records(words: &[u32], b: usize, a: usize) -> Vec<Vec<DetectRec>> {
    unpack_records_raw(words, b, a, 1)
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

fn det_iou_words(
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
fn check_detect_replay<T: PartialEq + std::fmt::Debug>(
    ctx: &GpuContext,
    dispatches: u64,
    want: &T,
    unpack: impl Fn(&Tensor) -> T,
    run: impl Fn(&ForwardPlans) -> Tensor,
) {
    let plans = ForwardPlans::with_enabled(true);
    let exec = || with_no_grad(|| run(&plans));
    let (_w, rec) = (exec(), exec());
    assert!(plans.refusal().is_none() && &unpack(&rec) == want);
    ctx.sync().unwrap();
    let (rep0, d0) = (plans.replays(), ctx.work_stats().dispatches);
    let rep = exec();
    ctx.sync().unwrap();
    assert_eq!((plans.replays(), ctx.work_stats().dispatches - d0), (rep0 + 1, dispatches));
    assert_eq!(&unpack(&rep), want);
}

#[track_caller]
fn assert_detect_records_match(got: &[Vec<DetectRec>], want: &[Vec<DetectRec>], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: batch");
    for (img, (gr, wr)) in got.iter().zip(want).enumerate() {
        assert_eq!(gr.len(), wr.len(), "{label} img {img}: count {} vs {}", gr.len(), wr.len());
        for (g, w) in gr.iter().zip(wr) {
            assert_eq!((g.0, g.1), (w.0, w.1), "{label} img {img} anchor {}: class", w.0);
            assert!((g.2 - w.2).abs() <= 2e-5, "{label} img {img} anchor {}: score {} vs {}", w.0, g.2, w.2);
            for k in 0..4 {
                let (gb, wb) = (g.3[k], w.3[k]);
                assert!(
                    (gb.is_nan() && wb.is_nan()) || (gb - wb).abs() <= 1e-3 * (1.0 + wb.abs()),
                    "{label} box[{k}]: {gb} vs {wb}"
                );
            }
        }
    }
}

#[test]
fn detect_iou_parity_alphas_nc_and_dtypes() {
    let _guard = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev_with_buffers(5) else { return };
    let (anc_cpu, anc_vec, a) = make_anchors(&[(8, 8, 8.0), (4, 4, 16.0), (2, 2, 32.0)]);
    let anc_gpu = anc_cpu.to_device(dev).unwrap();
    for &dt in float_dtypes(ctx.caps().shader_f16) {
        for &nc in &[1usize, 4, 80] {
            let (b, rm, conf) = (2usize, 16usize, 0.35f32);
            let mut rng = Rng::seed(1000 + nc as u64 + u64::from(dt == DType::F16) * 99);
            let bx = Tensor::rand_uniform([b, 4 * rm, a], -3.0, 3.0, &mut rng);
            let cl = Tensor::rand_uniform([b, nc, a], -4.5, 2.5, &mut rng);
            let io = Tensor::rand_uniform([b, 1, a], -3.0, 3.0, &mut rng);
            let [bv, cv, iv] = [&bx, &cl, &io].map(|t| f32s(&rounded(t, dt)));
            let [bg, cg, ig] = [&bx, &cl, &io].map(|t| to_dev(t, dev, dt));
            let p = DetectDecode { reg_max: rm, num_classes: nc, conf };

            for &alpha in &[0.0f32, 0.5, 0.7, 1.0] {
                let got = unpack_gpu_records(&det_iou_words(&bg, &cg, Some(&ig), &anc_gpu, &p, alpha), b, a);
                let want = cpu_detect_iou_ref((&bv, &cv, Some(&iv), &anc_vec), (b, a, nc, rm), (conf, alpha));
                assert_detect_records_match(&got, &want, &format!("{dt:?} nc={nc} alpha={alpha}"));
            }
        }
    }

    if let Some((dev_nf, ctx_nf)) = private_no_f16_dev()
        && ctx_nf.caps().max_storage_buffers >= 5
    {
        assert!(!ctx_nf.caps().shader_f16);
        let (mut rng, b, nc, rm, conf) = (Rng::seed(2025), 1usize, 4usize, 16usize, 0.3f32);
        let bx = Tensor::rand_uniform([b, 4 * rm, a], -2.0, 2.0, &mut rng);
        let cl = Tensor::rand_uniform([b, nc, a], -3.0, 2.0, &mut rng);
        let io = Tensor::rand_uniform([b, 1, a], -2.0, 2.0, &mut rng);
        let [bg, cg, ig, ag] = [&bx, &cl, &io, &anc_cpu].map(|t| t.to_device(dev_nf).unwrap());
        let words = det_iou_words(
            &bg,
            &cg,
            Some(&ig),
            &ag,
            &DetectDecode { reg_max: rm, num_classes: nc, conf },
            0.5,
        );
        let want = cpu_detect_iou_ref(
            (&f32s(&bx), &f32s(&cl), Some(&f32s(&io)), &anc_vec),
            (b, a, nc, rm),
            (conf, 0.5),
        );
        assert_detect_records_match(&unpack_gpu_records(&words, b, a), &want, "!f16 alpha=0.5");
    }
}

#[test]
fn detect_iou_ties_nan_inf_zero_and_saturated() {
    let _guard = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev_with_buffers(5) else { return };
    let (inf, ninf, nan) = (f32::INFINITY, f32::NEG_INFINITY, f32::NAN);

    let cls_rows: [[f32; 4]; 11] = [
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
    let iou_vals = [0.0f32, 2.0, 2.0, 0.0, nan, inf, ninf, 0.0, 0.0, 1.5, 0.0];
    let (a, nc, rm) = (cls_rows.len(), 4usize, 4usize);
    let mut cls_data = vec![0.0f32; nc * a];
    for (an, row) in cls_rows.iter().enumerate() {
        row.iter().enumerate().for_each(|(c, &v)| cls_data[c * a + an] = v);
    }
    let box_data = vec![0.0f32; 4 * rm * a];
    let (anc_cpu, anc_vec, _) = make_anchors(&[(1, a, 8.0)]);
    let (anc_g, box_g, cls_g, iou_g) = (
        anc_cpu.to_device(dev).unwrap(),
        gpu_vec(box_data.clone(), [1, 4 * rm, a], dev, DType::F32),
        gpu_vec(cls_data.clone(), [1, nc, a], dev, DType::F32),
        gpu_vec(iou_vals.to_vec(), [1, 1, a], dev, DType::F32),
    );

    for &conf in &[0.25f32, -0.1] {
        for &alpha in &[0.0f32, 0.5, 0.7, 1.0] {
            let p = DetectDecode { reg_max: rm, num_classes: nc, conf };
            let got =
                unpack_gpu_records(&det_iou_words(&box_g, &cls_g, Some(&iou_g), &anc_g, &p, alpha), 1, a);
            let want = cpu_detect_iou_ref(
                (&box_data, &cls_data, Some(&iou_vals), &anc_vec),
                (1, a, nc, rm),
                (conf, alpha),
            );
            if (alpha - 0.7).abs() < 1e-6 {
                assert_eq!(got[0].len(), want[0].len());
                for (g, w) in got[0].iter().zip(&want[0]) {
                    assert!(g.0 == w.0 && (g.2 - w.2).abs() <= 1e-6 && (g.0 == 0 || g.0 == 3 || g.1 == w.1));
                }
            } else {
                assert_detect_records_match(&got, &want, &format!("edge conf={conf} alpha={alpha}"));
            }
            if conf == 0.25 && alpha == 0.5 {
                let (r0, r3) =
                    (got[0].iter().find(|r| r.0 == 0).unwrap(), got[0].iter().find(|r| r.0 == 3).unwrap());
                assert_eq!((r0.1, r0.2, r3.1), (0, 0.5, 2));
                assert!(got[0].iter().all(|r| !matches!(r.0, 2 | 4 | 6)));
            }
            if conf == 0.25 && alpha == 1.0 {
                assert_eq!(got[0].iter().find(|r| r.0 == 2).unwrap().1, 0);
            }
            if conf == 0.25 {
                assert_eq!(got[0].iter().find(|r| r.0 == 10).unwrap().1, 0);
            }
        }
    }

    for &dt in float_dtypes(ctx.caps().shader_f16) {
        let (b_s, c_s, i_s) = (
            zeros_on([2, 4 * rm, a], dt, dev),
            full_on([2, nc, a], 3.0, dt, dev),
            full_on([2, 1, a], 3.0, dt, dev),
        );
        let decode = |conf| {
            unpack_gpu_records(
                &det_iou_words(
                    &b_s,
                    &c_s,
                    Some(&i_s),
                    &anc_g,
                    &DetectDecode { reg_max: rm, num_classes: nc, conf },
                    0.5,
                ),
                2,
                a,
            )
        };
        let (gz, ga) = (decode(0.9999), decode(0.01));
        assert!(gz[0].is_empty() && gz[1].is_empty() && (ga[0].len(), ga[1].len()) == (a, a));
    }
}

#[test]
fn detect_iou_forward_plans_and_zero_runner_up_dispatches() {
    let _guard = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev_with_buffers(5) else { return };
    let (dt, b, nc, rm, mut rng) = (
        if ctx.caps().shader_f16 { DType::F16 } else { DType::F32 },
        1usize,
        16usize,
        16usize,
        Rng::seed(31415),
    );
    let (anc_cpu, _, a) = make_anchors(&[(16, 16, 8.0), (8, 8, 16.0), (4, 4, 32.0)]);
    let anc_g = anc_cpu.to_device(dev).unwrap();
    let bx = dev_unif([b, 4 * rm, a], -2.0, 2.0, dev, dt, &mut rng);
    let cl = dev_unif([b, nc, a], -3.0, 2.0, dev, dt, &mut rng);
    let io = dev_unif([b, 1, a], -2.0, 2.0, dev, dt, &mut rng);
    let p = DetectDecode { reg_max: rm, num_classes: nc, conf: 0.35 };
    let unpack = |t: &Tensor| unpack_gpu_records(&t.to_vec::<u32>().unwrap(), b, a);
    let eager =
        unpack(&Tensor::detect_candidates_with_iou(&bx, &cl, Some(&io), &anc_g, &p, 0.5).unwrap().unwrap());
    let traced = assert_ops(&ctx, &["clear", "detect"], "detect_iou", || {
        Tensor::detect_candidates_with_iou(&bx, &cl, Some(&io), &anc_g, &p, 0.5).unwrap().unwrap()
    });
    assert_eq!(unpack(&traced), eager);
    check_detect_replay(&ctx, 1, &eager, unpack, |plans| {
        plans
            .run_many::<CoreError>(&[1u64], &[&bx, &cl, &io], &|f| f(&anc_g), |ins| {
                Ok(vec![
                    Tensor::detect_candidates_with_iou(ins[0], ins[1], Some(ins[2]), &anc_g, &p, 0.5)?
                        .unwrap(),
                ])
            })
            .unwrap()
            .pop()
            .unwrap()
    });
}

#[test]
fn detect_iou_backend_validation_and_broadcast_overflow() {
    let _guard = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev_with_buffers(5) else { return };
    let (be, b, rm, nc, a) = (GpuBackend::new(ctx, dev), 1usize, 4usize, 4usize, 6usize);
    let p = DetectDecode { reg_max: rm, num_classes: nc, conf: 0.25 };
    let z = |s: &[usize], dt| zeros_on(s, dt, dev);
    let (bx, cl, io, anc) = (
        z(&[b, 4 * rm, a], DType::F32),
        z(&[b, nc, a], DType::F32),
        z(&[b, 1, a], DType::F32),
        z(&[3, a], DType::F32),
    );
    let call =
        |bt: &Tensor, ct: &Tensor, it: Option<&Tensor>, at: &Tensor, dec: &DetectDecode, alpha: f32| {
            bt.with_view(|bv| {
                ct.with_view(|cv| {
                    at.with_view(|av| match it {
                        Some(t) => {
                            t.with_view(|iv| be.detect_candidates_with_iou(bv, cv, Some(iv), av, dec, alpha))
                        }
                        None => be.detect_candidates_with_iou(bv, cv, None, av, dec, alpha),
                    })
                })
            })
        };

    for bad in [-0.1f32, 1.1, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for iou_opt in [Some(&io), None] {
            assert!(matches!(
                call(&bx, &cl, iou_opt, &anc, &p, bad),
                Err(CoreError::InvalidArgument { op: "detect_candidates", .. })
            ));
        }
    }
    assert!(matches!(
        call(&z(&[b, 4 * rm, a], DType::U32), &cl, None, &anc, &p, 0.0),
        Err(CoreError::UnsupportedDType { op: "detect_candidates", dtype: DType::U32 })
    ));
    for res in [
        call(&bx, &z(&[b, nc, a], DType::F16), None, &anc, &p, 0.0),
        call(&bx, &cl, Some(&z(&[b, 1, a], DType::F16)), &anc, &p, 0.0),
        call(&bx, &cl, None, &z(&[3, a], DType::F16), &p, 0.0),
    ] {
        assert!(matches!(
            res,
            Err(CoreError::DTypeMismatch { op: "detect_candidates", expected: DType::F32, got: DType::F16 })
        ));
    }
    assert!(matches!(
        call(&bx, &cl, Some(&zeros_on([b, 1, a], DType::F32, Device::Cpu)), &anc, &p, 0.0),
        Err(CoreError::DeviceMismatch { .. })
    ));
    for bad_dec in [
        DetectDecode { reg_max: 0, num_classes: nc, conf: 0.25 },
        DetectDecode { reg_max: rm, num_classes: 0, conf: 0.25 },
    ] {
        assert!(matches!(
            call(&bx, &cl, None, &anc, &bad_dec, 0.0),
            Err(CoreError::InvalidArgument { op: "detect_candidates", .. })
        ));
    }
    for res in [
        call(&z(&[b, 4 * rm], DType::F32), &cl, None, &anc, &p, 0.0),
        call(&z(&[b, 4 * rm + 1, a], DType::F32), &cl, None, &anc, &p, 0.0),
        call(
            &z(&[b, 4 * rm, 0], DType::F32),
            &z(&[b, nc, 0], DType::F32),
            None,
            &z(&[3, 0], DType::F32),
            &p,
            0.0,
        ),
    ] {
        assert!(matches!(res, Err(CoreError::InvalidShape { op: "detect_candidates", .. })));
    }
    for res in [
        call(&bx, &z(&[b, nc + 1, a], DType::F32), None, &anc, &p, 0.0),
        call(&bx, &cl, None, &z(&[2, a], DType::F32), &p, 0.0),
        call(&bx, &cl, Some(&z(&[b, 2, a], DType::F32)), &anc, &p, 0.0),
    ] {
        assert!(matches!(res, Err(CoreError::ShapeMismatch { op: "detect_candidates", .. })));
    }

    let (p_tiny, anc_1) = (DetectDecode { reg_max: 1, num_classes: 1, conf: 0.25 }, z(&[3, 1], DType::F32));
    let (bx_over, cl_over) = (
        z(&[1, 4, 1], DType::F32).broadcast_to([usize::MAX / 5, 4, 1]).unwrap(),
        z(&[1, 1, 1], DType::F32).broadcast_to([usize::MAX / 5, 1, 1]).unwrap(),
    );
    assert!(matches!(
        call(&bx_over, &cl_over, None, &anc_1, &p_tiny, 0.0),
        Err(CoreError::InvalidShape { op: "detect_candidates", .. })
    ));
    assert!(matches!(
        Tensor::detect_candidates_with_iou(&bx_over, &cl_over, None, &anc_1, &p_tiny, 0.0),
        Err(CoreError::InvalidShape { op: "detect_candidates", .. })
    ));
    let (bx_big, cl_big) = (
        z(&[1, 4, 1], DType::F32).broadcast_to([(u32::MAX as usize) / 2, 4, 1]).unwrap(),
        z(&[1, 1, 1], DType::F32).broadcast_to([(u32::MAX as usize) / 2, 1, 1]).unwrap(),
    );
    assert!(matches!(call(&bx_big, &cl_big, None, &anc_1, &p_tiny, 0.0), Err(CoreError::Backend { .. })));
}

#[test]
fn detect_decode_sites_with_iou_api_parity_plans_and_validation() {
    let _guard = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev_with_buffers(6) else { return };
    let levels = [(8usize, 8usize, 8.0f32), (4, 4, 16.0), (2, 2, 32.0)];
    let (anc_cpu, _, a) = make_anchors(&levels);
    let anc_g = anc_cpu.to_device(dev).unwrap();
    let (b, nc, rm, conf, alpha) = (2usize, 6usize, 16usize, 0.30f32, 0.5f32);
    let pre_conf = ((f64::from(conf)).powf(1.0 / (1.0 - f64::from(alpha))) as f32 * (1.0 - 1e-5)).max(0.0);

    for &dt in float_dtypes(ctx.caps().shader_f16) {
        let mut rng = Rng::seed(777 + u64::from(dt == DType::F16) * 19);
        let (mut cls_lv, mut box_lv, mut iou_lv) = (Vec::new(), Vec::new(), Vec::new());
        for &(h, w, _) in &levels {
            cls_lv.push(dev_unif([b, nc, h, w], -4.5, 2.0, dev, dt, &mut rng));
            box_lv.push(dev_unif([b, 4 * rm, h * w], -3.0, 3.0, dev, dt, &mut rng));
            iou_lv.push(dev_unif([b, 1, h * w], -3.0, 2.5, dev, dt, &mut rng));
        }
        let cls_3d: Vec<_> =
            cls_lv.iter().zip(&levels).map(|(c, &(h, w, _))| c.reshape([b, nc, h * w]).unwrap()).collect();
        let cat2 = |v: &[Tensor]| Tensor::cat(&v.iter().collect::<Vec<_>>(), 2).unwrap();
        let dense_w = det_iou_words(
            &cat2(&box_lv),
            &cat2(&cls_3d),
            Some(&cat2(&iou_lv)),
            &anc_g,
            &DetectDecode { reg_max: rm, num_classes: nc, conf },
            alpha,
        );
        let want = unpack_records_raw(&dense_w, b, a, 1);

        let (parts_owned, iou_sites) =
            gather_site_levels((&cls_lv, &box_lv, Some(&iou_lv)), &levels, (b, rm, pre_conf, dev, dt));
        let parts_ref = site_parts(&parts_owned);
        let (iou_ref, cls4_ref, cls3_ref): (Vec<_>, Vec<_>, Vec<_>) =
            (iou_sites.iter().collect(), cls_lv.iter().collect(), cls_3d.iter().collect());

        let out_4d = assert_ops(
            &ctx,
            &["clear", "sites_decode_iou", "sites_decode_iou", "sites_decode_iou"],
            "sites_iou",
            || {
                detect_decode_sites_with_iou(&parts_ref, &iou_ref, &cls4_ref, rm, conf, alpha)
                    .unwrap()
                    .unwrap()
            },
        );
        assert_eq!(unpack_records_raw(&out_4d.to_vec::<u32>().unwrap(), b, a, 2), want);
        let out_3d =
            detect_decode_sites_with_iou(&parts_ref, &iou_ref, &cls3_ref, rm, conf, alpha).unwrap().unwrap();
        assert_eq!(unpack_records_raw(&out_3d.to_vec::<u32>().unwrap(), b, a, 2), want);

        if dt == DType::F32 {
            let ext = |f: &mut dyn FnMut(&Tensor)| {
                for (r, s, c, ..) in &parts_owned {
                    [r, s, c].into_iter().for_each(&mut *f);
                }
                iou_sites.iter().for_each(f);
            };
            check_detect_replay(
                &ctx,
                3,
                &want,
                |t| unpack_records_raw(&t.to_vec::<u32>().unwrap(), b, a, 2),
                |plans| {
                    plans
                        .run_many::<CoreError>(&[9u64], &cls4_ref, &ext, |ins| {
                            Ok(vec![
                                detect_decode_sites_with_iou(&parts_ref, &iou_ref, ins, rm, conf, alpha)?
                                    .unwrap(),
                            ])
                        })
                        .unwrap()
                        .pop()
                        .unwrap()
                },
            );
        }
        assert!(
            detect_decode_sites_with_iou(&parts_ref, &iou_ref, &cls4_ref, rm, conf, 1.0).unwrap().is_none()
        );
    }

    let (raw_c, sites_c, recs_c, iou_c, cls_c) = (
        Tensor::zeros([1, 16, 4]),
        zeros_on([1, 5], DType::U32, Device::Cpu),
        zeros_on([1, 8], DType::U32, Device::Cpu),
        Tensor::zeros([1, 1, 4]),
        Tensor::zeros([1, 3, 2, 2]),
    );
    let pc = [(&raw_c, &sites_c, &recs_c, 2, 8.0, 0)];
    assert!(detect_decode_sites_with_iou(&pc, &[&iou_c], &[&cls_c], 4, 0.25, 0.5).unwrap().is_none());
    for bad in [-0.1f32, 1.1, f32::NAN, f32::INFINITY] {
        assert!(matches!(
            detect_decode_sites_with_iou(&pc, &[&iou_c], &[&cls_c], 4, 0.25, bad),
            Err(CoreError::InvalidArgument { op: "detect_decode_sites_with_iou", .. })
        ));
    }
    assert!(matches!(
        detect_decode_sites_with_iou(&[], &[], &[], 4, 0.25, 0.5),
        Err(CoreError::InvalidArgument { op: "detect_decode_sites_with_iou", .. })
    ));
    assert!(matches!(
        detect_decode_sites_with_iou(&pc, &[], &[&cls_c], 4, 0.25, 0.5),
        Err(CoreError::InvalidArgument { op: "detect_decode_sites_with_iou", .. })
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
}

#[test]
fn site_quality_decode_checks_indices_and_gathers_views() {
    let _guard = TEST_LOCK.read().unwrap();
    let Some((dev, _ctx)) = private_dev_with_buffers(6) else { return };
    let gpu_u32 = |v: &[u32]| Tensor::from_slice(v, [1, v.len()]).unwrap().to_device(dev).unwrap();
    let half = 0.5f32.to_bits();
    let (sites, recs) = (gpu_u32(&[3, 2, 0, u32::MAX]), gpu_u32(&[1, half, u32::MAX, half, 1, half]));
    let raw = zeros_on([1, 16, 4], DType::F32, dev).narrow(2, 1, 3).unwrap();
    let iou = zeros_on([1, 1, 4], DType::F32, dev).narrow(2, 1, 3).unwrap();
    let cls = zeros_on([1, 2, 4], DType::F32, dev).narrow(2, 1, 3).unwrap();
    let decode = |start| {
        detect_decode_sites_with_iou(&[(&raw, &sites, &recs, 3, 8.0, start)], &[&iou], &[&cls], 4, 0.25, 0.5)
    };
    assert_eq!(&decode(8).unwrap().unwrap().to_vec::<u32>().unwrap()[..5], &[1, 0, 10, 0, half]);
    assert!(decode(u32::MAX as usize).is_err());
}
