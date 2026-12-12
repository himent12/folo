//! GPU integration tests for fused IoU score fusion in `detect.wgsl` (`Tensor::detect_candidates_with_iou`)
//! and `folo_gpu::detect_decode_sites_with_iou`: parity vs CPU across alphas/nc/dtypes/`!shader_f16`,
//! ties/NaN/Inf/zero/saturated anchors, `ForwardPlans` dispatch checks, and backend validation.

use std::cmp::Ordering;

use folo_core::backend::{Backend, DETECT_RECORD_WORDS};
use folo_core::rng::Rng;
use folo_core::{ClassSites, DType, DetectDecode, Device, Error as CoreError, Tensor, with_no_grad};
use folo_gpu::{ForwardPlans, GpuBackend};

use super::{TEST_LOCK, f32s, private_dev, private_no_f16_dev, quant_f16, to_dev, trace_ops, zeros_on};

type DetectRec = (u32, u32, f32, [f32; 4]);

fn sigmoid_cpu(x: f32) -> f32 {
    if x.is_nan() {
        x
    } else if x <= -88.722_84 {
        0.0
    } else if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn fuse_cls_iou_cpu(p_cls: f32, p_iou: f32, alpha: f32) -> f32 {
    if alpha == 0.0 {
        return p_cls;
    }
    if alpha == 1.0 {
        return p_iou;
    }
    let s = if p_cls.is_nan() { f32::NAN } else { p_cls.clamp(0.0, 1.0) };
    if alpha == 0.5 { (s * p_iou).sqrt() } else { s.powf(1.0 - alpha) * p_iou.powf(alpha) }
}

#[allow(clippy::too_many_arguments)]
fn cpu_detect_iou_ref(
    box_raw: &[f32],
    cls_raw: &[f32],
    iou_raw: Option<&[f32]>,
    anchors: &[f32],
    b: usize,
    a: usize,
    nc: usize,
    rm: usize,
    conf: f32,
    alpha: f32,
) -> Vec<Vec<DetectRec>> {
    let use_iou = iou_raw.is_some() && alpha > 0.0;
    (0..b)
        .map(|img| {
            let mut recs = Vec::new();
            for an in 0..a {
                let p_iou = if use_iou { sigmoid_cpu(iou_raw.unwrap()[img * a + an]) } else { 1.0 };
                let score_c = |c| {
                    let p = sigmoid_cpu(cls_raw[(img * nc + c) * a + an]);
                    if use_iou { fuse_cls_iou_cpu(p, p_iou, alpha) } else { p }
                };
                let (mut best_c, mut best_s) =
                    (0u32, if use_iou && alpha == 1.0 { p_iou } else { score_c(0) });
                if !(use_iou && alpha == 1.0) {
                    for c in 1..nc {
                        let sc = score_c(c);
                        if sc > best_s {
                            (best_s, best_c) = (sc, c as u32);
                        }
                    }
                }
                if best_s.partial_cmp(&conf) != Some(Ordering::Greater) {
                    continue;
                }
                let mut d = [0.0f32; 4];
                for (side, ds) in d.iter_mut().enumerate() {
                    let base = (img * 4 + side) * rm * a + an;
                    let (mut m, mut bad) = (box_raw[base], box_raw[base].is_nan());
                    for k in 1..rm {
                        let x = box_raw[base + k * a];
                        bad |= x.is_nan();
                        m = m.max(x);
                    }
                    *ds = if bad || !m.is_finite() {
                        f32::NAN
                    } else {
                        let (mut z, mut e) = (0.0f32, 0.0f32);
                        for k in 0..rm {
                            let p = (box_raw[base + k * a] - m).exp();
                            (z, e) = (z + p, e + p * k as f32);
                        }
                        e / z
                    };
                }
                let (ax, ay, st) = (anchors[an], anchors[a + an], anchors[2 * a + an]);
                recs.push((
                    an as u32,
                    best_c,
                    best_s,
                    [(ax - d[0]) * st, (ay - d[1]) * st, (ax + d[2]) * st, (ay + d[3]) * st],
                ));
            }
            recs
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
                    (
                        r[0],
                        r[1],
                        f32::from_bits(r[2]),
                        [
                            f32::from_bits(r[3]),
                            f32::from_bits(r[4]),
                            f32::from_bits(r[5]),
                            f32::from_bits(r[6]),
                        ],
                    )
                })
                .collect()
        })
        .collect()
}

fn make_anchors_tensor(levels: &[(usize, usize, f32)]) -> (Tensor, Vec<f32>, usize) {
    let a: usize = levels.iter().map(|&(h, w, _)| h * w).sum();
    let mut anc = Vec::with_capacity(3 * a);
    for k in 0..3 {
        for &(h, w, s) in levels {
            anc.extend((0..h * w).map(|p| [(p % w) as f32 + 0.5, (p / w) as f32 + 0.5, s][k]));
        }
    }
    (Tensor::from_vec(anc.clone(), [3, a]).unwrap(), anc, a)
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
                if gb.is_nan() && wb.is_nan() {
                    continue;
                }
                assert!(
                    (gb - wb).abs() <= 1e-3 * (1.0 + wb.abs()),
                    "{label} img {img} anchor {} box[{k}]: {gb} vs {wb}",
                    w.0
                );
            }
        }
    }
}

#[test]
fn detect_iou_parity_alphas_nc_and_dtypes() {
    let _guard = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev() else { return };
    if ctx.caps().max_storage_buffers < 5 {
        return;
    }
    let (anc_cpu, anc_vec, a) = make_anchors_tensor(&[(8, 8, 8.0), (4, 4, 16.0), (2, 2, 32.0)]);
    let anc_gpu = anc_cpu.to_device(dev).unwrap();
    let dts: &[DType] = if ctx.caps().shader_f16 { &[DType::F32, DType::F16] } else { &[DType::F32] };

    for &dt in dts {
        for &nc in &[1usize, 4, 80] {
            let (b, rm, conf) = (2usize, 16usize, 0.35f32);
            let mut rng = Rng::seed(1000 + nc as u64 + u64::from(dt == DType::F16) * 99);
            let box_raw = Tensor::rand_uniform([b, 4 * rm, a], -3.0, 3.0, &mut rng);
            let cls_raw = Tensor::rand_uniform([b, nc, a], -4.5, 2.5, &mut rng);
            let iou_raw = Tensor::rand_uniform([b, 1, a], -3.0, 3.0, &mut rng);
            let q = |t: &Tensor| f32s(&if dt == DType::F16 { quant_f16(t) } else { t.clone() });
            let (bv, cv, iv) = (q(&box_raw), q(&cls_raw), q(&iou_raw));
            let (box_g, cls_g, iou_g) =
                (to_dev(&box_raw, dev, dt), to_dev(&cls_raw, dev, dt), to_dev(&iou_raw, dev, dt));

            for &alpha in &[0.0f32, 0.5, 0.7, 1.0] {
                let p = DetectDecode { reg_max: rm, num_classes: nc, conf };
                let words =
                    Tensor::detect_candidates_with_iou(&box_g, &cls_g, Some(&iou_g), &anc_gpu, &p, alpha)
                        .unwrap()
                        .unwrap()
                        .to_vec::<u32>()
                        .unwrap();
                assert_detect_records_match(
                    &unpack_gpu_records(&words, b, a),
                    &cpu_detect_iou_ref(&bv, &cv, Some(&iv), &anc_vec, b, a, nc, rm, conf, alpha),
                    &format!("{dt:?} nc={nc} alpha={alpha}"),
                );
            }
        }
    }

    if let Some((dev_nf, ctx_nf)) = private_no_f16_dev()
        && ctx_nf.caps().max_storage_buffers >= 5
    {
        assert!(!ctx_nf.caps().shader_f16);
        let mut rng = Rng::seed(2025);
        let (b, nc, rm, conf) = (1usize, 4usize, 16usize, 0.3f32);
        let (bx, cl, io) = (
            Tensor::rand_uniform([b, 4 * rm, a], -2.0, 2.0, &mut rng),
            Tensor::rand_uniform([b, nc, a], -3.0, 2.0, &mut rng),
            Tensor::rand_uniform([b, 1, a], -2.0, 2.0, &mut rng),
        );
        let p = DetectDecode { reg_max: rm, num_classes: nc, conf };
        let words = Tensor::detect_candidates_with_iou(
            &bx.to_device(dev_nf).unwrap(),
            &cl.to_device(dev_nf).unwrap(),
            Some(&io.to_device(dev_nf).unwrap()),
            &anc_cpu.to_device(dev_nf).unwrap(),
            &p,
            0.5,
        )
        .unwrap()
        .unwrap()
        .to_vec::<u32>()
        .unwrap();
        assert_detect_records_match(
            &unpack_gpu_records(&words, b, a),
            &cpu_detect_iou_ref(&f32s(&bx), &f32s(&cl), Some(&f32s(&io)), &anc_vec, b, a, nc, rm, conf, 0.5),
            "!f16 alpha=0.5",
        );
    }
}

#[test]
fn detect_iou_ties_nan_inf_zero_and_saturated() {
    let _guard = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev() else { return };
    if ctx.caps().max_storage_buffers < 5 {
        return;
    }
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
        for (c, &v) in row.iter().enumerate() {
            cls_data[c * a + an] = v;
        }
    }
    let box_data = vec![0.0f32; 4 * rm * a];
    let (anc_cpu, anc_vec, _) = make_anchors_tensor(&[(1, a, 8.0)]);
    let (anc_g, box_g, cls_g, iou_g) = (
        anc_cpu.to_device(dev).unwrap(),
        Tensor::from_vec(box_data.clone(), [1, 4 * rm, a]).unwrap().to_device(dev).unwrap(),
        Tensor::from_vec(cls_data.clone(), [1, nc, a]).unwrap().to_device(dev).unwrap(),
        Tensor::from_slice(&iou_vals, [1, 1, a]).unwrap().to_device(dev).unwrap(),
    );

    for &conf in &[0.25f32, -0.1] {
        for &alpha in &[0.0f32, 0.5, 0.7, 1.0] {
            let p = DetectDecode { reg_max: rm, num_classes: nc, conf };
            let words = Tensor::detect_candidates_with_iou(&box_g, &cls_g, Some(&iou_g), &anc_g, &p, alpha)
                .unwrap()
                .unwrap()
                .to_vec::<u32>()
                .unwrap();
            let got = unpack_gpu_records(&words, 1, a);
            let want = cpu_detect_iou_ref(
                &box_data,
                &cls_data,
                Some(&iou_vals),
                &anc_vec,
                1,
                a,
                nc,
                rm,
                conf,
                alpha,
            );
            if (alpha - 0.7).abs() < 1e-6 {
                assert_eq!(got[0].len(), want[0].len());
                for (g, w) in got[0].iter().zip(&want[0]) {
                    assert!(g.0 == w.0 && (g.2 - w.2).abs() <= 1e-6);
                    if g.0 != 0 && g.0 != 3 {
                        assert_eq!(g.1, w.1);
                    }
                }
            } else {
                assert_detect_records_match(&got, &want, &format!("edge conf={conf} alpha={alpha}"));
            }
            if conf == 0.25 && alpha == 0.5 {
                let r0 = got[0].iter().find(|r| r.0 == 0).unwrap();
                let r3 = got[0].iter().find(|r| r.0 == 3).unwrap();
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

    let dts: &[DType] = if ctx.caps().shader_f16 { &[DType::F32, DType::F16] } else { &[DType::F32] };
    for &dt in dts {
        let (b_s, c_s, i_s) = (
            zeros_on([2, 4 * rm, a], dt, dev),
            Tensor::full_with([2, nc, a], 3.0, dt, dev).unwrap(),
            Tensor::full_with([2, 1, a], 3.0, dt, dev).unwrap(),
        );
        let g_zero = unpack_gpu_records(
            &Tensor::detect_candidates_with_iou(
                &b_s,
                &c_s,
                Some(&i_s),
                &anc_g,
                &DetectDecode { reg_max: rm, num_classes: nc, conf: 0.9999 },
                0.5,
            )
            .unwrap()
            .unwrap()
            .to_vec::<u32>()
            .unwrap(),
            2,
            a,
        );
        let g_all = unpack_gpu_records(
            &Tensor::detect_candidates_with_iou(
                &b_s,
                &c_s,
                Some(&i_s),
                &anc_g,
                &DetectDecode { reg_max: rm, num_classes: nc, conf: 0.01 },
                0.5,
            )
            .unwrap()
            .unwrap()
            .to_vec::<u32>()
            .unwrap(),
            2,
            a,
        );
        assert!(g_zero[0].is_empty() && g_zero[1].is_empty() && (g_all[0].len(), g_all[1].len()) == (a, a));
    }
}

#[test]
fn detect_iou_forward_plans_and_zero_runner_up_dispatches() {
    let _guard = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev() else { return };
    if ctx.caps().max_storage_buffers < 5 {
        return;
    }
    let dt = if ctx.caps().shader_f16 { DType::F16 } else { DType::F32 };
    let (b, nc, rm) = (1usize, 16usize, 16usize);
    let (anc_cpu, _, a) = make_anchors_tensor(&[(16, 16, 8.0), (8, 8, 16.0), (4, 4, 32.0)]);
    let anc_g = anc_cpu.to_device(dev).unwrap();
    let mut rng = Rng::seed(31415);
    let (bx, cl, io) = (
        to_dev(&Tensor::rand_uniform([b, 4 * rm, a], -2.0, 2.0, &mut rng), dev, dt),
        to_dev(&Tensor::rand_uniform([b, nc, a], -3.0, 2.0, &mut rng), dev, dt),
        to_dev(&Tensor::rand_uniform([b, 1, a], -2.0, 2.0, &mut rng), dev, dt),
    );
    let p = DetectDecode { reg_max: rm, num_classes: nc, conf: 0.35 };
    let eager = unpack_gpu_records(
        &Tensor::detect_candidates_with_iou(&bx, &cl, Some(&io), &anc_g, &p, 0.5)
            .unwrap()
            .unwrap()
            .to_vec::<u32>()
            .unwrap(),
        b,
        a,
    );

    let (traced_out, ops) = trace_ops(&ctx, || {
        Tensor::detect_candidates_with_iou(&bx, &cl, Some(&io), &anc_g, &p, 0.5).unwrap().unwrap()
    });
    assert_eq!(ops.iter().map(|o| o.name).collect::<Vec<_>>(), vec!["clear", "detect"]);
    assert_eq!(unpack_gpu_records(&traced_out.to_vec::<u32>().unwrap(), b, a), eager);

    let plans = ForwardPlans::with_enabled(true);
    let run_once = || {
        with_no_grad(|| {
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
        })
    };
    let (_o1, o2) = (run_once(), run_once());
    assert!(plans.refusal().is_none() && unpack_gpu_records(&o2.to_vec::<u32>().unwrap(), b, a) == eager);
    ctx.sync().unwrap();
    let (rep0, d0) = (plans.replays(), ctx.work_stats().dispatches);
    let o3 = run_once();
    ctx.sync().unwrap();
    assert_eq!((plans.replays(), ctx.work_stats().dispatches - d0), (rep0 + 1, 1));
    assert_eq!(unpack_gpu_records(&o3.to_vec::<u32>().unwrap(), b, a), eager);
}

#[test]
fn detect_iou_backend_validation_and_broadcast_overflow() {
    let _guard = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev() else { return };
    if ctx.caps().max_storage_buffers < 5 {
        return;
    }
    let be = GpuBackend::new(ctx, dev);
    let (b, rm, nc, a) = (1usize, 4usize, 4usize, 6usize);
    let p = DetectDecode { reg_max: rm, num_classes: nc, conf: 0.25 };
    let (bx, cl, io, anc) = (
        zeros_on([b, 4 * rm, a], DType::F32, dev),
        zeros_on([b, nc, a], DType::F32, dev),
        zeros_on([b, 1, a], DType::F32, dev),
        zeros_on([3, a], DType::F32, dev),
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
        call(&zeros_on([b, 4 * rm, a], DType::U32, dev), &cl, None, &anc, &p, 0.0),
        Err(CoreError::UnsupportedDType { op: "detect_candidates", dtype: DType::U32 })
    ));
    assert!(matches!(
        call(&bx, &zeros_on([b, nc, a], DType::F16, dev), None, &anc, &p, 0.0),
        Err(CoreError::DTypeMismatch { op: "detect_candidates", expected: DType::F32, got: DType::F16 })
    ));
    assert!(matches!(
        call(&bx, &cl, Some(&zeros_on([b, 1, a], DType::F16, dev)), &anc, &p, 0.0),
        Err(CoreError::DTypeMismatch { op: "detect_candidates", expected: DType::F32, got: DType::F16 })
    ));
    assert!(matches!(
        call(&bx, &cl, None, &zeros_on([3, a], DType::F16, dev), &p, 0.0),
        Err(CoreError::DTypeMismatch { op: "detect_candidates", expected: DType::F32, got: DType::F16 })
    ));
    assert!(matches!(
        call(&bx, &cl, Some(&zeros_on([b, 1, a], DType::F32, Device::Cpu)), &anc, &p, 0.0),
        Err(CoreError::DeviceMismatch { .. })
    ));

    assert!(matches!(
        call(&bx, &cl, None, &anc, &DetectDecode { reg_max: 0, num_classes: nc, conf: 0.25 }, 0.0),
        Err(CoreError::InvalidArgument { op: "detect_candidates", .. })
    ));
    assert!(matches!(
        call(&bx, &cl, None, &anc, &DetectDecode { reg_max: rm, num_classes: 0, conf: 0.25 }, 0.0),
        Err(CoreError::InvalidArgument { op: "detect_candidates", .. })
    ));
    assert!(matches!(
        call(&zeros_on([b, 4 * rm], DType::F32, dev), &cl, None, &anc, &p, 0.0),
        Err(CoreError::InvalidShape { op: "detect_candidates", .. })
    ));
    assert!(matches!(
        call(&zeros_on([b, 4 * rm + 1, a], DType::F32, dev), &cl, None, &anc, &p, 0.0),
        Err(CoreError::InvalidShape { op: "detect_candidates", .. })
    ));
    assert!(matches!(
        call(
            &zeros_on([b, 4 * rm, 0], DType::F32, dev),
            &zeros_on([b, nc, 0], DType::F32, dev),
            None,
            &zeros_on([3, 0], DType::F32, dev),
            &p,
            0.0
        ),
        Err(CoreError::InvalidShape { op: "detect_candidates", .. })
    ));
    assert!(matches!(
        call(&bx, &zeros_on([b, nc + 1, a], DType::F32, dev), None, &anc, &p, 0.0),
        Err(CoreError::ShapeMismatch { op: "detect_candidates", .. })
    ));
    assert!(matches!(
        call(&bx, &cl, None, &zeros_on([2, a], DType::F32, dev), &p, 0.0),
        Err(CoreError::ShapeMismatch { op: "detect_candidates", .. })
    ));
    assert!(matches!(
        call(&bx, &cl, Some(&zeros_on([b, 2, a], DType::F32, dev)), &anc, &p, 0.0),
        Err(CoreError::ShapeMismatch { op: "detect_candidates", .. })
    ));

    let (p_tiny, anc_1) =
        (DetectDecode { reg_max: 1, num_classes: 1, conf: 0.25 }, zeros_on([3, 1], DType::F32, dev));
    let bx_over = zeros_on([1, 4, 1], DType::F32, dev).broadcast_to([usize::MAX / 5, 4, 1]).unwrap();
    let cl_over = zeros_on([1, 1, 1], DType::F32, dev).broadcast_to([usize::MAX / 5, 1, 1]).unwrap();
    assert!(matches!(
        call(&bx_over, &cl_over, None, &anc_1, &p_tiny, 0.0),
        Err(CoreError::InvalidShape { op: "detect_candidates", .. })
    ));
    assert!(matches!(
        Tensor::detect_candidates_with_iou(&bx_over, &cl_over, None, &anc_1, &p_tiny, 0.0),
        Err(CoreError::InvalidShape { op: "detect_candidates", .. })
    ));
    let bx_big = zeros_on([1, 4, 1], DType::F32, dev).broadcast_to([(u32::MAX as usize) / 2, 4, 1]).unwrap();
    let cl_big = zeros_on([1, 1, 1], DType::F32, dev).broadcast_to([(u32::MAX as usize) / 2, 1, 1]).unwrap();
    assert!(matches!(call(&bx_big, &cl_big, None, &anc_1, &p_tiny, 0.0), Err(CoreError::Backend { .. })));
}

#[test]
fn detect_decode_sites_with_iou_api_parity_plans_and_validation() {
    let _guard = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev() else { return };
    if ctx.caps().max_storage_buffers < 6 {
        return;
    }
    let levels = [(8usize, 8usize, 8.0f32), (4, 4, 16.0), (2, 2, 32.0)];
    let (anc_cpu, _, a) = make_anchors_tensor(&levels);
    let anc_g = anc_cpu.to_device(dev).unwrap();
    let (b, nc, rm, conf, alpha) = (2usize, 6usize, 16usize, 0.30f32, 0.5f32);
    let pre_conf = ((f64::from(conf)).powf(1.0 / (1.0 - f64::from(alpha))) as f32 * (1.0 - 1e-5)).max(0.0);
    let dts: &[DType] = if ctx.caps().shader_f16 { &[DType::F32, DType::F16] } else { &[DType::F32] };

    for &dt in dts {
        let mut rng = Rng::seed(777 + u64::from(dt == DType::F16) * 19);
        let (mut cls_lv, mut box_lv, mut iou_lv) = (Vec::new(), Vec::new(), Vec::new());
        for &(h, w, _) in &levels {
            cls_lv.push(to_dev(&Tensor::rand_uniform([b, nc, h, w], -4.5, 2.0, &mut rng), dev, dt));
            box_lv.push(to_dev(&Tensor::rand_uniform([b, 4 * rm, h * w], -3.0, 3.0, &mut rng), dev, dt));
            iou_lv.push(to_dev(&Tensor::rand_uniform([b, 1, h * w], -3.0, 2.5, &mut rng), dev, dt));
        }
        let cls_3d: Vec<Tensor> =
            cls_lv.iter().zip(&levels).map(|(c, &(h, w, _))| c.reshape([b, nc, h * w]).unwrap()).collect();
        let dense_w = Tensor::detect_candidates_with_iou(
            &Tensor::cat(&box_lv.iter().collect::<Vec<_>>(), 2).unwrap(),
            &Tensor::cat(&cls_3d.iter().collect::<Vec<_>>(), 2).unwrap(),
            Some(&Tensor::cat(&iou_lv.iter().collect::<Vec<_>>(), 2).unwrap()),
            &anc_g,
            &DetectDecode { reg_max: rm, num_classes: nc, conf },
            alpha,
        )
        .unwrap()
        .unwrap()
        .to_vec::<u32>()
        .unwrap();
        let want = unpack_records_raw(&dense_w, b, a, 1);

        let (mut parts_owned, mut iou_sites, mut start, mut total_slots) =
            (Vec::new(), Vec::new(), 0usize, 0usize);
        for (l, &(h, w, stride)) in levels.iter().enumerate() {
            let cap = h * w;
            let (sites, recs, _) =
                cls_lv[l].detect_class_sites(&ClassSites { conf: pre_conf, cap }).unwrap().unwrap();
            let (sv, bx_f, io_f) = (sites.to_vec::<u32>().unwrap(), f32s(&box_lv[l]), f32s(&iou_lv[l]));
            let (mut raw_s, mut iou_s) = (vec![0.0f32; b * 4 * rm * cap], vec![0.0f32; b * cap]);
            for img in 0..b {
                let row = &sv[img * (cap + 1)..(img + 1) * (cap + 1)];
                for s in 0..(row[0] as usize).min(cap) {
                    let j = row[1 + s] as usize;
                    for r in 0..4 * rm {
                        raw_s[(img * 4 * rm + r) * cap + s] = bx_f[(img * 4 * rm + r) * cap + j];
                    }
                    iou_s[img * cap + s] = io_f[img * cap + j];
                }
            }
            parts_owned.push((
                to_dev(&Tensor::from_vec(raw_s, [b, 4 * rm, cap]).unwrap(), dev, dt),
                sites,
                recs,
                w,
                stride,
                start,
            ));
            iou_sites.push(to_dev(&Tensor::from_vec(iou_s, [b, 1, cap]).unwrap(), dev, dt));
            (start, total_slots) = (start + cap, total_slots + cap);
        }
        let parts_ref: Vec<_> =
            parts_owned.iter().map(|(r, s, c, w, st, a0)| (r, s, c, *w, *st, *a0)).collect();
        let (iou_ref, cls4_ref, cls3_ref): (Vec<&Tensor>, Vec<&Tensor>, Vec<&Tensor>) =
            (iou_sites.iter().collect(), cls_lv.iter().collect(), cls_3d.iter().collect());

        let (out_4d, ops) = trace_ops(&ctx, || {
            folo_gpu::detect_decode_sites_with_iou(&parts_ref, &iou_ref, &cls4_ref, rm, conf, alpha)
                .unwrap()
                .unwrap()
        });
        assert_eq!(
            ops.iter().map(|o| o.name).collect::<Vec<_>>(),
            vec!["clear", "sites_decode_iou", "sites_decode_iou", "sites_decode_iou"]
        );
        assert_eq!(unpack_records_raw(&out_4d.to_vec::<u32>().unwrap(), b, total_slots, 2), want);

        let out_3d = folo_gpu::detect_decode_sites_with_iou(&parts_ref, &iou_ref, &cls3_ref, rm, conf, alpha)
            .unwrap()
            .unwrap();
        assert_eq!(unpack_records_raw(&out_3d.to_vec::<u32>().unwrap(), b, total_slots, 2), want);

        if dt == DType::F32 {
            let plans = ForwardPlans::with_enabled(true);
            let ext = |f: &mut dyn FnMut(&Tensor)| {
                for (r, s, c, ..) in &parts_owned {
                    f(r);
                    f(s);
                    f(c);
                }
                iou_sites.iter().for_each(f);
            };
            let run_once = || {
                with_no_grad(|| {
                    plans
                        .run_many::<CoreError>(&[9u64], &cls4_ref, &ext, |ins| {
                            Ok(vec![
                                folo_gpu::detect_decode_sites_with_iou(
                                    &parts_ref, &iou_ref, ins, rm, conf, alpha,
                                )?
                                .unwrap(),
                            ])
                        })
                        .unwrap()
                        .pop()
                        .unwrap()
                })
            };
            let (_w, rec) = (run_once(), run_once());
            assert!(
                plans.refusal().is_none()
                    && unpack_records_raw(&rec.to_vec::<u32>().unwrap(), b, total_slots, 2) == want
            );
            ctx.sync().unwrap();
            let (rep0, d0) = (plans.replays(), ctx.work_stats().dispatches);
            let rep = run_once();
            ctx.sync().unwrap();
            assert_eq!((plans.replays(), ctx.work_stats().dispatches - d0), (rep0 + 1, 3));
            assert_eq!(unpack_records_raw(&rep.to_vec::<u32>().unwrap(), b, total_slots, 2), want);
        }
        assert!(
            folo_gpu::detect_decode_sites_with_iou(&parts_ref, &iou_ref, &cls4_ref, rm, conf, 1.0)
                .unwrap()
                .is_none()
        );
    }

    // Validation, CPU Ok(None) fallback, and b == 0 empty batch.
    let (raw_c, sites_c, recs_c, iou_c, cls_c) = (
        Tensor::zeros([1, 16, 4]),
        zeros_on([1, 5], DType::U32, Device::Cpu),
        zeros_on([1, 8], DType::U32, Device::Cpu),
        Tensor::zeros([1, 1, 4]),
        Tensor::zeros([1, 3, 2, 2]),
    );
    let pc = [(&raw_c, &sites_c, &recs_c, 2, 8.0, 0)];
    assert!(
        folo_gpu::detect_decode_sites_with_iou(&pc, &[&iou_c], &[&cls_c], 4, 0.25, 0.5).unwrap().is_none()
    );
    for bad in [-0.1f32, 1.1, f32::NAN, f32::INFINITY] {
        assert!(matches!(
            folo_gpu::detect_decode_sites_with_iou(&pc, &[&iou_c], &[&cls_c], 4, 0.25, bad),
            Err(CoreError::InvalidArgument { op: "detect_decode_sites_with_iou", .. })
        ));
    }
    assert!(matches!(
        folo_gpu::detect_decode_sites_with_iou(&[], &[], &[], 4, 0.25, 0.5),
        Err(CoreError::InvalidArgument { op: "detect_decode_sites_with_iou", .. })
    ));
    assert!(matches!(
        folo_gpu::detect_decode_sites_with_iou(&pc, &[], &[&cls_c], 4, 0.25, 0.5),
        Err(CoreError::InvalidArgument { op: "detect_decode_sites_with_iou", .. })
    ));
    let (raw_z, sites_z, recs_z, iou_z, cls_z) = (
        zeros_on([0, 16, 4], DType::F32, dev),
        zeros_on([0, 5], DType::U32, dev),
        zeros_on([0, 8], DType::U32, dev),
        zeros_on([0, 1, 4], DType::F32, dev),
        zeros_on([0, 3, 2, 2], DType::F32, dev),
    );
    assert_eq!(
        folo_gpu::detect_decode_sites_with_iou(
            &[(&raw_z, &sites_z, &recs_z, 2, 8.0, 0)],
            &[&iou_z],
            &[&cls_z],
            4,
            0.25,
            0.5
        )
        .unwrap()
        .unwrap()
        .dims(),
        &[0, 30]
    );
}

#[test]
fn site_quality_decode_checks_indices_and_gathers_views() {
    let _guard = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev() else { return };
    if ctx.caps().max_storage_buffers < 6 {
        return;
    }
    let gpu_u32 = |v: &[u32]| Tensor::from_slice(v, [1, v.len()]).unwrap().to_device(dev).unwrap();
    let half = 0.5f32.to_bits();
    let (sites, recs) = (gpu_u32(&[3, 2, 0, u32::MAX]), gpu_u32(&[1, half, u32::MAX, half, 1, half]));
    let raw = zeros_on([1, 16, 4], DType::F32, dev).narrow(2, 1, 3).unwrap();
    let iou = zeros_on([1, 1, 4], DType::F32, dev).narrow(2, 1, 3).unwrap();
    let cls = zeros_on([1, 2, 4], DType::F32, dev).narrow(2, 1, 3).unwrap();
    let decode = |start| {
        folo_gpu::detect_decode_sites_with_iou(
            &[(&raw, &sites, &recs, 3, 8.0, start)],
            &[&iou],
            &[&cls],
            4,
            0.25,
            0.5,
        )
    };
    assert_eq!(&decode(8).unwrap().unwrap().to_vec::<u32>().unwrap()[..5], &[1, 0, 10, 0, half]);
    assert!(decode(u32::MAX as usize).is_err());
}
