use std::cmp::Ordering;

use folo_core::backend::{Backend, DETECT_RECORD_WORDS};
use folo_core::rng::Rng;
use folo_core::{ClassSites, DType, DetectDecode, Device, Error as CoreError, Tensor, with_no_grad};
use folo_gpu::{ForwardPlans, GpuBackend, GpuOptions};

use super::{TEST_LOCK, f32s, private_dev, private_dev_opts, quant_f16, trace_ops};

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

/// Exact CPU reference matching `HeadOutputV2::detections` + `fuse_cls_iou_scores` + first-class argmax + DFL.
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
    iou_alpha: f32,
) -> Vec<Vec<DetectRec>> {
    let use_iou = iou_raw.is_some() && iou_alpha > 0.0;
    let mut out = Vec::with_capacity(b);
    for img in 0..b {
        let mut recs = Vec::new();
        for an in 0..a {
            let p_iou = if use_iou { sigmoid_cpu(iou_raw.unwrap()[img * a + an]) } else { 1.0 };
            let mut best_c = 0u32;
            let mut best_s = if use_iou && iou_alpha == 1.0 {
                p_iou
            } else {
                let p0 = sigmoid_cpu(cls_raw[img * nc * a + an]);
                if use_iou { fuse_cls_iou_cpu(p0, p_iou, iou_alpha) } else { p0 }
            };
            if !(use_iou && iou_alpha == 1.0) {
                for c in 1..nc {
                    let pc = sigmoid_cpu(cls_raw[(img * nc + c) * a + an]);
                    let sc = if use_iou { fuse_cls_iou_cpu(pc, p_iou, iou_alpha) } else { pc };
                    if sc > best_s {
                        best_s = sc;
                        best_c = c as u32;
                    }
                }
            }
            if best_s.partial_cmp(&conf) != Some(Ordering::Greater) {
                continue;
            }
            let mut d = [0.0f32; 4];
            for (side, ds) in d.iter_mut().enumerate() {
                let base = (img * 4 + side) * rm * a + an;
                let mut m = box_raw[base];
                let mut bad = m.is_nan();
                for k in 1..rm {
                    let x = box_raw[base + k * a];
                    bad |= x.is_nan();
                    m = m.max(x);
                }
                if bad || !m.is_finite() {
                    *ds = f32::NAN;
                } else {
                    let (mut z, mut e) = (0.0f32, 0.0f32);
                    for k in 0..rm {
                        let p = (box_raw[base + k * a] - m).exp();
                        z += p;
                        e += p * k as f32;
                    }
                    *ds = e / z;
                }
            }
            let (ax, ay, st) = (anchors[an], anchors[a + an], anchors[2 * a + an]);
            recs.push((
                an as u32,
                best_c,
                best_s,
                [(ax - d[0]) * st, (ay - d[1]) * st, (ax + d[2]) * st, (ay + d[3]) * st],
            ));
        }
        out.push(recs);
    }
    out
}

fn unpack_gpu_records(words: &[u32], b: usize, a: usize) -> Vec<Vec<DetectRec>> {
    const W: usize = DETECT_RECORD_WORDS;
    let stride = 1 + W * a;
    (0..b)
        .map(|img| {
            let row = &words[img * stride..(img + 1) * stride];
            let n = row[0] as usize;
            assert!(n <= a, "count {n} > {a}");
            let mut v: Vec<_> = row[1..1 + W * n]
                .as_chunks::<W>()
                .0
                .iter()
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
                .collect();
            v.sort_by_key(|r| r.0);
            v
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
    let t = Tensor::from_vec(anc.clone(), [3, a]).unwrap();
    (t, anc, a)
}

#[track_caller]
fn assert_detect_records_match(got: &[Vec<DetectRec>], want: &[Vec<DetectRec>], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: batch mismatch");
    for (img, (gr, wr)) in got.iter().zip(want).enumerate() {
        assert_eq!(gr.len(), wr.len(), "{label} img {img}: count mismatch ({} vs {})", gr.len(), wr.len());
        for (g, w) in gr.iter().zip(wr) {
            assert_eq!((g.0, g.1), (w.0, w.1), "{label} img {img} anchor {}: class mismatch", w.0);
            assert!(
                (g.2 - w.2).abs() <= 2e-5,
                "{label} img {img} anchor {}: score got {} want {}",
                w.0,
                g.2,
                w.2
            );
            for k in 0..4 {
                let (gb, wb) = (g.3[k], w.3[k]);
                if gb.is_nan() && wb.is_nan() {
                    continue;
                }
                assert!(
                    (gb - wb).abs() <= 1e-3 * (1.0 + wb.abs()),
                    "{label} img {img} anchor {} box[{k}]: got {gb} want {wb}",
                    w.0
                );
            }
        }
    }
}

#[test]
fn detect_iou_parity_alphas_nc_and_dtypes() {
    let _guard = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev(40) else { return };
    if ctx.caps().max_storage_buffers < 5 {
        return;
    }
    let levels = [(8usize, 8usize, 8.0f32), (4, 4, 16.0), (2, 2, 32.0)];
    let (anc_cpu, anc_vec, a) = make_anchors_tensor(&levels);
    let anc_gpu = anc_cpu.to_device(dev).unwrap();

    let mut dtypes = vec![DType::F32];
    if ctx.caps().shader_f16 {
        dtypes.push(DType::F16);
    }

    for &dt in &dtypes {
        for &nc in &[1usize, 4, 80] {
            let (b, rm, conf) = (2usize, 16usize, 0.35f32);
            let mut rng = Rng::seed(1000 + nc as u64 + u64::from(dt == DType::F16) * 99);
            let box_raw = Tensor::rand_uniform([b, 4 * rm, a], -3.0, 3.0, &mut rng);
            let cls_raw = Tensor::rand_uniform([b, nc, a], -4.5, 2.5, &mut rng);
            let iou_raw = Tensor::rand_uniform([b, 1, a], -3.0, 3.0, &mut rng);
            let (box_ref_t, cls_ref_t, iou_ref_t) = if dt == DType::F16 {
                (quant_f16(&box_raw), quant_f16(&cls_raw), quant_f16(&iou_raw))
            } else {
                (box_raw.clone(), cls_raw.clone(), iou_raw.clone())
            };
            let box_g = box_raw.to_device(dev).unwrap().to_dtype(dt).unwrap();
            let cls_g = cls_raw.to_device(dev).unwrap().to_dtype(dt).unwrap();
            let iou_g = iou_raw.to_device(dev).unwrap().to_dtype(dt).unwrap();
            let (bv, cv, iv) = (f32s(&box_ref_t), f32s(&cls_ref_t), f32s(&iou_ref_t));

            for &alpha in &[0.0f32, 0.5, 0.7, 1.0] {
                let p = DetectDecode { reg_max: rm, num_classes: nc, conf };
                let words =
                    Tensor::detect_candidates_with_iou(&box_g, &cls_g, Some(&iou_g), &anc_gpu, &p, alpha)
                        .unwrap()
                        .expect("GPU detect_candidates_with_iou")
                        .to_vec::<u32>()
                        .unwrap();
                let got = unpack_gpu_records(&words, b, a);
                let want = cpu_detect_iou_ref(&bv, &cv, Some(&iv), &anc_vec, b, a, nc, rm, conf, alpha);
                assert_detect_records_match(&got, &want, &format!("dt={dt:?} nc={nc} alpha={alpha}"));
            }
        }
    }

    // Also verify `!shader_f16` device works in F32.
    if let Some((dev_nof16, ctx_nof16)) =
        private_dev_opts(41, GpuOptions { enable_f16: false, ..GpuOptions::default() })
        && ctx_nof16.caps().max_storage_buffers >= 5
    {
        assert!(!ctx_nof16.caps().shader_f16);
        let mut rng = Rng::seed(2025);
        let (b, nc, rm, conf) = (1usize, 4usize, 16usize, 0.3f32);
        let box_raw = Tensor::rand_uniform([b, 4 * rm, a], -2.0, 2.0, &mut rng);
        let cls_raw = Tensor::rand_uniform([b, nc, a], -3.0, 2.0, &mut rng);
        let iou_raw = Tensor::rand_uniform([b, 1, a], -2.0, 2.0, &mut rng);
        let anc_n = anc_cpu.to_device(dev_nof16).unwrap();
        let p = DetectDecode { reg_max: rm, num_classes: nc, conf };
        let words = Tensor::detect_candidates_with_iou(
            &box_raw.to_device(dev_nof16).unwrap(),
            &cls_raw.to_device(dev_nof16).unwrap(),
            Some(&iou_raw.to_device(dev_nof16).unwrap()),
            &anc_n,
            &p,
            0.5,
        )
        .unwrap()
        .expect("!shader_f16 F32 detect_candidates_with_iou")
        .to_vec::<u32>()
        .unwrap();
        let got = unpack_gpu_records(&words, b, a);
        let want = cpu_detect_iou_ref(
            &f32s(&box_raw),
            &f32s(&cls_raw),
            Some(&f32s(&iou_raw)),
            &anc_vec,
            b,
            a,
            nc,
            rm,
            conf,
            0.5,
        );
        assert_detect_records_match(&got, &want, "!shader_f16 F32 alpha=0.5");
    }
}

#[test]
fn detect_iou_ties_nan_inf_zero_and_saturated() {
    let _guard = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev(42) else { return };
    if ctx.caps().max_storage_buffers < 5 {
        return;
    }
    let (inf, ninf, nan) = (f32::INFINITY, f32::NEG_INFINITY, f32::NAN);

    // 11 targeted edge-case anchors with nc = 4, rm = 4:
    // 0: exact post-IoU sqrt tie (logit0=0.0 -> p=0.5, logit1=2^-22 -> p=0.5.next_up, iou=0.0 -> p_iou=0.5;
    //    for alpha=0.5 both sqrt to 0.5 -> class 0 wins)
    // 1: saturation tie at 1.0 (cls=[20, 25, -5, -5], iou=2.0 -> class 0 wins for all alpha)
    // 2: cls[0] = NaN, cls[1] = 5.0, iou = 2.0 -> dropped for alpha in {0, 0.5, 0.7}; kept (class 0) for alpha = 1.0!
    // 3: cls[0] = -5.0, cls[1] = NaN, cls[2] = 0.0, cls[3] = 2^-22, iou = 0.0 -> NaN skipped, sqrt tie breaks to class 2!
    // 4: iou = NaN, cls = [3.0, 4.0, -1.0, -1.0] -> dropped for alpha > 0; kept (class 1) for alpha == 0!
    // 5: iou = +Inf (p_iou=1.0), cls = [-1.0, 2.0, 2.0, -1.0] -> class 1 wins
    // 6: iou = -Inf (p_iou=0.0), cls = [2.0, 5.0, -1.0, -1.0] -> score 0.0 (dropped for conf > 0; class 0 wins for conf = -0.1)
    // 7: cls = [+Inf, +Inf, -5.0, -5.0], iou = 0.0 -> class 0 wins
    // 8: cls = [-Inf, -100.0, -90.0, -100.0], iou = 0.0 -> score 0.0 (class 0 wins for conf = -0.1)
    // 9: normal strong anchor (cls=[-2, -2, -2, 3.0], iou=1.5) -> class 3 wins
    // 10: distinct logits with exact post-sigmoid tie (0.0 vs 2^-25 -> both sigmoid to 0.5f32) -> class 0 wins for ALL alpha!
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
    let anc_g = anc_cpu.to_device(dev).unwrap();
    let box_g = Tensor::from_vec(box_data.clone(), [1, 4 * rm, a]).unwrap().to_device(dev).unwrap();
    let cls_g = Tensor::from_vec(cls_data.clone(), [1, nc, a]).unwrap().to_device(dev).unwrap();
    let iou_g = Tensor::from_slice(&iou_vals, [1, 1, a]).unwrap().to_device(dev).unwrap();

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
                // Anchors 0 & 3 sit 0.3 ULP apart inside transcendental `powf(0.5 vs 0.5+1ulp, 0.3)`,
                // where GPU `pow` (`exp2(y*log2(x))`) and libm `powf` can differ by 1 ULP; verify exact
                // score agreement on 0 & 3 and exact class+score match on every other anchor (including
                // exact post-sigmoid ties 1, 5, 7, 10).
                assert_eq!(got[0].len(), want[0].len(), "edge conf={conf} alpha=0.7 count mismatch");
                for (g, w) in got[0].iter().zip(&want[0]) {
                    assert_eq!(g.0, w.0);
                    assert!((g.2 - w.2).abs() <= 1e-6, "anchor {} score {} vs {}", g.0, g.2, w.2);
                    if g.0 != 0 && g.0 != 3 {
                        assert_eq!(g.1, w.1, "edge conf={conf} alpha=0.7 anchor {} class mismatch", g.0);
                    }
                }
            } else {
                assert_detect_records_match(&got, &want, &format!("edge conf={conf} alpha={alpha}"));
            }
            if conf == 0.25 && alpha == 0.5 {
                let r0 = got[0].iter().find(|r| r.0 == 0).expect("anchor 0");
                assert_eq!(r0.1, 0, "anchor 0 post-IoU tie must select class 0");
                assert_eq!(r0.2, 0.5f32);
                let r3 = got[0].iter().find(|r| r.0 == 3).expect("anchor 3");
                assert_eq!(r3.1, 2, "anchor 3 post-IoU tie with NaN at c=1 must select class 2");
                assert!(got[0].iter().all(|r| r.0 != 2 && r.0 != 4 && r.0 != 6));
            }
            if conf == 0.25 && alpha == 1.0 {
                // Anchor 2 has cls[0]=NaN but iou=2.0 -> alpha=1.0 overwrites all cls with p_iou -> class 0!
                let r2 = got[0].iter().find(|r| r.0 == 2).expect("anchor 2 for alpha=1.0");
                assert_eq!(r2.1, 0);
            }
            if conf == 0.25 {
                // Anchor 10 (`[0.0, 2^-25]` -> identical p_cls=0.5) must select class 0 for ALL alphas.
                let r10 = got[0].iter().find(|r| r.0 == 10).expect("anchor 10");
                assert_eq!(
                    r10.1, 0,
                    "anchor 10 exact post-sigmoid tie must select class 0 for alpha={alpha}"
                );
            }
        }
    }

    // Zero candidates & saturated max_out (count == A) in both F32 and F16.
    let mut dtypes = vec![DType::F32];
    if ctx.caps().shader_f16 {
        dtypes.push(DType::F16);
    }
    for dt in dtypes {
        let b_sat = Tensor::zeros_with([2, 4 * rm, a], dt, dev).unwrap();
        let c_sat = Tensor::full_with([2, nc, a], 3.0, dt, dev).unwrap();
        let i_sat = Tensor::full_with([2, 1, a], 3.0, dt, dev).unwrap();
        // Zero candidates (conf = 0.9999)
        let p_zero = DetectDecode { reg_max: rm, num_classes: nc, conf: 0.9999 };
        let w_zero = Tensor::detect_candidates_with_iou(&b_sat, &c_sat, Some(&i_sat), &anc_g, &p_zero, 0.5)
            .unwrap()
            .unwrap()
            .to_vec::<u32>()
            .unwrap();
        let g_zero = unpack_gpu_records(&w_zero, 2, a);
        assert!(g_zero[0].is_empty() && g_zero[1].is_empty(), "expected zero candidates for {dt:?}");

        // Saturated (all A anchors survive)
        let p_all = DetectDecode { reg_max: rm, num_classes: nc, conf: 0.01 };
        let w_all = Tensor::detect_candidates_with_iou(&b_sat, &c_sat, Some(&i_sat), &anc_g, &p_all, 0.5)
            .unwrap()
            .unwrap()
            .to_vec::<u32>()
            .unwrap();
        let g_all = unpack_gpu_records(&w_all, 2, a);
        assert_eq!((g_all[0].len(), g_all[1].len()), (a, a), "expected all {a} saturated for {dt:?}");
    }
}

#[test]
fn detect_iou_forward_plans_and_zero_runner_up_dispatches() {
    let _guard = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev(43) else { return };
    if ctx.caps().max_storage_buffers < 5 {
        return;
    }
    let dt = if ctx.caps().shader_f16 { DType::F16 } else { DType::F32 };
    let (b, nc, rm) = (1usize, 16usize, 16usize);
    let (anc_cpu, _, a) = make_anchors_tensor(&[(16, 16, 8.0), (8, 8, 16.0), (4, 4, 32.0)]);
    let anc_g = anc_cpu.to_device(dev).unwrap();
    let mut rng = Rng::seed(31415);
    let bx = Tensor::rand_uniform([b, 4 * rm, a], -2.0, 2.0, &mut rng)
        .to_device(dev)
        .unwrap()
        .to_dtype(dt)
        .unwrap();
    let cl =
        Tensor::rand_uniform([b, nc, a], -3.0, 2.0, &mut rng).to_device(dev).unwrap().to_dtype(dt).unwrap();
    let io =
        Tensor::rand_uniform([b, 1, a], -2.0, 2.0, &mut rng).to_device(dev).unwrap().to_dtype(dt).unwrap();
    let p = DetectDecode { reg_max: rm, num_classes: nc, conf: 0.35 };

    let eager = Tensor::detect_candidates_with_iou(&bx, &cl, Some(&io), &anc_g, &p, 0.5)
        .unwrap()
        .unwrap()
        .to_vec::<u32>()
        .unwrap();

    let plans = ForwardPlans::new();
    plans.set_enabled(true);
    let ext = |f: &mut dyn FnMut(&Tensor)| f(&anc_g);
    let run_once = || {
        with_no_grad(|| {
            plans
                .run_many::<folo_core::Error>(&[1u64], &[&bx, &cl, &io], &ext, |ins| {
                    let c =
                        Tensor::detect_candidates_with_iou(ins[0], ins[1], Some(ins[2]), &anc_g, &p, 0.5)?
                            .expect("detect_candidates_with_iou");
                    Ok(vec![c])
                })
                .unwrap()
                .pop()
                .unwrap()
        })
    };

    let op_names = |ops: &[folo_gpu::TracedOp]| ops.iter().map(|o| o.name).collect::<Vec<_>>();

    // 1. Traced eager run: must issue ONLY `clear` + `detect` (1 compute dispatch, zero `runner_up` /
    //    `reduce` / `ew` / `cat` dispatches).
    let (traced_out, ops) = trace_ops(&ctx, || {
        Tensor::detect_candidates_with_iou(&bx, &cl, Some(&io), &anc_g, &p, 0.5).unwrap().unwrap()
    });
    assert_eq!(
        op_names(&ops),
        vec!["clear", "detect"],
        "expected only [clear, detect], got: {:?}",
        op_names(&ops)
    );
    assert_eq!(
        unpack_gpu_records(&traced_out.to_vec::<u32>().unwrap(), b, a),
        unpack_gpu_records(&eager, b, a)
    );

    // 2. ForwardPlans lifecycle (outside `trace_ops`, which bypasses plans):
    //    call 1 = warm, call 2 = record, call 3 = 100% replay issuing 1 compute dispatch (`detect`).
    let _out1 = run_once();
    let out2 = run_once();
    assert!(plans.refusal().is_none(), "unexpected plan refusal: {:?}", plans.refusal());
    assert_eq!(unpack_gpu_records(&out2.to_vec::<u32>().unwrap(), b, a), unpack_gpu_records(&eager, b, a));

    ctx.sync().unwrap();
    let rep0 = plans.replays();
    let d0 = ctx.work_stats().dispatches;
    let out3 = run_once();
    ctx.sync().unwrap();
    assert_eq!(plans.replays(), rep0 + 1, "expected 100% ForwardPlans replay");
    assert_eq!(ctx.work_stats().dispatches - d0, 1, "replayed detect_with_iou must issue 1 compute dispatch");
    assert_eq!(unpack_gpu_records(&out3.to_vec::<u32>().unwrap(), b, a), unpack_gpu_records(&eager, b, a));
}

#[test]
fn detect_iou_backend_validation_and_broadcast_overflow() {
    let _guard = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev(50) else { return };
    if ctx.caps().max_storage_buffers < 5 {
        return;
    }
    let be = GpuBackend::new(ctx, dev);
    let (b, rm, nc, a) = (1usize, 4usize, 4usize, 6usize);
    let p = DetectDecode { reg_max: rm, num_classes: nc, conf: 0.25 };
    let bx = Tensor::zeros_with([b, 4 * rm, a], DType::F32, dev).unwrap();
    let cl = Tensor::zeros_with([b, nc, a], DType::F32, dev).unwrap();
    let io = Tensor::zeros_with([b, 1, a], DType::F32, dev).unwrap();
    let anc = Tensor::zeros_with([3, a], DType::F32, dev).unwrap();

    let call =
        |b_t: &Tensor, c_t: &Tensor, i_t: Option<&Tensor>, a_t: &Tensor, dec: &DetectDecode, alpha: f32| {
            b_t.with_view(|bv| {
                c_t.with_view(|cv| {
                    a_t.with_view(|av| match i_t {
                        Some(it) => {
                            it.with_view(|iv| be.detect_candidates_with_iou(bv, cv, Some(iv), av, dec, alpha))
                        }
                        None => be.detect_candidates_with_iou(bv, cv, None, av, dec, alpha),
                    })
                })
            })
        };

    // 1. Invalid `iou_alpha` rejected upfront even when `iou_raw` is `None`.
    for bad_alpha in [-0.1f32, 1.1, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for iou_opt in [Some(&io), None] {
            let err = call(&bx, &cl, iou_opt, &anc, &p, bad_alpha).unwrap_err();
            assert!(
                matches!(err, CoreError::InvalidArgument { op: "detect_candidates", .. }),
                "bad iou_alpha={bad_alpha} iou={} got {err:?}",
                iou_opt.is_some()
            );
        }
    }

    // 2. Dtype mismatches (including `iou_raw` when `iou_alpha == 0.0` and non-F32 `anchors`).
    let bx_u32 = Tensor::zeros_with([b, 4 * rm, a], DType::U32, dev).unwrap();
    assert!(matches!(
        call(&bx_u32, &cl, None, &anc, &p, 0.0),
        Err(CoreError::UnsupportedDType { op: "detect_candidates", dtype: DType::U32 })
    ));
    let cl_f16 = Tensor::zeros_with([b, nc, a], DType::F16, dev).unwrap();
    assert!(matches!(
        call(&bx, &cl_f16, None, &anc, &p, 0.0),
        Err(CoreError::DTypeMismatch { op: "detect_candidates", expected: DType::F32, got: DType::F16 })
    ));
    let io_f16 = Tensor::zeros_with([b, 1, a], DType::F16, dev).unwrap();
    assert!(matches!(
        call(&bx, &cl, Some(&io_f16), &anc, &p, 0.0),
        Err(CoreError::DTypeMismatch { op: "detect_candidates", expected: DType::F32, got: DType::F16 })
    ));
    let anc_f16 = Tensor::zeros_with([3, a], DType::F16, dev).unwrap();
    assert!(matches!(
        call(&bx, &cl, None, &anc_f16, &p, 0.0),
        Err(CoreError::DTypeMismatch { op: "detect_candidates", expected: DType::F32, got: DType::F16 })
    ));
    // `iou_raw` device/buffer checked even when `iou_alpha == 0.0`.
    let io_cpu = Tensor::zeros_with([b, 1, a], DType::F32, Device::Cpu).unwrap();
    assert!(matches!(call(&bx, &cl, Some(&io_cpu), &anc, &p, 0.0), Err(CoreError::DeviceMismatch { .. })));

    // 3. Exact rank/shape and Decode param validation (including `iou_raw` when `iou_alpha == 0.0`).
    assert!(matches!(
        call(&bx, &cl, None, &anc, &DetectDecode { reg_max: 0, num_classes: nc, conf: 0.25 }, 0.0),
        Err(CoreError::InvalidArgument { op: "detect_candidates", .. })
    ));
    assert!(matches!(
        call(&bx, &cl, None, &anc, &DetectDecode { reg_max: rm, num_classes: 0, conf: 0.25 }, 0.0),
        Err(CoreError::InvalidArgument { op: "detect_candidates", .. })
    ));
    let bx_2d = Tensor::zeros_with([b, 4 * rm], DType::F32, dev).unwrap();
    assert!(matches!(
        call(&bx_2d, &cl, None, &anc, &p, 0.0),
        Err(CoreError::InvalidShape { op: "detect_candidates", .. })
    ));
    let bx_bad_r = Tensor::zeros_with([b, 4 * rm + 1, a], DType::F32, dev).unwrap();
    assert!(matches!(
        call(&bx_bad_r, &cl, None, &anc, &p, 0.0),
        Err(CoreError::InvalidShape { op: "detect_candidates", .. })
    ));
    let bx_a0 = Tensor::zeros_with([b, 4 * rm, 0], DType::F32, dev).unwrap();
    let cl_a0 = Tensor::zeros_with([b, nc, 0], DType::F32, dev).unwrap();
    let anc_a0 = Tensor::zeros_with([3, 0], DType::F32, dev).unwrap();
    assert!(matches!(
        call(&bx_a0, &cl_a0, None, &anc_a0, &p, 0.0),
        Err(CoreError::InvalidShape { op: "detect_candidates", .. })
    ));
    let cl_bad = Tensor::zeros_with([b, nc + 1, a], DType::F32, dev).unwrap();
    assert!(matches!(
        call(&bx, &cl_bad, None, &anc, &p, 0.0),
        Err(CoreError::ShapeMismatch { op: "detect_candidates", .. })
    ));
    let anc_bad = Tensor::zeros_with([2, a], DType::F32, dev).unwrap();
    assert!(matches!(
        call(&bx, &cl, None, &anc_bad, &p, 0.0),
        Err(CoreError::ShapeMismatch { op: "detect_candidates", .. })
    ));
    let io_bad = Tensor::zeros_with([b, 2, a], DType::F32, dev).unwrap();
    assert!(matches!(
        call(&bx, &cl, Some(&io_bad), &anc, &p, 0.0),
        Err(CoreError::ShapeMismatch { op: "detect_candidates", .. })
    ));

    // 4. Broadcast huge-batch overflow rejection (checked `words` arithmetic & u32 limit guard).
    let p_tiny = DetectDecode { reg_max: 1, num_classes: 1, conf: 0.25 };
    let anc_1 = Tensor::zeros_with([3, 1], DType::F32, dev).unwrap();
    let b_over = usize::MAX / 5;
    let bx_over =
        Tensor::zeros_with([1, 4, 1], DType::F32, dev).unwrap().broadcast_to([b_over, 4, 1]).unwrap();
    let cl_over =
        Tensor::zeros_with([1, 1, 1], DType::F32, dev).unwrap().broadcast_to([b_over, 1, 1]).unwrap();
    assert!(matches!(
        call(&bx_over, &cl_over, None, &anc_1, &p_tiny, 0.0),
        Err(CoreError::InvalidShape { op: "detect_candidates", .. })
    ));
    assert!(matches!(
        Tensor::detect_candidates_with_iou(&bx_over, &cl_over, None, &anc_1, &p_tiny, 0.0),
        Err(CoreError::InvalidShape { op: "detect_candidates", .. })
    ));

    // Exceeds u32 words without overflowing usize: rejected before any huge GPU allocation.
    let b_u32_over = (u32::MAX as usize) / 2;
    let bx_big =
        Tensor::zeros_with([1, 4, 1], DType::F32, dev).unwrap().broadcast_to([b_u32_over, 4, 1]).unwrap();
    let cl_big =
        Tensor::zeros_with([1, 1, 1], DType::F32, dev).unwrap().broadcast_to([b_u32_over, 1, 1]).unwrap();
    assert!(matches!(call(&bx_big, &cl_big, None, &anc_1, &p_tiny, 0.0), Err(CoreError::Backend { .. })));
}

#[test]
fn detect_decode_sites_with_iou_api_parity_plans_and_validation() {
    let _guard = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev(51) else { return };
    if ctx.caps().max_storage_buffers < 6 {
        return;
    }
    let levels = [(8usize, 8usize, 8.0f32), (4, 4, 16.0), (2, 2, 32.0)];
    let (anc_cpu, _, a) = make_anchors_tensor(&levels);
    let anc_g = anc_cpu.to_device(dev).unwrap();
    let (b, nc, rm, conf, alpha) = (2usize, 6usize, 16usize, 0.30f32, 0.5f32);
    let pre_conf = ((f64::from(conf)).powf(1.0 / (1.0 - f64::from(alpha))) as f32 * (1.0 - 1e-5)).max(0.0);

    let mut dtypes = vec![DType::F32];
    if ctx.caps().shader_f16 {
        dtypes.push(DType::F16);
    }

    let unpack_site_bits = |words: &[u32], b: usize, slots: usize| -> Vec<Vec<[u32; 7]>> {
        let stride = 2 + DETECT_RECORD_WORDS * slots;
        (0..b)
            .map(|img| {
                let row = &words[img * stride..(img + 1) * stride];
                assert_eq!(row[1], 0, "unexpected site overflow bit");
                let n = row[0] as usize;
                let mut v: Vec<[u32; 7]> = row[2..2 + DETECT_RECORD_WORDS * n].as_chunks::<7>().0.to_vec();
                v.sort_unstable();
                v
            })
            .collect()
    };
    let unpack_dense_bits = |words: &[u32], b: usize, a: usize| -> Vec<Vec<[u32; 7]>> {
        let stride = 1 + DETECT_RECORD_WORDS * a;
        (0..b)
            .map(|img| {
                let row = &words[img * stride..(img + 1) * stride];
                let n = row[0] as usize;
                let mut v: Vec<[u32; 7]> = row[1..1 + DETECT_RECORD_WORDS * n].as_chunks::<7>().0.to_vec();
                v.sort_unstable();
                v
            })
            .collect()
    };

    for &dt in &dtypes {
        let mut rng = Rng::seed(777 + u64::from(dt == DType::F16) * 19);
        let mut cls_lv = Vec::new();
        let mut box_lv = Vec::new();
        let mut iou_lv = Vec::new();
        for &(h, w, _) in &levels {
            let hw = h * w;
            let cl = Tensor::rand_uniform([b, nc, h, w], -4.5, 2.0, &mut rng)
                .to_device(dev)
                .unwrap()
                .to_dtype(dt)
                .unwrap();
            let bx = Tensor::rand_uniform([b, 4 * rm, hw], -3.0, 3.0, &mut rng)
                .to_device(dev)
                .unwrap()
                .to_dtype(dt)
                .unwrap();
            let io = Tensor::rand_uniform([b, 1, hw], -3.0, 2.5, &mut rng)
                .to_device(dev)
                .unwrap()
                .to_dtype(dt)
                .unwrap();
            cls_lv.push(cl);
            box_lv.push(bx);
            iou_lv.push(io);
        }
        let cls_3d: Vec<Tensor> =
            cls_lv.iter().zip(&levels).map(|(c, &(h, w, _))| c.reshape([b, nc, h * w]).unwrap()).collect();
        let box_cat = Tensor::cat(&box_lv.iter().collect::<Vec<_>>(), 2).unwrap();
        let cls_cat = Tensor::cat(&cls_3d.iter().collect::<Vec<_>>(), 2).unwrap();
        let iou_cat = Tensor::cat(&iou_lv.iter().collect::<Vec<_>>(), 2).unwrap();
        let p = DetectDecode { reg_max: rm, num_classes: nc, conf };
        let dense_w =
            Tensor::detect_candidates_with_iou(&box_cat, &cls_cat, Some(&iou_cat), &anc_g, &p, alpha)
                .unwrap()
                .unwrap()
                .to_vec::<u32>()
                .unwrap();
        let want = unpack_dense_bits(&dense_w, b, a);

        let mut parts_owned = Vec::new();
        let mut iou_sites = Vec::new();
        let mut start = 0usize;
        let mut total_slots = 0usize;
        for (l, &(h, w, stride)) in levels.iter().enumerate() {
            let hw = h * w;
            let cap = hw;
            let (sites, recs, _) =
                cls_lv[l].detect_class_sites(&ClassSites { conf: pre_conf, cap }).unwrap().unwrap();
            let sv = sites.to_vec::<u32>().unwrap();
            let bx_f = box_lv[l].to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
            let io_f = iou_lv[l].to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
            let mut raw_s = vec![0.0f32; b * 4 * rm * cap];
            let mut iou_s = vec![0.0f32; b * cap];
            for img in 0..b {
                let row = &sv[img * (cap + 1)..(img + 1) * (cap + 1)];
                for s in 0..(row[0] as usize).min(cap) {
                    let j = row[1 + s] as usize;
                    for r in 0..4 * rm {
                        raw_s[(img * 4 * rm + r) * cap + s] = bx_f[(img * 4 * rm + r) * hw + j];
                    }
                    iou_s[img * cap + s] = io_f[img * hw + j];
                }
            }
            let raw_t = Tensor::from_vec(raw_s, [b, 4 * rm, cap])
                .unwrap()
                .to_device(dev)
                .unwrap()
                .to_dtype(dt)
                .unwrap();
            let iou_t =
                Tensor::from_vec(iou_s, [b, 1, cap]).unwrap().to_device(dev).unwrap().to_dtype(dt).unwrap();
            parts_owned.push((raw_t, sites, recs, w, stride, start));
            iou_sites.push(iou_t);
            start += hw;
            total_slots += cap;
        }
        let parts_ref: Vec<_> =
            parts_owned.iter().map(|(r, s, c, w, st, a0)| (r, s, c, *w, *st, *a0)).collect();
        let iou_ref: Vec<&Tensor> = iou_sites.iter().collect();
        let cls4_ref: Vec<&Tensor> = cls_lv.iter().collect();
        let cls3_ref: Vec<&Tensor> = cls_3d.iter().collect();

        // 1. 4D `[B, NC, H, W]` classes (zero reshape/duplication) + traced dispatch check.
        let (out_4d, ops) = trace_ops(&ctx, || {
            folo_gpu::detect_decode_sites_with_iou(&parts_ref, &iou_ref, &cls4_ref, rm, conf, alpha)
                .unwrap()
                .expect("GPU detect_decode_sites_with_iou")
        });
        let op_names: Vec<&str> = ops.iter().map(|o| o.name).collect();
        assert_eq!(
            op_names,
            vec!["clear", "sites_decode_iou", "sites_decode_iou", "sites_decode_iou"],
            "dt={dt:?}: unexpected extra dispatches: {op_names:?}"
        );
        let got_4d = unpack_site_bits(&out_4d.to_vec::<u32>().unwrap(), b, total_slots);
        assert_eq!(got_4d, want, "dt={dt:?}: 4D classes bit-exact parity failed");

        // 2. 3D `[B, NC, H*W]` classes also accepted identically.
        let out_3d = folo_gpu::detect_decode_sites_with_iou(&parts_ref, &iou_ref, &cls3_ref, rm, conf, alpha)
            .unwrap()
            .unwrap();
        assert_eq!(unpack_site_bits(&out_3d.to_vec::<u32>().unwrap(), b, total_slots), want);

        // 3. ForwardPlans replay (on F32 pass).
        if dt == DType::F32 {
            let plans = ForwardPlans::new();
            plans.set_enabled(true);
            let ext = |f: &mut dyn FnMut(&Tensor)| {
                for (r, s, c, ..) in &parts_owned {
                    f(r);
                    f(s);
                    f(c);
                }
                for io in &iou_sites {
                    f(io);
                }
            };
            let run_once = || {
                with_no_grad(|| {
                    plans
                        .run_many::<CoreError>(&[9u64], &cls4_ref, &ext, |ins| {
                            let o = folo_gpu::detect_decode_sites_with_iou(
                                &parts_ref, &iou_ref, ins, rm, conf, alpha,
                            )?
                            .expect("planned detect_decode_sites_with_iou");
                            Ok(vec![o])
                        })
                        .unwrap()
                        .pop()
                        .unwrap()
                })
            };
            let _w = run_once();
            let rec = run_once();
            assert!(plans.refusal().is_none(), "unexpected plan refusal: {:?}", plans.refusal());
            assert_eq!(unpack_site_bits(&rec.to_vec::<u32>().unwrap(), b, total_slots), want);
            ctx.sync().unwrap();
            let rep0 = plans.replays();
            let d0 = ctx.work_stats().dispatches;
            let rep = run_once();
            ctx.sync().unwrap();
            assert_eq!(plans.replays(), rep0 + 1, "expected ForwardPlans replay");
            assert_eq!(ctx.work_stats().dispatches - d0, 3, "expected 3 sites_decode_iou dispatches");
            assert_eq!(unpack_site_bits(&rep.to_vec::<u32>().unwrap(), b, total_slots), want);
        }

        // 4. `alpha == 1.0` returns `Ok(None)` so callers route to dense `detect.wgsl`.
        assert!(
            folo_gpu::detect_decode_sites_with_iou(&parts_ref, &iou_ref, &cls4_ref, rm, conf, 1.0)
                .unwrap()
                .is_none()
        );
    }

    // 5. Validation, CPU `Ok(None)` fallback, and `b == 0` empty batch.
    let raw_cpu = Tensor::zeros([1, 4 * 4, 4]);
    let sites_cpu = Tensor::zeros_with([1, 5], DType::U32, Device::Cpu).unwrap();
    let recs_cpu = Tensor::zeros_with([1, 8], DType::U32, Device::Cpu).unwrap();
    let iou_cpu = Tensor::zeros([1, 1, 4]);
    let cls_cpu = Tensor::zeros([1, 3, 2, 2]);
    assert!(
        folo_gpu::detect_decode_sites_with_iou(
            &[(&raw_cpu, &sites_cpu, &recs_cpu, 2, 8.0, 0)],
            &[&iou_cpu],
            &[&cls_cpu],
            4,
            0.25,
            0.5,
        )
        .unwrap()
        .is_none()
    );
    for bad_alpha in [-0.1f32, 1.1, f32::NAN, f32::INFINITY] {
        assert!(matches!(
            folo_gpu::detect_decode_sites_with_iou(
                &[(&raw_cpu, &sites_cpu, &recs_cpu, 2, 8.0, 0)],
                &[&iou_cpu],
                &[&cls_cpu],
                4,
                0.25,
                bad_alpha,
            ),
            Err(CoreError::InvalidArgument { op: "detect_decode_sites_with_iou", .. })
        ));
    }
    assert!(matches!(
        folo_gpu::detect_decode_sites_with_iou(&[], &[], &[], 4, 0.25, 0.5),
        Err(CoreError::InvalidArgument { op: "detect_decode_sites_with_iou", .. })
    ));
    assert!(matches!(
        folo_gpu::detect_decode_sites_with_iou(
            &[(&raw_cpu, &sites_cpu, &recs_cpu, 2, 8.0, 0)],
            &[],
            &[&cls_cpu],
            4,
            0.25,
            0.5,
        ),
        Err(CoreError::InvalidArgument { op: "detect_decode_sites_with_iou", .. })
    ));
    let raw_z = Tensor::zeros_with([0, 16, 4], DType::F32, dev).unwrap();
    let sites_z = Tensor::zeros_with([0, 5], DType::U32, dev).unwrap();
    let recs_z = Tensor::zeros_with([0, 8], DType::U32, dev).unwrap();
    let iou_z = Tensor::zeros_with([0, 1, 4], DType::F32, dev).unwrap();
    let cls_z = Tensor::zeros_with([0, 3, 2, 2], DType::F32, dev).unwrap();
    let out_z = folo_gpu::detect_decode_sites_with_iou(
        &[(&raw_z, &sites_z, &recs_z, 2, 8.0, 0)],
        &[&iou_z],
        &[&cls_z],
        4,
        0.25,
        0.5,
    )
    .unwrap()
    .unwrap();
    assert_eq!(out_z.dims(), &[0, 2 + 7 * 4]);
}

#[test]
fn site_quality_decode_checks_indices_and_gathers_views() {
    let _guard = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev(52) else { return };
    if ctx.caps().max_storage_buffers < 6 {
        return;
    }
    let gpu_u32 = |v: &[u32]| Tensor::from_slice(v, [1, v.len()]).unwrap().to_device(dev).unwrap();
    let half = 0.5f32.to_bits();
    // First slot has a valid tie. Next two contain a bad class index and a bad pixel respectively.
    let sites = gpu_u32(&[3, 2, 0, u32::MAX]);
    let recs = gpu_u32(&[1, half, u32::MAX, half, 1, half]);
    let raw = Tensor::zeros_with([1, 16, 4], DType::F32, dev).unwrap().narrow(2, 1, 3).unwrap();
    let iou = Tensor::zeros_with([1, 1, 4], DType::F32, dev).unwrap().narrow(2, 1, 3).unwrap();
    let cls = Tensor::zeros_with([1, 2, 4], DType::F32, dev).unwrap().narrow(2, 1, 3).unwrap();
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
    let words = decode(8).unwrap().unwrap().to_vec::<u32>().unwrap();
    assert_eq!(&words[..5], &[1, 0, 10, 0, half]);
    assert!(decode(u32::MAX as usize).is_err());
}
