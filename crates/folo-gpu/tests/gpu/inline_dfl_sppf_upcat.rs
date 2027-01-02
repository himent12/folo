//! GPU integration tests for inline DFL moments+entropy (`STATS_MASK`), fused `sppf_maxpool3`,
//! and batched/generalized `project_upcat2x`.

use folo_core::backend::{DETECT_RECORD_WORDS, UnaryOp};
use folo_core::rng::Rng;
use folo_core::{DType, DetectDecode, Device, Tensor, with_no_grad};
use folo_gpu::{
    DETECT_STATS_ENTROPY, DETECT_STATS_MOMENTS, detect_candidates_with_stats,
    detect_decode_sites_with_iou_stats, detect_decode_sites_with_stats, detect_record_words,
    try_project_upcat2x, try_sppf_maxpool3,
};

use super::{
    PoisonGuard, TEST_LOCK, TcDevs, assert_plan_replays, assert_registered, check_replay_eq, close,
    conv_params, cpu_dfl_side, dev_unif, expected_detect_winners, f16_bits, f32_bits, f32s, float_dtypes,
    gather_site_levels, make_anchors, op_names, private_dev_with_buffers, private_no_f16_dev, rand_u,
    rounded, site_parts, to_dev, trace_ops,
};

#[derive(Clone)]
struct Rec {
    anchor: u32,
    class: u32,
    score: f32,
    bbox: [f32; 4],
    m1: Option<[f32; 4]>,
    m2: Option<[f32; 4]>,
    ent: Option<f32>,
}

fn unpack_inline(words: &[u32], b: usize, slots: usize, hdr: usize, mask: u32) -> Vec<Vec<Rec>> {
    let (rw, hm, he) =
        (detect_record_words(mask), (mask & DETECT_STATS_MOMENTS) != 0, (mask & DETECT_STATS_ENTROPY) != 0);
    let stride = hdr + rw * slots;
    (0..b)
        .map(|img| {
            let row = &words[img * stride..(img + 1) * stride];
            assert!(hdr != 2 || row[1] == 0, "overflow");
            let n = row[0] as usize;
            assert!(n <= slots);
            let mut out: Vec<_> = row[hdr..hdr + rw * n]
                .chunks_exact(rw)
                .map(|r| {
                    let off = DETECT_RECORD_WORDS;
                    let (m1, m2, eo) = if hm {
                        (
                            Some(std::array::from_fn(|k| f32::from_bits(r[off + k]))),
                            Some(std::array::from_fn(|k| f32::from_bits(r[off + 4 + k]))),
                            off + 8,
                        )
                    } else {
                        (None, None, off)
                    };
                    Rec {
                        anchor: r[0],
                        class: r[1],
                        score: f32::from_bits(r[2]),
                        bbox: std::array::from_fn(|k| f32::from_bits(r[3 + k])),
                        m1,
                        m2,
                        ent: he.then(|| f32::from_bits(r[eo])),
                    }
                })
                .collect();
            out.sort_by_key(|r| r.anchor);
            out
        })
        .collect()
}

#[track_caller]
fn bits_or_nan(g: f32, w: f32) {
    assert_eq!(g.is_nan(), w.is_nan());
    if !w.is_nan() {
        assert_eq!(g.to_bits(), w.to_bits());
    }
}

#[track_caller]
fn f32_or_nan(g: f32, w: f32, tol: f32) {
    if w.is_nan() {
        assert!(g.is_nan());
    } else {
        assert!(g.is_finite() && (g as f64 - w as f64).abs() <= tol as f64, "{g} vs {w}");
    }
}

type RecSlices<'a> = (&'a [f32], &'a [f32], Option<&'a [f32]>, Option<&'a [f32]>);

fn check_recs(
    got: &[Vec<Rec>],
    (bx, cl, io, av): RecSlices<'_>,
    st: Option<&(Vec<f32>, usize)>,
    (b, a, nc, rm): (usize, usize, usize, usize),
    (conf, alpha, mask): (f32, f32, u32),
) {
    let bidx = |img, side, k, an| ((img * 4 + side) * rm + k) * a + an;
    for img in 0..b {
        let want = expected_detect_winners(cl, io, (img, a, nc), (conf, alpha));
        assert_eq!(got[img].len(), want.len());
        for (rec, &(an, bc, bs)) in got[img].iter().zip(&want) {
            assert_eq!((rec.anchor, rec.class), (an, bc));
            assert!((rec.score - bs).abs() <= 2e-5);
            let (au, mut esum, mut enan) = (an as usize, 0.0f32, false);
            for side in 0..4 {
                let (cm1, cm2, ce) =
                    cpu_dfl_side(&(0..rm).map(|k| bx[bidx(img, side, k, au)]).collect::<Vec<_>>());
                if let Some(av) = av {
                    let (ax, ay, s) = (av[au], av[a + au], av[2 * a + au]);
                    let wb = [(ax - cm1) * s, (ay - cm1) * s, (ax + cm1) * s, (ay + cm1) * s][side];
                    f32_or_nan(rec.bbox[side], wb, 1e-3 * (1.0 + wb.abs()));
                }
                if let (Some(gm1), Some(gm2)) = (rec.m1, rec.m2) {
                    f32_or_nan(gm1[side], cm1, 5e-5);
                    f32_or_nan(gm2[side], cm2, 5e-4);
                    if let Some((sv, ch)) = st {
                        bits_or_nan(gm1[side], sv[(img * ch + side) * a + au]);
                        bits_or_nan(gm2[side], sv[(img * ch + 4 + side) * a + au]);
                    }
                }
                if ce.is_nan() {
                    enan = true;
                } else {
                    esum += ce;
                }
            }
            if let Some(ge) = rec.ent {
                f32_or_nan(ge, if enan { f32::NAN } else { 0.25 * esum }, 5e-5);
                if let Some((sv, ch)) = st {
                    bits_or_nan(
                        ge,
                        sv[(img * ch + if (mask & DETECT_STATS_MOMENTS) != 0 { 8 } else { 0 }) * a + au],
                    );
                }
            }
        }
    }
}

#[test]
fn inline_dfl_stats_detect_and_sites_match_cpu_and_dfl_stats_kernel() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev_with_buffers(5) else { return };
    let levels = [(8usize, 8usize, 8.0f32), (4, 4, 16.0)];
    let (anc_c, anc_v, a) = make_anchors(&levels);
    let anc_g = anc_c.to_device(dev).unwrap();

    for &(b, rm, nc) in &[(4usize, 16usize, 6usize), (2, 34, 4)] {
        for &dt in float_dtypes(ctx.caps().shader_f16) {
            let mut rng = Rng::seed(700 + (b * 31 + rm * 7 + usize::from(dt == DType::F16)) as u64);
            let mut bv = f32s(&rand_u([b, 4 * rm, a], -4.0, 4.0, &mut rng));
            let mut cv = f32s(&rand_u([b, nc, a], -1.5, 2.0, &mut rng));
            let iv = f32s(&rand_u([b, 1, a], -2.0, 2.0, &mut rng));
            cv[..6].fill(6.0);
            let bidx = |img: usize, side: usize, k: usize, an: usize| ((img * 4 + side) * rm + k) * a + an;
            let big = if dt == DType::F16 { 20.0 } else { 80.0 };
            for (s, k) in (0..4).flat_map(|s| (0..rm).map(move |k| (s, k))) {
                bv[bidx(0, s, k, 0)] = 0.0;
                bv[bidx(0, s, k, 1)] = if k == (s * 3) % rm { 10.0 } else { f32::NEG_INFINITY };
                bv[bidx(0, s, k, 5)] = if k == rm - 1 { big } else { -big };
            }
            (bv[bidx(0, 1, 3, 2)], bv[bidx(0, 2, 1, 3)]) = (f32::NAN, f32::INFINITY);
            (0..rm).for_each(|k| bv[bidx(0, 0, k, 4)] = f32::NEG_INFINITY);

            let (bxc, clc, ioc) = (
                Tensor::from_vec(bv, [b, 4 * rm, a]).unwrap(),
                Tensor::from_vec(cv, [b, nc, a]).unwrap(),
                Tensor::from_vec(iv, [b, 1, a]).unwrap(),
            );
            let [bxr, clr, ior] = [&bxc, &clc, &ioc].map(|t| f32s(&rounded(t, dt)));
            let [bxg, clg, iog] = [&bxc, &clc, &ioc].map(|t| to_dev(t, dev, dt));
            let (mut clv, mut blv, mut ilv, mut st) = (Vec::new(), Vec::new(), Vec::new(), 0usize);
            for &(lh, lw, _) in &levels {
                let la = lh * lw;
                clv.push(clg.narrow(2, st, la).unwrap().reshape([b, nc, lh, lw]).unwrap());
                blv.push(bxg.narrow(2, st, la).unwrap());
                ilv.push(iog.narrow(2, st, la).unwrap());
                st += la;
            }
            let (conf, dec) = (0.40f32, DetectDecode { reg_max: rm, num_classes: nc, conf: 0.40 });

            for &(use_iou, alpha) in &[(false, 0.0f32), (true, 0.25f32)] {
                for mask in
                    [DETECT_STATS_MOMENTS, DETECT_STATS_ENTROPY, DETECT_STATS_MOMENTS | DETECT_STATS_ENTROPY]
                {
                    let (wt, ops) = trace_ops(&ctx, || {
                        detect_candidates_with_stats(
                            &bxg,
                            &clg,
                            use_iou.then_some(&iog),
                            &anc_g,
                            &dec,
                            alpha,
                            mask,
                        )
                        .unwrap()
                        .unwrap()
                    });
                    let ns = op_names(&ops);
                    assert!(ns.contains(&"detect") && !ns.contains(&"det_dfl_stats"));
                    let got = unpack_inline(&wt.to_vec::<u32>().unwrap(), b, a, 1, mask);
                    let standalone = (rm <= 32).then(|| {
                        let (wm, we) =
                            ((mask & DETECT_STATS_MOMENTS) != 0, (mask & DETECT_STATS_ENTROPY) != 0);
                        (
                            f32s(&folo_gpu::detect::dfl_stats(&bxg, rm, wm, we).unwrap().unwrap()),
                            (if wm { 8 } else { 0 }) + usize::from(we),
                        )
                    });
                    check_recs(
                        &got,
                        (&bxr, &clr, use_iou.then_some(&ior[..]), Some(&anc_v)),
                        standalone.as_ref(),
                        (b, a, nc, rm),
                        (conf, alpha, mask),
                    );

                    if !use_iou {
                        let (lv, _) = gather_site_levels((&clv, &blv, None), &levels, (b, rm, conf, dev, dt));
                        let (sw, sops) = trace_ops(&ctx, || {
                            detect_decode_sites_with_stats(&site_parts(&lv), rm, mask).unwrap().unwrap()
                        });
                        let sn = op_names(&sops);
                        assert!(sn.contains(&"sites_decode") && !sn.contains(&"det_dfl_stats"));
                        let sgot = unpack_inline(&sw.to_vec::<u32>().unwrap(), b, a, 2, mask);
                        for img in 0..b {
                            assert_eq!(sgot[img].len(), got[img].len());
                            for (sr, dr) in sgot[img].iter().zip(&got[img]) {
                                assert_eq!(
                                    (sr.anchor, sr.class, sr.score.to_bits()),
                                    (dr.anchor, dr.class, dr.score.to_bits())
                                );
                                for (s, d) in [(Some(sr.bbox), Some(dr.bbox)), (sr.m1, dr.m1), (sr.m2, dr.m2)]
                                {
                                    if let (Some(s), Some(d)) = (s, d) {
                                        (0..4).for_each(|k| bits_or_nan(s[k], d[k]));
                                    }
                                }
                                if let (Some(se), Some(de)) = (sr.ent, dr.ent) {
                                    bits_or_nan(se, de);
                                }
                            }
                        }
                        let pre = (conf.powf(1.0 / 0.75) - 1e-4).max(0.0);
                        let (ilv2, isites) =
                            gather_site_levels((&clv, &blv, Some(&ilv)), &levels, (b, rm, pre, dev, dt));
                        let (irefs, crefs): (Vec<_>, Vec<_>) =
                            (isites.iter().collect(), clv.iter().collect());
                        let (siw, siops) = trace_ops(&ctx, || {
                            detect_decode_sites_with_iou_stats(
                                &site_parts(&ilv2),
                                &irefs,
                                &crefs,
                                rm,
                                conf,
                                0.25,
                                mask,
                            )
                            .unwrap()
                            .unwrap()
                        });
                        let sin = op_names(&siops);
                        assert!(sin.contains(&"sites_decode_iou") && !sin.contains(&"det_dfl_stats"));
                        check_recs(
                            &unpack_inline(&siw.to_vec::<u32>().unwrap(), b, a, 2, mask),
                            (&bxr, &clr, Some(&ior), None),
                            None,
                            (b, a, nc, rm),
                            (conf, 0.25, mask),
                        );
                    }
                }
            }
        }
    }

    let (mut rng, dec) = (Rng::seed(777), DetectDecode { reg_max: 16, num_classes: 4, conf: 0.4 });
    let (cl_e, bx_p) = (
        dev_unif([1, 4, a], -1.0, 2.0, dev, DType::F32, &mut rng),
        dev_unif([1, 64, a], -3.0, 3.0, dev, DType::F32, &mut rng),
    );
    let sort_raw = |ts: &[Tensor]| {
        let w = ts[0].to_vec::<u32>().unwrap();
        let mut rows: Vec<[u32; 16]> = w[1..1 + 16 * w[0] as usize].as_chunks::<16>().0.to_vec();
        rows.sort_by_key(|r| r[0]);
        (w[0], rows)
    };
    let eager = sort_raw(&[with_no_grad(|| {
        detect_candidates_with_stats(&bx_p, &cl_e, None, &anc_g, &dec, 0.0, 3).unwrap().unwrap()
    })]);
    check_replay_eq(&ctx, 1, &eager, sort_raw, |plans| {
        plans.run(&[901], &bx_p, &|f| [&cl_e, &anc_g].into_iter().for_each(f), |i| {
            Ok(vec![detect_candidates_with_stats(i, &cl_e, None, &anc_g, &dec, 0.0, 3)?.unwrap()])
        })
    });

    let pk = dev_unif([1, 68, a], -2.0, 2.0, dev, DType::F32, &mut rng);
    let (bv, cv) = (pk.narrow(1, 0, 64).unwrap(), pk.narrow(1, 64, 4).unwrap());
    let run_s = |bx: &Tensor, cl: &Tensor, an: &Tensor, m| {
        detect_candidates_with_stats(bx, cl, None, an, &dec, 0.0, m)
    };
    let n1 =
        unpack_inline(&run_s(&bv, &cv, &anc_g, 3).unwrap().unwrap().to_vec::<u32>().unwrap(), 1, a, 1, 3)[0]
            .len();
    let n2 = unpack_inline(
        &run_s(&bv.contiguous().unwrap(), &cv.contiguous().unwrap(), &anc_g, 3)
            .unwrap()
            .unwrap()
            .to_vec::<u32>()
            .unwrap(),
        1,
        a,
        1,
        3,
    )[0]
    .len();
    assert_eq!(n1, n2);
    assert!(run_s(&to_dev(&Tensor::zeros([1, 64, a]), dev, DType::F32), &cl_e, &anc_g, 4).is_err());
    assert!(
        run_s(
            &Tensor::zeros([1, 64, a]),
            &Tensor::zeros([1, 4, a]),
            &Tensor::zeros_with([3, a], DType::U32, Device::Cpu).unwrap(),
            3
        )
        .unwrap()
        .is_none()
    );
    if let Some((nd, _)) = private_no_f16_dev() {
        let an32 = anc_c.to_device(nd).unwrap();
        for (dt, w) in [(DType::F32, true), (DType::F16, false)] {
            assert_eq!(
                run_s(
                    &to_dev(&Tensor::zeros([1, 64, a]), nd, dt),
                    &to_dev(&Tensor::zeros([1, 4, a]), nd, dt),
                    &an32,
                    3
                )
                .unwrap()
                .is_some(),
                w
            );
        }
    }
    assert_registered(&ctx, "inline_dfl_stats");
}

fn cpu_sppf(x: &Tensor) -> Tensor {
    let y1 = x.max_pool2d(5, 1, 2).unwrap();
    let y2 = y1.max_pool2d(5, 1, 2).unwrap();
    Tensor::cat(&[x, &y1, &y2, &y2.max_pool2d(5, 1, 2).unwrap()], 1).unwrap()
}

fn check_bits_dt(got: &Tensor, want: &Tensor, dt: DType) {
    if dt == DType::F32 {
        for (&g, &w) in f32_bits(got).iter().zip(&f32_bits(want)) {
            bits_or_nan(f32::from_bits(g), f32::from_bits(w));
        }
    } else {
        for (&g, &w) in f16_bits(got).iter().zip(&f16_bits(&want.to_dtype(DType::F16).unwrap())) {
            if half::f16::from_bits(w).is_nan() {
                assert!(half::f16::from_bits(g).is_nan());
            } else {
                assert_eq!(g, w);
            }
        }
    }
}

#[test]
fn sppf_maxpool3_and_project_upcat2x_parity_poisoned_and_planned() {
    let _poison = PoisonGuard::enable();
    let Some(devs) = TcDevs::new() else { return };
    let (dev, ctx) = (devs.dev_notc, &*devs.ctx_notc);

    // 1. sppf_maxpool3 across all tile modes + NaN/Inf/-0.0 + all-negative + narrow + !f16 + plans.
    let shapes = [
        [1, 3, 4, 4],
        [4, 8, 20, 20],
        [2, 3, 1, 1],
        [1, 4, 7, 11],
        [1, 2, 26, 26],
        [1, 2, 48, 48],
        [2, 2, 51, 53],
    ];
    with_no_grad(|| {
        for &dt in float_dtypes(devs.has_f16()) {
            for (idx, &sh) in shapes.iter().enumerate() {
                let mut d = f32s(&rand_u(
                    sh,
                    -5.0,
                    5.0,
                    &mut Rng::seed(2000 + idx as u64 + u64::from(dt == DType::F16) * 500),
                ));
                if d.len() >= 5 {
                    let mid = d.len() / 2;
                    (d[0], d[1], d[2], d[3], d[mid]) =
                        (-0.0, 0.0, f32::NEG_INFINITY, f32::INFINITY, f32::NAN);
                }
                let xc = Tensor::from_vec(d, sh).unwrap();
                let want = cpu_sppf(&rounded(&xc, dt));
                let (got, ops) =
                    trace_ops(ctx, || try_sppf_maxpool3(&to_dev(&xc, dev, dt)).unwrap().unwrap());
                assert_eq!(
                    (ops.iter().filter(|o| o.name == "sppf_maxpool3").count(), got.dims(), got.dtype()),
                    (1, want.dims(), dt)
                );
                check_bits_dt(&got, &want, dt);
            }
        }
        for &ns in &[[2usize, 4, 20, 20], [1, 2, 48, 48]] {
            let xn = rand_u(ns, -10.0, -1.0, &mut Rng::seed(2098));
            assert_eq!(
                f32_bits(&try_sppf_maxpool3(&to_dev(&xn, dev, DType::F32)).unwrap().unwrap()),
                f32_bits(&cpu_sppf(&xn))
            );
        }
        let xv = dev_unif([2, 8, 20, 20], -2.0, 2.0, dev, DType::F32, &mut Rng::seed(2099))
            .narrow(1, 2, 4)
            .unwrap();
        assert_eq!(
            f32_bits(&try_sppf_maxpool3(&xv).unwrap().unwrap()),
            f32_bits(&cpu_sppf(&xv.to_device(Device::Cpu).unwrap()))
        );
    });
    assert!(try_sppf_maxpool3(&to_dev(&Tensor::zeros([1, 4, 20, 20]), dev, DType::F32)).unwrap().is_none());
    let mut rng = Rng::seed(2100);
    assert_plan_replays(
        902,
        &[],
        || dev_unif([2, 8, 20, 20], -3.0, 3.0, dev, DType::F32, &mut rng),
        |i| Ok(try_sppf_maxpool3(i)?.unwrap()),
        "sppf plan",
    );

    // 2. project_upcat2x batched v2 tuples + TC routing + !f16 + plans.
    let cases = [
        (1, 192, 128, 0, 128, 20, 20),
        (4, 128, 128, 32, 64, 16, 16),
        (16, 256, 128, 0, 128, 16, 8),
        (2, 512, 256, 0, 256, 16, 10),
        (2, 256, 256, 64, 128, 16, 10),
    ];
    with_no_grad(|| {
        for &dt in float_dtypes(devs.has_f16()) {
            for (idx, &(b, lo, hi, det, out, h, w)) in cases.iter().enumerate() {
                let mut r = Rng::seed(3000 + idx as u64 + u64::from(dt == DType::F16) * 100);
                let low = dev_unif([b, lo, h, w], -0.4, 0.4, dev, dt, &mut r);
                let skip = dev_unif([b, hi, h * 2, w * 2], -0.4, 0.4, dev, dt, &mut r);
                let det_t = (det > 0).then(|| dev_unif([b, det, h * 2, w * 2], -0.4, 0.4, dev, dt, &mut r));
                let wg = dev_unif([out, lo + hi + det, 1, 1], -0.15, 0.15, dev, dt, &mut r);
                let bg = dev_unif([out], -0.2, 0.2, dev, dt, &mut r);
                let up = low.upsample_nearest2d(2).unwrap();
                let mut pts = vec![&up, &skip];
                if let Some(ref d) = det_t {
                    pts.push(d);
                }
                let want = Tensor::cat(&pts, 1)
                    .unwrap()
                    .conv2d_act(&wg, Some(&bg), &conv_params(1, 0, 1, 1), Some(UnaryOp::Silu))
                    .unwrap();
                let (got, ops) = trace_ops(ctx, || {
                    try_project_upcat2x(&low, &skip, det_t.as_ref(), &wg, &bg).unwrap().unwrap()
                });
                assert_eq!(ops.iter().filter(|o| o.name == "project_upcat2x").count(), 1);
                close(&got, &want, if dt == DType::F16 { 5e-3 } else { 2e-4 }, "upcat");
            }
        }
        let zs = [
            Tensor::zeros([2, 192, 20, 20]),
            Tensor::zeros([2, 128, 40, 40]),
            Tensor::zeros([128, 320, 1, 1]),
            Tensor::zeros([128]),
        ];
        let try_on = |d, dt| {
            let [l, s, w, b] = zs.each_ref().map(|t| to_dev(t, d, dt));
            try_project_upcat2x(&l, &s, None, &w, &b).unwrap()
        };
        if devs.has_tc() {
            assert!(try_on(devs.dev_tc, DType::F16).is_none() && try_on(devs.dev_tc, DType::F32).is_some());
        }
        if let Some((nd, _)) = private_no_f16_dev() {
            assert!(try_on(nd, DType::F32).is_some() && try_on(nd, DType::F16).is_none());
            assert!(
                try_sppf_maxpool3(&to_dev(&Tensor::zeros([1, 4, 20, 20]), nd, DType::F32)).unwrap().is_some()
            );
            assert!(
                try_sppf_maxpool3(&to_dev(&Tensor::zeros([1, 4, 20, 20]), nd, DType::F16)).unwrap().is_none()
            );
        }
    });
    let sk = dev_unif([2, 128, 40, 40], -0.3, 0.3, dev, DType::F32, &mut rng);
    let dt_t = dev_unif([2, 32, 40, 40], -0.3, 0.3, dev, DType::F32, &mut rng);
    let (wp, bp) = (
        dev_unif([64, 288, 1, 1], -0.1, 0.1, dev, DType::F32, &mut rng),
        dev_unif([64], -0.1, 0.1, dev, DType::F32, &mut rng),
    );
    assert_plan_replays(
        903,
        &[sk.clone(), dt_t.clone(), wp.clone(), bp.clone()],
        || dev_unif([2, 128, 20, 20], -0.3, 0.3, dev, DType::F32, &mut rng),
        |i| Ok(try_project_upcat2x(i, &sk, Some(&dt_t), &wp, &bp)?.unwrap()),
        "upcat plan",
    );
    assert_registered(ctx, "sppf+upcat");
}
