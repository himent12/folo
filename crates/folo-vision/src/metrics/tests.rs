use super::*;
use crate::test_util::{det, truth};

#[test]
fn greedy_claims_can_change_truth_and_skip_thresholds() {
    let mut ev = Evaluator::new(1);
    let truths = [truth(0, 0., 0., 100., 100.), truth(0, 30., 0., 130., 100.)];
    // The first detection takes A through .60. The next takes B at .50 (IoU 70/130),
    // neither at .55 or .60, and A from .65 on. Equal scores preserve this order.
    ev.add_image(
        &[det(0., 0., 60., 100., 0.9, 0), det(0., 0., 100., 100., 0.9, 0), det(30., 0., 130., 100., 0.8, 0)],
        &truths,
    );
    let bits = |ev: &Evaluator| ev.dets[0].iter().map(|d| d.tp).collect::<Vec<_>>();
    assert_eq!(bits(&ev), [0b111, 0b11_1111_1001, 0b11_1111_1110]);

    // Start a new image. Equal IoUs must leave the earlier truth free for the next box.
    ev.add_image(&[det(15., 0., 115., 100., 0.9, 0), det(0., 0., 60., 100., 0.8, 0)], &truths);
    assert_eq!(&bits(&ev)[3..], &[0b1_1111, 0b111]);
}

#[test]
fn regular_and_ignored_matches_share_one_prediction_across_thresholds() {
    let mut ev = Evaluator::with_config(1, EvalConfig::coco());
    let large = det(0., 0., 120_000., 100_000., 0.9, 0);
    let regular = det(0., 0., 90_000., 100_000., 0.8, 0);
    // The ignored truth comes first in the input and has the higher overlap.
    // At exactly .75 the regular truth still wins. Above .75 the matches swap.
    ev.add_image(
        &[large, regular],
        &[Truth { bbox: large.bbox, class: 0 }, Truth { bbox: regular.bbox, class: 0 }],
    );
    let bits: Vec<_> = ev.dets[0].iter().map(|d| (d.tp, d.ig)).collect();
    let (low, high) = (0b00_0011_1111, 0b11_1100_0000);
    assert_eq!(bits, [(low, high), (high, low)]);
}

#[test]
fn exact_threshold_boundaries_single_and_multiple() {
    let t = iou_thresholds();
    let all = (1u16 << NUM_IOU_THRESHOLDS) - 1;
    let gt = [truth(0, 0., 0., 1000., 100.)];
    for (w, want) in [(499., 0u16), (1000., all)]
        .into_iter()
        .chain((0..10).map(|i| (500. + 50. * i as f32, (1 << (i + 1)) - 1)))
    {
        let mut ev = Evaluator::new(1);
        ev.add_image(&[det(0., 0., w, 100., 0.9, 0)], &gt);
        assert_eq!(ev.dets[0][0].tp, want, "width {w}");
    }
    for (i, &thr) in t.iter().enumerate() {
        let (below, want_eq, want_lo) =
            (f64::from_bits(thr.to_bits() - 1), (1u16 << (i + 1)) - 1, (1u16 << i) - 1);
        assert_eq!((1u16 << t.partition_point(|&x| x <= thr)) - 1, want_eq);
        assert_eq!((1u16 << t.partition_point(|&x| x <= below)) - 1, want_lo);
        let mut m = [0u16; 2];
        assert_eq!(match_multiple(&[(0, thr), (1, thr)], &mut m, 2, &t), (want_eq, 0));
        assert_eq!(m, [0, want_eq]);
        if i > 0 {
            let (mut m_lo, mut m_hi) = ([0u16; 2], [0u16; 2]);
            assert_eq!(match_multiple(&[(0, below), (1, below)], &mut m_lo, 2, &t), (want_lo, 0));
            assert_eq!(match_multiple(&[(0, thr), (1, below)], &mut m_hi, 2, &t), (want_eq, 0));
            assert_eq!((m_lo, m_hi), ([0, want_lo], [want_eq, 0]));
        }
    }
    let mut m = [0u16; 2];
    assert_eq!(match_multiple(&[(0, 1.0), (1, 1.0)], &mut m, 2, &t), (all, 0));
    assert_eq!(m, [0, all]);
}

#[test]
fn nan_inf_empty_inverted_and_coco_ignore_bitmasks() {
    let all = (1u16 << NUM_IOU_THRESHOLDS) - 1;
    let truths = [
        truth(0, 0., 0., 10., 10.),
        truth(0, f32::NAN, 0., 10., 10.),
        truth(0, 0., f32::INFINITY, 10., 10.),
        truth(0, 0., f32::NEG_INFINITY, 10., 10.),
        truth(0, 0., 0., 0., 10.),
        truth(0, 10., 0., 0., 10.),
        truth(0, 10., 10., 0., 0.),
    ];
    let preds = [
        det(0., 0., 10., 10., f32::NAN, 0),
        det(0., 0., 10., 10., f32::INFINITY, 0),
        det(f32::NAN, 0., 10., 10., 0.9, 0),
        det(0., f32::NEG_INFINITY, 10., 10., 0.8, 0),
        det(0., 0., 10., 0., 0.7, 0),
        det(10., 0., 0., 10., 0.6, 0),
        det(10., 10., 0., 0., 0.5, 0),
        det(0., 0., 10., 10., -0.0, 0),
        det(0., 0., 10., 10., 0.0, 0),
        det(0., 0., 10., 10., f32::NEG_INFINITY, 0),
    ];
    let (mut def, mut coco) = (Evaluator::new(1), Evaluator::with_config(1, EvalConfig::coco()));
    def.add_image(&preds, &truths);
    coco.add_image(&preds, &truths);
    assert_eq!((def.gt_counts[0], coco.gt_counts[0]), (7, 3));
    let want_scores = [f32::INFINITY, 0.9, 0.8, 0.7, 0.6, 0.5, 0.0, -0.0, f32::NEG_INFINITY];
    assert_eq!(
        def.dets[0].iter().map(|d| d.score.to_bits()).collect::<Vec<_>>(),
        want_scores.map(f32::to_bits)
    );
    assert_eq!(
        def.dets[0].iter().map(|d| (d.tp, d.ig)).collect::<Vec<_>>(),
        [(all, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0)]
    );
    assert_eq!(
        coco.dets[0].iter().map(|d| (d.tp, d.ig)).collect::<Vec<_>>(),
        [(all, 0), (0, all), (0, all), (0, 0), (0, all), (0, 0), (0, 0), (0, 0), (0, 0)]
    );

    // Outside-COCO-area pred matching regular truth on 0.50..=0.75 becomes ignored above 0.75.
    let mut ev = Evaluator::with_config(1, EvalConfig::coco());
    ev.add_image(&[det(0., 0., 120_000., 100_000., 0.9, 0)], &[truth(0, 0., 0., 90_000., 100_000.)]);
    assert_eq!((ev.dets[0][0].tp, ev.dets[0][0].ig), (0b00_0011_1111, 0b11_1100_0000));

    // Partial claim on one ignored truth leaves an in-range duplicate FP on claimed bits;
    // equal IoU (0.76) between two ignored truths claims the later one, leaving the first free.
    let mut ev = Evaluator::with_config(1, EvalConfig::coco());
    ev.add_image(
        &[det(0., 0., 72_000., 100_000., 0.9, 0), det(0., 0., 96_000., 100_000., 0.8, 0)],
        &[truth(0, 0., 0., 120_000., 100_000.)],
    );
    ev.add_image(
        &[det(25_000., 0., 125_000., 100_000., 0.9, 0), det(0., 0., 72_000., 100_000., 0.8, 0)],
        &[truth(0, 0., 0., 120_000., 100_000.), truth(0, 30_000., 0., 150_000., 100_000.)],
    );
    assert_eq!(
        ev.dets[0].iter().map(|d| (d.tp, d.ig)).collect::<Vec<_>>(),
        [(0, 0b111), (0, 0b00_0111_1000), (0, 0b00_0011_1111), (0, 0b111)]
    );

    let mut zero =
        Evaluator::with_config(1, EvalConfig { max_dets_per_class: Some(0), ..Default::default() });
    zero.add_image(&[det(0., 0., 10., 10., 0.9, 0)], &[truth(0, 0., 0., 10., 10.)]);
    assert!(zero.dets[0].is_empty() && zero.num_preds == 0 && zero.compute().map50 == 0.0);
}

#[test]
fn matches_dense_reference_across_seeded_stress_cases() {
    let (thresholds, all_bits, nc) = (iou_thresholds(), (1u16 << NUM_IOU_THRESHOLDS) - 1, 3usize);
    let mut rng = folo_core::rng::Rng::seed(0xE7A1_57E5);
    let scores = [0.95, 0.9, 0.9, 0.75, 0.5, 0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
    let mk_box = |rng: &mut folo_core::rng::Rng| match rng.next_u64() % 16 {
        0 => Xyxy::new(0., 0., 120_000., 100_000.),
        1 => Xyxy::new(0., 0., 90_000., 100_000.),
        2 => Xyxy::new(15_000., 0., 115_000., 100_000.),
        3 => Xyxy::new(f32::NAN, 0., 10., 10.),
        4 => Xyxy::new(0., f32::INFINITY, 10., 10.),
        5 => Xyxy::new(20., 0., 10., 10.),
        6 => Xyxy::new(20., 20., 10., 10.),
        7 => Xyxy::new(10., 10., 10., 30.),
        _ => {
            let (x, y) = ((rng.next_u64() % 5) as f32 * 5., (rng.next_u64() % 3) as f32 * 5.);
            Xyxy::new(x, y, x + 50. + (rng.next_u64() % 11) as f32 * 5., y + 100.)
        }
    };
    let images: Vec<_> = (0..24)
        .map(|_| {
            let ts: Vec<_> = (0..rng.next_u64() % 8)
                .map(|_| Truth { bbox: mk_box(&mut rng), class: (rng.next_u64() % nc as u64) as u32 })
                .collect();
            let ps: Vec<_> = (0..rng.next_u64() % 14)
                .map(|_| Detection {
                    bbox: mk_box(&mut rng),
                    score: scores[(rng.next_u64() as usize) % scores.len()],
                    class: (rng.next_u64() % nc as u64) as u32,
                })
                .collect();
            (ps, ts)
        })
        .collect();

    for coco in [false, true] {
        for cap in [Some(0), Some(3), Some(100), None] {
            let cfg = EvalConfig { coco_compatible: coco, max_dets_per_class: cap, ..Default::default() };
            let mut ev = Evaluator::with_config(nc, cfg);
            let mut want = vec![Vec::<(u32, u16, u16)>::new(); nc];
            for (preds, truths) in &images {
                ev.add_image(preds, truths);
                let mut po = Vec::new();
                sort_dets_by_class_score(preds, &mut po);
                let mut go: Vec<_> = truths
                    .iter()
                    .enumerate()
                    .map(|(i, t)| {
                        (((t.class as u64) << 1) | u64::from(coco && outside_coco_area(&t.bbox)), i as u32)
                    })
                    .collect();
                go.sort_unstable();
                for c in 0..nc as u32 {
                    let ps: Vec<_> = po
                        .iter()
                        .filter(|&&(k, _)| (k >> 32) as u32 == c)
                        .take(cap.unwrap_or(usize::MAX))
                        .map(|&(_, i)| i as usize)
                        .collect();
                    let gs: Vec<_> = go
                        .iter()
                        .filter(|&&(k, _)| (k >> 1) as u32 == c)
                        .map(|&(k, i)| (k & 1 == 1, i as usize))
                        .collect();
                    let (mut tp, mut ig) = (vec![0u16; ps.len()], vec![0u16; ps.len()]);
                    let ious: Vec<_> = ps
                        .iter()
                        .flat_map(|&p| gs.iter().map(move |&(_, g)| iou_f64(&preds[p].bbox, &truths[g].bbox)))
                        .collect();
                    for (t, &thr) in thresholds.iter().enumerate() {
                        let (thr_cap, mut used) = (thr.min(1.0 - 1e-10), vec![false; gs.len()]);
                        for (d, (tp_d, ig_d)) in tp.iter_mut().zip(&mut ig).enumerate() {
                            let (mut best, mut m) = (thr_cap, usize::MAX);
                            for (g, &(is_ig, _)) in gs.iter().enumerate() {
                                if used[g] {
                                    continue;
                                }
                                if m != usize::MAX && !gs[m].0 && is_ig {
                                    break;
                                }
                                if ious[d * gs.len() + g] >= best {
                                    (best, m) = (ious[d * gs.len() + g], g);
                                }
                            }
                            if m != usize::MAX {
                                used[m] = true;
                                *(if gs[m].0 { ig_d } else { tp_d }) |= 1 << t;
                            }
                        }
                    }
                    for (k, &p) in ps.iter().enumerate() {
                        let ig_k = ig[k]
                            | if coco && outside_coco_area(&preds[p].bbox) {
                                !(tp[k] | ig[k]) & all_bits
                            } else {
                                0
                            };
                        want[c as usize].push((preds[p].score.to_bits(), tp[k], ig_k));
                    }
                }
            }
            let got: Vec<Vec<_>> =
                ev.dets.iter().map(|v| v.iter().map(|d| (d.score.to_bits(), d.tp, d.ig)).collect()).collect();
            assert_eq!(got, want, "coco={coco} cap={cap:?}");
        }
    }
}

#[test]
fn thresholds_and_desc_f32_key_ordering() {
    let (t, r) = (iou_thresholds(), recall_points());
    assert_eq!((t[0], t[1], t[8], t[9]), (0.5, 0.55, 0.8999999999999999, 0.95));
    assert_eq!((r[7], r[35], r[100]), (0.07, 0.35000000000000003, 1.0));
    let vals = [
        f32::INFINITY,
        f32::MAX,
        100.0,
        1.0,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        0.0,
        -0.0,
        -f32::from_bits(1),
        -f32::MIN_POSITIVE,
        -1.0,
        -100.0,
        f32::MIN,
        f32::NEG_INFINITY,
    ];
    for w in vals.windows(2) {
        assert_eq!(w[1].total_cmp(&w[0]), std::cmp::Ordering::Less);
        assert!(desc_f32_key(w[0]) < desc_f32_key(w[1]));
    }
}

#[test]
fn add_batch_par_matches_serial_bit_exact() {
    let nc = 80usize;
    let mut rng = folo_core::rng::Rng::seed(0xBA7C_4E7A);
    let special_scores = [0.95, 0.80, 0.80, 0.45, 0.25, 0.10, 0.0, -0.0, f32::NAN, f32::INFINITY];
    let mk_box = |rng: &mut folo_core::rng::Rng| match rng.next_u64() % 24 {
        0 => Xyxy::new(0., 0., 120_000., 100_000.),
        1 => Xyxy::new(f32::NAN, 0., 10., 10.),
        2 => Xyxy::new(0., f32::INFINITY, 10., 10.),
        3 => Xyxy::new(20., 0., 10., 10.),
        4 => Xyxy::new(10., 10., 10., 25.),
        _ => {
            let (x, y) = ((rng.next_u64() % 40) as f32 * 12., (rng.next_u64() % 40) as f32 * 12.);
            let (w, h) = (10. + (rng.next_u64() % 12) as f32 * 8., 10. + (rng.next_u64() % 12) as f32 * 8.);
            Xyxy::new(x, y, x + w, y + h)
        }
    };
    let images: Vec<(String, Vec<Detection>, Vec<Truth>)> = (0..144)
        .map(|img_i| {
            let id = format!("val2017/{img_i:06}.jpg");
            if img_i % 11 == 0 {
                return (id, Vec::new(), Vec::new());
            }
            let n_gt = if img_i % 9 == 0 { 0 } else { (rng.next_u64() % 10) as usize };
            let truths: Vec<Truth> = (0..n_gt)
                .map(|_| Truth { bbox: mk_box(&mut rng), class: (rng.next_u64() % nc as u64) as u32 })
                .collect();
            let mut preds = Vec::new();
            for t in &truths {
                for k in 0..3 {
                    let dx = (k as f32) * 2.0;
                    preds.push(Detection {
                        bbox: Xyxy::new(t.bbox.x1 + dx, t.bbox.y1, t.bbox.x2 + dx, t.bbox.y2),
                        score: 0.92 - 0.18 * k as f32,
                        class: if k == 2 && t.class + 1 < nc as u32 { t.class + 1 } else { t.class },
                    });
                }
            }
            let n_noise = if img_i % 7 == 0 { 0 } else { 20 + (rng.next_u64() % 60) as usize };
            for _ in 0..n_noise {
                let score = if rng.next_u64().is_multiple_of(8) {
                    special_scores[(rng.next_u64() as usize) % special_scores.len()]
                } else {
                    (rng.next_u64() % 1000) as f32 / 1000.0
                };
                preds.push(Detection {
                    bbox: mk_box(&mut rng),
                    score,
                    class: (rng.next_u64() % nc as u64) as u32,
                });
            }
            (id, preds, truths)
        })
        .collect();

    let det_bits = |ev: &Evaluator| -> Vec<Vec<(u32, u16, u16)>> {
        ev.dets.iter().map(|v| v.iter().map(|d| (d.score.to_bits(), d.tp, d.ig)).collect()).collect()
    };

    for (coco, diag, cap, conf_iou) in [
        (false, false, Some(100), 0.45),
        (true, false, Some(100), 0.45),
        (false, true, Some(5), 0.45),
        (true, true, None, -0.1),
        (false, true, Some(0), 0.45),
    ] {
        let cfg = EvalConfig {
            coco_compatible: coco,
            record_diagnostics: diag,
            max_dets_per_class: cap,
            confusion_iou: conf_iou,
            ..Default::default()
        };
        let mut serial = Evaluator::with_config(nc, cfg.clone());
        for (id, p, t) in &images {
            if diag {
                serial.add_image_with_id(id.as_str(), p, t);
            } else {
                serial.add_image(p, t);
            }
        }
        let serial_report = serial.compute();

        // Exercise one parallel fold, several of them (like `folo val`), and batches below
        // `PAR_EVAL_MIN_WORK` and `PAR_EVAL_MIN_IMAGES`.
        for batch_size in [images.len(), 48, 16, 2, 1] {
            let work = |b: &[(String, Vec<Detection>, Vec<Truth>)]| {
                b.iter().map(|i| i.1.len() + i.2.len()).sum::<usize>()
            };
            assert_eq!(images.chunks(batch_size).all(|b| work(b) >= PAR_EVAL_MIN_WORK), batch_size >= 48);
            let mut par = Evaluator::with_config(nc, cfg.clone());
            for chunk in images.chunks(batch_size) {
                let slice: Vec<(Option<&str>, &[Detection], &[Truth])> = chunk
                    .iter()
                    .map(|(id, p, t)| (diag.then_some(id.as_str()), p.as_slice(), t.as_slice()))
                    .collect();
                par.add_batch_par(&slice);
            }
            assert_eq!(par.num_images, serial.num_images);
            assert_eq!(par.num_preds, serial.num_preds);
            assert_eq!(par.gt_counts, serial.gt_counts);
            assert_eq!(par.confusion, serial.confusion);
            assert_eq!(par.diagnostics, serial.diagnostics);
            assert_eq!(det_bits(&par), det_bits(&serial));
            assert_eq!(
                par.compute(),
                serial_report,
                "coco={coco} diag={diag} cap={cap:?} conf_iou={conf_iou} batch={batch_size}"
            );
        }
    }

    // Empty batch is a no-op.
    let mut empty = Evaluator::new(4);
    empty.add_batch_par(&[]);
    assert_eq!((empty.num_images(), empty.num_preds), (0, 0));
}

/// Confusion matrix straight from its definition: repeatedly match the free pair with the highest IoU,
/// the earlier truth and then the earlier prediction winning ties. Shares no code with `metrics`.
fn confusion_ref(nc: usize, cfg: &EvalConfig, preds: &[Detection], truths: &[Truth]) -> Vec<u64> {
    let iou = |a: &Xyxy, b: &Xyxy| -> f32 {
        if ![a.x1, a.y1, a.x2, a.y2, b.x1, b.y1, b.x2, b.y2].iter().all(|v| v.is_finite()) {
            return 0.0;
        }
        let area = |r: &Xyxy| (r.x2 - r.x1).max(0.0) * (r.y2 - r.y1).max(0.0);
        let inter = (a.x2.min(b.x2) - a.x1.max(b.x1)).max(0.0) * (a.y2.min(b.y2) - a.y1.max(b.y1)).max(0.0);
        let union = area(a) + area(b) - inter;
        if union > 0.0 { inter / union } else { 0.0 }
    };
    let kept: Vec<&Detection> = preds.iter().filter(|p| p.score > cfg.confusion_conf).collect();
    let (mut free_t, mut free_p) = (vec![true; truths.len()], vec![true; kept.len()]);
    let mut m = vec![0u64; (nc + 1) * (nc + 1)];
    loop {
        let mut best: Option<(f32, usize, usize)> = None;
        for (g, t) in truths.iter().enumerate().filter(|&(g, _)| free_t[g]) {
            for (k, p) in kept.iter().enumerate().filter(|&(k, _)| free_p[k]) {
                let v = iou(&p.bbox, &t.bbox);
                if v > cfg.confusion_iou && best.is_none_or(|(bv, ..)| v > bv) {
                    best = Some((v, g, k));
                }
            }
        }
        let Some((_, g, k)) = best else { break };
        (free_t[g], free_p[k]) = (false, false);
        m[kept[k].class as usize * (nc + 1) + truths[g].class as usize] += 1;
    }
    for (t, _) in truths.iter().zip(&free_t).filter(|&(_, &free)| free) {
        m[nc * (nc + 1) + t.class as usize] += 1;
    }
    for (p, _) in kept.iter().zip(&free_p).filter(|&(_, &free)| free) {
        m[p.class as usize * (nc + 1) + nc] += 1;
    }
    m
}

#[test]
fn confusion_matches_independent_reference() {
    let nc = 5usize;
    let mut rng = folo_core::rng::Rng::seed(0xC0F_0510);
    // A coarse grid of equal boxes makes equal IoUs common. One box in eight is invalid.
    let mk_box = |rng: &mut folo_core::rng::Rng| {
        let (x, y) = ((rng.next_u64() % 5) as f32 * 5., (rng.next_u64() % 5) as f32 * 5.);
        match rng.next_u64() % 32 {
            0 => Xyxy::new(f32::NAN, y, x + 20., y + 20.),
            1 => Xyxy::new(x, y, f32::INFINITY, y + 20.),
            2 => Xyxy::new(x + 20., y, x, y + 20.),
            3 => Xyxy::new(x, y, x, y + 20.),
            _ => Xyxy::new(x, y, x + 20., y + 20.),
        }
    };
    // Image shapes reach the empty, single-prediction, single-truth and general paths.
    let shapes = [(0, 3), (4, 0), (1, 5), (6, 1), (1, 1), (8, 6), (12, 9), (20, 12)];
    let images: Vec<(Vec<Detection>, Vec<Truth>)> = (0..64)
        .map(|i| {
            let (np, nt) = shapes[i % shapes.len()];
            let preds = (0..np)
                .map(|_| Detection {
                    bbox: mk_box(&mut rng),
                    score: [-0.5, 0.0, 0.1, 0.25, 0.6, 0.9, f32::NAN][(rng.next_u64() % 7) as usize],
                    class: (rng.next_u64() % nc as u64) as u32,
                })
                .collect();
            let truths = (0..nt)
                .map(|_| Truth { bbox: mk_box(&mut rng), class: (rng.next_u64() % nc as u64) as u32 })
                .collect();
            (preds, truths)
        })
        .collect();
    for confusion_iou in [-0.1f32, 0.0, 0.3, 0.45] {
        for confusion_conf in [-1.0f32, 0.0, 0.25] {
            let cfg = EvalConfig { confusion_iou, confusion_conf, ..Default::default() };
            for (i, (preds, truths)) in images.iter().enumerate() {
                let mut ev = Evaluator::with_config(nc, cfg.clone());
                ev.add_image(preds, truths);
                assert_eq!(
                    ev.confusion,
                    confusion_ref(nc, &cfg, preds, truths),
                    "iou={confusion_iou} conf={confusion_conf} image {i}"
                );
            }
        }
    }
}
