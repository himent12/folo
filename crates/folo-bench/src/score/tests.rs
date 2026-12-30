//! Hand-worked cases and numerical parity tests for docs/BENCH.md's *Definitions*.

use super::*;
use folo_api::BenchPlanCondition;

fn t(class: u32, x1: f32, y1: f32, x2: f32, y2: f32) -> BBox {
    BBox { class, x1, y1, x2, y2 }
}

fn d(class: u32, score: f32, x1: f32, y1: f32, x2: f32, y2: f32) -> BenchDetection {
    BenchDetection { class, score, x1, y1, x2, y2 }
}

fn sample(truths: Vec<BBox>, detections: Vec<BenchDetection>) -> Sample {
    Sample { truths, detections }
}

fn close(a: f32, b: f64) -> bool {
    a.is_finite() && b.is_finite() && (a as f64 - b).abs() < 1e-6
}

fn row_truths(n: usize) -> Vec<BBox> {
    (0..n).map(|i| t(0, i as f32 * 20.0, 0.0, i as f32 * 20.0 + 10.0, 10.0)).collect()
}
fn row_dets(n: usize, score: f32, off: f32) -> Vec<BenchDetection> {
    (0..n)
        .map(|i| d(0, score, off + i as f32 * 20.0, off, off + i as f32 * 20.0 + 10.0, off + 10.0))
        .collect()
}
fn three_images() -> Vec<Sample> {
    vec![
        sample(
            vec![t(0, 0.0, 0.0, 10.0, 10.0), t(0, 20.0, 0.0, 30.0, 10.0)],
            vec![
                d(0, 0.95, 0.0, 0.0, 10.0, 9.0),
                d(0, 0.85, 20.0, 0.0, 30.0, 7.0),
                d(0, 0.55, 0.0, 0.0, 10.0, 10.0),
            ],
        ),
        sample(
            vec![t(0, 0.0, 0.0, 10.0, 10.0)],
            vec![d(0, 0.75, 50.0, 50.0, 60.0, 60.0), d(0, 0.65, 0.0, 0.0, 10.0, 6.0)],
        ),
        sample(
            vec![t(0, 0.0, 0.0, 10.0, 10.0), t(0, 20.0, 0.0, 30.0, 10.0)],
            vec![d(0, 0.35, 0.0, 0.0, 10.0, 8.0), d(0, 0.05, 20.0, 0.0, 30.0, 10.0)],
        ),
    ]
}

fn all_right(n: usize) -> Vec<Sample> {
    vec![sample(row_truths(n), row_dets(n, 0.8, 0.0))]
}

fn plan(conditions: &[(&str, &[u8], f32)]) -> BenchPlan {
    BenchPlan {
        conditions: conditions
            .iter()
            .map(|&(c, s, w)| BenchPlanCondition {
                condition: c.into(),
                severities: s.to_vec(),
                weight: w,
                why: None,
            })
            .collect(),
        rationale: None,
        designed_by: None,
    }
}

fn m(map50_95: f32) -> Map {
    Map { map50: map50_95 + 0.1, map50_95 }
}

#[test]
fn hand_worked_definitions_and_total_score() {
    let e = evaluate(&three_images(), 1, true, 0);

    // Accuracy: AP50 = (56 + 200/7) / 101; best_conf = 0.05 (P = 5/7, R = 1, F1 = 10/12).
    assert!(close(e.accuracy.map50, (56.0 + 200.0 / 7.0) / 101.0));
    assert!(close(e.accuracy.best_conf, 0.05) && close(e.accuracy.f1, 10.0 / 12.0));
    assert!(close(e.accuracy.precision, 5.0 / 7.0) && close(e.accuracy.recall, 1.0));

    // Self-labeling: < MIN_LABELS at >= 0.9 precision -> NotReady, axis 0, curve len 101.
    let sl = &e.self_labeling;
    assert_eq!((sl.threshold, sl.recall, sl.readiness, sl.labels), (None, 0.0, BenchReadiness::NotReady, 7));
    assert!(
        close(sl.precision, 5.0 / 7.0)
            && close(sl.mean_iou.unwrap(), 0.8)
            && close(sl.labels_per_image, 7.0 / 3.0)
    );
    assert_eq!(sl.curve.len(), 101);
    let at = |c: usize| sl.curve[c];
    assert_eq!((at(0).labels, at(5).labels, at(6).labels, at(75).labels, at(76).labels), (7, 7, 6, 3, 2));
    assert!(close(at(0).precision.unwrap(), 5.0 / 7.0) && close(at(0).recall, 1.0));
    assert!(close(at(36).precision.unwrap(), 0.6) && close(at(36).recall, 0.6));
    assert_eq!((at(100).labels, at(100).precision, at(100).recall, at(76).confidence), (0, None, 0.0, 0.76));

    // Calibration: 6 detections >= 0.1, ECE = 2.5 / 6.
    let c = e.calibration.as_ref().unwrap();
    assert!(close(c.ece, 2.5 / 6.0) && c.detections == 6);
    assert_eq!(c.bins.iter().map(|b| b.count).collect::<Vec<_>>(), [0, 0, 0, 1, 0, 1, 1, 1, 1, 1]);
    assert_eq!((c.bins[0].lo, c.bins[0].hi, c.bins[9].lo, c.bins[9].hi), (0.0, 0.1, 0.9, 1.0));
    assert_eq!((c.bins[0].confidence, c.bins[0].precision), (None, None));
    assert!(close(c.bins[7].confidence.unwrap(), 0.75) && c.bins[7].precision == Some(0.0));

    // Localization: 5 matches, mean IoU 0.8 -> axis 0.6.
    assert!(close(e.localization.mean_iou.unwrap(), 0.8) && e.localization.matches == 5);
    assert_eq!(e.localization.histogram, [0, 0, 1, 0, 1, 0, 1, 0, 1, 1]);
    assert!(close(localization_axis(&e.localization), 0.6));

    // Total score: scored with robustness, unscored without conditions, scored with no conditions.
    let a = e.accuracy.map50_95 as f64;
    let rob = BenchRobustness { retention: 0.688_889, conditions: vec![] };
    let sc = score(&e, Some(&rob), true);
    let want = 100.0 * (0.35 * a + 0.25 * 0.688_889 + 0.1 * (1.0 - 2.5 / 6.0) + 0.1 * 0.6);
    assert!((sc.total as f64 - want).abs() < 1e-4 && !sc.partial);
    assert_eq!(sc.axes.iter().map(|x| x.axis).collect::<Vec<_>>(), BenchAxis::ALL);
    assert_eq!(sc.axes.iter().map(|x| x.weight).collect::<Vec<_>>(), [0.35, 0.25, 0.2, 0.1, 0.1]);
    assert!(score(&e, Some(&rob), false).partial);
    assert!(!score(&e, None, true).partial && score(&e, None, false).partial);

    let eu = evaluate(&three_images(), 1, false, 0);
    assert_eq!(
        (&eu.calibration, eu.self_labeling.curve.len(), eu.self_labeling.curve[0].labels),
        (&None, 1, 7)
    );
    assert!(close(eu.localization.mean_iou.unwrap(), 0.8) && eu.localization.matches == 5);
    let su = score(&eu, None, true);
    let want_u = 100.0 * (0.35 * eu.accuracy.map50_95 as f64 + 0.1 * 0.6) / 0.65;
    assert!((su.total as f64 - want_u).abs() < 1e-4 && su.partial);
    assert_eq!((su.axes[1].value, su.axes[3].value), (None, None));
    let mut odd = three_images();
    odd[0].detections[0].score = f32::NAN;
    assert_eq!(evaluate(&odd, 1, false, 0), eu);

    // COCO size split: 10x10 at IoU 0.77 -> AP50 = AP75 = 1.0, AP50-95 = 0.6, small only.
    let single = [Sample {
        truths: vec![t(0, 0.0, 0.0, 10.0, 10.0)],
        detections: vec![d(0, 0.9, 0.0, 0.0, 10.0, 7.7)],
    }];
    let acc = evaluate(&single, 2, true, 0).accuracy;
    assert!(close(acc.map50, 1.0) && close(acc.map75, 1.0) && close(acc.map50_95, 0.6));
    assert!(close(acc.map_small.unwrap(), 0.6) && (acc.map_medium, acc.map_large) == (None, None));
    assert_eq!((acc.per_class.len(), acc.per_class[0].class, acc.per_class[0].truths), (1, 0, 1));
    assert!(close(acc.ci95[0], 0.6) && close(acc.ci95[1], 0.6));
    assert_eq!(map(&single, 2, true), Map { map50: acc.map50, map50_95: acc.map50_95 });
}

#[test]
fn self_labeling_support_and_calibration_boundaries() {
    // 9 right < MIN_LABELS -> NotReady; 10 right -> Ready (scored t* = 0.0, unscored None).
    for scored in [true, false] {
        let s9 = evaluate(&all_right(9), 1, scored, 0).self_labeling;
        assert_eq!(
            (s9.threshold, s9.recall, s9.readiness, s9.labels),
            (None, 0.0, BenchReadiness::NotReady, 9)
        );
        let s10 = evaluate(&all_right(10), 1, scored, 0).self_labeling;
        assert_eq!(
            (s10.threshold, s10.recall, s10.readiness, s10.labels),
            (scored.then_some(0.0), 1.0, BenchReadiness::Ready, 10)
        );
    }
    // Exact 0.9 precision on 10 labels -> Ready.
    let mut dets = row_dets(9, 0.8, 0.0);
    dets.push(d(0, 0.8, 500.0, 500.0, 510.0, 510.0));
    let sl = evaluate(&[Sample { truths: row_truths(10), detections: dets }], 1, true, 0).self_labeling;
    assert_eq!(
        (sl.threshold, sl.labels, sl.readiness, sl.curve[81].labels),
        (Some(0.0), 10, BenchReadiness::Ready, 0)
    );
    assert!(close(sl.precision, 0.9) && close(sl.recall, 0.9));
    // Scored contestant that never reaches 0.9 precision at any threshold -> NotReady.
    let mut low_dets = row_dets(10, 0.9, 0.0);
    low_dets.extend(row_dets(10, 0.9, 500.0));
    let low = evaluate(&[Sample { truths: row_truths(10), detections: low_dets }], 1, true, 0).self_labeling;
    assert_eq!(
        (low.threshold, low.recall, low.readiness, low.labels),
        (None, 0.0, BenchReadiness::NotReady, 20)
    );

    // Calibration floor boundaries & extremes.
    let one_gt = |dets| [Sample { truths: vec![t(0, 0.0, 0.0, 10.0, 10.0)], detections: dets }];
    let (hit, miss) = (|s| d(0, s, 0.0, 0.0, 10.0, 10.0), |s| d(0, s, 50.0, 50.0, 60.0, 60.0));
    let below = evaluate(&one_gt(vec![hit(0.09), miss(0.0)]), 1, true, 0);
    assert_eq!(below.calibration, None);
    assert!(score(&below, None, true).partial);

    let edge = evaluate(&one_gt(vec![hit(1.0), miss(0.1)]), 1, true, 0).calibration.unwrap();
    assert_eq!((edge.detections, edge.bins[1].count, edge.bins[9].count), (2, 1, 1));
    assert!(close(edge.ece, 0.05));

    for (dets, want_ece, want_axis) in [(vec![hit(0.5), miss(0.5)], 0.0, 1.0), (vec![miss(1.0)], 1.0, 0.0)] {
        let ev = evaluate(&one_gt(dets), 1, true, 0);
        assert!(close(ev.calibration.as_ref().unwrap().ece, want_ece));
        let sc = score(&ev, None, true);
        assert!(!sc.partial && close(sc.axes[3].value.unwrap(), want_axis));
    }
}

#[test]
fn empty_bad_inputs_matching_outcome_and_labels() {
    for samples in [vec![], vec![Sample::default(); 3]] {
        let e = evaluate(&samples, 4, true, 0);
        assert_eq!((e.accuracy.map50_95, e.accuracy.ci95, &e.calibration), (0.0, [0.0, 0.0], &None));
        assert_eq!((e.localization.mean_iou, e.localization.matches), (None, 0));
        assert_eq!(score(&e, None, true).total, 0.0);
    }

    // Malformed boxes/scores/classes are dropped identically across evaluate, map, outcome.
    let good = three_images();
    let mut bad = good.clone();
    bad[0].truths.extend([
        t(0, f32::NAN, 0.0, 10.0, 10.0),
        t(0, 0.0, 0.0, f32::INFINITY, 10.0),
        t(0, 10.0, 10.0, 0.0, 0.0),
        t(0, 5.0, 5.0, 5.0, 9.0),
        t(7, 0.0, 0.0, 10.0, 10.0),
    ]);
    bad[1].detections.extend([
        d(0, f32::NAN, 0.0, 0.0, 10.0, 10.0),
        d(0, f32::INFINITY, 0.0, 0.0, 10.0, 10.0),
        d(0, 0.9, f32::NEG_INFINITY, 0.0, 10.0, 10.0),
        d(0, 0.9, 10.0, 0.0, 0.0, 10.0),
        d(0, 0.9, 0.0, 0.0, 0.0, 0.0),
        d(3, 0.9, 0.0, 0.0, 10.0, 10.0),
    ]);
    assert_eq!(
        (evaluate(&bad, 1, true, 0), map(&bad, 1, true)),
        (evaluate(&good, 1, true, 0), map(&good, 1, true))
    );
    assert_eq!(
        (outcome(&bad[1], 1, true, 0.0), evaluate(&good, 0, true, 0).accuracy.map50_95),
        (outcome(&good[1], 1, true, 0.0), 0.0)
    );

    // Per-class matching & IoU 0.5 boundary.
    let cls = sample(
        vec![t(0, 0.0, 0.0, 10.0, 10.0), t(1, 20.0, 0.0, 30.0, 10.0)],
        vec![d(1, 0.9, 0.0, 0.0, 10.0, 10.0), d(1, 0.8, 20.0, 0.0, 30.0, 10.0)],
    );
    let oc = outcome(&cls, 2, true, 0.0);
    assert_eq!((oc.missed, oc.wrong), (1, 1));
    let at_h = |h| {
        outcome(&sample(vec![t(0, 0.0, 0.0, 10.0, 10.0)], vec![d(0, 1.0, 0.0, 0.0, 10.0, h)]), 1, true, 0.0)
            .wrong
    };
    assert_eq!((at_h(5.0), at_h(4.0)), (0, 1));

    // Outcome & labels thresholds, clamping, tie order, NaN threshold, `-0.0` canonicalization.
    let s0 = &good[0];
    let o = outcome(s0, 1, true, 0.5);
    assert_eq!((o.missed, o.wrong, o.detections.len()), (0, 1, 3));
    assert_eq!((outcome(s0, 1, true, 0.9).missed, outcome(s0, 1, false, 1.0).detections.len()), (1, 3));
    assert_eq!(
        labels(&s0.detections, 1, true, 0.8),
        vec![t(0, 0.0, 0.0, 10.0, 9.0), t(0, 20.0, 0.0, 30.0, 7.0)]
    );
    assert_eq!(labels(&s0.detections, 1, false, 0.99).len(), 3);

    let ties = sample(
        vec![t(0, 0.0, 0.0, 10.0, 10.0)],
        vec![
            d(0, 0.5, 0.0, 0.0, 10.0, 10.0),
            d(0, 0.5, 20.0, 0.0, 30.0, 10.0),
            d(0, 0.5, 40.0, 0.0, 50.0, 10.0),
        ],
    );
    assert_eq!(
        outcome(&ties, 1, true, 0.5).detections.iter().map(|b| b.x1).collect::<Vec<_>>(),
        [0.0, 20.0, 40.0]
    );
    assert_eq!(outcome(&ties, 1, true, f32::NAN).detections.len(), 0);
    assert!(labels(&ties.detections, 1, true, 1.01).is_empty());
    assert_eq!(outcome(&ties, 0, true, 0.0), Outcome { detections: vec![], missed: 0, wrong: 0 });
    let clamp_s = sample(vec![], vec![d(0, 7.0, 0.0, 0.0, 1.0, 1.0), d(0, -2.0, 0.0, 0.0, 1.0, 1.0)]);
    assert_eq!(
        outcome(&clamp_s, 1, true, 0.0).detections.iter().map(|d| d.score).collect::<Vec<_>>(),
        [1.0, 0.0]
    );

    let neg0 = sample(
        vec![t(0, 0.0, 0.0, 10.0, 10.0)],
        vec![d(0, -0.0, 0.0, 0.0, 10.0, 10.0), d(0, 0.0, 20.0, 0.0, 30.0, 10.0)],
    );
    let pos0 =
        sample(neg0.truths.clone(), vec![d(0, 0.0, 0.0, 0.0, 10.0, 10.0), d(0, 0.0, 20.0, 0.0, 30.0, 10.0)]);
    assert!(outcome(&neg0, 1, true, 0.0).detections.iter().all(|b| b.score.to_bits() == 0.0f32.to_bits()));
    assert_eq!(evaluate(&[neg0], 1, true, 7), evaluate(&[pos0], 1, true, 7));
}

#[test]
fn robustness_retention_and_edge_cases() {
    let p = plan(&[("haze", &[1, 3], 2.0), ("jpeg", &[1, 3, 5], 1.0), ("distance", &[1], 1.0)]);
    let runs = [
        (Condition::Jpeg, 5, m(0.1)),
        (Condition::Haze, 3, m(0.3)),
        (Condition::Haze, 1, m(0.45)),
        (Condition::Jpeg, 1, m(0.6)),
        (Condition::Jpeg, 3, m(0.25)),
        (Condition::Defocus, 1, m(0.2)),
    ];
    let r = robustness(0.5, &p, &runs).unwrap();
    assert!(close(r.retention, (1.5 + 1.7 / 3.0) / 3.0));
    assert_eq!(r.conditions.iter().map(|c| c.condition.as_str()).collect::<Vec<_>>(), ["haze", "jpeg"]);
    assert!(close(r.conditions[0].retention, 0.75) && close(r.conditions[1].points[0].retention, 1.0));
    assert!(close(robustness(0.5, &p, &runs[..4]).unwrap().retention, 0.75));
    assert_eq!((robustness(0.5, &p, &runs[5..]), robustness(0.5, &plan(&[]), &runs)), (None, None));
    assert_eq!(robustness(0.0, &p, &runs).unwrap().retention, 0.0);

    // Unsorted severities, unknown/empty plan entries, duplicate first-wins, non-positive/NaN weights & maps.
    let ep = plan(&[
        ("unknown", &[1], 1.0),
        ("haze", &[5, 1], 2.0),
        ("jpeg", &[], 1.0),
        ("defocus", &[2], 0.0),
        ("distance", &[1], -3.0),
        ("occlusion", &[1], f32::NAN),
    ]);
    let eruns = [
        (Condition::Haze, 1, m(0.4)),
        (Condition::Haze, 1, m(0.05)),
        (Condition::Haze, 5, m(0.2)),
        (Condition::Defocus, 2, m(0.5)),
        (Condition::Distance, 1, m(0.5)),
        (Condition::Occlusion, 1, m(0.5)),
    ];
    let er = robustness(0.5, &ep, &eruns).unwrap();
    assert_eq!(er.conditions[0].points.iter().map(|pt| pt.severity).collect::<Vec<_>>(), [1, 5]);
    assert!(close(er.retention, 0.6));
    assert_eq!(
        robustness(0.5, &plan(&[("defocus", &[2], 0.0), ("distance", &[1], f32::INFINITY)]), &eruns)
            .unwrap()
            .retention,
        0.0
    );
    for bad_clean in [f32::NAN, f32::INFINITY, -0.5] {
        assert_eq!(robustness(bad_clean, &plan(&[("haze", &[1], 1.0)]), &eruns).unwrap().retention, 0.0);
    }
    let bad_runs = [
        (Condition::Haze, 1, Map { map50: f32::NAN, map50_95: f32::NAN }),
        (Condition::Haze, 2, Map { map50: f32::INFINITY, map50_95: f32::INFINITY }),
        (Condition::Haze, 3, Map { map50: 0.5, map50_95: -0.2 }),
    ];
    let rb = robustness(0.5, &plan(&[("haze", &[1, 2, 3], f32::NAN)]), &bad_runs).unwrap();
    assert_eq!((rb.retention, rb.conditions[0].weight), (0.0, 0.0));
    assert!(
        rb.conditions[0]
            .points
            .iter()
            .all(|pt| pt.retention == 0.0 && pt.map50.is_finite() && pt.map50_95.is_finite())
    );

    // Non-finite sanitization in localization_axis and score.
    let loc = |mean_iou: Option<f32>| {
        localization_axis(&BenchLocalization { mean_iou, matches: 1, histogram: vec![] })
    };
    for (v, want) in
        [(None, 0.0), (Some(f32::NAN), 0.0), (Some(f32::INFINITY), 0.0), (Some(0.4), 0.0), (Some(1.2), 1.0)]
    {
        assert_eq!(loc(v), want);
    }
    assert!(close(loc(Some(0.75)), 0.5));
    let mut ev = evaluate(&three_images(), 1, true, 0);
    (ev.accuracy.map50_95, ev.self_labeling.recall, ev.localization.mean_iou) =
        (f32::NAN, f32::INFINITY, Some(f32::NAN));
    ev.calibration.as_mut().unwrap().ece = f32::NEG_INFINITY;
    let sc = score(&ev, Some(&BenchRobustness { retention: 1.5, conditions: vec![] }), true);
    assert!(sc.total.is_finite() && (0.0..=100.0).contains(&sc.total));
    assert_eq!(
        sc.axes.iter().map(|a| a.value).collect::<Vec<_>>(),
        [Some(0.0), Some(1.0), Some(0.0), Some(0.0), Some(0.0)]
    );
}

fn naive_bootstrap(images: &[Prepared], num_classes: usize, seed: u64, measured: f32) -> [f32; 2] {
    let n = images.len();
    if n == 0 {
        return [0.0; 2];
    }
    let mut maps: Vec<f32> = (0..BOOTSTRAP_RESAMPLES)
        .into_par_iter()
        .map(|r| {
            let mut rng = folo_core::rng::Rng::seed(crate::pixels::mix(seed ^ BOOTSTRAP_STREAM, r as u64));
            let mut ev = Evaluator::new(num_classes);
            for _ in 0..n {
                let p = &images[rng.below(n as u64) as usize];
                ev.add_image(&p.dets, &p.truths);
            }
            ev.compute().map50_95
        })
        .collect();
    maps.sort_by(f32::total_cmp);
    let mean = maps.iter().map(|&m| m as f64).sum::<f64>() / maps.len() as f64;
    let shift = measured as f64 - mean;
    let at = |q: f64| (percentile(&maps, q) as f64 + shift).clamp(0.0, 1.0) as f32;
    [at(0.025).min(measured), at(0.975).max(measured)]
}

#[track_caller]
fn assert_bootstrap_exact(label: &str, samples: &[Sample], num_classes: usize, scored: bool, seed: u64) {
    let images = prepare_all(samples, num_classes, scored);
    let rep = report(images.par_iter(), num_classes);
    let fast = bootstrap(&images, num_classes, seed, rep.map50_95);
    let want = naive_bootstrap(&images, num_classes, seed, rep.map50_95);
    assert_eq!(
        (fast[0].to_bits(), fast[1].to_bits()),
        (want[0].to_bits(), want[1].to_bits()),
        "{label}: {fast:?} vs {want:?}"
    );
}

fn random_samples(n: usize, classes: u64, seed: u64) -> Vec<Sample> {
    let mut rng = folo_core::rng::Rng::seed(seed);
    (0..n)
        .map(|i| {
            let truths: Vec<BBox> = (0..if i % 7 == 0 { 0 } else { 4 })
                .map(|_| {
                    let (x, y) = (rng.uniform(0.0, 200.0), rng.uniform(0.0, 200.0));
                    t(
                        rng.below(classes) as u32,
                        x,
                        y,
                        x + rng.uniform(10.0, 40.0),
                        y + rng.uniform(10.0, 40.0),
                    )
                })
                .collect();
            let mut detections = Vec::new();
            for gt in &truths {
                if rng.bernoulli(0.75) {
                    let score = rng.uniform(0.15, 0.99);
                    let mut j = |v: f32| v + rng.uniform(-3.0, 3.0);
                    detections.push(d(gt.class, score, j(gt.x1), j(gt.y1), j(gt.x2), j(gt.y2)));
                }
            }
            detections.extend((0..8).map(|_| {
                let (x, y) = (rng.uniform(0.0, 200.0), rng.uniform(0.0, 200.0));
                d(rng.below(classes) as u32, rng.uniform(0.01, 0.8), x, y, x + 20.0, y + 20.0)
            }));
            sample(truths, detections)
        })
        .collect()
}

#[test]
fn bootstrap_preserves_draw_order_at_the_last_matching_score() {
    // A draw can put the last image's false positive ahead of either match at 0.5. The two tied
    // detections in the second image must stay in input order even when that image repeats.
    let gt = t(0, 0.0, 0.0, 10.0, 10.0);
    let hit = d(0, 0.5, 0.0, 0.0, 10.0, 10.0);
    let miss = d(0, 0.5, 20.0, 20.0, 30.0, 30.0);
    let images = [
        sample(vec![gt], vec![BenchDetection { score: 0.9, ..hit }]),
        sample(vec![gt], vec![miss, hit]),
        Sample::default(),
        sample(vec![gt], vec![BenchDetection { x2: 7.0, ..hit }]),
        sample(vec![], vec![miss, BenchDetection { score: 0.1, ..miss }]),
    ];
    assert_bootstrap_exact("last matching score", &images, 1, true, 123);
}

#[test]
fn bootstrap_uses_the_sort_order_for_signed_zero_groups() {
    let gt = t(0, 0.0, 0.0, 10.0, 10.0);
    let hit = d(0, 0.0, 0.0, 0.0, 10.0, 10.0);
    let miss = d(0, 0.0, 20.0, 20.0, 30.0, 30.0);
    let samples: Vec<_> =
        (0..8).map(|i| sample(vec![gt], if i < 4 { vec![hit, miss] } else { vec![miss, hit] })).collect();
    let mut images = prepare_all(&samples, 1, true);
    // Preparation normalizes both zeros. Exercise the ranker independently of that guarantee:
    // total_cmp separates each image's two detections into different score groups.
    for image in &mut images {
        image.dets[1].score = -0.0;
    }
    let measured = report(images.par_iter(), 1).map50_95;
    let actual = bootstrap(&images, 1, 123, measured);
    let expected = naive_bootstrap(&images, 1, 123, measured);
    assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
}

#[test]
fn bootstrap_matches_the_evaluator_with_many_hits_per_class() {
    // About 150 matches of one class: several blocks of hits and a shorter last one in every resample.
    let samples = random_samples(60, 1, 7);
    let mut tied = samples.clone();
    for det in tied.iter_mut().flat_map(|s| &mut s.detections) {
        det.score = (det.score * 20.0).round() / 20.0;
    }
    assert_bootstrap_exact("scored", &samples, 1, true, 5);
    assert_bootstrap_exact("tied", &tied, 1, true, 5);
    assert_bootstrap_exact("unscored", &samples, 1, false, 5);
}

#[test]
fn bootstrap_bracketing_and_bit_exact_parity() {
    // Seeded interval brackets estimate + rare hard class + percentile check.
    let s: Vec<Sample> = (0..20)
        .map(|i| Sample {
            truths: vec![t(0, 0.0, 0.0, 10.0, 10.0)],
            detections: if i < 10 {
                vec![d(0, 0.5 + i as f32 * 0.01, 0.0, 0.0, 10.0, 10.0 - i as f32 * 0.5)]
            } else {
                vec![]
            },
        })
        .collect();
    let a = evaluate(&s, 1, true, 3).accuracy;
    assert!(a.ci95[0] < a.map50_95 && a.map50_95 < a.ci95[1] && a.ci95[0] > 0.1 && a.ci95[1] < 0.9);
    assert_eq!(evaluate(&s, 1, true, 3).accuracy.ci95, a.ci95);
    assert_ne!(evaluate(&s, 1, true, 4).accuracy.ci95, a.ci95);
    let mut rare = s.clone();
    rare[19].truths.push(t(1, 20.0, 20.0, 30.0, 30.0));
    let ar = evaluate(&rare, 2, true, 3).accuracy;
    assert!(ar.ci95[0] <= ar.map50_95 && ar.map50_95 <= ar.ci95[1] && (0.0..=1.0).contains(&ar.ci95[0]));
    let v: Vec<f32> = (0..200).map(|i| i as f32).collect();
    assert!((percentile(&v, 0.025) - 4.975).abs() < 1e-4 && (percentile(&v, 0.975) - 194.025).abs() < 1e-3);

    // Scored, tied-scores, unscored, maxDets>100, rare class, and non-monotonic TP bitmask parity.
    let mut scored_samples = random_samples(32, 5, 99);
    scored_samples[3].truths.push(t(5, 10.0, 10.0, 30.0, 30.0));
    for k in 0..115 {
        scored_samples[1].detections.push(d(0, 0.01 + k as f32 * 0.005, 5.0, 5.0, 15.0, 15.0));
    }
    let mut tied = scored_samples.clone();
    for sm in &mut tied {
        for det in &mut sm.detections {
            det.score = (det.score * 5.0).round() / 5.0;
        }
    }
    for (label, sm, scored) in
        [("scored", &scored_samples, true), ("tied", &tied, true), ("unscored", &scored_samples, false)]
    {
        assert_bootstrap_exact(label, sm, 6, scored, 42);
    }

    let sparse = [
        Sample {
            truths: vec![t(0, 0.0, 0.0, 10.0, 10.0), t(1, 0.0, 0.0, 10.0, 10.0), t(2, 0.0, 0.0, 10.0, 10.0)],
            detections: vec![
                d(0, 0.9, 50.0, 50.0, 60.0, 60.0),
                d(1, 0.8, 0.0, 0.0, 10.0, 5.1),
                d(2, 0.95, 0.0, 0.0, 10.0, 5.2),
                d(2, 0.85, 0.0, 0.0, 10.0, 8.0),
            ],
        },
        Sample {
            truths: vec![t(0, 10.0, 10.0, 20.0, 20.0), t(2, 0.0, 0.0, 10.0, 10.0)],
            detections: vec![
                d(0, 0.7, 80.0, 80.0, 90.0, 90.0),
                d(2, 0.9, 80.0, 80.0, 90.0, 90.0),
                d(2, 0.5, 0.0, 0.0, 10.0, 9.5),
            ],
        },
    ];
    for scored in [true, false] {
        assert_bootstrap_exact(&format!("sparse={scored}"), &sparse, 3, scored, 1234);
    }
}

#[test]
fn match_image_parallel_coco_and_bins_match_reference() {
    fn naive_match(dets: &[Detection], truths: &[Truth]) -> (Vec<Option<f64>>, usize) {
        let mut order: Vec<usize> = (0..dets.len()).collect();
        order.sort_by(|&a, &b| {
            dets[a].class.cmp(&dets[b].class).then(dets[b].score.total_cmp(&dets[a].score))
        });
        let (mut taken, mut out, mut matched) = (vec![false; truths.len()], vec![None; dets.len()], 0);
        for &di in &order {
            let (mut best, mut m) = (MATCH_IOU, None);
            let da = box_area_f64(&dets[di].bbox);
            for (g, gt) in truths.iter().enumerate() {
                if !taken[g] && gt.class == dets[di].class {
                    let v = iou_with_areas(&dets[di].bbox, da, &gt.bbox, box_area_f64(&gt.bbox));
                    if v >= best {
                        (best, m) = (v, Some(g));
                    }
                }
            }
            if let Some(g) = m {
                taken[g] = true;
                matched += 1;
                out[di] = Some(best);
            }
        }
        (out, matched)
    }

    let images = prepare_all(&random_samples(130, 10, 123), 10, true);
    for (i, p) in images.iter().enumerate() {
        assert_eq!(match_image(&p.dets, &p.truths), naive_match(&p.dets, &p.truths), "img {i}");
    }
    let mut seq = CocoEval::new(10);
    for (i, p) in images.iter().enumerate() {
        let truths: Vec<CocoTruth> = p.truths.iter().map(|t| CocoTruth::from_box(t.bbox, t.class)).collect();
        seq.add_image(i as u64, &p.dets, &truths);
    }
    assert_eq!(
        coco_report(&images, 10).as_array().map(f64::to_bits),
        seq.compute().as_array().map(f64::to_bits)
    );

    let linear_conf = |s: f32| (1..BINS).filter(|&k| s >= k as f32 / BINS as f32).count();
    let linear_iou = |v: f64| (1..BINS).filter(|&k| v >= (50 + 5 * k) as f64 / 100.0).count();
    for k in 0..=BINS {
        let c = k as f32 / BINS as f32;
        for s in [c.next_down(), c, c.next_up()] {
            assert_eq!(conf_bin(s), linear_conf(s));
        }
        let v = (50 + 5 * k) as f64 / 100.0;
        for u in [v.next_down(), v, v.next_up()] {
            assert_eq!(iou_bin(u), linear_iou(u));
        }
    }
    for s in [-1.0f32, -0.0, 0.0, 1.0, 2.0, f32::NAN] {
        assert_eq!(conf_bin(s), linear_conf(s));
    }
    for v in [-1.0f64, 0.0, 0.499999, 0.5, 1.0, 1.5, f64::NAN] {
        assert_eq!(iou_bin(v), linear_iou(v));
    }
}
