//! Evaluator against hand-computed answers. See `docs/METRICS.md` for the method.

mod common;

use common::{det, truth as gt};
use folo_vision::Detection;
use folo_vision::metrics::{EvalConfig, Evaluator, Truth};

const AP_TP_FP_TP: f64 = (51.0 + 50.0 * 2.0 / 3.0) / 101.0;

fn close(a: f32, b: f64) -> bool {
    (a as f64 - b).abs() < 1e-6
}

fn eval_one(nc: usize, preds: &[Detection], truths: &[Truth]) -> folo_vision::EvalReport {
    let mut ev = Evaluator::new(nc);
    ev.add_image(preds, truths);
    ev.compute()
}

#[test]
fn tp_fp_tp_single_image() {
    let r = eval_one(
        1,
        &[det(0., 0., 10., 10., 0.9, 0), det(50., 50., 60., 60., 0.8, 0), det(20., 20., 30., 30., 0.7, 0)],
        &[gt(0., 0., 10., 10., 0), gt(20., 20., 30., 30., 0)],
    );
    assert!(close(r.map50, AP_TP_FP_TP) && close(r.map50_95, AP_TP_FP_TP));
    assert!(
        close(r.best_conf, 0.7) && close(r.precision, 2.0 / 3.0) && close(r.recall, 1.0) && close(r.f1, 0.8)
    );
    assert_eq!(
        (r.num_images, r.num_truths, r.num_preds, r.per_class.len(), r.per_class[0].truths),
        (1, 2, 3, 1, 2)
    );
    let c = &r.curves.per_class[0];
    assert_eq!((c.pr.len(), r.curves.recall.len(), r.curves.confidence.len()), (101, 101, 101));
    assert!(close(c.pr[50], 1.0) && close(c.pr[51], 2.0 / 3.0) && close(c.pr[100], 2.0 / 3.0));
    assert!(
        close(c.precision[80], 0.5)
            && close(c.recall[80], 0.5)
            && close(c.precision[100], 0.0)
            && close(c.recall[100], 0.0)
    );
}

#[test]
fn iou_thresholds_are_inclusive() {
    let r = eval_one(1, &[det(0., 0., 6., 10., 0.5, 0)], &[gt(0., 0., 10., 10., 0)]);
    assert!(close(r.map50, 1.0) && close(r.map50_95, 0.3));
    assert!(close(r.per_class[0].ap[2], 1.0) && close(r.per_class[0].ap[3], 0.0));
    assert!(close(r.map_per_iou[2], 1.0) && close(r.map_per_iou[3], 0.0));
}

#[test]
fn no_predictions() {
    let r = eval_one(2, &[], &[gt(0., 0., 10., 10., 0), gt(5., 5., 10., 10., 1)]);
    assert_eq!(
        (r.map50, r.map50_95, r.precision, r.recall, r.f1, r.per_class.len()),
        (0.0, 0.0, 0.0, 0.0, 0.0, 2)
    );
    assert_eq!(r.confusion.matrix[2], vec![1, 1, 0]);
}

#[test]
fn no_ground_truth() {
    let mut ev = Evaluator::new(2);
    ev.add_image(&[det(0., 0., 10., 10., 0.9, 1)], &[]);
    ev.add_image(&[], &[]);
    let r = ev.compute();
    assert_eq!((r.map50, r.map50_95, r.precision, r.recall, r.num_images), (0.0, 0.0, 0.0, 0.0, 2));
    assert!(
        r.per_class.is_empty() && r.curves.per_class.is_empty() && r.confusion.matrix[1] == vec![0, 0, 1]
    );
    let r3 = Evaluator::new(3).compute();
    assert!(r3.map50 == 0.0 && r3.confusion.matrix.len() == 4);
    assert_eq!(Evaluator::new(0).compute().confusion.matrix, vec![vec![0]]);
}

#[test]
fn all_false_positives() {
    let r = eval_one(
        1,
        &[det(100., 100., 110., 110., 0.9, 0), det(200., 200., 210., 210., 0.3, 0)],
        &[gt(0., 0., 10., 10., 0)],
    );
    assert_eq!((r.map50, r.map50_95, r.precision, r.recall), (0.0, 0.0, 0.0, 0.0));
}

#[test]
fn wrong_class_is_false_positive() {
    let r = eval_one(2, &[det(0., 0., 10., 10., 0.9, 1)], &[gt(0., 0., 10., 10., 0)]);
    assert!(
        r.map50 == 0.0
            && r.per_class.iter().map(|c| c.class).collect::<Vec<_>>() == vec![0]
            && r.confusion.matrix[1][0] == 1
    );
}

#[test]
fn duplicate_predictions() {
    let r = eval_one(
        1,
        &[det(0., 0., 10., 10., 0.9, 0), det(0., 0., 10., 10., 0.8, 0)],
        &[gt(0., 0., 10., 10., 0)],
    );
    assert!(close(r.map50, 1.0));
    let r = eval_one(
        1,
        &[det(0., 0., 52., 100., 0.9, 0), det(0., 0., 100., 100., 0.8, 0)],
        &[gt(0., 0., 100., 100., 0)],
    );
    assert!(close(r.map50, 1.0) && close(r.map50_95, 0.55));
}

#[test]
fn greedy_match_prefers_best_unmatched_iou() {
    let r = eval_one(
        1,
        &[det(0., 0., 10., 10., 0.9, 0), det(4., 0., 14., 10., 0.8, 0)],
        &[gt(5., 0., 15., 10., 0), gt(0., 0., 10., 10., 0)],
    );
    assert!(close(r.map50, 1.0));
    for (t, &v) in r.per_class[0].ap.iter().enumerate() {
        assert!(close(v, if t <= 6 { 1.0 } else { 51.0 / 101.0 }));
    }
}

#[test]
fn two_classes_and_images_average() {
    let img0 = (
        &[det(0., 0., 10., 10., 0.9, 0), det(50., 50., 60., 60., 0.8, 0)][..],
        &[gt(0., 0., 10., 10., 0)][..],
    );
    let img1 =
        (&[det(20., 20., 30., 30., 0.7, 0)][..], &[gt(20., 20., 30., 30., 0), gt(0., 0., 5., 5., 1)][..]);
    let mut ev = Evaluator::new(2);
    ev.add_image(img0.0, img0.1);
    ev.add_image(img1.0, img1.1);
    let r = ev.compute();
    assert!(
        close(r.map50, AP_TP_FP_TP / 2.0)
            && r.per_class.len() == 2
            && close(r.per_class[0].map50, AP_TP_FP_TP)
            && r.per_class[1].map50 == 0.0
    );

    let (mut a, mut b) = (Evaluator::new(2), Evaluator::new(2));
    a.add_image(img0.0, img0.1);
    b.add_image(img1.0, img1.1);
    a.merge(b);
    assert_eq!(a.compute(), r);
}

#[test]
fn score_ties_follow_image_order() {
    let fp = (&[det(50., 50., 60., 60., 0.5, 0)][..], &[][..]);
    let tp = (&[det(0., 0., 10., 10., 0.5, 0)][..], &[gt(0., 0., 10., 10., 0)][..]);
    for (first, second, want) in [(fp, tp, 0.5), (tp, fp, 1.0)] {
        let mut ev = Evaluator::new(1);
        ev.add_image(first.0, first.1);
        ev.add_image(second.0, second.1);
        assert!(close(ev.compute().map50, want));
    }
}

#[test]
fn max_dets_per_class_cap() {
    let mut preds: Vec<Detection> =
        (0..100).map(|i| det(100. + i as f32, 100., 105. + i as f32, 105., 0.9, 0)).collect();
    preds.push(det(0., 0., 10., 10., 0.1, 0));
    let truths = [gt(0., 0., 10., 10., 0)];
    let r = eval_one(1, &preds, &truths);
    assert_eq!((r.map50, r.num_preds), (0.0, 100));
    let mut ev = Evaluator::with_config(1, EvalConfig { max_dets_per_class: None, ..Default::default() });
    ev.add_image(&preds, &truths);
    assert!(close(ev.compute().map50, 1.0 / 101.0));
}

#[test]
fn coco_compatible_area_range() {
    let truths = [gt(0., 0., 100000., 100001., 0), gt(0., 0., 99990., 100000., 0)];
    let big = det(0., 0., 100000., 100000., 0.9, 0);
    let preds = [big, Detection { score: 0.8, ..big }, det(10., 10., 5., 20., 0.85, 0)];
    let mut ev = Evaluator::with_config(1, EvalConfig::coco());
    ev.add_image(&preds, &truths);
    let r = ev.compute();
    assert!(
        close(r.map50_95, 1.0)
            && r.per_class[0].truths == 1
            && close(r.precision, 1.0)
            && close(r.recall, 1.0)
    );

    let mut ev2 = Evaluator::with_config(2, EvalConfig::coco());
    ev2.add_image(&[det(0., 0., 10., 10., 0.9, 1)], &[gt(0., 0., 1e6, 1e6, 1), gt(0., 0., 10., 10., 0)]);
    assert_eq!(ev2.compute().per_class.iter().map(|c| c.class).collect::<Vec<_>>(), vec![0]);
    assert!(close(eval_one(1, &preds, &truths).map50_95, AP_TP_FP_TP));
}

#[test]
fn confusion_matrix() {
    let r = eval_one(
        2,
        &[
            det(0., 0., 10., 10., 0.9, 0),
            det(20., 0., 30., 10., 0.8, 0),
            det(40., 0., 50., 10., 0.5, 1),
            det(0., 0., 10., 10., 0.1, 1),
            det(0.5, 0.5, 10.5, 10.5, 0.4, 0),
        ],
        &[gt(0., 0., 10., 10., 0), gt(20., 0., 30., 10., 1), gt(60., 0., 70., 10., 1)],
    );
    assert_eq!(r.confusion.matrix, vec![vec![1, 1, 1], vec![0, 0, 1], vec![0, 1, 0]]);
}

#[test]
fn report_serialises_with_api_field_names() {
    let v = serde_json::to_value(eval_one(1, &[det(0., 0., 10., 10., 0.9, 0)], &[gt(0., 0., 10., 10., 0)]))
        .unwrap();
    for k in ["map50", "map50_95", "precision", "recall", "per_class"] {
        assert!(v.get(k).is_some(), "missing {k}");
    }
    for k in ["class", "map50", "map50_95", "precision", "recall"] {
        assert!(v["per_class"][0].get(k).is_some(), "missing per_class.{k}");
    }
    assert_eq!(serde_json::from_value::<folo_vision::EvalReport>(v).unwrap().per_class[0].class, 0);
}

#[test]
fn random_perfect_and_shuffled_predictions() {
    let mut rng = common::Rng::new(3);
    let (mut perfect, mut noisy) = (Evaluator::new(5), Evaluator::new(5));
    for _ in 0..50 {
        let truths: Vec<Truth> = (0..rng.below(8))
            .map(|_| Truth { bbox: rng.bbox(640.0, 10.0, 200.0), class: rng.below(5) as u32 })
            .collect();
        let preds: Vec<Detection> = truths
            .iter()
            .rev()
            .map(|t| Detection { bbox: t.bbox, score: 0.5 + 0.5 * rng.f32(), class: t.class })
            .collect();
        perfect.add_image(&preds, &truths);
        let mut preds: Vec<Detection> = truths
            .iter()
            .map(|t| Detection { bbox: rng.jitter(&t.bbox, 0.15), score: rng.f32(), class: t.class })
            .collect();
        preds.extend((0..rng.below(5)).map(|_| Detection {
            bbox: rng.bbox(640.0, 10.0, 200.0),
            score: rng.f32(),
            class: rng.below(5) as u32,
        }));
        noisy.add_image(&preds, &truths);
    }
    let r = perfect.compute();
    assert!(close(r.map50, 1.0) && close(r.map50_95, 1.0) && close(r.precision, 1.0) && close(r.recall, 1.0));
    let r = noisy.compute();
    assert!([r.map50, r.map50_95, r.precision, r.recall, r.f1].iter().all(|v| (0.0..=1.0).contains(v)));
    assert!(r.map50 >= r.map50_95 && r.map50 > 0.3);
}

#[test]
fn partial_nan_boxes_never_match_in_evaluator_or_confusion_matrix() {
    let r = eval_one(
        2,
        &[
            det(1.0, 1.0, 9.0, f32::NAN, 0.99, 0),
            det(f32::NAN, 0.0, 10.0, 10.0, 0.95, 0),
            det(0.0, f32::INFINITY, 10.0, 10.0, 0.90, 0),
        ],
        &[gt(0.0, 0.0, 10.0, 10.0, 0)],
    );
    assert_eq!(
        (r.map50, r.map50_95, r.confusion.matrix[0][0], r.confusion.matrix[0][2], r.confusion.matrix[2][0]),
        (0.0, 0.0, 0, 3, 1)
    );
}
