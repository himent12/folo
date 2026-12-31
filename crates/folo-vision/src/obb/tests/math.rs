//! Geometry, ProbIoU and rotated NMS.

use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{DType, Tensor};
use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI};
use std::f64::consts::FRAC_1_SQRT_2;

use super::random_boxes;
use crate::boxes::{Xyxy, box_iou};
use crate::obb::probiou::{probiou_f64, probiou_grad};
use crate::obb::*;

const fn b(cx: f32, cy: f32, w: f32, h: f32, angle: f32) -> ObbBox {
    ObbBox::new(cx, cy, w, h, angle)
}

/// Two boxes with their ProbIoU (Ultralytics' formula) and exact IoU, both computed outside this crate: the first by a
/// line-by-line Python transcription, the second by integrating the overlap over 200,000 scanlines.
const REFERENCE: [(ObbBox, ObbBox, f64, f64); 7] = [
    (b(50., 50., 40., 20., 0.3), b(50., 50., 40., 20., 0.3), 0.999612705, 1.0),
    (b(50., 50., 40., 20., 0.3), b(55., 48., 36., 24., 0.5), 0.732611419, 0.605790),
    (b(100., 80., 60., 10., -0.6), b(104., 82., 50., 12., 1.0), 0.210353856, 0.111164),
    (b(30., 30., 20., 20., 0.0), b(30., 30., 20., 20., FRAC_PI_4), 0.999612716, FRAC_1_SQRT_2),
    (b(10., 10., 8., 4., 2.0), b(40., 60., 30., 12., 0.1), -0.00000005, 0.0),
    (b(64., 64., 100., 8., 0.7), b(60., 60., 90., 10., 0.75), 0.768756289, 0.667378),
    (b(200.5, 120.25, 33., 57., 1.2), b(210., 110., 57., 33., -0.4), 0.660489430, 0.468793),
];

fn wide(b: &ObbBox) -> [f64; 5] {
    b.to_array().map(f64::from)
}

#[test]
fn iou_and_probiou_match_the_reference_values() {
    for (p, q, prob, iou) in REFERENCE {
        assert!((probiou_f64(wide(&p), wide(&q)) - prob).abs() < 1e-6, "probiou of {p:?} and {q:?}");
        assert!((rotated_iou(&p, &q) as f64 - iou).abs() < 2e-5, "iou of {p:?} and {q:?}");
        assert!((rotated_iou(&p, &q) - rotated_iou(&q, &p)).abs() < 1e-6);
        assert!((probiou(&p, &q) - probiou(&q, &p)).abs() < 1e-6);
    }
}

#[test]
fn iou_does_not_depend_on_how_a_rectangle_is_described() {
    let mut rng = Rng::seed(3);
    let (xs, ys) = (random_boxes(40, 80.0, &mut rng), random_boxes(40, 80.0, &mut rng));
    let all = rotated_iou_matrix(&xs, &ys);
    for (i, x) in xs.iter().enumerate() {
        let turned = b(x.cx, x.cy, x.h, x.w, x.angle + FRAC_PI_2);
        for (j, y) in ys.iter().enumerate() {
            let iou = all[i * ys.len() + j];
            assert_eq!(iou, rotated_iou(x, y));
            for same in [turned, x.canonical(), x.long_edge(), b(x.cx, x.cy, x.w, x.h, x.angle + PI)] {
                assert!((rotated_iou(&same, y) - iou).abs() < 1e-4, "{same:?} and {y:?}");
                assert!((probiou(&same, y) - probiou(x, y)).abs() < 1e-3);
            }
            let (r, s) = (RotatedRect::new(x), RotatedRect::new(y));
            for t in [0.0, 0.1, 0.5, (iou as f64 - 1e-3).max(0.0), iou as f64 + 1e-3] {
                assert_eq!(r.iou_exceeds(&s, t), r.iou(&s) > t, "threshold {t}");
            }
        }
    }
}

#[test]
fn upright_boxes_have_the_upright_iou_and_bad_boxes_none() {
    let (p, q) = (b(20., 20., 20., 10., 0.0), b(25., 22., 20., 10., 0.0));
    let up = |b: &ObbBox| Xyxy::from_array(b.aabb());
    assert!((rotated_iou(&p, &q) - box_iou(&up(&p), &up(&q))).abs() < 1e-6);
    for bad in [b(20., 20., 0., 10., 0.), b(20., 20., -5., 10., 0.), b(f32::NAN, 20., 5., 10., 0.)] {
        assert_eq!((rotated_iou(&bad, &p), rotated_iou(&p, &bad)), (0.0, 0.0));
    }
    let corners = xywhr_to_corners(&b(30., 40., 24., 8., 0.4));
    let back = corners_to_xywhr(&corners).unwrap();
    for (got, want) in back.to_array().iter().zip([30., 40., 24., 8., 0.4]) {
        assert!((got - want).abs() < 1e-4);
    }
    assert!(corners_to_xywhr(&[[1.0, 1.0]; 4]).is_none());
}

#[test]
fn probiou_gradient_matches_finite_differences() {
    let mut rng = Rng::seed(11);
    let mut pairs: Vec<_> = REFERENCE.iter().skip(1).map(|r| (r.0, r.1)).collect();
    pairs.extend(random_boxes(60, 50.0, &mut rng).chunks(2).map(|c| (c[0], c[1])));
    for (p, q) in pairs {
        let (p, q) = (wide(&p), wide(&q));
        let (value, grad) = probiou_grad(p, q);
        assert_eq!(value, probiou_f64(p, q));
        for k in 0..5 {
            let step = 1e-5;
            let at = |d: f64| {
                let mut x = p;
                x[k] += d;
                probiou_f64(x, q)
            };
            let want = (at(step) - at(-step)) / (2.0 * step);
            assert!((grad[k] - want).abs() < 1e-6 + 1e-4 * want.abs(), "input {k}: {} vs {want}", grad[k]);
        }
    }
    // Equal boxes, down to a size where `eps` outweighs their area, have a finite value and gradient.
    for side in [1e-3, 1.0, 1e4] {
        let same = [5.0, 5.0, side, side, 0.2];
        let (value, grad) = probiou_grad(same, same);
        assert!(value > 0.99 && grad.iter().all(|g| g.is_finite() && g.abs() < 1.0), "{value} {grad:?}");
    }
}

#[test]
fn probiou_loss_is_differentiable_on_tensors() {
    let rows = |f: fn(&(ObbBox, ObbBox, f64, f64)) -> ObbBox| {
        let v: Vec<f32> = REFERENCE[1..].iter().flat_map(|r| f(r).to_array()).collect();
        Tensor::from_vec(v, [REFERENCE.len() - 1, 5]).unwrap()
    };
    let (pred, target) = (rows(|r| r.0), rows(|r| r.1));
    let loss = probiou_loss(&pred, &target).unwrap().to_vec::<f32>().unwrap();
    for (l, r) in loss.iter().zip(&REFERENCE[1..]) {
        assert!((l - (1.0 - r.2) as f32).abs() < 1e-5);
    }
    let opts = GradCheck { max_checks: 0, ..GradCheck::default() };
    grad_check_with(|x| probiou_loss(&x[0], &target), std::slice::from_ref(&pred), &opts).unwrap();
    assert!(probiou_loss(&pred, &Tensor::zeros([2, 5])).is_err());
    assert!(probiou_loss(&pred.to_dtype(DType::F16).unwrap(), &target).is_ok());
}

fn det(bbox: ObbBox, score: f32, class: u32) -> ObbDetection {
    ObbDetection { bbox, score, class }
}

#[test]
fn nms_keeps_crossing_boxes_and_drops_duplicates() {
    let bar = b(50., 50., 60., 8., 0.2);
    let dets = [
        det(b(51., 50., 60., 8., 0.22), 0.7, 0),
        det(bar, 0.9, 0),
        // Same centre and bounds, turned across: the upright IoU is high, the exact one low.
        det(b(50., 50., 60., 8., 0.2 + FRAC_PI_2), 0.8, 0),
        det(bar, 0.6, 1),
        det(bar, 0.1, 0),
        det(b(f32::NAN, 0., 5., 5., 0.), 0.95, 0),
        det(bar, f32::NAN, 0),
    ];
    let scores = |d: &[ObbDetection]| d.iter().map(|d| d.score).collect::<Vec<_>>();
    let cfg = ObbNmsConfig::default();
    assert_eq!(scores(&obb_nms(&dets, &cfg)), [0.9, 0.8, 0.6]);
    assert_eq!(scores(&obb_nms(&dets, &ObbNmsConfig { agnostic: true, ..cfg })), [0.9, 0.8]);
    assert_eq!(scores(&obb_nms(&dets, &ObbNmsConfig { max_det: 1, ..cfg })), [0.9]);
    assert_eq!(scores(&obb_nms(&dets, &ObbNmsConfig { iou: 1.0, conf: 0.0, ..cfg })).len(), 5);
    assert!(obb_nms(&[], &cfg).is_empty());
    assert!(ObbNmsConfig { iou: 1.5, ..cfg }.validate().is_err());
    assert!(ObbNmsConfig { max_det: 0, ..cfg }.validate().is_err());
}

#[test]
fn nms_agrees_with_all_pairs_suppression() {
    let mut rng = Rng::seed(5);
    // Enough candidates for the parallel path.
    let dets: Vec<ObbDetection> = random_boxes(2500, 300.0, &mut rng)
        .into_iter()
        .map(|b| det(b, rng.next_f32(), rng.next_u32() % 3))
        .collect();
    let cfg = ObbNmsConfig { conf: 0.1, iou: 0.3, max_det: 5000, ..ObbNmsConfig::default() };
    let mut order: Vec<usize> = (0..dets.len()).filter(|&i| dets[i].score >= cfg.conf).collect();
    order.sort_by(|&i, &j| dets[j].score.total_cmp(&dets[i].score));
    let mut want: Vec<ObbDetection> = Vec::new();
    for i in order {
        let d = dets[i];
        if want.iter().all(|k| k.class != d.class || rotated_iou(&k.bbox, &d.bbox) <= cfg.iou) {
            want.push(d);
        }
    }
    assert_eq!(obb_nms(&dets, &cfg), want);
    want.truncate(20);
    assert_eq!(obb_nms(&dets, &ObbNmsConfig { max_det: 20, ..cfg }), want);
}

#[test]
fn distances_and_boxes_are_inverse() {
    let gt = b(70., 50., 40., 16., 0.6);
    let (anchor, stride) = ([8.5, 6.5], 8.0);
    let d = rbox2dist(&gt, anchor, stride);
    let back = dist2rbox(d, gt.angle, anchor, stride);
    for (got, want) in back.to_array().iter().zip(gt.to_array()) {
        assert!((got - want).abs() < 1e-4, "{back:?}");
    }
    assert!((angle_from_logit(-1.0986123) - 0.0).abs() < 1e-6);
    assert!(angle_from_logit(-40.0) >= -FRAC_PI_4 && angle_from_logit(40.0) <= 3.0 * FRAC_PI_4);
}

#[test]
fn evaluator_counts_only_well_turned_boxes() {
    let truth = |bbox, class| folo_data::dataset::obb::ObbTarget { class, bbox };
    let (bar, square) = (b(50., 50., 60., 10., 0.5), b(20., 20., 12., 12., 0.1));
    let truths = [truth(bar, 0), truth(square, 1)];
    let mut perfect = ObbEvaluator::new(3);
    perfect.add_image(&[det(bar, 0.9, 0), det(square, 0.8, 1)], &truths);
    let r = perfect.compute();
    assert!([r.map50, r.map75, r.map50_95, r.recall50].iter().all(|v| (v - 1.0).abs() < 1e-9), "{r:?}");
    assert_eq!((r.images, r.instances, r.classes.len()), (1, 2, 2));

    // The bar turned the other way has the same upright bounds but misses; a duplicate is a false positive.
    let mut mixed = ObbEvaluator::new(3);
    let mirrored = b(50., 50., 60., 10., -0.5);
    mixed.add_image(&[det(mirrored, 0.9, 0), det(square, 0.9, 1), det(square, 0.8, 1)], &truths);
    let r = mixed.compute();
    for (got, want) in [(r.classes[0].ap50, 0.0), (r.classes[1].ap50, 1.0), (r.map50, 0.5)] {
        assert!((got - want).abs() < 1e-9, "{r:?}");
    }

    // Merging gives what one evaluator would have.
    let mut whole = ObbEvaluator::new(3);
    whole.add_image(&[det(bar, 0.9, 0), det(square, 0.8, 1)], &truths);
    whole.add_image(&[det(mirrored, 0.9, 0), det(square, 0.9, 1), det(square, 0.8, 1)], &truths);
    perfect.merge(mixed);
    assert_eq!(perfect.compute(), whole.compute());
    assert_eq!(ObbEvaluator::new(2).compute(), ObbReport::default());
}
