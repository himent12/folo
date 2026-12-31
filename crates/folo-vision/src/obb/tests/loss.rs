//! Assignment and the OBB loss.

use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{DType, Tensor};
use folo_data::dataset::obb::ObbTarget;
use std::f64::consts::{FRAC_PI_4, PI};

use super::random_boxes;
use crate::decode::{Anchors, make_anchors};
use crate::loss::ClsLossKind;
use crate::obb::assign::nearest_description;
use crate::obb::head::HostBranch;
use crate::obb::loss::{loss_of_matches, match_targets, regress_one};
use crate::obb::*;
use crate::test_util::{f32v, test_gpu};

const R: usize = 8;
const NC: usize = 3;

fn target(class: u32, cx: f32, cy: f32, w: f32, h: f32, angle: f32) -> ObbTarget {
    ObbTarget { class, bbox: ObbBox::new(cx, cy, w, h, angle) }
}

/// Random outputs for two 64-pixel images, with the objects of each.
fn case(seed: u64) -> (ObbBranch, Anchors, Vec<Vec<ObbTarget>>) {
    let anchors = make_anchors(64, 64, &[8, 16, 32], 0.5);
    let (mut rng, a) = (Rng::seed(seed), anchors.len());
    let mut t = |c: usize, s: f32| Tensor::rand_uniform([2, c, a], -s, s, &mut rng);
    let out = ObbBranch { box_raw: t(4 * R, 1.5), cls_raw: t(NC, 2.0), angle_raw: t(1, 2.0) };
    let targets = vec![
        vec![target(0, 24., 30., 40., 14., 0.5), target(2, 46., 20., 12., 12., 1.2)],
        vec![target(1, 32., 32., 50., 20., 1.5)],
    ];
    (out, anchors, targets)
}

fn with_grad(b: &ObbBranch) -> ObbBranch {
    let leaf = |t: &Tensor| Tensor::from_vec(f32v(t), t.dims().to_vec()).unwrap().requires_grad_();
    ObbBranch { box_raw: leaf(&b.box_raw), cls_raw: leaf(&b.cls_raw), angle_raw: leaf(&b.angle_raw) }
}

#[test]
fn loss_gradient_matches_finite_differences_with_fixed_matches() {
    let (out, anchors, targets) = case(1);
    for kind in [ClsLossKind::Bce, ClsLossKind::Vfl, ClsLossKind::Qfl] {
        // Large gains on the regression terms would hide the class term's gradient behind their rounding.
        let cfg = ObbLossConfig { cls_loss: kind, box_gain: 1.0, ..ObbLossConfig::default() };
        let h = HostBranch::read(&out, R).unwrap();
        let matches = match_targets(&h, &anchors, R, &targets, &cfg.tal);
        assert!(matches.len() >= 10, "{} matches", matches.len());
        let f = |x: &[Tensor]| {
            let out = ObbBranch { box_raw: x[0].clone(), cls_raw: x[1].clone(), angle_raw: x[2].clone() };
            let h = HostBranch::read(&out, R).unwrap();
            Ok(loss_of_matches(&out, &h, &anchors, R, &matches, &cfg).unwrap().total)
        };
        let opts = GradCheck { eps: 1e-2, atol: 3e-3, rtol: 2e-2, max_checks: 80, seed: 7 };
        let x = [out.box_raw.clone(), out.cls_raw.clone(), out.angle_raw.clone()];
        grad_check_with(f, &x, &opts).unwrap();

        // Sampled anchors are mostly background, so check every logit of one positive too.
        let p = &matches[matches.len() / 2];
        let only = with_grad(&out);
        let g = f(&[only.box_raw.clone(), only.cls_raw.clone(), only.angle_raw.clone()])
            .unwrap()
            .backward()
            .unwrap();
        let a = anchors.len();
        let columns = [(0, 4 * R, &only.box_raw), (1, NC, &only.cls_raw), (2, 1, &only.angle_raw)];
        for (input, channels, leaf) in columns {
            let grad = f32v(g.get(leaf).unwrap());
            for c in 0..channels {
                let i = (p.image * channels + c) * a + p.anchor;
                let at = |d: f32| {
                    let mut x = x.clone();
                    let mut v = f32v(&x[input]);
                    v[i] += d;
                    x[input] = Tensor::from_vec(v, x[input].dims().to_vec()).unwrap();
                    f(&x).unwrap().item::<f32>().unwrap()
                };
                let want = (at(1e-2) - at(-1e-2)) / 2e-2;
                assert!((grad[i] - want).abs() < 4e-3 + 2e-2 * want.abs(), "{input}.{c}: {} {want}", grad[i]);
            }
        }
    }
}

#[test]
fn matches_lie_inside_their_rotated_box() {
    let (out, anchors, targets) = case(2);
    let cfg = ObbLossConfig::default();
    let h = HostBranch::read(&out, R).unwrap();
    let tal = crate::TalConfig { min_box_size: 0.0, ..cfg.tal };
    let matches = match_targets(&h, &anchors, R, &targets, &tal);
    assert!(!matches.is_empty());
    for m in &matches {
        let d = rbox2dist(&m.gt, anchors.points[m.anchor], anchors.strides[m.anchor]);
        assert!(d.iter().all(|&d| d > 0.0), "{m:?}: {d:?}");
        assert!((0.0..=1.0).contains(&m.score));
    }
    // One anchor never serves two objects, and the one-to-one assignment gives each object at most one.
    let mut keys: Vec<_> = matches.iter().map(|m| (m.image, m.anchor)).collect();
    keys.dedup();
    assert_eq!(keys.len(), matches.len());
    let one = match_targets(&h, &anchors, R, &targets, &cfg.one_to_one().tal);
    assert_eq!(one.len(), 3);
    // A box too small to contain an anchor still gets some, unless widening is off.
    let tiny = vec![vec![target(0, 18.0, 18.0, 3.0, 2.0, 0.3)], vec![]];
    assert!(!match_targets(&h, &anchors, R, &tiny, &cfg.tal).is_empty());
    assert!(match_targets(&h, &anchors, R, &tiny, &tal).is_empty());
    // An irregular anchor table takes the general path to the same result.
    let loose = Anchors { levels: Vec::new(), ..anchors.clone() };
    let same = match_targets(&h, &loose, R, &targets, &tal);
    let key = |m: &[crate::obb::loss::Positive]| {
        m.iter().map(|m| (m.image, m.anchor, m.class, m.score.to_bits())).collect::<Vec<_>>()
    };
    assert_eq!(key(&same), key(&matches));
}

#[test]
fn a_perfect_output_has_almost_no_loss_in_either_description() {
    let anchors = make_anchors(64, 64, &[8, 16, 32], 0.5);
    let a = anchors.len();
    let gt = target(1, 30., 34., 36., 16., 0.4);
    let turned = ObbBox::new(30., 34., 16., 36., 0.4 + PI as f32 / 2.0);
    let mut losses = Vec::new();
    for shown in [gt.bbox, turned, ObbBox::new(30., 34., 36., 16., 1.0)] {
        // Every anchor predicts `shown`, with sharp distributions between the two nearest bins.
        let (mut boxes, mut classes) = (vec![-30.0f32; 4 * R * a], vec![-12.0f32; NC * a]);
        let logit = ((shown.angle as f64 / PI + 0.25) / (0.75 - shown.angle as f64 / PI)).ln() as f32;
        for i in 0..a {
            for (k, d) in rbox2dist(&shown, anchors.points[i], anchors.strides[i]).into_iter().enumerate() {
                let d = d.clamp(0.0, R as f32 - 1.01);
                let (lo, hi) = (d.floor() as usize, d.fract().clamp(1e-6, 1.0 - 1e-6));
                boxes[(k * R + lo) * a + i] = (1.0 - hi).ln();
                boxes[(k * R + lo + 1) * a + i] = hi.ln();
            }
            classes[a + i] = 12.0;
        }
        let out = ObbBranch {
            box_raw: Tensor::from_vec(boxes, [1, 4 * R, a]).unwrap(),
            cls_raw: Tensor::from_vec(classes, [1, NC, a]).unwrap(),
            angle_raw: Tensor::full([1, 1, a], logit),
        };
        let l = obb_loss(&out, &anchors, R, &[vec![gt]], &ObbLossConfig::default()).unwrap();
        assert!(l.num_fg > 0);
        losses.push(l.items);
    }
    let [same, swapped, off] = losses[..] else { unreachable!() };
    for good in [same, swapped] {
        assert!(good.box_ < 0.05 && good.angle < 1e-4, "{good:?}");
        assert!(off.box_ > 0.5 && off.angle > 0.1 && off.total() > good.total(), "{off:?} {good:?}");
    }
    assert!((same.dfl - swapped.dfl).abs() < 0.05, "{same:?} {swapped:?}");
}

#[test]
fn descriptions_stay_in_range_and_near_the_prediction() {
    let mut rng = Rng::seed(4);
    for b in random_boxes(200, 50.0, &mut rng) {
        let angle = rng.next_f64() * PI - FRAC_PI_4;
        let [cx, cy, w, h, t] = nearest_description(&b, angle);
        let same = ObbBox::new(cx as f32, cy as f32, w as f32, h as f32, t as f32);
        assert!(rotated_iou(&same, &b) > 0.999, "{same:?} {b:?}");
        assert!((-FRAC_PI_4 - 1e-9..3.0 * FRAC_PI_4 + 1e-9).contains(&t));
        assert!((t - angle).abs() <= PI / 2.0 + 1e-9, "{t} for {angle}");
    }
}

#[test]
fn empty_images_and_bad_input() {
    let (out, anchors, targets) = case(3);
    let cfg = ObbLossConfig::default();
    let empty = obb_loss(&out, &anchors, R, &[vec![], vec![]], &cfg).unwrap();
    assert_eq!((empty.num_fg, empty.items.box_, empty.items.dfl, empty.items.angle), (0, 0.0, 0.0, 0.0));
    assert!(empty.items.cls > 0.0);
    assert!((empty.total.item::<f32>().unwrap() - 2.0 * empty.items.total()).abs() < 1e-3);
    let leaf = with_grad(&out);
    let g = obb_loss(&leaf, &anchors, R, &[vec![], vec![]], &cfg).unwrap().total.backward().unwrap();
    assert!(f32v(g.get(&leaf.cls_raw).unwrap()).iter().all(|v| *v >= 0.0));

    let l = |t: &[Vec<ObbTarget>], c: &ObbLossConfig| obb_loss(&out, &anchors, R, t, c).map(|_| ());
    assert!(l(&targets, &cfg).is_ok());
    assert!(l(&targets[..1], &cfg).is_err());
    assert!(l(&[vec![target(9, 20., 20., 9., 9., 0.)], vec![]], &cfg).is_err());
    assert!(l(&[vec![target(0, 20., 20., 0., 9., 0.)], vec![]], &cfg).is_err());
    assert!(l(&targets, &ObbLossConfig { box_gain: -1.0, ..cfg }).is_err());
    let nwd = crate::TalConfig { nwd_weight: 0.5, ..cfg.tal };
    assert!(l(&targets, &ObbLossConfig { tal: nwd, ..cfg }).is_err());
    let wrong = ObbBranch { angle_raw: out.cls_raw.clone(), ..out.clone() };
    assert!(obb_loss(&wrong, &anchors, R, &targets, &cfg).is_err());
}

#[test]
fn half_precision_and_gpu_losses_match_the_cpu() {
    let (out, anchors, targets) = case(6);
    let cfg = ObbLossConfig::default();
    let run = |b: &ObbBranch| {
        let l = obb_loss(b, &anchors, R, &targets, &cfg).unwrap();
        let g = l.total.backward().unwrap();
        let grads = [&b.box_raw, &b.cls_raw, &b.angle_raw].map(|t| f32v(g.get(t).unwrap()));
        (l.items, grads)
    };
    let (want, want_grads) = run(&with_grad(&out));
    let check = |(items, grads): (ObbLossItems, [Vec<f32>; 3]), tol: f32| {
        assert!((items.total() - want.total()).abs() < tol * want.total(), "{items:?} {want:?}");
        for (g, w) in grads.iter().zip(&want_grads) {
            crate::test_util::assert_slice_close(g, w, tol, "gradient");
        }
    };
    let map = |f: &dyn Fn(&Tensor) -> Tensor| {
        let leaf = |t: &Tensor| f(t).requires_grad_();
        ObbBranch {
            box_raw: leaf(&out.box_raw),
            cls_raw: leaf(&out.cls_raw),
            angle_raw: leaf(&out.angle_raw),
        }
    };
    check(run(&map(&|t| t.to_dtype(DType::F16).unwrap())), 1e-2);
    if let Some(gpu) = test_gpu() {
        check(run(&map(&|t| t.to_device(gpu).unwrap())), 1e-3);
    }
}

/// Adam steps on the outputs of one anchor, from boxes at every angle to objects at every angle: the ends of the angle
/// range are no trap.
#[test]
fn a_box_turns_from_any_angle_to_any_other() {
    let (anchor, stride, cfg) = ([8.3, 7.8], 8.0, ObbLossConfig::default());
    for start in [-40.0f64, -10.0, 45.0, 100.0, 130.0] {
        for turn in (1..180).step_by(15) {
            let gt = ObbBox::new(66.0, 63.0, 70.0, 20.0, (turn as f32).to_radians());
            // Sides of about 3 cells, and the angle.
            let mut x: Vec<f64> = (0..4 * R).map(|i| -0.5 * ((i % R) as f64 - 3.0).abs()).collect();
            let p = start / 180.0 + 0.25;
            x.push((p / (1.0 - p)).ln());
            let mut moments = vec![[0.0; 2]; x.len()];
            let logits = |x: &[f64]| x.iter().map(|v| *v as f32).collect::<Vec<_>>();
            for step in 1..=200 {
                let l = logits(&x);
                let (_, mut grad, by_angle) = regress_one(&l[..4 * R], l[4 * R], anchor, stride, &gt, &cfg);
                grad.push(by_angle);
                for ((x, g), [m, v]) in x.iter_mut().zip(grad).zip(&mut moments) {
                    (*m, *v) = (0.9 * *m + 0.1 * g, 0.99 * *v + 0.01 * g * g);
                    let (m, v) = (*m / (1.0 - 0.9f64.powi(step)), *v / (1.0 - 0.99f64.powi(step)));
                    *x -= 0.05 * m / (v.sqrt() + 1e-9);
                }
            }
            let l = logits(&x);
            let sides = std::array::from_fn(|s| {
                let bins = l[s * R..(s + 1) * R].iter().map(|v| v.exp());
                let sum: f32 = bins.clone().sum();
                bins.enumerate().map(|(i, v)| i as f32 * v).sum::<f32>() / sum
            });
            let iou = rotated_iou(&dist2rbox(sides, angle_from_logit(l[4 * R]), anchor, stride), &gt);
            assert!(iou > 0.85, "from {start}° to {turn}°: IoU {iou}");
        }
    }
}
