//! Detection loss (`docs/MODEL.md` §7.4) against an independent `f64` reference, §10.3 cases,
//! gradient checks, edge cases, and determinism.

mod common;

use common::{Rng, f32s, tensor_bits};
use folo_core::Tensor;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_vision::Xyxy;
use folo_vision::assign::{TalConfig, assign};
use folo_vision::boxes::ciou_eps;
use folo_vision::decode::{Anchors, decode_boxes, make_anchors, sigmoid_all};
use folo_vision::loss::{
    BatchAssignment, ImageTargets, LossConfig, assign_batch, ciou, detection_loss, loss_with_assignment,
    targets_from_normalized,
};

const R: usize = 16;

fn tensor(v: Vec<f32>, shape: &[usize]) -> Tensor {
    Tensor::from_vec(v, shape).unwrap()
}
fn rel_close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs()))
}
fn anchors3(sz: u32) -> Anchors {
    make_anchors(sz, sz, &[8, 16, 32], 0.5)
}
fn flat_boxes(v: &[Xyxy]) -> Tensor {
    tensor(v.iter().flat_map(|b| b.to_array()).collect(), &[v.len(), 4])
}

fn random_head(rng: &mut Rng, b: usize, nc: usize, a: usize, cls: (f32, f32)) -> (Tensor, Tensor) {
    (
        tensor((0..b * 4 * R * a).map(|_| 2.0 + rng.range(-2.0, 2.0)).collect(), &[b, 4 * R, a]),
        tensor((0..b * nc * a).map(|_| rng.range(cls.0, cls.1)).collect(), &[b, nc, a]),
    )
}

fn random_targets(rng: &mut Rng, counts: &[usize], nc: usize, size: f32) -> Vec<ImageTargets> {
    counts
        .iter()
        .map(|&g| ImageTargets {
            boxes: (0..g).map(|_| rng.bbox(size, 0.1 * size, 0.6 * size)).collect(),
            labels: (0..g).map(|_| rng.below(nc) as u32).collect(),
        })
        .collect()
}

// ---- Independent f64 reference of §7.2 / §7.4 ----

fn ciou_parts(a: [f64; 4], b: [f64; 4], alpha: Option<f64>) -> (f64, f64) {
    let eps = 1e-7;
    let ((w1, h1), (w2, h2)) = (
        ((a[2] - a[0]).max(0.0), (a[3] - a[1]).max(0.0) + eps),
        ((b[2] - b[0]).max(0.0), (b[3] - b[1]).max(0.0) + eps),
    );
    let inter = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0) * (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let iou = inter / ((w1 * h1 + w2 * h2 - inter).max(0.0) + eps);
    let (cw, ch) = ((a[2].max(b[2]) - a[0].min(b[0])).max(0.0), (a[3].max(b[3]) - a[1].min(b[1])).max(0.0));
    let rho2 = ((b[0] + b[2] - a[0] - a[2]).powi(2) + (b[1] + b[3] - a[1] - a[3]).powi(2)) / 4.0;
    let v = 4.0 / std::f64::consts::PI.powi(2) * ((w2 / h2).atan() - (w1 / h1).atan()).powi(2);
    let alpha = alpha.unwrap_or(v / (1.0 - iou + v + eps).max(eps));
    (iou - (rho2 / (cw * cw + ch * ch + eps) + v * alpha), alpha)
}

fn log_softmax(x: &[f64]) -> Vec<f64> {
    let m = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let lse = m + x.iter().map(|v| (v - m).exp()).sum::<f64>().ln();
    x.iter().map(|v| v - lse).collect()
}

fn reference(
    box_raw: &Tensor,
    cls_raw: &Tensor,
    anchors: &Anchors,
    asg: &BatchAssignment,
) -> (f64, f64, f64) {
    let ((b, nc, a), (reg, cls)) = (cls_raw.dims3().unwrap(), (f32s(box_raw), f32s(cls_raw)));
    let mut dense = vec![0f64; b * nc * a];
    for k in 0..asg.num_fg() {
        dense[(asg.image[k] as usize * nc + asg.label[k] as usize) * a + asg.anchor[k] as usize] =
            asg.score[k] as f64;
    }
    let tss = dense.iter().sum::<f64>().max(1.0);
    let l_cls = cls
        .iter()
        .zip(&dense)
        .map(|(&x, &t)| {
            let x = x as f64;
            x.max(0.0) - x * t + (1.0 + (-x.abs()).exp()).ln()
        })
        .sum::<f64>()
        / tss;
    let (mut l_box, mut l_dfl) = (0.0, 0.0);
    for k in 0..asg.num_fg() {
        let (i, an, t) = (asg.image[k] as usize, asg.anchor[k] as usize, asg.score[k] as f64);
        let ([px, py], s) = (anchors.points[an].map(|v| v as f64), anchors.strides[an] as f64);
        let tb = asg.target[k].to_array().map(|v| v as f64 / s);
        let ltrb = [px - tb[0], py - tb[1], tb[2] - px, tb[3] - py];
        let (mut d, mut dfl) = ([0f64; 4], 0.0);
        for side in 0..4 {
            let lsm = log_softmax(
                &(0..R).map(|j| reg[(i * 4 * R + side * R + j) * a + an] as f64).collect::<Vec<_>>(),
            );
            d[side] = lsm.iter().enumerate().map(|(j, l)| j as f64 * l.exp()).sum();
            let delta = ltrb[side].clamp(0.0, R as f64 - 1.01);
            let j = delta.floor() as usize;
            let wl = j as f64 + 1.0 - delta;
            dfl += -(wl * lsm[j] + (1.0 - wl) * lsm[j + 1]);
        }
        l_box += t * (1.0 - ciou_parts([px - d[0], py - d[1], px + d[2], py + d[3]], tb, None).0);
        l_dfl += t * dfl / 4.0;
    }
    (l_box / tss, l_cls, l_dfl / tss)
}

fn check_against_reference(box_raw: &Tensor, cls_raw: &Tensor, anchors: &Anchors, targets: &[ImageTargets]) {
    let cfg = LossConfig::default();
    let asg = assign_batch(box_raw, cls_raw, anchors, targets, &cfg).unwrap();
    let out = loss_with_assignment(box_raw, cls_raw, anchors, &asg, &cfg).unwrap();
    let (lb, lc, ld) = reference(box_raw, cls_raw, anchors, &asg);
    let it = out.items;
    assert!(
        rel_close(it.box_ as f64, 7.5 * lb, 2e-5)
            && rel_close(it.cls as f64, 0.5 * lc, 2e-5)
            && rel_close(it.dfl as f64, 1.5 * ld, 2e-5)
    );
    assert!(rel_close(
        out.total.item::<f32>().unwrap() as f64,
        box_raw.dims()[0] as f64 * (7.5 * lb + 0.5 * lc + 1.5 * ld),
        2e-5
    ));
    assert!(
        out.num_fg == asg.num_fg() && (out.target_score_sum as f64 - asg.target_score_sum()).abs() < 1e-4
    );
}

#[test]
fn tensor_ciou_matches_ciou_eps() {
    let (mut rng, mut a, mut b) = (Rng::new(7), Vec::new(), Vec::new());
    for i in 0..400 {
        let p = rng.bbox(100.0, 0.5, 60.0);
        let q = match i % 4 {
            0 => rng.jitter(&p, 0.3),
            1 => p,
            2 => Xyxy::new(p.x1 + 0.1 * p.width(), p.y1 + 0.2 * p.height(), p.x2 - 0.1 * p.width(), p.y2),
            _ => rng.bbox(100.0, 0.5, 20.0).translate(150.0, 0.0),
        };
        a.push(p);
        b.push(q);
    }
    for (i, g) in f32s(&ciou(&flat_boxes(&a), &flat_boxes(&b)).unwrap()).iter().enumerate() {
        let want = ciou_eps(&a[i], &b[i]);
        assert!((g - want).abs() <= 2e-6 * (1.0 + want.abs()), "pair {i}");
        if i % 4 == 1 {
            assert!(*g > 1.0 - 1e-5 && *g <= 1.0);
        }
        if i % 4 == 3 {
            assert!(*g < 0.0);
        }
    }
}

#[test]
fn tensor_ciou_gradients_with_alpha_constant() {
    let (mut rng, n) = (Rng::new(8), 64);
    let p: Vec<_> = (0..n).map(|_| rng.bbox(50.0, 2.0, 30.0)).collect();
    let q: Vec<_> = p.iter().map(|a| rng.jitter(a, 0.6)).collect();
    let (pt, qt) = (flat_boxes(&p).requires_grad_(), flat_boxes(&q).requires_grad_());
    let grads = ciou(&pt, &qt).unwrap().sum_all().unwrap().backward().unwrap();
    let (gp, gq) = (f32s(grads.get(&pt).unwrap()), f32s(grads.get(&qt).unwrap()));
    let mut checked = 0;
    for i in 0..n {
        let (a, b) = (p[i].to_array().map(f64::from), q[i].to_array().map(f64::from));
        let alpha = ciou_parts(a, b, None).1;
        let kink = |x: f64, y: f64| (x - y).abs() < 1e-3;
        if (0..4).any(|k| kink(a[k], b[k]))
            || [
                (a[0], a[2]),
                (a[1], a[3]),
                (b[0], b[2]),
                (b[1], b[3]),
                (a[2], b[0]),
                (a[0], b[2]),
                (a[3], b[1]),
                (a[1], b[3]),
            ]
            .iter()
            .any(|&(u, v)| kink(u, v))
        {
            continue;
        }
        let h = 1e-6;
        for k in 0..8 {
            let probe = |d: f64| {
                let (mut a, mut b) = (a, b);
                if k < 4 {
                    a[k] += d
                } else {
                    b[k - 4] += d
                }
                ciou_parts(a, b, Some(alpha)).0
            };
            let fd = (probe(h) - probe(-h)) / (2.0 * h);
            let got = if k < 4 { gp[i * 4 + k] } else { gq[i * 4 + k - 4] } as f64;
            assert!((got - fd).abs() <= 1e-4 + 1e-3 * fd.abs(), "pair {i} coord {k}");
        }
        checked += 1;
    }
    assert!(checked > n / 2);
}

#[test]
fn matches_reference_on_a_batch_with_differing_gt_counts() {
    let (mut rng, anchors, counts) = (Rng::new(11), anchors3(128), [0, 1, 5, 3]);
    let (box_raw, cls_raw) = random_head(&mut rng, counts.len(), 4, anchors.len(), (-4.0, 2.0));
    let targets = random_targets(&mut rng, &counts, 4, 128.0);
    let asg = assign_batch(&box_raw, &cls_raw, &anchors, &targets, &LossConfig::default()).unwrap();
    assert!(asg.num_fg() > 0);
    for (i, &g) in counts.iter().enumerate() {
        assert_eq!(asg.image.iter().filter(|&&im| im as usize == i).count() == 0, g == 0);
    }
    check_against_reference(&box_raw, &cls_raw, &anchors, &targets);
}

#[test]
fn matches_reference_at_640_with_80_classes() {
    let (mut rng, anchors) = (Rng::new(12), anchors3(640));
    let (box_raw, cls_raw) = random_head(&mut rng, 2, 80, anchors.len(), (-10.0, -2.0));
    check_against_reference(&box_raw, &cls_raw, &anchors, &random_targets(&mut rng, &[7, 2], 80, 640.0));
}

#[test]
fn assign_batch_matches_per_image_assign() {
    let (mut rng, nc, anchors) = (Rng::new(13), 6, anchors3(96));
    let a = anchors.len();
    let (box_raw, cls_raw) = random_head(&mut rng, 3, nc, a, (-3.0, 3.0));
    let targets = random_targets(&mut rng, &[4, 2, 6], nc, 96.0);
    let asg = assign_batch(&box_raw, &cls_raw, &anchors, &targets, &LossConfig::default()).unwrap();
    let (reg, cls, pts) = (f32s(&box_raw), f32s(&cls_raw), anchors.points_px());
    let (reg, cls) = (reg.as_slice(), cls.as_slice());
    let mut k = 0;
    for (i, gt) in targets.iter().enumerate() {
        let reg_am: Vec<_> =
            (0..a).flat_map(|an| (0..4 * R).map(move |c| reg[(i * 4 * R + c) * a + an])).collect();
        let cls_am: Vec<_> = (0..a).flat_map(|an| (0..nc).map(move |c| cls[(i * nc + c) * a + an])).collect();
        let want = assign(
            &sigmoid_all(&cls_am),
            nc,
            &decode_boxes(&reg_am, &anchors, R),
            &pts,
            &gt.boxes,
            &gt.labels,
            &TalConfig::default(),
        );
        for an in (0..a).filter(|&an| want.fg_mask[an]) {
            assert_eq!(
                (asg.image[k], asg.anchor[k], asg.label[k], asg.target[k]),
                (i as u32, an as u32, want.target_labels[an], want.target_bboxes[an])
            );
            assert!((asg.score[k] - want.target_scores[an]).abs() < 1e-5);
            k += 1;
        }
    }
    assert_eq!(k, asg.num_fg());
}

#[test]
fn no_gts_gives_only_the_cls_loss() {
    let (mut rng, anchors) = (Rng::new(21), anchors3(64));
    let (box_raw, cls_raw) = random_head(&mut rng, 3, 5, anchors.len(), (-6.0, 6.0));
    let (box_raw, cls_raw) = (box_raw.requires_grad_(), cls_raw.requires_grad_());
    let out = detection_loss(
        &box_raw,
        &cls_raw,
        &anchors,
        &[ImageTargets::default(), ImageTargets::default(), ImageTargets::default()],
        &LossConfig::default(),
    )
    .unwrap();
    assert_eq!((out.num_fg, out.items.box_, out.items.dfl, out.target_score_sum), (0, 0.0, 0.0, 0.0));
    let x = f32s(&cls_raw);
    let softplus: f64 = x.iter().map(|&v| (v as f64).max(0.0) + (1.0 + (-(v as f64).abs()).exp()).ln()).sum();
    assert!(
        rel_close(out.items.cls as f64, 0.5 * softplus, 1e-5)
            && rel_close(out.total.item::<f32>().unwrap() as f64, 1.5 * softplus, 1e-5)
    );

    let grads = out.total.backward().unwrap();
    for (gv, &xv) in f32s(grads.get(&cls_raw).unwrap()).iter().zip(&x) {
        let want = 1.5 / (1.0 + (-xv as f64).exp());
        assert!(*gv > 0.0 && (*gv as f64 - want).abs() < 1e-6 * (1.0 + want));
    }
    assert!(grads.get(&box_raw).is_none_or(|g| f32s(g).iter().all(|&v| v == 0.0)));
}

fn perfect_case(peak: f32) -> (Anchors, Tensor, Tensor, Vec<ImageTargets>) {
    let anchors = make_anchors(128, 128, &[8], 0.5);
    let a = anchors.len();
    let gts = [Xyxy::new(1.5, 1.5, 6.5, 7.5), Xyxy::new(8.5, 3.5, 14.5, 13.5)];
    let mut reg = vec![0f32; 4 * R * a];
    for (an, p) in anchors.points.iter().enumerate() {
        let Some(g) = gts.iter().find(|g| g.contains_point(p[0], p[1], 0.0)) else { continue };
        for (side, d) in [p[0] - g.x1, p[1] - g.y1, g.x2 - p[0], g.y2 - p[1]].into_iter().enumerate() {
            for j in 0..R {
                reg[(side * R + j) * a + an] = if j as f32 == d { peak } else { -peak };
            }
        }
    }
    let targets =
        vec![ImageTargets { boxes: gts.iter().map(|g| g.scale(8.0, 8.0)).collect(), labels: vec![0, 1] }];
    (anchors, tensor(reg, &[1, 4 * R, a]), tensor(vec![0f32; 2 * a], &[1, 2, a]), targets)
}

#[test]
fn perfect_prediction_has_near_zero_box_and_dfl_loss() {
    let (anchors, box_raw, cls_raw, targets) = perfect_case(30.0);
    let out = detection_loss(&box_raw, &cls_raw, &anchors, &targets, &LossConfig::default()).unwrap();
    assert!(
        out.num_fg >= 10
            && out.items.box_ >= 0.0
            && out.items.box_ < 1e-5
            && out.items.dfl >= 0.0
            && out.items.dfl < 1e-5
            && out.target_score_sum > out.num_fg as f32 - 1e-3
    );
}

#[test]
fn loss_scaling_with_batch_duplication() {
    let (cfg, dup) = (LossConfig::default(), |t: &Tensor| Tensor::cat(&[t, t], 0).unwrap());
    let (anchors, box_raw, cls_raw, targets) = perfect_case(2.0);
    let one = detection_loss(&box_raw, &cls_raw, &anchors, &targets, &cfg).unwrap();
    assert!(one.target_score_sum >= 1.0);
    let two =
        detection_loss(&dup(&box_raw), &dup(&cls_raw), &anchors, &[targets.clone(), targets].concat(), &cfg)
            .unwrap();
    for (x, y) in
        [(one.items.box_, two.items.box_), (one.items.cls, two.items.cls), (one.items.dfl, two.items.dfl)]
    {
        assert!(rel_close(x as f64, y as f64, 1e-5));
    }
    assert!(rel_close(
        2.0 * one.total.item::<f32>().unwrap() as f64,
        two.total.item::<f32>().unwrap() as f64,
        1e-5
    ));

    let (empty, c_low) = (vec![ImageTargets::default()], cls_raw.sub_scalar(4.0).unwrap());
    let one = detection_loss(&box_raw, &c_low, &anchors, &empty, &cfg).unwrap();
    let two = detection_loss(&dup(&box_raw), &dup(&c_low), &anchors, &[empty.clone(), empty].concat(), &cfg)
        .unwrap();
    assert!(rel_close(2.0 * one.items.cls as f64, two.items.cls as f64, 1e-5));
    assert!(rel_close(
        4.0 * one.total.item::<f32>().unwrap() as f64,
        two.total.item::<f32>().unwrap() as f64,
        1e-5
    ));
}

#[test]
fn dfl_term_by_hand() {
    let anchors = make_anchors(32, 32, &[8], 0.5);
    let (a, p) = (anchors.len(), anchors.points[5]);
    let asg = BatchAssignment {
        batch: 1,
        num_anchors: a,
        num_classes: 1,
        image: vec![0],
        anchor: vec![5],
        label: vec![0],
        score: vec![0.5],
        target: vec![Xyxy::new(p[0] - 3.3, p[1] - 1.0, p[0] + 15.2, p[1] + 2.0).scale(8.0, 8.0)],
        inputs_finite: true,
    };
    let mut reg = vec![0f32; 4 * R * a];
    for c in 0..4 * R {
        reg[c * a + 5] = (c % R) as f32 / 4.0;
    }
    let out = loss_with_assignment(
        &tensor(reg, &[1, 4 * R, a]),
        &tensor(vec![-5.0; a], &[1, 1, a]),
        &anchors,
        &asg,
        &LossConfig::default(),
    )
    .unwrap();
    let lse = (0..R).map(|j| (j as f64 / 4.0).exp()).sum::<f64>().ln();
    let ce = |wl: f64, j: usize| -(wl * (j as f64 / 4.0 - lse) + (1.0 - wl) * ((j + 1) as f64 / 4.0 - lse));
    assert!(rel_close(
        out.items.dfl as f64,
        1.5 * 0.5 * (ce(0.7, 3) + ce(1.0, 1) + ce(0.01, 14) + ce(1.0, 2)) / 4.0,
        1e-5
    ));
}

#[test]
fn grad_check_full_loss() {
    let (mut rng, anchors) = (Rng::new(31), make_anchors(32, 32, &[8, 16], 0.5));
    assert_eq!(anchors.len(), 20);
    let (box_raw, cls_raw) = random_head(&mut rng, 2, 3, 20, (-2.0, 2.0));
    let targets = [
        ImageTargets {
            boxes: vec![Xyxy::new(3.0, 4.0, 22.0, 27.0), Xyxy::new(14.0, 10.0, 30.0, 18.0)],
            labels: vec![0, 2],
        },
        ImageTargets { boxes: vec![Xyxy::new(6.0, 2.0, 26.0, 20.0)], labels: vec![1] },
    ];
    let cfg = LossConfig::default();
    let asg = assign_batch(&box_raw, &cls_raw, &anchors, &targets, &cfg).unwrap();
    assert!(asg.num_fg() >= 4 && asg.target_score_sum() > 0.0);
    grad_check_with(
        |v| Ok(loss_with_assignment(&v[0], &v[1], &anchors, &asg, &cfg)?.total),
        &[box_raw.clone(), cls_raw.clone()],
        &GradCheck { eps: 2e-3, atol: 5e-3, rtol: 1e-2, max_checks: 0, ..Default::default() },
    )
    .unwrap();

    let (bx, cx) = (box_raw.requires_grad_(), cls_raw.requires_grad_());
    let (g1, g2) = (
        detection_loss(&bx, &cx, &anchors, &targets, &cfg).unwrap().total.backward().unwrap(),
        loss_with_assignment(&bx, &cx, &anchors, &asg, &cfg).unwrap().total.backward().unwrap(),
    );
    for t in [&bx, &cx] {
        assert_eq!(f32s(g1.get(t).unwrap()), f32s(g2.get(t).unwrap()));
    }
    for (e, g) in f32s(g1.get(&bx).unwrap()).iter().enumerate() {
        let (i, an) = (e / (4 * R * 20), e % 20);
        let t = (0..asg.num_fg())
            .find(|&k| asg.image[k] as usize == i && asg.anchor[k] as usize == an)
            .map(|k| asg.score[k]);
        assert_eq!(*g != 0.0, t.is_some_and(|t| t > 0.0));
    }
}

#[test]
fn non_finite_head_output_gives_a_non_finite_loss() {
    let (mut rng, anchors) = (Rng::new(41), anchors3(64));
    let targets = random_targets(&mut rng, &[2, 3], 3, 64.0);
    for (which, bad) in [(0, f32::NAN), (1, f32::INFINITY), (1, f32::NAN), (0, f32::NEG_INFINITY)] {
        let (box_raw, cls_raw) = random_head(&mut rng, 2, 3, anchors.len(), (-3.0, 3.0));
        let poison = |t: &Tensor| {
            let mut v = f32s(t);
            let at = v.len() - 7;
            v[at] = bad;
            tensor(v, t.dims())
        };
        let (box_raw, cls_raw) =
            if which == 0 { (poison(&box_raw), cls_raw) } else { (box_raw, poison(&cls_raw)) };
        let cfg = LossConfig::default();
        let out = detection_loss(&box_raw, &cls_raw, &anchors, &targets, &cfg).unwrap();
        assert!(
            !out.is_finite()
                && !out.total.item::<f32>().unwrap().is_finite()
                && !assign_batch(&box_raw, &cls_raw, &anchors, &targets, &cfg).unwrap().inputs_finite
        );
    }
}

#[test]
fn total_overflow_is_non_finite() {
    let anchors = make_anchors(32, 32, &[32], 0.5);
    assert_eq!(anchors.len(), 1);
    let out = detection_loss(
        &Tensor::zeros([4, 64, 1]),
        &Tensor::full([4, 1, 1], 5e37),
        &anchors,
        &[ImageTargets::default(), ImageTargets::default(), ImageTargets::default(), ImageTargets::default()],
        &LossConfig::default(),
    )
    .unwrap();
    assert!(out.items.is_finite() && out.total_value.is_infinite() && !out.is_finite());
}

#[test]
fn targets_from_normalized_converts_and_validates() {
    let rows =
        [[1.0, 2.0, 0.5, 0.25, 0.5, 0.5], [0.0, 0.0, 0.1, 0.1, 0.2, 0.1], [1.0, 1.0, 0.5, 0.5, 1.0, 1.0]];
    let t = targets_from_normalized(&rows, 3, 320, 640).unwrap();
    assert_eq!(t[0], ImageTargets { boxes: vec![Xyxy::new(0.0, 16.0, 128.0, 48.0)], labels: vec![0] });
    assert_eq!(
        (&t[1].boxes, &t[1].labels),
        (&vec![Xyxy::new(160.0, 0.0, 480.0, 160.0), Xyxy::new(0.0, 0.0, 640.0, 320.0)], &vec![2, 1])
    );
    assert!(t[2].is_empty());
    for bad in [
        [3.0, 0.0, 0.5, 0.5, 0.1, 0.1],
        [0.5, 0.0, 0.5, 0.5, 0.1, 0.1],
        [0.0, -1.0, 0.5, 0.5, 0.1, 0.1],
        [0.0, 0.0, 0.5, 0.5, 0.0, 0.1],
        [0.0, 0.0, f32::NAN, 0.5, 0.1, 0.1],
    ] {
        assert!(targets_from_normalized(&[bad], 3, 320, 640).is_err());
    }
}

#[test]
fn rejects_mismatched_inputs() {
    let (anchors, cfg) = (anchors3(64), LossConfig::default());
    let a = anchors.len();
    let (box_raw, cls_raw) = (Tensor::zeros([2, 64, a]), Tensor::zeros([2, 3, a]));
    let gt = |l: u32| ImageTargets { boxes: vec![Xyxy::new(0.0, 0.0, 9.0, 9.0)], labels: vec![l] };
    assert!(detection_loss(&box_raw, &cls_raw, &anchors, &[gt(0), gt(2)], &cfg).is_ok());
    assert!(detection_loss(&box_raw, &cls_raw, &anchors, &[gt(0), gt(3)], &cfg).is_err());
    assert!(detection_loss(&box_raw, &cls_raw, &anchors, &[gt(0)], &cfg).is_err());
    assert!(detection_loss(&Tensor::zeros([2, 60, a]), &cls_raw, &anchors, &[gt(0), gt(0)], &cfg).is_err());
    assert!(
        detection_loss(&box_raw, &Tensor::zeros([2, 3, a - 1]), &anchors, &[gt(0), gt(0)], &cfg).is_err()
    );
    let asg = assign_batch(&box_raw, &cls_raw, &anchors, &[gt(0), gt(2)], &cfg).unwrap();
    assert!(loss_with_assignment(&box_raw, &Tensor::zeros([2, 4, a]), &anchors, &asg, &cfg).is_err());
}

#[test]
fn deterministic() {
    let anchors = anchors3(640);
    let run = || {
        let mut rng = Rng::new(51);
        let (box_raw, cls_raw) = random_head(&mut rng, 4, 80, anchors.len(), (-12.0, 0.0));
        let (box_raw, cls_raw) = (box_raw.requires_grad_(), cls_raw.requires_grad_());
        let out = detection_loss(
            &box_raw,
            &cls_raw,
            &anchors,
            &random_targets(&mut rng, &[9, 0, 3, 20], 80, 640.0),
            &LossConfig::default(),
        )
        .unwrap();
        let g = out.total.backward().unwrap();
        (
            out.items,
            out.total.item::<f32>().unwrap().to_bits(),
            tensor_bits(g.get(&box_raw).unwrap()),
            tensor_bits(g.get(&cls_raw).unwrap()),
        )
    };
    let first = run();
    for _ in 0..3 {
        assert!(run() == first);
    }
}
