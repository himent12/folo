//! Task-aligned assigner (`docs/MODEL.md` §7.3) and detection loss (`docs/MODEL.md` §7.4) tests against an
//! independent `f64` reference, gradient checks, edge cases, and determinism.

use crate::common::{Rng, f32s, tensor_bits};
use folo_core::Tensor;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_vision::Xyxy;
use folo_vision::assign::{Assignment, TalConfig, assign, dfl_targets};
use folo_vision::boxes::ciou_eps;
use folo_vision::decode::{Anchors, decode_boxes, make_anchors, sigmoid_all};
use folo_vision::loss::{
    BatchAssignment, ImageTargets, LossConfig, assign_batch, ciou, detection_loss, loss_with_assignment,
    targets_from_normalized,
};

const R: usize = 16;

fn xy(x1: f32, y1: f32, x2: f32, y2: f32) -> Xyxy {
    Xyxy::new(x1, y1, x2, y2)
}
fn close(a: f32, b: f64, tol: f64) -> bool {
    (a as f64 - b).abs() <= tol
}
fn rel_close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs()))
}
fn with_topk(topk: usize) -> TalConfig {
    TalConfig { topk, ..TalConfig::default() }
}
fn pos(a: &Assignment) -> Vec<usize> {
    a.fg_mask.iter().enumerate().filter(|(_, f)| **f).map(|(i, _)| i).collect()
}
fn asg(s: &[f32], nc: usize, p: &[Xyxy], a: &[[f32; 2]], g: &[Xyxy], l: &[u32]) -> Assignment {
    assign(s, nc, p, a, g, l, &TalConfig::default())
}
fn tensor(v: Vec<f32>, shape: &[usize]) -> Tensor {
    Tensor::from_vec(v, shape).unwrap()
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
            weights: None,
        })
        .collect()
}

// ---- Assigner rules (docs/MODEL.md §7.3 & §10.3) ----

#[test]
fn tal_assigner_rules_enlargement_topk_conflicts_and_dfl_targets() {
    // Rule 1: strict inside with eps, min_box_size enlargement (short side only), and grid/P3 candidates
    let gt16 = xy(0., 0., 16., 16.);
    assert_eq!(
        pos(&asg(
            &[0.5; 7],
            1,
            &[gt16; 7],
            &[[0., 8.], [16., 8.], [8., 0.], [8., 16.], [8., 8.], [1e-3, 8.], [8., 15.999]],
            &[gt16],
            &[0]
        )),
        vec![4, 5, 6]
    );
    assert_eq!(
        pos(&asg(&[0.5; 3], 1, &[gt16; 3], &[[5e-10, 8.], [1e-9, 8.], [2e-9, 8.]], &[gt16], &[0])),
        vec![2]
    );

    let gt_sm = xy(4., 4., 10., 10.);
    let pts_sm = [[7., 7.], [14.5, 7.], [-0.5, -0.5], [15., 7.], [7., -1.], [16., 7.]];
    let a_sm = asg(&[0.5; 6], 1, &[gt_sm; 6], &pts_sm, &[gt_sm], &[0]);
    assert!(
        pos(&a_sm) == vec![0, 1, 2]
            && a_sm.fg_mask.iter().zip(&a_sm.target_bboxes).filter(|(f, _)| **f).all(|(_, b)| *b == gt_sm)
    );
    assert_eq!(
        pos(&assign(
            &[0.5; 6],
            1,
            &[gt_sm; 6],
            &pts_sm,
            &[gt_sm],
            &[0],
            &TalConfig { min_box_size: 0.0, ..Default::default() }
        )),
        vec![0]
    );
    let gt_thin = xy(0., 17., 40., 23.);
    assert_eq!(
        pos(&asg(
            &[0.5; 6],
            1,
            &[gt_thin; 6],
            &[[20., 13.], [20., 27.], [20., 11.], [-1., 20.], [41., 20.], [39., 20.]],
            &[gt_thin],
            &[0]
        )),
        vec![0, 1, 5]
    );

    let a64 = anchors3(64);
    let gt_p3 = xy(28.5, 28.5, 34.5, 34.5);
    let ap3 = asg(&vec![0.5; a64.len()], 1, &vec![gt_p3; a64.len()], &a64.points_px(), &[gt_p3], &[0]);
    assert_eq!(pos(&ap3), vec![27, 28, 35, 36, 69]);
    let d = dfl_targets(&ap3, &a64, 16);
    assert_eq!(
        (d[27], d[36], d[69], d[0]),
        ([0., 0., 0.8125, 0.8125], [0.9375, 0.9375, 0., 0.], [0., 0., 0.65625, 0.65625], [0.; 4])
    );

    // 100px GT across all levels
    let a256 = anchors3(256);
    let (gt100, pts256) = (xy(50., 50., 150., 150.), a256.points_px());
    let preds256: Vec<_> = (0..a256.len()).map(|i| gt100.translate((i % 7) as f32, (i % 5) as f32)).collect();
    let inside: Vec<_> =
        (0..pts256.len()).filter(|&i| pts256[i].iter().all(|&v| v > 50. && v < 150.)).collect();
    assert_eq!(
        (
            inside.len(),
            pos(&assign(&vec![0.5; a256.len()], 1, &preds256, &pts256, &[gt100], &[0], &with_topk(1000)))
        ),
        (214, inside.clone())
    );
    let a100 = asg(&vec![0.5; a256.len()], 1, &preds256, &pts256, &[gt100], &[0]);
    assert_eq!(a100.num_fg, 10);

    // Rules 2 & 3: alignment, zero-metric eligibility, topk ordering & tie-break
    let gt20 = xy(0., 0., 20., 10.);
    let a2 = asg(
        &[0., 0.25, 0., 0.81, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9],
        2,
        &[gt20, xy(5., 0., 25., 10.), gt20, gt20, gt20],
        &[[5., 5.], [15., 5.], [25., 5.], [35., 5.], [20., 5.]],
        &[gt20],
        &[1],
    );
    assert!(
        a2.num_fg == 2
            && close(a2.target_scores[0], 1.0, 1e-6)
            && close(a2.target_scores[1], 0.9 * (0.6f64 - 25. / 725.).powi(6) / 0.5, 1e-6)
            && close(a2.dense_scores(2)[1], 1.0, 1e-6)
    );
    let gts12: Vec<_> = (0..12).map(|i| xy(10. * i as f32, 0., 10. * i as f32 + 10., 10.)).collect();
    let pts12: Vec<_> = (0..12).map(|i| [10. * i as f32 + 5., 5.]).collect();
    let az = asg(&[0.9; 12], 1, &[xy(500., 500., 510., 510.); 12], &pts12, &gts12, &[0; 12]);
    assert!(az.num_fg == 12 && az.target_scores.iter().all(|&s| s == 0.0));
    let gt60 = xy(0., 0., 60., 20.);
    let pts6: Vec<_> = (0..6).map(|i| [5. + 10. * i as f32, 10.]).collect();
    let pick = |k| {
        pos(&assign(
            &[0.25, 0.81, 0.25, 0.81, 0.64, 0.25],
            1,
            &[gt60; 6],
            &pts6,
            &[gt60],
            &[0],
            &with_topk(k),
        ))
    };
    assert_eq!(
        (pick(0), pick(1), pick(3), pick(4), pick(100)),
        (vec![], vec![1], vec![1, 3, 4], vec![0, 1, 3, 4], vec![0, 1, 2, 3, 4, 5])
    );

    // Rules 4 & 5: conflict resolution, tie-break to smaller GT, normalisation over final positives, separate m_max/u_max, no GTs
    let (ga, gb, gc) = (xy(0., 0., 40., 40.), xy(12., 0., 52., 40.), xy(5., 0., 45., 40.));
    let ac = assign(
        &[0.9, 0.01, 0.01, 0.9],
        2,
        &[gc, gc],
        &[[25., 20.], [30., 20.]],
        &[ga, gb, gc],
        &[0, 0, 1],
        &with_topk(1),
    );
    assert!(
        ac.target_gt == [0, 2]
            && close(ac.target_scores[0], 0.770881, 1e-5)
            && close(ac.target_scores[1], 1.0, 1e-5)
    );
    let gb2 = xy(10., 0., 50., 40.);
    assert_eq!(asg(&[0.5, 0.5], 2, &[gc], &[[25., 20.]], &[ga, gb2], &[0, 1]).target_labels[0], 0);
    assert_eq!(asg(&[0.5, 0.5], 2, &[gc], &[[25., 20.]], &[gb2, ga], &[1, 0]).target_labels[0], 1);
    let g2 = xy(20., 0., 60., 40.);
    let af = asg(
        &[0.5; 3],
        1,
        &[xy(11., 0., 51., 40.), xy(16., 0., 56., 40.), g2],
        &[[30., 20.], [10., 20.], [50., 20.]],
        &[ga, g2],
        &[0, 0],
    );
    assert!(
        af.target_gt == [1, 0, 1]
            && close(af.target_scores[1], 0.374517, 1e-5)
            && close(af.target_scores[0], 0.052752, 1e-5)
    );
    let ad = asg(&[0.01, 0.81], 1, &[ga, xy(2., 0., 42., 40.)], &[[10., 20.], [30., 20.]], &[ga], &[0]);
    assert!(close(ad.target_scores[1], 1.0, 1e-5) && close(ad.target_scores[0], 0.204164, 1e-5));
    assert_eq!(asg(&[0.9; 6], 3, &[xy(0., 0., 1., 1.); 2], &[[0.5, 0.5]; 2], &[], &[]).num_fg, 0);
}

// ---- Independent f64 reference & detection loss tests (docs/MODEL.md §7.2 / §7.4) ----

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
            let row: Vec<_> = (0..R).map(|j| reg[(i * 4 * R + side * R + j) * a + an] as f64).collect();
            let lsm = log_softmax(&row);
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
    assert!(
        rel_close(out.items.box_ as f64, 7.5 * lb, 2e-5)
            && rel_close(out.items.cls as f64, 0.5 * lc, 2e-5)
            && rel_close(out.items.dfl as f64, 1.5 * ld, 2e-5)
    );
    assert!(rel_close(
        out.total.item::<f32>().unwrap() as f64,
        box_raw.dims()[0] as f64 * (7.5 * lb + 0.5 * lc + 1.5 * ld),
        2e-5
    ));
}

#[test]
fn ciou_values_and_gradients_with_alpha_constant() {
    let (mut rng, mut a, mut b) = (Rng::new(7), Vec::new(), Vec::new());
    for i in 0..400 {
        let p = rng.bbox(100.0, 0.5, 60.0);
        let q = match i % 4 {
            0 => rng.jitter(&p, 0.3),
            1 => p,
            2 => xy(p.x1 + 0.1 * p.width(), p.y1 + 0.2 * p.height(), p.x2 - 0.1 * p.width(), p.y2),
            _ => rng.bbox(100.0, 0.5, 20.0).translate(150.0, 0.0),
        };
        a.push(p);
        b.push(q);
    }
    for (i, &g) in f32s(&ciou(&flat_boxes(&a), &flat_boxes(&b)).unwrap()).iter().enumerate() {
        let want = ciou_eps(&a[i], &b[i]);
        assert!((g - want).abs() <= 2e-6 * (1.0 + want.abs()), "pair {i}");
    }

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
            let fd = (probe(1e-6) - probe(-1e-6)) / 2e-6;
            let got = if k < 4 { gp[i * 4 + k] } else { gq[i * 4 + k - 4] } as f64;
            assert!((got - fd).abs() <= 1e-4 + 1e-3 * fd.abs());
        }
        checked += 1;
    }
    assert!(checked > n / 2);
}

#[test]
fn detection_loss_reference_parity_scaling_dfl_and_grad_check() {
    // Variable GT counts + 640x80 + per-image assign parity
    let (mut rng, a128) = (Rng::new(11), anchors3(128));
    let (bx, cl) = random_head(&mut rng, 4, 4, a128.len(), (-4.0, 2.0));
    check_against_reference(&bx, &cl, &a128, &random_targets(&mut rng, &[0, 1, 5, 3], 4, 128.0));
    let a640 = anchors3(640);
    let (bx6, cl6) = random_head(&mut rng, 2, 80, a640.len(), (-10.0, -2.0));
    check_against_reference(&bx6, &cl6, &a640, &random_targets(&mut rng, &[7, 2], 80, 640.0));

    let (nc, a96) = (6, anchors3(96));
    let (bx9, cl9) = random_head(&mut rng, 3, nc, a96.len(), (-3.0, 3.0));
    let tgts9 = random_targets(&mut rng, &[4, 2, 6], nc, 96.0);
    let asg_b = assign_batch(&bx9, &cl9, &a96, &tgts9, &LossConfig::default()).unwrap();
    let (reg, cls, pts, a) = (f32s(&bx9), f32s(&cl9), a96.points_px(), a96.len());
    let mut k = 0;
    for (i, gt) in tgts9.iter().enumerate() {
        let (reg, cls) = (&reg, &cls);
        let reg_am: Vec<_> =
            (0..a).flat_map(|an| (0..4 * R).map(move |c| reg[(i * 4 * R + c) * a + an])).collect();
        let cls_am: Vec<_> = (0..a).flat_map(|an| (0..nc).map(move |c| cls[(i * nc + c) * a + an])).collect();
        let want =
            asg(&sigmoid_all(&cls_am), nc, &decode_boxes(&reg_am, &a96, R), &pts, &gt.boxes, &gt.labels);
        for an in (0..a).filter(|&an| want.fg_mask[an]) {
            assert!(
                (asg_b.image[k], asg_b.anchor[k], asg_b.label[k], asg_b.target[k])
                    == (i as u32, an as u32, want.target_labels[an], want.target_bboxes[an])
                    && (asg_b.score[k] - want.target_scores[an]).abs() < 1e-5
            );
            k += 1;
        }
    }
    assert_eq!(k, asg_b.num_fg());

    // No GTs -> cls-only loss & exact sigmoid gradient
    let a64 = anchors3(64);
    let (bx0, cl0) = random_head(&mut rng, 3, 5, a64.len(), (-6.0, 6.0));
    let (bx0, cl0) = (bx0.requires_grad_(), cl0.requires_grad_());
    let out0 = detection_loss(
        &bx0,
        &cl0,
        &a64,
        &[ImageTargets::default(), ImageTargets::default(), ImageTargets::default()],
        &LossConfig::default(),
    )
    .unwrap();
    let xv = f32s(&cl0);
    let sp: f64 = xv.iter().map(|&v| (v as f64).max(0.0) + (1.0 + (-(v as f64).abs()).exp()).ln()).sum();
    assert!(
        out0.num_fg == 0
            && out0.items.box_ == 0.0
            && out0.items.dfl == 0.0
            && rel_close(out0.items.cls as f64, 0.5 * sp, 1e-5)
    );
    let g0 = out0.total.backward().unwrap();
    assert!(g0.get(&bx0).is_none_or(|gb| f32s(gb).iter().all(|&v| v == 0.0)));
    assert!(
        f32s(g0.get(&cl0).unwrap())
            .iter()
            .zip(&xv)
            .all(|(&gv, &x)| (gv as f64 - 1.5 / (1.0 + (-x as f64).exp())).abs() < 1e-6 * 2.5)
    );

    // Perfect prediction near-zero box/DFL + batch duplication scaling + hand-computed DFL
    let a128_8 = make_anchors(128, 128, &[8], 0.5);
    let gts_p = [xy(1.5, 1.5, 6.5, 7.5), xy(8.5, 3.5, 14.5, 13.5)];
    let mk_perf = |peak: f32| {
        let mut r = vec![0f32; 4 * R * a128_8.len()];
        for (an, p) in a128_8.points.iter().enumerate() {
            let Some(g) = gts_p.iter().find(|g| g.contains_point(p[0], p[1], 0.0)) else { continue };
            for (s, d) in [p[0] - g.x1, p[1] - g.y1, g.x2 - p[0], g.y2 - p[1]].into_iter().enumerate() {
                (0..R).for_each(|j| {
                    r[(s * R + j) * a128_8.len() + an] = if j as f32 == d { peak } else { -peak }
                });
            }
        }
        (
            tensor(r, &[1, 4 * R, a128_8.len()]),
            tensor(vec![0f32; 2 * a128_8.len()], &[1, 2, a128_8.len()]),
            vec![ImageTargets {
                boxes: gts_p.iter().map(|g| g.scale(8., 8.)).collect(),
                labels: vec![0, 1],
                weights: None,
            }],
        )
    };
    let (pb, pc, pt) = mk_perf(30.0);
    let po = detection_loss(&pb, &pc, &a128_8, &pt, &LossConfig::default()).unwrap();
    assert!(po.num_fg >= 10 && po.items.box_ < 1e-5 && po.items.dfl < 1e-5);
    let (sb, sc, st) = mk_perf(2.0);
    let one = detection_loss(&sb, &sc, &a128_8, &st, &LossConfig::default()).unwrap();
    let two = detection_loss(
        &Tensor::cat(&[&sb, &sb], 0).unwrap(),
        &Tensor::cat(&[&sc, &sc], 0).unwrap(),
        &a128_8,
        &[st.clone(), st].concat(),
        &LossConfig::default(),
    )
    .unwrap();
    assert!(rel_close(
        2.0 * one.total.item::<f32>().unwrap() as f64,
        two.total.item::<f32>().unwrap() as f64,
        1e-5
    ));

    let a32 = make_anchors(32, 32, &[8], 0.5);
    let p5 = a32.points[5];
    let dfl_asg = BatchAssignment {
        batch: 1,
        num_anchors: a32.len(),
        num_classes: 1,
        image: vec![0],
        anchor: vec![5],
        label: vec![0],
        score: vec![0.5],
        target: vec![xy(p5[0] - 3.3, p5[1] - 1.0, p5[0] + 15.2, p5[1] + 2.0).scale(8., 8.)],
        inputs_finite: true,
    };
    let mut dreg = vec![0f32; 4 * R * a32.len()];
    (0..4 * R).for_each(|c| dreg[c * a32.len() + 5] = (c % R) as f32 / 4.0);
    let dout = loss_with_assignment(
        &tensor(dreg, &[1, 4 * R, a32.len()]),
        &tensor(vec![-5.0; a32.len()], &[1, 1, a32.len()]),
        &a32,
        &dfl_asg,
        &LossConfig::default(),
    )
    .unwrap();
    let lse = (0..R).map(|j| (j as f64 / 4.0).exp()).sum::<f64>().ln();
    let ce = |wl: f64, j: usize| -(wl * (j as f64 / 4.0 - lse) + (1.0 - wl) * ((j + 1) as f64 / 4.0 - lse));
    assert!(rel_close(
        dout.items.dfl as f64,
        1.5 * 0.5 * (ce(0.7, 3) + ce(1.0, 1) + ce(0.01, 14) + ce(1.0, 2)) / 4.0,
        1e-5
    ));

    // Full loss finite-difference grad check
    let a_gc = make_anchors(32, 32, &[8, 16], 0.5);
    let (gbx, gcl) = random_head(&mut Rng::new(31), 2, 3, a_gc.len(), (-2.0, 2.0));
    let gtgts = [
        ImageTargets {
            boxes: vec![xy(3., 4., 22., 27.), xy(14., 10., 30., 18.)],
            labels: vec![0, 2],
            weights: None,
        },
        ImageTargets { boxes: vec![xy(6., 2., 26., 20.)], labels: vec![1], weights: None },
    ];
    let cfg = LossConfig::default();
    let gasg = assign_batch(&gbx, &gcl, &a_gc, &gtgts, &cfg).unwrap();
    grad_check_with(
        |v| Ok(loss_with_assignment(&v[0], &v[1], &a_gc, &gasg, &cfg)?.total),
        &[gbx.clone(), gcl.clone()],
        &GradCheck { eps: 2e-3, atol: 5e-3, rtol: 1e-2, max_checks: 0, ..Default::default() },
    )
    .unwrap();
    let (bx_l, cl_l) = (gbx.requires_grad_(), gcl.requires_grad_());
    let g1 = detection_loss(&bx_l, &cl_l, &a_gc, &gtgts, &cfg).unwrap().total.backward().unwrap();
    let g2 = loss_with_assignment(&bx_l, &cl_l, &a_gc, &gasg, &cfg).unwrap().total.backward().unwrap();
    assert_eq!(
        (f32s(g1.get(&bx_l).unwrap()), f32s(g1.get(&cl_l).unwrap())),
        (f32s(g2.get(&bx_l).unwrap()), f32s(g2.get(&cl_l).unwrap()))
    );
}

#[test]
fn detection_loss_safety_validation_and_determinism() {
    let (mut rng, a64, cfg) = (Rng::new(41), anchors3(64), LossConfig::default());
    let targets = random_targets(&mut rng, &[2, 3], 3, 64.0);
    for (which, bad) in [(0, f32::NAN), (1, f32::INFINITY), (1, f32::NAN), (0, f32::NEG_INFINITY)] {
        let (bx, cl) = random_head(&mut rng, 2, 3, a64.len(), (-3.0, 3.0));
        let poison = |t: &Tensor| {
            let mut v = f32s(t);
            let i = v.len() - 7;
            v[i] = bad;
            tensor(v, t.dims())
        };
        let (bx, cl) = if which == 0 { (poison(&bx), cl) } else { (bx, poison(&cl)) };
        assert!(
            !detection_loss(&bx, &cl, &a64, &targets, &cfg).unwrap().is_finite()
                && !assign_batch(&bx, &cl, &a64, &targets, &cfg).unwrap().inputs_finite
        );
    }
    let ov = detection_loss(
        &Tensor::zeros([4, 64, 1]),
        &Tensor::full([4, 1, 1], 5e37),
        &make_anchors(32, 32, &[32], 0.5),
        &[ImageTargets::default(), ImageTargets::default(), ImageTargets::default(), ImageTargets::default()],
        &cfg,
    )
    .unwrap();
    assert!(ov.items.is_finite() && ov.total_value.is_infinite() && !ov.is_finite());

    let t = targets_from_normalized(
        &[[1., 2., 0.5, 0.25, 0.5, 0.5], [0., 0., 0.1, 0.1, 0.2, 0.1], [1., 1., 0.5, 0.5, 1., 1.]],
        3,
        320,
        640,
    )
    .unwrap();
    assert!(t[0].boxes == [xy(0., 16., 128., 48.)] && t[1].labels == [2, 1] && t[2].is_empty());
    for bad in [
        [3., 0., 0.5, 0.5, 0.1, 0.1],
        [0.5, 0., 0.5, 0.5, 0.1, 0.1],
        [0., -1., 0.5, 0.5, 0.1, 0.1],
        [0., 0., 0.5, 0.5, 0., 0.1],
        [0., 0., f32::NAN, 0.5, 0.1, 0.1],
    ] {
        assert!(targets_from_normalized(&[bad], 3, 320, 640).is_err());
    }
    let (zb, zc, gt) = (Tensor::zeros([2, 64, a64.len()]), Tensor::zeros([2, 3, a64.len()]), |l: u32| {
        ImageTargets { boxes: vec![xy(0., 0., 9., 9.)], labels: vec![l], weights: None }
    });
    assert!(
        detection_loss(&zb, &zc, &a64, &[gt(0), gt(3)], &cfg).is_err()
            && detection_loss(&zb, &zc, &a64, &[gt(0)], &cfg).is_err()
            && detection_loss(&Tensor::zeros([2, 60, a64.len()]), &zc, &a64, &[gt(0), gt(0)], &cfg).is_err()
    );

    let a640 = anchors3(640);
    let run = || {
        let mut r = Rng::new(51);
        let (bx, cl) = random_head(&mut r, 4, 80, a640.len(), (-12.0, 0.0));
        let (bx, cl) = (bx.requires_grad_(), cl.requires_grad_());
        let out = detection_loss(&bx, &cl, &a640, &random_targets(&mut r, &[9, 0, 3, 20], 80, 640.0), &cfg)
            .unwrap();
        let g = out.total.backward().unwrap();
        (
            out.items,
            out.total.item::<f32>().unwrap().to_bits(),
            tensor_bits(g.get(&bx).unwrap()),
            tensor_bits(g.get(&cl).unwrap()),
        )
    };
    let first = run();
    assert!(run() == first && run() == first);
}
