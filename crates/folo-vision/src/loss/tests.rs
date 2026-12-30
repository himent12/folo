//! Unit tests of the loss internals: fused CPU kernels vs composite, confident positives, huge logits,
//! duplicate anchors, finite-difference checks, and fixed-order sums.

use folo_core::testing::{GradCheck, grad_check_with};

use super::terms::{loss_impl, sum_fixed_order};
use super::*;
use crate::decode::make_anchors;

pub(super) use crate::test_util::f32v;
pub(super) fn grad_vec(loss: &Tensor, leaf: &Tensor) -> Vec<f32> {
    f32v(loss.backward().unwrap().get(leaf).unwrap())
}
fn all_fin(v: &[f32]) -> bool {
    v.iter().all(|x| x.is_finite())
}
fn t3_grad(v: Vec<f32>, s: [usize; 3]) -> Tensor {
    Tensor::from_vec(v, s).unwrap().requires_grad_()
}
pub(super) fn boxes(data: &[f32]) -> Tensor {
    Tensor::from_slice(data, [data.len() / 4, 4]).unwrap()
}
fn img_t(boxes: &[[f32; 4]], labels: &[u32]) -> ImageTargets {
    ImageTargets {
        boxes: boxes.iter().map(|&[x1, y1, x2, y2]| Xyxy::new(x1, y1, x2, y2)).collect(),
        labels: labels.to_vec(),
        weights: None,
    }
}
fn lc(f: impl FnOnce(&mut LossConfig)) -> LossConfig {
    let mut cfg = LossConfig::default();
    f(&mut cfg);
    cfg
}
fn cls_only(f: impl FnOnce(&mut LossConfig)) -> LossConfig {
    lc(|c| {
        (c.box_gain, c.dfl_gain, c.cls_gain) = (0.0, 0.0, 1.0);
        f(c);
    })
}
pub(super) fn make_asg(
    b: usize,
    nc: usize,
    a: usize,
    fg: &[(u32, u32, u32, f32)],
    target: Vec<Xyxy>,
) -> BatchAssignment {
    BatchAssignment {
        batch: b,
        num_anchors: a,
        num_classes: nc,
        image: fg.iter().map(|f| f.0).collect(),
        anchor: fg.iter().map(|f| f.1).collect(),
        label: fg.iter().map(|f| f.2).collect(),
        score: fg.iter().map(|f| f.3).collect(),
        target,
        ignore_cls: Vec::new(),
        inputs_finite: true,
    }
}
#[track_caller]
fn assert_nan_poison(bad_row: [f32; 4], bg: &Tensor, f: impl Fn(&Tensor, &Tensor) -> Result<Tensor>) {
    let bp = boxes(&bad_row).requires_grad_();
    let l = f(&bp, bg).unwrap();
    assert!(f32v(&l)[0].is_nan() && grad_vec(&l.sum_all().unwrap(), &bp).iter().all(|v| v.is_nan()));
}
#[track_caller]
fn assert_fused_eq_comp_cls(
    bx: &Tensor,
    cx: &Tensor,
    anchors: &Anchors,
    asg: &BatchAssignment,
    cfg: &LossConfig,
    (atol, rtol): (f32, f32),
    abs_loss_tol: bool,
) {
    let (c1, c2) = (cx.detach().requires_grad_(), cx.detach().requires_grad_());
    let (f, c) = (
        loss_impl(bx, &c1, anchors, asg, cfg, true).unwrap(),
        loss_impl(bx, &c2, anchors, asg, cfg, false).unwrap(),
    );
    if abs_loss_tol {
        assert!((f.items.cls - c.items.cls).abs() < 1e-5, "{cfg:?}: {} vs {}", f.items.cls, c.items.cls);
    } else {
        assert!((f.items.cls - c.items.cls).abs() <= 1e-5 * (1.0 + c.items.cls.abs()), "{cfg:?}");
    }
    let (gf, gc) = (grad_vec(&f.total, &c1), grad_vec(&c.total, &c2));
    for (&x, &y) in gf.iter().zip(&gc) {
        assert!(
            x.is_finite() && y.is_finite() && (x - y).abs() <= atol + rtol * y.abs(),
            "{cfg:?}: {x} vs {y}"
        );
    }
    for &idx in &asg.ignore_cls {
        assert_eq!((gf[idx], gc[idx]), (0.0, 0.0), "{cfg:?}: ignored grad[{idx}]");
    }
}

#[test]
fn fused_matches_composite() {
    let anchors = make_anchors(96, 96, &[8, 16, 32], 0.5);
    let (b, nc, a, r) = (3, 5, anchors.len(), 16);
    let mut rng = folo_core::rng::Rng::seed(3);
    let bx = Tensor::rand_uniform([b, 4 * r, a], 0.0, 4.0, &mut rng).requires_grad_();
    let cx = Tensor::rand_uniform([b, nc, a], -6.0, 3.0, &mut rng).requires_grad_();
    let targets = vec![
        img_t(&[[10.0, 12.0, 60.0, 70.0], [40.0, 5.0, 90.0, 40.0]], &[1, 4]),
        ImageTargets::default(),
        img_t(&[[20.0, 30.0, 34.0, 41.0]], &[0]),
    ];
    let cfg = LossConfig::default();
    let asg = assign_batch(&bx, &cx, &anchors, &targets, &cfg).unwrap();
    assert!(asg.num_fg() > 0);
    let (fused, comp) = (
        loss_impl(&bx, &cx, &anchors, &asg, &cfg, true).unwrap(),
        loss_impl(&bx, &cx, &anchors, &asg, &cfg, false).unwrap(),
    );
    let close = |x: f32, y: f32| (x - y).abs() <= 1e-5 * (1.0 + x.abs().max(y.abs()));
    let (fi, ci) = (fused.items, comp.items);
    assert!(close(fi.box_, ci.box_) && close(fi.cls, ci.cls) && close(fi.dfl, ci.dfl));
    let (gf, gc) = (fused.total.backward().unwrap(), comp.total.backward().unwrap());
    for t in [&bx, &cx] {
        assert!(
            f32v(gf.get(t).unwrap())
                .iter()
                .zip(&f32v(gc.get(t).unwrap()))
                .all(|(x, y)| (x - y).abs() <= 1e-6 + 1e-5 * y.abs())
        );
    }
}

#[test]
fn confident_positives_and_huge_logits_and_duplicates() {
    let anchors = make_anchors(64, 64, &[8], 0.5);
    let (a, fg) = (anchors.len(), [3usize, 17, 40, 63]);
    let mut cls = vec![-30.0f32; 2 * a];
    fg.iter().enumerate().for_each(|(k, &an)| cls[a + an] = 80.4 + 0.1 * k as f32);
    let (cx, bx) = (t3_grad(cls, [1, 2, a]), Tensor::zeros([1, 64, a]));
    let entries: Vec<_> = fg.iter().map(|&an| (0, an as u32, 1, 1.0)).collect();
    let asg = make_asg(1, 2, a, &entries, vec![Xyxy::new(0.0, 0.0, 64.0, 64.0); 4]);
    let want = 0.5 * (2 * a - 4) as f64 * (-30f64).exp().ln_1p() / 4.0;
    for fused in [true, false] {
        let out = loss_impl(&bx, &cx, &anchors, &asg, &LossConfig::default(), fused).unwrap();
        let g = grad_vec(&out.total, &cx);
        assert!(
            out.items.cls >= 0.0
                && (out.items.cls as f64 - want).abs() <= 1e-6 * want
                && fg.iter().all(|&an| g[a + an].abs() < 1e-9)
        );
    }

    let a32_anc = make_anchors(32, 32, &[8], 0.5);
    let a32 = a32_anc.len();
    let mut cls = vec![-5.0f32; a32];
    (cls[2], cls[9]) = (4_294_967_296.0, -4_294_967_296.0);
    let (cx, bx) = (t3_grad(cls, [1, 1, a32]), Tensor::zeros([1, 64, a32]));
    let asg =
        make_asg(1, 1, a32, &[(0, 2, 0, 1.0), (0, 9, 0, 0.0)], vec![Xyxy::new(0.0, 0.0, 32.0, 32.0); 2]);
    let want = 0.5 * (a32 - 2) as f64 * (-5f64).exp().ln_1p();
    for fused in [true, false] {
        let out = loss_impl(&bx, &cx, &a32_anc, &asg, &LossConfig::default(), fused).unwrap();
        let g = grad_vec(&out.total, &cx);
        assert!((out.items.cls as f64 - want).abs() <= 1e-6 * want && (g[2], g[9]) == (0.0, 0.0));
    }
    let dup =
        make_asg(1, 2, a32, &[(0, 5, 0, 0.5), (0, 5, 1, 0.5)], vec![Xyxy::new(0.0, 0.0, 32.0, 32.0); 2]);
    assert!(
        loss_with_assignment(&bx, &Tensor::zeros([1, 2, a32]), &a32_anc, &dup, &LossConfig::default())
            .is_err()
    );

    for n in [1, 4096, 4097, 3 * 4096 + 5, 40_000] {
        let x = Tensor::arange(0.0, n as f32, 1.0).unwrap().mul_scalar(1e-3).unwrap();
        let want = (n as f64 - 1.0) * n as f64 / 2.0 * 1e-3;
        assert!(
            (sum_fixed_order(&x).unwrap().item::<f32>().unwrap() as f64 - want).abs() <= 1e-5 * want.max(1.0)
        );
    }
}

#[test]
fn new_losses_finite_diff_and_edge_cases() {
    let anchors = make_anchors(64, 64, &[8, 16], 0.5);
    let a = anchors.len();
    let targets = vec![img_t(&[[10.0, 12.0, 46.0, 50.0], [22.0, 18.0, 34.0, 30.0]], &[0, 1])];
    let eps = 1e-3f32;
    let assert_fd = |base: &[f32], idxs: &[usize], ana: &[f32], eval: &dyn Fn(Vec<f32>) -> f32| {
        for &idx in idxs {
            let (mut vp, mut vm) = (base.to_vec(), base.to_vec());
            vp[idx] += eps;
            vm[idx] -= eps;
            let num = (eval(vp) - eval(vm)) / (2.0 * eps);
            assert!((ana[idx] - num).abs() <= 5e-3 + 2e-2 * num.abs(), "[{idx}]: {} vs {num}", ana[idx]);
        }
    };
    for (r, seed) in [(16usize, 7u64), (2, 8)] {
        let cfg = lc(|c| (c.box_loss, c.dfl_ot_weight, c.reg_max) = (BoxLossKind::Rpiou, 0.25, r));
        let mut rng = folo_core::rng::Rng::seed(seed);
        let box_v: Vec<f32> = (0..4 * r * a).map(|_| rng.uniform(-2.0, 2.0)).collect();
        let cls_v: Vec<f32> = (0..2 * a).map(|_| rng.uniform(-5.0, 3.0)).collect();
        let (b0, c0) = (t3_grad(box_v.clone(), [1, 4 * r, a]), t3_grad(cls_v.clone(), [1, 2, a]));
        let asg = assign_batch(&b0, &c0, &anchors, &targets, &cfg).unwrap();
        assert!(asg.num_fg() > 0);
        let (out_f, out_c) = (
            loss_impl(&b0, &c0, &anchors, &asg, &cfg, true).unwrap(),
            loss_impl(&b0, &c0, &anchors, &asg, &cfg, false).unwrap(),
        );
        assert!((out_f.total_value - out_c.total_value).abs() <= 1e-4 * out_c.total_value.abs().max(1.0));
        let grads = out_f.total.backward().unwrap();
        let fg_a = asg.anchor[0] as usize;
        let b_idx: Vec<_> = [0, 1, r - 1, r + 2, 2 * r + 1, 3 * r]
            .into_iter()
            .filter(|&c| c < 4 * r)
            .map(|c| c * a + fg_a)
            .collect();
        assert_fd(&box_v, &b_idx, &f32v(grads.get(&b0).unwrap()), &|v| {
            loss_impl(&Tensor::from_vec(v, [1, 4 * r, a]).unwrap(), &c0, &anchors, &asg, &cfg, true)
                .unwrap()
                .total_value
        });
        assert_fd(&cls_v, &[fg_a, a + fg_a, 0, a + 1], &f32v(grads.get(&c0).unwrap()), &|v| {
            loss_impl(&b0, &Tensor::from_vec(v, [1, 2, a]).unwrap(), &anchors, &asg, &cfg, true)
                .unwrap()
                .total_value
        });
    }

    let fg_a = 2 * 8 + 3;
    let (mut eb, mut ec) = (vec![-500.0f32; 64 * a], vec![-25.0f32; 2 * a]);
    (0..4).for_each(|s| eb[(s * 16 + 15) * a + fg_a] = 500.0);
    ec[fg_a] = 25.0;
    let (bx, cx) = (t3_grad(eb, [1, 64, a]), t3_grad(ec, [1, 2, a]));
    let cfg = lc(|c| (c.box_loss, c.dfl_ot_weight) = (BoxLossKind::Rpiou, 0.35));
    let out = detection_loss_host(&bx, &cx, &anchors, &targets, &cfg).unwrap();
    let g = out.total.backward().unwrap();
    let gb = f32v(g.get(&bx).unwrap());
    assert!(
        out.num_fg > 0
            && out.is_finite()
            && all_fin(&gb)
            && (gb[15 * a + fg_a].abs() > 0.0 || gb[fg_a].abs() > 0.0)
            && all_fin(&f32v(g.get(&cx).unwrap()))
    );

    let r4 = 4usize;
    let asg_ot = make_asg(1, 1, a, &[(0, fg_a as u32, 0, 1.0)], vec![Xyxy::new(24.0, 16.0, 32.0, 24.0)]);
    let mut b4 = vec![0.0f32; 4 * r4 * a];
    for s in 0..4 {
        (0..3).for_each(|bin| b4[(s * r4 + bin) * a + fg_a] = -1e8);
    }
    let (bx4, cx1) = (t3_grad(b4, [1, 4 * r4, a]), Tensor::zeros([1, 1, a]).requires_grad_());
    let cfg_base = lc(|c| (c.box_gain, c.cls_gain, c.dfl_gain, c.reg_max) = (0.0, 0.0, 1.0, r4));
    let g_base =
        grad_vec(&loss_with_assignment(&bx4, &cx1, &anchors, &asg_ot, &cfg_base).unwrap().total, &bx4);
    let g_ot = grad_vec(
        &loss_with_assignment(&bx4, &cx1, &anchors, &asg_ot, &LossConfig { dfl_ot_weight: 1.0, ..cfg_base })
            .unwrap()
            .total,
        &bx4,
    );
    let want = [-5.0f32 / 6.0, -5.0 / 6.0, -1.0 / 3.0, 2.0];
    for s in 0..4 {
        let mut sum = 0.0f32;
        for (k, &w) in want.iter().enumerate() {
            let got = (g_ot[(s * r4 + k) * a + fg_a] - g_base[(s * r4 + k) * a + fg_a]) * 4.0;
            sum += got;
            assert!((got - w).abs() < 1e-5);
        }
        assert!(sum.abs() < 1e-5);
    }

    let d_left = f32v(&Tensor::from_slice(&[0.0f32, -2.0], [1, 2]).unwrap().softmax(1).unwrap())[1];
    let a1 = Anchors { points: vec![[d_left, 0.5]], strides: vec![1.0], ..Default::default() };
    let bx2 = Tensor::from_slice(&[0.0f32, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [1, 8, 1]).unwrap();
    let asg1 = make_asg(1, 1, 1, &[(0, 0, 0, 1.0)], vec![Xyxy::new(0.0, 0.0, d_left + 0.5, 1.0)]);
    let cfg_rpi = lc(|c| {
        (c.reg_max, c.box_loss, c.rpiou_kappa, c.rpiou_delta) = (2, BoxLossKind::Rpiou, 1e16, 0.1);
        (c.box_gain, c.cls_gain, c.dfl_gain) = (1.0, 0.0, 0.0);
    });
    assert!(
        loss_with_assignment(&bx2, &Tensor::zeros([1, 1, 1]), &a1, &asg1, &cfg_rpi)
            .unwrap()
            .total_value
            .abs()
            < 1e-6
    );

    let (b2x4, b1x4, b1x3, b4t) =
        (Tensor::zeros([2, 4]), Tensor::zeros([1, 4]), Tensor::zeros([1, 3]), Tensor::zeros([4]));
    for (x, y) in [(&b2x4, &b1x4), (&b1x4, &b2x4), (&b1x3, &b1x3), (&b4t, &b1x4)] {
        assert!(rpiou_loss(x, y, 0.5, 2.0, 0.5).is_err());
    }
}

#[test]
fn vfl_qfl_and_focal_specializations_parity_grad_and_edge_cases() {
    let anchors = make_anchors(64, 64, &[8, 16, 32], 0.5);
    let (b, nc, a, r) = (2, 4, anchors.len(), 16);
    let mut rng = folo_core::rng::Rng::seed(707);
    let (bx, cx) = (
        Tensor::rand_uniform([b, 4 * r, a], 0.0, 3.0, &mut rng),
        Tensor::rand_uniform([b, nc, a], -4.0, 3.0, &mut rng),
    );
    let targets = vec![img_t(&[[8.0, 8.0, 40.0, 44.0]], &[1]), img_t(&[[16.0, 12.0, 56.0, 52.0]], &[3])];
    let base_asg = assign_batch(&bx, &cx, &anchors, &targets, &LossConfig::default()).unwrap();
    assert!(base_asg.num_fg() > 0);
    for cfg in [
        lc(|c| c.mal_gamma = 1.0),
        lc(|c| c.mal_gamma = 2.0),
        lc(|c| (c.cls_loss, c.vfl_alpha, c.vfl_gamma) = (ClsLossKind::Vfl, 0.75, 2.0)),
        lc(|c| (c.cls_loss, c.vfl_gamma) = (ClsLossKind::Vfl, 1.0)),
        lc(|c| (c.cls_loss, c.vfl_alpha, c.vfl_gamma) = (ClsLossKind::Vfl, 0.5, 0.0)),
        lc(|c| (c.cls_loss, c.qfl_beta) = (ClsLossKind::Qfl, 2.0)),
        lc(|c| (c.cls_loss, c.qfl_beta) = (ClsLossKind::Qfl, 1.5)),
        lc(|c| (c.cls_loss, c.qfl_beta) = (ClsLossKind::Qfl, 1.0)),
        lc(|c| (c.cls_loss, c.qfl_beta) = (ClsLossKind::Qfl, 0.0)),
    ] {
        assert_fused_eq_comp_cls(&bx, &cx, &anchors, &base_asg, &cfg, (2e-5, 2e-4), false);
    }

    let sa_anc = make_anchors(32, 32, &[16, 32], 0.5);
    let sa = sa_anc.len();
    let (sbox, scls) = (
        Tensor::rand_uniform([1, 16, sa], 0.0, 2.0, &mut rng),
        Tensor::rand_uniform([1, 2, sa], -2.0, 2.0, &mut rng),
    );
    let sasg = make_asg(
        1,
        2,
        sa,
        &[(0, 0, 0, 0.7), (0, sa as u32 - 1, 1, 0.35)],
        vec![Xyxy::new(2.0, 2.0, 20.0, 22.0), Xyxy::new(6.0, 6.0, 28.0, 28.0)],
    );
    let gopt = GradCheck { eps: 2e-3, atol: 2e-3, rtol: 2e-2, max_checks: 16, seed: 11 };
    for kind in [ClsLossKind::Vfl, ClsLossKind::Qfl] {
        let cfg = cls_only(|c| (c.reg_max, c.cls_loss, c.qfl_beta) = (4, kind, 2.0));
        for fused in [true, false] {
            grad_check_with(
                |x| Ok(loss_impl(&sbox, &x[0], &sa_anc, &sasg, &cfg, fused)?.total),
                std::slice::from_ref(&scls),
                &gopt,
            )
            .unwrap();
        }
    }

    let p_t = 0.75f32;
    let c_ex = Tensor::from_vec(vec![(p_t / (1.0 - p_t)).ln()], [1, 1, 1]).unwrap().requires_grad_();
    let a1 = Anchors { points: vec![[0.5, 0.5]], strides: vec![1.0], ..Default::default() };
    let asg1 = make_asg(1, 1, 1, &[(0, 0, 0, p_t)], vec![Xyxy::new(0.0, 0.0, 1.0, 1.0)]);
    for qfl_beta in [1.0, 1.5, 2.0] {
        let qcfg = cls_only(|c| (c.reg_max, c.cls_loss, c.qfl_beta) = (2, ClsLossKind::Qfl, qfl_beta));
        let gs: Vec<f32> = [true, false]
            .into_iter()
            .map(|fused| {
                let out = loss_impl(&Tensor::zeros([1, 8, 1]), &c_ex, &a1, &asg1, &qcfg, fused).unwrap();
                let g = grad_vec(&out.total, &c_ex)[0];
                assert!(out.items.cls.abs() < 1e-6 && g.is_finite() && g.abs() < 1e-5);
                g
            })
            .collect();
        assert!((gs[0] - gs[1]).abs() < 1e-6);
    }

    let empty2 = BatchAssignment { batch: 1, num_classes: 1, num_anchors: 2, ..Default::default() };
    let a2 = Anchors { points: vec![[0.5, 0.5], [1.5, 0.5]], strides: vec![8.0, 8.0], ..Default::default() };
    for cfg in [
        cls_only(|c| c.mal_gamma = 1.0),
        cls_only(|c| c.mal_gamma = 2.0),
        cls_only(|c| (c.cls_loss, c.vfl_gamma) = (ClsLossKind::Vfl, 2.0)),
    ] {
        let cx_nan = Tensor::from_slice(&[-2.0f32, f32::NAN], [1, 1, 2]).unwrap().requires_grad_();
        let out = loss_impl(&Tensor::zeros([1, 64, 2]), &cx_nan, &a2, &empty2, &cfg, true).unwrap();
        assert!(out.items.cls.is_nan() && grad_vec(&out.total, &cx_nan)[1].is_nan());
    }
    let (bx_big, cx_big) =
        (Tensor::zeros([1, 64, 1]), Tensor::from_slice(&[-2.0f32], [1, 1, 1]).unwrap().requires_grad_());
    let empty1 = BatchAssignment { batch: 1, num_classes: 1, num_anchors: 1, ..Default::default() };
    let vfl_cfg = cls_only(|c| (c.cls_loss, c.vfl_alpha, c.vfl_gamma) = (ClsLossKind::Vfl, 2.0, 2.0));
    let out_big = loss_impl(&bx_big, &cx_big, &a1, &empty1, &vfl_cfg, true).unwrap();
    let g_big = grad_vec(&out_big.total.mul_scalar(2e38).unwrap(), &cx_big)[0];
    assert!(g_big.is_finite() && g_big > 1e36 && g_big < 3e36, "expected ~1.95e36, got {g_big}");
    for gamma in [1.0f32, 2.0] {
        for up in [f32::INFINITY, f32::NAN] {
            let cx_sat = Tensor::from_slice(&[-120.0f32], [1, 1, 1]).unwrap().requires_grad_();
            let out_sat =
                loss_impl(&bx_big, &cx_sat, &a1, &empty1, &cls_only(|c| c.mal_gamma = gamma), true).unwrap();
            assert!(grad_vec(&out_sat.total.mul_scalar(up).unwrap(), &cx_sat)[0].is_nan());
        }
    }
}

#[test]
fn nwd_zero_seed_preserves_opposite_gradient_signs() {
    let input = || Tensor::from_slice(&[0.0f32, 0.0, 2.0, 2.0], [1, 4]).unwrap().requires_grad_();
    let (a, b) = (input(), input());
    let scale = Tensor::from_slice(&[12.8f32], [1]).unwrap();
    let loss = nwd_loss(&a, &b, &scale).unwrap();
    for seed in [0.0f32, -0.0] {
        let grads = loss.backward_with(&Tensor::from_slice(&[seed], [1]).unwrap()).unwrap();
        for (t, want) in [(&a, seed), (&b, -seed)] {
            let values = grads.get(t).unwrap().to_vec::<f32>().unwrap();
            assert_eq!(values.len(), 4);
            assert!(values.iter().all(|v| v.to_bits() == want.to_bits()), "{values:?} vs {want}");
        }
    }
}

#[test]
fn inner_ciou_wiou_v3_and_ciou_parity_grad_and_validation() {
    let b1 = boxes(&[
        2.0, 3.0, 14.0, 17.0, 10.0, 10.0, 30.0, 26.0, 1.0, 2.0, 6.0, 9.0, 100.0, 0.0, 100.00001, 1.0,
    ]);
    let b2 = boxes(&[
        3.0, 2.0, 15.0, 18.0, 14.0, 12.0, 32.0, 29.0, 8.0, 8.0, 15.0, 16.0, 100.0, 0.0, 100.00001, 1.0,
    ]);
    let l_ciou = f32v(&ciou(&b1, &b2).unwrap().rsub_scalar(1.0).unwrap());
    let l_in1 = f32v(&inner_ciou_loss(&b1, &b2, 1.0).unwrap());
    assert!(l_ciou.iter().zip(&l_in1).all(|(a, b)| (a - b).abs() < 1e-6));

    let inv_p = boxes(&[0.0, 0.0, 1.0, -1e-7, 5.0, 0.0, 1.0, 4.0]).requires_grad_();
    let l_inv = inner_ciou_loss(&inv_p, &boxes(&[0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 4.0, 4.0]), 0.7).unwrap();
    assert!(all_fin(&f32v(&l_inv)) && all_fin(&grad_vec(&l_inv.sum_all().unwrap(), &inv_p)));

    let (sq1, sq2) = (boxes(&[2.0, 3.0, 14.0, 15.0]), boxes(&[4.0, 5.0, 16.0, 17.0]));
    grad_check_with(
        |x| inner_ciou_loss(&x[0], &sq2, 0.7)?.sum_all(),
        &[sq1],
        &GradCheck { eps: 2e-3, atol: 2e-3, rtol: 2e-2, max_checks: 4, seed: 5 },
    )
    .unwrap();
    let b1_leaf = b1.detach().requires_grad_();
    let gi = grad_vec(&inner_ciou_loss(&b1_leaf, &b2, 0.7).unwrap().sum_all().unwrap(), &b1_leaf);
    assert!(all_fin(&gi) && gi.iter().any(|v| v.abs() > 1e-4));

    let (wp, wg, gt1) = (
        boxes(&[0.0, 0.0, 10.0, 10.0, 1.5, 1.5, 11.5, 11.5, 30.0, 30.0, 40.0, 40.0]),
        boxes(&[0.0, 0.0, 10.0, 10.0, 0.0, 0.0, 10.0, 10.0, 0.0, 0.0, 10.0, 10.0]),
        boxes(&[0.0, 0.0, 10.0, 10.0]),
    );
    let wiou = |p: &Tensor, g: &Tensor, m: f32| wiou_v3_loss(p, g, 1.9, 3.0, m);
    let lw = f32v(&wiou(&wp, &wg, 0.5).unwrap());
    let l_good = f32v(&wiou(&boxes(&[0.2, 0.2, 10.0, 10.0]), &gt1, 0.5).unwrap())[0];
    let l_bad = f32v(&wiou(&boxes(&[20.0, 20.0, 30.0, 30.0]), &gt1, 0.5).unwrap())[0];
    assert!(
        lw.iter().all(|v| v.is_finite() && *v >= 0.0)
            && lw[0] < 1e-5
            && l_good > 0.0
            && l_bad > l_good * 10.0
    );

    let bg = boxes(&[0.0, 0.0, 2.0, 2.0]);
    for bad in [[f32::NAN, 0.0, 2.0, 2.0], [f32::INFINITY, 20.0, 30.0, 30.0]] {
        assert_nan_poison(bad, &bg, |p, g| wiou(p, g, 1.0));
        assert_nan_poison(bad, &bg, |p, g| inner_ciou_loss(p, g, 0.7));
    }
    let (bad5, ok2, ok1) = (Tensor::zeros([2, 5]), Tensor::zeros([2, 4]), Tensor::zeros([1, 4]));
    assert!(inner_ciou_loss(&bad5, &ok2, 0.7).is_err() && inner_ciou_loss(&ok2, &ok1, 0.7).is_err());
    assert!(
        wiou(&bad5, &ok2, 1.0).is_err() && wiou(&ok2, &ok1, 1.0).is_err() && wiou(&ok2, &ok2, 0.0).is_err()
    );

    let tiny = boxes(&[0.0, 0.0, 1e-3, 1e-3]);
    let outl =
        f32v(&wiou(&boxes(&[0.0, 0.0, 1.0, 1.0]), &boxes(&[10.0, 10.0, 11.0, 11.0]), 1e-4).unwrap())[0];
    assert!(f32v(&wiou(&tiny, &tiny, 1.0).unwrap())[0] == 0.0 && outl.is_finite() && outl < 1e-10);
    let c1 = |v: f32| Tensor::from_slice(&[v], [1]).unwrap();
    assert!(
        f32v(&nwd_loss(&tiny, &tiny, &c1(12.8)).unwrap())[0] == 0.0
            && nwd_loss(&tiny, &tiny, &c1(0.0)).is_err()
            && nwd_loss(&tiny, &tiny, &c1(-1.0)).is_err()
    );

    let (nb1, nb2, nc) = (
        boxes(&[2.0, 3.0, 10.0, 12.0, 0.0, 0.0, 1.0, 1.0]),
        boxes(&[3.5, 2.5, 11.5, 13.0, 6.0, 7.0, 7.0, 8.0]),
        Tensor::from_slice(&[12.8f32, 8.0], [2]).unwrap(),
    );
    assert!(f32v(&nwd_loss(&nb1, &nb2, &nc).unwrap()).iter().all(|&v| v.is_finite() && v > 0.0 && v < 1.0));
    grad_check_with(
        |x| nwd_loss(&x[0], &x[1], &x[2])?.sum_all(),
        &[nb1, nb2, nc],
        &GradCheck { eps: 1e-3, atol: 1e-4, rtol: 2e-2, ..GradCheck::default() },
    )
    .unwrap();

    let (w_pair, w_tgt) = (boxes(&[1.0, 2.0, 11.0, 14.0]), boxes(&[2.5, 3.0, 13.0, 15.0]));
    let w_leaf = w_pair.detach().requires_grad_();
    let l0 = wiou(&w_leaf, &w_tgt, 1.0).unwrap().sum_all().unwrap();
    let (v0, gw) = (l0.item::<f32>().unwrap(), grad_vec(&l0, &w_leaf));
    let stepped: Vec<f32> = f32v(&w_pair).iter().zip(&gw).map(|(p, g)| p - 0.1 * g).collect();
    let v1 = wiou(&Tensor::from_vec(stepped, [1, 4]).unwrap(), &w_tgt, 1.0)
        .unwrap()
        .sum_all()
        .unwrap()
        .item::<f32>()
        .unwrap();
    assert!(gw.iter().all(|v| v.is_finite()) && gw.iter().any(|v| v.abs() > 1e-4) && v1 < v0);

    let (bad_rank, empty) = (Tensor::zeros([4]), Tensor::zeros([0, 4]));
    assert!(ciou(&bad_rank, &bg).is_err() && ciou(&empty, &empty).unwrap().dims() == [0]);
    let inv = boxes(&[5.0, 2.0, 1.0, 2.0 - 1e-7]).requires_grad_();
    let c = ciou(&inv, &boxes(&[0.0, 0.0, 4.0, 4.0])).unwrap();
    assert!(f32v(&c)[0].is_finite() && grad_vec(&c.sum_all().unwrap(), &inv).iter().all(|v| v.is_finite()));
    for (beta, kappa, d0) in
        [(-0.1, 2.0, 0.5), (1.1, 2.0, 0.5), (f32::NAN, 2.0, 0.5), (0.5, 0.0, 0.5), (0.5, 2.0, 0.0)]
    {
        assert!(rpiou_loss(&bg, &bg, beta, kappa, d0).is_err());
    }
    assert!(
        rpiou_loss(&bad_rank, &bg, 0.5, 2.0, 0.5).is_err()
            && rpiou_loss(&empty, &empty, 0.5, 2.0, 0.5).unwrap().dims() == [0]
    );
    let b1 = boxes(&[0.0, 0.0, 2.0, 2.0, f32::NAN, 0.0, 2.0, 2.0]).requires_grad_();
    let b2 = boxes(&[0.0, 0.0, 2.0, 2.0, 0.0, 0.0, 2.0, 2.0]);
    let out = rpiou_loss(&b1, &b2, 0.5, 2.0, 0.5).unwrap();
    let ov = f32v(&out);
    assert!(ov[0].is_finite() && ov[1].is_nan());
    let g = grad_vec(
        &out.mul(&Tensor::from_slice(&[1.0f32, 0.0], [2]).unwrap()).unwrap().sum_all().unwrap(),
        &b1,
    );
    assert!(all_fin(&g[..4]) && g[4..].iter().all(|v| v.is_nan()));

    let anchors = make_anchors(64, 64, &[8, 16, 32], 0.5);
    let mut rng = folo_core::rng::Rng::seed(99);
    let bx = Tensor::rand_uniform([1, 64, anchors.len()], 0.0, 3.0, &mut rng).requires_grad_();
    let cx = Tensor::rand_uniform([1, 3, anchors.len()], -3.0, 2.0, &mut rng).requires_grad_();
    let targets = vec![img_t(&[[10.0, 10.0, 42.0, 46.0]], &[0])];
    for cfg in [
        lc(|c| (c.cls_loss, c.box_loss, c.inner_ratio) = (ClsLossKind::Vfl, BoxLossKind::InnerCiou, 0.7)),
        lc(|c| {
            (c.cls_loss, c.box_loss, c.wiou_alpha, c.wiou_delta) =
                (ClsLossKind::Qfl, BoxLossKind::WiouV3, 1.9, 3.0)
        }),
    ] {
        assert!(!device_loss_supported(&bx, &cfg));
        let out = detection_loss(&bx, &cx, &anchors, &targets, &cfg).unwrap();
        assert!(out.is_finite() && out.mean_iou_loss.is_some() == (cfg.box_loss == BoxLossKind::WiouV3));
        assert!(out.mean_iou_loss.is_none_or(|m| m.is_finite() && (0.0..=1.0).contains(&m)));
        let g = out.total.backward().unwrap();
        assert!(all_fin(&f32v(g.get(&bx).unwrap())) && all_fin(&f32v(g.get(&cx).unwrap())));
        crate::test_util::assert_serde_rt(&cfg);
    }

    let def_json = serde_json::to_string(&LossConfig::default()).unwrap();
    for key in [
        "cls_loss",
        "vfl_alpha",
        "vfl_gamma",
        "qfl_beta",
        "inner_ratio",
        "wiou_alpha",
        "wiou_delta",
        "wiou_momentum",
    ] {
        assert!(def_json.contains(key));
    }
    assert_eq!(serde_json::from_str::<LossConfig>("{}").unwrap(), LossConfig::default());
    let bad_fns: &[fn(&mut LossConfig)] = &[
        |c| c.mal_gamma = -0.5,
        |c| c.mal_gamma = f32::NAN,
        |c| c.mal_gamma = 5.5,
        |c| (c.cls_loss, c.mal_gamma) = (ClsLossKind::Vfl, 1.0),
        |c| c.vfl_alpha = 0.0,
        |c| c.vfl_gamma = -0.1,
        |c| c.qfl_beta = 0.5,
        |c| c.inner_ratio = 0.4,
        |c| c.inner_ratio = 1.6,
        |c| c.wiou_alpha = 1.0,
        |c| c.wiou_delta = 0.0,
        |c| c.wiou_momentum = -0.01,
        |c| c.wiou_momentum = 1.1,
        |c| c.nwd_weight = -0.1,
        |c| c.nwd_weight = 1.1,
        |c| c.nwd_weight = f32::NAN,
        |c| c.tal.nwd_weight = -0.1,
        |c| c.tal.nwd_weight = 1.1,
        |c| c.tal.nwd_weight = f32::NAN,
    ];
    for f in bad_fns {
        let bad_c = lc(f);
        assert!(
            bad_c.validate_params().is_err() && detection_loss(&bx, &cx, &anchors, &targets, &bad_c).is_err()
        );
    }
}

#[test]
fn ignore_cls_fused_matches_composite_across_cls_losses() {
    let anchors = make_anchors(32, 32, &[8], 0.5);
    let (b, nc, r, a) = (2usize, 3usize, 4usize, anchors.len());
    let mut rng = folo_core::rng::Rng::seed(9911);
    let bx = Tensor::rand_uniform([b, 4 * r, a], -1.0, 1.0, &mut rng);
    let cx = Tensor::rand_uniform([b, nc, a], -2.5, 2.5, &mut rng);

    let mut asg_mix =
        make_asg(b, nc, a, &[(0, 2, 0, 0.7), (1, 5, 2, 0.4)], vec![Xyxy::new(4.0, 4.0, 20.0, 20.0); 2]);
    asg_mix.ignore_cls = vec![1, a + 3, 2 * a + 3, nc * a + 4, (nc + 1) * a + 4];
    let mut asg_empty_fg = BatchAssignment {
        batch: b,
        num_anchors: a,
        num_classes: nc,
        inputs_finite: true,
        ..Default::default()
    };
    asg_empty_fg.ignore_cls = vec![0, a + 1, (nc + 2) * a + 7];

    for asg in [&asg_mix, &asg_empty_fg] {
        for cfg in [
            lc(|c| c.reg_max = r),
            lc(|c| (c.reg_max, c.mal_gamma) = (r, 2.0)),
            lc(|c| (c.reg_max, c.cls_loss) = (r, ClsLossKind::Vfl)),
            lc(|c| (c.reg_max, c.cls_loss) = (r, ClsLossKind::Qfl)),
        ] {
            assert_fused_eq_comp_cls(&bx, &cx, &anchors, asg, &cfg, (1e-5, 1e-4), true);
        }
    }

    let mut bad = asg_empty_fg;
    bad.ignore_cls.push(b * nc * a);
    assert!(loss_impl(&bx, &cx, &anchors, &bad, &lc(|c| c.reg_max = r), true).is_err());
}

#[test]
fn head_inputs_stay_f16_only_for_a_sole_device_consumer() {
    let anchors = make_anchors(64, 64, &[8, 16, 32], 0.5);
    let mut rng = folo_core::rng::Rng::seed(31);
    let head = |ch: usize, lo, hi, rng: &mut _| {
        Tensor::rand_uniform([1, ch, anchors.len()], lo, hi, rng).to_dtype(DType::F16).unwrap()
    };
    let (bx, cx) = (head(64, 0.0, 3.0, &mut rng), head(3, -3.0, 2.0, &mut rng));
    let dtypes = |b: &Tensor, c: &Tensor, cfg: &LossConfig, shared| {
        let (b, c) = loss_head_inputs(b, c, cfg, shared).unwrap();
        (b.dtype(), c.dtype())
    };
    let (cfg, f32s) = (LossConfig::default(), (DType::F32, DType::F32));
    assert_eq!(dtypes(&bx, &cx, &cfg, false), f32s, "the host loss takes f32");
    assert!(detection_loss(&bx, &cx, &anchors, &[img_t(&[], &[])], &cfg).is_err());

    let Some(dev) = crate::test_util::test_gpu() else { return };
    let leaf = |t: &Tensor| t.to_device(dev).unwrap().detach().requires_grad_();
    let (b_leaf, c_leaf) = (leaf(&bx), leaf(&cx));
    assert_eq!(dtypes(&b_leaf, &c_leaf, &cfg, false), (DType::F16, DType::F16));
    assert_eq!(dtypes(&b_leaf, &c_leaf, &cfg, true), f32s, "gradients that are summed stay f32");
    let host_only = lc(|c| c.box_loss = BoxLossKind::InnerCiou);
    assert_eq!(dtypes(&b_leaf, &c_leaf, &host_only, false), f32s);

    let targets = [img_t(&[[10.0, 10.0, 42.0, 46.0]], &[0])];
    let run = |shared| {
        let (b, c) = loss_head_inputs(&b_leaf, &c_leaf, &cfg, shared).unwrap();
        let out = detection_loss(&b, &c, &anchors, &targets, &cfg).unwrap();
        let grads = out.total.backward().unwrap();
        let grad = |t| f32v(&grads.get(t).unwrap().to_dtype(DType::F32).unwrap());
        (out.total_value, out.num_fg, grad(&b_leaf), grad(&c_leaf))
    };
    let native = run(false);
    assert!(native.1 > 0 && native.2.iter().any(|&g| g != 0.0));
    assert_eq!(native, run(true), "f16 heads give the f32 copies' loss and rounded gradients");
}
