//! The distillation term against finite differences and its closed-form gradients, its zero at a teacher equal to
//! the student, the blended-target identity with the supervised BCE, its `w_m` weighting for an `o2o` student, and
//! the validation of its settings.

use folo_core::Tensor;
use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};

use super::*;
use crate::boxes::Xyxy;
use crate::decode::make_anchors;
use crate::loss::tests::{f32v, make_asg};
use crate::loss::{BatchAssignment, LossConfig, loss_with_assignment, step_loss};

const R: usize = 16;

fn raw(seed: u64, b: usize, nc: usize, a: usize) -> (Tensor, Tensor) {
    let mut rng = Rng::seed(seed);
    (Tensor::randn([b, 4 * R, a], 0.0, 2.0, &mut rng), Tensor::rand_uniform([b, nc, a], -6.0, 3.0, &mut rng))
}
fn targets_of(bx: &Tensor, cx: &Tensor, temp: f32) -> DistillTargets {
    DistillTargets::new(&TeacherView::new(bx, cx, R, temp).unwrap()).unwrap()
}
fn cfg(cls_gain: f32, dfl_gain: f32, temperature: f32) -> DistillConfig {
    DistillConfig { cls_gain, dfl_gain, temperature, ..DistillConfig::new("t.folo") }
}
fn asg_of(b: usize, nc: usize, a: usize, fg: &[(u32, u32, u32, f32)]) -> BatchAssignment {
    make_asg(b, nc, a, fg, vec![Xyxy::new(4.0, 6.0, 30.0, 40.0); fg.len()])
}
fn grads(loss: &DistillLoss, of: &[&Tensor]) -> Vec<Vec<f32>> {
    let g = loss.total.backward().unwrap();
    of.iter().map(|t| f32v(g.get(t).unwrap())).collect()
}
fn max_abs_diff(x: &[f32], y: &[f32]) -> f32 {
    assert_eq!(x.len(), y.len());
    assert!(x.iter().chain(y).all(|v| v.is_finite()), "non-finite value");
    x.iter().zip(y).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
}

#[test]
#[should_panic(expected = "non-finite value")]
fn max_abs_diff_fails_on_nan() {
    max_abs_diff(&[0.0, f32::NAN], &[0.0, 0.0]);
}

#[test]
fn gradients_match_finite_differences() {
    let ((sb, sc), (tb, tc)) = (raw(1, 2, 3, 5), raw(2, 2, 3, 5));
    let opts = GradCheck { eps: 1e-2, atol: 2e-4, rtol: 1e-2, max_checks: 0, ..GradCheck::default() };
    for temp in [1.0, 3.0] {
        let (t, c) = (targets_of(&tb, &tc, temp), cfg(0.5, 1.5, temp));
        grad_check_with(
            |v| Ok(distill_loss(&v[0], &v[1], &t, 1.0, &c)?.total),
            &[sb.clone(), sc.clone()],
            &opts,
        )
        .unwrap();
    }
}

#[test]
fn gradients_are_the_closed_form() {
    let (b, nc, n, a) = (2, 3, 2.5f32, make_anchors(64, 96, &[8, 16, 32], 0.5).len());
    let ((sb, sc), (tb, tc)) = (raw(3, b, nc, a), raw(4, b, nc, a));
    let (p, xs) = (f32v(&tc.sigmoid().unwrap()), f32v(&sc.sigmoid().unwrap()));
    let q = f32v(&tc.sigmoid().unwrap().max(1, false).unwrap());
    for temp in [1.0f32, 3.0] {
        let (x, z, c, t) = (
            sc.detach().requires_grad_(),
            sb.detach().requires_grad_(),
            cfg(0.25, 1.5, temp),
            targets_of(&tb, &tc, temp),
        );
        let g = grads(&distill_loss(&z, &x, &t, n, &c).unwrap(), &[&x, &z]);
        let want_c: Vec<f32> = xs.iter().zip(&p).map(|(s, p)| b as f32 * c.cls_gain * (s - p) / n).collect();
        assert!(max_abs_diff(&g[0], &want_c) < 1e-6);
        let soft = |t: &Tensor| {
            f32v(&t.reshape([b, 4, R, a]).unwrap().div_scalar(temp).unwrap().softmax(2).unwrap())
        };
        let (ss, st) = (soft(&sb), soft(&tb));
        let want_b: Vec<f32> = (0..ss.len())
            .map(|i| {
                b as f32 * c.dfl_gain * temp * q[(i / (4 * R * a)) * a + i % a] * (ss[i] - st[i]) / (4.0 * n)
            })
            .collect();
        assert!(max_abs_diff(&g[1], &want_b) < 1e-6);
    }
}

#[test]
fn a_teacher_equal_to_the_student_teaches_nothing() {
    let a = make_anchors(64, 64, &[8, 16, 32], 0.5).len();
    let (sb, sc) = raw(5, 2, 4, a);
    for temp in [1.0, 2.0] {
        let (x, z) = (sc.detach().requires_grad_(), sb.detach().requires_grad_());
        let out = distill_loss(&z, &x, &targets_of(&sb, &sc, temp), 4.0, &cfg(0.5, 1.5, temp)).unwrap();
        assert!(out.cls.abs() < 1e-5 && out.dfl.abs() < 1e-5);
        assert!(grads(&out, &[&x, &z]).iter().flatten().all(|v| v.abs() < 1e-6));
    }
    let (tb, tc) = raw(6, 2, 4, a);
    let out = distill_loss(&sb, &sc, &targets_of(&tb, &tc, 1.0), 4.0, &cfg(0.5, 1.5, 1.0)).unwrap();
    assert!(out.cls > 1e-2 && out.dfl > 1e-2);
}

#[test]
fn class_term_is_a_blended_bce_target() {
    let anchors = make_anchors(64, 64, &[8, 16, 32], 0.5);
    let (b, nc, a) = (2, 3, anchors.len());
    let ((sb, sc), (tb, tc)) = (raw(7, b, nc, a), raw(8, b, nc, a));
    let fg = [(0u32, 5u32, 1u32, 0.7f32), (0, 30, 2, 0.4), (1, 70, 0, 0.9), (1, 80, 1, 0.2)];
    let asg = asg_of(b, nc, a, &fg);
    let (tss, g, lam) = (asg.target_score_sum() as f32, 0.5f32, 0.25f32);
    let x = sc.detach().requires_grad_();
    let sup =
        loss_with_assignment(&sb, &x, &anchors, &asg, &LossConfig { cls_gain: g, ..LossConfig::default() })
            .unwrap();
    let kd = distill_loss(&sb, &x, &targets_of(&tb, &tc, 1.0), tss, &cfg(lam, 0.0, 1.0)).unwrap();
    let got = f32v(sup.total.add(&kd.total).unwrap().backward().unwrap().get(&x).unwrap());

    let p = f32v(&tc.sigmoid().unwrap());
    let mut hard = vec![0f32; b * nc * a];
    fg.iter().for_each(|&(i, an, c, s)| hard[(i as usize * nc + c as usize) * a + an as usize] = s);
    let blend = Tensor::from_vec(
        hard.iter().zip(&p).map(|(t, p)| (g * t + lam * p) / (g + lam)).collect(),
        [b, nc, a],
    )
    .unwrap();
    let y = sc.detach().requires_grad_();
    let ref_l = y
        .softplus()
        .unwrap()
        .sub(&y.mul(&blend).unwrap())
        .unwrap()
        .sum_all()
        .unwrap()
        .mul_scalar((g + lam) / tss * b as f32)
        .unwrap();
    assert!(max_abs_diff(&got, &f32v(ref_l.backward().unwrap().get(&y).unwrap())) < 1e-6);

    let z = sc.detach().requires_grad_();
    let sup_only = loss_with_assignment(
        &sb,
        &z,
        &anchors,
        &asg,
        &LossConfig { cls_gain: g + lam, ..LossConfig::default() },
    )
    .unwrap();
    assert!(max_abs_diff(&got, &f32v(sup_only.total.backward().unwrap().get(&z).unwrap())) > 1e-3);
}

#[test]
fn an_o2o_student_weights_the_term_by_w_m() {
    let anchors = make_anchors(64, 64, &[8, 16, 32], 0.5);
    let (b, nc, a) = (2, 3, anchors.len());
    let ((sb, sc), (ob, oc), (tb, tc)) = (raw(9, b, nc, a), raw(10, b, nc, a), raw(11, b, nc, a));
    let asg = asg_of(b, nc, a, &[(0, 5, 1, 0.7), (1, 70, 0, 0.9)]);
    let (t, c) = (targets_of(&tb, &tc, 4.0), cfg(0.5, 1.5, 4.0));
    let step = |teacher: bool, w_m: Option<f32>| {
        let (x, z) = (sc.detach().requires_grad_(), sb.detach().requires_grad_());
        let sup = loss_with_assignment(&z, &x, &anchors, &asg, &LossConfig::default()).unwrap();
        let kd = distill_loss(&z, &x, &t, sup.target_score_sum, &c).unwrap();
        let o2o = loss_with_assignment(&ob, &oc, &anchors, &asg, &LossConfig::o2o()).unwrap();
        let g = step_loss(sup, teacher.then_some(&kd), w_m.map(|w| (&o2o, w)), b)
            .unwrap()
            .total
            .backward()
            .unwrap();
        [&x, &z].map(|v| f32v(g.get(v).unwrap()))
    };
    let from_teacher = |w_m: Option<f32>| {
        let (w, wo) = (step(true, w_m), step(false, w_m));
        [0, 1].map(|i| w[i].iter().zip(&wo[i]).map(|(p, q)| p - q).collect::<Vec<f32>>())
    };
    let o2m = from_teacher(None);
    assert!(o2m.iter().all(|g| g.iter().any(|v| v.abs() > 1e-3)));
    for e in [0, 10, 19] {
        let w_m = crate::loss::o2m_weight(e, 20);
        for (got, base) in from_teacher(Some(w_m)).iter().zip(&o2m) {
            let want: Vec<f32> = base.iter().map(|v| w_m * v).collect();
            assert!(max_abs_diff(got, &want) < 1e-5);
        }
    }
}

#[test]
fn config_is_validated() {
    assert!(DistillConfig::new("folo-s-coco").validate().is_ok());
    for c in [
        DistillConfig::default(),
        cfg(0.5, 1.5, 0.0),
        cfg(0.5, 1.5, f32::NAN),
        cfg(-0.1, 1.5, 4.0),
        cfg(0.5, f32::INFINITY, 4.0),
        cfg(1.1e6, 1.5, 4.0),
        cfg(0.5, 3e38, 4.0),
        cfg(0.5, 1.5, 0.049),
        cfg(0.5, 1.5, 100.5),
    ] {
        assert!(c.validate().is_err(), "{c:?}");
    }
    for c in [cfg(0.0, 1e6, 0.05), cfg(1e6, 0.0, 100.0)] {
        assert!(c.validate().is_ok(), "{c:?}");
    }
    let c: DistillConfig = serde_json::from_str(r#"{"teacher":"t.folo"}"#).unwrap();
    assert_eq!((c.cls_gain, c.dfl_gain, c.temperature), (0.5, 1.5, 4.0));
}
