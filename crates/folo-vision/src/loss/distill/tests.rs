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
    assert_eq!((c.cls_gain, c.dfl_gain, c.temperature, c.cross_kd_gain), (0.5, 1.5, 4.0, 0.0));
    let json = serde_json::to_string(&c).unwrap();
    assert!(!json.contains("cross_kd_gain"), "default 0.0 must be omitted from serde: {json}");
    let mut with_cross = c.clone();
    with_cross.cross_kd_gain = 0.75;
    assert!(with_cross.validate().is_ok());
    let rt: DistillConfig = serde_json::from_str(&serde_json::to_string(&with_cross).unwrap()).unwrap();
    assert_eq!(rt.cross_kd_gain, 0.75);
    for bad in [-0.1, f32::NAN, f32::INFINITY, 1.1e6] {
        let mut b = c.clone();
        b.cross_kd_gain = bad;
        assert!(b.validate().is_err(), "expected invalid cross_kd_gain={bad}");
    }
}

#[test]
fn cross_kd_loss_matches_scaled_distill_zero_and_gpu_parity() {
    let anchors = make_anchors(64, 64, &[8, 16, 32], 0.5);
    let (b, nc, a) = (2, 3, anchors.len());
    let ((sb, sc), (tb, tc)) = (raw(31, b, nc, a), raw(32, b, nc, a));
    let asg = asg_of(b, nc, a, &[(0, 5, 1, 0.7), (0, 30, 2, 0.4), (1, 70, 0, 0.9)]);
    let tss = asg.target_score_sum() as f32;
    let targets = targets_of(&tb, &tc, 4.0);

    // 1. Disabled (`cross_kd_gain == 0.0`) yields exact 0 loss and 0 grads even with NaN/Inf inputs.
    let mut poison_b = vec![0.0f32; sb.numel()];
    poison_b[0] = f32::NAN;
    poison_b[1] = f32::INFINITY;
    let pb = Tensor::from_vec(poison_b, sb.shape().clone()).unwrap().requires_grad_();
    let pc = sc.detach().requires_grad_();
    let zero_cfg = cfg(0.5, 1.5, 4.0);
    let z = cross_kd_loss(&pb, &pc, &targets, tss, &zero_cfg).unwrap();
    assert_eq!((z.cls, z.dfl, z.total.item::<f32>().unwrap()), (0.0, 0.0, 0.0));
    let zg = z.total.backward().unwrap();
    assert!(f32v(zg.get(&pb).unwrap()).iter().all(|&v| v == 0.0));
    assert!(f32v(zg.get(&pc).unwrap()).iter().all(|&v| v == 0.0));

    // 2. Non-zero `cross_kd_gain` scales both value and gradients identically to `distill_loss`,
    //    including BCKD + GT-verify, and passes finite-difference gradient check.
    let mut c_cross = cfg(0.5, 1.5, 4.0);
    c_cross.cross_kd_gain = 0.6;
    c_cross.bckd_gamma = 1.0;
    c_cross.gt_verify = true;
    let vw = gt_verify_weights_cpu(&sb, &tb, &anchors, &asg, R).unwrap();
    let (bx1, cx1) = (sb.detach().requires_grad_(), sc.detach().requires_grad_());
    let got = cross_kd_loss_with_context(&bx1, &cx1, &targets, tss, &c_cross, Some(&asg), Some(&vw)).unwrap();
    let (bx2, cx2) = (sb.detach().requires_grad_(), sc.detach().requires_grad_());
    let base_cfg = DistillConfig { cross_kd_gain: 0.0, ..c_cross.clone() };
    let base =
        distill_loss_with_context(&bx2, &cx2, &targets, tss, &base_cfg, Some(&asg), Some(&vw)).unwrap();
    assert!((got.cls - base.cls * 0.6).abs() < 1e-5);
    assert!((got.dfl - base.dfl * 0.6).abs() < 1e-5);
    let (g1, g2) = (grads(&got, &[&bx1, &cx1]), grads(&base, &[&bx2, &cx2]));
    for (a_g, b_g) in g1.iter().zip(&g2) {
        let scaled: Vec<f32> = b_g.iter().map(|v| v * 0.6).collect();
        assert!(max_abs_diff(a_g, &scaled) < 1e-5);
    }

    let ((sb_s, sc_s), (tb_s, tc_s)) = (raw(33, 2, 3, 5), raw(34, 2, 3, 5));
    let t_s = targets_of(&tb_s, &tc_s, 3.0);
    let mut gc_cfg = cfg(0.5, 1.5, 3.0);
    gc_cfg.cross_kd_gain = 0.75;
    grad_check_with(
        |v| Ok(cross_kd_loss(&v[0], &v[1], &t_s, 1.0, &gc_cfg)?.total),
        &[sb_s, sc_s],
        &GradCheck { eps: 1e-2, atol: 2e-4, rtol: 1e-2, max_checks: 0, ..GradCheck::default() },
    )
    .unwrap();

    // 3. GPU fused vs CPU parity (when a non-software GPU adapter is present).
    if let Ok(ctx) = folo_gpu::GpuContext::shared()
        && ctx.summary().device_type != "Cpu"
        && let Ok(dev) = folo_gpu::init()
    {
        let mut gpu_cfg = cfg(0.5, 1.5, 4.0);
        gpu_cfg.cross_kd_gain = 0.6;
        for bckd_gamma in [0.0f32, 1.0] {
            gpu_cfg.bckd_gamma = bckd_gamma;
            let (cb, cc) = (sb.detach().requires_grad_(), sc.detach().requires_grad_());
            let cpu_out = cross_kd_loss_with_context(&cb, &cc, &targets, tss, &gpu_cfg, None, None).unwrap();
            let cpu_g = grads(&cpu_out, &[&cb, &cc]);

            let (gb, gc) = (
                sb.to_device(dev).unwrap().detach().requires_grad_(),
                sc.to_device(dev).unwrap().detach().requires_grad_(),
            );
            let (gtb, gtc) = (tb.to_device(dev).unwrap(), tc.to_device(dev).unwrap());
            let gpu_out = cross_kd_loss_fused(&gb, &gc, &gtb, &gtc, tss, &gpu_cfg).unwrap();
            assert!((gpu_out.cls - cpu_out.cls).abs() < 1e-4, "bckd={bckd_gamma}");
            assert!((gpu_out.dfl - cpu_out.dfl).abs() < 1e-4, "bckd={bckd_gamma}");
            let gpu_g = grads(&gpu_out, &[&gb, &gc]);
            assert!(max_abs_diff(&gpu_g[0], &cpu_g[0]) < 1e-4, "box grad bckd={bckd_gamma}");
            assert!(max_abs_diff(&gpu_g[1], &cpu_g[1]) < 1e-4, "cls grad bckd={bckd_gamma}");
        }
    }
}
