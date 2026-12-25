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
    assert!(DistillConfig::new("folo-s").validate().is_ok());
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
    assert_eq!(
        (c.cls_gain, c.dfl_gain, c.temperature, c.cross_kd_gain, c.cwd_gain, c.cwd_temperature, c.iou_gain),
        (0.5, 1.5, 4.0, 0.0, 0.0, DEFAULT_CWD_TEMPERATURE, 0.0)
    );
    let json = serde_json::to_string(&c).unwrap();
    assert!(!json.contains("cross_kd_gain"), "default 0.0 must be omitted from serde: {json}");
    assert!(!json.contains("cwd_gain"), "default 0.0 must be omitted from serde: {json}");
    assert!(!json.contains("cwd_temperature"), "default 4.0 must be omitted from serde: {json}");
    assert!(!json.contains("iou_gain"), "default 0.0 must be omitted from serde: {json}");
    let with_cross = DistillConfig {
        cross_kd_gain: 0.75,
        cwd_gain: 0.5,
        cwd_temperature: 2.5,
        iou_gain: 1.25,
        ..c.clone()
    };
    assert!(with_cross.validate().is_ok());
    let rt: DistillConfig = serde_json::from_str(&serde_json::to_string(&with_cross).unwrap()).unwrap();
    assert_eq!((rt.cross_kd_gain, rt.cwd_gain, rt.cwd_temperature, rt.iou_gain), (0.75, 0.5, 2.5, 1.25));
    for bad in [-0.1, f32::NAN, f32::INFINITY, 1.1e6] {
        assert!(DistillConfig { cross_kd_gain: bad, ..c.clone() }.validate().is_err(), "cross_kd_gain={bad}");
        assert!(DistillConfig { cwd_gain: bad, ..c.clone() }.validate().is_err(), "cwd_gain={bad}");
        assert!(DistillConfig { iou_gain: bad, ..c.clone() }.validate().is_err(), "iou_gain={bad}");
    }
    for bad_t in [0.0, -1.0, f32::NAN, f32::INFINITY, 0.049, 100.5] {
        assert!(
            DistillConfig { cwd_temperature: bad_t, ..c.clone() }.validate().is_err(),
            "cwd_temperature={bad_t}"
        );
    }
    for ok_t in [0.05, 100.0] {
        assert!(DistillConfig { cwd_temperature: ok_t, ..c.clone() }.validate().is_ok());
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
    let c_cross =
        DistillConfig { cross_kd_gain: 0.6, bckd_gamma: 1.0, gt_verify: true, ..cfg(0.5, 1.5, 4.0) };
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
    let gc_cfg = DistillConfig { cross_kd_gain: 0.75, ..cfg(0.5, 1.5, 3.0) };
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

fn rand_pyramid(seed: u64, b: usize, chs: [usize; 3], hws: [(usize, usize); 3]) -> [Tensor; 3] {
    let mut rng = Rng::seed(seed);
    [
        Tensor::randn([b, chs[0], hws[0].0, hws[0].1], 0.0, 1.5, &mut rng),
        Tensor::randn([b, chs[1], hws[1].0, hws[1].1], 0.0, 1.5, &mut rng),
        Tensor::randn([b, chs[2], hws[2].0, hws[2].1], 0.0, 1.5, &mut rng),
    ]
}

#[test]
fn cwd_loss_matches_finite_differences_properties_and_gpu_parity() {
    let chs = [4, 6, 8];
    let hws = [(4, 4), (3, 3), (2, 2)];
    let s = rand_pyramid(41, 2, chs, hws);
    let t = rand_pyramid(42, 2, chs, hws);

    // 1. Finite-difference gradient check on CPU across multiple temperatures.
    let opts = GradCheck { eps: 1e-2, atol: 2e-4, rtol: 1e-2, max_checks: 0, ..GradCheck::default() };
    for temp in [1.0, 4.0] {
        grad_check_with(
            |v| cwd_loss(&[v[0].clone(), v[1].clone(), v[2].clone()], &t, temp, 0.75),
            &[s[0].clone(), s[1].clone(), s[2].clone()],
            &opts,
        )
        .unwrap();
    }

    // 2. Identical student & teacher features yield ~0 loss and ~0 gradients (including low T = 0.05 where
    //    `softmax` underflows to subnormals/zero; exact `log_softmax` stays finite and exact).
    for temp in [4.0f32, 0.05] {
        let s_eq =
            [s[0].detach().requires_grad_(), s[1].detach().requires_grad_(), s[2].detach().requires_grad_()];
        let loss_eq = cwd_loss(&s_eq, &s, temp, 1.0).unwrap();
        assert!(loss_eq.item::<f32>().unwrap().abs() < 1e-5, "T={temp}");
        let g_eq = loss_eq.backward().unwrap();
        for feat in &s_eq {
            assert!(f32v(g_eq.get(feat).unwrap()).iter().all(|v| v.abs() < 1e-6), "T={temp}");
        }
    }

    // 3. Distinct features give positive loss, non-zero student grads, and ZERO teacher grads.
    let s_req =
        [s[0].detach().requires_grad_(), s[1].detach().requires_grad_(), s[2].detach().requires_grad_()];
    let t_req =
        [t[0].detach().requires_grad_(), t[1].detach().requires_grad_(), t[2].detach().requires_grad_()];
    let loss_pos = cwd_loss(&s_req, &t_req, 4.0, 1.25).unwrap();
    let val = loss_pos.item::<f32>().unwrap();
    assert!(val.is_finite() && val > 1e-2, "expected positive CWD loss, got {val}");
    let g_pos = loss_pos.backward().unwrap();
    for l in 0..3 {
        let sg = f32v(g_pos.get(&s_req[l]).unwrap());
        assert!(sg.iter().any(|v| v.abs() > 1e-4), "student level {l} must have non-zero grad");
        assert!(g_pos.get(&t_req[l]).is_none(), "teacher level {l} must never receive gradients");
    }

    // 4. gain == 0.0 yields exact 0 loss and 0 grads even with NaN/Inf inputs.
    let mut poison = vec![0.0f32; s[0].numel()];
    poison[0] = f32::NAN;
    poison[1] = f32::INFINITY;
    let p0 = Tensor::from_vec(poison, s[0].shape().clone()).unwrap().requires_grad_();
    let p_s = [p0.clone(), s[1].detach().requires_grad_(), s[2].detach().requires_grad_()];
    let z = cwd_loss(&p_s, &t, 4.0, 0.0).unwrap();
    assert_eq!(z.item::<f32>().unwrap(), 0.0);
    let gz = z.backward().unwrap();
    for feat in &p_s {
        assert!(f32v(gz.get(feat).unwrap()).iter().all(|&v| v == 0.0));
    }

    // 5. Validation errors.
    assert!(cwd_loss(&s, &t, 0.0, 1.0).is_err());
    assert!(cwd_loss(&s, &t, -2.0, 1.0).is_err());
    assert!(cwd_loss(&s, &t, f32::NAN, 1.0).is_err());
    assert!(cwd_loss(&s, &t, 4.0, -0.1).is_err());
    assert!(cwd_loss(&s, &t, 4.0, f32::INFINITY).is_err());
    let wrong_shape = [s[0].reshape([2, 4, 16]).unwrap(), s[1].clone(), s[2].clone()];
    assert!(cwd_loss(&wrong_shape, &t, 4.0, 1.0).is_err());
    let wrong_t = [Tensor::zeros([2, 5, 4, 4]), t[1].clone(), t[2].clone()];
    assert!(cwd_loss(&s, &wrong_t, 4.0, 1.0).is_err());

    // 6. CPU vs GPU numerical parity (forward + backward across all 3 levels).
    if let Ok(ctx) = folo_gpu::GpuContext::shared()
        && ctx.summary().device_type != "Cpu"
        && let Ok(dev) = folo_gpu::init()
    {
        for temp in [1.0f32, 4.0] {
            let cs = [
                s[0].detach().requires_grad_(),
                s[1].detach().requires_grad_(),
                s[2].detach().requires_grad_(),
            ];
            let cpu_loss = cwd_loss(&cs, &t, temp, 0.75).unwrap();
            let cpu_val = cpu_loss.item::<f32>().unwrap();
            let cpu_g = cpu_loss.backward().unwrap();

            let gs = [
                s[0].to_device(dev).unwrap().detach().requires_grad_(),
                s[1].to_device(dev).unwrap().detach().requires_grad_(),
                s[2].to_device(dev).unwrap().detach().requires_grad_(),
            ];
            let gt =
                [t[0].to_device(dev).unwrap(), t[1].to_device(dev).unwrap(), t[2].to_device(dev).unwrap()];
            let gpu_loss = cwd_loss(&gs, &gt, temp, 0.75).unwrap();
            let gpu_val = gpu_loss.item::<f32>().unwrap();
            assert!(
                (gpu_val - cpu_val).abs() < 1e-4,
                "CWD GPU value mismatch T={temp}: {gpu_val} vs {cpu_val}"
            );
            let gpu_g = gpu_loss.backward().unwrap();
            for l in 0..3 {
                assert!(
                    max_abs_diff(&f32v(gpu_g.get(&gs[l]).unwrap()), &f32v(cpu_g.get(&cs[l]).unwrap())) < 1e-4,
                    "CWD GPU grad mismatch level {l} T={temp}"
                );
            }
        }
    }
}

#[test]
fn distill_adapters_init_projection_groups_and_namespaces() {
    use crate::model::v2::CrossKdFeatures;
    use folo_nn::Module;
    use folo_nn::optim::StandardGroups;

    let mut rng = Rng::seed(55);
    // Same-width CWD adapters initialize to exact identity; matching CrossKD widths stay None.
    let same =
        DistillAdapters::new(Some(([4, 6, 8], [4, 6, 8])), Some(((32, 64), (32, 64))), &mut rng).unwrap();
    assert!(same.has_cwd() && !same.has_cross_kd());
    let pyr = rand_pyramid(56, 2, [4, 6, 8], [(4, 4), (3, 3), (2, 2)]);
    let proj_same = same.project_pyramid(&pyr).unwrap();
    for l in 0..3 {
        assert!(max_abs_diff(&f32v(&proj_same[l]), &f32v(&pyr[l])) < 1e-6);
    }

    // Cross-scale CWD + CrossKD adapters project shapes cleanly and route weight->decay, bias->bias.
    let both =
        DistillAdapters::new(Some(([4, 6, 8], [8, 12, 16])), Some(((8, 12), (16, 24))), &mut rng).unwrap();
    assert!(both.has_cwd() && both.has_cross_kd());
    let names: Vec<String> = both.named_tensors().into_iter().map(|nt| nt.name).collect();
    assert_eq!(names.len(), 18, "3 cwd + 3 cross_box + 3 cross_cls, each weight+bias");
    assert!(names.iter().all(|n| n.starts_with("distill_adapter.")));
    let sg = StandardGroups::from_module(&both);
    assert_eq!((sg.decay.len(), sg.bn.len(), sg.bias.len()), (9, 0, 9));

    let s_pyr = [
        pyr[0].detach().requires_grad_(),
        pyr[1].detach().requires_grad_(),
        pyr[2].detach().requires_grad_(),
    ];
    let proj_pyr = both.project_pyramid(&s_pyr).unwrap();
    assert_eq!(proj_pyr[0].dims(), &[2, 8, 4, 4]);
    assert_eq!(proj_pyr[1].dims(), &[2, 12, 3, 3]);
    assert_eq!(proj_pyr[2].dims(), &[2, 16, 2, 2]);
    let s_cross = CrossKdFeatures {
        box_feats: rand_pyramid(57, 2, [8, 8, 8], [(4, 4), (2, 2), (1, 1)]),
        cls_feats: rand_pyramid(58, 2, [12, 12, 12], [(4, 4), (2, 2), (1, 1)]),
    };
    let proj_cross = both.project_cross_features(&s_cross).unwrap();
    assert_eq!(proj_cross.box_feats[0].dims(), &[2, 16, 4, 4]);
    assert_eq!(proj_cross.cls_feats[2].dims(), &[2, 24, 1, 1]);

    // Gradients flow into both CWD/CrossKD adapter parameters and projected features.
    let mut sum = proj_pyr[0].square().unwrap().mean_all().unwrap();
    for t in proj_pyr[1..].iter().chain(&proj_cross.box_feats).chain(&proj_cross.cls_feats) {
        sum = sum.add(&t.square().unwrap().mean_all().unwrap()).unwrap();
    }
    let g = sum.backward().unwrap();
    for p in both.parameters() {
        assert!(g.get(&p).is_some(), "every adapter param must receive gradients");
    }
    for f in &s_pyr {
        assert!(g.get(f).is_some(), "input pyramid must receive gradients");
    }

    // Empty when both None or only matching CrossKD.
    assert!(DistillAdapters::from_seed(None, None, 1).unwrap().is_none());
    assert!(DistillAdapters::from_seed(None, Some(((32, 64), (32, 64))), 1).unwrap().is_none());

    // Standalone VFM P5 adapter (`distill_adapter.vfm_p5.{weight,bias}`) + StandardGroups + projection.
    let vfm_only = DistillAdapters::from_seed_with_vfm(None, None, Some((8, 12)), 7).unwrap().unwrap();
    assert!(
        !vfm_only.has_cwd()
            && !vfm_only.has_cross_kd()
            && vfm_only.has_vfm()
            && vfm_only.has_vfm_p5()
            && !vfm_only.has_vfm_p4()
    );
    let vfm_names: Vec<String> = vfm_only.named_tensors().into_iter().map(|nt| nt.name).collect();
    assert_eq!(vfm_names, vec!["distill_adapter.vfm_p5.weight", "distill_adapter.vfm_p5.bias"]);
    let vfm_sg = StandardGroups::from_module(&vfm_only);
    assert_eq!((vfm_sg.decay.len(), vfm_sg.bn.len(), vfm_sg.bias.len()), (1, 0, 1));
    let p5_in = pyr[2].detach().requires_grad_();
    let p5_proj = vfm_only.project_vfm_p5(&p5_in).unwrap();
    assert_eq!(p5_proj.dims(), &[2, 12, 2, 2]);
    assert!(vfm_only.project_vfm_p4(&pyr[1]).is_err());
    let gv = p5_proj.square().unwrap().mean_all().unwrap().backward().unwrap();
    for p in vfm_only.parameters() {
        assert!(gv.get(&p).is_some(), "vfm_p5 adapter param must receive gradients");
    }
    assert!(gv.get(&p5_in).is_some(), "P5 input must receive gradients");

    // Dual-scale VFM P5 + P4 adapters: preserves bit-identical `vfm_p5` init and attaches `distill_adapter.vfm_p4.*`.
    let vfm_dual = DistillAdapters::from_seed_with_vfm_scales(None, None, Some((8, 12)), Some((6, 12)), 7)
        .unwrap()
        .unwrap();
    assert!(vfm_dual.has_vfm() && vfm_dual.has_vfm_p5() && vfm_dual.has_vfm_p4());
    let dual_names: Vec<String> = vfm_dual.named_tensors().into_iter().map(|nt| nt.name).collect();
    assert_eq!(
        dual_names,
        vec![
            "distill_adapter.vfm_p5.weight",
            "distill_adapter.vfm_p5.bias",
            "distill_adapter.vfm_p4.weight",
            "distill_adapter.vfm_p4.bias",
        ]
    );
    assert_eq!(
        f32v(&vfm_dual.vfm_p5.as_ref().unwrap().weight),
        f32v(&vfm_only.vfm_p5.as_ref().unwrap().weight),
        "attaching vfm_p4 must not perturb vfm_p5 init"
    );
    let dual_sg = StandardGroups::from_module(&vfm_dual);
    assert_eq!((dual_sg.decay.len(), dual_sg.bn.len(), dual_sg.bias.len()), (2, 0, 2));
    let p4_in = pyr[1].detach().requires_grad_();
    let p4_proj = vfm_dual.project_vfm_p4(&p4_in).unwrap();
    assert_eq!(p4_proj.dims(), &[2, 12, 3, 3]);
    let gp4 = p4_proj.square().unwrap().mean_all().unwrap().backward().unwrap();
    assert!(gp4.get(&vfm_dual.vfm_p4.as_ref().unwrap().weight).is_some());
    assert!(gp4.get(&p4_in).is_some());

    // Standalone VFM P4-only adapter.
    let vfm_p4_only =
        DistillAdapters::from_seed_with_vfm_scales(None, None, None, Some((6, 12)), 7).unwrap().unwrap();
    assert!(vfm_p4_only.has_vfm() && !vfm_p4_only.has_vfm_p5() && vfm_p4_only.has_vfm_p4());
    assert!(vfm_p4_only.project_vfm_p5(&pyr[2]).is_err());
    assert_eq!(vfm_p4_only.project_vfm_p4(&pyr[1]).unwrap().dims(), &[2, 12, 3, 3]);
}

#[test]
fn vfm_config_validation_and_serde() {
    // Standalone VFM P5 without detector teacher is valid.
    let standalone = DistillConfig::new_vfm("/data/vfm_train,/data/vfm_unlabeled", 1.0);
    assert!(
        !standalone.has_teacher()
            && standalone.has_vfm()
            && standalone.has_vfm_p5()
            && !standalone.has_vfm_p4()
    );
    assert!(standalone.has_any_active_term());
    assert!(standalone.validate().is_ok());

    // Standalone VFM P4 (`vfm_gain == 0.0, vfm_p4_gain > 0.0`) and dual-scale P4+P5 are both valid.
    let p4_only = DistillConfig::new_vfm_dual("/data/vfm", 0.0, 0.5);
    assert!(!p4_only.has_teacher() && p4_only.has_vfm() && !p4_only.has_vfm_p5() && p4_only.has_vfm_p4());
    assert!(p4_only.has_any_active_term() && p4_only.validate().is_ok());
    let dual = DistillConfig::new_vfm_dual("/data/vfm", 1.0, 0.5);
    assert!(dual.has_vfm() && dual.has_vfm_p5() && dual.has_vfm_p4() && dual.validate().is_ok());
    assert_eq!(serde_json::from_str::<DistillConfig>(&serde_json::to_string(&dual).unwrap()).unwrap(), dual);

    // Default teacher config omits vfm_dir, vfm_gain, and vfm_p4_gain from JSON.
    let teacher_only = DistillConfig::new("folo-s");
    let json = serde_json::to_string(&teacher_only).unwrap();
    assert!(
        !json.contains("vfm_dir") && !json.contains("vfm_gain") && !json.contains("vfm_p4_gain"),
        "{json}"
    );

    // Round-trip standalone & combined configs.
    let rt: DistillConfig = serde_json::from_str(&serde_json::to_string(&standalone).unwrap()).unwrap();
    assert_eq!(rt, standalone);
    let combined = DistillConfig {
        vfm_dir: Some("/data/vfm".into()),
        vfm_gain: 0.75,
        vfm_p4_gain: 0.5,
        cwd_gain: 0.5,
        ..DistillConfig::new("folo-s")
    };
    assert!(combined.has_teacher() && combined.has_vfm() && combined.has_vfm_p4());
    assert!(combined.validate().is_ok());

    // Invalid combinations rejected.
    for bad in [
        DistillConfig { vfm_gain: 1.0, ..DistillConfig::new("folo-s") }, // vfm_gain > 0 without vfm_dir
        DistillConfig { vfm_p4_gain: 0.5, ..DistillConfig::new("folo-s") }, // vfm_p4_gain > 0 without vfm_dir
        DistillConfig { vfm_p4_gain: 0.5, ..DistillConfig::default() }, // vfm_p4_gain > 0 without vfm_dir or teacher
        DistillConfig { vfm_dir: Some("  ".into()), vfm_gain: 1.0, ..DistillConfig::default() },
        DistillConfig { vfm_dir: Some("  ".into()), vfm_p4_gain: 0.5, ..DistillConfig::default() },
        DistillConfig { vfm_dir: Some("/data/vfm".into()), vfm_gain: 0.0, ..DistillConfig::default() },
        DistillConfig { vfm_dir: Some("/data/vfm".into()), vfm_gain: -0.1, ..DistillConfig::default() },
        DistillConfig { vfm_dir: Some("/data/vfm".into()), vfm_p4_gain: -0.1, ..DistillConfig::default() },
        DistillConfig { vfm_dir: Some("/data/vfm".into()), vfm_gain: f32::NAN, ..DistillConfig::default() },
        DistillConfig {
            vfm_dir: Some("/data/vfm".into()),
            vfm_p4_gain: f32::NAN,
            ..DistillConfig::default()
        },
        DistillConfig {
            vfm_dir: Some("/data/vfm".into()),
            vfm_p4_gain: f32::INFINITY,
            ..DistillConfig::default()
        },
        DistillConfig { vfm_dir: Some("/data/vfm".into()), vfm_gain: 1.1e6, ..DistillConfig::default() },
        DistillConfig { vfm_dir: Some("/data/vfm".into()), vfm_p4_gain: 1.1e6, ..DistillConfig::default() },
        DistillConfig { cwd_gain: 0.5, ..standalone.clone() }, // cwd without teacher
        DistillConfig { cross_kd_gain: 0.5, ..standalone },    // cross_kd without teacher
        DistillConfig { cwd_gain: 0.5, ..p4_only.clone() },    // cwd without teacher (P4-only)
        DistillConfig { cross_kd_gain: 0.5, ..p4_only },       // cross_kd without teacher (P4-only)
    ] {
        assert!(bad.validate().is_err(), "{bad:?}");
    }
}

#[test]
fn vfm_cosine_loss_grad_check_properties_edge_cases_and_gpu_parity() {
    let mut rng = Rng::seed(71);
    let (b, c_s, c_v, h, w) = (2, 6, 8, 3, 4);
    let pred = Tensor::randn([b, c_v, h, w], 0.0, 1.2, &mut rng);
    let target = Tensor::randn([b, c_v, h, w], 0.0, 1.2, &mut rng);
    let full_mask = Tensor::ones([b, 1, h, w]);
    let mut part_mask_vec = vec![0.0f32; b * h * w];
    for (i, slot) in part_mask_vec.iter_mut().enumerate() {
        if i % 3 != 0 {
            *slot = 1.0;
        }
    }
    let part_mask = Tensor::from_vec(part_mask_vec, [b, 1, h, w]).unwrap();

    // 1. CPU finite-difference gradient check on `vfm_cosine_loss` (full + partial mask) and `vfm_p5_cosine_loss`.
    let opts = GradCheck { eps: 1e-2, atol: 2e-4, rtol: 1e-2, max_checks: 0, ..GradCheck::default() };
    for mask in [&full_mask, &part_mask] {
        grad_check_with(|v| vfm_cosine_loss(&v[0], &target, mask, 0.75), std::slice::from_ref(&pred), &opts)
            .unwrap();
    }
    let p5 = Tensor::randn([b, c_s, h, w], 0.0, 1.0, &mut rng);
    let ad = DistillAdapters::from_seed_with_vfm_scales(None, None, Some((c_s, c_v)), Some((c_s, c_v)), 72)
        .unwrap()
        .unwrap();
    grad_check_with(
        |v| vfm_p5_cosine_loss(&v[0], ad.vfm_p5.as_ref().unwrap(), &target, &part_mask, 0.75),
        std::slice::from_ref(&p5),
        &opts,
    )
    .unwrap();
    grad_check_with(
        |v| vfm_p4_cosine_loss(&v[0], ad.vfm_p4.as_ref().unwrap(), &target, &part_mask, 0.5),
        std::slice::from_ref(&p5),
        &opts,
    )
    .unwrap();

    // 2. Exact cosine identities: parallel (scale-invariant) -> ~0, orthogonal -> gain*B, opposite -> 2*gain*B.
    let aligned = target.mul_scalar(3.5).unwrap().detach().requires_grad_();
    let l_eq = vfm_cosine_loss(&aligned, &target, &full_mask, 1.25).unwrap();
    assert!(l_eq.item::<f32>().unwrap().abs() < 1e-5);
    let g_eq = l_eq.backward().unwrap();
    assert!(f32v(g_eq.get(&aligned).unwrap()).iter().all(|v| v.abs() < 1e-5));

    let mut e0 = vec![0.0f32; b * c_v * h * w];
    let mut e1 = vec![0.0f32; b * c_v * h * w];
    let hw = h * w;
    for bi in 0..b {
        for pos in 0..hw {
            e0[(bi * c_v) * hw + pos] = 2.0;
            e1[(bi * c_v + 1) * hw + pos] = 3.0;
        }
    }
    let t0 = Tensor::from_vec(e0, [b, c_v, h, w]).unwrap();
    let t1 = Tensor::from_vec(e1, [b, c_v, h, w]).unwrap();
    let l_orth = vfm_cosine_loss(&t0, &t1, &part_mask, 0.75).unwrap().item::<f32>().unwrap();
    assert!((l_orth - 0.75 * b as f32).abs() < 1e-5, "orthogonal loss {l_orth}");
    let l_opp = vfm_cosine_loss(&t0.neg().unwrap(), &t0, &part_mask, 0.75).unwrap().item::<f32>().unwrap();
    assert!((l_opp - 1.5 * b as f32).abs() < 1e-5, "opposite loss {l_opp}");

    // Target and mask never receive gradients.
    let p_req = pred.detach().requires_grad_();
    let t_req = target.detach().requires_grad_();
    let m_req = part_mask.detach().requires_grad_();
    let g_pos = vfm_cosine_loss(&p_req, &t_req, &m_req, 1.0).unwrap().backward().unwrap();
    assert!(f32v(g_pos.get(&p_req).unwrap()).iter().any(|v| v.abs() > 1e-4));
    assert!(g_pos.get(&t_req).is_none() && g_pos.get(&m_req).is_none());

    // 3. Zero-gain, empty-mask, and masked-cell NaN/Inf safety on CPU (and GPU below).
    let zero_mask = Tensor::zeros([b, 1, h, w]);
    let zero_pred = Tensor::zeros([b, c_v, h, w]).requires_grad_();
    let l_empty = vfm_cosine_loss(&zero_pred, &target, &zero_mask, 1.0).unwrap();
    assert_eq!(l_empty.item::<f32>().unwrap(), 0.0);
    let g_empty = l_empty.backward().unwrap();
    assert!(f32v(g_empty.get(&zero_pred).unwrap()).iter().all(|&v| v == 0.0));

    let mut poison = f32v(&pred);
    poison[0] = f32::NAN;
    poison[1] = f32::INFINITY;
    let p_poison = Tensor::from_vec(poison, pred.shape().clone()).unwrap().requires_grad_();
    let l_zero_gain = vfm_cosine_loss(&p_poison, &target, &full_mask, 0.0).unwrap();
    assert_eq!(l_zero_gain.item::<f32>().unwrap(), 0.0);
    let g_zg = l_zero_gain.backward().unwrap();
    assert!(f32v(g_zg.get(&p_poison).unwrap()).iter().all(|&v| v == 0.0));

    // All-zero mask with NaN/Inf in pred and target yields exact 0.0 loss and exact 0.0 grads.
    let mut poison_all_p = vec![f32::NAN; pred.numel()];
    poison_all_p[0] = f32::INFINITY;
    poison_all_p[1] = f32::NEG_INFINITY;
    let mut poison_all_t = vec![f32::NEG_INFINITY; target.numel()];
    poison_all_t[0] = f32::NAN;
    let t_poison_all = Tensor::from_vec(poison_all_t, target.shape().clone()).unwrap();
    let p_poison_all = Tensor::from_vec(poison_all_p.clone(), pred.shape().clone()).unwrap().requires_grad_();
    let l_empty_nan = vfm_cosine_loss(&p_poison_all, &t_poison_all, &zero_mask, 1.0).unwrap();
    assert_eq!(l_empty_nan.item::<f32>().unwrap(), 0.0);
    let g_empty_nan = l_empty_nan.backward().unwrap();
    assert!(f32v(g_empty_nan.get(&p_poison_all).unwrap()).iter().all(|&v| v == 0.0));

    // Partial mask with NaN/Inf on masked cells (where part_mask == 0, i.e., `i % 3 == 0`) matches clean inputs.
    let clean_p = pred.detach().requires_grad_();
    let clean_l = vfm_cosine_loss(&clean_p, &target, &part_mask, 0.75).unwrap();
    let clean_v = clean_l.item::<f32>().unwrap();
    let clean_g = f32v(clean_l.backward().unwrap().get(&clean_p).unwrap());

    let mut masked_p_vec = f32v(&pred);
    let mut masked_t_vec = f32v(&target);
    let mut part_mask_nan_vec = f32v(&part_mask);
    for bi in 0..b {
        for pos in 0..hw {
            let m_idx = bi * hw + pos;
            if part_mask_nan_vec[m_idx] == 0.0 {
                if pos == 0 {
                    part_mask_nan_vec[m_idx] = f32::NAN;
                }
                for ch in 0..c_v {
                    let idx = (bi * c_v + ch) * hw + pos;
                    masked_p_vec[idx] = if (ch + pos) % 2 == 0 { f32::NAN } else { f32::INFINITY };
                    masked_t_vec[idx] = if ch % 2 == 0 { f32::NEG_INFINITY } else { f32::NAN };
                }
            }
        }
    }
    let masked_p_base = Tensor::from_vec(masked_p_vec, pred.shape().clone()).unwrap();
    let masked_t = Tensor::from_vec(masked_t_vec, target.shape().clone()).unwrap();
    let part_mask_nan = Tensor::from_vec(part_mask_nan_vec, part_mask.shape().clone()).unwrap();
    let mp = masked_p_base.detach().requires_grad_();
    let ml = vfm_cosine_loss(&mp, &masked_t, &part_mask_nan, 0.75).unwrap();
    assert!((ml.item::<f32>().unwrap() - clean_v).abs() < 1e-6);
    let mg = f32v(ml.backward().unwrap().get(&mp).unwrap());
    assert!(max_abs_diff(&mg, &clean_g) < 1e-6);

    // 4. Validation errors.
    assert!(vfm_cosine_loss(&pred, &target, &full_mask, -0.1).is_err());
    assert!(vfm_cosine_loss(&pred, &target, &full_mask, f32::NAN).is_err());
    assert!(vfm_cosine_loss(&pred, &Tensor::zeros([b, c_v + 1, h, w]), &full_mask, 1.0).is_err());
    assert!(vfm_cosine_loss(&pred, &target, &Tensor::ones([b, 2, h, w]), 1.0).is_err());

    // 5. CPU vs GPU numerical parity (partial mask, empty mask, and NaN/Inf on masked cells).
    if let Ok(ctx) = folo_gpu::GpuContext::shared()
        && ctx.summary().device_type != "Cpu"
        && let Ok(dev) = folo_gpu::init()
    {
        for (name, p_in, t_in, mask) in [
            ("partial", &pred, &target, &part_mask),
            ("empty", &pred, &target, &zero_mask),
            ("empty_nan", &p_poison_all, &t_poison_all, &zero_mask),
            ("partial_masked_nan", &masked_p_base, &masked_t, &part_mask_nan),
        ] {
            let cp = p_in.detach().requires_grad_();
            let cpu_l = vfm_cosine_loss(&cp, t_in, mask, 0.75).unwrap();
            let cpu_v = cpu_l.item::<f32>().unwrap();
            let cpu_g = f32v(cpu_l.backward().unwrap().get(&cp).unwrap());

            let gp = p_in.to_device(dev).unwrap().detach().requires_grad_();
            let gt = t_in.to_device(dev).unwrap();
            let gm = mask.to_device(dev).unwrap();
            let gpu_l = vfm_cosine_loss(&gp, &gt, &gm, 0.75).unwrap();
            let gpu_v = gpu_l.item::<f32>().unwrap();
            assert!(
                gpu_v.is_finite() && (gpu_v - cpu_v).abs() < 1e-4,
                "VFM GPU value mismatch ({name}): {gpu_v} vs {cpu_v}"
            );
            let gpu_g = f32v(gpu_l.backward().unwrap().get(&gp).unwrap());
            assert!(max_abs_diff(&gpu_g, &cpu_g) < 1e-4, "VFM GPU grad mismatch ({name})");
        }
    }
}

#[test]
fn iou_distill_loss_properties_grad_check_stability_and_gpu_parity() {
    let mut rng = Rng::seed(61);
    let (b, a, tss, gain) = (2usize, 12usize, 3.5f32, 1.25f32);
    let s_raw = Tensor::rand_uniform([b, 1, a], -4.0, 4.0, &mut rng);
    let t_raw = Tensor::rand_uniform([b, 1, a], -4.0, 4.0, &mut rng);
    let t_prob = t_raw.sigmoid().unwrap();
    let weights = Tensor::rand_uniform([b, 1, a], 0.01, 0.99, &mut rng);

    // 1. Zero loss and zero grads when sigmoid(iou_raw_s) == iou_prob_t (within f32 rounding).
    let z0 = Tensor::zeros([b, 1, a]).requires_grad_();
    let p_half = Tensor::from_vec(vec![0.5f32; b * a], [b, 1, a]).unwrap();
    let l0 = iou_distill_loss(&z0, &p_half, &weights, tss, gain).unwrap();
    assert!(l0.item::<f32>().unwrap().abs() < 1e-5, "z=0, p=0.5 loss={}", l0.item::<f32>().unwrap());
    assert!(f32v(l0.backward().unwrap().get(&z0).unwrap()).iter().all(|v| v.abs() < 1e-7));

    let s_eq = t_raw.detach().requires_grad_();
    let l_eq = iou_distill_loss(&s_eq, &t_prob, &weights, tss, gain).unwrap();
    assert!(l_eq.item::<f32>().unwrap().abs() < 1e-5);
    assert!(f32v(l_eq.backward().unwrap().get(&s_eq).unwrap()).iter().all(|v| v.abs() < 1e-6));

    // 2. Strictly positive at mismatch, exact closed-form gradient, and zero grads on teacher/weights.
    let s_req = s_raw.detach().requires_grad_();
    let p_req = t_prob.detach().requires_grad_();
    let w_req = weights.detach().requires_grad_();
    let loss = iou_distill_loss(&s_req, &p_req, &w_req, tss, gain).unwrap();
    let val = loss.item::<f32>().unwrap();
    assert!(val.is_finite() && val > 1e-2, "expected positive loss, got {val}");
    let g = loss.backward().unwrap();
    assert!(g.get(&p_req).is_none(), "teacher iou_prob must stay detached");
    assert!(g.get(&w_req).is_none(), "anchor weights must stay detached");
    let got_g = f32v(g.get(&s_req).unwrap());
    let (ps, pt, wv) = (f32v(&s_raw.sigmoid().unwrap()), f32v(&t_prob), f32v(&weights));
    let want_g: Vec<f32> = (0..b * a).map(|i| (b as f32) * gain * wv[i] * (ps[i] - pt[i]) / tss).collect();
    assert!(max_abs_diff(&got_g, &want_g) < 1e-6);

    // 3. Weight sensitivity: zero weights -> 0 loss/grads; 2x weights -> 2x loss/grads.
    let zero_w = Tensor::zeros([b, 1, a]);
    let s_zw = s_raw.detach().requires_grad_();
    let l_zw = iou_distill_loss(&s_zw, &t_prob, &zero_w, tss, gain).unwrap();
    assert_eq!(l_zw.item::<f32>().unwrap(), 0.0);
    assert!(f32v(l_zw.backward().unwrap().get(&s_zw).unwrap()).iter().all(|&v| v == 0.0));
    let s_2w = s_raw.detach().requires_grad_();
    let l_2w = iou_distill_loss(&s_2w, &t_prob, &weights.mul_scalar(2.0).unwrap(), tss, gain).unwrap();
    assert!((l_2w.item::<f32>().unwrap() - 2.0 * val).abs() < 1e-5);
    let g_2w = f32v(l_2w.backward().unwrap().get(&s_2w).unwrap());
    let want_2g: Vec<f32> = want_g.iter().map(|v| 2.0 * v).collect();
    assert!(max_abs_diff(&g_2w, &want_2g) < 1e-5);

    // 4. Extreme logits (±30.0): finite and numerically stable for both match and mismatch.
    let ext_s = Tensor::from_vec(vec![30.0f32, -30.0, 30.0, -30.0], [1, 1, 4]).unwrap().requires_grad_();
    let ext_t = Tensor::from_vec(vec![30.0f32, -30.0, -30.0, 30.0], [1, 1, 4]).unwrap().sigmoid().unwrap();
    let ext_w = Tensor::from_vec(vec![1.0f32; 4], [1, 1, 4]).unwrap();
    let l_ext = iou_distill_loss(&ext_s, &ext_t, &ext_w, 1.0, 1.0).unwrap();
    let ext_val = l_ext.item::<f32>().unwrap();
    assert!(ext_val.is_finite() && (ext_val - 60.0).abs() < 1e-3, "extreme loss={ext_val}");
    let ext_g = f32v(l_ext.backward().unwrap().get(&ext_s).unwrap());
    assert!(ext_g.iter().all(|v| v.is_finite()));
    assert!(ext_g[0].abs() < 1e-6 && ext_g[1].abs() < 1e-6);
    assert!((ext_g[2] - 1.0).abs() < 1e-6 && (ext_g[3] + 1.0).abs() < 1e-6);

    // 5. Finite-difference gradient check on CPU.
    let opts = GradCheck { eps: 1e-2, atol: 2e-4, rtol: 1e-2, max_checks: 0, ..GradCheck::default() };
    grad_check_with(
        |v| iou_distill_loss(&v[0], &t_prob, &weights, tss, gain),
        std::slice::from_ref(&s_raw),
        &opts,
    )
    .unwrap();

    // 6. Disabled (`gain == 0.0`) yields exact 0 loss and 0 grads even with NaN/Inf logits.
    let mut poison = vec![0.0f32; b * a];
    poison[0] = f32::NAN;
    poison[1] = f32::INFINITY;
    let p_s = Tensor::from_vec(poison, [b, 1, a]).unwrap().requires_grad_();
    let l_zero = iou_distill_loss(&p_s, &t_prob, &weights, tss, 0.0).unwrap();
    assert_eq!(l_zero.item::<f32>().unwrap(), 0.0);
    assert!(f32v(l_zero.backward().unwrap().get(&p_s).unwrap()).iter().all(|&v| v == 0.0));

    // 7. Validation errors.
    for bad_g in [-0.1, f32::NAN, f32::INFINITY, 1.1e6] {
        assert!(iou_distill_loss(&s_raw, &t_prob, &weights, tss, bad_g).is_err());
    }
    assert!(iou_distill_loss(&Tensor::zeros([b, 2, a]), &t_prob, &weights, tss, gain).is_err());
    assert!(iou_distill_loss(&s_raw, &Tensor::zeros([b, 1, a + 1]), &weights, tss, gain).is_err());
    assert!(iou_distill_loss(&s_raw, &t_prob, &Tensor::zeros([b, 1, a + 1]), tss, gain).is_err());

    // 8. CPU vs GPU numerical parity (forward + backward, plus F16 student input when supported).
    if let Ok(ctx) = folo_gpu::GpuContext::shared()
        && ctx.summary().device_type != "Cpu"
        && let Ok(dev) = folo_gpu::init()
    {
        let gs = s_raw.to_device(dev).unwrap().detach().requires_grad_();
        let gp = t_prob.to_device(dev).unwrap();
        let gw = weights.to_device(dev).unwrap();
        let g_loss = iou_distill_loss(&gs, &gp, &gw, tss, gain).unwrap();
        let g_val = g_loss.item::<f32>().unwrap();
        assert!((g_val - val).abs() < 1e-4, "GPU value mismatch: {g_val} vs {val}");
        let g_grad = f32v(g_loss.backward().unwrap().get(&gs).unwrap());
        assert!(max_abs_diff(&g_grad, &want_g) < 1e-4, "GPU grad mismatch");

        if ctx.caps().shader_f16 {
            let gs16 = s_raw.to_device(dev).unwrap().to_dtype(DType::F16).unwrap().detach().requires_grad_();
            let g16_loss = iou_distill_loss(&gs16, &gp, &gw, tss, gain).unwrap();
            assert!((g16_loss.item::<f32>().unwrap() - val).abs() < 2e-2);
            let g16_grad =
                f32v(&g16_loss.backward().unwrap().get(&gs16).unwrap().to_dtype(DType::F32).unwrap());
            assert!(max_abs_diff(&g16_grad, &want_g) < 2e-2);
        }
    }
}

#[test]
fn teacher_weights_validation_normalization_and_serde() {
    // 1. Default `None` is omitted from serialized JSON; `Some` round-trips cleanly.
    let base = DistillConfig::new("t1.folo,t2.folo");
    assert_eq!(base.teacher_weights, None);
    let base_json = serde_json::to_string(&base).unwrap();
    assert!(!base_json.contains("teacher_weights"), "None must be omitted from JSON: {base_json}");
    assert_eq!(base.normalized_teacher_weights(1).unwrap(), vec![1.0]);
    assert_eq!(base.normalized_teacher_weights(2).unwrap(), vec![0.5, 0.5]);
    assert_eq!(base.normalized_teacher_weights(4).unwrap(), vec![0.25; 4]);
    assert_eq!(base.normalized_teacher_weights(0).unwrap_err().code(), "invalid_config");

    let weighted = DistillConfig { teacher_weights: Some(vec![2.0, 1.0]), ..base.clone() };
    assert!(weighted.validate().is_ok());
    let rt: DistillConfig = serde_json::from_str(&serde_json::to_string(&weighted).unwrap()).unwrap();
    assert_eq!(rt, weighted);

    // 2. Normalization in f64 handles unnormalized ratios, single weights, and large f32 sums cleanly.
    let three_one = DistillConfig { teacher_weights: Some(vec![3.0, 1.0]), ..base.clone() };
    assert_eq!(three_one.normalized_teacher_weights(2).unwrap(), vec![0.75, 0.25]);
    let single = DistillConfig { teacher_weights: Some(vec![2.5]), ..DistillConfig::new("t1.folo") };
    assert!(single.validate().is_ok());
    assert_eq!(single.normalized_teacher_weights(1).unwrap(), vec![1.0]);
    let huge = DistillConfig { teacher_weights: Some(vec![f32::MAX, f32::MAX]), ..base.clone() };
    assert!(huge.validate().is_ok());
    assert_eq!(huge.normalized_teacher_weights(2).unwrap(), vec![0.5, 0.5]);

    // 3. Invalid weight lists rejected by both `validate()` and `normalized_teacher_weights()`.
    for (label, ws) in [
        ("empty", vec![]),
        ("zero", vec![0.0, 1.0]),
        ("neg_zero", vec![-0.0, 1.0]),
        ("negative", vec![-0.25, 1.0]),
        ("nan", vec![f32::NAN, 1.0]),
        ("inf", vec![f32::INFINITY, 1.0]),
        ("neg_inf", vec![f32::NEG_INFINITY, 1.0]),
        ("underflow_1e30", vec![1e30, 1e-30]),
        ("underflow_1e38", vec![1e38, 1e-38]),
        ("subnormal_1e40", vec![1.0, 1e-40, 1e-40]),
        ("subnormal_1e45", vec![1.0, 1e-45, 1e-45]),
    ] {
        let c = DistillConfig { teacher_weights: Some(ws.clone()), ..base.clone() };
        assert!(c.validate().is_err(), "{label}: validate() must reject {ws:?}");
        let count = ws.len().max(1);
        assert_eq!(
            c.normalized_teacher_weights(count).unwrap_err().code(),
            "invalid_config",
            "{label}: normalized_teacher_weights({count}) must reject {ws:?}"
        );
    }

    // 4. VFM-only without a detector teacher rejects `teacher_weights`.
    let vfm_only =
        DistillConfig { teacher_weights: Some(vec![1.0]), ..DistillConfig::new_vfm("/data/vfm", 1.0) };
    let vfm_err = vfm_only.validate().unwrap_err();
    assert!(vfm_err.contains("distill.teacher_weights") && vfm_err.contains("distill.teacher"), "{vfm_err}");

    // 5. Length mismatch against resolved teacher count fails with expected vs got counts.
    let mismatch = weighted.normalized_teacher_weights(3).unwrap_err();
    assert_eq!(mismatch.code(), "invalid_config");
    let msg = mismatch.to_string();
    assert!(msg.contains("2 weight(s)") && msg.contains("expected 3"), "got: {msg}");
}
