//! The distillation term against finite differences and its closed-form gradients, its zero at a teacher equal to
//! the student, the blended-target identity with the supervised BCE, its `w_m` weighting for an `o2o` student, and
//! the validation of its settings.

use folo_core::Tensor;
use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};

use super::*;
use crate::boxes::Xyxy;
use crate::decode::make_anchors;
use crate::loss::tests::make_asg;
use crate::loss::{BatchAssignment, LossConfig, loss_with_assignment, step_loss};
use crate::test_util::{assert_serde_rt, f32v, hardware_gpu, max_abs_diff};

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
fn trainable(t: &Tensor) -> Tensor {
    t.detach().requires_grad_()
}
fn poison_nan_inf(shape: &[usize]) -> Tensor {
    let mut v = vec![0.0f32; shape.iter().product()];
    (v[0], v[1]) = (f32::NAN, f32::INFINITY);
    Tensor::from_vec(v, shape.to_vec()).unwrap().requires_grad_()
}
#[track_caller]
fn check_grads(f: impl Fn(&[Tensor]) -> folo_core::Result<Tensor>, inputs: &[Tensor]) {
    let opt = GradCheck { eps: 1e-2, atol: 2e-4, rtol: 1e-2, max_checks: 0, ..Default::default() };
    grad_check_with(f, inputs, &opt).unwrap();
}
#[track_caller]
fn assert_zero(loss: Tensor, inputs: &[Tensor]) {
    assert_eq!(loss.item::<f32>().unwrap(), 0.0);
    let g = loss.backward().unwrap();
    assert!(inputs.iter().all(|t| f32v(g.get(t).unwrap()).iter().all(|&v| v == 0.0)), "nonzero grad");
}
#[track_caller]
fn assert_near_zero(loss: Tensor, inputs: &[Tensor], l_tol: f32, g_tol: f32, tag: &str) {
    let val = loss.item::<f32>().unwrap();
    assert!(val.is_finite() && val.abs() < l_tol, "{tag}: loss={val}");
    let g = loss.backward().unwrap();
    assert!(
        inputs.iter().all(|t| f32v(g.get(t).unwrap()).iter().all(|v| v.is_finite() && v.abs() < g_tol)),
        "{tag}"
    );
}
fn assert_close(a: f32, b: f32, tol: f32, tag: &str) {
    assert!(a.is_finite() && (a - b).abs() < tol, "{tag}: {a} vs {b}");
}
#[test]
#[should_panic(expected = "non-finite value")]
fn max_abs_diff_fails_on_nan() {
    max_abs_diff(&[0.0, f32::NAN], &[0.0, 0.0]);
}

#[test]
fn gradients_match_finite_differences() {
    let ((sb, sc), (tb, tc)) = (raw(1, 2, 3, 5), raw(2, 2, 3, 5));
    for temp in [1.0, 3.0] {
        let (t, c) = (targets_of(&tb, &tc, temp), cfg(0.5, 1.5, temp));
        check_grads(|v| Ok(distill_loss(&v[0], &v[1], &t, 1.0, &c)?.total), &[sb.clone(), sc.clone()]);
    }
}

#[test]
fn gradients_are_the_closed_form() {
    let (b, nc, n, a) = (2, 3, 2.5f32, make_anchors(64, 96, &[8, 16, 32], 0.5).len());
    let ((sb, sc), (tb, tc)) = (raw(3, b, nc, a), raw(4, b, nc, a));
    let (p, xs) = (f32v(&tc.sigmoid().unwrap()), f32v(&sc.sigmoid().unwrap()));
    let q = f32v(&tc.sigmoid().unwrap().max(1, false).unwrap());
    for temp in [1.0f32, 3.0] {
        let (x, z, c) = (trainable(&sc), trainable(&sb), cfg(0.25, 1.5, temp));
        let t = targets_of(&tb, &tc, temp);
        let g = grads(&distill_loss(&z, &x, &t, n, &c).unwrap(), &[&x, &z]);
        let want_c: Vec<f32> = xs.iter().zip(&p).map(|(s, p)| b as f32 * c.cls_gain * (s - p) / n).collect();
        assert!(max_abs_diff(&g[0], &want_c) < 1e-6);
        let soft = |t: &Tensor| {
            f32v(&t.reshape([b, 4, R, a]).unwrap().div_scalar(temp).unwrap().softmax(2).unwrap())
        };
        let (ss, st) = (soft(&sb), soft(&tb));
        let scale = b as f32 * c.dfl_gain * temp / (4.0 * n);
        let want_b: Vec<f32> =
            (0..ss.len()).map(|i| scale * q[(i / (4 * R * a)) * a + i % a] * (ss[i] - st[i])).collect();
        assert!(max_abs_diff(&g[1], &want_b) < 1e-6);
    }
}

#[test]
fn background_cls_scale_only_weights_unassigned_anchors() {
    let ((sb, _), (tb, _)) = (raw(51, 2, 2, 3), raw(52, 2, 2, 3));
    let sc = Tensor::zeros([2, 2, 3]);
    let targets = targets_of(&tb, &Tensor::full([2, 2, 3], -3f32.ln()), 4.0);
    let asg = asg_of(2, 2, 3, &[(0, 1, 0, 0.875), (1, 2, 1, 0.0)]);
    let n = 2.5;
    let base = cfg(0.5, 1.5, 4.0);
    let box_ref = trainable(&sb);
    let reference = distill_loss(&box_ref, &sc, &targets, n, &base).unwrap();
    let box_grad = grads(&reference, &[&box_ref]);
    assert!(reference.dfl > 0.0 && box_grad[0].iter().any(|&g| g != 0.0));

    for gamma in [0.0, 1.5] {
        for scale in [1.0, 0.25, 0.0] {
            let c = DistillConfig { background_cls_scale: scale, bckd_gamma: gamma, ..base.clone() };
            let (z, x) = (trainable(&sb), trainable(&sc));
            let out = distill_loss_with_context(&z, &x, &targets, n, &c, Some(&asg), None).unwrap();
            let g = grads(&out, &[&x, &z]);
            assert_eq!((out.dfl, &g[1]), (reference.dfl, &box_grad[0]));
            if gamma == 0.0 && scale == 1.0 {
                assert_eq!(out.cls, reference.cls);
            }
            let mut expected = 0.0;
            for (i, &dx) in g[0].iter().enumerate() {
                let (b, class, a) = (i / 6, i / 3 % 2, i % 3);
                let assigned = matches!((b, a), (0, 1) | (1, 2));
                let p: f32 = if gamma > 0.0 && (b, class, a) == (0, 0, 1) { 0.875 } else { 0.25 };
                let diff = 0.5 - p;
                let w = if assigned { 1.0 } else { scale } * diff.abs().powf(gamma);
                let kl = (2.0 * p).ln() * p + (2.0 * (1.0 - p)).ln() * (1.0 - p);
                expected += c.cls_gain * w * kl / n;
                assert!((dx - 2.0 * c.cls_gain * w * diff / n).abs() < 1e-6, "{gamma} {scale} {i}");
            }
            assert!((out.cls - expected).abs() < 1e-6, "{gamma} {scale}");
        }
    }

    // Numerical differentiation would also differentiate BCKD's detached disagreement weight.
    let c = DistillConfig { background_cls_scale: 0.25, ..base };
    check_grads(
        |v| Ok(distill_loss_with_context(&sb, &v[0], &targets, n, &c, Some(&asg), None)?.total),
        &[sc],
    );
}

#[test]
fn background_cls_scale_requires_matching_assignment_even_without_bckd() {
    let ((z, x), (tb, tc)) = (raw(53, 1, 2, 3), raw(54, 1, 2, 3));
    let t = targets_of(&tb, &tc, 4.0);
    let mut c = DistillConfig { background_cls_scale: 0.0, ..DistillConfig::new("teacher") };
    assert!(c.needs_assignment() && c.validate().is_ok());
    for err in [
        distill_loss(&z, &x, &t, 0.0, &c).unwrap_err(),
        distill_loss_fused(&z, &x, &tb, &tc, 0.0, &c).unwrap_err(),
    ] {
        assert!(err.to_string().contains("background_cls_scale"));
    }
    let out = distill_loss_with_context(&z, &x, &t, 0.0, &c, Some(&asg_of(1, 2, 3, &[])), None).unwrap();
    assert!(out.cls == 0.0 && out.dfl > 0.0);
    let mut short = asg_of(1, 2, 3, &[(0, 0, 0, 0.5)]);
    short.image.clear();
    c.bckd_gamma = 1.5;
    let inv = [
        short,
        asg_of(1, 2, 4, &[]),
        asg_of(1, 2, 3, &[(0, 3, 0, 0.5)]),
        asg_of(1, 2, 3, &[(1, 0, 0, 0.5)]),
        asg_of(1, 2, 3, &[(0, 0, 2, 0.5)]),
        asg_of(1, 2, 3, &[(0, 0, 1, f32::NAN)]),
        asg_of(1, 2, 3, &[(0, 0, 0, 0.0), (0, 0, 1, 0.5)]),
    ];
    assert!(inv.iter().all(|a| distill_loss_with_context(&z, &x, &t, 1.0, &c, Some(a), None).is_err()));
}

#[test]
fn a_teacher_equal_to_the_student_teaches_nothing() {
    let a = make_anchors(64, 64, &[8, 16, 32], 0.5).len();
    let (sb, sc) = raw(5, 2, 4, a);
    for temp in [1.0, 2.0] {
        let (x, z) = (trainable(&sc), trainable(&sb));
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
    let (x, y, z) = (trainable(&sc), trainable(&sc), trainable(&sc));
    let sup =
        loss_with_assignment(&sb, &x, &anchors, &asg, &LossConfig { cls_gain: g, ..Default::default() })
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

    let sup_only = loss_with_assignment(
        &sb,
        &z,
        &anchors,
        &asg,
        &LossConfig { cls_gain: g + lam, ..Default::default() },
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
    let c: DistillConfig = serde_json::from_str(r#"{"teacher":"t.folo"}"#).unwrap();
    assert_eq!(
        (c.cls_gain, c.dfl_gain, c.temperature, c.cross_kd_gain, c.cwd_gain, c.cwd_temperature, c.iou_gain),
        (0.5, 1.5, 4.0, 0.0, 0.0, DEFAULT_CWD_TEMPERATURE, 0.0)
    );
    let json = serde_json::to_string(&c).unwrap();
    assert!(c.background_cls_scale == 1.0 && !c.needs_assignment());
    for f in ["cross_kd_gain", "cwd_gain", "cwd_temperature", "iou_gain", "background_cls_scale"] {
        assert!(!json.contains(f), "default `{f}` must be omitted: {json}");
    }
    for s in [-0.01, 1.01, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let bad = DistillConfig { background_cls_scale: s, ..c.clone() };
        assert!(bad.validate().unwrap_err().contains("distill.background_cls_scale"));
    }
    let bank = DistillConfig { background_cls_scale: 0.5, ..DistillConfig::new_vfm("features", 1.0) };
    assert!(bank.validate().unwrap_err().contains("distill.teacher"));
    let with_cross = DistillConfig {
        background_cls_scale: 0.25,
        cross_kd_gain: 0.75,
        cwd_gain: 0.5,
        cwd_temperature: 2.5,
        iou_gain: 1.25,
        ..c.clone()
    };
    assert_serde_rt(&with_cross);
    let ok = [
        DistillConfig::new("folo-s"),
        cfg(0.0, 1e6, 0.05),
        cfg(1e6, 0.0, 100.0),
        with_cross,
        DistillConfig { cwd_temperature: 0.05, ..c.clone() },
        DistillConfig { cwd_temperature: 100.0, ..c.clone() },
    ];
    assert!(ok.iter().all(|x| x.validate().is_ok()));
    let mut bad = vec![
        DistillConfig::default(),
        cfg(0.5, 1.5, 0.0),
        cfg(0.5, 1.5, f32::NAN),
        cfg(-0.1, 1.5, 4.0),
        cfg(0.5, f32::INFINITY, 4.0),
        cfg(1.1e6, 1.5, 4.0),
        cfg(0.5, 3e38, 4.0),
        cfg(0.5, 1.5, 0.049),
        cfg(0.5, 1.5, 100.5),
    ];
    for g in [-0.1, f32::NAN, f32::INFINITY, 1.1e6] {
        bad.extend([
            DistillConfig { cross_kd_gain: g, ..c.clone() },
            DistillConfig { cwd_gain: g, ..c.clone() },
            DistillConfig { iou_gain: g, ..c.clone() },
        ]);
    }
    bad.extend(
        [0.0, -1.0, f32::NAN, f32::INFINITY, 0.049, 100.5]
            .map(|t| DistillConfig { cwd_temperature: t, ..c.clone() }),
    );
    assert!(bad.iter().all(|b| b.validate().is_err()));
}

#[test]
fn zero_cross_kd_validates_normaliser_before_teacher_shapes() {
    let cfg = DistillConfig { cross_kd_gain: 0.0, ..Default::default() };
    let (boxes, cls, wrong) = (Tensor::zeros([1, 8, 1]), Tensor::zeros([1, 1, 1]), Tensor::zeros([1]));
    let error = |norm: &Tensor| {
        cross_kd_loss_fused_device(&boxes, &cls, &wrong, &cls, norm, &cfg, None).unwrap_err().to_string()
    };
    assert!(error(&wrong).contains("inv_normaliser [1] must be a rank-0 scalar"));
    assert!(error(&Tensor::zeros([])).contains("do not match teacher "));
}

#[test]
fn cross_kd_loss_matches_scaled_distill_zero_and_gpu_parity() {
    let anchors = make_anchors(64, 64, &[8, 16, 32], 0.5);
    let (b, nc, a) = (2, 3, anchors.len());
    let ((sb, sc), (tb, tc)) = (raw(31, b, nc, a), raw(32, b, nc, a));
    let asg = asg_of(b, nc, a, &[(0, 5, 1, 0.7), (0, 30, 2, 0.4), (1, 70, 0, 0.9)]);
    let tss = asg.target_score_sum() as f32;
    let targets = targets_of(&tb, &tc, 4.0);

    let (pb, pc) = (poison_nan_inf(sb.dims()), trainable(&sc));
    let z = cross_kd_loss(&pb, &pc, &targets, tss, &cfg(0.5, 1.5, 4.0)).unwrap();
    assert_eq!((z.cls, z.dfl), (0.0, 0.0));
    assert_zero(z.total, &[pb, pc]);

    let c_cross = DistillConfig {
        cross_kd_gain: 0.6,
        bckd_gamma: 1.0,
        gt_verify: true,
        background_cls_scale: 0.25,
        ..cfg(0.5, 1.5, 4.0)
    };
    let vw = gt_verify_weights_cpu(&sb, &tb, &anchors, &asg, R).unwrap();
    let (bx1, cx1, bx2, cx2) = (trainable(&sb), trainable(&sc), trainable(&sb), trainable(&sc));
    let got = cross_kd_loss_with_context(&bx1, &cx1, &targets, tss, &c_cross, Some(&asg), Some(&vw)).unwrap();
    let base_cfg = DistillConfig { cross_kd_gain: 0.0, ..c_cross.clone() };
    let base =
        distill_loss_with_context(&bx2, &cx2, &targets, tss, &base_cfg, Some(&asg), Some(&vw)).unwrap();
    assert_close(got.cls, base.cls * 0.6, 1e-5, "cross_cls");
    assert_close(got.dfl, base.dfl * 0.6, 1e-5, "cross_dfl");
    for (a_g, b_g) in grads(&got, &[&bx1, &cx1]).iter().zip(&grads(&base, &[&bx2, &cx2])) {
        assert!(max_abs_diff(a_g, &b_g.iter().map(|v| v * 0.6).collect::<Vec<_>>()) < 1e-5);
    }

    let ((sb_s, sc_s), (tb_s, tc_s)) = (raw(33, 2, 3, 5), raw(34, 2, 3, 5));
    let t_s = targets_of(&tb_s, &tc_s, 3.0);
    let gc_cfg = DistillConfig { cross_kd_gain: 0.75, ..cfg(0.5, 1.5, 3.0) };
    check_grads(|v| Ok(cross_kd_loss(&v[0], &v[1], &t_s, 1.0, &gc_cfg)?.total), &[sb_s, sc_s]);

    if let Some((dev, _ctx)) = hardware_gpu() {
        let mut gpu_cfg = DistillConfig { cross_kd_gain: 0.6, ..cfg(0.5, 1.5, 4.0) };
        let (gtb, gtc) = (tb.to_device(dev).unwrap(), tc.to_device(dev).unwrap());
        for bckd_gamma in [0.0f32, 1.0] {
            gpu_cfg.bckd_gamma = bckd_gamma;
            let (cb, cc) = (trainable(&sb), trainable(&sc));
            let cpu_out = cross_kd_loss_with_context(&cb, &cc, &targets, tss, &gpu_cfg, None, None).unwrap();
            let (gb, gc) = (trainable(&sb.to_device(dev).unwrap()), trainable(&sc.to_device(dev).unwrap()));
            let gpu_out = cross_kd_loss_fused(&gb, &gc, &gtb, &gtc, tss, &gpu_cfg).unwrap();
            let (cpu_g, gpu_g) = (grads(&cpu_out, &[&cb, &cc]), grads(&gpu_out, &[&gb, &gc]));
            assert_close(gpu_out.cls, cpu_out.cls, 1e-4, "gpu_cls");
            assert_close(gpu_out.dfl, cpu_out.dfl, 1e-4, "gpu_dfl");
            assert!(
                max_abs_diff(&gpu_g[0], &cpu_g[0]) < 1e-4 && max_abs_diff(&gpu_g[1], &cpu_g[1]) < 1e-4,
                "bckd={bckd_gamma}"
            );
        }
    }
}

fn rand_pyramid(seed: u64, b: usize, chs: [usize; 3], hws: [(usize, usize); 3]) -> [Tensor; 3] {
    let mut rng = Rng::seed(seed);
    std::array::from_fn(|l| Tensor::randn([b, chs[l], hws[l].0, hws[l].1], 0.0, 1.5, &mut rng))
}

#[test]
fn cwd_loss_matches_finite_differences_properties_and_gpu_parity() {
    let (s, t) = (
        rand_pyramid(41, 2, [4, 6, 8], [(4, 4), (3, 3), (2, 2)]),
        rand_pyramid(42, 2, [4, 6, 8], [(4, 4), (3, 3), (2, 2)]),
    );
    for temp in [1.0, 4.0] {
        check_grads(|v| cwd_loss(v.try_into().unwrap(), &t, temp, 0.75), &s);
    }
    for temp in [4.0f32, 0.05] {
        let s_eq = s.each_ref().map(trainable);
        assert_near_zero(cwd_loss(&s_eq, &s, temp, 1.0).unwrap(), &s_eq, 1e-5, 1e-6, &format!("T={temp}"));
    }
    let (s_req, t_req) = (s.each_ref().map(trainable), t.each_ref().map(trainable));
    let loss_pos = cwd_loss(&s_req, &t_req, 4.0, 1.25).unwrap();
    let val = loss_pos.item::<f32>().unwrap();
    assert!(val.is_finite() && val > 1e-2, "CWD loss={val}");
    let g_pos = loss_pos.backward().unwrap();
    for l in 0..3 {
        let sg = f32v(g_pos.get(&s_req[l]).unwrap());
        assert!(sg.iter().any(|v| v.abs() > 1e-4) && g_pos.get(&t_req[l]).is_none());
    }
    let p_s = [poison_nan_inf(s[0].dims()), trainable(&s[1]), trainable(&s[2])];
    assert_zero(cwd_loss(&p_s, &t, 4.0, 0.0).unwrap(), &p_s);

    let wrong_shape = [s[0].reshape([2, 4, 16]).unwrap(), s[1].clone(), s[2].clone()];
    let wrong_t = [Tensor::zeros([2, 5, 4, 4]), t[1].clone(), t[2].clone()];
    for (ss, tt, temp, gain) in [
        (&s, &t, 0., 1.),
        (&s, &t, -2., 1.),
        (&s, &t, f32::NAN, 1.),
        (&s, &t, 4., -0.1),
        (&s, &t, 4., f32::INFINITY),
        (&wrong_shape, &t, 4., 1.),
        (&s, &wrong_t, 4., 1.),
    ] {
        assert!(cwd_loss(ss, tt, temp, gain).is_err(), "T={temp} gain={gain}");
    }
    if let Some((dev, _ctx)) = hardware_gpu() {
        let on_gpu = |p: &[Tensor; 3]| p.each_ref().map(|x| x.to_device(dev).unwrap());
        let (gs, gt) = (on_gpu(&s), on_gpu(&t));
        for temp in [1.0f32, 4.0] {
            let run = |student: &[Tensor; 3], teacher: &[Tensor; 3]| {
                let feats = student.each_ref().map(trainable);
                let loss = cwd_loss(&feats, teacher, temp, 0.75).unwrap();
                let g = loss.backward().unwrap();
                (loss.item::<f32>().unwrap(), feats.each_ref().map(|t| f32v(g.get(t).unwrap())))
            };
            let ((cv, cg), (gv, gg)) = (run(&s, &t), run(&gs, &gt));
            assert_close(gv, cv, 1e-4, &format!("CWD T={temp}"));
            assert!((0..3).all(|l| max_abs_diff(&gg[l], &cg[l]) < 1e-4), "CWD GPU grad T={temp}");
        }
    }
}

#[test]
fn distill_adapters_init_projection_groups_and_namespaces() {
    use crate::model::v2::CrossKdFeatures;
    use folo_nn::Module;
    use folo_nn::optim::StandardGroups;

    let mut rng = Rng::seed(55);
    let same =
        DistillAdapters::new(Some(([4, 6, 8], [4, 6, 8])), Some(((32, 64), (32, 64))), &mut rng).unwrap();
    assert!(same.has_cwd() && !same.has_cross_kd());
    let pyr = rand_pyramid(56, 2, [4, 6, 8], [(4, 4), (3, 3), (2, 2)]);
    let proj_same = same.project_pyramid(&pyr).unwrap();
    assert!((0..3).all(|l| max_abs_diff(&f32v(&proj_same[l]), &f32v(&pyr[l])) < 1e-6));

    let both =
        DistillAdapters::new(Some(([4, 6, 8], [8, 12, 16])), Some(((8, 12), (16, 24))), &mut rng).unwrap();
    assert!(both.has_cwd() && both.has_cross_kd());
    let names: Vec<String> = both.named_tensors().into_iter().map(|nt| nt.name).collect();
    assert!(names.len() == 18 && names.iter().all(|n| n.starts_with("distill_adapter.")));
    let sg = StandardGroups::from_module(&both);
    assert_eq!((sg.decay.len(), sg.bn.len(), sg.bias.len()), (9, 0, 9));

    let s_pyr = pyr.each_ref().map(trainable);
    let proj_pyr = both.project_pyramid(&s_pyr).unwrap();
    assert_eq!(proj_pyr.each_ref().map(Tensor::dims), [[2, 8, 4, 4], [2, 12, 3, 3], [2, 16, 2, 2]]);
    let s_cross = CrossKdFeatures {
        box_feats: rand_pyramid(57, 2, [8, 8, 8], [(4, 4), (2, 2), (1, 1)]),
        cls_feats: rand_pyramid(58, 2, [12, 12, 12], [(4, 4), (2, 2), (1, 1)]),
    };
    let proj_cross = both.project_cross_features(&s_cross).unwrap();
    assert_eq!(
        (proj_cross.box_feats[0].dims(), proj_cross.cls_feats[2].dims()),
        (&[2, 16, 4, 4][..], &[2, 24, 1, 1][..])
    );

    let mut sum = proj_pyr[0].square().unwrap().mean_all().unwrap();
    for t in proj_pyr[1..].iter().chain(&proj_cross.box_feats).chain(&proj_cross.cls_feats) {
        sum = sum.add(&t.square().unwrap().mean_all().unwrap()).unwrap();
    }
    let g = sum.backward().unwrap();
    assert!(both.parameters().iter().chain(&s_pyr).all(|t| g.get(t).is_some()));

    assert!(DistillAdapters::from_seed(None, None, 1).unwrap().is_none());
    assert!(DistillAdapters::from_seed(None, Some(((32, 64), (32, 64))), 1).unwrap().is_none());

    let vfm_only = DistillAdapters::from_seed_with_vfm(None, None, Some((8, 12)), 7).unwrap().unwrap();
    assert!(!vfm_only.has_cwd() && !vfm_only.has_cross_kd() && vfm_only.project_vfm_p4(&pyr[1]).is_err());

    let vfm_dual = DistillAdapters::from_seed_with_vfm_scales(None, None, Some((8, 12)), Some((6, 12)), 7)
        .unwrap()
        .unwrap();
    assert_eq!(
        f32v(&vfm_dual.vfm_p5.as_ref().unwrap().weight),
        f32v(&vfm_only.vfm_p5.as_ref().unwrap().weight),
    );
    let vfm_p4_only =
        DistillAdapters::from_seed_with_vfm_scales(None, None, None, Some((6, 12)), 7).unwrap().unwrap();
    assert!(vfm_p4_only.project_vfm_p5(&pyr[2]).is_err());
    for (ad, p5, p4) in [(&vfm_only, true, false), (&vfm_dual, true, true), (&vfm_p4_only, false, true)] {
        assert!(ad.has_vfm() && (ad.has_vfm_p5(), ad.has_vfm_p4()) == (p5, p4));
        let mut names = Vec::new();
        for (en, lv, side) in [(p5, 5, 2), (p4, 4, 3)] {
            if !en {
                continue;
            }
            let inp = trainable(&pyr[lv - 3]);
            let pr = if lv == 5 { ad.project_vfm_p5(&inp) } else { ad.project_vfm_p4(&inp) }.unwrap();
            assert_eq!(pr.dims(), [2, 12, side, side]);
            let grads = pr.square().unwrap().mean_all().unwrap().backward().unwrap();
            assert!(grads.get(&inp).is_some(), "P{lv}");
            for suf in ["weight", "bias"] {
                let name = format!("distill_adapter.vfm_p{lv}.{suf}");
                let (_, p) = ad.named_parameters().into_iter().find(|(n, _)| n == &name).unwrap();
                assert!(grads.get(&p).is_some(), "{name}");
                names.push(name);
            }
        }
        let (sg, cnt) = (StandardGroups::from_module(ad), names.len() / 2);
        assert_eq!((sg.decay.len(), sg.bn.len(), sg.bias.len()), (cnt, 0, cnt));
        assert_eq!(ad.named_tensors().into_iter().map(|nt| nt.name).collect::<Vec<_>>(), names);
    }
}

#[test]
fn vfm_config_validation_and_serde() {
    let standalone = DistillConfig::new_vfm("/data/vfm_train,/data/vfm_unlabeled", 1.0);
    let p4_only = DistillConfig::new_vfm_dual("/data/vfm", 0.0, 0.5);
    let p3 = DistillConfig { vfm_p3_gain: MAX_GAIN, ..DistillConfig::new_vfm("/data/vfm", 0.0) };
    let rel = DistillConfig { vfm_rel_gain: MAX_GAIN, ..DistillConfig::new_vfm("/data/vfm", 0.0) };
    assert!(p3.has_vfm_p3() && !p3.has_vfm_rel() && rel.has_vfm_rel() && !rel.has_vfm_p3());
    let dual = DistillConfig::new_vfm_dual("/data/vfm", 1.0, 0.5);
    let vfm_dir = Some("/data/vfm".into());
    let combined = DistillConfig {
        vfm_dir: vfm_dir.clone(),
        vfm_gain: 0.75,
        vfm_p4_gain: 0.5,
        cwd_gain: 0.5,
        ..DistillConfig::new("folo-s")
    };
    for (c, teacher, p5, p4) in [
        (&standalone, false, true, false),
        (&p4_only, false, false, true),
        (&p3, false, false, false),
        (&rel, false, false, false),
        (&dual, false, true, true),
        (&combined, true, true, true),
    ] {
        assert_eq!((c.has_teacher(), c.has_vfm(), c.has_vfm_p5(), c.has_vfm_p4()), (teacher, true, p5, p4));
        assert!(c.has_any_active_term() && c.validate().is_ok());
        assert_serde_rt(c);
    }
    let json = serde_json::to_string(&DistillConfig::new("folo-s")).unwrap();
    let omitted = ["vfm_dir", "vfm_gain", "vfm_p4_gain", "vfm_p3_gain", "vfm_rel_gain"];
    assert!(omitted.iter().all(|f| !json.contains(f)), "{json}");

    let t = DistillConfig::new("folo-s");
    let d = DistillConfig::default();
    let mut bad = vec![
        DistillConfig { vfm_gain: 1.0, ..t.clone() },
        DistillConfig { vfm_p3_gain: 0.5, ..t.clone() },
        DistillConfig { vfm_rel_gain: 0.5, ..t.clone() },
        DistillConfig { vfm_p4_gain: 0.5, ..t },
        DistillConfig { vfm_p4_gain: 0.5, ..d.clone() },
        DistillConfig { vfm_dir: Some("  ".into()), vfm_gain: 1.0, ..d.clone() },
        DistillConfig { vfm_dir: Some("  ".into()), vfm_p4_gain: 0.5, ..d.clone() },
        DistillConfig { vfm_dir: vfm_dir.clone(), vfm_gain: 0.0, ..d },
        DistillConfig { cwd_gain: 0.5, ..standalone.clone() },
        DistillConfig { cross_kd_gain: 0.5, ..standalone },
        DistillConfig { cwd_gain: 0.5, ..p4_only.clone() },
        DistillConfig { cross_kd_gain: 0.5, ..p4_only },
    ];
    for g in [-0.1, f32::NAN, f32::INFINITY, 1.1e6] {
        bad.extend([
            DistillConfig { vfm_dir: vfm_dir.clone(), vfm_gain: g, ..Default::default() },
            DistillConfig { vfm_dir: vfm_dir.clone(), vfm_p4_gain: g, ..Default::default() },
            DistillConfig { vfm_p3_gain: g, ..dual.clone() },
            DistillConfig { vfm_rel_gain: g, ..dual.clone() },
        ]);
    }
    assert!(bad.iter().all(|b| b.validate().is_err()));
}

#[test]
fn vfm_cosine_loss_grad_check_properties_edge_cases_and_gpu_parity() {
    let mut rng = Rng::seed(71);
    let (b, c_s, c_v, h, w) = (2, 6, 8, 3, 4);
    let pred = Tensor::randn([b, c_v, h, w], 0.0, 1.2, &mut rng);
    let target = Tensor::randn([b, c_v, h, w], 0.0, 1.2, &mut rng);
    let (full_mask, zero_mask) = (Tensor::ones([b, 1, h, w]), Tensor::zeros([b, 1, h, w]));
    let part_mask =
        Tensor::from_vec((0..b * h * w).map(|i| f32::from(i % 3 != 0)).collect(), [b, 1, h, w]).unwrap();
    for mask in [&full_mask, &part_mask] {
        check_grads(|v| vfm_cosine_loss(&v[0], &target, mask, 0.75), std::slice::from_ref(&pred));
    }
    let p5 = Tensor::randn([b, c_s, h, w], 0.0, 1.0, &mut rng);
    let ad =
        DistillAdapters::from_seed_with_vfm_pyramid(None, None, [Some((c_s, c_v)); 3], 72).unwrap().unwrap();
    check_grads(
        |v| vfm_p5_cosine_loss(&v[0], ad.vfm_p5.as_ref().unwrap(), &target, &part_mask, 0.75),
        std::slice::from_ref(&p5),
    );
    check_grads(
        |v| vfm_p4_cosine_loss(&v[0], ad.vfm_p4.as_ref().unwrap(), &target, &part_mask, 0.5),
        std::slice::from_ref(&p5),
    );
    for mask in [&full_mask, &part_mask, &zero_mask] {
        check_grads(
            |v| vfm_p3_cosine_loss(&v[0], ad.vfm_p3.as_ref().unwrap(), &target, mask, 0.5),
            std::slice::from_ref(&p5),
        );
        check_grads(|v| vfm_relation_loss(&v[0], &target, mask, 0.75), std::slice::from_ref(&p5));
    }
    let aligned = trainable(&target.mul_scalar(3.5).unwrap());
    let l_al = vfm_cosine_loss(&aligned, &target, &full_mask, 1.25).unwrap();
    assert_near_zero(l_al, &[aligned], 1e-5, 1e-5, "al");

    let (mut e0, mut e1, hw) = (vec![0.0f32; b * c_v * h * w], vec![0.0f32; b * c_v * h * w], h * w);
    for bi in 0..b {
        e0[bi * c_v * hw..bi * c_v * hw + hw].fill(2.0);
        e1[(bi * c_v + 1) * hw..(bi * c_v + 1) * hw + hw].fill(3.0);
    }
    let (t0, t1) =
        (Tensor::from_vec(e0, [b, c_v, h, w]).unwrap(), Tensor::from_vec(e1, [b, c_v, h, w]).unwrap());
    let l_orth = vfm_cosine_loss(&t0, &t1, &part_mask, 0.75).unwrap().item::<f32>().unwrap();
    let l_opp = vfm_cosine_loss(&t0.neg().unwrap(), &t0, &part_mask, 0.75).unwrap().item::<f32>().unwrap();
    assert_close(l_orth, 0.75 * b as f32, 1e-5, "orth");
    assert_close(l_opp, 1.5 * b as f32, 1e-5, "opp");

    let (p_req, t_req, m_req) = (trainable(&pred), trainable(&target), trainable(&part_mask));
    let g_pos = vfm_cosine_loss(&p_req, &t_req, &m_req, 1.0).unwrap().backward().unwrap();
    assert!(f32v(g_pos.get(&p_req).unwrap()).iter().any(|v| v.abs() > 1e-4));
    assert!(g_pos.get(&t_req).is_none() && g_pos.get(&m_req).is_none());

    let (zero_pred, p_poison) = (Tensor::zeros([b, c_v, h, w]).requires_grad_(), poison_nan_inf(pred.dims()));
    let mut poison_all_p = vec![f32::NAN; pred.numel()];
    (poison_all_p[0], poison_all_p[1]) = (f32::INFINITY, f32::NEG_INFINITY);
    let mut poison_all_t = vec![f32::NEG_INFINITY; target.numel()];
    poison_all_t[0] = f32::NAN;
    let t_poison_all = Tensor::from_vec(poison_all_t, target.shape().clone()).unwrap();
    let p_poison_all = Tensor::from_vec(poison_all_p, pred.shape().clone()).unwrap().requires_grad_();
    for (p, t, mask, gain) in [
        (&zero_pred, &target, &zero_mask, 1.0),
        (&p_poison, &target, &full_mask, 0.0),
        (&p_poison_all, &t_poison_all, &zero_mask, 1.0),
    ] {
        assert_zero(vfm_cosine_loss(p, t, mask, gain).unwrap(), std::slice::from_ref(p));
    }

    let run = |input: &Tensor, target: &Tensor, mask: &Tensor| {
        let p = trainable(input);
        let loss = vfm_cosine_loss(&p, target, mask, 0.75).unwrap();
        (loss.item::<f32>().unwrap(), f32v(loss.backward().unwrap().get(&p).unwrap()))
    };
    let (clean_v, clean_g) = run(&pred, &target, &part_mask);
    let (mut mp, mut mt, mut mm) = (f32v(&pred), f32v(&target), f32v(&part_mask));
    for bi in 0..b {
        for pos in 0..hw {
            if mm[bi * hw + pos] == 0.0 {
                if pos == 0 {
                    mm[bi * hw + pos] = f32::NAN;
                }
                for ch in 0..c_v {
                    let idx = (bi * c_v + ch) * hw + pos;
                    mp[idx] = if (ch + pos) % 2 == 0 { f32::NAN } else { f32::INFINITY };
                    mt[idx] = if ch % 2 == 0 { f32::NEG_INFINITY } else { f32::NAN };
                }
            }
        }
    }
    let masked_p_base = Tensor::from_vec(mp, pred.shape().clone()).unwrap();
    let masked_t = Tensor::from_vec(mt, target.shape().clone()).unwrap();
    let part_mask_nan = Tensor::from_vec(mm, part_mask.shape().clone()).unwrap();
    let (value, mg) = run(&masked_p_base, &masked_t, &part_mask_nan);
    assert_close(value, clean_v, 1e-6, "masked_nan");
    assert!(max_abs_diff(&mg, &clean_g) < 1e-6);

    for (t, m, g) in [
        (&target, &full_mask, -0.1),
        (&target, &full_mask, f32::NAN),
        (&Tensor::zeros([b, c_v + 1, h, w]), &full_mask, 1.0),
        (&target, &Tensor::ones([b, 2, h, w]), 1.0),
    ] {
        assert!(vfm_cosine_loss(&pred, t, m, g).is_err());
    }
    if let Some((dev, _ctx)) = hardware_gpu() {
        let on_gpu = |t: &Tensor| t.to_device(dev).unwrap();
        for (name, p_in, t_in, mask) in [
            ("partial", &pred, &target, &part_mask),
            ("empty", &pred, &target, &zero_mask),
            ("empty_nan", &p_poison_all, &t_poison_all, &zero_mask),
            ("partial_masked_nan", &masked_p_base, &masked_t, &part_mask_nan),
        ] {
            let ((cv, cg), (gv, gg)) =
                (run(p_in, t_in, mask), run(&on_gpu(p_in), &on_gpu(t_in), &on_gpu(mask)));
            assert_close(gv, cv, 1e-4, name);
            assert!(max_abs_diff(&gg, &cg) < 1e-4, "{name}");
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

    let (z0, s_eq) = (Tensor::zeros([b, 1, a]).requires_grad_(), trainable(&t_raw));
    let p_half = Tensor::full([b, 1, a], 0.5f32);
    assert_near_zero(iou_distill_loss(&z0, &p_half, &weights, tss, gain).unwrap(), &[z0], 1e-5, 1e-7, "z=0");
    assert_near_zero(
        iou_distill_loss(&s_eq, &t_prob, &weights, tss, gain).unwrap(),
        &[s_eq],
        1e-5,
        1e-6,
        "s=t",
    );

    let (s_req, p_req, w_req) = (trainable(&s_raw), trainable(&t_prob), trainable(&weights));
    let loss = iou_distill_loss(&s_req, &p_req, &w_req, tss, gain).unwrap();
    let val = loss.item::<f32>().unwrap();
    assert!(val.is_finite() && val > 1e-2, "expected positive loss, got {val}");
    let g = loss.backward().unwrap();
    assert!(g.get(&p_req).is_none() && g.get(&w_req).is_none());
    let (ps, pt, wv) = (f32v(&s_raw.sigmoid().unwrap()), f32v(&t_prob), f32v(&weights));
    let want_g: Vec<f32> = (0..b * a).map(|i| (b as f32) * gain * wv[i] * (ps[i] - pt[i]) / tss).collect();
    assert!(max_abs_diff(&f32v(g.get(&s_req).unwrap()), &want_g) < 1e-6);

    let (s_zw, s_2w) = (trainable(&s_raw), trainable(&s_raw));
    assert_zero(iou_distill_loss(&s_zw, &t_prob, &Tensor::zeros([b, 1, a]), tss, gain).unwrap(), &[s_zw]);
    let l_2w = iou_distill_loss(&s_2w, &t_prob, &weights.mul_scalar(2.0).unwrap(), tss, gain).unwrap();
    let want_2g: Vec<f32> = want_g.iter().map(|v| 2.0 * v).collect();
    assert!(
        (l_2w.item::<f32>().unwrap() - 2.0 * val).abs() < 1e-5
            && max_abs_diff(&f32v(l_2w.backward().unwrap().get(&s_2w).unwrap()), &want_2g) < 1e-5
    );

    let ext_s = Tensor::from_vec(vec![30.0f32, -30.0, 30.0, -30.0], [1, 1, 4]).unwrap().requires_grad_();
    let ext_t = Tensor::from_vec(vec![30.0f32, -30.0, -30.0, 30.0], [1, 1, 4]).unwrap().sigmoid().unwrap();
    let l_ext = iou_distill_loss(&ext_s, &ext_t, &Tensor::ones([1, 1, 4]), 1.0, 1.0).unwrap();
    let ext_g = f32v(l_ext.backward().unwrap().get(&ext_s).unwrap());
    assert!(
        (l_ext.item::<f32>().unwrap() - 60.0).abs() < 1e-3
            && ext_g.iter().all(|v| v.is_finite())
            && ext_g[0].abs() < 1e-6
            && ext_g[1].abs() < 1e-6
            && (ext_g[2] - 1.0).abs() < 1e-6
            && (ext_g[3] + 1.0).abs() < 1e-6
    );

    check_grads(|v| iou_distill_loss(&v[0], &t_prob, &weights, tss, gain), std::slice::from_ref(&s_raw));
    let p_s = poison_nan_inf(&[b, 1, a]);
    assert_zero(iou_distill_loss(&p_s, &t_prob, &weights, tss, 0.0).unwrap(), &[p_s]);

    for (s, p, w, g) in [
        (&s_raw, &t_prob, &weights, -0.1),
        (&s_raw, &t_prob, &weights, f32::NAN),
        (&s_raw, &t_prob, &weights, f32::INFINITY),
        (&s_raw, &t_prob, &weights, 1.1e6),
        (&Tensor::zeros([b, 2, a]), &t_prob, &weights, gain),
        (&s_raw, &Tensor::zeros([b, 1, a + 1]), &weights, gain),
        (&s_raw, &t_prob, &Tensor::zeros([b, 1, a + 1]), gain),
    ] {
        assert!(iou_distill_loss(s, p, w, tss, g).is_err());
    }

    if let Some((dev, ctx)) = hardware_gpu() {
        let (gp, gw) = (t_prob.to_device(dev).unwrap(), weights.to_device(dev).unwrap());
        for (dtype, tol) in [(DType::F32, 1e-4), (DType::F16, 2e-2)] {
            if dtype == DType::F16 && !ctx.caps().shader_f16 {
                continue;
            }
            let gs = trainable(&s_raw.to_device(dev).unwrap().to_dtype(dtype).unwrap());
            let loss = iou_distill_loss(&gs, &gp, &gw, tss, gain).unwrap();
            let grad = f32v(&loss.backward().unwrap().get(&gs).unwrap().to_dtype(DType::F32).unwrap());
            assert!((loss.item::<f32>().unwrap() - val).abs() < tol && max_abs_diff(&grad, &want_g) < tol);
        }
    }
}

#[test]
fn teacher_weights_validation_normalization_and_serde() {
    let base = DistillConfig::new("t1.folo,t2.folo");
    let json = serde_json::to_string(&base).unwrap();
    assert!(base.teacher_weights.is_none() && !json.contains("teacher_weights"));
    assert_eq!(
        (
            base.normalized_teacher_weights(1).unwrap(),
            base.normalized_teacher_weights(2).unwrap(),
            base.normalized_teacher_weights(4).unwrap(),
            base.normalized_teacher_weights(0).unwrap_err().code(),
        ),
        (vec![1.0], vec![0.5, 0.5], vec![0.25; 4], "invalid_config")
    );
    let weighted = DistillConfig { teacher_weights: Some(vec![2.0, 1.0]), ..base.clone() };
    assert!(weighted.validate().is_ok());
    assert_serde_rt(&weighted);

    for (c, n, want) in [
        (DistillConfig { teacher_weights: Some(vec![3.0, 1.0]), ..base.clone() }, 2, vec![0.75, 0.25]),
        (DistillConfig { teacher_weights: Some(vec![2.5]), ..DistillConfig::new("t1.folo") }, 1, vec![1.0]),
        (DistillConfig { teacher_weights: Some(vec![f32::MAX; 2]), ..base.clone() }, 2, vec![0.5, 0.5]),
    ] {
        assert!(c.validate().is_ok() && c.normalized_teacher_weights(n).unwrap() == want);
    }
    let bad_ws: [&[f32]; 11] = [
        &[],
        &[0.0, 1.0],
        &[-0.0, 1.0],
        &[-0.25, 1.0],
        &[f32::NAN, 1.0],
        &[f32::INFINITY, 1.0],
        &[f32::NEG_INFINITY, 1.0],
        &[1e30, 1e-30],
        &[1e38, 1e-38],
        &[1.0, 1e-40, 1e-40],
        &[1.0, 1e-45, 1e-45],
    ];
    for ws in bad_ws {
        let c = DistillConfig { teacher_weights: Some(ws.to_vec()), ..base.clone() };
        assert!(c.validate().is_err(), "{ws:?}");
        assert_eq!(c.normalized_teacher_weights(ws.len().max(1)).unwrap_err().code(), "invalid_config");
    }
    let vfm_c =
        DistillConfig { teacher_weights: Some(vec![1.0]), ..DistillConfig::new_vfm("/data/vfm", 1.0) };
    let vfm_err = vfm_c.validate().unwrap_err();
    assert!(vfm_err.contains("distill.teacher_weights") && vfm_err.contains("distill.teacher"), "{vfm_err}");
    let mismatch = weighted.normalized_teacher_weights(3).unwrap_err();
    let msg = mismatch.to_string();
    assert!(mismatch.code() == "invalid_config" && msg.contains("2 weight(s)") && msg.contains("expected 3"));
}

#[test]
fn vfm_relation_loss_weights_pairs_per_image_and_detaches_bank() {
    // Three patches in each image. In image 0 the two valid patches are orthogonal for the
    // student, identical for the teacher. The singleton in image 1 contributes only its diagonal.
    let student = Tensor::from_vec(vec![1., 0., f32::NAN, 0., 2., 0., 1., 0., 0., 1., 0., 0.], [2, 2, 1, 3])
        .unwrap()
        .requires_grad_();
    let target =
        Tensor::from_vec(vec![2., 1., f32::INFINITY, 3., 0., 0.], [2, 1, 1, 3]).unwrap().requires_grad_();
    let mask = Tensor::from_vec(vec![1., 1., 0., 1., 0., 0.], [2, 1, 1, 3]).unwrap().requires_grad_();
    let loss = vfm_relation_loss(&student, &target, &mask, 0.75).unwrap();
    assert!((loss.item::<f32>().unwrap() - 0.75 * 2.0 * 2.0 / 5.0).abs() < 1e-6);
    let grads = loss.backward().unwrap();
    assert!(grads.get(&target).is_none() && grads.get(&mask).is_none());
    let grad = f32v(grads.get(&student).unwrap());
    assert!(grad.iter().all(|x| x.is_finite()));
    assert!(grad[1].abs() > 0.1 && grad[2] == 0.0 && grad[5..].iter().all(|&v| v == 0.0));
    for (m, gain) in [(&mask, 0.0), (&Tensor::zeros([2, 1, 1, 3]), 1.0)] {
        assert_zero(vfm_relation_loss(&student, &target, m, gain).unwrap(), std::slice::from_ref(&student));
    }
    assert!(vfm_relation_loss(&student, &target.t().unwrap(), &mask, 1.0).is_err());
    assert!(vfm_relation_loss(&student, &target, &mask, f32::NAN).is_err());
}
