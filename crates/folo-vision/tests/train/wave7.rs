//! Wave 7 algorithms: MAL, Scale-Adaptive NWD-IoU, Eps-Free TAL, BCKD, GT-Verified DFL KD,
//! background_cls_scale, Decoupled/Cautious WD, and Floor Conv+BN Gauge Normalization.

use std::sync::Arc;

use crate::common::{
    assert_ckpts_eq, assert_close_scale, assert_frontier_v2_gauge_norm_and_fuse, assert_gauge_norms_lifted,
    close_slice, cpu_tiny_train_cfg, f32s, frontier_v2_gauge_fixture, gauge_channel_norms, gpu_dev, gpu_lock,
    log_messages, max_abs_diff, on_dev, save_v1_weights, shapes_cfg, synth_train_data, train_opts,
};
use crate::resume;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_data::Split;
use folo_nn::Module;
use folo_nn::io::ModelConfig;
use folo_nn::optim::{GradSource, MuSgd, MuSgdWeights, Optimizer, ParamGroup, Sgd};
use folo_test_support::{TestDir, TestFile};
use folo_vision::assign::{TalConfig, assign, nwd_box, nwd_lambda};
use folo_vision::boxes::Xyxy;
use folo_vision::decode::make_anchors;
use folo_vision::loss::distill::{
    DistillConfig, DistillTargets, TeacherView, distill_loss_fused_device, distill_loss_fused_with_context,
    distill_loss_with_context, gt_verify_weights_cpu,
};
use folo_vision::loss::{
    DistillAssignment, ImageTargets, LossConfig, assign_batch, assign_batch_device, detection_loss,
    detection_loss_for_distill, detection_loss_host, loss_with_assignment,
};
use folo_vision::model::FoloModel;
use folo_vision::model::v2::{FoloV2Config, FoloV2Model};
use folo_vision::train::{GAUGE_TARGET_NORM, GaugeNormReport, OptimizerChoice, apply_floor_gauge_norm};
use folo_vision::{TrainConfig, TrainData, TrainOptions, Trainer};

struct MapGrads(Vec<(folo_core::TensorId, Tensor)>);
impl GradSource for MapGrads {
    fn grad(&self, param: &Tensor) -> Option<&Tensor> {
        self.0.iter().find(|(id, _)| *id == param.id()).map(|(_, g)| g)
    }
}

fn sample_batch(seed: u64) -> (Tensor, Tensor, folo_vision::decode::Anchors, Vec<ImageTargets>) {
    let (anchors, mut rng) = (make_anchors(64, 64, &[8, 16, 32], 0.5), Rng::seed(seed));
    let targets = vec![
        ImageTargets {
            boxes: vec![Xyxy::new(6., 6., 14., 14.), Xyxy::new(20., 18., 58., 56.)],
            labels: vec![0, 2],
            weights: None,
        },
        ImageTargets { boxes: vec![Xyxy::new(10., 28., 22., 38.)], labels: vec![1], weights: None },
    ];
    let n = anchors.len();
    (
        Tensor::randn([2, 64, n], 0., 1.2, &mut rng),
        Tensor::rand_uniform([2, 4, n], -3.5, 2.0, &mut rng),
        anchors,
        targets,
    )
}

fn p1_loss_cfg() -> LossConfig {
    LossConfig {
        mal_gamma: 1.5,
        nwd_weight: 0.5,
        tal: TalConfig { eps_free: true, nwd_weight: 0.5, ..Default::default() },
        ..Default::default()
    }
}

fn shrink_rep_branches(rep: &folo_vision::model::v2::WsQARepConv3x3, scale: f32) {
    if let Some(b) = &rep.branches {
        for w in [&b.w3x3, &b.w1x3, &b.w3x1, &b.w1x1].into_iter().chain(&b.gamma_id) {
            w.copy_from(&w.mul_scalar(scale).unwrap()).unwrap();
        }
    }
}

fn check_grad_pair(
    gg: &folo_core::Grads,
    gc: &folo_core::Grads,
    tg: (&Tensor, &Tensor),
    tc: (&Tensor, &Tensor),
    tag: &str,
) {
    for (name, g, c) in [("box", tg.0, tc.0), ("cls", tg.1, tc.1)] {
        assert_close_scale(
            &f32s(gg.get(g).unwrap()),
            &f32s(gc.get(c).unwrap()),
            1e-5,
            2e-4,
            &format!("{tag} {name}"),
        );
    }
}

#[test]
fn wave7_math_mal_nwd_bckd_eps_free_and_floor_gauge_norm() {
    let (bx, cl, anchors, targets) = sample_batch(11);
    let (cfg, n) = (p1_loss_cfg(), anchors.len());
    let asg = assign_batch(&bx, &cl, &anchors, &targets, &cfg).unwrap();
    let (bt, ct) = (bx.clone().requires_grad_(), cl.clone().requires_grad_());
    let grads = loss_with_assignment(&bt, &ct, &anchors, &asg, &cfg).unwrap().total.backward().unwrap();
    let check_fd = |base: &Tensor, ana: &[f32], spots: &[usize], atol: f32, eval: &dyn Fn(&Tensor) -> f32| {
        let v = f32s(base);
        for &idx in spots {
            let probe = |d: f32| {
                let mut u = v.clone();
                u[idx] += d;
                eval(&Tensor::from_vec(u, base.shape()).unwrap())
            };
            let num = (probe(1e-3) - probe(-1e-3)) / 2e-3;
            assert!((ana[idx] - num).abs() <= atol + 2e-2 * num.abs(), "[{idx}]: {} vs {num}", ana[idx]);
        }
    };
    let (img, anc) = (asg.image[0] as usize, asg.anchor[0] as usize);
    let fg_cls = (img * 4 + asg.label[0] as usize) * n + anc;
    check_fd(&cl, &f32s(grads.get(&ct).unwrap()), &[0, 5, 19, 42, cl.numel() - 1, fg_cls], 2e-3, &|c| {
        loss_with_assignment(&bx, c, &anchors, &asg, &cfg).unwrap().total_value
    });
    check_fd(
        &bx,
        &f32s(grads.get(&bt).unwrap()),
        &[0usize, 5, 16, 35, 50].map(|ch| (img * 64 + ch) * n + anc),
        5e-3,
        &|b| loss_with_assignment(b, &cl, &anchors, &asg, &cfg).unwrap().total_value,
    );
    assert!(
        nwd_lambda(&Xyxy::new(0., 0., 8., 8.), 0.5) > 0.40
            && nwd_lambda(&Xyxy::new(0., 0., 128., 128.), 0.5) < 1e-6
    );
    let b0 = Xyxy::new(10., 10., 18., 18.);
    assert!((nwd_box(&b0, &b0, 12.8) - 1.0).abs() < 1e-3);

    // Eps-free TAL
    let asg1 = |s, pd, pt, gt, tc| assign(&[s], 1, &[pd], &[pt], &[gt], &[0], &tc);
    let (gt, pd, ef) = (
        Xyxy::new(10., 10., 18., 18.),
        Xyxy::new(11., 11., 19., 19.),
        TalConfig { eps_free: true, ..Default::default() },
    );
    assert!(
        asg1(1e-18, pd, [14., 14.], gt, ef).target_scores[0]
            > asg1(1e-18, pd, [14., 14.], gt, TalConfig::default()).target_scores[0] * 5.0
    );
    let (u_box, pred_b) = (Xyxy::new(10., 10., 20., 20.), Xyxy::new(14.5, 14.5, 15.5, 15.5));
    let iou = folo_vision::boxes::box_iou(&pred_b, &u_box);
    let asg_ef = asg1(1e-32, pred_b, [15., 15.], u_box, TalConfig { alpha: 1.0, beta: 6.0, ..ef });
    assert!(asg_ef.fg_mask[0] && (asg_ef.target_scores[0] - iou).abs() <= 1e-5 * iou);

    // BCKD analytic gradient
    let (a, mut rng) = (make_anchors(32, 32, &[8, 16, 32], 0.5).len(), Rng::seed(21));
    let (sb, sc) =
        (Tensor::randn([1, 64, a], 0., 1., &mut rng), Tensor::rand_uniform([1, 3, a], -3., 3., &mut rng));
    let (tb, tc) =
        (Tensor::randn([1, 64, a], 0., 1., &mut rng), Tensor::rand_uniform([1, 3, a], -3., 3., &mut rng));
    let d_tgts = DistillTargets::new(&TeacherView::new(&tb, &tc, 16, 4.0).unwrap()).unwrap();
    let dcfg = DistillConfig { bckd_gamma: 1.5, cls_gain: 0.75, dfl_gain: 1.5, ..DistillConfig::new("t") };
    let (xl, zl) = (sc.clone().requires_grad_(), sb.clone().requires_grad_());
    let g_bckd = distill_loss_with_context(&zl, &xl, &d_tgts, 4.0, &dcfg, None, None)
        .unwrap()
        .total
        .backward()
        .unwrap();
    for (g, (x, p)) in
        f32s(g_bckd.get(&xl).unwrap()).into_iter().zip(f32s(&sc).into_iter().zip(f32s(&d_tgts.cls_prob)))
    {
        let diff = 1.0 / (1.0 + (-x).exp()) - p;
        let want = (dcfg.cls_gain / 4.0) * diff.abs().powf(1.5) * diff;
        assert!((g - want).abs() <= 1e-5 + 1e-4 * want.abs());
    }

    // Floor Conv+BN gauge norm on v1
    let mut grng = Rng::seed(7);
    let model = FoloModel::with_rng(ModelConfig::new("n", 4).unwrap(), &mut grng).unwrap();
    model.eval();
    {
        let _g = folo_core::no_grad();
        model.for_each_module(&mut |name, m| {
            if let Some(block) = (m as &dyn std::any::Any).downcast_ref::<folo_nn::ConvBnAct>()
                && !name.contains("stem")
                && let Some(bn) = &block.bn
            {
                block.conv.weight.copy_from(&block.conv.weight.mul_scalar(0.45).unwrap()).unwrap();
                bn.running_mean.copy_from(&bn.running_mean.add_scalar(0.15).unwrap()).unwrap();
                bn.running_var.copy_from(&bn.running_var.mul_scalar(0.25).unwrap()).unwrap();
            }
        });
    }
    let gx = Tensor::randn([1, 3, 64, 64], 0., 1., &mut grng);
    let (before, before_n) = (model.forward(&gx).unwrap(), gauge_channel_norms(&model).0);
    let rep = apply_floor_gauge_norm(&model).unwrap();
    assert!(
        rep.layers_visited >= 70
            && rep.channels_rescaled > 100
            && (rep.rep_layers_visited, rep.rep_layers_rescaled) == (0, 0)
    );
    let (after, after_n) = (model.forward(&gx).unwrap(), gauge_channel_norms(&model).0);
    assert_close_scale(&f32s(&after.box_raw), &f32s(&before.box_raw), 1e-4, 1e-4, "gauge box");
    assert_close_scale(&f32s(&after.cls_raw), &f32s(&before.cls_raw), 1e-4, 1e-4, "gauge cls");
    assert_gauge_norms_lifted(&before_n, &after_n, "v1 gauge");
}

#[test]
fn gt_verified_dfl_and_background_cls_scale_cpu_gpu_parity() {
    // 1. GT-verified DFL exact analytic CPU + GPU F32/F16 parity
    let anchors = make_anchors(16, 96, &[16], 0.5);
    let targets = [ImageTargets {
        boxes: vec![
            Xyxy::new(16., 0., 32., 16.),
            Xyxy::new(32., 0., 48., 16.),
            Xyxy::new(40., 0., 72., 16.),
            Xyxy::new(64., 0., 80., 16.),
            Xyxy::new(80., 0., 96., 16.),
        ],
        labels: vec![0; 5],
        weights: Some(vec![1., 0., 1., 1., 1.]),
    }];
    let loss = LossConfig { reg_max: 2, pseudo_weight_gamma: 1., ..Default::default() };
    let boxes = |x: [f32; 6]| Tensor::from_vec([[0.; 6], x].concat().repeat(4), [1, 8, 6]).unwrap();
    let small = -3f32.ln();
    let (student, teacher, cls) = (
        boxes([small, small, small, small, -0.015625, 0.]),
        boxes([0., 0.5, 0.5, 0., 0., 0.]),
        Tensor::zeros([1, 1, 6]),
    );
    let asg = assign_batch(&student, &cls, &anchors, &targets, &loss).unwrap();
    assert!(
        asg.anchor == [1, 2, 3, 4, 5]
            && asg.score[1] == 0.
            && asg.score.iter().filter(|&&s| s > 0.).count() == 4
    );
    let n = asg.target_score_sum() as f32;
    assert!(n > 1.);

    let (p, q) = (0.25, 1. / (1. + (-0.5f32).exp()));
    let weight = 1. / (4. * q * q) - 4. * p * p;
    let kl = q * (q / p).ln() + (1. - q) * ((1. - q) / (1. - p)).ln();
    let weights = gt_verify_weights_cpu(&student, &teacher, &anchors, &asg, 2).unwrap();
    close_slice(&f32s(&weights), &[0., weight, 0., 0., 0., 0.], 0., 1e-5, "verification weights");
    let cfg = DistillConfig {
        cls_gain: 0.,
        dfl_gain: 1.,
        temperature: 1.,
        gt_verify: true,
        ..DistillConfig::new("t")
    };
    let dt = DistillTargets::new(&TeacherView::new(&teacher, &cls, 2, cfg.temperature).unwrap()).unwrap();
    let sb = student.detach().requires_grad_();
    let cpu = distill_loss_with_context(&sb, &cls, &dt, n, &cfg, Some(&asg), Some(&weights)).unwrap();
    let grad = |total: &Tensor, bx: &Tensor| f32s(total.backward().unwrap().get(bx).unwrap());
    let cpu_grad = grad(&cpu.total, &sb);
    let g = weight * (q - p) / (4. * n);
    close_slice(
        &cpu_grad,
        &[[0., g, 0., 0., 0., 0.], [0., -g, 0., 0., 0., 0.]].concat().repeat(4),
        0.,
        1e-5,
        "student box grad",
    );
    close_slice(&[cpu.dfl, f32s(&cpu.total)[0]], &[weight * kl / n; 2], 0., 1e-5, "verified DFL");

    let _lock = gpu_lock();
    let device = gpu_dev();
    if let Some(dev) = device {
        let (bx, cl) = (on_dev(&student, dev), on_dev(&cls, dev));
        let (sup, assignment) =
            detection_loss_for_distill(&bx, &cl, &anchors, &targets, &loss, true).unwrap();
        let Some(DistillAssignment::Device(da)) = assignment else { panic!() };
        close_slice(&[sup.target_score_sum], &[n], 0., 1e-5, "tss");
        let inv = on_dev(&Tensor::scalar(n.recip()), dev);
        for dtype in [DType::F32, DType::F16] {
            let (tb, tc) =
                (on_dev(&teacher.to_dtype(dtype).unwrap(), dev), on_dev(&cls.to_dtype(dtype).unwrap(), dev));
            let bg = bx.detach().requires_grad_();
            let fused = distill_loss_fused_with_context(&bg, &cl, &tb, &tc, n, &cfg, Some(&da)).unwrap();
            let (total, stats) =
                distill_loss_fused_device(&bg, &cl, &tb, &tc, &inv, &cfg, Some(&da)).unwrap();
            for (dfl, total) in [(fused.dfl, &fused.total), (f32s(&stats)[1] / n, &total)] {
                close_slice(&[dfl, f32s(total)[0]], &[cpu.dfl; 2], 0., 1e-4, "DFL");
                close_slice(&grad(total, &bg), &cpu_grad, 0., 1e-4, "grad");
            }
        }
    }

    // 2. background_cls_scale fused matches CPU with zero-weight and ignored anchors
    let a4 = make_anchors(16, 64, &[16], 0.5);
    let t4 = [
        ImageTargets {
            boxes: vec![Xyxy::new(16., 0., 32., 16.), Xyxy::new(32., 0., 48., 16.)],
            labels: vec![0, 1],
            weights: Some(vec![1., 0.]),
        },
        ImageTargets::default(),
    ];
    let (sb4, sc4) = (
        Tensor::from_vec([[0.0f32; 4], [-0.5; 4]].concat().repeat(8), [2, 8, 4]).unwrap(),
        Tensor::zeros([2, 2, 4]),
    );
    let (tb4, tc4) = (Tensor::zeros([2, 8, 4]), Tensor::full([2, 2, 4], -2.0));
    let dt4 = DistillTargets::new(&TeacherView::new(&tb4, &tc4, 2, 4.0).unwrap()).unwrap();
    for threshold in [0.0, 0.1] {
        let lcfg = LossConfig {
            reg_max: 2,
            pseudo_weight_gamma: 1.0,
            pseudo_ignore_below: threshold,
            ..Default::default()
        };
        let asg = assign_batch(&sb4, &sc4, &a4, &t4, &lcfg).unwrap();
        assert!(asg.score[0] > 0.5);
        if threshold == 0.0 {
            assert!(asg.anchor == [1, 2] && asg.score[1] == 0.0);
        } else {
            assert!(asg.anchor == [1] && asg.ignore_cls == [6]);
        }
        let Some(dev) = device else { continue };
        let (bg, cg) = (on_dev(&sb4, dev).requires_grad_(), on_dev(&sc4, dev).requires_grad_());
        let Some(DistillAssignment::Device(da)) =
            detection_loss_for_distill(&bg, &cg, &a4, &t4, &lcfg, true).unwrap().1
        else {
            panic!()
        };
        let (n4, inv4) = (2.5f32, on_dev(&Tensor::scalar(1.0 / 2.5f32), dev));
        for (gamma, scale, verify, dtype) in [
            (0.0, 0.25, false, DType::F32),
            (0.0, 0.0, true, DType::F16),
            (1.5, 0.25, true, DType::F32),
            (1.5, 0.0, false, DType::F16),
        ] {
            let dcfg = DistillConfig {
                bckd_gamma: gamma,
                background_cls_scale: scale,
                gt_verify: verify,
                ..DistillConfig::new("t")
            };
            let vw = verify.then(|| gt_verify_weights_cpu(&sb4, &tb4, &a4, &asg, 2).unwrap());
            let (bc, cc) = (sb4.detach().requires_grad_(), sc4.detach().requires_grad_());
            let c_out =
                distill_loss_with_context(&bc, &cc, &dt4, n4, &dcfg, Some(&asg), vw.as_ref()).unwrap();
            let gc = c_out.total.backward().unwrap();
            let (bt, ct) =
                (on_dev(&tb4.to_dtype(dtype).unwrap(), dev), on_dev(&tc4.to_dtype(dtype).unwrap(), dev));
            assert!(distill_loss_fused_with_context(&bg, &cg, &bt, &ct, n4, &dcfg, None).is_err());
            let kd = distill_loss_fused_with_context(&bg, &cg, &bt, &ct, n4, &dcfg, Some(&da)).unwrap();
            let (total, stats) =
                distill_loss_fused_device(&bg, &cg, &bt, &ct, &inv4, &dcfg, Some(&da)).unwrap();
            let st = f32s(&stats);
            for (cls, dfl, total) in [(kd.cls, kd.dfl, kd.total), (st[0] / n4, st[1] / n4, total)] {
                let tag = format!("g={gamma} s={scale} t={threshold}");
                close_slice(
                    &[cls, dfl, f32s(&total)[0]],
                    &[c_out.cls, c_out.dfl, f32s(&c_out.total)[0]],
                    1e-5,
                    1e-4,
                    &tag,
                );
                check_grad_pair(&total.backward().unwrap(), &gc, (&bg, &cg), (&bc, &cc), &tag);
            }
        }
    }
}

#[test]
fn gpu_parity_p1_p2_p3() {
    let _lock = gpu_lock();
    let Some(dev) = gpu_dev() else { return };
    let (bx, cl, anchors, targets) = sample_batch(31);
    let cfg = p1_loss_cfg();
    let (b_gpu, c_gpu) = (on_dev(&bx, dev), on_dev(&cl, dev));
    let (asg_cpu, asg_gpu) = (
        assign_batch(&bx, &cl, &anchors, &targets, &cfg).unwrap(),
        assign_batch_device(&b_gpu, &c_gpu, &anchors, &targets, &cfg).unwrap(),
    );
    assert_eq!((asg_cpu.num_fg(), &asg_cpu.anchor), (asg_gpu.num_fg(), &asg_gpu.anchor));
    assert_close_scale(&asg_gpu.score, &asg_cpu.score, 1e-5, 1e-4, "P1 scores");

    let ((bc, cc), (bg, cg)) = (
        (bx.clone().requires_grad_(), cl.clone().requires_grad_()),
        (b_gpu.clone().requires_grad_(), c_gpu.clone().requires_grad_()),
    );
    let l_cpu = detection_loss_host(&bc, &cc, &anchors, &targets, &cfg).unwrap();
    let (l_gpu, dev_asg) = detection_loss_for_distill(&bg, &cg, &anchors, &targets, &cfg, true).unwrap();
    for (g, c) in [
        (l_gpu.items.box_, l_cpu.items.box_),
        (l_gpu.items.cls, l_cpu.items.cls),
        (l_gpu.items.dfl, l_cpu.items.dfl),
    ] {
        assert!((g - c).abs() <= 1e-4 + 1e-4 * c.abs());
    }
    check_grad_pair(
        &l_gpu.total.backward().unwrap(),
        &l_cpu.total.backward().unwrap(),
        (&bg, &cg),
        (&bc, &cc),
        "P1",
    );

    // P2: BCKD + GT-Verified DFL KD
    let mut rng = Rng::seed(99);
    let (t_box, t_cls) = (
        bx.add(&Tensor::randn(bx.shape().clone(), 0., 0.4, &mut rng)).unwrap(),
        cl.add(&Tensor::randn(cl.shape().clone(), 0., 0.8, &mut rng)).unwrap(),
    );
    let kd_cfg = DistillConfig { bckd_gamma: 1.5, gt_verify: true, ..DistillConfig::new("t") };
    let dt = DistillTargets::new(&TeacherView::new(&t_box, &t_cls, 16, kd_cfg.temperature).unwrap()).unwrap();
    let vw_cpu = gt_verify_weights_cpu(&bx, &t_box, &anchors, &asg_cpu, 16).unwrap();
    let ((kbc, kcc), (kbg, kcg)) = (
        (bx.clone().requires_grad_(), cl.clone().requires_grad_()),
        (b_gpu.clone().requires_grad_(), c_gpu.clone().requires_grad_()),
    );
    let kd_cpu = distill_loss_with_context(
        &kbc,
        &kcc,
        &dt,
        l_cpu.target_score_sum,
        &kd_cfg,
        Some(&asg_cpu),
        Some(&vw_cpu),
    )
    .unwrap();
    let Some(DistillAssignment::Device(gpu_asg)) = dev_asg.as_ref() else { panic!() };
    let kd_gpu = distill_loss_fused_with_context(
        &kbg,
        &kcg,
        &on_dev(&t_box, dev),
        &on_dev(&t_cls, dev),
        l_gpu.target_score_sum,
        &kd_cfg,
        Some(gpu_asg),
    )
    .unwrap();
    assert!(
        (kd_gpu.cls - kd_cpu.cls).abs() <= 1e-4 + 1e-4 * kd_cpu.cls.abs()
            && (kd_gpu.dfl - kd_cpu.dfl).abs() <= 1e-4 + 1e-4 * kd_cpu.dfl.abs()
    );
    check_grad_pair(
        &kd_gpu.total.backward().unwrap(),
        &kd_cpu.total.backward().unwrap(),
        (&kbg, &kcg),
        (&kbc, &kcc),
        "P2",
    );

    // P3: Decoupled & Cautious WD CPU vs GPU parity (Sgd + MuSgd)
    let grp = |p: &Tensor, cautious| {
        ParamGroup::new("decay", vec![("w".into(), p.clone())])
            .lr(0.01)
            .momentum(0.937)
            .weight_decay(0.004)
            .decoupled_wd(true)
            .cautious_wd(cautious)
    };
    for cautious in [false, true] {
        let mut r = Rng::seed(77);
        let p0 = Tensor::randn([16, 16, 3, 3], 0., 0.5, &mut r);
        let grads =
            [Tensor::randn([16, 16, 3, 3], 0., 0.2, &mut r), Tensor::randn([16, 16, 3, 3], 0., 0.2, &mut r)];
        let (p_cpu, p_gpu) = (p0.clone(), on_dev(&p0, dev));
        let (mut oc, mut og) =
            (Sgd::new(vec![grp(&p_cpu, cautious)]).unwrap(), Sgd::new(vec![grp(&p_gpu, cautious)]).unwrap());
        for g in &grads {
            oc.step(&MapGrads(vec![(p_cpu.id(), g.clone())])).unwrap();
            og.step(&MapGrads(vec![(p_gpu.id(), on_dev(g, dev))])).unwrap();
        }
        assert_close_scale(&f32s(&p_gpu), &f32s(&p_cpu), 1e-6, 1e-5, "P3 Sgd");
        let (pm_cpu, pm_gpu, w) = (p0.clone(), on_dev(&p0, dev), MuSgdWeights { muon: 0.5, sgd: 0.5 });
        let (mut mc, mut mg) = (
            MuSgd::with_weights(vec![grp(&pm_cpu, cautious)], w).unwrap(),
            MuSgd::with_weights(vec![grp(&pm_gpu, cautious)], w).unwrap(),
        );
        mc.step(&MapGrads(vec![(pm_cpu.id(), grads[0].clone())])).unwrap();
        mg.step(&MapGrads(vec![(pm_gpu.id(), on_dev(&grads[0], dev))])).unwrap();
        assert_close_scale(&f32s(&pm_gpu), &f32s(&pm_cpu), 1e-4, 1e-3, "P3 MuSgd");
    }
}

#[test]
fn wave7_safety_validation_resume_and_gpu_distill_regressions() {
    let (anchors32, cfg_frac) =
        (make_anchors(32, 32, &[8, 16, 32], 0.5), LossConfig { mal_gamma: 0.5, ..Default::default() });
    {
        let _lock = gpu_lock();
        for dev in std::iter::once(Device::Cpu).chain(gpu_dev()) {
            let bx = on_dev(&Tensor::zeros([1, 64, anchors32.len()]), dev).requires_grad_();
            let cl = on_dev(&Tensor::full([1, 3, anchors32.len()], -120.0), dev).requires_grad_();
            let out =
                detection_loss_host(&bx, &cl, &anchors32, &[ImageTargets::default()], &cfg_frac).unwrap();
            assert!(
                out.total_value.is_finite()
                    && f32s(out.total.backward().unwrap().get(&cl).unwrap()).iter().all(|v| v.is_finite())
            );
        }
    }

    let make_data = |classes: &[&str]| {
        let mut s = shapes_cfg(4, 2, 64, 9, classes);
        s.max_objects = 2;
        synth_train_data(&s)
    };
    let cpu_base = cpu_tiny_train_cfg(1);
    for bad in [
        TrainConfig { optimizer: OptimizerChoice::Adamw, cautious_wd: true, ..cpu_base.clone() },
        TrainConfig { optimizer: OptimizerChoice::Sgd, cls_lr_close_scale: 0.5, ..cpu_base.clone() },
        TrainConfig { loss: LossConfig { mal_gamma: -0.1, ..Default::default() }, ..cpu_base.clone() },
        TrainConfig { cls_lr_close_scale: 0.0, ..cpu_base.clone() },
    ] {
        assert!(Trainer::new(bad, make_data(&["circle", "square"]), TrainOptions::default()).is_err());
    }
    let (src_w, run_dir) = (TestFile::new("wave7-xfer", "src.folo"), TestDir::new("wave7-resume"));
    save_v1_weights(&src_w, "n", &["circle", "square"]);
    let w7_cfg = TrainConfig {
        epochs: 2,
        optimizer: OptimizerChoice::Musgd,
        lr0: 0.005,
        loss: p1_loss_cfg(),
        decoupled_wd: true,
        cautious_wd: true,
        wd_eff: Some(0.004),
        gauge_norm: true,
        ..cpu_base.clone()
    };
    let tr = Trainer::new(
        w7_cfg,
        make_data(&["circle", "square", "triangle"]),
        TrainOptions { weights: Some(src_w.path().to_path_buf()), ..Default::default() },
    )
    .unwrap();
    let cls_bias = f32s(
        &tr.model().named_parameters().into_iter().find(|(n, _)| n == "head.cls.p3.out.bias").unwrap().1,
    );
    assert!((cls_bias[0] - (-4.595_12)).abs() < 1e-4);
    let ckpt = run_dir.join("last.folo");
    tr.save_checkpoint(&ckpt).unwrap();
    let rrc =
        resume(&ckpt, make_data(&["circle", "square", "triangle"]), TrainOptions::default()).run_config();
    assert_eq!(
        (
            rrc["resolved"]["weight_decay"].as_f64(),
            rrc["train"]["decoupled_wd"].as_bool(),
            rrc["train"]["cautious_wd"].as_bool()
        ),
        (Some(0.004), Some(true), Some(true))
    );

    let (bx, cl, anchors, targets) = sample_batch(99);
    let (a, cfg, empty_t) =
        (anchors.len(), LossConfig::default(), [ImageTargets::default(), ImageTargets::default()]);
    let mut tb_v = f32s(&bx);
    tb_v[0] = f32::INFINITY;
    let tb_bad = Tensor::from_vec(tb_v, bx.shape()).unwrap();
    let dcfg = DistillConfig { bckd_gamma: 1.5, gt_verify: true, ..DistillConfig::new("t") };
    let (sup_c, asg_c) = detection_loss_for_distill(&bx, &cl, &anchors, &empty_t, &cfg, true).unwrap();
    let Some(DistillAssignment::Host(ha)) = asg_c else { panic!() };
    let mk_tgt = |tb| DistillTargets::new(&TeacherView::new(tb, &cl, 16, dcfg.temperature).unwrap()).unwrap();
    let (tgt_c, tgt_ok) = (mk_tgt(&tb_bad), mk_tgt(&bx));
    let vw_c = gt_verify_weights_cpu(&bx, &tb_bad, &anchors, &ha, 16).unwrap();
    let kd_c =
        |tgt, vw| distill_loss_with_context(&bx, &cl, tgt, sup_c.target_score_sum, &dcfg, Some(&ha), vw);
    assert!(
        kd_c(&tgt_c, Some(&vw_c)).unwrap().dfl.is_nan()
            && kd_c(&tgt_ok, None).is_err()
            && kd_c(&tgt_ok, Some(&Tensor::zeros([2, 1, 1, a]))).unwrap().dfl == 0.0
    );

    let (teacher_file, bad_init) =
        (TestFile::new("wave7-t65", "teacher.folo"), TestFile::new("wave7-nf", "init.folo"));
    save_v1_weights(&teacher_file, "n", &["circle", "square"]);
    {
        let mut init_m = FoloModel::new(ModelConfig::new("n", 2).unwrap()).unwrap();
        init_m.set_classes(vec!["circle".into(), "square".into()]).unwrap();
        let _g = folo_core::no_grad();
        let w = &init_m.backbone.stem.conv.weight;
        w.copy_from(&Tensor::full(w.dims(), 1e38f32)).unwrap();
        init_m.save(&bad_init).unwrap();
    }
    let classes = vec!["circle".into(), "square".into()];
    let two_ds = |split| {
        Arc::new(folo_data::InMemoryDataset {
            samples: [255u8, 0]
                .map(|px| folo_data::Sample {
                    image: folo_data::Image::new(64, 64, [px; 3]),
                    boxes: vec![folo_data::BBox::new(0, 0.5, 0.5, 0.4, 0.4)],
                    weights: None,
                })
                .to_vec(),
            classes: classes.clone(),
            split,
        })
    };
    let distill_cfg = DistillConfig {
        bckd_gamma: 1.5,
        gt_verify: true,
        ..DistillConfig::new(teacher_file.path().to_string_lossy())
    };
    let sgd_cfg = |dev_str: &str| TrainConfig {
        batch: 1,
        nbs: 1,
        optimizer: OptimizerChoice::Sgd,
        device: dev_str.into(),
        distill: Some(distill_cfg.clone()),
        ..cpu_base.clone()
    };
    let run_nf = |dev_str: &str| {
        let td = TrainData { train: two_ds(Split::Train), val: two_ds(Split::Val), classes: classes.clone() };
        let sum = Trainer::new(
            sgd_cfg(dev_str),
            td,
            TrainOptions { weights: Some(bad_init.path().to_path_buf()), ..Default::default() },
        )
        .unwrap()
        .run()
        .unwrap();
        assert!(sum.epochs_completed == 1 && sum.epochs[0].train_loss.total.is_finite());
    };
    run_nf("cpu");

    let _lock = gpu_lock();
    let Some(dev) = gpu_dev() else { return };
    let (sb_g, sc_g) = (on_dev(&bx, dev).requires_grad_(), on_dev(&cl, dev).requires_grad_());
    let (tb_g, tc_g, bx_g) = (on_dev(&tb_bad, dev), on_dev(&cl, dev), on_dev(&bx, dev));
    let (sup_g, asg_g) = detection_loss_for_distill(&sb_g, &sc_g, &anchors, &empty_t, &cfg, true).unwrap();
    let Some(DistillAssignment::Device(mut da)) = asg_g else { panic!() };
    assert!(
        distill_loss_fused_with_context(&sb_g, &sc_g, &tb_g, &tc_g, sup_g.target_score_sum, &dcfg, Some(&da))
            .unwrap()
            .dfl
            .is_nan()
    );
    assert!(distill_loss_fused_with_context(&sb_g, &sc_g, &bx_g, &tc_g, 1.0, &dcfg, None).is_err());
    da.desc.g = usize::MAX;
    assert!(distill_loss_fused_with_context(&sb_g, &sc_g, &bx_g, &tc_g, 1.0, &dcfg, Some(&da)).is_err());

    let (sb_m, sc_m) = (on_dev(&bx, dev).requires_grad_(), on_dev(&cl, dev).requires_grad_());
    let (sup_m, asg_m) = detection_loss_for_distill(&sb_m, &sc_m, &anchors, &targets, &cfg, true).unwrap();
    let Some(DistillAssignment::Device(da_m)) = asg_m else { panic!() };
    let kd_m = distill_loss_fused_with_context(
        &sb_m,
        &sc_m,
        &bx_g,
        &tc_g,
        sup_m.target_score_sum,
        &dcfg,
        Some(&da_m),
    )
    .unwrap();
    da_m.dense.copy_from(&da_m.dense.zeros_like().unwrap()).unwrap();
    assert!(sup_m.total.backward().is_err() && kd_m.total.backward().is_err());

    let mut syn = shapes_cfg(3, 1, 64, 17, &["circle", "square"]);
    (syn.max_objects, syn.empty_fraction) = (2, 0.5);
    let loss65 = LossConfig {
        mal_gamma: 1.5,
        tal: TalConfig { topk: 65, ..Default::default() },
        ..Default::default()
    };
    assert!(
        Trainer::new(
            TrainConfig { loss: loss65, ..sgd_cfg("gpu:0") },
            synth_train_data(&syn),
            TrainOptions::default()
        )
        .unwrap()
        .run()
        .unwrap()
        .epochs[0]
            .train_loss
            .total
            .is_finite()
    );
    run_nf("gpu:0");
    let _ = detection_loss(&bx, &cl, &anchors, &targets, &cfg).unwrap();
}

#[test]
fn floor_gauge_norm_folo2_frontier_cpu_fuse_legacy_and_trainer_determinism() {
    let mut model = frontier_v2_gauge_fixture(401);
    let x = Tensor::randn([1, 3, 64, 64], 0.0, 1.0, &mut Rng::seed(402));
    let report = assert_frontier_v2_gauge_norm_and_fuse(&mut model, &x, "Frontier FoloV2Model");
    assert!(report.layers_visited > report.rep_layers_visited + 25 && report.channels_rescaled > 500);
    assert_eq!(apply_floor_gauge_norm(&model).unwrap(), GaugeNormReport::default());

    let legacy =
        FoloV2Model::with_rng(FoloV2Config::new("n", 3).unwrap().with_spec(2), &mut Rng::seed(403)).unwrap();
    legacy.eval();
    {
        let _g = folo_core::no_grad();
        legacy.backbone.cnn().stage2.reps().iter().for_each(|r| shrink_rep_branches(r, 0.35));
    }
    let run_eval = |m: &FoloV2Model| {
        let _g = folo_core::no_grad();
        m.forward(&x).unwrap()
    };
    let y0 = run_eval(&legacy);
    let legacy_rep = apply_floor_gauge_norm(&legacy).unwrap();
    assert!(legacy_rep.rep_layers_visited >= 20 && legacy_rep.rep_layers_rescaled > 0);
    let y1 = run_eval(&legacy);
    assert!(max_abs_diff(&y1.box_raw, &y0.box_raw) < 1e-5 && max_abs_diff(&y1.cls_raw, &y0.cls_raw) < 1e-5);

    let src_file = TestFile::new("gauge-v2-xfer", "src_v2.folo");
    let mut src_model =
        FoloV2Model::with_rng(FoloV2Config::new("n", 2).unwrap(), &mut Rng::seed(404)).unwrap();
    src_model.set_classes(vec!["circle".into(), "square".into()]).unwrap();
    {
        let _g = folo_core::no_grad();
        src_model.for_each_module(&mut |_, m| {
            if let Some(rep) =
                (m as &dyn std::any::Any).downcast_ref::<folo_vision::model::v2::WsQARepConv3x3>()
            {
                shrink_rep_branches(rep, 0.4);
            }
        });
    }
    let (_, src_rep_norms) = gauge_channel_norms(&src_model);
    assert!(src_rep_norms.iter().all(|&n| n < GAUGE_TARGET_NORM));
    src_model.save(&src_file).unwrap();

    let mut s = shapes_cfg(4, 2, 64, 19, &["circle", "square"]);
    s.max_objects = 2;
    let td = synth_train_data(&s);
    let cfg = TrainConfig {
        arch: "folo2-n".into(),
        epochs: 1,
        gauge_norm: true,
        seed: 42,
        ..cpu_tiny_train_cfg(1)
    };
    let (dir1, dir2) = (TestDir::new("gauge-v2-det1"), TestDir::new("gauge-v2-det2"));
    let ((opts1, log1), (opts2, _)) = (train_opts(Some(dir1.path())), train_opts(Some(dir2.path())));
    let mk_tr = |opts| {
        Trainer::new(
            cfg.clone(),
            td.clone(),
            TrainOptions { weights: Some(src_file.path().to_path_buf()), ..opts },
        )
        .unwrap()
    };
    let mut tr1 = mk_tr(opts1);
    assert_gauge_norms_lifted(&src_rep_norms, &gauge_channel_norms(tr1.detector()).1, "setup rep norm");
    let sum1 = tr1.run().unwrap();
    assert!(sum1.epochs_completed == 1 && sum1.epochs[0].train_loss.total.is_finite());
    assert!(
        log_messages(&log1).iter().any(|m| m.contains("floor gauge norm:") && m.contains("WS-QARepConv3x3"))
    );
    mk_tr(opts2).run().unwrap();
    assert_ckpts_eq(&dir1.join("weights/last.folo"), &dir2.join("weights/last.folo"), "folo2 gauge_norm det");
}
