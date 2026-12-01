//! Integration, finite-difference, forward-preservation, and CPU-vs-GPU parity tests for Wave 7 training
//! algorithms (P1: MAL + Scale-Adaptive NWD-IoU + Eps-Free TAL; P2: Conflict-Free BCKD + GT-Verified DFL KD;
//! P3: Decoupled & Cautious WD + Floor Conv+BN Gauge Normalization + Stage-2 Mosaic-Off Safeguards).

mod common;

use std::sync::Arc;

use common::{
    assert_close_scale, cpu_tiny_train_cfg, f32s, gpu_dev, on_dev, save_v1_weights, shapes_cfg,
    synth_train_data,
};
use folo_core::rng::Rng;
use folo_core::{Device, Tensor};
use folo_data::Split;
use folo_nn::Module;
use folo_nn::io::ModelConfig;
use folo_nn::optim::{GradSource, MuSgd, MuSgdWeights, Optimizer, ParamGroup, Sgd};
use folo_test_support::{TestDir, TestFile};
use folo_vision::assign::{TalConfig, assign, nwd_box, nwd_lambda};
use folo_vision::boxes::Xyxy;
use folo_vision::decode::make_anchors;
use folo_vision::loss::distill::{
    DistillConfig, DistillTargets, TeacherView, distill_loss_fused_with_context, distill_loss_with_context,
    gt_verify_weights_cpu,
};
use folo_vision::loss::{
    DistillAssignment, ImageTargets, LossConfig, assign_batch, assign_batch_device, detection_loss,
    detection_loss_for_distill, detection_loss_host, loss_with_assignment,
};
use folo_vision::model::FoloModel;
use folo_vision::train::{GAUGE_TARGET_NORM, OptimizerChoice, ResumeOverrides, apply_floor_gauge_norm};
use folo_vision::{TrainConfig, TrainData, TrainOptions, Trainer};

struct MapGrads(Vec<(folo_core::TensorId, Tensor)>);

impl GradSource for MapGrads {
    fn grad(&self, param: &Tensor) -> Option<&Tensor> {
        self.0.iter().find(|(id, _)| *id == param.id()).map(|(_, g)| g)
    }
}

fn sample_batch(seed: u64) -> (Tensor, Tensor, folo_vision::decode::Anchors, Vec<ImageTargets>) {
    let anchors = make_anchors(64, 64, &[8, 16, 32], 0.5);
    let a = anchors.len();
    let mut rng = Rng::seed(seed);
    let box_raw = Tensor::randn([2, 64, a], 0.0, 1.2, &mut rng);
    let cls_raw = Tensor::rand_uniform([2, 4, a], -3.5, 2.0, &mut rng);
    let targets = vec![
        ImageTargets {
            boxes: vec![Xyxy::new(6.0, 6.0, 14.0, 14.0), Xyxy::new(20.0, 18.0, 58.0, 56.0)],
            labels: vec![0, 2],
        },
        ImageTargets { boxes: vec![Xyxy::new(10.0, 28.0, 22.0, 38.0)], labels: vec![1] },
    ];
    (box_raw, cls_raw, anchors, targets)
}

fn p1_loss_cfg() -> LossConfig {
    LossConfig {
        mal_gamma: 1.5,
        nwd_weight: 0.5,
        tal: TalConfig { eps_free: true, nwd_weight: 0.5, ..TalConfig::default() },
        ..LossConfig::default()
    }
}

fn conv_bn_channel_norms(model: &FoloModel) -> Vec<f32> {
    let mut norms = Vec::new();
    model.for_each_module(&mut |_, m| {
        if let Some(block) = (m as &dyn std::any::Any).downcast_ref::<folo_nn::ConvBnAct>()
            && block.conv.bias.is_none()
            && block.bn.is_some()
        {
            let w = f32s(&block.conv.weight);
            let c_out = block.conv.weight.dims()[0];
            let fan = w.len() / c_out;
            norms.extend(
                (0..c_out).map(|c| w[c * fan..(c + 1) * fan].iter().map(|v| v * v).sum::<f32>().sqrt()),
            );
        }
    });
    norms
}

#[test]
fn finite_diff_mal_and_scale_adaptive_nwd() {
    let (box_raw, cls_raw, anchors, targets) = sample_batch(11);
    let cfg = p1_loss_cfg();
    let asg = assign_batch(&box_raw, &cls_raw, &anchors, &targets, &cfg).unwrap();
    assert!(asg.num_fg() > 0);

    let (b_t, c_t) = (box_raw.clone().requires_grad_(), cls_raw.clone().requires_grad_());
    let grads = loss_with_assignment(&b_t, &c_t, &anchors, &asg, &cfg).unwrap().total.backward().unwrap();
    let (g_cls, g_box) = (f32s(grads.get(&c_t).unwrap()), f32s(grads.get(&b_t).unwrap()));

    let eps = 1e-3f32;
    let check_fd =
        |base: &Tensor, ana: &[f32], spots: &[usize], atol: f32, tag: &str, eval: &dyn Fn(&Tensor) -> f32| {
            let v = f32s(base);
            for &idx in spots {
                let probe = |delta: f32| {
                    let mut u = v.clone();
                    u[idx] += delta;
                    eval(&Tensor::from_vec(u, base.shape()).unwrap())
                };
                let num = (probe(eps) - probe(-eps)) / (2.0 * eps);
                assert!(
                    (ana[idx] - num).abs() <= atol + 2e-2 * num.abs(),
                    "{tag}[{idx}]: ana={} num={num}",
                    ana[idx]
                );
            }
        };
    let mut cls_spots = vec![0usize, 5, 19, 42, cls_raw.numel() - 1];
    cls_spots
        .push((asg.image[0] as usize * 4 + asg.label[0] as usize) * anchors.len() + asg.anchor[0] as usize);
    check_fd(&cls_raw, &g_cls, &cls_spots, 2e-3, "MAL FD", &|c| {
        loss_with_assignment(&box_raw, c, &anchors, &asg, &cfg).unwrap().total_value
    });

    let (img, anc) = (asg.image[0] as usize, asg.anchor[0] as usize);
    let box_spots: Vec<usize> =
        [0usize, 5, 16, 35, 50].map(|ch| (img * 64 + ch) * anchors.len() + anc).to_vec();
    check_fd(&box_raw, &g_box, &box_spots, 5e-3, "Box NWD FD", &|b| {
        loss_with_assignment(b, &cls_raw, &anchors, &asg, &cfg).unwrap().total_value
    });

    assert!(nwd_lambda(&Xyxy::new(0.0, 0.0, 8.0, 8.0), 0.5) > 0.40);
    assert!(nwd_lambda(&Xyxy::new(0.0, 0.0, 128.0, 128.0), 0.5) < 1e-6);
    let b0 = Xyxy::new(10.0, 10.0, 18.0, 18.0);
    assert!((nwd_box(&b0, &b0, 12.8) - 1.0).abs() < 1e-3);
}

#[test]
fn bckd_gradient_matches_analytic_formula() {
    let a = make_anchors(32, 32, &[8, 16, 32], 0.5).len();
    let mut rng = Rng::seed(21);
    let (sb, sc) =
        (Tensor::randn([1, 64, a], 0.0, 1.0, &mut rng), Tensor::rand_uniform([1, 3, a], -3.0, 3.0, &mut rng));
    let (tb, tc) =
        (Tensor::randn([1, 64, a], 0.0, 1.0, &mut rng), Tensor::rand_uniform([1, 3, a], -3.0, 3.0, &mut rng));

    let targets = DistillTargets::new(&TeacherView::new(&tb, &tc, 16, 4.0).unwrap()).unwrap();
    let cfg = DistillConfig { bckd_gamma: 1.5, cls_gain: 0.75, dfl_gain: 1.5, ..DistillConfig::new("t") };
    let (x, z) = (sc.clone().requires_grad_(), sb.clone().requires_grad_());
    let gx = f32s(
        distill_loss_with_context(&z, &x, &targets, 4.0, &cfg, None, None)
            .unwrap()
            .total
            .backward()
            .unwrap()
            .get(&x)
            .unwrap(),
    );
    let (xv, pv, scale) = (f32s(&sc), f32s(&targets.cls_prob), cfg.cls_gain / 4.0);
    for i in 0..xv.len() {
        let diff = 1.0 / (1.0 + (-xv[i]).exp()) - pv[i];
        let want = scale * diff.abs().powf(1.5) * diff;
        assert!(
            (gx[i] - want).abs() <= 1e-5 + 1e-4 * want.abs(),
            "BCKD grad[{i}]: got {} want {want}",
            gx[i]
        );
    }
}

#[test]
fn floor_gauge_norm_preserves_full_folo_n_forward() {
    let mut rng = Rng::seed(7);
    let model = FoloModel::with_rng(ModelConfig::new("n", 4).unwrap(), &mut rng).unwrap();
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
    let x = Tensor::randn([1, 3, 64, 64], 0.0, 1.0, &mut rng);
    let (before, before_norms) = (model.forward(&x).unwrap(), conv_bn_channel_norms(&model));
    let report = apply_floor_gauge_norm(&model).unwrap();
    assert!(report.layers_visited >= 70 && report.channels_rescaled > 100, "{report:?}");

    let (after, after_norms) = (model.forward(&x).unwrap(), conv_bn_channel_norms(&model));
    assert_close_scale(&f32s(&after.box_raw), &f32s(&before.box_raw), 1e-4, 1e-4, "gauge norm box_raw");
    assert_close_scale(&f32s(&after.cls_raw), &f32s(&before.cls_raw), 1e-4, 1e-4, "gauge norm cls_raw");
    assert_eq!(before_norms.len(), after_norms.len());
    for (&b, &a) in before_norms.iter().zip(&after_norms) {
        if b > 1e-4 {
            let expected = if b < GAUGE_TARGET_NORM { (b * 4.0).min(GAUGE_TARGET_NORM) } else { b };
            assert!(
                (a - expected).abs() <= 1e-4 * expected.max(1.0),
                "before={b}, after={a}, expected={expected}"
            );
        }
    }
    const { assert!(GAUGE_TARGET_NORM > 1.4) };
}

#[test]
fn eps_free_fixes_tiny_metric_attenuation_and_defaults_unchanged() {
    let (gt, pd) = (Xyxy::new(10.0, 10.0, 18.0, 18.0), Xyxy::new(11.0, 11.0, 19.0, 19.0));
    let legacy = assign(&[1e-18], 1, &[pd], &[[14.0, 14.0]], &[gt], &[0], &TalConfig::default());
    let eps_free = assign(
        &[1e-18],
        1,
        &[pd],
        &[[14.0, 14.0]],
        &[gt],
        &[0],
        &TalConfig { eps_free: true, ..Default::default() },
    );
    assert!(eps_free.target_scores[0] > legacy.target_scores[0] * 5.0);

    let (box_raw, cls_raw, anchors, targets) = sample_batch(55);
    let def_cfg = LossConfig::default();
    let l1 = detection_loss(&box_raw, &cls_raw, &anchors, &targets, &def_cfg).unwrap();
    let l2 = detection_loss_host(&box_raw, &cls_raw, &anchors, &targets, &def_cfg).unwrap();
    assert_eq!((l1.total_value.to_bits(), l1.items), (l2.total_value.to_bits(), l2.items));

    let mut tcfg = TrainConfig::default();
    assert!(
        !tcfg.decoupled_wd
            && !tcfg.cautious_wd
            && !tcfg.gauge_norm
            && !tcfg.bn_freeze_close_mosaic
            && tcfg.cls_lr_close_scale == 1.0
    );
    assert!(tcfg.validate().is_ok());
    tcfg.loss.mal_gamma = -0.1;
    assert!(tcfg.validate().is_err());
    tcfg.loss.mal_gamma = 1.5;
    tcfg.cls_lr_close_scale = 0.0;
    assert!(tcfg.validate().is_err());
}

#[test]
fn gpu_parity_p1_p2_p3() {
    let Some(dev) = gpu_dev() else { return };

    // P1: MAL + Scale-Adaptive NWD-IoU + Eps-Free TAL.
    let (box_raw, cls_raw, anchors, targets) = sample_batch(31);
    let cfg = p1_loss_cfg();
    let asg_cpu = assign_batch(&box_raw, &cls_raw, &anchors, &targets, &cfg).unwrap();
    let (b_gpu, c_gpu) = (on_dev(&box_raw, dev), on_dev(&cls_raw, dev));
    let asg_gpu = assign_batch_device(&b_gpu, &c_gpu, &anchors, &targets, &cfg).unwrap();
    assert_eq!((asg_cpu.num_fg(), &asg_cpu.anchor), (asg_gpu.num_fg(), &asg_gpu.anchor));
    assert_close_scale(&asg_gpu.score, &asg_cpu.score, 1e-5, 1e-4, "P1 target scores");

    let (b_c, c_c, b_g, c_g) = (
        box_raw.clone().requires_grad_(),
        cls_raw.clone().requires_grad_(),
        b_gpu.clone().requires_grad_(),
        c_gpu.clone().requires_grad_(),
    );
    let l_cpu = detection_loss_host(&b_c, &c_c, &anchors, &targets, &cfg).unwrap();
    let (l_gpu, dev_asg) = detection_loss_for_distill(&b_g, &c_g, &anchors, &targets, &cfg, true).unwrap();
    let (g_cpu, g_gpu) = (l_cpu.total.backward().unwrap(), l_gpu.total.backward().unwrap());
    for (g, c) in [
        (l_gpu.items.box_, l_cpu.items.box_),
        (l_gpu.items.cls, l_cpu.items.cls),
        (l_gpu.items.dfl, l_cpu.items.dfl),
    ] {
        assert!((g - c).abs() <= 1e-4 + 1e-4 * c.abs(), "P1 item: {g} vs {c}");
    }
    assert_close_scale(
        &f32s(g_gpu.get(&c_g).unwrap()),
        &f32s(g_cpu.get(&c_c).unwrap()),
        1e-5,
        2e-4,
        "P1 cls grad",
    );
    assert_close_scale(
        &f32s(g_gpu.get(&b_g).unwrap()),
        &f32s(g_cpu.get(&b_c).unwrap()),
        1e-5,
        2e-4,
        "P1 box grad",
    );

    // P2: Conflict-Free BCKD + GT-Verified DFL KD.
    let mut rng = Rng::seed(99);
    let t_box = box_raw.add(&Tensor::randn(box_raw.shape().clone(), 0.0, 0.4, &mut rng)).unwrap();
    let t_cls = cls_raw.add(&Tensor::randn(cls_raw.shape().clone(), 0.0, 0.8, &mut rng)).unwrap();
    let kd_cfg = DistillConfig { bckd_gamma: 1.5, gt_verify: true, ..DistillConfig::new("t") };
    let dt = DistillTargets::new(&TeacherView::new(&t_box, &t_cls, 16, kd_cfg.temperature).unwrap()).unwrap();
    let vw_cpu = gt_verify_weights_cpu(&box_raw, &t_box, &anchors, &asg_cpu, 16).unwrap();
    let (kb_c, kc_c, kb_g, kc_g) = (
        box_raw.clone().requires_grad_(),
        cls_raw.clone().requires_grad_(),
        b_gpu.clone().requires_grad_(),
        c_gpu.clone().requires_grad_(),
    );
    let kd_cpu = distill_loss_with_context(
        &kb_c,
        &kc_c,
        &dt,
        l_cpu.target_score_sum,
        &kd_cfg,
        Some(&asg_cpu),
        Some(&vw_cpu),
    )
    .unwrap();
    let Some(DistillAssignment::Device(gpu_asg)) = dev_asg.as_ref() else {
        panic!("expected device assignment")
    };
    let kd_gpu = distill_loss_fused_with_context(
        &kb_g,
        &kc_g,
        &on_dev(&t_box, dev),
        &on_dev(&t_cls, dev),
        l_gpu.target_score_sum,
        &kd_cfg,
        Some(gpu_asg),
    )
    .unwrap();
    let (kg_cpu, kg_gpu) = (kd_cpu.total.backward().unwrap(), kd_gpu.total.backward().unwrap());
    assert!(
        (kd_gpu.cls - kd_cpu.cls).abs() <= 1e-4 + 1e-4 * kd_cpu.cls.abs()
            && (kd_gpu.dfl - kd_cpu.dfl).abs() <= 1e-4 + 1e-4 * kd_cpu.dfl.abs()
    );
    assert_close_scale(
        &f32s(kg_gpu.get(&kc_g).unwrap()),
        &f32s(kg_cpu.get(&kc_c).unwrap()),
        1e-5,
        2e-4,
        "P2 cls grad",
    );
    assert_close_scale(
        &f32s(kg_gpu.get(&kb_g).unwrap()),
        &f32s(kg_cpu.get(&kb_c).unwrap()),
        1e-5,
        2e-4,
        "P2 box grad",
    );

    // P3: Decoupled & Cautious WD CPU vs GPU parity (Sgd + MuSgd).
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
        let p0 = Tensor::randn([16, 16, 3, 3], 0.0, 0.5, &mut r);
        let (g0, g1) = (
            Tensor::randn([16, 16, 3, 3], 0.0, 0.2, &mut r),
            Tensor::randn([16, 16, 3, 3], 0.0, 0.2, &mut r),
        );
        let (p_cpu, p_gpu) = (p0.clone(), on_dev(&p0, dev));
        let (mut oc, mut og) =
            (Sgd::new(vec![grp(&p_cpu, cautious)]).unwrap(), Sgd::new(vec![grp(&p_gpu, cautious)]).unwrap());
        for g in [&g0, &g1] {
            oc.step(&MapGrads(vec![(p_cpu.id(), g.clone())])).unwrap();
            og.step(&MapGrads(vec![(p_gpu.id(), on_dev(g, dev))])).unwrap();
        }
        assert_close_scale(&f32s(&p_gpu), &f32s(&p_cpu), 1e-6, 1e-5, &format!("P3 Sgd cautious={cautious}"));

        let (pm_cpu, pm_gpu) = (p0.clone(), on_dev(&p0, dev));
        let w = MuSgdWeights { muon: 0.5, sgd: 0.5 };
        let (mut mc, mut mg) = (
            MuSgd::with_weights(vec![grp(&pm_cpu, cautious)], w).unwrap(),
            MuSgd::with_weights(vec![grp(&pm_gpu, cautious)], w).unwrap(),
        );
        mc.step(&MapGrads(vec![(pm_cpu.id(), g0.clone())])).unwrap();
        mg.step(&MapGrads(vec![(pm_gpu.id(), on_dev(&g0, dev))])).unwrap();
        assert_close_scale(
            &f32s(&pm_gpu),
            &f32s(&pm_cpu),
            1e-4,
            1e-3,
            &format!("P3 MuSgd cautious={cautious}"),
        );
    }
}

#[test]
fn composite_fractional_mal_and_p3_validation_and_resume_regressions() {
    let anchors = make_anchors(32, 32, &[8, 16, 32], 0.5);
    let empty = [ImageTargets::default()];
    let cfg_frac = LossConfig { mal_gamma: 0.5, ..LossConfig::default() };
    let mut devices = vec![Device::Cpu];
    devices.extend(gpu_dev());
    for dev in devices {
        let bx = on_dev(&Tensor::zeros([1, 64, anchors.len()]), dev).requires_grad_();
        let cl = on_dev(&Tensor::full([1, 3, anchors.len()], -120.0), dev).requires_grad_();
        let out = detection_loss_host(&bx, &cl, &anchors, &empty, &cfg_frac).unwrap();
        assert!(
            out.total_value.is_finite()
                && f32s(out.total.backward().unwrap().get(&cl).unwrap()).iter().all(|v| v.is_finite()),
            "{dev}"
        );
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
    ] {
        assert!(Trainer::new(bad, make_data(&["circle", "square"]), TrainOptions::default()).is_err());
    }

    let src_weights = TestFile::new("wave7-xfer", "src.folo");
    save_v1_weights(&src_weights, "n", &["circle", "square"]);
    let run_dir = TestDir::new("wave7-resume");
    let w7_cfg = TrainConfig {
        epochs: 2,
        optimizer: OptimizerChoice::Musgd,
        lr0: 0.005,
        loss: p1_loss_cfg(),
        decoupled_wd: true,
        cautious_wd: true,
        wd_eff: Some(0.004),
        gauge_norm: true,
        ..cpu_base
    };
    let opts = TrainOptions { weights: Some(src_weights.path().to_path_buf()), ..TrainOptions::default() };
    let trainer = Trainer::new(w7_cfg, make_data(&["circle", "square", "triangle"]), opts).unwrap();
    let rc = trainer.run_config();
    assert_eq!(
        (rc["optimizer"]["weight_decay"].as_f64(), rc["resolved"]["weight_decay"].as_f64()),
        (Some(0.004), Some(0.004))
    );
    let cls_bias = f32s(
        &trainer.model().named_parameters().into_iter().find(|(n, _)| n == "head.cls.p3.out.bias").unwrap().1,
    );
    assert!((cls_bias[0] - (-4.595_12)).abs() < 1e-4, "fresh cls bias {}", cls_bias[0]);

    let ckpt = run_dir.join("last.folo");
    trainer.save_checkpoint(&ckpt).unwrap();
    let rrc = Trainer::resume(
        &ckpt,
        make_data(&["circle", "square", "triangle"]),
        TrainOptions::default(),
        ResumeOverrides::default(),
    )
    .unwrap()
    .run_config();
    assert_eq!(
        (
            rrc["resolved"]["weight_decay"].as_f64(),
            rrc["train"]["decoupled_wd"].as_bool(),
            rrc["train"]["cautious_wd"].as_bool()
        ),
        (Some(0.004), Some(true), Some(true))
    );
}

#[test]
fn gpu_distill_safety_and_topk65_fallback_regressions() {
    let (box_raw, cls_raw, anchors, targets) = sample_batch(99);
    let (a, cfg) = (anchors.len(), LossConfig::default());

    // 1a/1b. +Inf teacher box_raw -> NaN; gt_verify without ver_w rejected; explicit zeros -> dfl == 0.0.
    let empty_targets = [ImageTargets::default(), ImageTargets::default()];
    let mut tb_vec = f32s(&box_raw);
    tb_vec[0] = f32::INFINITY;
    let tb_bad = Tensor::from_vec(tb_vec, box_raw.shape()).unwrap();
    let dcfg = DistillConfig { bckd_gamma: 1.5, gt_verify: true, ..DistillConfig::new("t") };

    let (sup_c, asg_c) =
        detection_loss_for_distill(&box_raw, &cls_raw, &anchors, &empty_targets, &cfg, true).unwrap();
    let Some(DistillAssignment::Host(ha)) = asg_c else { panic!("expected host assignment") };
    let tgt_c =
        DistillTargets::new(&TeacherView::new(&tb_bad, &cls_raw, 16, dcfg.temperature).unwrap()).unwrap();
    let vw_c = gt_verify_weights_cpu(&box_raw, &tb_bad, &anchors, &ha, 16).unwrap();
    assert!(
        distill_loss_with_context(
            &box_raw,
            &cls_raw,
            &tgt_c,
            sup_c.target_score_sum,
            &dcfg,
            Some(&ha),
            Some(&vw_c)
        )
        .unwrap()
        .dfl
        .is_nan()
    );

    let tgt_ok =
        DistillTargets::new(&TeacherView::new(&box_raw, &cls_raw, 16, dcfg.temperature).unwrap()).unwrap();
    assert!(
        distill_loss_with_context(
            &box_raw,
            &cls_raw,
            &tgt_ok,
            sup_c.target_score_sum,
            &dcfg,
            Some(&ha),
            None
        )
        .is_err()
    );
    assert_eq!(
        distill_loss_with_context(
            &box_raw,
            &cls_raw,
            &tgt_ok,
            sup_c.target_score_sum,
            &dcfg,
            Some(&ha),
            Some(&Tensor::zeros([2, 1, 1, a]))
        )
        .unwrap()
        .dfl,
        0.0
    );

    // 1c. Epsilon-free TAL preserves u_max even when m * u_max flushes to 0.
    let (u_box, pred_b) = (Xyxy::new(10.0, 10.0, 20.0, 20.0), [Xyxy::new(14.5, 14.5, 15.5, 15.5)]);
    let asg_ef = assign(
        &[1e-32f32],
        1,
        &pred_b,
        &[[15.0, 15.0]],
        &[u_box],
        &[0],
        &TalConfig { eps_free: true, alpha: 1.0, beta: 6.0, ..TalConfig::default() },
    );
    let iou = folo_vision::boxes::box_iou(&pred_b[0], &u_box);
    let m_raw = 1e-32f32 * iou.powf(6.0);
    assert!(
        m_raw > 0.0
            && (m_raw * iou) == 0.0
            && asg_ef.fg_mask[0]
            && (asg_ef.target_scores[0] - iou).abs() <= 1e-5 * iou
    );

    // 1d. Recoverable non-finite student batch with gt_verify=true skips cleanly (CPU + GPU).
    let (teacher_file, bad_init) = (
        TestFile::new("wave7-topk65", "teacher.folo"),
        TestFile::new("wave7-nonfinite-gtverify", "init.folo"),
    );
    save_v1_weights(&teacher_file, "n", &["circle", "square"]);
    {
        let mut init_m = FoloModel::new(ModelConfig::new("n", 2).unwrap()).unwrap();
        init_m.set_classes(vec!["circle".into(), "square".into()]).unwrap();
        let _g = folo_core::no_grad();
        let w = &init_m.backbone.stem.conv.weight;
        w.copy_from(&Tensor::full(w.dims(), 1e38f32)).unwrap();
        init_m.save(&bad_init).unwrap();
    }
    let two_img_ds = |split| {
        Arc::new(folo_data::InMemoryDataset {
            samples: [255u8, 0]
                .map(|px| folo_data::Sample {
                    image: folo_data::Image::new(64, 64, [px; 3]),
                    boxes: vec![folo_data::BBox::new(0, 0.5, 0.5, 0.4, 0.4)],
                })
                .to_vec(),
            classes: vec!["circle".into(), "square".into()],
            split,
        })
    };
    let distill_teacher = DistillConfig {
        bckd_gamma: 1.5,
        gt_verify: true,
        ..DistillConfig::new(teacher_file.path().to_string_lossy())
    };
    let sgd_cfg = |dev_str: &str| TrainConfig {
        batch: 1,
        nbs: 1,
        optimizer: OptimizerChoice::Sgd,
        device: dev_str.into(),
        distill: Some(distill_teacher.clone()),
        ..cpu_tiny_train_cfg(1)
    };
    let run_nonfinite_recovery = |dev_str: &str| {
        let nf_data = TrainData {
            train: two_img_ds(Split::Train),
            val: two_img_ds(Split::Val),
            classes: vec!["circle".into(), "square".into()],
        };
        let opts = TrainOptions { weights: Some(bad_init.path().to_path_buf()), ..TrainOptions::default() };
        let sum = Trainer::new(sgd_cfg(dev_str), nf_data, opts).unwrap().run().unwrap();
        assert!(sum.epochs_completed == 1 && sum.epochs[0].train_loss.total.is_finite(), "dev={dev_str}");
    };
    run_nonfinite_recovery("cpu");

    // GPU regressions.
    let Some(dev) = gpu_dev() else { return };
    let (sb_g, sc_g, tb_g, tc_g, bx_g) = (
        on_dev(&box_raw, dev).requires_grad_(),
        on_dev(&cls_raw, dev).requires_grad_(),
        on_dev(&tb_bad, dev),
        on_dev(&cls_raw, dev),
        on_dev(&box_raw, dev),
    );
    let (sup_g, asg_g) =
        detection_loss_for_distill(&sb_g, &sc_g, &anchors, &empty_targets, &cfg, true).unwrap();
    let Some(DistillAssignment::Device(mut da)) = asg_g else { panic!("expected device assignment") };
    assert!(
        distill_loss_fused_with_context(&sb_g, &sc_g, &tb_g, &tc_g, sup_g.target_score_sum, &dcfg, Some(&da))
            .unwrap()
            .dfl
            .is_nan()
    );
    assert!(distill_loss_fused_with_context(&sb_g, &sc_g, &bx_g, &tc_g, 1.0, &dcfg, None).is_err());

    let small_a = make_anchors(32, 32, &[8, 16, 32], 0.5).len();
    let mut rng = Rng::seed(101);
    let (sb_s, sc_s) = (
        on_dev(&Tensor::randn([2, 64, small_a], 0.0, 1.0, &mut rng), dev),
        on_dev(&Tensor::randn([2, 4, small_a], 0.0, 1.0, &mut rng), dev),
    );
    assert!(distill_loss_fused_with_context(&sb_s, &sc_s, &sb_s, &sc_s, 1.0, &dcfg, Some(&da)).is_err());
    da.desc.g = usize::MAX;
    assert!(distill_loss_fused_with_context(&sb_g, &sc_g, &bx_g, &tc_g, 1.0, &dcfg, Some(&da)).is_err());

    // In-place mutation of Assignment.dense invalidates backward.
    let (sb_m, sc_m) = (on_dev(&box_raw, dev).requires_grad_(), on_dev(&cls_raw, dev).requires_grad_());
    let (sup_m, asg_m) = detection_loss_for_distill(&sb_m, &sc_m, &anchors, &targets, &cfg, true).unwrap();
    let Some(DistillAssignment::Device(da_m)) = asg_m else { panic!("expected device assignment") };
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

    // GPU Trainer with loss.tal.topk = 65 + gt_verify + bckd_gamma + bad-batch recovery.
    let mut syn = shapes_cfg(3, 1, 64, 17, &["circle", "square"]);
    (syn.max_objects, syn.empty_fraction) = (2, 0.5);
    let tcfg = TrainConfig {
        loss: LossConfig {
            mal_gamma: 1.5,
            tal: TalConfig { topk: 65, ..TalConfig::default() },
            ..LossConfig::default()
        },
        ..sgd_cfg("gpu:0")
    };
    let summary = Trainer::new(tcfg, synth_train_data(&syn), TrainOptions::default()).unwrap().run().unwrap();
    assert!(summary.epochs_completed == 1 && summary.epochs[0].train_loss.total.is_finite());
    run_nonfinite_recovery("gpu:0");
}
