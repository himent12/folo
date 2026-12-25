//! The NMS-free one-to-one head (docs/MODEL.md §6.6): one-to-one assignment, dual-assignment loss & gradients,
//! detached/attached branch, reserved tensor names, `.folo` round trips, `o2m` compatibility, and top-k post-process.

use folo_core::testing::{GradCheck, grad_check_with};
use folo_nn::io::{FloatDType, ModelFile};
use folo_test_support::TestFile;
use folo_vision::Xyxy;
use folo_vision::assign::{Assignment, TalConfig, assign};
use folo_vision::boxes::ciou_eps;
use folo_vision::decode::make_anchors;
use folo_vision::loss::{
    ImageTargets, LossConfig, assign_batch, detection_loss, dual_loss, loss_with_assignment, o2m_weight,
};
use folo_vision::model::HeadOutput;
use folo_vision::nms::{non_max_suppression, topk_detections};
use folo_vision::{PredictConfig, Predictor};

use crate::*;

fn positives(a: &Assignment) -> Vec<usize> {
    a.fg_mask.iter().enumerate().filter(|(_, f)| **f).map(|(i, _)| i).collect()
}
fn perturb(m: &FoloModel, seed: u64) {
    let (mut rng, _g) = (CoreRng::seed(seed), no_grad());
    for t in m.named_tensors() {
        if !t.name.ends_with("running_var") {
            let noise = unif(&mut rng, t.tensor.shape().clone(), 0.05);
            t.tensor.copy_from(&t.tensor.add(&noise).unwrap()).unwrap();
        }
    }
}
fn grad_nonzero(g: &folo_core::Grads, t: &Tensor) -> bool {
    g.get(t).is_some_and(|v| f32s(v).iter().any(|&x| x != 0.0))
}

#[test]
fn o2o_assignment_schedule_and_dual_loss_grad_check() {
    let (gt, anchors) = (Xyxy::new(0., 0., 40., 40.), [[10., 10.], [30., 10.], [10., 30.], [30., 30.]]);
    let shift = |d: f32| Xyxy::new(d, d, 40. + d, 40. + d);
    let preds = [shift(6.), gt, shift(3.), shift(10.)];
    let us: Vec<f32> = preds.iter().map(|p| ciou_eps(&gt, p).max(0.0)).collect();
    let run = |cfg: TalConfig| assign(&[0.5; 4], 1, &preds, &anchors, &[gt], &[0], &cfg);
    assert_eq!(positives(&run(TalConfig::default())), vec![0, 1, 2, 3]);
    let o2o = run(TalConfig::o2o());
    assert_eq!((positives(&o2o), o2o.num_fg, o2o.target_gt[1], o2o.target_bboxes[1]), (vec![1], 1, 0, gt));
    assert!((o2o.target_scores[1] - us[1]).abs() < 1e-6);
    assert_eq!(positives(&run(TalConfig { topk2: Some(2), ..TalConfig::o2o() })), vec![1, 2]);
    assert_eq!(
        positives(&assign(
            &[0.7; 3],
            1,
            &[gt; 3],
            &[[30., 30.], [10., 10.], [20., 20.]],
            &[gt],
            &[0],
            &TalConfig::o2o()
        )),
        vec![0]
    );

    // Conflict resolution before second filter
    let (g0, g1) = (Xyxy::new(0., 0., 40., 40.), Xyxy::new(20., 0., 60., 40.));
    let a = assign(
        &[1., 1., 1e-12, 1., 0.5, 1.],
        2,
        &[g1, g0, Xyxy::new(24., 4., 56., 36.)],
        &[[30., 20.], [10., 20.], [50., 20.]],
        &[g0, g1],
        &[0, 1],
        &TalConfig::o2o(),
    );
    assert_eq!((positives(&a), a.target_gt[0], a.target_gt[1]), (vec![0, 1], 1, 0));

    for (ep, total, want) in
        [(0, 30, 0.8), (15, 30, (1. - 15. / 29.) * 0.7 + 0.1), (29, 30, 0.1), (40, 30, 0.1), (0, 1, 0.8)]
    {
        assert!((o2m_weight(ep, total) as f64 - want).abs() < 1e-6);
    }

    // Dual loss value, items, analytic grads, and finite-difference grad check
    let anchors = make_anchors(32, 32, &[8, 16], 0.5);
    let (a_len, mut rng) = (anchors.len(), CoreRng::seed(11));
    let mut pair = || {
        (
            Tensor::rand_uniform([2, 64, a_len], 0., 4., &mut rng),
            Tensor::rand_uniform([2, 3, a_len], -3., 2., &mut rng),
        )
    };
    let ((bm, cm), (bo, co)) = (pair(), pair());
    let targets = [
        ImageTargets {
            boxes: vec![Xyxy::new(3., 4., 22., 27.), Xyxy::new(14., 10., 30., 18.)],
            labels: vec![0, 2],
            weights: None,
        },
        ImageTargets { boxes: vec![Xyxy::new(6., 2., 26., 20.)], labels: vec![1], weights: None },
    ];
    let (cfg_m, cfg_o) = (LossConfig::default(), LossConfig::o2o());
    let (am, ao) = (
        assign_batch(&bm, &cm, &anchors, &targets, &cfg_m).unwrap(),
        assign_batch(&bo, &co, &anchors, &targets, &cfg_o).unwrap(),
    );
    assert!(ao.num_fg() >= 2 && ao.num_fg() <= 3 && am.num_fg() > ao.num_fg());
    let (w, leaves): (f32, Vec<_>) =
        (0.65, [&bm, &cm, &bo, &co].iter().map(|t| (*t).clone().requires_grad_()).collect());
    let (lm, lo) = (
        detection_loss(&leaves[0], &leaves[1], &anchors, &targets, &cfg_m).unwrap(),
        detection_loss(&leaves[2], &leaves[3], &anchors, &targets, &cfg_o).unwrap(),
    );
    let d = dual_loss(&lm, &lo, w).unwrap();
    for (got, m, o) in [
        (d.total_value, lm.total_value, lo.total_value),
        (d.items.box_, lm.items.box_, lo.items.box_),
        (d.items.cls, lm.items.cls, lo.items.cls),
        (d.items.dfl, lm.items.dfl, lo.items.dfl),
    ] {
        assert!((got - (w * m + (1. - w) * o)).abs() <= 1e-5 * (1. + got.abs()));
    }
    let (g, gm, go) =
        (d.total.backward().unwrap(), lm.total.backward().unwrap(), lo.total.backward().unwrap());
    for (i, (single, scale)) in [(&gm, w), (&gm, w), (&go, 1. - w), (&go, 1. - w)].into_iter().enumerate() {
        let sv: Vec<_> = f32s(single.get(&leaves[i]).unwrap()).into_iter().map(|y| scale * y).collect();
        close_slice(&f32s(g.get(&leaves[i]).unwrap()), &sv, 1e-6, 1e-5, &format!("dual grad {i}"));
    }
    grad_check_with(
        |v| {
            Ok(dual_loss(
                &loss_with_assignment(&v[0], &v[1], &anchors, &am, &cfg_m)?,
                &loss_with_assignment(&v[2], &v[3], &anchors, &ao, &cfg_o)?,
                w,
            )?
            .total)
        },
        &[bm, cm, bo, co],
        &GradCheck { eps: 2e-3, atol: 5e-3, rtol: 1e-2, max_checks: 0, ..Default::default() },
    )
    .unwrap();
}

#[test]
fn o2o_grad_routing_names_io_transfer_and_topk_postproc() {
    // Detached & attached gradient routing
    for detach in [true, false] {
        let mut m = FoloModel::new(v1_head_cfg("n", 2, "o2o")).unwrap();
        m.head.o2o_detach = detach;
        m.train();
        let out = m.forward(&rand_img_tensor(2, 64, 64, 4)).unwrap();
        let (bo, co) = out.o2o.clone().unwrap();
        let targets = [
            ImageTargets { boxes: vec![Xyxy::new(8., 8., 40., 44.)], labels: vec![1], weights: None },
            ImageTargets { boxes: vec![Xyxy::new(20., 4., 60., 30.)], labels: vec![0], weights: None },
        ];
        let named = |n: &str| m.named_tensors().into_iter().find(|t| t.name == n).unwrap().tensor;
        let g = detection_loss(&bo, &co, &out.anchors, &targets, &LossConfig::o2o())
            .unwrap()
            .total
            .backward()
            .unwrap();
        assert!(
            grad_nonzero(&g, &named("head.o2o.box.p3.conv0.conv.weight"))
                && !grad_nonzero(&g, &named("head.box.p3.conv0.conv.weight"))
        );
        assert_eq!(grad_nonzero(&g, &named("backbone.stem.conv.weight")), !detach);
    }

    // Reserved tensor names + branch selection
    let (mut m2m, mut m2o) = (
        FoloModel::new(v1_head_cfg("n", 3, "o2m")).unwrap(),
        FoloModel::new(v1_head_cfg("n", 3, "o2o")).unwrap(),
    );
    let (a, b) = (m2m.named_tensors(), m2o.named_tensors());
    assert!(
        b.len() == a.len() + a.iter().filter(|t| t.name.starts_with("head.")).count()
            && b.last().unwrap().name == "head.o2o.cls.p5.out.bias"
            && m2o.has_o2o()
            && !m2m.has_o2o()
    );
    perturb(&m2o, 9);
    for (x, y) in a.iter().zip(&b) {
        folo_nn::init::copy_(&x.tensor, &y.tensor).unwrap();
    }
    m2m.eval();
    m2o.eval();
    let (_g, x) = (no_grad(), rand_img_tensor(1, 64, 96, 2));
    let (o, r) = (m2o.forward(&x).unwrap(), m2m.forward(&x).unwrap());
    assert!(o.mode == HeadMode::O2o && !same_values(&o.cls_raw, &r.cls_raw));
    m2o.set_head_mode(HeadMode::O2m).unwrap();
    assert!(
        same_values(&m2o.forward(&x).unwrap().cls_raw, &r.cls_raw)
            && same_values(&m2o.forward_head(&x, HeadMode::O2o).unwrap().cls_raw, &o.cls_raw)
            && m2m.set_head_mode(HeadMode::O2o).is_err()
    );

    // .folo round trip (raw + fused export) + o2m -> o2o transfer + o2m compatibility
    m2o.set_head_mode(HeadMode::O2o).unwrap();
    let (path, fused_p, o2m_p) = (
        TestFile::new("o2o", "rt.folo"),
        TestFile::new("o2o", "rt-f.folo"),
        TestFile::new("o2o", "o2m.folo"),
    );
    m2o.save(&path).unwrap();
    let reopened = FoloModel::open(&path).unwrap();
    assert!(
        reopened.has_o2o()
            && reopened.head_mode() == HeadMode::O2o
            && module_bits(&m2o) == module_bits(&reopened)
    );
    m2o.export(&fused_p, FloatDType::F32).unwrap();
    let f = FoloModel::open(&fused_p).unwrap();
    assert!(f.is_fused() && f.has_o2o());
    assert_rel_close(&f32s(&f.forward(&x).unwrap().cls_raw), &f32s(&o.cls_raw), 1e-4, "fused o2o cls");

    m2m.save(&o2m_p).unwrap();
    let dst = FoloModel::new(v1_head_cfg("n", 3, "o2o")).unwrap();
    assert!(dst.transfer_from(&ModelFile::open(&o2m_p).unwrap()).unwrap().missing.is_empty());
    let dmap: std::collections::HashMap<_, _> = dst.state().into_iter().collect();
    for (name, t) in m2m.state() {
        assert!(same_values(&dmap[&name], &t));
        if let Some(rest) = name.strip_prefix("head.") {
            assert!(same_values(&dmap[&format!("head.o2o.{rest}")], &t));
        }
    }
    let o2m_r = FoloModel::open(&o2m_p).unwrap();
    let nms0 = NmsConfig { conf: 0.01, ..Default::default() };
    let want_o2m: Vec<_> = o2m_r
        .forward(&x)
        .unwrap()
        .decode_images()
        .unwrap()
        .iter()
        .map(|(bx, sc)| non_max_suppression(bx, sc, 3, &nms0))
        .collect();
    assert!(
        o2m_r.predict_detections(&x, &nms0).unwrap() == want_o2m
            && Predictor::new(o2m_r, PredictConfig { head: Some(HeadMode::O2o), ..Default::default() })
                .is_err()
    );

    // Hand-checked topk_detections + full decode parity + Predictor head switching
    let same = Xyxy::new(0., 0., 10., 10.);
    let boxes = [same, same, Xyxy::new(20., 20., 30., 30.), Xyxy::new(40., 0., 50., 10.)];
    let scores = [0.9, 0.8, 0.3, 0.95, 0.5, 0.1, 0.05, 0.02];
    let sel = |max_det, conf, multi_label| -> Vec<_> {
        topk_detections(&boxes, &scores, 2, &NmsConfig { max_det, conf, multi_label, ..Default::default() })
            .iter()
            .map(|d| (d.class, d.score, d.bbox.x1))
            .collect()
    };
    assert_eq!(
        (sel(3, 0.1, true), sel(3, 0.1, false)),
        (vec![(1, 0.95, 0.), (0, 0.9, 0.), (1, 0.8, 0.)], vec![(1, 0.95, 0.), (0, 0.9, 0.), (0, 0.5, 20.)])
    );
    for (b, mean, cfg) in [
        (2usize, -2.5f32, NmsConfig { conf: 0.25, max_det: 7, ..Default::default() }),
        (1, -1.0, NmsConfig { max_det: 9, ..NmsConfig::val() }),
    ] {
        let anchors = v1_model("n", 5).anchors(96, 96);
        let mut rng = CoreRng::seed(b as u64 + mean.to_bits() as u64);
        let out = HeadOutput {
            box_raw: Tensor::randn([b, 64, anchors.len()], 0., 2., &mut rng),
            cls_raw: Tensor::randn([b, 5, anchors.len()], mean, 2., &mut rng),
            mode: HeadMode::O2o,
            o2o: None,
            anchors,
            reg_max: 16,
            num_classes: 5,
        };
        let want: Vec<_> =
            out.decode_images().unwrap().iter().map(|(bx, sc)| topk_detections(bx, sc, 5, &cfg)).collect();
        assert_eq!(out.detections(&cfg).unwrap(), want);
    }
    let img =
        folo_data::Image::from_raw(80, 64, (0..80 * 64 * 3).map(|i| (i * 7 % 251) as u8).collect()).unwrap();
    let p_cfg = pcfg(64, 1e-6, 50);
    let mut pred = Predictor::new(reopened, p_cfg.clone()).unwrap();
    let e2e = pred.predict(&img).unwrap();
    pred.set_config(PredictConfig { head: Some(HeadMode::O2m), ..p_cfg }).unwrap();
    let nms_out = pred.predict(&img).unwrap();
    assert!(
        pred.model().head_mode() == HeadMode::O2m
            && e2e.detections.len() == 50
            && e2e.detections != nms_out.detections
    );
}
