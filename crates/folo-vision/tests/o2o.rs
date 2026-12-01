//! The NMS-free one-to-one head (docs/MODEL.md §6.6): one-to-one assignment, dual-assignment loss & gradients,
//! detached/attached branch, reserved tensor names, `.folo` round trips, `o2m` compatibility, and top-k post-process.

mod common;

use common::{assert_rel_close, f32s, module_bits, pcfg, rand_img_tensor};
use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{Tensor, no_grad};
use folo_nn::Module;
use folo_nn::io::{FloatDType, ModelFile};
use folo_test_support::TestFile;
use folo_vision::Xyxy;
use folo_vision::assign::{Assignment, TalConfig, assign};
use folo_vision::boxes::ciou_eps;
use folo_vision::decode::make_anchors;
use folo_vision::loss::{
    ImageTargets, LossConfig, assign_batch, detection_loss, dual_loss, loss_with_assignment, o2m_weight,
};
use folo_vision::model::{FoloModel, HeadMode, HeadOutput, ModelConfig};
use folo_vision::nms::{NmsConfig, non_max_suppression, topk_detections};
use folo_vision::{PredictConfig, Predictor};

fn config(scale: &str, nc: usize, head: &str) -> ModelConfig {
    let mut c = ModelConfig::new(scale, nc).unwrap();
    c.head = head.into();
    c
}

fn positives(a: &Assignment) -> Vec<usize> {
    a.fg_mask.iter().enumerate().filter(|(_, f)| **f).map(|(i, _)| i).collect()
}

fn perturb(m: &FoloModel, seed: u64) {
    let (mut rng, _g) = (Rng::seed(seed), no_grad());
    for t in m.named_tensors() {
        if !t.name.ends_with("running_var") {
            let noise = Tensor::rand_uniform(t.tensor.shape().clone(), -0.05, 0.05, &mut rng);
            t.tensor.copy_from(&t.tensor.add(&noise).unwrap()).unwrap();
        }
    }
}

fn same_values(a: &Tensor, b: &Tensor) -> bool {
    a.dims() == b.dims() && f32s(a) == f32s(b)
}
fn grad_nonzero(g: &folo_core::Grads, t: &Tensor) -> bool {
    g.get(t).is_some_and(|v| f32s(v).iter().any(|&x| x != 0.0))
}

fn check_o2o_grad_routing(detach: bool) {
    let mut m = FoloModel::new(config("n", 2, "o2o")).unwrap();
    m.head.o2o_detach = detach;
    m.train();
    let out = m.forward(&rand_img_tensor(2, 64, 64, 4)).unwrap();
    assert_eq!(out.mode, HeadMode::O2m);
    let (bo, co) = out.o2o.clone().unwrap();
    assert_eq!((bo.dims(), co.dims()), (out.box_raw.dims(), out.cls_raw.dims()));
    let targets = [
        ImageTargets { boxes: vec![Xyxy::new(8.0, 8.0, 40.0, 44.0)], labels: vec![1] },
        ImageTargets { boxes: vec![Xyxy::new(20.0, 4.0, 60.0, 30.0)], labels: vec![0] },
    ];
    let named = |n: &str| m.named_tensors().into_iter().find(|t| t.name == n).unwrap().tensor;
    let g = detection_loss(&bo, &co, &out.anchors, &targets, &LossConfig::o2o())
        .unwrap()
        .total
        .backward()
        .unwrap();
    assert!(
        grad_nonzero(&g, &named("head.o2o.box.p3.conv0.conv.weight"))
            && grad_nonzero(&g, &named("head.o2o.cls.p5.out.bias"))
    );
    assert!(!grad_nonzero(&g, &named("head.box.p3.conv0.conv.weight")));
    for n in ["backbone.stem.conv.weight", "neck.out3.cv1.conv.weight"] {
        assert_eq!(grad_nonzero(&g, &named(n)), !detach, "{n} detach={detach}");
    }
    if detach {
        let gm = detection_loss(&out.box_raw, &out.cls_raw, &out.anchors, &targets, &LossConfig::default())
            .unwrap()
            .total
            .backward()
            .unwrap();
        assert!(
            grad_nonzero(&gm, &named("backbone.stem.conv.weight"))
                && !grad_nonzero(&gm, &named("head.o2o.box.p3.conv0.conv.weight"))
        );
    }
}

#[test]
fn one_positive_per_gt_its_best_metric() {
    let gt = Xyxy::new(0.0, 0.0, 40.0, 40.0);
    let anchors = [[10.0, 10.0], [30.0, 10.0], [10.0, 30.0], [30.0, 30.0]];
    let shift = |d: f32| Xyxy::new(d, d, 40.0 + d, 40.0 + d);
    let preds = [shift(6.0), gt, shift(3.0), shift(10.0)];
    let us: Vec<f32> = preds.iter().map(|p| ciou_eps(&gt, p).max(0.0)).collect();
    assert!(us[1] > us[2] && us[2] > us[0] && us[0] > us[3]);

    let run = |cfg: TalConfig| assign(&[0.5; 4], 1, &preds, &anchors, &[gt], &[0], &cfg);
    assert_eq!(positives(&run(TalConfig::default())), vec![0, 1, 2, 3]);
    let o2o = run(TalConfig::o2o());
    assert_eq!(
        (positives(&o2o), o2o.num_fg, o2o.target_gt[1], o2o.target_labels[1], o2o.target_bboxes[1]),
        (vec![1], 1, 0, 0, gt)
    );
    let m = 0.5f32.sqrt() * us[1].powi(6);
    let t = m * us[1] / (m + 1e-9);
    assert!((o2o.target_scores[1] - t).abs() < 1e-6 && (t - us[1]).abs() < 1e-6);

    let two = run(TalConfig { topk2: Some(2), ..TalConfig::o2o() });
    assert!(
        positives(&two) == vec![1, 2]
            && (two.target_scores[1] - us[1]).abs() < 1e-5
            && two.target_scores[2] < two.target_scores[1]
    );
    assert_eq!(
        run(TalConfig { topk2: Some(7), ..TalConfig::o2o() }),
        run(TalConfig { topk2: None, ..TalConfig::o2o() })
    );
}

#[test]
fn second_filter_runs_after_conflicts() {
    let (g0, g1) = (Xyxy::new(0.0, 0.0, 40.0, 40.0), Xyxy::new(20.0, 0.0, 60.0, 40.0));
    let anchors = [[30.0, 20.0], [10.0, 20.0], [50.0, 20.0]];
    let preds = [g1, g0, Xyxy::new(24.0, 4.0, 56.0, 36.0)];
    let scores = [1.0, 1.0, 1e-12, 1.0, 0.5, 1.0];
    let (u0x, u0y, u1x) = (ciou_eps(&g0, &preds[0]), ciou_eps(&g0, &preds[1]), ciou_eps(&g1, &preds[0]));
    assert!(u0x.powi(6) > 1e-6 * u0y.powi(6) && u1x > u0x);

    let a = assign(&scores, 2, &preds, &anchors, &[g0, g1], &[0, 1], &TalConfig::o2o());
    assert_eq!(
        (positives(&a), a.target_gt[0], a.target_labels[0], a.target_gt[1], a.target_labels[1]),
        (vec![0, 1], 1, 1, 0, 0)
    );
    assert_eq!(
        positives(&assign(&scores, 2, &preds, &anchors, &[g0, g1], &[0, 1], &TalConfig::default())),
        vec![0, 1, 2]
    );
}

#[test]
fn metric_ties_go_to_the_smaller_anchor() {
    let gt = Xyxy::new(0.0, 0.0, 40.0, 40.0);
    let a = assign(
        &[0.7; 3],
        1,
        &[gt; 3],
        &[[30.0, 30.0], [10.0, 10.0], [20.0, 20.0]],
        &[gt],
        &[0],
        &TalConfig::o2o(),
    );
    assert_eq!(positives(&a), vec![0]);
}

#[test]
fn o2m_weight_follows_the_schedule() {
    for (ep, total, want) in [
        (0, 30, 0.8),
        (15, 30, (1.0 - 15.0 / 29.0) * 0.7 + 0.1),
        (29, 30, 0.1),
        (40, 30, 0.1),
        (0, 1, 0.8),
        (1, 2, 0.1),
    ] {
        assert!((o2m_weight(ep, total) as f64 - want).abs() < 1e-6);
    }
}

#[test]
fn dual_loss_value_items_and_gradients() {
    let anchors = make_anchors(32, 32, &[8, 16], 0.5);
    let (a, mut rng) = (anchors.len(), Rng::seed(11));
    let mut pair = || {
        (
            Tensor::rand_uniform([2, 64, a], 0.0, 4.0, &mut rng),
            Tensor::rand_uniform([2, 3, a], -3.0, 2.0, &mut rng),
        )
    };
    let ((bm, cm), (bo, co)) = (pair(), pair());
    let targets = [
        ImageTargets {
            boxes: vec![Xyxy::new(3.0, 4.0, 22.0, 27.0), Xyxy::new(14.0, 10.0, 30.0, 18.0)],
            labels: vec![0, 2],
        },
        ImageTargets { boxes: vec![Xyxy::new(6.0, 2.0, 26.0, 20.0)], labels: vec![1] },
    ];
    let (cfg_m, cfg_o) = (LossConfig::default(), LossConfig::o2o());
    let (am, ao) = (
        assign_batch(&bm, &cm, &anchors, &targets, &cfg_m).unwrap(),
        assign_batch(&bo, &co, &anchors, &targets, &cfg_o).unwrap(),
    );
    assert!(ao.num_fg() <= 3 && ao.num_fg() >= 2 && am.num_fg() > ao.num_fg());
    let w = 0.65f32;

    let leaves: Vec<Tensor> = [&bm, &cm, &bo, &co].iter().map(|t| (*t).clone().requires_grad_()).collect();
    let (lm, lo) = (
        detection_loss(&leaves[0], &leaves[1], &anchors, &targets, &cfg_m).unwrap(),
        detection_loss(&leaves[2], &leaves[3], &anchors, &targets, &cfg_o).unwrap(),
    );
    let d = dual_loss(&lm, &lo, w).unwrap();
    let close = |x: f32, y: f32| (x - y).abs() <= 1e-5 * (1.0 + x.abs().max(y.abs()));
    for (got, m, o) in [
        (d.total.item::<f32>().unwrap(), lm.total_value, lo.total_value),
        (d.total_value, lm.total_value, lo.total_value),
        (d.items.box_, lm.items.box_, lo.items.box_),
        (d.items.cls, lm.items.cls, lo.items.cls),
        (d.items.dfl, lm.items.dfl, lo.items.dfl),
    ] {
        assert!(close(got, w * m + (1.0 - w) * o));
    }
    assert_eq!(d.num_fg, lm.num_fg);

    let (g, gm, go) =
        (d.total.backward().unwrap(), lm.total.backward().unwrap(), lo.total.backward().unwrap());
    for (i, (single, scale)) in [(&gm, w), (&gm, w), (&go, 1.0 - w), (&go, 1.0 - w)].into_iter().enumerate() {
        for (x, y) in f32s(g.get(&leaves[i]).unwrap()).iter().zip(f32s(single.get(&leaves[i]).unwrap())) {
            assert!((x - scale * y).abs() <= 1e-6 + 1e-5 * y.abs());
        }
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
fn o2o_branch_is_detached_from_backbone_and_neck() {
    check_o2o_grad_routing(true);
}

#[test]
fn attached_o2o_branch_trains_the_backbone() {
    check_o2o_grad_routing(false);
}

#[test]
fn tensor_names_follow_the_reservation() {
    let (m2m, m2o) =
        (FoloModel::new(config("n", 80, "o2m")).unwrap(), FoloModel::new(config("n", 80, "o2o")).unwrap());
    let (a, b) = (m2m.named_tensors(), m2o.named_tensors());
    let head: Vec<_> = a.iter().filter(|t| t.name.starts_with("head.")).collect();
    assert_eq!(b.len(), a.len() + head.len());
    assert!(a.iter().zip(&b).all(|(x, y)| x.name == y.name && same_values(&x.tensor, &y.tensor)));
    assert!(
        head.iter()
            .zip(&b[a.len()..])
            .all(|(x, y)| y.name == format!("head.o2o.{}", &x.name["head.".len()..])
                && x.tensor.dims() == y.tensor.dims())
    );
    assert_eq!(
        (b.first().unwrap().name.as_str(), b.last().unwrap().name.as_str()),
        ("backbone.stem.conv.weight", "head.o2o.cls.p5.out.bias")
    );
    assert!(folo_nn::io::is_class_output("head.o2o.cls.p3.out.weight"));
    let named = |n: &str| f32s(&b.iter().find(|t| t.name == n).unwrap().tensor);
    for l in ["p3", "p4", "p5"] {
        assert_eq!(named(&format!("head.o2o.cls.{l}.out.bias")), named(&format!("head.cls.{l}.out.bias")));
        assert_eq!(named(&format!("head.o2o.box.{l}.out.bias")), named(&format!("head.box.{l}.out.bias")));
    }
    assert!(
        m2o.has_o2o()
            && !m2m.has_o2o()
            && m2o.head_mode() == HeadMode::O2o
            && m2m.head_mode() == HeadMode::O2m
    );
}

#[test]
fn eval_forward_runs_the_selected_branch() {
    let (mut m2m, mut m2o) =
        (FoloModel::new(config("n", 3, "o2m")).unwrap(), FoloModel::new(config("n", 3, "o2o")).unwrap());
    perturb(&m2o, 9);
    for (x, y) in m2m.named_tensors().iter().zip(m2o.named_tensors()) {
        folo_nn::init::copy_(&x.tensor, &y.tensor).unwrap();
    }
    m2m.eval();
    m2o.eval();
    let (_g, x) = (no_grad(), rand_img_tensor(1, 64, 96, 2));
    let (o, r) = (m2o.forward(&x).unwrap(), m2m.forward(&x).unwrap());
    assert!(o.mode == HeadMode::O2o && o.o2o.is_none() && !same_values(&o.cls_raw, &r.cls_raw));
    m2o.set_head_mode(HeadMode::O2m).unwrap();
    let p = m2o.forward(&x).unwrap();
    assert!(
        p.mode == HeadMode::O2m && same_values(&p.box_raw, &r.box_raw) && same_values(&p.cls_raw, &r.cls_raw)
    );
    let q = m2o.forward_head(&x, HeadMode::O2o).unwrap();
    assert!(
        same_values(&q.cls_raw, &o.cls_raw) && q.mode == HeadMode::O2o && m2o.head_mode() == HeadMode::O2m
    );
    assert!(m2m.set_head_mode(HeadMode::O2o).is_err() && m2m.forward_head(&x, HeadMode::O2o).is_err());
}

#[test]
fn folo_round_trip() {
    let mut m = FoloModel::new(config("n", 2, "o2o")).unwrap();
    m.set_classes(vec!["a".into(), "b".into()]).unwrap();
    perturb(&m, 5);
    let path = TestFile::new("o2o", "round-trip.folo");
    m.save(&path).unwrap();
    assert_eq!(ModelFile::open(&path).unwrap().metadata().config.head, "o2o");
    let r = FoloModel::open(&path).unwrap();
    assert!(
        r.has_o2o()
            && r.head_mode() == HeadMode::O2o
            && !r.is_training()
            && module_bits(&m) == module_bits(&r)
    );
    m.eval();
    let (_g, x) = (no_grad(), rand_img_tensor(1, 64, 64, 6));
    let (want, got) = (m.forward(&x).unwrap(), r.forward(&x).unwrap());
    assert!(same_values(&want.cls_raw, &got.cls_raw) && same_values(&want.box_raw, &got.box_raw));

    let fused = TestFile::new("o2o", "round-trip-fused.folo");
    m.export(&fused, FloatDType::F32).unwrap();
    let f = FoloModel::open(&fused).unwrap();
    assert!(f.is_fused() && f.has_o2o() && f.head_mode() == HeadMode::O2o);
    let got = f.forward(&x).unwrap();
    assert_rel_close(&f32s(&got.box_raw), &f32s(&want.box_raw), 1e-4, "fused o2o box_raw");
    assert_rel_close(&f32s(&got.cls_raw), &f32s(&want.cls_raw), 1e-4, "fused o2o cls_raw");
}

#[test]
fn o2m_files_load_and_run_as_before() {
    let m = FoloModel::new(ModelConfig::new("n", 2).unwrap()).unwrap();
    assert_eq!(m.config().head, "o2m");
    perturb(&m, 7);
    let path = TestFile::new("o2o", "o2m.folo");
    m.save(&path).unwrap();
    assert!(
        ModelFile::open(&path).unwrap().metadata().config.head == "o2m"
            && !ModelFile::open(&path).unwrap().metadata().config.has_o2o()
    );
    let mut r = FoloModel::open(&path).unwrap();
    assert!(
        !r.has_o2o()
            && r.head_mode() == HeadMode::O2m
            && r.named_tensors().len() == m.named_tensors().len()
            && r.named_tensors().iter().all(|t| !t.name.starts_with("head.o2o."))
    );
    m.eval();
    let (_g, x) = (no_grad(), rand_img_tensor(2, 64, 64, 8));
    let out = r.forward(&x).unwrap();
    assert!(out.mode == HeadMode::O2m && out.o2o.is_none());
    let nms = NmsConfig { conf: 0.01, ..NmsConfig::default() };
    let want: Vec<_> =
        out.decode_images().unwrap().iter().map(|(b, s)| non_max_suppression(b, s, 2, &nms)).collect();
    assert_eq!(r.predict_detections(&x, &nms).unwrap(), want);
    assert!(
        r.set_head_mode(HeadMode::O2o).is_err()
            && Predictor::new(r, PredictConfig { head: Some(HeadMode::O2o), ..Default::default() }).is_err()
            && FoloModel::new(config("n", 2, "dual")).is_err()
    );
}

#[test]
fn transfer_from_o2m_weights_copies_the_head_into_o2o() {
    let src = FoloModel::new(ModelConfig::new("n", 2).unwrap()).unwrap();
    perturb(&src, 12);
    let path = TestFile::new("o2o", "transfer.folo");
    src.save(&path).unwrap();
    let dst = FoloModel::new(config("n", 2, "o2o")).unwrap();
    assert!(dst.transfer_from(&ModelFile::open(&path).unwrap()).unwrap().missing.is_empty());
    let all: std::collections::HashMap<_, _> = dst.state().into_iter().collect();
    for (name, t) in src.state() {
        assert!(same_values(&all[&name], &t), "{name}");
        if let Some(rest) = name.strip_prefix("head.") {
            assert!(same_values(&all[&format!("head.o2o.{rest}")], &t), "head.o2o.{rest}");
        }
    }
}

#[test]
fn topk_selection_by_hand() {
    let same = Xyxy::new(0.0, 0.0, 10.0, 10.0);
    let boxes = [same, same, Xyxy::new(20.0, 20.0, 30.0, 30.0), Xyxy::new(40.0, 0.0, 50.0, 10.0)];
    let scores = [0.9, 0.8, 0.3, 0.95, 0.5, 0.1, 0.05, 0.02];
    let sel = |max_det, conf, multi_label| -> Vec<_> {
        topk_detections(&boxes, &scores, 2, &NmsConfig { max_det, conf, multi_label, ..Default::default() })
            .iter()
            .map(|d| (d.class, d.score, d.bbox.x1))
            .collect()
    };
    assert_eq!(sel(2, 0.1, true), vec![(1, 0.95, 0.0), (0, 0.9, 0.0)]);
    assert_eq!(sel(2, 0.1, false), vec![(1, 0.95, 0.0), (0, 0.9, 0.0)]);
    assert_eq!(sel(3, 0.1, true), vec![(1, 0.95, 0.0), (0, 0.9, 0.0), (1, 0.8, 0.0)]);
    assert_eq!(sel(3, 0.1, false), vec![(1, 0.95, 0.0), (0, 0.9, 0.0), (0, 0.5, 20.0)]);
    assert_eq!((sel(3, 0.85, true), sel(300, 0.0, true).len()), (vec![(1, 0.95, 0.0), (0, 0.9, 0.0)], 4));
    assert_eq!(
        topk_detections(&boxes[2..], &[0.6, 0.6], 1, &NmsConfig { max_det: 1, ..Default::default() })[0].bbox,
        boxes[2]
    );
    assert_eq!(
        topk_detections(
            &boxes,
            &scores,
            2,
            &NmsConfig {
                max_det: 2,
                conf: 0.1,
                multi_label: true,
                classes: Some(vec![0]),
                ..Default::default()
            }
        )
        .len(),
        1
    );
}

#[test]
fn o2o_detections_match_the_full_decode() {
    for (b, nc, mean, cfg) in [
        (2usize, 5usize, -2.5f32, NmsConfig { conf: 0.25, max_det: 7, ..Default::default() }),
        (1, 5, 0.0, NmsConfig { conf: 0.3, ..Default::default() }),
        (3, 5, -3.0, NmsConfig::val()),
        (1, 5, -1.0, NmsConfig { max_det: 9, ..NmsConfig::val() }),
    ] {
        let anchors = FoloModel::new(ModelConfig::new("n", nc).unwrap()).unwrap().anchors(96, 96);
        let mut rng = Rng::seed((nc * b) as u64 + mean.to_bits() as u64);
        let out = HeadOutput {
            box_raw: Tensor::randn([b, 64, anchors.len()], 0.0, 2.0, &mut rng),
            cls_raw: Tensor::randn([b, nc, anchors.len()], mean, 2.0, &mut rng),
            mode: HeadMode::O2o,
            o2o: None,
            anchors,
            reg_max: 16,
            num_classes: nc,
        };
        let want: Vec<_> =
            out.decode_images().unwrap().iter().map(|(bx, sc)| topk_detections(bx, sc, nc, &cfg)).collect();
        let got = out.detections(&cfg).unwrap();
        assert!(
            got == want && got.iter().all(|d| d.len() <= cfg.max_det) && got.iter().any(|d| !d.is_empty())
        );
    }
}

#[test]
fn predictor_uses_the_model_head_and_can_switch() {
    let m = FoloModel::new(config("n", 2, "o2o")).unwrap();
    perturb(&m, 13);
    let img =
        folo_data::Image::from_raw(80, 64, (0..80 * 64 * 3).map(|i| (i * 7 % 251) as u8).collect()).unwrap();
    let cfg = pcfg(64, 1e-6, 50);
    let mut p = Predictor::new(m, cfg.clone()).unwrap();
    assert_eq!(p.model().head_mode(), HeadMode::O2o);
    let e2e = p.predict(&img).unwrap();
    p.set_config(PredictConfig { head: Some(HeadMode::O2m), ..cfg.clone() }).unwrap();
    assert_eq!(p.model().head_mode(), HeadMode::O2m);
    let nms = p.predict(&img).unwrap();
    assert!(e2e.detections.len() == 50 && !nms.detections.is_empty() && e2e.detections != nms.detections);
    p.set_config(cfg).unwrap();
    assert_eq!(p.model().head_mode(), HeadMode::O2m);
}
