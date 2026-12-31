//! The class filter of the one-to-one head runs before its `max_det` cut (`docs/MODEL.md` §6.6), on the dense path
//! and on the candidate-first one.

use folo_core::rng::Rng as CoreRng;
use folo_core::{Tensor, no_grad};
use folo_nn::Conv2d;
use folo_vision::model::v2::{FoloV2Config, FoloV2Model};
use folo_vision::model::{FoloModel, HeadMode};
use folo_vision::nms::{Candidate, Detection, NmsConfig, topk_candidates, topk_detections};
use folo_vision::{Anchors, PredictConfig, Predictor, Xyxy};

use crate::common::{
    Rng, assert_dense_eq_lazy_v2, bbox, det_bits, fused_v1, fused_v2, gpu::f32s, lazy_dets_v1, pcfg,
    rand_image, rand_img_tensor,
};
use crate::{batch_det_bits, set_biases};

const NC: usize = 5;

fn random_scores(rng: &mut Rng, anchors: usize) -> (Vec<Xyxy>, Vec<f32>) {
    let boxes = (0..anchors).map(|_| bbox(rng, 200.0, 4.0, 60.0)).collect();
    // Two decimals, so that equal scores and their order are covered too.
    let scores = (0..anchors * NC).map(|_| (rng.range(0.0, 1.0) * 100.0).round() / 100.0).collect();
    (boxes, scores)
}

/// §6.6 written with full sorts.
fn reference(boxes: &[Xyxy], scores: &[f32], cfg: &NmsConfig) -> Vec<Detection> {
    let k = cfg.max_det.min(boxes.len());
    let wanted = |c: usize| cfg.classes.as_ref().is_none_or(|w| w.contains(&(c as u32)));
    let cut = |v: &mut Vec<(usize, usize, f32)>| {
        v.sort_by(|x, y| y.2.total_cmp(&x.2));
        v.truncate(k);
    };
    let pairs_of = |a: usize| {
        let pairs = (0..NC).map(move |c| (a, c, scores[a * NC + c]));
        pairs.filter(|&(_, c, s)| s > cfg.conf && wanted(c))
    };
    let mut anchors: Vec<_> = (0..boxes.len())
        .filter_map(|a| {
            let row = &scores[a * NC..(a + 1) * NC];
            let best = (1..NC).fold(0, |best, c| if row[c] > row[best] { c } else { best });
            // The first maximum of the pairs that count.
            pairs_of(a)
                .filter(|&(_, c, _)| cfg.multi_label || c == best)
                .reduce(|x, y| if y.2 > x.2 { y } else { x })
        })
        .collect();
    cut(&mut anchors);
    if cfg.multi_label {
        anchors = anchors.iter().flat_map(|&(a, _, _)| pairs_of(a)).collect();
        cut(&mut anchors);
    }
    anchors.into_iter().map(|(a, c, score)| Detection { bbox: boxes[a], score, class: c as u32 }).collect()
}

fn candidates(boxes: &[Xyxy], scores: &[f32]) -> Vec<Candidate> {
    let one = NmsConfig { conf: -1.0, max_det: 1, ..NmsConfig::default() };
    boxes
        .iter()
        .zip(scores.as_chunks::<NC>().0)
        .enumerate()
        .map(|(a, (&b, row))| {
            let best = topk_detections(&[b], row, NC, &one)[0];
            Candidate { bbox: b, score: best.score, class: best.class, anchor: a as u32 }
        })
        .collect()
}

#[test]
fn a_better_box_of_another_class_does_not_use_up_max_det() {
    let boxes = [Xyxy::new(0., 0., 20., 20.), Xyxy::new(30., 0., 50., 20.), Xyxy::new(60., 0., 80., 20.)];
    // Two people that score higher than the only car.
    let scores = [0.95, 0.05, 0.90, 0.10, 0.20, 0.60];
    for multi_label in [false, true] {
        let cfg = NmsConfig { max_det: 1, multi_label, classes: Some(vec![1]), ..NmsConfig::default() };
        let car = Detection { bbox: boxes[2], score: 0.60, class: 1 };
        assert_eq!(topk_detections(&boxes, &scores, 2, &cfg), [car], "multi_label {multi_label}");
        let both = NmsConfig { classes: Some(vec![0, 1]), ..cfg.clone() };
        let any = NmsConfig { classes: None, ..cfg.clone() };
        assert_eq!(topk_detections(&boxes, &scores, 2, &both), topk_detections(&boxes, &scores, 2, &any));
        let none = NmsConfig { classes: Some(vec![]), ..cfg.clone() };
        assert!(topk_detections(&boxes, &scores, 2, &none).is_empty());
        assert!(topk_detections(&boxes, &scores, 2, &NmsConfig { max_det: 0, ..cfg }).is_empty());
    }
    let cands = [(0, 0.95, 0), (1, 0.90, 0), (2, 0.60, 1)].map(|(anchor, score, class)| Candidate {
        bbox: boxes[anchor as usize],
        score,
        class,
        anchor,
    });
    let cfg = NmsConfig { max_det: 1, classes: Some(vec![1]), ..NmsConfig::default() };
    assert_eq!(topk_candidates(&cands, &cfg), [Detection { bbox: boxes[2], score: 0.60, class: 1 }]);

    // One label per anchor: an anchor whose best class is not wanted does not come back with its second-best class.
    let person = NmsConfig { conf: 0.01, max_det: 9, classes: Some(vec![1]), ..NmsConfig::default() };
    assert_eq!(topk_detections(&boxes, &scores, 2, &person).len(), 1);
    assert_eq!(topk_detections(&boxes, &scores, 2, &NmsConfig { multi_label: true, ..person }).len(), 3);
}

#[test]
fn a_class_filter_acts_before_the_cut_and_nothing_else_changes() {
    let mut rng = Rng::new(0x6_0201);
    let mut refilled = 0;
    for case in 0..60 {
        let anchors = 1 + case * 3;
        let (boxes, scores) = random_scores(&mut rng, anchors);
        let cands = candidates(&boxes, &scores);
        for (max_det, multi_label) in
            [(1, false), (7, false), (400, false), (1, true), (7, true), (900, true)]
        {
            let base = NmsConfig { conf: 0.3, max_det, multi_label, ..NmsConfig::default() };
            for classes in [None, Some(vec![2]), Some(vec![0, 4]), Some(vec![4, 3, 2, 1, 0]), Some(vec![9])] {
                let cfg = NmsConfig { classes, ..base.clone() };
                let tag = format!("case {case}, max_det {max_det}, {multi_label}, {:?}", cfg.classes);
                let got = topk_detections(&boxes, &scores, NC, &cfg);
                assert_eq!(det_bits(&got), det_bits(&reference(&boxes, &scores, &cfg)), "{tag}");
                if let Some(classes) = &cfg.classes {
                    // What filtering after the cut would leave.
                    let mut late = reference(&boxes, &scores, &base);
                    late.retain(|d| classes.contains(&d.class));
                    assert!(late.len() <= got.len(), "{tag}");
                    refilled += usize::from(late.len() < got.len());
                }
                if !multi_label {
                    assert_eq!(det_bits(&topk_candidates(&cands, &cfg)), det_bits(&got), "{tag}: candidates");
                }
            }
        }
    }
    assert!(refilled > 100, "{refilled}");
}

/// Random class weights for one level of a head, with a bias that centres the logits it gives. Every class then wins
/// some anchors, unlike in an untrained head.
fn centre(level: usize, conv: &Conv2d, logits: impl Fn() -> (Tensor, Anchors), rng: &mut CoreRng) {
    conv.weight.copy_from(&Tensor::randn(conv.weight.dims(), 0.0, 1.0, rng)).unwrap();
    set_biases([conv.bias.clone()], &[0.0; 3]);
    let (raw, anchors) = logits();
    let (all, values) = (raw.dims()[2], f32s(&raw));
    let lv = &anchors.levels[level];
    let cells = lv.start..lv.start + lv.height * lv.width;
    let mean = |c: usize| cells.clone().map(|a| values[c * all + a]).sum::<f32>() / cells.len() as f32;
    set_biases([conv.bias.clone()], &[0, 1, 2].map(|c| -mean(c)));
}

fn v1_model(x: &Tensor) -> FoloModel {
    let (model, mut rng) = (fused_v1("n", 3, HeadMode::O2o, 41, false), CoreRng::seed(45));
    let _g = no_grad();
    for (l, level) in model.head.o2o.as_ref().unwrap().iter().enumerate() {
        let logits = || model.forward(x).map(|out| (out.cls_raw, out.anchors)).unwrap();
        centre(l, &level.cls_branch.out, logits, &mut rng);
    }
    model
}

fn v2_model(x: &Tensor) -> FoloV2Model {
    let cfg = FoloV2Config::new("n", 3).unwrap().with_head(HeadMode::O2o);
    let (model, mut rng) = (fused_v2(cfg, 43, None), CoreRng::seed(46));
    let _g = no_grad();
    for (l, level) in model.head.o2o_cls.as_ref().unwrap().iter().enumerate() {
        let logits = || model.forward(x).map(|out| (out.cls_raw, out.anchors)).unwrap();
        centre(l, &level.cls_branch.out, logits, &mut rng);
    }
    model
}

#[test]
fn both_paths_of_a_model_find_the_wanted_class_behind_better_boxes() {
    let x = rand_img_tensor(2, 96, 128, 7);
    let (v1, v2) = (v1_model(&x), v2_model(&x));
    let _g = no_grad();
    let mut behind = 0;
    for class in 0..3 {
        let all =
            NmsConfig { conf: 0.0, max_det: 100_000, classes: Some(vec![class]), ..NmsConfig::default() };
        for max_det in [1, 5] {
            let cfg = NmsConfig { max_det, ..all.clone() };
            let any = NmsConfig { classes: None, ..cfg.clone() };
            let tag = format!("class {class}, max_det {max_det}");
            let dense = |cfg: &NmsConfig| v1.forward(&x).unwrap().detections(cfg).unwrap();
            let check = |model: &str, got: &[Vec<Detection>], mut want: Vec<Vec<Detection>>| {
                want.iter_mut().for_each(|d| d.truncate(max_det));
                assert!(want.iter().all(|d| d.len() == max_det), "{model} {tag}: nothing to compare");
                assert_eq!(batch_det_bits(got), batch_det_bits(&want), "{model} {tag}");
            };
            let got = dense(&cfg);
            check("v1", &got, dense(&all));
            assert_eq!(batch_det_bits(&lazy_dets_v1(&v1, &x, &cfg)), batch_det_bits(&got), "v1 {tag}");
            assert_eq!(batch_det_bits(&v1.predict_detections(&x, &cfg).unwrap()), batch_det_bits(&got));
            behind += usize::from(dense(&any).iter().flatten().any(|d| d.class != class));

            let v2_dets = |cfg: &NmsConfig| assert_dense_eq_lazy_v2(&v2, &x, cfg, &format!("v2 {tag}"));
            check("v2", &v2_dets(&cfg), v2_dets(&all));
            behind += usize::from(v2_dets(&any).iter().flatten().any(|d| d.class != class));
        }
    }
    assert!(behind >= 8, "other classes must hold better boxes for this to test anything: {behind} of 12");
}

#[test]
fn a_predictor_returns_the_best_box_of_the_wanted_class() {
    let cfg = pcfg(64, 0.0, 100_000);
    let mut pred = Predictor::new(v1_model(&rand_img_tensor(1, 64, 64, 7)), cfg.clone()).unwrap();
    let img = rand_image(80, 64, 3);
    let all = pred.predict(&img).unwrap().detections;
    let behind = all.iter().find(|d| d.class != all[0].class).copied().expect("two classes");
    pred.set_config(PredictConfig { max_det: 1, classes: Some(vec![behind.class]), ..cfg }).unwrap();
    assert_eq!(det_bits(&pred.predict(&img).unwrap().detections), det_bits(&[behind]));
}
