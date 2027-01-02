//! The class filter of the one-to-one head runs before its `max_det` cut (`docs/MODEL.md` §6.6).

use folo_core::rng::Rng as CoreRng;
use folo_core::{Tensor, no_grad};
use folo_nn::Conv2d;
use folo_vision::model::HeadMode;
use folo_vision::model::v2::FoloV2Config;
use folo_vision::nms::{Candidate, Detection, NmsConfig, topk_candidates, topk_detections};
use folo_vision::{Anchors, PredictConfig, Predictor, Xyxy};

use crate::common::{
    Rng, assert_dense_eq_lazy_v2, bbox, det_bits, fused_v1, fused_v2, gpu::f32s, lazy_dets_v1, pcfg,
    rand_image, rand_img_tensor,
};
use crate::{batch_det_bits, set_biases};

const NC: usize = 5;

fn reference(boxes: &[Xyxy], scores: &[f32], cfg: &NmsConfig) -> Vec<Detection> {
    let k = cfg.max_det.min(boxes.len());
    let wanted = |c: usize| cfg.classes.as_ref().is_none_or(|w| w.contains(&(c as u32)));
    let cut = |v: &mut Vec<(usize, usize, f32)>| {
        v.sort_by(|x, y| y.2.total_cmp(&x.2));
        v.truncate(k);
    };
    let pairs = |a: usize| {
        (0..NC).map(move |c| (a, c, scores[a * NC + c])).filter(|&(_, c, s)| s > cfg.conf && wanted(c))
    };
    let mut anchors: Vec<_> = (0..boxes.len())
        .filter_map(|a| {
            let row = &scores[a * NC..(a + 1) * NC];
            let best = (1..NC).fold(0, |b, c| if row[c] > row[b] { c } else { b });
            pairs(a)
                .filter(|&(_, c, _)| cfg.multi_label || c == best)
                .reduce(|x, y| if y.2 > x.2 { y } else { x })
        })
        .collect();
    cut(&mut anchors);
    if cfg.multi_label {
        anchors = anchors.iter().flat_map(|&(a, _, _)| pairs(a)).collect();
        cut(&mut anchors);
    }
    anchors.into_iter().map(|(a, c, score)| Detection { bbox: boxes[a], score, class: c as u32 }).collect()
}

fn centre(level: usize, conv: &Conv2d, logits: impl Fn() -> (Tensor, Anchors), rng: &mut CoreRng) {
    conv.weight.copy_from(&Tensor::randn(conv.weight.dims(), 0.0, 1.0, rng)).unwrap();
    set_biases([conv.bias.clone()], &[0.0; 3]);
    let (raw, anchors) = logits();
    let (all, vals) = (raw.dims()[2], f32s(&raw));
    let lv = &anchors.levels[level];
    let cells = lv.start..lv.start + lv.height * lv.width;
    let mean = |c: usize| cells.clone().map(|a| vals[c * all + a]).sum::<f32>() / cells.len() as f32;
    set_biases([conv.bias.clone()], &[0, 1, 2].map(|c| -mean(c)));
}

#[test]
fn o2o_class_filter_before_max_det_reference_v1_v2_and_predictor() {
    // 1. Hand & randomized reference + candidate-first parity
    let boxes = [Xyxy::new(0., 0., 20., 20.), Xyxy::new(30., 0., 50., 20.), Xyxy::new(60., 0., 80., 20.)];
    let scores = [0.95, 0.05, 0.90, 0.10, 0.20, 0.60];
    let car = Detection { bbox: boxes[2], score: 0.60, class: 1 };
    for multi_label in [false, true] {
        let cfg = NmsConfig { max_det: 1, multi_label, classes: Some(vec![1]), ..NmsConfig::default() };
        assert_eq!(topk_detections(&boxes, &scores, 2, &cfg), [car]);
        assert!(
            topk_detections(&boxes, &scores, 2, &NmsConfig { classes: Some(vec![]), ..cfg.clone() })
                .is_empty()
        );
        assert!(topk_detections(&boxes, &scores, 2, &NmsConfig { max_det: 0, ..cfg }).is_empty());
    }

    let (mut rng, mut refilled) = (Rng::new(0x6_0201), 0usize);
    let one = NmsConfig { conf: -1.0, max_det: 1, ..NmsConfig::default() };
    for case in 0..30 {
        let anchors = 1 + case * 5;
        let bs: Vec<_> = (0..anchors).map(|_| bbox(&mut rng, 200.0, 4.0, 60.0)).collect();
        let ss: Vec<_> = (0..anchors * NC).map(|_| (rng.range(0.0, 1.0) * 100.0).round() / 100.0).collect();
        let cs: Vec<_> = bs
            .iter()
            .zip(ss.as_chunks::<NC>().0)
            .enumerate()
            .map(|(a, (&b, row))| {
                let best = topk_detections(&[b], row, NC, &one)[0];
                Candidate { bbox: b, score: best.score, class: best.class, anchor: a as u32 }
            })
            .collect();
        for (max_det, multi_label) in [(1, false), (7, false), (1, true), (7, true)] {
            let base = NmsConfig { conf: 0.3, max_det, multi_label, ..NmsConfig::default() };
            for classes in [None, Some(vec![2]), Some(vec![0, 4]), Some(vec![9])] {
                let cfg = NmsConfig { classes, ..base.clone() };
                let got = topk_detections(&bs, &ss, NC, &cfg);
                assert_eq!(det_bits(&got), det_bits(&reference(&bs, &ss, &cfg)));
                if let Some(cls) = &cfg.classes {
                    let mut late = reference(&bs, &ss, &base);
                    late.retain(|d| cls.contains(&d.class));
                    assert!(late.len() <= got.len());
                    refilled += usize::from(late.len() < got.len());
                }
                if !multi_label {
                    assert_eq!(det_bits(&topk_candidates(&cs, &cfg)), det_bits(&got));
                }
            }
        }
    }
    assert!(refilled > 20, "{refilled}");

    // 2. V1, V2, and Predictor O2O class-filter parity
    let (x, _g) = (rand_img_tensor(2, 96, 128, 7), no_grad());
    let (v1, mut rng1) = (fused_v1("n", 3, HeadMode::O2o, 41, false), CoreRng::seed(45));
    for (l, lv) in v1.head.o2o.as_ref().unwrap().iter().enumerate() {
        centre(l, &lv.cls_branch.out, || v1.forward(&x).map(|o| (o.cls_raw, o.anchors)).unwrap(), &mut rng1);
    }
    let (v2, mut rng2) =
        (fused_v2(FoloV2Config::new("n", 3).unwrap().with_head(HeadMode::O2o), 43, None), CoreRng::seed(46));
    for (l, lv) in v2.head.o2o_cls.as_ref().unwrap().iter().enumerate() {
        centre(l, &lv.cls_branch.out, || v2.forward(&x).map(|o| (o.cls_raw, o.anchors)).unwrap(), &mut rng2);
    }
    for class in 0..3 {
        let all =
            NmsConfig { conf: 0.0, max_det: 100_000, classes: Some(vec![class]), ..NmsConfig::default() };
        let cfg = NmsConfig { max_det: 5, ..all.clone() };
        let mut want1 = v1.forward(&x).unwrap().detections(&all).unwrap();
        want1.iter_mut().for_each(|d| d.truncate(5));
        let got1 = v1.forward(&x).unwrap().detections(&cfg).unwrap();
        assert_eq!(
            (batch_det_bits(&got1), batch_det_bits(&lazy_dets_v1(&v1, &x, &cfg))),
            (batch_det_bits(&want1), batch_det_bits(&want1))
        );
        let mut want2 = assert_dense_eq_lazy_v2(&v2, &x, &all, "v2 o2o all");
        want2.iter_mut().for_each(|d| d.truncate(5));
        assert_eq!(batch_det_bits(&assert_dense_eq_lazy_v2(&v2, &x, &cfg, "v2 o2o")), batch_det_bits(&want2));
    }
    let p_cfg = pcfg(64, 0.0, 100_000);
    let mut pred = Predictor::new(v1, p_cfg.clone()).unwrap();
    let img = rand_image(80, 64, 3);
    let all = pred.predict(&img).unwrap().detections;
    let pick = all.iter().find(|d| d.class != all[0].class).copied().expect("two classes");
    pred.set_config(PredictConfig { max_det: 1, classes: Some(vec![pick.class]), ..p_cfg }).unwrap();
    assert_eq!(det_bits(&pred.predict(&img).unwrap().detections), det_bits(&[pick]));
}
