//! Candidate-first prediction on the CPU (docs/MODEL.md §9.5): `FoloModel::predict_candidates` matches the
//! dense path bit-for-bit across shapes, batches, heads, class filters, box fusion, consensus, and `Predictor`.

mod common;

use common::{assert_bits_eq, det_bits, fused_v1, rand_image, rand_img_tensor};
use folo_core::{Tensor, no_grad};
use folo_nn::Module;
use folo_vision::fusion::{BoxFusion, ScoreRule};
use folo_vision::model::{FoloModel, HeadMode, HeadOutput, ModelConfig};
use folo_vision::nms::{Candidate, Detection, NmsConfig};
use folo_vision::{PredictConfig, Predictor};

fn model(scale: &str, nc: usize, head: HeadMode, seed: u64) -> FoloModel {
    fused_v1(scale, nc, head, seed, false)
}
fn batch_det_bits(d: &[Vec<Detection>]) -> Vec<Vec<[u32; 6]>> {
    d.iter().map(|v| det_bits(v)).collect()
}
fn cand_bits(c: &Candidate) -> [u32; 7] {
    let [x1, y1, x2, y2] = c.bbox.to_array().map(f32::to_bits);
    [c.anchor, c.class, c.score.to_bits(), x1, y1, x2, y2]
}

fn dense_best(out: &HeadOutput) -> Vec<Vec<(f32, u32, folo_vision::Xyxy)>> {
    let nc = out.num_classes;
    out.decode_images()
        .unwrap()
        .into_iter()
        .map(|(boxes, scores)| {
            boxes
                .iter()
                .zip(scores.chunks_exact(nc))
                .map(|(b, row)| {
                    let (bc, bs) = row
                        .iter()
                        .enumerate()
                        .fold((0, row[0]), |(bi, bs), (c, &s)| if s > bs { (c, s) } else { (bi, bs) });
                    (bs, bc as u32, *b)
                })
                .collect()
        })
        .collect()
}

fn conf_for(out: &HeadOutput, best: &[Vec<(f32, u32, folo_vision::Xyxy)>], frac: f64) -> f32 {
    let mut conf = f32::INFINITY;
    for img in best {
        for lv in &out.anchors.levels {
            let n = lv.height * lv.width;
            let mut s: Vec<f32> = img[lv.start..lv.start + n].iter().map(|x| x.0).collect();
            s.sort_by(f32::total_cmp);
            let k = ((n as f64 * (1.0 - frac)) as usize).min(n - 1);
            conf = conf.min(if k == 0 { 0.0 } else { s[k - 1] });
        }
    }
    conf
}

fn expected(best: &[(f32, u32, folo_vision::Xyxy)], nms: &NmsConfig, mode: HeadMode) -> Vec<Candidate> {
    let mut v: Vec<_> = best
        .iter()
        .enumerate()
        .filter(|(_, b)| b.0 > nms.conf)
        .map(|(a, b)| Candidate { anchor: a as u32, class: b.1, score: b.0, bbox: b.2 })
        .collect();
    if mode == HeadMode::O2o && v.len() > nms.max_det {
        v.sort_by(|x, y| y.score.total_cmp(&x.score).then(x.anchor.cmp(&y.anchor)));
        v.truncate(nms.max_det);
        v.sort_by_key(|c| c.anchor);
    }
    v
}

fn check(m: &FoloModel, x: &Tensor, nms: &NmsConfig) -> Vec<usize> {
    folo_core::cpu::poison_uninit(true);
    let _g = no_grad();
    let out = m.forward(x).unwrap();
    let best = dense_best(&out);
    let got = m.predict_candidates(x, nms).unwrap();
    assert_eq!(got.len(), x.dims()[0]);
    let prec = (nms.fusion.wants_side_precision() && m.head_mode() == HeadMode::O2m)
        .then(|| out.side_precisions().unwrap());
    for (i, (g, b)) in got.iter().zip(&best).enumerate() {
        let want = expected(b, nms, m.head_mode());
        assert_eq!(
            g.cands.iter().map(cand_bits).collect::<Vec<_>>(),
            want.iter().map(cand_bits).collect::<Vec<_>>(),
            "img {i}"
        );
        match &prec {
            Some(p) => {
                let gp = g.precisions.as_ref().expect("DFL precisions");
                assert_eq!(gp.len(), want.len());
                for (gp, c) in gp.iter().zip(&want) {
                    assert_eq!(gp.map(f32::to_bits), p[i][c.anchor as usize].map(f32::to_bits));
                }
            }
            None => assert_eq!(g.precisions, None),
        }
    }
    assert_eq!(
        batch_det_bits(&m.predict_detections(x, nms).unwrap()),
        batch_det_bits(&out.detections(nms).unwrap())
    );
    got.iter().map(|c| c.cands.len()).collect()
}

#[test]
fn folo_n_matches_dense_bit_for_bit() {
    let m = model("n", 20, HeadMode::O2m, 1);
    for (b, h, w) in [(1, 640, 640), (2, 320, 320), (1, 384, 640), (1, 352, 352), (2, 352, 640)] {
        let x = rand_img_tensor(b, h, w, (h * w + b) as u64);
        let out = {
            let _g = no_grad();
            m.forward(&x).unwrap()
        };
        let best = dense_best(&out);
        for frac in [0.03, 1.0] {
            assert!(
                check(&m, &x, &NmsConfig { conf: conf_for(&out, &best, frac), ..Default::default() })
                    .iter()
                    .all(|&n| n > 0)
            );
        }
    }
}

#[test]
fn folo_s_and_mixed_batches_match_dense() {
    let (m, x) = (model("s", 7, HeadMode::O2m, 2), rand_img_tensor(1, 320, 320, 5));
    let out = {
        let _g = no_grad();
        m.forward(&x).unwrap()
    };
    check(&m, &x, &NmsConfig { conf: conf_for(&out, &dense_best(&out), 0.05), ..Default::default() });

    let m = model("n", 20, HeadMode::O2m, 3);
    let mut parts: Vec<_> = (0..4).map(|i| rand_img_tensor(1, 256, 320, 10 + i)).collect();
    parts.insert(2, Tensor::full([1, 3, 256, 320], 0.5));
    let x = Tensor::cat(&parts.iter().collect::<Vec<_>>(), 0).unwrap();
    let out = {
        let _g = no_grad();
        m.forward(&x).unwrap()
    };
    let flat = dense_best(&out)[2][out.anchors.levels[0].width * 10 + 10].0;
    assert!(check(&m, &x, &NmsConfig { conf: flat, ..Default::default() }).iter().any(|&n| n > 100));
    assert_eq!(check(&m, &x, &NmsConfig { conf: 1.0, ..Default::default() }), [0; 5]);
}

#[test]
fn o2o_top_k_and_ties_match_dense() {
    let (m, x) = (model("n", 5, HeadMode::O2o, 4), rand_img_tensor(2, 320, 384, 6));
    assert_eq!(m.head_mode(), HeadMode::O2o);
    let out = {
        let _g = no_grad();
        m.forward(&x).unwrap()
    };
    let conf = conf_for(&out, &dense_best(&out), 0.2);
    for max_det in [0, 1, 37, 300, 100_000] {
        check(&m, &x, &NmsConfig { conf, max_det, ..Default::default() });
    }
    {
        let _g = no_grad();
        for l in m.head.o2o.as_ref().unwrap() {
            l.cls_branch.out.weight.copy_from(&Tensor::zeros(l.cls_branch.out.weight.dims())).unwrap();
        }
    }
    assert_eq!(check(&m, &x, &NmsConfig { conf: 0.0, max_det: 300, ..Default::default() }), [300, 300]);
}

#[test]
fn class_filters_match_dense() {
    for head in [HeadMode::O2m, HeadMode::O2o] {
        let (m, x, _g) = (model("n", 6, head, 7), rand_img_tensor(1, 320, 320, 8), no_grad());
        let out = m.forward(&x).unwrap();
        let nms = NmsConfig {
            conf: conf_for(&out, &dense_best(&out), 0.1),
            max_det: 40,
            classes: Some(vec![1, 4]),
            ..Default::default()
        };
        let got = m.predict_detections(&x, &nms).unwrap();
        assert!(
            batch_det_bits(&got) == batch_det_bits(&out.detections(&nms).unwrap())
                && got[0].iter().all(|d| d.class == 1 || d.class == 4)
        );
    }
}

#[test]
fn box_fusion_matches_dense() {
    for (head, seed) in [(HeadMode::O2m, 14), (HeadMode::O2o, 15)] {
        let (m, x) = (model("n", 4, head, seed), rand_img_tensor(2, 288, 352, seed + 100));
        let out = {
            let _g = no_grad();
            m.forward(&x).unwrap()
        };
        let best = dense_best(&out);
        for frac in [0.05, 1.0] {
            let conf = conf_for(&out, &best, frac);
            for fusion in [BoxFusion::Vote, BoxFusion::Dfl] {
                let nms = NmsConfig { conf, iou: 0.3, fusion, fusion_iou: 0.4, ..Default::default() };
                assert!(check(&m, &x, &nms).iter().all(|&n| n > 0));
                if head == HeadMode::O2m {
                    assert_ne!(
                        batch_det_bits(&m.predict_detections(&x, &nms).unwrap()),
                        batch_det_bits(
                            &out.detections(&NmsConfig { fusion: BoxFusion::None, ..nms }).unwrap()
                        )
                    );
                }
            }
        }
    }
}

#[test]
fn consensus_score_matches_dense() {
    for (head, seed) in [(HeadMode::O2m, 16), (HeadMode::O2o, 17)] {
        let (m, x) = (model("n", 4, head, seed), rand_img_tensor(2, 288, 352, seed + 100));
        let out = {
            let _g = no_grad();
            m.forward(&x).unwrap()
        };
        let conf = conf_for(&out, &dense_best(&out), 0.3);
        for fusion in [BoxFusion::None, BoxFusion::Dfl] {
            let plain = NmsConfig { conf, iou: 0.3, fusion, ..Default::default() };
            let nms = NmsConfig { score: ScoreRule::Consensus, ..plain.clone() };
            assert!(check(&m, &x, &nms).iter().all(|&n| n > 0));
            let (on, off) = (
                batch_det_bits(&m.predict_detections(&x, &nms).unwrap()),
                batch_det_bits(&m.predict_detections(&x, &plain).unwrap()),
            );
            assert_eq!(on == off, head == HeadMode::O2o);
        }
    }
}

#[test]
fn predictor_matches_its_dense_steps() {
    for fusion in [BoxFusion::None, BoxFusion::Dfl] {
        let p = Predictor::new(
            model("n", 4, HeadMode::O2m, 9),
            PredictConfig { conf: 0.0, fusion, ..Default::default() },
        )
        .unwrap();
        let img = rand_image(300, 200, 11);
        let got = p.predict(&img).unwrap();
        let batch = p.prepare(std::slice::from_ref(&img), true).unwrap();
        let c = p.config();
        let nms = NmsConfig {
            conf: c.conf,
            iou: c.iou,
            max_det: c.max_det,
            fusion,
            fusion_iou: c.fusion_iou,
            ..Default::default()
        };
        let want = p.finish_detections(&batch, p.forward(&batch).unwrap().detections(&nms).unwrap());
        assert!(!want[0].is_empty() && det_bits(&got.detections) == det_bits(&want[0]));
    }
}

#[test]
fn dense_forward_is_unchanged_and_lazy_only_where_it_applies() {
    use folo_nn::Forward;
    let (m, x, _g) = (model("n", 3, HeadMode::O2m, 12), rand_img_tensor(1, 128, 192, 13), no_grad());
    let out = m.forward(&x).unwrap();
    assert_eq!(out.box_raw.dims(), [1, 64, out.anchors.len()]);
    let mut feats = Vec::new();
    m.forward_traced(&x, &mut |i, t| {
        if [16, 19, 22].contains(&i) {
            feats.push(t.clone());
        }
    })
    .unwrap();
    let per_level: Vec<_> = m
        .head
        .levels
        .iter()
        .zip(&feats)
        .map(|(l, f)| {
            let y = l.box_branch.forward(f).unwrap();
            let (b, c, h, w) = y.dims4().unwrap();
            y.reshape([b, c, h * w]).unwrap()
        })
        .collect();
    assert_bits_eq(
        &out.box_raw,
        &Tensor::cat(&per_level.iter().collect::<Vec<_>>(), 2).unwrap(),
        "dense box_raw",
    );

    let nms = NmsConfig::default();
    assert!(
        m.candidates_first_applies(x.device(), &nms)
            && !m
                .candidates_first_applies(x.device(), &NmsConfig { multi_label: true, ..Default::default() })
    );
    let unfused = FoloModel::new(ModelConfig::new("n", 3).unwrap()).unwrap();
    unfused.eval();
    assert!(
        !unfused.candidates_first_applies(x.device(), &nms)
            && unfused.predict_candidates(&x, &nms).is_err()
            && unfused.predict_detections(&x, &nms).unwrap().len() == 1
    );
}
