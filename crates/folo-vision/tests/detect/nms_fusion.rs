//! Candidate-first CPU head parity (`docs/MODEL.md` §9.5), naive O(n²) NMS reference, and frozen Python
//! DFL evidence fusion / `dfl-repulse` reference (`tests/fixtures/fusion/dfl.json`).

use std::path::Path;

use crate::batch_det_bits;
use crate::common::{Rng, assert_bits_eq, det_bits, fused_v1, json_f32s, rand_image, rand_img_tensor};
use folo_core::{Tensor, no_grad};
use folo_nn::Module;
use folo_vision::boxes::box_iou;
use folo_vision::decode::{dfl_entropy, side_precisions};
use folo_vision::fusion::{BoxFusion, CONSENSUS_IOU, ScoreRule};
use folo_vision::model::{FoloModel, HeadMode, HeadOutput, ModelConfig};
use folo_vision::nms::{
    Candidate, Detection, DflInputs, NmsConfig, batched_nms, nms_detections, non_max_suppression,
    non_max_suppression_with, non_max_suppression_with_inputs,
};
use folo_vision::{PredictConfig, Predictor, Xyxy};
use serde_json::Value;

// ---- Candidate-first CPU head parity ----

fn v1_model(scale: &str, nc: usize, head: HeadMode, seed: u64) -> FoloModel {
    fused_v1(scale, nc, head, seed, false)
}
fn cand_bits(c: &Candidate) -> [u32; 7] {
    let [x1, y1, x2, y2] = c.bbox.to_array().map(f32::to_bits);
    [c.anchor, c.class, c.score.to_bits(), x1, y1, x2, y2]
}
fn dense_best(out: &HeadOutput) -> Vec<Vec<(f32, u32, Xyxy)>> {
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
fn conf_for(out: &HeadOutput, best: &[Vec<(f32, u32, Xyxy)>], frac: f64) -> f32 {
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
fn check_lazy(m: &FoloModel, x: &Tensor, nms: &NmsConfig) -> Vec<usize> {
    folo_core::cpu::poison_uninit(true);
    let _g = no_grad();
    let out = m.forward(x).unwrap();
    let best = dense_best(&out);
    let got = m.predict_candidates(x, nms).unwrap();
    assert_eq!(got.len(), x.dims()[0]);
    let prec = (nms.fusion.wants_side_precision() && m.head_mode() == HeadMode::O2m)
        .then(|| out.side_precisions().unwrap());
    for (i, (g, b)) in got.iter().zip(&best).enumerate() {
        let mut want: Vec<_> = b
            .iter()
            .enumerate()
            .filter(|(_, x)| x.0 > nms.conf)
            .map(|(a, x)| Candidate { anchor: a as u32, class: x.1, score: x.0, bbox: x.2 })
            .collect();
        if m.head_mode() == HeadMode::O2o && want.len() > nms.max_det {
            want.sort_by(|x, y| y.score.total_cmp(&x.score).then(x.anchor.cmp(&y.anchor)));
            want.truncate(nms.max_det);
            want.sort_by_key(|c| c.anchor);
        }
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
fn candidate_first_cpu_matches_dense_across_scales_shapes_heads_fusion_and_predictor() {
    // Shapes + scales + mixed/empty batches
    let mn = v1_model("n", 20, HeadMode::O2m, 1);
    for (b, h, w) in [(1, 640, 640), (2, 320, 320), (1, 384, 640), (2, 352, 640)] {
        let x = rand_img_tensor(b, h, w, (h * w + b) as u64);
        let out = {
            let _g = no_grad();
            mn.forward(&x).unwrap()
        };
        let best = dense_best(&out);
        for frac in [0.03, 1.0] {
            assert!(
                check_lazy(&mn, &x, &NmsConfig { conf: conf_for(&out, &best, frac), ..Default::default() })
                    .iter()
                    .all(|&n| n > 0)
            );
        }
    }
    let (ms, xs) = (v1_model("s", 7, HeadMode::O2m, 2), rand_img_tensor(1, 320, 320, 5));
    let out_s = {
        let _g = no_grad();
        ms.forward(&xs).unwrap()
    };
    check_lazy(
        &ms,
        &xs,
        &NmsConfig { conf: conf_for(&out_s, &dense_best(&out_s), 0.05), ..Default::default() },
    );
    let mut parts: Vec<_> = (0..3).map(|i| rand_img_tensor(1, 256, 320, 10 + i)).collect();
    parts.insert(1, Tensor::full([1, 3, 256, 320], 0.5));
    let xm = Tensor::cat(&parts.iter().collect::<Vec<_>>(), 0).unwrap();
    let out_m = {
        let _g = no_grad();
        mn.forward(&xm).unwrap()
    };
    let flat = dense_best(&out_m)[1][out_m.anchors.levels[0].width * 10 + 10].0;
    assert!(check_lazy(&mn, &xm, &NmsConfig { conf: flat, ..Default::default() }).iter().any(|&n| n > 100));
    assert_eq!(check_lazy(&mn, &xm, &NmsConfig { conf: 1.0, ..Default::default() }), [0; 4]);

    // O2O top-k + ties + class filter + fusion + consensus
    let (mo, xo) = (v1_model("n", 5, HeadMode::O2o, 4), rand_img_tensor(2, 320, 384, 6));
    let out_o = {
        let _g = no_grad();
        mo.forward(&xo).unwrap()
    };
    let conf_o = conf_for(&out_o, &dense_best(&out_o), 0.2);
    for max_det in [0, 1, 37, 300] {
        check_lazy(&mo, &xo, &NmsConfig { conf: conf_o, max_det, ..Default::default() });
    }
    {
        let _g = no_grad();
        for l in mo.head.o2o.as_ref().unwrap() {
            l.cls_branch.out.weight.copy_from(&Tensor::zeros(l.cls_branch.out.weight.dims())).unwrap();
        }
    }
    assert_eq!(
        check_lazy(&mo, &xo, &NmsConfig { conf: 0.0, max_det: 300, ..Default::default() }),
        [300, 300]
    );

    for (head, seed) in [(HeadMode::O2m, 14), (HeadMode::O2o, 15)] {
        let (m, x) = (v1_model("n", 6, head, seed), rand_img_tensor(2, 288, 352, seed + 100));
        let out = {
            let _g = no_grad();
            m.forward(&x).unwrap()
        };
        let conf = conf_for(&out, &dense_best(&out), 0.15);
        let cls_nms = NmsConfig { conf, max_det: 40, classes: Some(vec![1, 4]), ..Default::default() };
        let got_cls = m.predict_detections(&x, &cls_nms).unwrap();
        assert!(
            batch_det_bits(&got_cls) == batch_det_bits(&out.detections(&cls_nms).unwrap())
                && got_cls[0].iter().all(|d| d.class == 1 || d.class == 4)
        );
        for (fusion, score) in [
            (BoxFusion::Vote, ScoreRule::None),
            (BoxFusion::Dfl, ScoreRule::None),
            (BoxFusion::Dfl, ScoreRule::Consensus),
        ] {
            let nms = NmsConfig { conf, iou: 0.3, fusion, fusion_iou: 0.4, score, ..Default::default() };
            assert!(check_lazy(&m, &x, &nms).iter().all(|&n| n > 0));
            if head == HeadMode::O2m && score == ScoreRule::None {
                assert_ne!(
                    batch_det_bits(&m.predict_detections(&x, &nms).unwrap()),
                    batch_det_bits(&out.detections(&NmsConfig { fusion: BoxFusion::None, ..nms }).unwrap())
                );
            }
        }
    }

    // Predictor + dense trace + applicability guard
    for fusion in [BoxFusion::None, BoxFusion::Dfl] {
        let p = Predictor::new(
            v1_model("n", 4, HeadMode::O2m, 9),
            PredictConfig { conf: 0.0, fusion, ..Default::default() },
        )
        .unwrap();
        let img = rand_image(300, 200, 11);
        let got = p.predict(&img).unwrap();
        let batch = p.prepare(&[img], true).unwrap();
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
    let (m, x, _g) = (v1_model("n", 3, HeadMode::O2m, 12), rand_img_tensor(1, 128, 192, 13), no_grad());
    let out = m.forward(&x).unwrap();
    let mut feats = Vec::new();
    m.forward_traced(&x, &mut |i, t| {
        if [16, 19, 22].contains(&i) {
            feats.push(t.clone());
        }
    })
    .unwrap();
    let per_lv: Vec<_> = m
        .head
        .levels
        .iter()
        .zip(&feats)
        .map(|(l, f)| {
            let y = folo_nn::Forward::forward(&l.box_branch, f).unwrap();
            let (b, c, h, w) = y.dims4().unwrap();
            y.reshape([b, c, h * w]).unwrap()
        })
        .collect();
    assert_bits_eq(
        &out.box_raw,
        &Tensor::cat(&per_lv.iter().collect::<Vec<_>>(), 2).unwrap(),
        "dense box_raw",
    );
    let unfused = FoloModel::new(ModelConfig::new("n", 3).unwrap()).unwrap();
    unfused.eval();
    assert!(
        m.candidates_first_applies(x.device(), &NmsConfig::default())
            && !m
                .candidates_first_applies(x.device(), &NmsConfig { multi_label: true, ..Default::default() })
            && !unfused.candidates_first_applies(x.device(), &NmsConfig::default())
            && unfused.predict_candidates(&x, &NmsConfig::default()).is_err()
    );
}

// ---- Independent naive O(n²) NMS reference ----

fn naive(
    boxes: &[Xyxy],
    scores: &[f32],
    classes: &[u32],
    thr: f32,
    max_det: usize,
    agnostic: bool,
) -> Vec<usize> {
    let mut order: Vec<usize> = (0..boxes.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    let mut keep = Vec::new();
    for i in order {
        if !keep
            .iter()
            .any(|&k| (agnostic || classes[k] == classes[i]) && box_iou(&boxes[k], &boxes[i]) > thr)
        {
            keep.push(i);
        }
    }
    keep.truncate(max_det);
    keep
}

fn random_case(rng: &mut Rng, n: usize, nc: usize, quantise: bool) -> (Vec<Xyxy>, Vec<f32>, Vec<u32>) {
    (
        (0..n).map(|_| rng.bbox(640.0, 4.0, 160.0)).collect(),
        (0..n)
            .map(|_| {
                let s = rng.f32();
                if quantise { (s * 20.0).floor() / 20.0 } else { s }
            })
            .collect(),
        (0..n).map(|_| rng.below(nc) as u32).collect(),
    )
}

#[test]
fn batched_nms_matches_naive_including_large_parallel_buckets() {
    let mut rng = Rng::new(0xF010);
    for case in 0..300 {
        let (n, nc) = (rng.below([8, 64, 600, 2500][case % 4]), 1 + rng.below(6));
        let (boxes, scores, classes) = random_case(&mut rng, n, nc, case % 3 == 0);
        let (thr, max_det, ag) = (
            [0., 0.3, 0.45, 0.5, 0.7, 0.9, 1.][case % 7],
            [1, 5, 50, 300, usize::MAX][case % 5],
            case % 6 == 1,
        );
        assert_eq!(
            batched_nms(&boxes, &scores, &classes, thr, max_det, ag),
            naive(&boxes, &scores, &classes, thr, max_det, ag),
            "case {case}"
        );
    }
    let (boxes, scores, _) = random_case(&mut Rng::new(7), 20_000, 1, false);
    let classes = vec![0u32; boxes.len()];
    for (thr, max_det) in [(0.5, 300), (0.7, usize::MAX)] {
        assert_eq!(
            batched_nms(&boxes, &scores, &classes, thr, max_det, false),
            naive(&boxes, &scores, &classes, thr, max_det, false)
        );
    }
}

fn naive_post(
    boxes: &[Xyxy],
    scores: &[f32],
    prec: Option<&[[f32; 4]]>,
    nc: usize,
    cfg: &NmsConfig,
) -> Vec<Detection> {
    let (mut cands, mut anchor) = (Vec::new(), Vec::new());
    let keep_cls = |c: usize| cfg.classes.as_ref().is_none_or(|cs| cs.contains(&(c as u32)));
    for (a, row) in scores.chunks(nc).enumerate() {
        let range = if cfg.multi_label {
            0..nc
        } else {
            let b = (1..nc).fold(0, |b, c| if row[c] > row[b] { c } else { b });
            b..b + 1
        };
        for c in range {
            if row[c] > cfg.conf && keep_cls(c) {
                cands.push(Detection { bbox: boxes[a], score: row[c], class: c as u32 });
                anchor.push(a);
            }
        }
    }
    let mut idx: Vec<usize> = (0..cands.len()).collect();
    idx.sort_by(|&a, &b| cands[b].score.total_cmp(&cands[a].score).then(a.cmp(&b)));
    idx.truncate(cfg.max_candidates);
    idx.sort();
    let anchor: Vec<_> = idx.iter().map(|&i| anchor[i]).collect();
    let cands: Vec<_> = idx.into_iter().map(|i| cands[i]).collect();
    let (b, s, c): (Vec<_>, Vec<_>, Vec<_>) = (
        cands.iter().map(|d| d.bbox).collect(),
        cands.iter().map(|d| d.score).collect(),
        cands.iter().map(|d| d.class).collect(),
    );
    let mut out: Vec<_> = naive(&b, &s, &c, cfg.iou, cfg.max_det, cfg.agnostic)
        .into_iter()
        .map(|k| {
            let mut edges = cands[k].bbox.to_array();
            if cfg.fusion != BoxFusion::None {
                let (mut acc, mut sum) = ([0f64; 4], [0f64; 4]);
                for (j, d) in cands.iter().enumerate() {
                    if !(cfg.agnostic || d.class == cands[k].class)
                        || box_iou(&cands[k].bbox, &d.bbox) < cfg.fusion_iou
                    {
                        continue;
                    }
                    let p = match (cfg.fusion, prec) {
                        (BoxFusion::Dfl, Some(p)) => p[anchor[j]],
                        _ => [1.0; 4],
                    };
                    for (e, v) in d.bbox.to_array().into_iter().enumerate() {
                        let w = d.score as f64 * p[e] as f64;
                        if w > 0.0 && v.is_finite() {
                            acc[e] += w * v as f64;
                            sum[e] += w;
                        }
                    }
                }
                for e in 0..4 {
                    if sum[e] > 0.0 {
                        edges[e] = (acc[e] / sum[e]) as f32;
                    }
                }
            }
            let score = if cfg.score == ScoreRule::None {
                cands[k].score
            } else {
                let mass: f64 = cands
                    .iter()
                    .enumerate()
                    .filter(|(j, d)| {
                        *j == k
                            || (d.class == cands[k].class
                                && box_iou(&cands[k].bbox, &d.bbox) >= CONSENSUS_IOU)
                    })
                    .map(|(_, d)| d.score as f64)
                    .sum();
                let sc = cands[k].score as f64;
                (sc * (mass / sc).min(10.0).sqrt() / 10f64.sqrt()) as f32
            };
            Detection {
                bbox: Xyxy::new(edges[0], edges[1], edges[2], edges[3]),
                score,
                class: cands[k].class,
            }
        })
        .collect();
    if cfg.score != ScoreRule::None {
        out.sort_by(|a, b| b.score.total_cmp(&a.score));
    }
    out
}

#[test]
fn post_process_and_consensus_match_naive() {
    let mut rng = Rng::new(42);
    for case in 0..40 {
        let (a, nc) = ([10, 300, 2000, 5000][case % 4], [1, 3, 20][case % 3]);
        let boxes: Vec<_> = (0..a).map(|_| rng.bbox(640.0, 4.0, 200.0)).collect();
        let scores: Vec<_> = (0..a * nc).map(|_| rng.f32().powi(4)).collect();
        let cfg = NmsConfig {
            conf: [0.001, 0.05, 0.25][case % 3],
            iou: [0.45, 0.7][case % 2],
            max_det: [300, 20][case % 2],
            max_candidates: [30_000, 500][(case / 2) % 2],
            classes: (case % 5 == 0).then(|| vec![0, 2]),
            agnostic: case % 7 == 3,
            multi_label: case % 2 == 1,
            fusion: [BoxFusion::None, BoxFusion::Vote, BoxFusion::Dfl][(case / 3) % 3],
            fusion_iou: [0.75, 0.5][(case / 4) % 2],
            score: [ScoreRule::None, ScoreRule::Consensus][(case / 5) % 2],
            ..NmsConfig::default()
        };
        let prec: Vec<[f32; 4]> = (0..a)
            .map(|_| {
                std::array::from_fn(
                    |_| if rng.below(50) == 0 { 0.0 } else { 10f32.powf(rng.f32() * 3.0 - 2.0) },
                )
            })
            .collect();
        let want = naive_post(&boxes, &scores, Some(&prec), nc, &cfg);
        assert_eq!(non_max_suppression_with(&boxes, &scores, Some(&prec), nc, &cfg), want, "case {case}");
        if cfg.fusion != BoxFusion::Dfl {
            assert_eq!(non_max_suppression(&boxes, &scores, nc, &cfg), want, "case {case}");
            if cfg.multi_label {
                let all: Vec<_> = scores
                    .chunks(nc)
                    .enumerate()
                    .flat_map(|(i, row)| {
                        let bbox = boxes[i];
                        row.iter().enumerate().map(move |(c, &s)| Detection {
                            bbox,
                            score: s,
                            class: c as u32,
                        })
                    })
                    .collect();
                assert_eq!(nms_detections(&all, &cfg), want, "case {case}: nms_detections");
            }
        }
    }
    // Consensus stays class-local under agnostic NMS & NaN boxes get no neighbours
    let ag = NmsConfig {
        conf: 0.01,
        agnostic: true,
        multi_label: true,
        score: ScoreRule::Consensus,
        ..Default::default()
    };
    let g_ag = non_max_suppression(&[Xyxy::new(0., 0., 10., 10.)], &[0.8, 0.6], 2, &ag);
    assert_eq!((g_ag.len(), g_ag[0].class, g_ag[0].score), (1, 0, (0.8f32 as f64 / 10f64.sqrt()) as f32));
    let (nan, good) = (Xyxy::new(f32::NAN, 0., 5., 10.), Xyxy::new(0., 0., 10., 10.));
    let c_cfg = NmsConfig { conf: 0.01, score: ScoreRule::Consensus, ..Default::default() };
    for (first, second) in [(nan, good), (good, nan)] {
        let dets = [
            Detection { bbox: first, score: 0.8, class: 0 },
            Detection { bbox: second, score: 0.6, class: 0 },
        ];
        let kept = nms_detections(&dets, &c_cfg);
        assert_eq!(kept.len(), 2);
        for d in kept {
            let was = dets
                .iter()
                .find(|q| q.bbox.to_array().map(f32::to_bits) == d.bbox.to_array().map(f32::to_bits))
                .unwrap();
            assert_eq!(d.score, (was.score as f64 / 10f64.sqrt()) as f32);
        }
    }
}

// ---- Frozen Python DFL fusion & dfl-repulse reference (`tests/fixtures/fusion/dfl.json`) ----

struct FusionImage<'a> {
    file: &'a str,
    boxes: Vec<Xyxy>,
    scores: Vec<f32>,
    strides: Vec<f32>,
    prec: Vec<[f32; 4]>,
    ent: Vec<f32>,
}

fn load_fusion_fixture() -> (Value, usize, usize) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/fusion/dfl.json");
    let fx: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    (fx.clone(), fx["reg_max"].as_u64().unwrap() as usize, fx["num_classes"].as_u64().unwrap() as usize)
}

fn parse_fusion_image(im: &Value, rm: usize, nc: usize) -> FusionImage<'_> {
    let strides: Vec<f32> = im["anchors"].as_array().unwrap().iter().map(|a| json_f32s(a)[2]).collect();
    let boxes: Vec<Xyxy> = im["boxes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|b| {
            let b = json_f32s(b);
            Xyxy::new(b[0], b[1], b[2], b[3])
        })
        .collect();
    let logits: Vec<Vec<f32>> = im["logits"].as_array().unwrap().iter().map(json_f32s).collect();
    let prec = logits.iter().zip(&strides).map(|(l, &st)| side_precisions(l, rm, st)).collect();
    let ent = logits.iter().map(|l| dfl_entropy(l, rm)).collect();
    let mut scores = vec![0f32; boxes.len() * nc];
    for p in im["pairs"].as_array().unwrap() {
        let p = p.as_array().unwrap();
        scores[p[0].as_u64().unwrap() as usize * nc + p[1].as_u64().unwrap() as usize] =
            p[2].as_f64().unwrap() as f32;
    }
    FusionImage { file: im["file"].as_str().unwrap(), boxes, scores, strides, prec, ent }
}

#[test]
#[allow(clippy::excessive_precision)]
fn dfl_fusion_and_repulse_match_the_python_reference() {
    let (fx, rm, nc) = load_fusion_fixture();
    let (c, f) = (&fx["cfg"], &fx["cfg"]["fuse"]);
    assert_eq!(
        (f["kind"].as_str(), f["a"].as_f64(), f["b"].as_f64(), f["eps"].as_f64(), f["excess"].as_bool()),
        (Some("var"), Some(1.0), Some(1.0), Some(0.1), Some(true))
    );
    let fuse_cfg = NmsConfig {
        conf: c["conf"].as_f64().unwrap() as f32,
        iou: c["iou"].as_f64().unwrap() as f32,
        max_det: c["max_det"].as_u64().unwrap() as usize,
        multi_label: true,
        fusion: BoxFusion::Dfl,
        fusion_iou: f["tau"].as_f64().unwrap() as f32,
        ..NmsConfig::default()
    };
    let rep_cfg = NmsConfig {
        iou: 0.75,
        max_det: 1000,
        fusion_iou: 0.75,
        score: ScoreRule::DflRepulse,
        ..fuse_cfg.clone()
    };

    #[allow(clippy::excessive_precision)]
    type DetRow = (f32, f32, f32, f32, f32, u32);
    let rep_expected: [&[DetRow]; 3] = [
        &[
            (508.3872375, 276.6311951, 632.9579468, 492.5585327, 0.973019898, 0),
            (4.3451824, 273.4728699, 132.7720947, 503.7139893, 0.972018600, 0),
            (324.9312744, 277.0073547, 396.3174133, 478.7844543, 0.970328271, 0),
            (195.9366913, 341.5190430, 248.8914948, 378.5188293, 0.440317512, 24),
            (560.6228638, 192.6216431, 640.0706787, 258.1475525, 0.340157747, 25),
            (197.0288086, 333.9904785, 331.4683533, 476.6983643, 0.314795107, 13),
            (614.0337524, 339.3630981, 639.9287109, 450.1457825, 0.248473451, 0),
            (201.5565796, 337.2600708, 329.2350464, 478.5894775, 0.219694510, 56),
            (195.8702545, 341.3739014, 248.8583984, 378.0798950, 0.182494536, 26),
            (195.7952118, 341.4703979, 250.0895386, 403.4356689, 0.108378761, 24),
            (405.4588318, 406.9896545, 477.8724670, 511.6605835, 0.094018266, 28),
            (613.3322754, 355.4914246, 638.5066528, 424.1752014, 0.083486676, 26),
            (340.8660278, 153.5316620, 399.3879089, 211.7525024, 0.063934259, 74),
            (341.9975281, 153.6253052, 399.0078430, 212.4410553, 0.058084648, 62),
            (244.1990051, 332.4130554, 315.7249756, 403.5101929, 0.050210450, 24),
            (610.2299805, 253.9573669, 639.8767700, 450.0840454, 0.039270408, 0),
            (204.3683014, 334.6593323, 335.2193909, 477.6380005, 0.029215721, 0),
            (208.4700012, 445.0100098, 321.2600098, 477.1600037, 0.022601116, 36),
            (613.2037354, 355.3684998, 638.2828979, 425.8721924, 0.022448346, 24),
            (195.7438202, 341.4328003, 250.0107117, 406.2144775, 0.019684166, 26),
            (560.1832275, 192.2819366, 639.9777832, 295.4413147, 0.017866151, 25),
            (612.4833984, 342.8845825, 639.6206665, 448.6596069, 0.015973492, 26),
            (239.1100006, 332.7300110, 329.8999939, 410.8500061, 0.008051805, 24),
            (611.0300293, 338.8200073, 636.7600098, 423.6700134, 0.005387030, 26),
            (609.9498901, 213.7965088, 639.9055786, 448.4272461, 0.005015565, 0),
            (195.3192902, 341.1908569, 250.8391418, 412.6004944, 0.002850828, 24),
            (204.9102478, 347.5767517, 325.6566162, 478.4989929, 0.002102235, 56),
            (342.4243774, 154.3614044, 399.2331848, 210.4182587, 0.000492255, 74),
        ],
        &[
            (5.5376320, 377.0771790, 146.4838867, 458.7733459, 0.915931642, 71),
            (412.4145203, 335.0265198, 494.6354675, 544.2676392, 0.887071609, 61),
            (412.0383911, 276.4487000, 434.3331604, 302.6594543, 0.257374287, 41),
            (410.8568420, 302.4238586, 517.3116455, 544.2573242, 0.204996228, 61),
            (434.2158508, 275.6415710, 459.9141541, 302.8966980, 0.064020969, 41),
            (170.6542358, 417.9700928, 297.7208252, 516.1129150, 0.056798011, 71),
            (3.9337161, 376.4734192, 150.3435059, 566.6389771, 0.052918296, 71),
            (246.6100006, 64.7651749, 266.1454773, 88.3590393, 0.027687110, 39),
            (600.7199707, 410.1199951, 621.5000000, 432.9599915, 0.015118836, 41),
            (573.8900146, 353.6199951, 616.8099976, 427.6099854, 0.013223280, 41),
            (409.5605164, 243.0462036, 527.7831421, 545.2243042, 0.008149276, 61),
        ],
        &[
            (293.2990417, 472.8362732, 396.9448547, 522.9143677, 0.417168260, 61),
            (452.1244202, 417.5357971, 531.7926636, 584.2854614, 0.396679282, 61),
            (449.1851501, 417.4895020, 531.1779785, 513.5562134, 0.205618501, 61),
            (461.3136597, 479.7970276, 532.1689453, 584.9437256, 0.202997029, 61),
            (189.2500153, 216.5764465, 304.1752014, 568.0764160, 0.158786088, 61),
            (189.6020355, 217.7227936, 396.4281616, 562.2718506, 0.107072569, 61),
            (171.1305542, 24.4086647, 292.6241150, 579.2158813, 0.097487710, 61),
            (173.6510773, 24.9437504, 262.7403259, 291.4940186, 0.049355850, 61),
            (188.5467377, 242.1905975, 263.7703552, 290.2644348, 0.029484289, 45),
            (294.8999939, 471.8699951, 396.8999939, 523.4799805, 0.025859917, 71),
            (244.6435394, 223.5466156, 396.6704102, 530.2377319, 0.023838885, 61),
            (251.8600006, 212.4100037, 308.2999878, 479.0700073, 0.012472454, 61),
            (172.9654999, 25.9724083, 308.0517578, 573.0411377, 0.002671542, 61),
        ],
    ];

    let (mut moved, mut kept) = (0, 0);
    for (im, rep_want) in fx["images"].as_array().unwrap().iter().zip(rep_expected) {
        let data = parse_fusion_image(im, rm, nc);
        let want: Vec<_> = im["expected"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| {
                let e = json_f32s(e);
                Detection { bbox: Xyxy::new(e[0], e[1], e[2], e[3]), score: e[4], class: e[5] as u32 }
            })
            .collect();
        let got = non_max_suppression_with(&data.boxes, &data.scores, Some(&data.prec), nc, &fuse_cfg);
        let plain = non_max_suppression(
            &data.boxes,
            &data.scores,
            nc,
            &NmsConfig { fusion: BoxFusion::None, ..fuse_cfg.clone() },
        );
        assert_eq!((got.len(), plain.len()), (want.len(), want.len()), "{}", data.file);
        for ((g, w), p) in got.iter().zip(&want).zip(&plain) {
            assert_eq!((g.score, g.class), (w.score, w.class), "{}", data.file);
            assert!(
                g.bbox.to_array().into_iter().zip(w.bbox.to_array()).all(|(x, y)| (x - y).abs() <= 5e-4),
                "{}",
                data.file
            );
            moved += usize::from(g.bbox != p.bbox);
        }
        kept += got.len();

        let dfl = DflInputs {
            precision: Some(&data.prec),
            entropy: Some(&data.ent),
            strides: Some(&data.strides),
            ..Default::default()
        };
        let got_rep = non_max_suppression_with_inputs(&data.boxes, &data.scores, dfl, nc, &rep_cfg);
        assert_eq!(got_rep.len(), rep_want.len(), "{}", data.file);
        for (i, (g, &(x1, y1, x2, y2, sc, cls))) in got_rep.iter().zip(rep_want).enumerate() {
            assert!(g.class == cls && (g.score - sc).abs() <= 1e-6, "{}[{i}]", data.file);
            assert!(
                g.bbox.to_array().into_iter().zip([x1, y1, x2, y2]).all(|(x, y)| (x - y).abs() <= 5e-4),
                "{}[{i}]",
                data.file
            );
        }
    }
    assert!(kept >= 40 && moved * 2 > kept);
}
