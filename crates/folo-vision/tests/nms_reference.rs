//! NMS against a naive O(n²) greedy reference on seeded random boxes.

mod common;

use common::Rng;
use folo_vision::boxes::box_iou;
use folo_vision::fusion::{BoxFusion, CONSENSUS_IOU, ScoreRule};
use folo_vision::nms::{batched_nms, nms_detections, non_max_suppression, non_max_suppression_with};
use folo_vision::{Detection, NmsConfig, Xyxy};

/// Textbook greedy NMS: visit by (score desc, index asc), keep a box unless a kept box of the same class (any class
/// when agnostic) overlaps it with IoU > thr; then the first `max_det`.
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
    let boxes = (0..n).map(|_| rng.bbox(640.0, 4.0, 160.0)).collect();
    let scores = (0..n)
        .map(|_| {
            let s = rng.f32();
            if quantise { (s * 20.0).floor() / 20.0 } else { s } // coarse scores exercise tie-breaks
        })
        .collect();
    let classes = (0..n).map(|_| rng.below(nc) as u32).collect();
    (boxes, scores, classes)
}

#[test]
fn batched_nms_matches_naive() {
    let mut rng = Rng::new(0xF010);
    for case in 0..300 {
        let n = rng.below([8, 64, 600, 2500][case % 4]);
        let nc = 1 + rng.below(6);
        let (boxes, scores, classes) = random_case(&mut rng, n, nc, case % 3 == 0);
        let (thr, max_det, agnostic) = (
            [0.0, 0.3, 0.45, 0.5, 0.7, 0.9, 1.0][case % 7],
            [1, 5, 50, 300, usize::MAX][case % 5],
            case % 6 == 1,
        );
        assert_eq!(
            batched_nms(&boxes, &scores, &classes, thr, max_det, agnostic),
            naive(&boxes, &scores, &classes, thr, max_det, agnostic),
            "case {case}: n={n} nc={nc} thr={thr} max_det={max_det} agnostic={agnostic}"
        );
    }
}

#[test]
fn large_bucket_parallel_suppression_matches_naive() {
    let mut rng = Rng::new(7);
    let (boxes, scores, _) = random_case(&mut rng, 20_000, 1, false);
    let classes = vec![0u32; boxes.len()];
    for (thr, max_det) in [(0.5, 300), (0.7, usize::MAX)] {
        assert_eq!(
            batched_nms(&boxes, &scores, &classes, thr, max_det, false),
            naive(&boxes, &scores, &classes, thr, max_det, false)
        );
    }
}

/// Independent reference for full post-processing: candidate selection + cap + naive NMS + box fusion + consensus.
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
        if cfg.multi_label {
            for (c, &s) in row.iter().enumerate() {
                if s > cfg.conf && keep_cls(c) {
                    cands.push(Detection { bbox: boxes[a], score: s, class: c as u32 });
                    anchor.push(a);
                }
            }
        } else {
            let best = (1..nc).fold(0, |b, c| if row[c] > row[b] { c } else { b });
            if row[best] > cfg.conf && keep_cls(best) {
                cands.push(Detection { bbox: boxes[a], score: row[best], class: best as u32 });
                anchor.push(a);
            }
        }
    }
    let mut idx: Vec<usize> = (0..cands.len()).collect();
    idx.sort_by(|&a, &b| cands[b].score.total_cmp(&cands[a].score).then(a.cmp(&b)));
    idx.truncate(cfg.max_candidates);
    idx.sort();
    let anchor: Vec<usize> = idx.iter().map(|&i| anchor[i]).collect();
    let cands: Vec<Detection> = idx.into_iter().map(|i| cands[i]).collect();
    let (b, s, c): (Vec<_>, Vec<_>, Vec<_>) = (
        cands.iter().map(|d| d.bbox).collect(),
        cands.iter().map(|d| d.score).collect(),
        cands.iter().map(|d| d.class).collect(),
    );
    let kept = naive(&b, &s, &c, cfg.iou, cfg.max_det, cfg.agnostic);
    let mut out: Vec<Detection> = kept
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
fn post_process_matches_naive() {
    let mut rng = Rng::new(42);
    for case in 0..40 {
        let (a, nc) = ([10, 300, 2000, 5000][case % 4], [1, 3, 20][case % 3]);
        let boxes: Vec<Xyxy> = (0..a).map(|_| rng.bbox(640.0, 4.0, 200.0)).collect();
        let scores: Vec<f32> = (0..a * nc).map(|_| rng.f32().powi(4)).collect();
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
        if cfg.fusion == BoxFusion::Dfl {
            continue;
        }
        assert_eq!(non_max_suppression(&boxes, &scores, nc, &cfg), want, "case {case}: without prec");
        if cfg.multi_label {
            let all: Vec<Detection> = scores
                .chunks(nc)
                .enumerate()
                .flat_map(|(i, row)| {
                    let bbox = boxes[i];
                    row.iter().enumerate().map(move |(c, &s)| Detection { bbox, score: s, class: c as u32 })
                })
                .collect();
            assert_eq!(nms_detections(&all, &cfg), want, "case {case}: nms_detections");
        }
    }
}

#[test]
fn consensus_changes_only_the_scores() {
    let key = |d: &Detection| (d.bbox.to_array().map(f32::to_bits), d.class);
    let mut rng = Rng::new(0xC05E);
    let mut changed = 0;
    for case in 0..24 {
        let (a, nc) = ([300, 2000][case % 2], [1, 5][(case / 2) % 2]);
        let boxes: Vec<Xyxy> = (0..a).map(|_| rng.bbox(160.0, 30.0, 60.0)).collect();
        let scores: Vec<f32> = (0..a * nc).map(|_| rng.f32().powi(3)).collect();
        let off = NmsConfig {
            conf: 0.01,
            multi_label: case % 3 == 0,
            agnostic: case % 5 == 4,
            fusion: [BoxFusion::None, BoxFusion::Vote][case % 2],
            ..NmsConfig::default()
        };
        let plain = non_max_suppression(&boxes, &scores, nc, &off);
        assert_eq!(plain, naive_post(&boxes, &scores, None, nc, &off), "case {case}: off");
        let got = non_max_suppression(&boxes, &scores, nc, &NmsConfig { score: ScoreRule::Consensus, ..off });
        let (mut p, mut g): (Vec<_>, Vec<_>) =
            (plain.iter().map(key).collect(), got.iter().map(key).collect());
        p.sort_unstable();
        g.sort_unstable();
        assert_eq!(p, g, "case {case}: same boxes & classes");
        assert!(got.windows(2).all(|w| w[0].score >= w[1].score), "case {case}: sorted");
        for d in &got {
            let was = plain.iter().find(|q| key(q) == key(d)).unwrap().score;
            assert!(
                d.score <= was && d.score as f64 >= was as f64 / 10f64.sqrt() * (1.0 - 1e-6),
                "case {case}"
            );
            changed += usize::from(d.score != was);
        }
    }
    assert!(changed > 100, "only {changed} scores moved");
}

#[test]
fn consensus_stays_in_the_class_under_agnostic_nms() {
    let cfg = NmsConfig {
        conf: 0.01,
        agnostic: true,
        multi_label: true,
        score: ScoreRule::Consensus,
        ..NmsConfig::default()
    };
    let got = non_max_suppression(&[Xyxy::new(0.0, 0.0, 10.0, 10.0)], &[0.8, 0.6], 2, &cfg);
    assert_eq!(got.len(), 1);
    assert_eq!((got[0].class, got[0].score), (0, (0.8f32 as f64 / 10f64.sqrt()) as f32));
}

#[test]
fn consensus_gives_a_nan_box_no_neighbours() {
    let (nan, good) = (Xyxy::new(f32::NAN, 0.0, 5.0, 10.0), Xyxy::new(0.0, 0.0, 10.0, 10.0));
    let cfg = NmsConfig { conf: 0.01, score: ScoreRule::Consensus, ..NmsConfig::default() };
    for (first, second) in [(nan, good), (good, nan)] {
        let dets = [
            Detection { bbox: first, score: 0.8, class: 0 },
            Detection { bbox: second, score: 0.6, class: 0 },
        ];
        let got = nms_detections(&dets, &cfg);
        assert!(!got.is_empty());
        for d in &got {
            let was = dets
                .iter()
                .find(|q| q.bbox.to_array().map(f32::to_bits) == d.bbox.to_array().map(f32::to_bits));
            assert_eq!(d.score, (was.unwrap().score as f64 / 10f64.sqrt()) as f32, "{d:?}");
        }
    }
}
