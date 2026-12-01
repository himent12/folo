//! One-to-one (NMS-free) top-k post-processing (docs/MODEL.md §6.6).

use crate::boxes::Xyxy;
use crate::nms::{Candidate, Detection, NmsConfig, class_allowed};

fn by_score<K: Ord>(a: &(f32, K), b: &(f32, K)) -> std::cmp::Ordering {
    b.0.total_cmp(&a.0).then(a.1.cmp(&b.1))
}

fn top_sorted<K: Ord + Copy>(v: &mut Vec<(f32, K)>, k: usize) {
    if v.len() > k {
        if k == 0 {
            v.clear();
            return;
        }
        v.select_nth_unstable_by(k - 1, by_score);
        v.truncate(k);
    }
    v.sort_unstable_by(by_score);
}

/// Post-process of the one-to-one (NMS-free) head for one image (docs/MODEL.md §6.6).
///
/// # Panics
/// If `scores.len() != boxes.len() * num_classes`, or there are more than `u32::MAX` anchors.
pub fn topk_detections(
    boxes: &[Xyxy],
    scores: &[f32],
    num_classes: usize,
    cfg: &NmsConfig,
) -> Vec<Detection> {
    assert_eq!(scores.len(), boxes.len() * num_classes, "topk_detections: scores must be [A, num_classes]");
    assert!(boxes.len() <= u32::MAX as usize, "topk_detections: too many anchors");
    if num_classes == 0 || boxes.is_empty() {
        return Vec::new();
    }
    let (k, min_conf) = (cfg.max_det.min(boxes.len()), cfg.min_conf());
    let mut anchors: Vec<(f32, (u32, u32))> = scores
        .chunks_exact(num_classes)
        .enumerate()
        .filter_map(|(a, row)| {
            let (mut bc, mut bs) = (0usize, row[0]);
            for (c, &s) in row.iter().enumerate().skip(1) {
                if s > bs {
                    (bc, bs) = (c, s);
                }
            }
            cfg.score_passes(bs, min_conf).then_some((bs, (a as u32, bc as u32)))
        })
        .collect();
    top_sorted(&mut anchors, k);
    let dets: Vec<Detection> = if cfg.multi_label {
        let mut pairs: Vec<(f32, (u32, u32))> = anchors
            .iter()
            .enumerate()
            .flat_map(|(rank, &(_, (a, _)))| {
                scores[a as usize * num_classes..(a as usize + 1) * num_classes]
                    .iter()
                    .enumerate()
                    .filter(|&(_, &s)| cfg.score_passes(s, min_conf))
                    .map(move |(c, &s)| (s, (rank as u32, c as u32)))
            })
            .collect();
        top_sorted(&mut pairs, k);
        pairs
            .into_iter()
            .map(|(s, (r, c))| Detection {
                bbox: boxes[anchors[r as usize].1.0 as usize],
                score: s,
                class: c,
            })
            .collect()
    } else {
        anchors.iter().map(|&(s, (a, c))| Detection { bbox: boxes[a as usize], score: s, class: c }).collect()
    };
    dets.into_iter()
        .filter(|d| cfg.score_passes(d.score, cfg.conf_for_class(d.class)) && class_allowed(cfg, d.class))
        .collect()
}

/// [`topk_detections`] single-label from pre-extracted [`Candidate`]s.
pub fn topk_candidates(cands: &[Candidate], cfg: &NmsConfig) -> Vec<Detection> {
    assert!(cands.len() <= u32::MAX as usize, "topk_candidates: too many candidates");
    let min_conf = cfg.min_conf();
    let mut ranked: Vec<(f32, (u32, u32))> = cands
        .iter()
        .enumerate()
        .filter(|(_, c)| cfg.score_passes(c.score, min_conf))
        .map(|(i, c)| (c.score, (c.anchor, i as u32)))
        .collect();
    top_sorted(&mut ranked, cfg.max_det);
    ranked
        .into_iter()
        .map(|(_, (_, i))| cands[i as usize])
        .map(|c| Detection { bbox: c.bbox, score: c.score, class: c.class })
        .filter(|d| cfg.score_passes(d.score, cfg.conf_for_class(d.class)) && class_allowed(cfg, d.class))
        .collect()
}
