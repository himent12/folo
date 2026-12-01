//! Matrix-NMS (Wang et al. 2020, SOLOv2): single upper-triangular sweep in `O(m)` memory with exact `f64` IoU.

use crate::boxes::{Xyxy, iou_f64};

use super::kernel::batched_decay_nms;

/// Matrix-NMS (Wang et al. 2020) over `boxes` and `scores` (not required to be pre-sorted).
///
/// - `sigma == None`: Linear Matrix-NMS; `sigma == Some(s)`: Gaussian Matrix-NMS.
///
/// # Panics
/// If `boxes.len() != scores.len()`, or `sigma` is `Some(s)` with `!s.is_finite() || s <= 0.0`.
pub fn matrix_nms_sorted(
    boxes: &[Xyxy],
    scores: &[f32],
    score_thr: f32,
    sigma: Option<f32>,
    limit: usize,
) -> Vec<(usize, f32)> {
    matrix_nms_sorted_inner(boxes, scores, |_| score_thr, false, sigma, limit)
}

fn matrix_nms_sorted_inner(
    boxes: &[Xyxy],
    scores: &[f32],
    score_thr_of: impl Fn(usize) -> f32,
    inclusive: bool,
    sigma: Option<f32>,
    limit: usize,
) -> Vec<(usize, f32)> {
    assert_eq!(boxes.len(), scores.len(), "matrix_nms_sorted: boxes/scores length mismatch");
    if let Some(s) = sigma {
        assert!(s.is_finite() && s > 0.0, "matrix_nms_sorted: sigma must be finite and > 0, got {s}");
    }
    if boxes.is_empty() || limit == 0 {
        return Vec::new();
    }
    let passes = |s: f32, thr: f32| if inclusive { s >= thr } else { s > thr };
    let mut order: Vec<usize> =
        (0..boxes.len()).filter(|&i| scores[i].is_finite() && passes(scores[i], score_thr_of(i))).collect();
    if order.is_empty() {
        return Vec::new();
    }
    order.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));

    let m = order.len();
    let sorted_boxes: Vec<Xyxy> = order.iter().map(|&i| boxes[i]).collect();
    let (mut max_iou_above, mut min_decay) = (vec![0.0f64; m], vec![1.0f64; m]);
    let sigma64 = sigma.map(|s| s as f64);

    for i in 0..m {
        let (m_i, bi) = (max_iou_above[i], &sorted_boxes[i]);
        let inv_one_minus_mi = if sigma64.is_none() && m_i < 1.0 { 1.0 / (1.0 - m_i) } else { 0.0 };
        for j in (i + 1)..m {
            let ov = iou_f64(bi, &sorted_boxes[j]);
            max_iou_above[j] = max_iou_above[j].max(ov);
            if ov > m_i {
                let d = match sigma64 {
                    Some(s) => (-(ov * ov - m_i * m_i) / s).exp(),
                    None => (1.0 - ov) * inv_one_minus_mi,
                };
                min_decay[j] = min_decay[j].min(d);
            }
        }
    }

    let mut kept = Vec::with_capacity(m.min(limit));
    for (pos, &orig_idx) in order.iter().enumerate() {
        let s = scores[orig_idx];
        let decayed = if s > 0.0 { (s as f64 * min_decay[pos]) as f32 } else { s };
        if passes(decayed, score_thr_of(orig_idx)) {
            kept.push((orig_idx, decayed));
        }
    }
    kept.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    kept.truncate(limit);
    kept
}

#[allow(clippy::too_many_arguments)]
pub(super) fn batched_matrix_nms_with_thr(
    boxes: &[Xyxy],
    scores: &[f32],
    classes: &[u32],
    score_thr_for: &(dyn Fn(u32) -> f32 + Sync),
    inclusive: bool,
    sigma: Option<f32>,
    max_det: usize,
    agnostic: bool,
) -> Vec<(usize, f32)> {
    batched_decay_nms(
        "batched_matrix_nms",
        boxes,
        scores,
        classes,
        score_thr_for,
        sigma,
        max_det,
        agnostic,
        |b, s, thr_of| matrix_nms_sorted_inner(b, s, thr_of, inclusive, sigma, max_det),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nms::{Detection, NmsConfig, NmsKind, batched_nms_with_kind, nms_detections};
    use std::collections::HashMap;

    #[test]
    fn matrix_nms_matches_exact_formula_and_compensation_branches() {
        let boxes = [
            Xyxy::new(0.0, 0.0, 10.0, 10.0),
            Xyxy::new(1.0, 0.0, 11.0, 10.0),
            Xyxy::new(7.0, 0.0, 17.0, 10.0),
        ];
        let (iou01, iou02, iou12) =
            (iou_f64(&boxes[0], &boxes[1]), iou_f64(&boxes[0], &boxes[2]), iou_f64(&boxes[1], &boxes[2]));
        assert!(iou01 > iou12 && iou02 > 0.0 && iou12 > 0.0);

        let lin = matrix_nms_sorted(&boxes, &[0.9, 0.8, 0.7], 0.0, None, 10);
        assert_eq!((lin.len(), lin[0].0, lin[1].0, lin[2].0), (3, 0, 2, 1));
        assert!((lin[0].1 - 0.9).abs() < 1e-6);
        assert!((lin[1].1 - (0.7 * (1.0 - iou02)) as f32).abs() < 1e-6);
        assert!((lin[2].1 - (0.8 * (1.0 - iou01)) as f32).abs() < 1e-6);

        let gau: HashMap<usize, f32> =
            matrix_nms_sorted(&boxes, &[0.9, 0.8, 0.7], 0.0, Some(0.5), 10).into_iter().collect();
        assert!((gau[&0] - 0.9).abs() < 1e-6);
        assert!((gau[&1] - (0.8 * (-(iou01 * iou01) / 0.5).exp()) as f32).abs() < 1e-6);
        assert!((gau[&2] - (0.7 * (-(iou02 * iou02) / 0.5).exp()) as f32).abs() < 1e-6);

        let c = [
            Xyxy::new(0.0, 0.0, 10.0, 10.0),
            Xyxy::new(6.0, 0.0, 16.0, 10.0),
            Xyxy::new(8.0, 0.0, 18.0, 10.0),
        ];
        let map_l: HashMap<usize, f32> =
            matrix_nms_sorted(&c, &[0.9, 0.8, 0.7], 0.0, None, 10).into_iter().collect();
        assert!((map_l[&2] - (0.7 * ((1.0 - 2.0 / 3.0) / 0.75)) as f32).abs() < 1e-6);
        let map_g: HashMap<usize, f32> =
            matrix_nms_sorted(&c, &[0.9, 0.8, 0.7], 0.0, Some(0.5), 10).into_iter().collect();
        let want_g = (0.7 * (-((2.0f64 / 3.0).powi(2) - 0.25f64.powi(2)) / 0.5).exp()) as f32;
        assert!((map_g[&2] - want_g).abs() < 1e-6);
    }

    #[test]
    fn matrix_nms_duplicates_inf_scores_and_near_identical_f64_precision() {
        let b = Xyxy::new(10.0, 10.0, 30.0, 30.0);
        assert_eq!(matrix_nms_sorted(&[b, b, b], &[0.9, 0.8, 0.7], 0.0, None, 10), vec![(0, 0.9)]);
        let gau = matrix_nms_sorted(&[b, b, b], &[0.9, 0.8, 0.7], 0.0, Some(0.5), 10);
        let d = (-2.0f64).exp();
        assert!(
            gau.len() == 3
                && (gau[0].1 - 0.9).abs() < 1e-6
                && (gau[1].1 - (0.8 * d) as f32).abs() < 1e-6
                && (gau[2].1 - (0.7 * d) as f32).abs() < 1e-6
        );

        assert_eq!(matrix_nms_sorted(&[b, b], &[f32::INFINITY, 0.8], 0.25, None, 10), vec![(1, 0.8)]);
        let kept_inf = nms_detections(
            &[
                Detection { bbox: b, score: f32::INFINITY, class: 0 },
                Detection { bbox: b, score: 0.8, class: 0 },
            ],
            &NmsConfig {
                conf: 0.25,
                max_candidates: 1,
                nms_kind: NmsKind::MatrixLinear,
                ..NmsConfig::default()
            },
        );
        assert!(kept_inf.len() == 1 && kept_inf[0].score == 0.8);

        let near = matrix_nms_sorted(
            &[Xyxy::new(0.0, 0.0, 1.0, 1.0), Xyxy::new(1e-8, 0.0, 1.0, 1.0)],
            &[0.9, 0.8],
            0.0,
            None,
            10,
        );
        assert!(near.len() == 2 && (near[1].1 - 8e-9).abs() < 1e-9);

        let messy = [
            Xyxy::new(0.0, 0.0, 10.0, 10.0),
            Xyxy::new(f32::NAN, 0.0, 10.0, 10.0),
            Xyxy::new(5.0, 5.0, 5.0, 5.0),
            Xyxy::new(20.0, 20.0, 10.0, 10.0),
        ];
        let out = matrix_nms_sorted(&messy, &[0.9, 0.8, f32::NAN, 0.6], 0.0, None, 10);
        assert!(out.len() == 3 && out.iter().all(|(_, s)| s.is_finite() && *s > 0.0));

        let dets = [Detection { bbox: b, score: 0.9, class: 0 }, Detection { bbox: b, score: 0.8, class: 1 }];
        let cfg = NmsConfig { conf: 0.1, nms_kind: NmsKind::MatrixLinear, ..NmsConfig::default() };
        assert_eq!(nms_detections(&dets, &cfg).len(), 2);
        assert_eq!(nms_detections(&dets, &NmsConfig { agnostic: true, ..cfg }).len(), 1);

        for kind in [NmsKind::MatrixLinear, NmsKind::MatrixGaussian { sigma: 0.35 }] {
            let c = NmsConfig { nms_kind: kind, ..NmsConfig::default() };
            assert_eq!(serde_json::from_str::<NmsConfig>(&serde_json::to_string(&c).unwrap()).unwrap(), c);
            let res = batched_nms_with_kind(&[b, b], &[0.9, 0.8], &[0, 0], 0.5, 0.0, 10, false, kind);
            assert!(!res.is_empty() && res.iter().all(|(_, s)| s.is_finite()));
        }
    }
}
