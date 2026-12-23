//! Per-image error diagnosis ([`ImageDiagnostics`], [`diagnose_image`], [`worst_images`]),
//! F1-optimal confidence threshold calibration ([`ThresholdCalibration`], [`OperatingPoint`],
//! [`ClassThreshold`]), tiny-object evaluation metrics ([`TinyEvaluator`], [`TinyEvalConfig`],
//! [`TinyEvalReport`]), and task-aligned assignment / pre-NMS head diagnostics
//! ([`AssignDiagAccumulator`], [`AssignDiagConfig`], [`AssignDiagReport`]).

pub mod assign_diag;
mod thresholds;
pub mod tiny;

pub use assign_diag::{
    AssignClassDiag, AssignDiagAccumulator, AssignDiagConfig, AssignDiagReport, AssignGroupDiag,
    AssignSizeBucketDiag, PreNmsClassScores, dfl_ceiling_iou,
};
pub use thresholds::{ClassThreshold, OperatingPoint, ThresholdCalibration, validate_per_class_conf};
pub use tiny::{
    DEFAULT_SIZE_EDGES_PX, DistSummary, SIZE_BUCKET_NAMES, SizeBucketReport, TinyClassReport, TinyEvalConfig,
    TinyEvalReport, TinyEvaluator, nwd_f64,
};

use serde::{Deserialize, Serialize};

use crate::boxes::iou_f64;
use crate::metrics::{Truth, outside_coco_area};
use crate::nms::Detection;

/// Per-image detection error breakdown (`num_truths == tp + fn_count`, `num_preds == tp + fp`,
/// `fp == localization_errors + class_confusions + duplicate_errors + background_fp`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ImageDiagnostics {
    /// Zero-based image index in the evaluator's insertion order.
    pub image_index: u64,
    /// Optional caller-supplied identifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_id: Option<String>,
    /// Regular ground-truth boxes evaluated in this image.
    pub num_truths: u32,
    /// Non-ignored predictions evaluated in this image.
    pub num_preds: u32,
    /// True positives.
    pub tp: u32,
    /// Total false positives.
    pub fp: u32,
    /// False negatives (`num_truths - tp`).
    pub fn_count: u32,
    /// Same-class false positives with `bg_iou <= IoU < tp_iou`.
    pub localization_errors: u32,
    /// False positives overlapping a different-class ground truth.
    pub class_confusions: u32,
    /// False positives overlapping an already-matched same-class ground truth at `IoU >= tp_iou`.
    pub duplicate_errors: u32,
    /// False positives overlapping no ground truth at `IoU > 0 && IoU >= bg_iou`.
    pub background_fp: u32,
    /// Per-image F1 score (`1.0` when there are zero truths and zero FPs).
    pub f1: f32,
    /// Mean IoU across matched true positives (`0.0` when `tp == 0`).
    pub mean_tp_iou: f32,
}

impl ImageDiagnostics {
    /// Total detection errors on this image (`fp + fn_count`).
    #[inline]
    pub fn total_errors(&self) -> u32 {
        self.fp.saturating_add(self.fn_count)
    }

    /// Per-image precision (`1.0` when `tp + fp == 0 && fn_count == 0`, else `0.0`).
    #[inline]
    pub fn precision(&self) -> f32 {
        ratio_or_unit(self.tp, self.tp as u64 + self.fp as u64, self.fn_count == 0)
    }

    /// Per-image recall (`1.0` when `num_truths == 0 && fp == 0`, else `0.0`).
    #[inline]
    pub fn recall(&self) -> f32 {
        ratio_or_unit(self.tp, self.num_truths as u64, self.fp == 0)
    }
}

#[inline]
fn ratio_or_unit(num: u32, denom: u64, empty_ok: bool) -> f32 {
    if denom > 0 {
        (num as f64 / denom as f64) as f32
    } else if empty_ok {
        1.0
    } else {
        0.0
    }
}

#[inline]
pub(crate) fn normalize_diag_thresholds(conf: f32, tp_iou: f32, bg_iou: f32) -> (f32, f32, f32) {
    let conf = if conf.is_finite() { conf } else { 0.25 };
    let tp_iou = if tp_iou.is_finite() { tp_iou.clamp(0.0, 1.0) } else { 0.50 };
    let bg_iou = if bg_iou.is_finite() { bg_iou.clamp(0.0, tp_iou) } else { 0.10f32.min(tp_iou) };
    (conf, tp_iou, bg_iou)
}

/// Diagnose one image's predictions against its ground-truth boxes into conservation-preserving buckets.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_image(
    image_index: u64,
    image_id: Option<String>,
    preds: &[Detection],
    truths: &[Truth],
    conf_thresh: f32,
    tp_iou: f32,
    bg_iou: f32,
    coco_compatible: bool,
) -> ImageDiagnostics {
    let (conf_thr, tp_f32, bg_f32) = normalize_diag_thresholds(conf_thresh, tp_iou, bg_iou);
    let (tp_thr, bg_thr) = (tp_f32 as f64, bg_f32 as f64);

    let (mut regular_truths, mut ignored_truths) = (Vec::with_capacity(truths.len()), Vec::new());
    for t in truths {
        if coco_compatible && outside_coco_area(&t.bbox) {
            ignored_truths.push(t);
        } else {
            regular_truths.push(t);
        }
    }

    let mut eval_preds: Vec<&Detection> =
        preds.iter().filter(|p| p.score.is_finite() && p.score >= conf_thr).collect();
    eval_preds.sort_unstable_by(|a, b| Detection::cmp_desc(a, b));

    let (mut reg_matched, mut ign_matched) =
        (vec![false; regular_truths.len()], vec![false; ignored_truths.len()]);
    let (mut tp, mut fp, mut loc, mut cls_conf, mut dup, mut bg_fp) = (0u32, 0u32, 0u32, 0u32, 0u32, 0u32);
    let mut tp_iou_sum = 0.0f64;

    for p in &eval_preds {
        let (mut best_unm, mut best_unm_idx, mut best_same, mut best_other) =
            (-1.0f64, usize::MAX, -1.0f64, -1.0f64);
        for (gi, g) in regular_truths.iter().enumerate() {
            let v = iou_f64(&p.bbox, &g.bbox);
            if v <= 0.0 {
                continue;
            }
            if g.class == p.class {
                best_same = best_same.max(v);
                if !reg_matched[gi] && v >= tp_thr && v > best_unm {
                    (best_unm, best_unm_idx) = (v, gi);
                }
            } else {
                best_other = best_other.max(v);
            }
        }
        if best_unm_idx != usize::MAX {
            reg_matched[best_unm_idx] = true;
            tp += 1;
            tp_iou_sum += best_unm;
            continue;
        }
        if coco_compatible {
            let best_ign = ignored_truths
                .iter()
                .enumerate()
                .filter(|&(gi, g)| !ign_matched[gi] && g.class == p.class)
                .filter_map(|(gi, g)| {
                    let v = iou_f64(&p.bbox, &g.bbox);
                    (v > 0.0 && v >= tp_thr).then_some((gi, v))
                })
                .fold(None, |acc: Option<(usize, f64)>, (gi, v)| match acc {
                    Some((_, bv)) if v <= bv => acc,
                    _ => Some((gi, v)),
                });
            if let Some((gi, _)) = best_ign {
                ign_matched[gi] = true;
                continue;
            }
            if outside_coco_area(&p.bbox) {
                continue;
            }
        }
        fp += 1;
        if best_same >= tp_thr {
            dup += 1;
        } else if best_other >= tp_thr {
            cls_conf += 1;
        } else if best_same >= bg_thr {
            loc += 1;
        } else if best_other >= bg_thr {
            cls_conf += 1;
        } else {
            bg_fp += 1;
        }
    }

    let num_truths = regular_truths.len() as u32;
    let fn_count = num_truths.saturating_sub(tp);
    let denom = 2 * tp as u64 + fp as u64 + fn_count as u64;
    ImageDiagnostics {
        image_index,
        image_id,
        num_truths,
        num_preds: tp + fp,
        tp,
        fp,
        fn_count,
        localization_errors: loc,
        class_confusions: cls_conf,
        duplicate_errors: dup,
        background_fp: bg_fp,
        f1: if denom > 0 { (2.0 * tp as f64 / denom as f64) as f32 } else { 1.0 },
        mean_tp_iou: if tp > 0 { (tp_iou_sum / tp as f64) as f32 } else { 0.0 },
    }
}

/// Return up to `top_k` failing images (`fp + fn_count > 0`) ranked worst-first.
pub fn worst_images(diags: &[ImageDiagnostics], top_k: usize) -> Vec<&ImageDiagnostics> {
    if top_k == 0 {
        return Vec::new();
    }
    let mut failing: Vec<&ImageDiagnostics> = diags.iter().filter(|d| d.total_errors() > 0).collect();
    failing.sort_unstable_by(|a, b| {
        b.total_errors()
            .cmp(&a.total_errors())
            .then_with(|| a.f1.total_cmp(&b.f1))
            .then_with(|| b.fn_count.cmp(&a.fn_count))
            .then_with(|| b.fp.cmp(&a.fp))
            .then_with(|| a.mean_tp_iou.total_cmp(&b.mean_tp_iou))
            .then_with(|| a.image_index.cmp(&b.image_index))
    });
    failing.truncate(top_k);
    failing
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boxes::Xyxy;

    fn det(x1: f32, y1: f32, x2: f32, y2: f32, score: f32, class: u32) -> Detection {
        Detection { bbox: Xyxy::new(x1, y1, x2, y2), score, class }
    }
    fn gt(x1: f32, y1: f32, x2: f32, y2: f32, class: u32) -> Truth {
        Truth { bbox: Xyxy::new(x1, y1, x2, y2), class }
    }

    #[test]
    fn diagnose_partitions_errors_malformed_coco_and_worst_images() {
        let diag = |idx, id: Option<&str>, p: &[Detection], g: &[Truth], coco| {
            diagnose_image(idx, id.map(str::to_string), p, g, 0.25, 0.5, 0.1, coco)
        };
        let truths = [
            gt(0., 0., 100., 100., 0),
            gt(200., 0., 300., 100., 0),
            gt(400., 0., 500., 100., 1),
            gt(600., 0., 700., 100., 2),
        ];
        let preds = [
            det(0., 0., 100., 100., 0.95, 0),
            det(2., 2., 98., 98., 0.80, 0),
            det(250., 0., 350., 100., 0.70, 0),
            det(400., 0., 500., 100., 0.85, 2),
            det(800., 800., 850., 850., 0.60, 1),
            det(600., 0., 700., 100., 0.10, 2),
            det(0., 0., 10., 10., f32::NAN, 0),
        ];
        let d = diag(0, Some("frame_001.jpg"), &preds, &truths, false);
        assert_eq!((d.image_index, d.num_truths, d.num_preds, d.tp, d.fp, d.fn_count), (0, 4, 5, 1, 4, 3));
        assert_eq!(
            (d.duplicate_errors, d.localization_errors, d.class_confusions, d.background_fp),
            (1, 1, 1, 1)
        );
        assert!(d.image_id.as_deref() == Some("frame_001.jpg") && (d.mean_tp_iou - 1.0).abs() < 1e-6);
        assert!(
            (d.f1 - 2.0 / 9.0).abs() < 1e-6
                && (d.precision() - 0.2).abs() < 1e-6
                && (d.recall() - 0.25).abs() < 1e-6
        );

        let d_cc = diag(
            0,
            None,
            &[det(75., 0., 175., 100., 0.9, 0)],
            &[gt(0., 0., 100., 100., 0), gt(75., 0., 175., 100., 1)],
            false,
        );
        assert_eq!((d_cc.tp, d_cc.fp, d_cc.class_confusions, d_cc.localization_errors), (0, 1, 1, 0));

        let g0 = [gt(0., 0., 10., 10., 0)];
        let malformed = [
            det(f32::NAN, 0., 7.5, 10., 0.95, 0),
            det(0., 0., f32::INFINITY, 10., 0.90, 0),
            det(5., 5., 5., 10., 0.85, 0),
            det(10., 0., 0., 10., 0.80, 0),
        ];
        let dm = diag(0, None, &malformed, &g0, false);
        assert_eq!((dm.tp, dm.fp, dm.fn_count, dm.background_fp, dm.mean_tp_iou), (0, 4, 1, 4, 0.0));
        let disj = [det(50., 50., 60., 60., 0.9, 0)];
        assert_eq!(diagnose_image(0, None, &disj, &[], 0.25, 0.5, 0.0, false).background_fp, 1);
        assert_eq!(diagnose_image(0, None, &disj, &[], 0.25, 0.0, 0.0, false).background_fp, 1);
        assert_eq!(diagnose_image(0, None, &disj, &g0, 0.25, 0.0, 0.0, false).background_fp, 1);
        let (empty, missed) = (diag(0, None, &[], &[], false), diag(0, None, &[], &g0, false));
        assert_eq!((empty.precision(), empty.recall(), empty.f1), (1.0, 1.0, 1.0));
        assert_eq!((missed.precision(), missed.recall(), missed.f1), (0.0, 0.0, 0.0));

        let dc = diag(
            0,
            Some("coco.jpg"),
            &[
                det(0., 0., 100., 100., 0.95, 0),
                det(0., 0., 90_000., 100_000., 0.90, 0),
                det(0., 0., 150_000., 150_000., 0.85, 1),
            ],
            &[gt(0., 0., 100., 100., 0), gt(0., 0., 120_000., 100_000., 0)],
            true,
        );
        assert!(
            (dc.num_truths, dc.num_preds, dc.tp, dc.fp, dc.fn_count, dc.total_errors()) == (1, 1, 1, 0, 0, 0)
        );
        assert!(worst_images(&[dc], 5).is_empty());

        let all = [
            diag(0, Some("perfect.jpg"), &[det(0., 0., 50., 50., 0.9, 0)], &[gt(0., 0., 50., 50., 0)], false),
            diag(
                1,
                Some("mostly_ok.jpg"),
                &[det(0., 0., 50., 50., 0.9, 0), det(100., 0., 150., 50., 0.9, 0)],
                &[gt(0., 0., 50., 50., 0), gt(100., 0., 150., 50., 0), gt(200., 0., 250., 50., 0)],
                false,
            ),
            diag(2, Some("total_miss.jpg"), &[], &[gt(0., 0., 50., 50., 0)], false),
            diag(
                3,
                Some("worst.jpg"),
                &[det(300., 0., 350., 50., 0.9, 0)],
                &[gt(0., 0., 50., 50., 0), gt(100., 0., 150., 50., 0)],
                false,
            ),
        ];
        let ids: Vec<&str> = worst_images(&all, 10).iter().map(|d| d.image_id.as_deref().unwrap()).collect();
        assert_eq!(ids, vec!["worst.jpg", "total_miss.jpg", "mostly_ok.jpg"]);
        assert!(
            worst_images(&all, 2).len() == 2
                && worst_images(&all[..1], 5).is_empty()
                && worst_images(&all, 0).is_empty()
        );
    }
}
