//! Rotated non-maximum suppression with exact IoU.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::{ObbBox, RotatedRect};
use crate::error::Result;

/// Candidates above which the classes of one image are suppressed in parallel.
const PAR_CANDIDATES: usize = 2048;

/// One detected rotated box.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ObbDetection {
    /// The box, in pixels of the model input (or of the image after [`rescaling`](super::FoloObbModel::predict)).
    pub bbox: ObbBox,
    /// Confidence in `[0, 1]`.
    pub score: f32,
    /// Class id.
    pub class: u32,
}

/// How raw OBB outputs become detections.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ObbNmsConfig {
    /// Lowest score kept.
    pub conf: f32,
    /// A box is dropped when its exact rotated IoU with a better box of its class is greater than this.
    pub iou: f32,
    /// Most detections kept per image.
    pub max_det: usize,
    /// Most candidates per image that enter suppression, best first.
    pub max_candidates: usize,
    /// Suppress across classes, not only within one.
    pub agnostic: bool,
    /// Let an anchor give one candidate per class above `conf`, not only its best class. For measuring mAP.
    pub multi_label: bool,
}

impl Default for ObbNmsConfig {
    fn default() -> Self {
        ObbNmsConfig {
            conf: 0.25,
            iou: 0.45,
            max_det: 300,
            max_candidates: 30_000,
            agnostic: false,
            multi_label: false,
        }
    }
}

impl ObbNmsConfig {
    /// Settings for measuring mAP, those of the detectors: almost every score is kept, only boxes with an IoU above 0.7
    /// are suppressed, and an anchor may name several classes.
    pub fn eval() -> Self {
        ObbNmsConfig { conf: 0.001, iou: 0.7, multi_label: true, ..Default::default() }
    }

    /// Rejects thresholds outside `[0, 1]` and zero limits.
    pub fn validate(&self) -> Result<()> {
        for (name, v) in [("conf", self.conf), ("iou", self.iou)] {
            config_error_if!(!(0.0..=1.0).contains(&v), "OBB NMS {name} must be in [0, 1], got {v}");
        }
        config_error_if!(self.max_det == 0 || self.max_candidates == 0, "OBB NMS limits must be at least 1");
        Ok(())
    }
}

/// Rotated NMS: walks the detections of each class from the best score down and drops every box whose exact rotated IoU
/// with a box already kept is greater than `cfg.iou`. Bounds and areas rule out most pairs before the polygon clipping.
///
/// Detections below `cfg.conf`, with a NaN score or with an invalid box are dropped. The result is sorted by score,
/// best first; ties keep their input order.
pub fn obb_nms(dets: &[ObbDetection], cfg: &ObbNmsConfig) -> Vec<ObbDetection> {
    let mut order: Vec<u32> = (0..dets.len() as u32)
        .filter(|&i| dets[i as usize].score >= cfg.conf && dets[i as usize].bbox.is_valid())
        .collect();
    let by_score =
        |x: &u32, y: &u32| dets[*y as usize].score.total_cmp(&dets[*x as usize].score).then(x.cmp(y));
    if order.len() > cfg.max_candidates {
        order.select_nth_unstable_by(cfg.max_candidates, by_score);
        order.truncate(cfg.max_candidates);
    }
    order.sort_unstable_by(by_score);
    if !cfg.agnostic {
        order.sort_by_key(|&i| dets[i as usize].class);
    }
    let same_group = |x: &u32, y: &u32| cfg.agnostic || dets[*x as usize].class == dets[*y as usize].class;
    let suppress = |group: &[u32]| suppress_group(dets, group, cfg);
    let mut kept: Vec<u32> = if order.len() >= PAR_CANDIDATES {
        let groups: Vec<&[u32]> = order.chunk_by(same_group).collect();
        groups.into_par_iter().flat_map_iter(suppress).collect()
    } else {
        order.chunk_by(same_group).flat_map(suppress).collect()
    };
    kept.sort_unstable_by(by_score);
    kept.truncate(cfg.max_det);
    kept.into_iter().map(|i| dets[i as usize]).collect()
}

/// Greedy suppression of one group sorted by score. Boxes after the first `max_det` cannot reach the result.
fn suppress_group(dets: &[ObbDetection], group: &[u32], cfg: &ObbNmsConfig) -> Vec<u32> {
    let (mut kept, mut rects): (Vec<u32>, Vec<RotatedRect>) = Default::default();
    for &i in group {
        let r = RotatedRect::new(&dets[i as usize].bbox);
        if !rects.iter().any(|k| k.iou_exceeds(&r, cfg.iou as f64)) {
            kept.push(i);
            rects.push(r);
            if kept.len() == cfg.max_det {
                break;
            }
        }
    }
    kept
}
