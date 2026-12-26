//! Host-side persistent object slot bank ([`PersistentSlotBank`], [`PersistentObjectSlot`]) and
//! temporal persistence configuration ([`TemporalPersistenceConfig`]) for
//! [`super::TemporalDetectEngine`].
//!
//! Operates strictly on already-downloaded [`Detection`] slices (zero extra GPU syncs, 100%
//! deterministic and `wasm32`-clean), maintaining object identities across 5–30 second full
//! occlusions (up to [`MAX_PERSISTENCE_OCCLUDED_FRAMES`] = `1800` frames @ 60 FPS) via greedy
//! class-consistent IoU + velocity-predicted box matching, damped-velocity coasting, and clean
//! distance-bounded re-identification upon reappearance.

use folo_vision::boxes::Xyxy;
use folo_vision::nms::Detection;
use serde::{Deserialize, Serialize};

use crate::error::{
    Result, builder_setters, check_nonneg_f32, check_prob_f32, check_range_usize, ensure_omni,
};

/// Maximum supported consecutive occluded frames before a [`PersistentObjectSlot`] is retired
/// (`1800` frames = 30 seconds at 60 FPS).
pub const MAX_PERSISTENCE_OCCLUDED_FRAMES: u64 = 1_800;

/// Maximum supported number of simultaneously tracked [`PersistentObjectSlot`] entries.
pub const MAX_PERSISTENCE_SLOTS: usize = 1_024;

/// Configuration for fused neck feedback and persistent object slot tracking in
/// [`super::TemporalDetectEngine`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TemporalPersistenceConfig {
    /// When `true` and [`crate::PredictiveFusionGate`] fused a world prior (`used_prior == true`),
    /// build `prepared_prior` and `next_prev_n3` from the fused neck `neck_for_det` instead of
    /// `neck_raw`, reusing `cls_maps_det` directly (skipping the redundant `forward_cls_maps_only`
    /// pass on `neck_raw`).
    pub feedback_fused_neck: bool,
    /// Maximum consecutive occluded frames a tracked slot coasts before retirement
    /// (`0..=1800`, default `300`).
    pub max_occluded_frames: u64,
    /// Maximum number of active + coasting slots maintained concurrently (`1..=1024`, default `64`).
    pub max_slots: usize,
    /// Minimum IoU between a velocity-predicted slot box and a same-class detection for primary
    /// greedy matching (`[0.0, 1.0]`, default `0.20`).
    pub match_iou: f32,
    /// Fallback center-distance threshold (as a multiple of box diagonal, `>= 0.0`, default `1.5`)
    /// for re-identifying an unmatched same-class slot after occlusion drift. Set `0.0` to disable
    /// distance fallback.
    pub reid_max_dist_ratio: f32,
    /// EMA smoothing factor for per-frame pixel velocity updates (`[0.0, 1.0]`, default `0.40`).
    pub velocity_ema: f32,
    /// Per-frame multiplicative velocity damping while coasting through occlusion (`[0.0, 1.0]`,
    /// default `0.95`).
    pub velocity_damping: f32,
    /// Minimum detection score required to spawn a new persistent slot (`[0.0, 1.0]`, default `0.0`).
    pub min_init_conf: f32,
}

impl Default for TemporalPersistenceConfig {
    fn default() -> Self {
        Self {
            feedback_fused_neck: true,
            max_occluded_frames: 300,
            max_slots: 64,
            match_iou: 0.20,
            reid_max_dist_ratio: 1.5,
            velocity_ema: 0.40,
            velocity_damping: 0.95,
            min_init_conf: 0.0,
        }
    }
}

impl TemporalPersistenceConfig {
    builder_setters! {
        /// Toggle feeding fused `neck_for_det` back into `prepared_prior` and `prev_n3`.
        with_feedback_fused_neck(feedback_fused_neck: bool);
        /// Set maximum consecutive occluded frames before slot retirement (`0..=1800`).
        with_max_occluded_frames(max_occluded_frames: u64);
        /// Set maximum concurrent persistent slots (`1..=1024`).
        with_max_slots(max_slots: usize);
        /// Set minimum greedy IoU match threshold in `[0.0, 1.0]`.
        with_match_iou(match_iou: f32);
        /// Set fallback center-distance ratio (`>= 0.0`) for post-occlusion re-identification.
        with_reid_max_dist_ratio(reid_max_dist_ratio: f32);
        /// Set velocity EMA smoothing factor in `[0.0, 1.0]`.
        with_velocity_ema(velocity_ema: f32);
        /// Set per-frame occlusion velocity damping factor in `[0.0, 1.0]`.
        with_velocity_damping(velocity_damping: f32);
        /// Set minimum detection confidence to initialize a new slot in `[0.0, 1.0]`.
        with_min_init_conf(min_init_conf: f32);
    }

    /// Validate all persistence parameters.
    pub fn validate(&self) -> Result<()> {
        const C: &str = "TemporalPersistenceConfig";
        ensure_omni!(
            self.max_occluded_frames <= MAX_PERSISTENCE_OCCLUDED_FRAMES,
            "{C}: max_occluded_frames ({}) exceeds maximum {MAX_PERSISTENCE_OCCLUDED_FRAMES}",
            self.max_occluded_frames
        );
        check_range_usize(C, "max_slots", self.max_slots, 1, MAX_PERSISTENCE_SLOTS)?;
        check_prob_f32(C, "match_iou", self.match_iou)?;
        check_nonneg_f32(C, "reid_max_dist_ratio", self.reid_max_dist_ratio)?;
        check_prob_f32(C, "velocity_ema", self.velocity_ema)?;
        check_prob_f32(C, "velocity_damping", self.velocity_damping)?;
        check_prob_f32(C, "min_init_conf", self.min_init_conf)?;
        Ok(())
    }
}

/// One persistent object slot tracked across visible and occluded frames by
/// [`super::TemporalDetectEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PersistentObjectSlot {
    /// Monotonic deterministic slot identifier (`1, 2, ...`, reset on engine `reset`).
    pub slot_id: u64,
    /// Object class index matching [`Detection::class`].
    pub class_id: u32,
    /// Current (visible or velocity-coasted) bounding box in pixel `xyxy` coordinates.
    pub bbox: Xyxy,
    /// Estimated center velocity `[vx, vy]` in pixels per frame.
    pub velocity_px: [f32; 2],
    /// Most recent observed detection confidence in `[0.0, 1.0]`.
    pub last_conf: f32,
    /// Consecutive frames since last visible match (`0` when `visible == true`).
    pub occluded_frames: u64,
    /// Frame index on which this slot was last matched to a visible detection.
    pub last_seen_frame: u64,
    /// `true` iff matched to a visible detection on the current frame.
    pub visible: bool,
}

/// Deterministic host-side bank of [`PersistentObjectSlot`] tracks.
#[derive(Debug, Clone)]
pub(super) struct PersistentSlotBank {
    cfg: TemporalPersistenceConfig,
    slots: Vec<PersistentObjectSlot>,
    next_slot_id: u64,
}

#[inline]
fn box_is_finite(b: Xyxy) -> bool {
    b.x1.is_finite() && b.y1.is_finite() && b.x2.is_finite() && b.y2.is_finite()
}

#[inline]
fn box_center(b: Xyxy) -> [f32; 2] {
    [0.5 * (b.x1 + b.x2), 0.5 * (b.y1 + b.y2)]
}

#[inline]
fn box_diag(b: Xyxy) -> f32 {
    let w = (b.x2 - b.x1).max(0.0);
    let h = (b.y2 - b.y1).max(0.0);
    w.hypot(h)
}

#[inline]
fn box_iou(a: Xyxy, b: Xyxy) -> f32 {
    let ix1 = a.x1.max(b.x1);
    let iy1 = a.y1.max(b.y1);
    let ix2 = a.x2.min(b.x2);
    let iy2 = a.y2.min(b.y2);
    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a.x2 - a.x1).max(0.0) * (a.y2 - a.y1).max(0.0);
    let area_b = (b.x2 - b.x1).max(0.0) * (b.y2 - b.y1).max(0.0);
    let union = area_a + area_b - inter;
    if union > 0.0 { (inter / union).clamp(0.0, 1.0) } else { 0.0 }
}

#[inline]
fn clip_box_to_frame(b: Xyxy, frame_hw: [usize; 2]) -> Option<Xyxy> {
    if !box_is_finite(b) {
        return None;
    }
    let (fh, fw) = (frame_hw[0] as f32, frame_hw[1] as f32);
    let x1 = b.x1.clamp(0.0, fw);
    let y1 = b.y1.clamp(0.0, fh);
    let x2 = b.x2.clamp(0.0, fw);
    let y2 = b.y2.clamp(0.0, fh);
    (x2 > x1 && y2 > y1).then_some(Xyxy { x1, y1, x2, y2 })
}

#[inline]
fn predict_box(b: Xyxy, vel: [f32; 2], frame_hw: [usize; 2]) -> Xyxy {
    let (fh, fw) = (frame_hw[0] as f32, frame_hw[1] as f32);
    let w = (b.x2 - b.x1).max(0.0).min(fw);
    let h = (b.y2 - b.y1).max(0.0).min(fh);
    let max_x1 = (fw - w).max(0.0);
    let max_y1 = (fh - h).max(0.0);
    let x1 = (b.x1 + vel[0]).clamp(0.0, max_x1);
    let y1 = (b.y1 + vel[1]).clamp(0.0, max_y1);
    Xyxy { x1, y1, x2: (x1 + w).min(fw), y2: (y1 + h).min(fh) }
}

impl PersistentSlotBank {
    pub(super) fn new(cfg: TemporalPersistenceConfig) -> Result<Self> {
        cfg.validate()?;
        Ok(Self { cfg, slots: Vec::new(), next_slot_id: 1 })
    }

    pub(super) fn set_config(&mut self, cfg: TemporalPersistenceConfig) -> Result<()> {
        cfg.validate()?;
        self.cfg = cfg;
        Ok(())
    }

    pub(super) fn config(&self) -> &TemporalPersistenceConfig {
        &self.cfg
    }

    pub(super) fn slots(&self) -> &[PersistentObjectSlot] {
        &self.slots
    }

    pub(super) fn reset(&mut self) {
        self.slots.clear();
        self.next_slot_id = 1;
    }

    /// Update the bank with current-frame `detections` at `frame_index` and pixel bounds `frame_hw`.
    pub(super) fn update(
        &mut self,
        detections: &[Detection],
        frame_index: u64,
        frame_hw: [usize; 2],
    ) -> Vec<PersistentObjectSlot> {
        // 1. Collect finite, frame-clipped positive-area detections in deterministic
        //    descending-confidence order so border-straddling stationary objects stay aligned with
        //    clamped velocity predictions.
        let mut dets: Vec<Detection> = detections
            .iter()
            .filter_map(|d| {
                if !d.score.is_finite() {
                    return None;
                }
                let bbox = clip_box_to_frame(d.bbox, frame_hw)?;
                Some(Detection { bbox, score: d.score, class: d.class })
            })
            .collect();
        dets.sort_by(super::super::tta::cmp_detection_desc);

        let n_slots = self.slots.len();
        let n_dets = dets.len();
        let pred_boxes: Vec<Xyxy> =
            self.slots.iter().map(|s| predict_box(s.bbox, s.velocity_px, frame_hw)).collect();
        let mut slot_match: Vec<Option<usize>> = vec![None; n_slots];
        let mut det_used: Vec<bool> = vec![false; n_dets];

        let greedy_assign = |mut pairs: Vec<(usize, usize, f32)>,
                             descending: bool,
                             slot_match: &mut [Option<usize>],
                             det_used: &mut [bool]| {
            pairs.sort_by(|a, b| {
                (if descending { b.2.total_cmp(&a.2) } else { a.2.total_cmp(&b.2) })
                    .then_with(|| self.slots[a.0].slot_id.cmp(&self.slots[b.0].slot_id))
                    .then_with(|| a.1.cmp(&b.1))
            });
            for (si, di, _) in pairs {
                if slot_match[si].is_none() && !det_used[di] {
                    slot_match[si] = Some(di);
                    det_used[di] = true;
                }
            }
        };

        // 2. Primary greedy same-class IoU matching against velocity-predicted boxes.
        let mut iou_pairs: Vec<(usize, usize, f32)> = Vec::new();
        for (si, slot) in self.slots.iter().enumerate() {
            let pb = pred_boxes[si];
            for (di, det) in dets.iter().enumerate() {
                if det.class != slot.class_id {
                    continue;
                }
                let iou = box_iou(pb, det.bbox);
                if iou > 0.0 && iou >= self.cfg.match_iou {
                    iou_pairs.push((si, di, iou));
                }
            }
        }
        greedy_assign(iou_pairs, true, &mut slot_match, &mut det_used);

        // 3. Fallback same-class center-distance re-identification for unmatched slots.
        if self.cfg.reid_max_dist_ratio > 0.0 {
            let mut dist_pairs: Vec<(usize, usize, f32)> = Vec::new();
            for (si, slot) in self.slots.iter().enumerate() {
                if slot_match[si].is_some() {
                    continue;
                }
                let pred_c = box_center(pred_boxes[si]);
                let prev_c = box_center(slot.bbox);
                let slot_diag = box_diag(slot.bbox);
                for (di, det) in dets.iter().enumerate() {
                    if det_used[di] || det.class != slot.class_id {
                        continue;
                    }
                    let det_c = box_center(det.bbox);
                    let d_pred = (det_c[0] - pred_c[0]).hypot(det_c[1] - pred_c[1]);
                    let d_prev = (det_c[0] - prev_c[0]).hypot(det_c[1] - prev_c[1]);
                    let diag = slot_diag.max(box_diag(det.bbox)).max(1.0);
                    let ratio = d_pred.min(d_prev) / diag;
                    if ratio <= self.cfg.reid_max_dist_ratio {
                        dist_pairs.push((si, di, ratio));
                    }
                }
            }
            greedy_assign(dist_pairs, false, &mut slot_match, &mut det_used);
        }

        // 4. Update matched slots and coast unmatched slots (evicting past `max_occluded_frames`).
        let alpha = self.cfg.velocity_ema;
        let damp = self.cfg.velocity_damping;
        let max_occ = self.cfg.max_occluded_frames;
        let mut next_slots = Vec::with_capacity(n_slots + n_dets);
        for (si, mut slot) in self.slots.drain(..).enumerate() {
            if let Some(di) = slot_match[si] {
                let det = dets[di];
                let new_c = box_center(det.bbox);
                if slot.occluded_frames == 0 {
                    let old_c = box_center(slot.bbox);
                    let dt = frame_index.saturating_sub(slot.last_seen_frame).max(1) as f32;
                    let obs_vx = (new_c[0] - old_c[0]) / dt;
                    let obs_vy = (new_c[1] - old_c[1]) / dt;
                    slot.velocity_px = [
                        (1.0 - alpha) * slot.velocity_px[0] + alpha * obs_vx,
                        (1.0 - alpha) * slot.velocity_px[1] + alpha * obs_vy,
                    ];
                } else {
                    let pred_c = box_center(pred_boxes[si]);
                    let span = slot.occluded_frames.saturating_add(1) as f32;
                    let corr_vx = (new_c[0] - pred_c[0]) / span;
                    let corr_vy = (new_c[1] - pred_c[1]) / span;
                    slot.velocity_px = [
                        (1.0 - alpha) * (slot.velocity_px[0] * damp) + alpha * corr_vx,
                        (1.0 - alpha) * (slot.velocity_px[1] * damp) + alpha * corr_vy,
                    ];
                }
                slot.bbox = det.bbox;
                slot.last_conf = det.score;
                slot.occluded_frames = 0;
                slot.last_seen_frame = frame_index;
                slot.visible = true;
                next_slots.push(slot);
            } else {
                let occ = slot.occluded_frames.saturating_add(1);
                if occ <= max_occ {
                    slot.occluded_frames = occ;
                    slot.visible = false;
                    slot.bbox = pred_boxes[si];
                    slot.velocity_px = [slot.velocity_px[0] * damp, slot.velocity_px[1] * damp];
                    next_slots.push(slot);
                }
            }
        }

        // 5. Spawn new slots for unmatched visible detections meeting `min_init_conf`.
        for (di, det) in dets.iter().enumerate() {
            if det_used[di] || det.score < self.cfg.min_init_conf {
                continue;
            }
            if next_slots.len() >= self.cfg.max_slots {
                let victim = next_slots
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| !s.visible)
                    .max_by(|(_, a), (_, b)| {
                        a.occluded_frames
                            .cmp(&b.occluded_frames)
                            .then_with(|| b.last_conf.total_cmp(&a.last_conf))
                            .then_with(|| b.slot_id.cmp(&a.slot_id))
                    })
                    .map(|(idx, _)| idx);
                if let Some(idx) = victim {
                    next_slots.swap_remove(idx);
                } else {
                    break;
                }
            }
            let slot_id = self.next_slot_id;
            self.next_slot_id = self.next_slot_id.saturating_add(1);
            next_slots.push(PersistentObjectSlot {
                slot_id,
                class_id: det.class,
                bbox: det.bbox,
                velocity_px: [0.0, 0.0],
                last_conf: det.score,
                occluded_frames: 0,
                last_seen_frame: frame_index,
                visible: true,
            });
        }

        next_slots.sort_by_key(|s| s.slot_id);
        self.slots = next_slots;
        self.slots.clone()
    }
}

#[cfg(test)]
mod tests {
    use folo_vision::boxes::Xyxy;
    use folo_vision::nms::Detection;

    use super::{PersistentSlotBank, TemporalPersistenceConfig};

    fn det(x1: f32, y1: f32, x2: f32, y2: f32, class: u32, score: f32) -> Detection {
        Detection { bbox: Xyxy { x1, y1, x2, y2 }, score, class }
    }

    #[test]
    fn persistent_slot_bank_velocity_coasting_reid_900_frames_and_eviction() {
        let cfg = TemporalPersistenceConfig::default()
            .with_max_occluded_frames(900)
            .with_max_slots(2)
            .with_velocity_ema(0.5)
            .with_velocity_damping(0.95)
            .with_min_init_conf(0.25);
        let mut bank = PersistentSlotBank::new(cfg).unwrap();
        let hw = [128, 128];

        let s0 = bank.update(&[det(10.0, 20.0, 30.0, 40.0, 0, 0.9)], 0, hw);
        let id = s0[0].slot_id;
        let _ = bank.update(&[det(12.0, 20.0, 32.0, 40.0, 0, 0.9)], 1, hw);
        let mut last = bank.update(&[det(14.0, 20.0, 34.0, 40.0, 0, 0.9)], 2, hw);
        assert!(s0.len() == 1 && last.len() == 1 && last[0].slot_id == id && last[0].velocity_px[0] > 1.0);

        for f in 3..=902u64 {
            last = bank.update(&[], f, hw);
            assert!(
                last.len() == 1
                    && last[0].slot_id == id
                    && !last[0].visible
                    && last[0].occluded_frames == f - 2
            );
            assert!(last[0].bbox.x1 >= 0.0 && last[0].bbox.x2 <= 128.0);
        }
        assert!(last[0].velocity_px[0].abs() < 1e-6);

        let coasted = last[0].bbox;
        let c0 = det(coasted.x1 + 3.0, coasted.y1, coasted.x2 + 3.0, coasted.y2, 0, 0.85);
        let reid = bank.update(&[c0], 903, hw);
        assert!(
            reid.len() == 1
                && reid[0].slot_id == id
                && reid[0].visible
                && reid[0].occluded_frames == 0
                && reid[0].last_seen_frame == 903
        );

        let c1 = det(coasted.x1 + 3.0, coasted.y1, coasted.x2 + 3.0, coasted.y2, 1, 0.80);
        let two = bank.update(&[c0, c1], 904, hw);
        assert!(two.len() == 2 && (two[0].class_id, two[1].class_id) == (0, 1));

        let c1_id = two[1].slot_id;
        let _ = bank.update(&[c0], 905, hw);
        let reid_near = bank.update(
            &[c0, det(coasted.x1 + 26.0, coasted.y1, coasted.x2 + 26.0, coasted.y2, 1, 0.82)],
            906,
            hw,
        );
        assert!(reid_near.len() == 2 && reid_near[1].slot_id == c1_id);

        let _ = bank.update(&[c0], 907, hw);
        assert!(
            bank.update(&[c0, det(90.0, 90.0, 110.0, 110.0, 2, 0.05)], 908, hw)
                .iter()
                .any(|s| s.slot_id == c1_id)
        );
        let after_evict = bank.update(&[c0, det(90.0, 90.0, 110.0, 110.0, 2, 0.90)], 909, hw);
        assert!(
            after_evict.len() == 2
                && !after_evict.iter().any(|s| s.slot_id == c1_id)
                && after_evict.iter().any(|s| s.class_id == 2 && s.visible)
        );
    }

    #[test]
    fn persistent_slot_bank_clips_border_boxes_and_rejects_disjoint_zero_iou_match() {
        let hw = [100, 100];
        let mut bank_clip =
            PersistentSlotBank::new(TemporalPersistenceConfig::default().with_reid_max_dist_ratio(0.0))
                .unwrap();
        let a0 = bank_clip.update(&[det(-30.0, 20.0, 10.0, 40.0, 0, 0.9)], 0, hw);
        let a1 = bank_clip.update(&[det(-30.0, 20.0, 10.0, 40.0, 0, 0.9)], 1, hw);
        let a2 = bank_clip.update(&[det(-30.0, 20.0, -5.0, 40.0, 1, 0.95)], 2, hw);
        assert!(a0.len() == 1 && (a0[0].bbox.x1, a0[0].bbox.x2) == (0.0, 10.0));
        assert!(a1.len() == 1 && a1[0].slot_id == a0[0].slot_id && a2.len() == 1);

        let mut bank_zero = PersistentSlotBank::new(
            TemporalPersistenceConfig::default().with_match_iou(0.0).with_reid_max_dist_ratio(0.0),
        )
        .unwrap();
        let z0 = bank_zero.update(&[det(0.0, 0.0, 10.0, 10.0, 0, 0.9)], 0, hw);
        let z1 = bank_zero.update(&[det(80.0, 80.0, 90.0, 90.0, 0, 0.9)], 1, hw);
        assert!(z1.len() == 2 && !z1[0].visible && z1[1].visible && z1[1].slot_id != z0[0].slot_id);
    }
}
