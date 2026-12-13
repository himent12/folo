//! Axis 3 entity colour probes, HUD cropping, and tracking precision/recall/F1 & centroid error.

use folo_data::Image;
use folo_data::world::{EntityState, StepOut, track_entities_by_color};

use crate::world::report::{EntityTrackingMetrics, clean_f64};

// Canonical entity colours matching `crates/folo-data/src/world/env/{arena,breakout,drive}.rs`.
const ARENA_PLAYER_RGB: [u8; 3] = [30, 225, 245];
const ARENA_STAR_RGB: [u8; 3] = [250, 210, 35];
const ARENA_OBSTACLE_RGB: [u8; 3] = [115, 130, 150];
const BREAKOUT_PADDLE_RGB: [u8; 3] = [30, 220, 240];
const BREAKOUT_BALL_RGB: [u8; 3] = [250, 240, 180];
const DRIVE_CAR_RGB: [u8; 3] = [245, 85, 40];
const DRIVE_GATE_ACTIVE_RGB: [u8; 3] = [35, 225, 235];
const DRIVE_HAZARD_RGB: [u8; 3] = [245, 215, 35];

#[derive(Default)]
pub(crate) struct EntityStepCounts {
    pub(crate) tp: u64,
    pub(crate) fp: u64,
    pub(crate) fn_count: u64,
    pub(crate) centroid_err_sum: f64,
}

impl EntityStepCounts {
    pub(crate) fn add_assign(&mut self, other: Self) {
        self.tp += other.tp;
        self.fp += other.fp;
        self.fn_count += other.fn_count;
        self.centroid_err_sum += other.centroid_err_sum;
    }
}

pub(super) fn score_step_entities(
    env_name: &str,
    pred_frame: &Image,
    gt: &StepOut,
    color_tol: u8,
) -> EntityStepCounts {
    score_step_entities_impl(env_name, pred_frame, gt, color_tol, false)
}

pub(crate) fn score_step_entities_impl(
    env_name: &str,
    pred_frame: &Image,
    gt: &StepOut,
    color_tol: u8,
    normalize: bool,
) -> EntityStepCounts {
    let mut probe_entities = canonical_probe_entities(env_name, &gt.info.entities);
    let (wf, hf) =
        if normalize { (gt.frame.width.max(1) as f64, gt.frame.height.max(1) as f64) } else { (1.0, 1.0) };
    let (gt_tracks, pred_tracks) = if env_name == "arena" {
        let top_y = arena_hud_height(gt.frame.width, gt.frame.height);
        for e in &mut probe_entities {
            e.y -= top_y as f32;
        }
        let gt_play = crop_top_rows(&gt.frame, top_y);
        let pred_play = crop_top_rows(pred_frame, top_y);
        (
            track_entities_by_color(&gt_play, &probe_entities, color_tol),
            track_entities_by_color(&pred_play, &probe_entities, color_tol),
        )
    } else {
        (
            track_entities_by_color(&gt.frame, &probe_entities, color_tol),
            track_entities_by_color(pred_frame, &probe_entities, color_tol),
        )
    };

    let mut counts = EntityStepCounts::default();
    for (gt_t, pr_t) in gt_tracks.iter().zip(&pred_tracks) {
        match (gt_t.visible, pr_t.visible) {
            (true, true) => {
                counts.tp += 1;
                if let (Some(gx), Some(gy), Some(px), Some(py)) =
                    (gt_t.pred_x, gt_t.pred_y, pr_t.pred_x, pr_t.pred_y)
                {
                    let dx = (px as f64 - gx as f64) / wf;
                    let dy = (py as f64 - gy as f64) / hf;
                    counts.centroid_err_sum += (dx * dx + dy * dy).sqrt();
                }
            }
            (false, true) => counts.fp += 1,
            (true, false) => counts.fn_count += 1,
            (false, false) => {}
        }
    }
    counts
}

pub(crate) fn finalize_entity_tracking(counts: EntityStepCounts) -> EntityTrackingMetrics {
    let EntityStepCounts { tp, fp, fn_count, centroid_err_sum: err_sum } = counts;
    let precision = if tp + fp > 0 {
        tp as f64 / (tp + fp) as f64
    } else if fn_count == 0 {
        1.0
    } else {
        0.0
    };
    let recall = if tp + fn_count > 0 {
        tp as f64 / (tp + fn_count) as f64
    } else if fp == 0 {
        1.0
    } else {
        0.0
    };
    let f1 = if 2 * tp + fp + fn_count > 0 { (2 * tp) as f64 / (2 * tp + fp + fn_count) as f64 } else { 1.0 };
    let mean_err = (tp > 0).then(|| clean_f64(err_sum / tp as f64));

    EntityTrackingMetrics {
        mean_centroid_err_px: mean_err,
        presence_precision: clean_f64(precision),
        presence_recall: clean_f64(recall),
        presence_accuracy: clean_f64(f1),
        tracked_samples: tp + fn_count,
        matched_samples: tp,
    }
}

/// Height in rows of Arena's top HUD header strip (`y < top_y`), matching `ArenaEnv::play_bounds()`.
fn arena_hud_height(width: u32, height: u32) -> u32 {
    let (w, h) = (width as f32, height as f32);
    let margin = (w.min(h) * 0.04).max(3.0);
    ((h * 0.09).max(margin + 4.0) as u32).min(height)
}

/// Crops away the top `top_y` HUD rows so HUD pixels never enter playfield colour probes at any tolerance.
fn crop_top_rows(frame: &Image, top_y: u32) -> Image {
    let top = top_y.min(frame.height);
    let start = top as usize * frame.width as usize * 3;
    Image { width: frame.width, height: frame.height - top, data: frame.data[start..].to_vec() }
}

/// Maps ground-truth entities to canonical environment colour probes for Axis 3 tracking.
///
/// Inactive entities (e.g. broken bricks in `breakout` or non-active gates in `drive`) are kept in the probe
/// list with their canonical active colour so both vanishing active objects (FN) and hallucinated inactive
/// objects (FP) are measured cleanly by [`track_entities_by_color`].
fn canonical_probe_entities(env_name: &str, entities: &[EntityState]) -> Vec<EntityState> {
    entities
        .iter()
        .map(|e| {
            let color_rgb = match (env_name, e.kind.as_str()) {
                ("arena", "player") => ARENA_PLAYER_RGB,
                ("arena", "star") => ARENA_STAR_RGB,
                ("arena", "obstacle") => ARENA_OBSTACLE_RGB,
                ("breakout", "paddle") => BREAKOUT_PADDLE_RGB,
                ("breakout", "ball") => BREAKOUT_BALL_RGB,
                ("drive", "car") => DRIVE_CAR_RGB,
                ("drive", "checkpoint") => DRIVE_GATE_ACTIVE_RGB,
                ("drive", "hazard") => DRIVE_HAZARD_RGB,
                _ => e.color_rgb,
            };
            EntityState { color_rgb, active: true, ..e.clone() }
        })
        .collect()
}
