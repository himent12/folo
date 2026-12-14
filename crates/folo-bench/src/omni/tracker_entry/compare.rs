//! Zero-`libm` head-to-head comparison evaluator ([`evaluate_tracker_comparison`]) between unified
//! Vision-World models and `Detector + ByteTracker` (or other) baselines.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use folo_api::OmniEvalReport;
use folo_data::mix_seed;
use folo_data::world::{EntityState, FrameBox, env_entity_classes, event};
use folo_vision::boxes::{IouKind, Xyxy, iou as box_iou};
use folo_vision::track::TrackedDetection;
use folo_vision::{Detection, Evaluator};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::super::config::OmniBenchConfig;
use super::super::entries::{frame_box_to_xyxy, frame_boxes_to_truths, visible_under_occlusion};
use super::super::eval::{GroundTruthEpisode, evaluate_omni_entry, generate_gt_episode, sanitize_detections};
use super::super::stress::{OmniStressCondition, apply_stress};
use super::super::{OmniBenchError, OmniEntry, Result};
use crate::world::eval::env_domain_tag;
use crate::world::report::clean_f64;

/// Bitmask of nonlinear physical simulator events (`WALL_BOUNCE | COLLISION | COLLECT | BRICK_BREAK`).
pub const NONLINEAR_EVENT_MASK: u32 =
    event::WALL_BOUNCE | event::COLLISION | event::COLLECT | event::BRICK_BREAK;

/// Forecast accuracy split between linear free-flight steps and steps at/after nonlinear events
/// (`WALL_BOUNCE | COLLISION | COLLECT | BRICK_BREAK`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ForecastSplitMetrics {
    /// Overall forecast `mAP@0.50` across all scored rollout steps.
    pub overall_map50: f64,
    /// Forecast `mAP@0.50` on linear free-flight steps (before any nonlinear event in the rollout).
    pub linear_map50: f64,
    /// Forecast `mAP@0.50` on steps at or after a nonlinear event (`WALL_BOUNCE | COLLISION | COLLECT | BRICK_BREAK`).
    pub nonlinear_map50: f64,
    /// Number of linear free-flight rollout frames scored.
    pub linear_frames: u64,
    /// Number of nonlinear-event rollout frames scored.
    pub nonlinear_frames: u64,
}

/// Box-level multi-object tracking identity metrics scored over the `sustained_occlusion` stream.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrackingIdentityMetrics {
    /// Total identity switches across ground-truth entity trajectories.
    pub id_switches: u64,
    /// Identification F1 (`2 * IDTP / (2 * IDTP + IDFP + IDFN)`) in `[0.0, 1.0]`.
    pub idf1: f64,
    /// Fraction of occluded entity reappearances retaining their pre-occlusion track ID (`None` if none occurred).
    pub post_occlusion_reid: Option<f64>,
    /// Total occluded entity reappearances observed.
    pub occlusion_reappearances: u64,
}

/// Per-contestant summary inside [`TrackerComparisonReport`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrackerComparisonSide {
    /// Display name of the evaluated entry.
    pub entry_name: String,
    /// Full 6-axis [`OmniEvalReport`] computed on the configured benchmark spec.
    pub report: OmniEvalReport,
    /// Clean single-frame detection `mAP@0.50`.
    pub clean_map50: f64,
    /// Alternating `occlusion` (severity 3) temporal `mAP@0.50`.
    pub alternating_occlusion_map50: f64,
    /// `sustained_occlusion` (severity 3) temporal `mAP@0.50`.
    pub sustained_occlusion_map50: f64,
    /// Linear free-flight vs nonlinear event forecast `mAP@0.50` split.
    pub forecast_split: ForecastSplitMetrics,
    /// Object-level counterfactual Action Control Sensitivity (`[0.0, 1.0]`).
    pub object_acs_accuracy: Option<f64>,
    /// Native multi-object tracking identity metrics over `sustained_occlusion`, or `None` when the
    /// contestant emits only boxes (`step_observe_tracked -> None`) or the environment lacks
    /// screen-space 2-D ground-truth entity coordinates (e.g. `fps3d` / `flight3d` / `racer3d`).
    pub tracking_identity: Option<TrackingIdentityMetrics>,
}

/// Head-to-head comparison deltas (`omni - baseline`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrackerComparisonDelta {
    /// `omni.clean_map50 - baseline.clean_map50`.
    pub clean_map50: f64,
    /// `omni.alternating_occlusion_map50 - baseline.alternating_occlusion_map50`.
    pub alternating_occlusion_map50: f64,
    /// `omni.sustained_occlusion_map50 - baseline.sustained_occlusion_map50`.
    pub sustained_occlusion_map50: f64,
    /// `omni.forecast_split.linear_map50 - baseline.forecast_split.linear_map50`.
    pub linear_forecast_map50: f64,
    /// `omni.forecast_split.nonlinear_map50 - baseline.forecast_split.nonlinear_map50`.
    pub nonlinear_forecast_map50: f64,
    /// `omni.object_acs_accuracy - baseline.object_acs_accuracy`, when both are defined.
    pub object_acs_accuracy: Option<f64>,
    /// `omni.tracking_identity.idf1 - baseline.tracking_identity.idf1`, when both emit native tracks.
    pub idf1: Option<f64>,
    /// `omni.tracking_identity.id_switches - baseline.tracking_identity.id_switches` (negative favors omni),
    /// when both emit native tracks.
    pub id_switches: Option<i64>,
    /// `omni.tracking_identity.post_occlusion_reid - baseline.tracking_identity.post_occlusion_reid`.
    pub post_occlusion_reid: Option<f64>,
}

/// Honest head-to-head comparison between an Omni entry and a Detector+Tracker (or other) baseline.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrackerComparisonReport {
    /// Canonical evaluated environment name.
    pub env_name: String,
    /// Unified Vision-World (Omni) contestant metrics.
    pub omni: TrackerComparisonSide,
    /// Baseline (e.g. `DetectorTrackerOmniEntry` or `CopyLastOmniEntry`) metrics.
    pub baseline: TrackerComparisonSide,
    /// Direct metric deltas (`omni - baseline`).
    pub delta: TrackerComparisonDelta,
}

/// Evaluate `omni_entry` and `tracker_entry` head-to-head on identical deterministic episodes across
/// clean mAP, alternating & sustained occlusion mAP, linear free-flight vs nonlinear event forecast
/// mAP, Object ACS, and box-level tracking identity (ID switches, IDF1, post-occlusion re-ID).
///
/// Zero `libm` calls: deterministic across OS, build profiles, and rayon thread counts.
pub fn evaluate_tracker_comparison<O, B>(
    omni_entry: &mut O,
    tracker_entry: &mut B,
    cfg: &OmniBenchConfig,
) -> Result<TrackerComparisonReport>
where
    O: OmniEntry + ?Sized,
    B: OmniEntry + ?Sized,
{
    cfg.validate()?;
    let env_name = cfg.canonical_env_name()?;
    let classes = env_entity_classes(&env_name)
        .ok_or_else(|| OmniBenchError::Config(format!("missing entity classes for {env_name:?}")))?;
    let env_tag = env_domain_tag(&env_name);

    let gt_episodes: Vec<GroundTruthEpisode> = (0..cfg.episodes)
        .into_par_iter()
        .map(|ep_idx| generate_gt_episode(&env_name, env_tag, ep_idx, cfg))
        .collect::<Result<Vec<_>>>()?;

    let omni = evaluate_side(omni_entry, &env_name, cfg, env_tag, classes, &gt_episodes)?;
    let baseline = evaluate_side(tracker_entry, &env_name, cfg, env_tag, classes, &gt_episodes)?;

    let (idf1, id_switches, post_occlusion_reid) =
        match (&omni.tracking_identity, &baseline.tracking_identity) {
            (Some(oi), Some(bi)) => (
                Some(clean_f64(oi.idf1 - bi.idf1)),
                Some(oi.id_switches as i64 - bi.id_switches as i64),
                match (oi.post_occlusion_reid, bi.post_occlusion_reid) {
                    (Some(a), Some(b)) => Some(clean_f64(a - b)),
                    _ => None,
                },
            ),
            _ => (None, None, None),
        };

    let delta = TrackerComparisonDelta {
        clean_map50: clean_f64(omni.clean_map50 - baseline.clean_map50),
        alternating_occlusion_map50: clean_f64(
            omni.alternating_occlusion_map50 - baseline.alternating_occlusion_map50,
        ),
        sustained_occlusion_map50: clean_f64(
            omni.sustained_occlusion_map50 - baseline.sustained_occlusion_map50,
        ),
        linear_forecast_map50: clean_f64(
            omni.forecast_split.linear_map50 - baseline.forecast_split.linear_map50,
        ),
        nonlinear_forecast_map50: clean_f64(
            omni.forecast_split.nonlinear_map50 - baseline.forecast_split.nonlinear_map50,
        ),
        object_acs_accuracy: match (omni.object_acs_accuracy, baseline.object_acs_accuracy) {
            (Some(a), Some(b)) => Some(clean_f64(a - b)),
            _ => None,
        },
        idf1,
        id_switches,
        post_occlusion_reid,
    };

    Ok(TrackerComparisonReport { env_name, omni, baseline, delta })
}

fn evaluate_side<E: OmniEntry + ?Sized>(
    entry: &mut E,
    env_name: &str,
    cfg: &OmniBenchConfig,
    env_tag: u64,
    classes: &[&str],
    gt_episodes: &[GroundTruthEpisode],
) -> Result<TrackerComparisonSide> {
    let num_classes = classes.len();
    let report = evaluate_omni_entry(cfg, entry)?;
    let clean_map50 = report.detection.map50;
    let object_acs_accuracy = report.world.object_acs_accuracy;

    let alternating_occlusion_map50 = score_stress_condition_map50(
        entry,
        cfg,
        env_tag,
        num_classes,
        gt_episodes,
        OmniStressCondition::Occlusion,
        3,
    )?;
    let (sustained_occlusion_map50, tracking_identity) =
        score_sustained_occlusion_and_identity(entry, env_name, cfg, env_tag, classes, gt_episodes, 3)?;
    let forecast_split = score_forecast_linear_nonlinear(entry, cfg, num_classes, gt_episodes)?;

    Ok(TrackerComparisonSide {
        entry_name: report.entry_name.clone(),
        report,
        clean_map50,
        alternating_occlusion_map50,
        sustained_occlusion_map50,
        forecast_split,
        object_acs_accuracy,
        tracking_identity,
    })
}

fn score_stress_condition_map50<E: OmniEntry + ?Sized>(
    entry: &mut E,
    cfg: &OmniBenchConfig,
    env_tag: u64,
    num_classes: usize,
    gt_episodes: &[GroundTruthEpisode],
    cond: OmniStressCondition,
    severity: u8,
) -> Result<f64> {
    let mut eval = Evaluator::new(num_classes);
    for (ep_idx, ep) in gt_episodes.iter().enumerate() {
        entry.reset(&ep.ctx)?;
        for (t, ((action, step), boxes)) in ep.actions.iter().zip(&ep.steps).zip(&ep.step_boxes).enumerate() {
            let seed = mix_seed(&[
                cfg.seed,
                env_tag,
                0x57E5_5001,
                cond.domain_tag(),
                severity as u64,
                ep_idx as u64,
                t as u64,
            ]);
            let corrupted = apply_stress(&step.frame, boxes, cond, severity, t, seed)?;
            let dets = entry.step_observe(&corrupted, Some(action))?;
            let truths = frame_boxes_to_truths(boxes, cfg.resolution);
            eval.add_image(&sanitize_detections(&dets, num_classes, cfg.resolution), &truths);
        }
    }
    Ok(clean_f64(eval.compute().map50 as f64))
}

fn score_forecast_linear_nonlinear<E: OmniEntry + ?Sized>(
    entry: &mut E,
    cfg: &OmniBenchConfig,
    num_classes: usize,
    gt_episodes: &[GroundTruthEpisode],
) -> Result<ForecastSplitMetrics> {
    let mut overall_eval = Evaluator::new(num_classes);
    let mut linear_eval = Evaluator::new(num_classes);
    let mut nonlinear_eval = Evaluator::new(num_classes);
    let (mut linear_frames, mut nonlinear_frames) = (0u64, 0u64);

    for ep in gt_episodes {
        entry.reset(&ep.ctx)?;
        let mut seen_nonlinear = false;
        for ((action, gt), gt_boxes) in ep.actions.iter().zip(&ep.steps).zip(&ep.step_boxes) {
            let out = entry.step_rollout(action)?;
            if (gt.info.events & NONLINEAR_EVENT_MASK) != 0 {
                seen_nonlinear = true;
            }
            let preds = sanitize_detections(&out.anticipated_detections, num_classes, cfg.resolution);
            let truths = frame_boxes_to_truths(gt_boxes, cfg.resolution);
            overall_eval.add_image(&preds, &truths);
            if seen_nonlinear {
                nonlinear_eval.add_image(&preds, &truths);
                nonlinear_frames += 1;
            } else {
                linear_eval.add_image(&preds, &truths);
                linear_frames += 1;
            }
        }
    }

    Ok(ForecastSplitMetrics {
        overall_map50: clean_f64(overall_eval.compute().map50 as f64),
        linear_map50: if linear_frames > 0 { clean_f64(linear_eval.compute().map50 as f64) } else { 0.0 },
        nonlinear_map50: if nonlinear_frames > 0 {
            clean_f64(nonlinear_eval.compute().map50 as f64)
        } else {
            0.0
        },
        linear_frames,
        nonlinear_frames,
    })
}

fn env_supports_2d_entity_gt_ids(env_name: &str) -> bool {
    !matches!(env_name, "fps3d" | "flight3d" | "racer3d")
}

fn sanitize_tracks(
    tracks: &[TrackedDetection],
    num_classes: usize,
    resolution: [u32; 2],
) -> Vec<TrackedDetection> {
    let (wf, hf) = (resolution[0] as f32, resolution[1] as f32);
    let mut out: Vec<TrackedDetection> = tracks
        .iter()
        .filter_map(|tr| {
            if (tr.class_id as usize) >= num_classes
                || ![tr.score, tr.bbox.x1, tr.bbox.y1, tr.bbox.x2, tr.bbox.y2].into_iter().all(f32::is_finite)
            {
                return None;
            }
            let (x1, y1) = (tr.bbox.x1.clamp(0.0, wf), tr.bbox.y1.clamp(0.0, hf));
            let (x2, y2) = (tr.bbox.x2.clamp(0.0, wf), tr.bbox.y2.clamp(0.0, hf));
            (x2 > x1 && y2 > y1).then_some(TrackedDetection {
                track_id: tr.track_id,
                age: tr.age,
                hits: tr.hits,
                class_id: tr.class_id,
                score: tr.score.clamp(0.0, 1.0),
                bbox: Xyxy::new(x1, y1, x2, y2),
            })
        })
        .collect();
    out.sort_unstable_by_key(|t| t.track_id);
    out
}

fn score_sustained_occlusion_and_identity<E: OmniEntry + ?Sized>(
    entry: &mut E,
    env_name: &str,
    cfg: &OmniBenchConfig,
    env_tag: u64,
    classes: &[&str],
    gt_episodes: &[GroundTruthEpisode],
    severity: u8,
) -> Result<(f64, Option<TrackingIdentityMetrics>)> {
    let num_classes = classes.len();
    let mut map_eval = Evaluator::new(num_classes);
    let score_gt_ids = env_supports_2d_entity_gt_ids(env_name);
    let mut id_switches = 0u64;
    let mut total_idtp = 0u64;
    let mut total_gt = 0u64;
    let mut total_pred = 0u64;
    let mut occlusion_reappearances = 0u64;
    let mut occlusion_reidentified = 0u64;
    let (mut seen_tracked_some, mut seen_tracked_none) = (false, false);

    for (ep_idx, ep) in gt_episodes.iter().enumerate() {
        entry.reset(&ep.ctx)?;
        let mut prev_unmatched_gt: Vec<(u64, u32, Xyxy)> = Vec::new();
        let mut next_synth_gt_id = 1_000_000u64;

        let mut last_pred_for_gt: HashMap<u64, u64> = HashMap::new();
        let mut last_visible_pred_for_gt: HashMap<u64, u64> = HashMap::new();
        let mut pre_occ_pred_for_gt: HashMap<u64, Option<u64>> = HashMap::new();
        let mut currently_occluded: HashMap<u64, bool> = HashMap::new();
        let mut pair_counts: BTreeMap<(u64, u64), u64> = BTreeMap::new();

        for (t, ((action, step), boxes)) in ep.actions.iter().zip(&ep.steps).zip(&ep.step_boxes).enumerate() {
            let seed = mix_seed(&[
                cfg.seed,
                env_tag,
                0x57E5_5001,
                OmniStressCondition::SustainedOcclusion.domain_tag(),
                severity as u64,
                ep_idx as u64,
                t as u64,
            ]);
            let corrupted =
                apply_stress(&step.frame, boxes, OmniStressCondition::SustainedOcclusion, severity, t, seed)?;
            let truths = frame_boxes_to_truths(boxes, cfg.resolution);

            let native_tracks =
                if let Some(raw_tracks) = entry.step_observe_tracked(&corrupted, Some(action))? {
                    seen_tracked_some = true;
                    let clean_tracks = sanitize_tracks(&raw_tracks, num_classes, cfg.resolution);
                    let dets: Vec<Detection> = clean_tracks
                        .iter()
                        .map(|tr| Detection { bbox: tr.bbox, score: tr.score, class: tr.class_id })
                        .collect();
                    map_eval.add_image(&dets, &truths);
                    Some(clean_tracks)
                } else {
                    seen_tracked_none = true;
                    let raw_dets = entry.step_observe(&corrupted, Some(action))?;
                    let clean_dets = sanitize_detections(&raw_dets, num_classes, cfg.resolution);
                    map_eval.add_image(&clean_dets, &truths);
                    None
                };
            if seen_tracked_some && seen_tracked_none {
                return Err(OmniBenchError::Entry(
                    "inconsistent step_observe_tracked: returned Some on one step and None on another".into(),
                ));
            }

            let Some(clean_tracks) = native_tracks else {
                continue;
            };
            if !score_gt_ids {
                continue;
            }

            let gt_tracked = assign_gt_ids(
                boxes,
                &step.info.entities,
                classes,
                cfg.resolution,
                &mut prev_unmatched_gt,
                &mut next_synth_gt_id,
            );

            // Determine which GT boxes are currently hidden under a blackout patch in `corrupted`.
            let gt_as_dets: Vec<Detection> =
                gt_tracked.iter().map(|&(_, cls, bbox)| Detection { bbox, score: 1.0, class: cls }).collect();
            let visible_gt = visible_under_occlusion(&corrupted, &step.frame, &gt_as_dets);

            total_gt += gt_tracked.len() as u64;
            total_pred += clean_tracks.len() as u64;

            // 1. Accumulate all eligible per-frame (gt_id, pred_id) trajectory overlaps for exact
            //    global IDF1 assignment, kept strictly separate from frame-level switch matching.
            let mut frame_pairs: BTreeSet<(u64, u64)> = BTreeSet::new();
            for &(gt_id, gcls, gbox) in &gt_tracked {
                for tr in &clean_tracks {
                    if tr.class_id == gcls {
                        let iou = box_iou(&gbox, &tr.bbox, IouKind::Iou);
                        if iou.is_finite() && iou >= 0.5 && frame_pairs.insert((gt_id, tr.track_id)) {
                            *pair_counts.entry((gt_id, tr.track_id)).or_insert(0) += 1;
                        }
                    }
                }
            }

            // 2. Frame-level 1-to-1 matching for ID switches and post-occlusion re-ID checks.
            let matches = match_gt_to_tracks(&gt_tracked, &clean_tracks, 0.5);
            let mut matched_gt_map: HashMap<u64, u64> = HashMap::with_capacity(matches.len());
            for (gi, pi) in matches {
                let gt_id = gt_tracked[gi].0;
                let pred_id = clean_tracks[pi].track_id;
                matched_gt_map.insert(gt_id, pred_id);
                if let Some(prev_pid) = last_pred_for_gt.insert(gt_id, pred_id)
                    && prev_pid != pred_id
                {
                    id_switches += 1;
                }
            }

            // 3. Post-occlusion re-ID: capture pre-occlusion ID ONLY from prior visible frames and
            //    count every GT visible -> occluded -> visible transition in the common denominator.
            for &(gt_id, cls, bbox) in &gt_tracked {
                let is_visible =
                    visible_gt.iter().any(|v| v.class == cls && box_iou(&v.bbox, &bbox, IouKind::Iou) > 0.99);
                if !is_visible {
                    let was_occluded = currently_occluded.insert(gt_id, true).unwrap_or(false);
                    if !was_occluded {
                        pre_occ_pred_for_gt.insert(gt_id, last_visible_pred_for_gt.get(&gt_id).copied());
                    }
                } else {
                    let was_occluded = currently_occluded.insert(gt_id, false).unwrap_or(false);
                    if was_occluded {
                        occlusion_reappearances += 1;
                        if let Some(Some(pre_pid)) = pre_occ_pred_for_gt.remove(&gt_id)
                            && matched_gt_map.get(&gt_id) == Some(&pre_pid)
                        {
                            occlusion_reidentified += 1;
                        }
                    }
                    if let Some(&pid) = matched_gt_map.get(&gt_id) {
                        last_visible_pred_for_gt.insert(gt_id, pid);
                    }
                }
            }
        }

        if seen_tracked_some && score_gt_ids {
            total_idtp += optimal_max_bipartite_matches(&pair_counts);
        }
    }

    let map50 = clean_f64(map_eval.compute().map50 as f64);
    if !seen_tracked_some || !score_gt_ids {
        return Ok((map50, None));
    }

    let denom = total_gt + total_pred;
    let idf1 = if denom > 0 { clean_f64((2 * total_idtp) as f64 / denom as f64) } else { 0.0 };
    let post_occlusion_reid = (occlusion_reappearances > 0)
        .then(|| clean_f64(occlusion_reidentified as f64 / occlusion_reappearances as f64));

    Ok((
        map50,
        Some(TrackingIdentityMetrics { id_switches, idf1, post_occlusion_reid, occlusion_reappearances }),
    ))
}

pub(in crate::omni) fn assign_gt_ids(
    boxes: &[FrameBox],
    entities: &[EntityState],
    classes: &[&str],
    resolution: [u32; 2],
    prev_unmatched: &mut Vec<(u64, u32, Xyxy)>,
    next_synth_id: &mut u64,
) -> Vec<(u64, u32, Xyxy)> {
    let valid_boxes: Vec<(u32, Xyxy)> = boxes
        .iter()
        .filter_map(|fb| {
            let bbox = frame_box_to_xyxy(fb, resolution);
            (bbox.x2 > bbox.x1 && bbox.y2 > bbox.y1).then_some((fb.class_id, bbox))
        })
        .collect();
    let active_ents: Vec<&EntityState> = entities.iter().filter(|e| e.active).collect();

    let mut pairs: Vec<(f32, usize, usize)> = Vec::new();
    for (bi, &(cls, bbox)) in valid_boxes.iter().enumerate() {
        let bx = 0.5 * (bbox.x1 + bbox.x2);
        let by = 0.5 * (bbox.y1 + bbox.y2);
        let max_r = (0.5 * (bbox.x2 - bbox.x1).max(bbox.y2 - bbox.y1)).max(2.5);
        let max_r2 = max_r * max_r;
        let cls_name = classes.get(cls as usize).copied();
        for (ei, ent) in active_ents.iter().enumerate() {
            if let Some(cname) = cls_name
                && classes.contains(&ent.kind.as_str())
                && ent.kind != cname
            {
                continue;
            }
            let dx = bx - ent.x;
            let dy = by - ent.y;
            let d2 = dx * dx + dy * dy;
            if d2.is_finite() && d2 <= max_r2 {
                pairs.push((d2, bi, ei));
            }
        }
    }
    pairs
        .sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));

    let mut box_ids: Vec<Option<u64>> = vec![None; valid_boxes.len()];
    let mut used_ent = vec![false; active_ents.len()];
    for (_, bi, ei) in pairs {
        if box_ids[bi].is_none() && !used_ent[ei] {
            box_ids[bi] = Some(active_ents[ei].id as u64);
            used_ent[ei] = true;
        }
    }

    // Fallback persistent synthetic IDs for unlisted static/extra boxes (e.g., breakout bricks).
    let mut used_prev = vec![false; prev_unmatched.len()];
    let mut next_unmatched = Vec::new();
    for (bi, &(cls, bbox)) in valid_boxes.iter().enumerate() {
        if box_ids[bi].is_some() {
            continue;
        }
        let mut best: Option<(f32, usize)> = None;
        for (pi, &(_, pcls, pbox)) in prev_unmatched.iter().enumerate() {
            if used_prev[pi] || pcls != cls {
                continue;
            }
            let iou = box_iou(&bbox, &pbox, IouKind::Iou);
            if iou >= 0.5 && best.is_none_or(|(b_iou, _)| iou > b_iou) {
                best = Some((iou, pi));
            }
        }
        let id = if let Some((_, pi)) = best {
            used_prev[pi] = true;
            prev_unmatched[pi].0
        } else {
            let id = *next_synth_id;
            *next_synth_id += 1;
            id
        };
        box_ids[bi] = Some(id);
        next_unmatched.push((id, cls, bbox));
    }
    *prev_unmatched = next_unmatched;

    valid_boxes.into_iter().zip(box_ids).map(|((cls, bbox), id)| (id.expect("assigned"), cls, bbox)).collect()
}

fn match_gt_to_tracks(
    gt: &[(u64, u32, Xyxy)],
    tracks: &[TrackedDetection],
    min_iou: f32,
) -> Vec<(usize, usize)> {
    let mut pairs: Vec<(f32, usize, usize)> = Vec::new();
    for (gi, &(_, gcls, gbox)) in gt.iter().enumerate() {
        for (pi, tr) in tracks.iter().enumerate() {
            if tr.class_id != gcls {
                continue;
            }
            let iou = box_iou(&gbox, &tr.bbox, IouKind::Iou);
            if iou.is_finite() && iou >= min_iou {
                pairs.push((iou, gi, pi));
            }
        }
    }
    pairs
        .sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));
    let mut used_g = vec![false; gt.len()];
    let mut used_p = vec![false; tracks.len()];
    let mut out = Vec::new();
    for (_, gi, pi) in pairs {
        if !used_g[gi] && !used_p[pi] {
            used_g[gi] = true;
            used_p[pi] = true;
            out.push((gi, pi));
        }
    }
    out
}

/// Exact zero-`libm` rectangular Hungarian maximum-weight bipartite matching for IDF1.
fn optimal_max_bipartite_matches(pair_counts: &BTreeMap<(u64, u64), u64>) -> u64 {
    if pair_counts.is_empty() {
        return 0;
    }
    let mut gt_ids: Vec<u64> = pair_counts.keys().map(|&(g, _)| g).collect();
    gt_ids.sort_unstable();
    gt_ids.dedup();
    let mut pred_ids: Vec<u64> = pair_counts.keys().map(|&(_, p)| p).collect();
    pred_ids.sort_unstable();
    pred_ids.dedup();

    let (ng, np) = (gt_ids.len(), pred_ids.len());
    let transpose = ng > np;
    let (n, m) = if transpose { (np, ng) } else { (ng, np) };
    let max_w: i64 = pair_counts.values().copied().max().unwrap_or(0) as i64;
    let mut cost = vec![vec![max_w; m]; n];
    for (&(g, p), &w) in pair_counts {
        let gi = gt_ids.binary_search(&g).expect("gt id present");
        let pi = pred_ids.binary_search(&p).expect("pred id present");
        let (r, c) = if transpose { (pi, gi) } else { (gi, pi) };
        cost[r][c] = max_w - (w as i64);
    }

    let mut u = vec![0i64; n + 1];
    let mut v = vec![0i64; m + 1];
    let mut p = vec![0usize; m + 1];
    let mut way = vec![0usize; m + 1];

    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![i64::MAX; m + 1];
        let mut used = vec![false; m + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = i64::MAX;
            let mut j1 = 0usize;
            for j in 1..=m {
                if !used[j] {
                    let cur = cost[i0 - 1][j - 1] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=m {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    let mut total_w = 0u64;
    for j in 1..=m {
        if p[j] != 0 {
            let w = max_w - cost[p[j] - 1][j - 1];
            if w > 0 {
                total_w += w as u64;
            }
        }
    }
    total_w
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optimal_max_bipartite_matches_beats_greedy_on_id_swap_matrix() {
        // Greedy selects (1,1)=9, blocking (1,2)=8 and (2,1)=8; optimal selects 8 + 8 = 16.
        let mut pairs = BTreeMap::new();
        pairs.insert((1, 1), 9);
        pairs.insert((1, 2), 8);
        pairs.insert((2, 1), 8);
        assert_eq!(optimal_max_bipartite_matches(&pairs), 16);

        // Rectangular transpose case (more GT trajectories than predicted trajectories).
        let mut rect = BTreeMap::new();
        rect.insert((1, 10), 7);
        rect.insert((2, 10), 6);
        rect.insert((2, 20), 6);
        rect.insert((3, 20), 5);
        assert_eq!(optimal_max_bipartite_matches(&rect), 13);
    }
}
