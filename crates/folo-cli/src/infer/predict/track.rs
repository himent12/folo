//! ByteTrack multi-object tracking setup and calibrated-threshold gating for `folo predict`.

use std::collections::{BTreeMap, HashMap, HashSet};

use folo_vision::fusion::ScoreRule;
use folo_vision::model::HeadMode;
use folo_vision::{ByteTracker, Detection, TrackConfig, TrackedDetection};

use crate::cli::PredictArgs;
use crate::output::CliError;

use super::super::{check_pos, check_unit, invalid_config};

/// Builds and validates [`TrackConfig`] when `--track` is enabled.
pub(super) fn build_track_config(args: &PredictArgs) -> Result<Option<TrackConfig>, CliError> {
    if !args.track {
        return Ok(None);
    }
    let d = TrackConfig::default();
    let high_thresh = args.track_high_thresh.unwrap_or(d.high_thresh);
    let low_thresh = args.track_low_thresh.unwrap_or_else(|| d.low_thresh.min(high_thresh));
    let new_track_thresh = args.track_new_thresh.unwrap_or_else(|| d.new_track_thresh.max(high_thresh));
    let match_iou = args.track_match_iou.unwrap_or(d.match_iou);
    for (flag, v) in [
        ("--track-high-thresh", high_thresh),
        ("--track-low-thresh", low_thresh),
        ("--track-new-thresh", new_track_thresh),
        ("--track-match-iou", match_iou),
    ] {
        check_unit("predict", flag, v)?;
    }
    let min_hits = args.track_min_hits.unwrap_or(d.min_hits);
    check_pos("predict", "--track-min-hits", u64::from(min_hits))?;
    let cfg = TrackConfig {
        high_thresh,
        low_thresh,
        new_track_thresh,
        match_iou,
        track_buffer: args.track_buffer.unwrap_or(d.track_buffer),
        min_hits,
        class_aware: !args.track_class_agnostic,
        ..d
    };
    cfg.validate().map_err(|e| invalid_config("predict", e.to_string()))?;
    Ok(Some(cfg))
}

/// Detector confidence floor when ByteTrack is active so stage-2 detections down to `low_thresh` survive pre-NMS.
pub(super) fn track_det_conf(
    pred_conf: f32,
    low_thresh: f32,
    score_rule: ScoreRule,
    head_mode: HeadMode,
) -> f32 {
    let target = pred_conf.min(low_thresh);
    if target <= 0.0 {
        return 0.0;
    }
    let strict_floor = target.next_down().max(0.0);
    if head_mode == HeadMode::O2m && score_rule.is_calibrated() {
        let p = (target as f64).clamp(1e-6, 1.0 - 1e-6);
        let logit = (p / (1.0 - p)).ln() - 1.5;
        ((1.0 / (1.0 + (-logit).exp())) as f32).min(strict_floor).max(0.0)
    } else {
        strict_floor
    }
}

/// Filters and stages detections before [`ByteTracker::update`] when calibrated per-class thresholds are active.
pub(super) fn filter_detections_for_tracker(
    detections: &[Detection],
    tc: &TrackConfig,
    has_active_tracks: bool,
    global_conf: f32,
    per_class: &BTreeMap<u32, f32>,
) -> (Vec<Detection>, HashMap<u32, f32>) {
    let (mut kept, mut demoted, mut used_low_bits) =
        (Vec::with_capacity(detections.len()), Vec::new(), HashSet::new());
    let allow_stage2 = has_active_tracks && tc.low_thresh < tc.high_thresh;

    for &d in detections {
        if !d.score.is_finite() {
            continue;
        }
        let cls_thresh = per_class.get(&d.class).copied().unwrap_or(global_conf);
        if d.score >= cls_thresh {
            if d.score >= tc.low_thresh && d.score < tc.high_thresh {
                used_low_bits.insert(d.score.to_bits());
            }
            kept.push(d);
        } else if allow_stage2 && d.score >= tc.low_thresh {
            if d.score < tc.high_thresh {
                used_low_bits.insert(d.score.to_bits());
                kept.push(d);
            } else {
                demoted.push(d);
            }
        }
    }

    let mut restore_scores = HashMap::new();
    if !demoted.is_empty() {
        demoted.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
        let mut cursor = tc.high_thresh.next_down();
        for mut d in demoted {
            while cursor >= tc.low_thresh && used_low_bits.contains(&cursor.to_bits()) {
                cursor = cursor.next_down();
            }
            if cursor < tc.low_thresh || !cursor.is_finite() {
                break;
            }
            let (real, bits) = (d.score, cursor.to_bits());
            d.score = cursor;
            used_low_bits.insert(bits);
            restore_scores.insert(bits, real);
            kept.push(d);
            cursor = cursor.next_down();
        }
    }
    (kept, restore_scores)
}

/// Runs one tracker update step, applying optional calibrated per-class gating while preserving real scores.
pub(super) fn step_tracker(
    trk: &mut ByteTracker,
    detections: &[Detection],
    calibrated_gate: Option<&(f32, BTreeMap<u32, f32>)>,
) -> Vec<TrackedDetection> {
    let Some((global_conf, per_class)) = calibrated_gate else {
        return trk.update(detections);
    };
    let (filtered, restore) = filter_detections_for_tracker(
        detections,
        trk.config(),
        trk.active_count() > 0,
        *global_conf,
        per_class,
    );
    let mut active = trk.update(&filtered);
    if !restore.is_empty() {
        for tr in &mut active {
            if let Some(&real) = restore.get(&tr.score.to_bits()) {
                tr.score = real;
            }
        }
    }
    active
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calibrated_thresholds_gate_track_admission_and_preserve_stage2_recovery() {
        let det = |class, score, x1, y1, x2, y2| Detection {
            bbox: folo_vision::Xyxy { x1, y1, x2, y2 },
            score,
            class,
        };
        let mk = |high_thresh, low_thresh, new_track_thresh| {
            ByteTracker::new(TrackConfig { high_thresh, low_thresh, new_track_thresh, ..Default::default() })
                .unwrap()
        };
        let frame0 = [det(0, 0.002, 10.0, 10.0, 30.0, 30.0), det(1, 0.006, 40.0, 40.0, 60.0, 60.0)];

        let mut trk = mk(0.001, 0.0, 0.001);
        assert!(
            step_tracker(&mut trk, &frame0, Some(&(1.0, BTreeMap::from([(0, 1.0), (1, 1.0)])))).is_empty()
        );

        let mut trk = mk(0.001, 0.0, 0.001);
        let mixed = (0.0, BTreeMap::from([(0, 0.0), (1, 1.0)]));
        for _ in 0..2 {
            let out = step_tracker(&mut trk, &frame0, Some(&mixed));
            assert_eq!((out.len(), out[0].class_id), (1, 0));
        }

        let mut trk = mk(0.5, 0.1, 0.6);
        let cal = (0.8, BTreeMap::from([(0, 0.8)]));
        let t0 = step_tracker(&mut trk, &[det(0, 0.85, 10.0, 10.0, 50.0, 50.0)], Some(&cal));
        assert_eq!(t0.len(), 1);
        let id = t0[0].track_id;

        let t1 = step_tracker(
            &mut trk,
            &[det(0, 0.65, 11.0, 10.0, 51.0, 50.0), det(0, 0.72, 120.0, 120.0, 160.0, 160.0)],
            Some(&cal),
        );
        assert_eq!((t1.len(), t1[0].track_id, t1[0].score), (1, id, 0.65));

        let t2 = step_tracker(&mut trk, &[det(0, 0.25, 12.0, 10.0, 52.0, 50.0)], Some(&cal));
        assert_eq!((t2.len(), t2[0].track_id, t2[0].score), (1, id, 0.25));

        let mut trk = mk(0.5, 0.5, 0.5);
        assert_eq!(step_tracker(&mut trk, &[det(0, 0.9, 10.0, 10.0, 50.0, 50.0)], Some(&cal)).len(), 1);
        assert!(step_tracker(&mut trk, &[det(0, 0.6, 10.0, 10.0, 50.0, 50.0)], Some(&cal)).is_empty());

        // Clip reset clears active tracks and restarts track IDs cleanly from 1.
        trk.reset();
        let after = step_tracker(&mut trk, &[det(0, 0.9, 10.0, 10.0, 50.0, 50.0)], Some(&cal));
        assert_eq!((after.len(), after[0].track_id, after[0].hits), (1, 1, 1));
    }
}
