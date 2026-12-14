//! Counterfactual Pixel ACS and Object-Level ACS (class-0 actor centroid sensitivity) for Axis 4.

use folo_data::Image;
use folo_data::world::{Action, FrameBox};
use folo_vision::Detection;
use rayon::prelude::*;

use super::{env_err, sanitize_detection, validate_step_out};
use crate::omni::config::OmniBenchConfig;
use crate::omni::{OmniBenchError, OmniEntry, OmniStepOut, Result};
use crate::world::WorldRolloutContext;
use crate::world::eval::{CfPrefix, CfPrefixSpec, build_cf_prefix, score_pixel_cf_frames};
use crate::world::report::clean_f64;

pub(super) struct CounterfactualSummary {
    pub(super) acs_accuracy: Option<f64>,
    pub(super) acs_divergence: f64,
    pub(super) object_acs_accuracy: Option<f64>,
}

struct CounterfactualCase {
    ctx: WorldRolloutContext,
    action_1: Action,
    action_2: Action,
    gt_1_frames: Vec<Image>,
    gt_2_frames: Vec<Image>,
    gt_1_boxes: Vec<Vec<FrameBox>>,
    gt_2_boxes: Vec<Vec<FrameBox>>,
}

pub(super) fn evaluate_counterfactuals<E: OmniEntry + ?Sized>(
    env_name: &str,
    env_tag: u64,
    cfg: &OmniBenchConfig,
    num_classes: usize,
    expected_frames: bool,
    entry: &mut E,
) -> Result<CounterfactualSummary> {
    if cfg.counterfactual_pairs == 0 {
        return Ok(CounterfactualSummary {
            acs_accuracy: None,
            acs_divergence: 0.0,
            object_acs_accuracy: None,
        });
    }

    let cf_horizon = cfg.horizon.clamp(1, 8);
    let cases: Vec<CounterfactualCase> = (0..cfg.counterfactual_pairs)
        .into_par_iter()
        .map(|pair_idx| generate_counterfactual_case(env_name, env_tag, pair_idx, cf_horizon, cfg))
        .collect::<Result<Vec<_>>>()?;

    let (mut pixel_eligible, mut pixel_matched, mut pixel_pairs_scored) = (0u64, 0u64, 0u64);
    let mut acs_div_sum = 0.0f64;
    let (mut obj_eligible, mut obj_matched) = (0u64, 0u64);

    for case in &cases {
        entry.reset(&case.ctx)?;
        let (pred_1, pred_2) = if let Some(mut forked) = entry.fork() {
            let p1 = rollout_cf_branch(entry, &case.action_1, cf_horizon, cfg.resolution)?;
            let p2 = rollout_cf_branch(forked.as_mut(), &case.action_2, cf_horizon, cfg.resolution)?;
            (p1, p2)
        } else {
            let p1 = rollout_cf_branch(entry, &case.action_1, cf_horizon, cfg.resolution)?;
            entry.reset(&case.ctx)?;
            let p2 = rollout_cf_branch(entry, &case.action_2, cf_horizon, cfg.resolution)?;
            (p1, p2)
        };

        let all_some = pred_1.iter().chain(&pred_2).all(|p| p.frame.is_some());
        let all_none = pred_1.iter().chain(&pred_2).all(|p| p.frame.is_none());
        if !all_some && !all_none {
            return Err(OmniBenchError::Entry(
                "inconsistent frame output during counterfactual rollout".into(),
            ));
        }
        if all_some != expected_frames {
            return Err(OmniBenchError::Entry(
                "inconsistent frame output: counterfactual step_rollout frame presence must match rollout"
                    .into(),
            ));
        }
        if all_some {
            pixel_pairs_scored += 1;
            let p1_refs: Vec<&Image> = pred_1.iter().map(|p| p.frame.as_ref().unwrap()).collect();
            let p2_refs: Vec<&Image> = pred_2.iter().map(|p| p.frame.as_ref().unwrap()).collect();
            let ev = score_pixel_cf_frames(&p1_refs, &p2_refs, &case.gt_1_frames, &case.gt_2_frames)
                .map_err(env_err)?;
            pixel_eligible += u64::from(ev.eligible);
            pixel_matched += u64::from(ev.matched);
            acs_div_sum += ev.acs_div;
        }

        let (o_elig, o_matched) = score_object_cf_pair(
            &pred_1,
            &pred_2,
            &case.gt_1_boxes,
            &case.gt_2_boxes,
            cfg.resolution,
            num_classes,
        );
        obj_eligible += u64::from(o_elig);
        obj_matched += u64::from(o_matched);
    }

    Ok(CounterfactualSummary {
        acs_accuracy: (pixel_eligible > 0).then(|| clean_f64(pixel_matched as f64 / pixel_eligible as f64)),
        acs_divergence: if pixel_pairs_scored > 0 {
            clean_f64(acs_div_sum / pixel_pairs_scored as f64)
        } else {
            0.0
        },
        object_acs_accuracy: (obj_eligible > 0).then(|| clean_f64(obj_matched as f64 / obj_eligible as f64)),
    })
}

fn generate_counterfactual_case(
    env_name: &str,
    env_tag: u64,
    pair_idx: usize,
    cf_horizon: usize,
    cfg: &OmniBenchConfig,
) -> Result<CounterfactualCase> {
    let CfPrefix { ctx, env, action_1, action_2 } = build_cf_prefix(&CfPrefixSpec {
        env_name,
        env_tag,
        pair_idx,
        context_len: cfg.context_len,
        cf_horizon,
        resolution: cfg.resolution,
        seed: cfg.seed,
        policy: &cfg.policy,
        continuous: cfg.continuous.then_some(true),
    })
    .map_err(env_err)?;

    let (mut gt_env_1, mut gt_env_2) = (env.clone_box(), env);
    let (mut gt_1_frames, mut gt_2_frames) = (Vec::with_capacity(cf_horizon), Vec::with_capacity(cf_horizon));
    let (mut gt_1_boxes, mut gt_2_boxes) = (Vec::with_capacity(cf_horizon), Vec::with_capacity(cf_horizon));
    for _ in 0..cf_horizon {
        gt_1_frames.push(gt_env_1.step(&action_1).frame);
        gt_1_boxes.push(gt_env_1.render_boxes());
        gt_2_frames.push(gt_env_2.step(&action_2).frame);
        gt_2_boxes.push(gt_env_2.render_boxes());
    }
    Ok(CounterfactualCase { ctx, action_1, action_2, gt_1_frames, gt_2_frames, gt_1_boxes, gt_2_boxes })
}

fn rollout_cf_branch<E: OmniEntry + ?Sized>(
    entry: &mut E,
    action: &Action,
    steps: usize,
    resolution: [u32; 2],
) -> Result<Vec<OmniStepOut>> {
    let mut out = Vec::with_capacity(steps);
    for _ in 0..steps {
        let step = entry.step_rollout(action)?;
        validate_step_out("step_rollout", &step, resolution)?;
        out.push(step);
    }
    Ok(out)
}

fn score_object_cf_pair(
    pred_1: &[OmniStepOut],
    pred_2: &[OmniStepOut],
    gt_1_boxes: &[Vec<FrameBox>],
    gt_2_boxes: &[Vec<FrameBox>],
    resolution: [u32; 2],
    num_classes: usize,
) -> (bool, bool) {
    const GT_DIV_EPS: f64 = 1e-6;
    let (mut diverging_steps, mut missing_pred) = (0u64, false);
    let (mut sum_d11, mut sum_d22, mut sum_d12, mut sum_d21) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);

    for t in 0..gt_1_boxes.len() {
        let (Some((g1x, g1y)), Some((g2x, g2y))) =
            (gt_actor_centroid(&gt_1_boxes[t]), gt_actor_centroid(&gt_2_boxes[t]))
        else {
            continue;
        };
        if dist2d(g1x, g1y, g2x, g2y) <= GT_DIV_EPS {
            continue;
        }
        diverging_steps += 1;
        let p1 = best_pred_actor_centroid(&pred_1[t].anticipated_detections, num_classes, resolution);
        let p2 = best_pred_actor_centroid(&pred_2[t].anticipated_detections, num_classes, resolution);
        match (p1, p2) {
            (Some((p1x, p1y)), Some((p2x, p2y))) => {
                sum_d11 += dist2d(p1x, p1y, g1x, g1y);
                sum_d22 += dist2d(p2x, p2y, g2x, g2y);
                sum_d12 += dist2d(p1x, p1y, g2x, g2y);
                sum_d21 += dist2d(p2x, p2y, g1x, g1y);
            }
            _ => missing_pred = true,
        }
    }

    let eligible = diverging_steps > 0;
    (eligible, eligible && !missing_pred && (sum_d11 + sum_d22) < (sum_d12 + sum_d21))
}

#[inline]
fn dist2d(ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
    ((ax - bx).powi(2) + (ay - by).powi(2)).sqrt()
}

fn gt_actor_centroid(boxes: &[FrameBox]) -> Option<(f64, f64)> {
    boxes
        .iter()
        .find(|b| {
            b.class_id == 0
                && [b.cx, b.cy, b.w, b.h].into_iter().all(f32::is_finite)
                && b.w > 0.0
                && b.h > 0.0
        })
        .map(|b| (b.cx as f64, b.cy as f64))
}

fn best_pred_actor_centroid(
    dets: &[Detection],
    num_classes: usize,
    resolution: [u32; 2],
) -> Option<(f64, f64)> {
    let (wf, hf) = (resolution[0] as f64, resolution[1] as f64);
    if wf <= 0.0 || hf <= 0.0 {
        return None;
    }
    let best = dets
        .iter()
        .filter_map(|d| sanitize_detection(d, num_classes, resolution))
        .filter(|d| d.class == 0)
        .max_by(|a, b| {
            a.score
                .total_cmp(&b.score)
                .then_with(|| b.bbox.x1.total_cmp(&a.bbox.x1))
                .then_with(|| b.bbox.y1.total_cmp(&a.bbox.y1))
                .then_with(|| b.bbox.x2.total_cmp(&a.bbox.x2))
                .then_with(|| b.bbox.y2.total_cmp(&a.bbox.y2))
        })?;
    Some((
        ((best.bbox.x1 as f64 + best.bbox.x2 as f64) * 0.5) / wf,
        ((best.bbox.y1 as f64 + best.bbox.y2 as f64) * 0.5) / hf,
    ))
}
