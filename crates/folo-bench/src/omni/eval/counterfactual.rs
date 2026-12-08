//! Counterfactual Pixel ACS and Object-Level ACS (class-0 actor centroid sensitivity) for Axis 4.

use folo_data::world::{Action, ActionSpace, EnvConfig, FrameBox, Policy, ScriptedPolicy, create_env, l1};
use folo_data::{Image, Rng, mix_seed};
use folo_vision::Detection;
use rayon::prelude::*;

use super::{clean_f64, env_err, sanitize_detection, validate_step_out};
use crate::omni::config::OmniBenchConfig;
use crate::omni::{OmniBenchError, OmniEntry, OmniStepOut, Result};
use crate::world::WorldRolloutContext;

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

    let mut pixel_eligible = 0u64;
    let mut pixel_matched = 0u64;
    let mut acs_div_sum = 0.0f64;
    let mut pixel_pairs_scored = 0u64;

    let mut obj_eligible = 0u64;
    let mut obj_matched = 0u64;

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

        let has_frames_1 = pred_1.iter().all(|p| p.frame.is_some());
        let has_frames_2 = pred_2.iter().all(|p| p.frame.is_some());
        let no_frames_1 = pred_1.iter().all(|p| p.frame.is_none());
        let no_frames_2 = pred_2.iter().all(|p| p.frame.is_none());
        if !(has_frames_1 && has_frames_2) && !(no_frames_1 && no_frames_2) {
            return Err(OmniBenchError::Entry(
                "inconsistent frame output during counterfactual rollout".into(),
            ));
        }
        if has_frames_1 != expected_frames {
            return Err(OmniBenchError::Entry(
                "inconsistent frame output: counterfactual step_rollout frame presence must match rollout"
                    .into(),
            ));
        }
        if has_frames_1 {
            pixel_pairs_scored += 1;
            let (elig, matched, div) =
                score_pixel_cf_pair(&pred_1, &pred_2, &case.gt_1_frames, &case.gt_2_frames)?;
            if elig {
                pixel_eligible += 1;
                if matched {
                    pixel_matched += 1;
                }
            }
            acs_div_sum += div;
        }

        let (o_elig, o_matched) = score_object_cf_pair(
            &pred_1,
            &pred_2,
            &case.gt_1_boxes,
            &case.gt_2_boxes,
            cfg.resolution,
            num_classes,
        );
        if o_elig {
            obj_eligible += 1;
            if o_matched {
                obj_matched += 1;
            }
        }
    }

    let acs_accuracy = (pixel_eligible > 0).then(|| clean_f64(pixel_matched as f64 / pixel_eligible as f64));
    let acs_divergence =
        if pixel_pairs_scored > 0 { clean_f64(acs_div_sum / pixel_pairs_scored as f64) } else { 0.0 };
    let object_acs_accuracy = (obj_eligible > 0).then(|| clean_f64(obj_matched as f64 / obj_eligible as f64));

    Ok(CounterfactualSummary { acs_accuracy, acs_divergence, object_acs_accuracy })
}

fn generate_counterfactual_case(
    env_name: &str,
    env_tag: u64,
    pair_idx: usize,
    cf_horizon: usize,
    cfg: &OmniBenchConfig,
) -> Result<CounterfactualCase> {
    let min_warmup = cfg.context_len - 1;
    let extra_warmup = (pair_idx % 4) * 2;
    let env_cfg = EnvConfig {
        resolution: cfg.resolution,
        fps: 15.0,
        max_steps: (min_warmup + extra_warmup + cf_horizon + 32) as u32,
        continuous: cfg.continuous.then_some(true),
    };
    let mut env = create_env(env_name, env_cfg.clone()).map_err(env_err)?;
    let action_space = env.action_space();
    let episode_seed = mix_seed(&[cfg.seed, env_tag, 0xCF01_0001, pair_idx as u64]);
    let mut policy_rng = Rng::derive(&[cfg.seed, env_tag, 0xCF02_0001, pair_idx as u64]);
    let mut policy = ScriptedPolicy::new(cfg.policy.clone());
    policy.reset();

    let init = env.reset(episode_seed);
    let mut all_frames = Vec::with_capacity(min_warmup + extra_warmup + 1);
    let mut prefix_actions = Vec::with_capacity(min_warmup + extra_warmup);
    all_frames.push(init.frame);
    let mut cur_info = init.info;
    let mut cur_done = init.done;

    for step in 0..(min_warmup + extra_warmup) {
        if step >= min_warmup && cur_done.is_done() {
            break;
        }
        let action = policy.act(env_name, &action_space, &cur_info, &mut policy_rng);
        let out = env.step(&action);
        prefix_actions.push(action);
        all_frames.push(out.frame);
        cur_info = out.info;
        cur_done = out.done;
    }

    let frame_start = all_frames.len().saturating_sub(cfg.context_len);
    let context_frames = all_frames[frame_start..].to_vec();
    let act_start = prefix_actions.len().saturating_sub(cfg.context_len - 1);
    let context_actions = prefix_actions[act_start..].to_vec();

    let (action_1, action_2) = contrasting_action_pair(env_name, &action_space, pair_idx);
    let mut gt_env_1 = env.clone_box();
    let mut gt_env_2 = env.clone_box();
    let mut gt_1_frames = Vec::with_capacity(cf_horizon);
    let mut gt_2_frames = Vec::with_capacity(cf_horizon);
    let mut gt_1_boxes = Vec::with_capacity(cf_horizon);
    let mut gt_2_boxes = Vec::with_capacity(cf_horizon);
    for _ in 0..cf_horizon {
        gt_1_frames.push(gt_env_1.step(&action_1).frame);
        gt_1_boxes.push(gt_env_1.render_boxes());
        gt_2_frames.push(gt_env_2.step(&action_2).frame);
        gt_2_boxes.push(gt_env_2.render_boxes());
    }

    let ctx = WorldRolloutContext {
        env_name: env_name.to_string(),
        env_config: env_cfg,
        action_space,
        episode_seed,
        prefix_actions,
        context_frames,
        context_actions,
    };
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
        validate_step_out(&step, resolution)?;
        out.push(step);
    }
    Ok(out)
}

fn score_pixel_cf_pair(
    pred_1: &[OmniStepOut],
    pred_2: &[OmniStepOut],
    gt_1: &[Image],
    gt_2: &[Image],
) -> Result<(bool, bool, f64)> {
    let n = gt_1.len().max(1) as f64;
    let per_step: Vec<[f64; 6]> = (0..gt_1.len())
        .into_par_iter()
        .map(|t| {
            let p1 = pred_1[t].frame.as_ref().expect("frame presence validated");
            let p2 = pred_2[t].frame.as_ref().expect("frame presence validated");
            Ok([
                l1(p1, &gt_1[t]).map_err(env_err)?,
                l1(p2, &gt_2[t]).map_err(env_err)?,
                l1(p1, &gt_2[t]).map_err(env_err)?,
                l1(p2, &gt_1[t]).map_err(env_err)?,
                l1(p1, p2).map_err(env_err)?,
                l1(&gt_1[t], &gt_2[t]).map_err(env_err)?,
            ])
        })
        .collect::<Result<Vec<_>>>()?;

    let (mut l1_11, mut l1_22, mut l1_12, mut l1_21, mut acs_div, mut gt_div) =
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for s in per_step {
        l1_11 += s[0];
        l1_22 += s[1];
        l1_12 += s[2];
        l1_21 += s[3];
        acs_div += s[4];
        gt_div += s[5];
    }
    let eligible = (gt_div / n) > 0.0;
    let matched = eligible && (l1_11 + l1_22) < (l1_12 + l1_21);
    Ok((eligible, matched, acs_div / n))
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
    let mut diverging_steps = 0u64;
    let mut missing_pred = false;
    let mut sum_d11 = 0.0f64;
    let mut sum_d22 = 0.0f64;
    let mut sum_d12 = 0.0f64;
    let mut sum_d21 = 0.0f64;

    for t in 0..gt_1_boxes.len() {
        let Some((g1x, g1y)) = gt_actor_centroid(&gt_1_boxes[t]) else {
            continue;
        };
        let Some((g2x, g2y)) = gt_actor_centroid(&gt_2_boxes[t]) else {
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
            _ => {
                // Missing predicted actor on any diverging counterfactual step fails the pair so an entry
                // cannot suppress detections on hard steps to let one easy step win Object ACS.
                missing_pred = true;
            }
        }
    }

    let eligible = diverging_steps > 0;
    let matched = eligible && !missing_pred && (sum_d11 + sum_d22) < (sum_d12 + sum_d21);
    (eligible, matched)
}

#[inline]
fn dist2d(ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
    let dx = ax - bx;
    let dy = ay - by;
    (dx * dx + dy * dy).sqrt()
}

fn gt_actor_centroid(boxes: &[FrameBox]) -> Option<(f64, f64)> {
    boxes
        .iter()
        .find(|b| {
            b.class_id == 0
                && b.cx.is_finite()
                && b.cy.is_finite()
                && b.w.is_finite()
                && b.h.is_finite()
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
    let wf = resolution[0] as f64;
    let hf = resolution[1] as f64;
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
    let cx = ((best.bbox.x1 as f64 + best.bbox.x2 as f64) * 0.5) / wf;
    let cy = ((best.bbox.y1 as f64 + best.bbox.y2 as f64) * 0.5) / hf;
    Some((cx, cy))
}

fn contrasting_action_pair(env_name: &str, space: &ActionSpace, pair_idx: usize) -> (Action, Action) {
    match (env_name, space) {
        ("arena", ActionSpace::Discrete { .. }) => {
            const PAIRS: [(u32, u32); 4] = [(1, 2), (3, 4), (5, 8), (6, 7)];
            let (a, b) = PAIRS[pair_idx % PAIRS.len()];
            (Action::Discrete(a), Action::Discrete(b))
        }
        ("arena", ActionSpace::Continuous { .. }) => {
            const D: f32 = std::f32::consts::FRAC_1_SQRT_2;
            const PAIRS: [([f32; 2], [f32; 2]); 4] = [
                ([1.0, 0.0], [-1.0, 0.0]),
                ([0.0, 1.0], [0.0, -1.0]),
                ([D, D], [-D, -D]),
                ([D, -D], [-D, D]),
            ];
            let (a, b) = PAIRS[pair_idx % PAIRS.len()];
            (Action::Continuous(a.to_vec()), Action::Continuous(b.to_vec()))
        }
        ("breakout", ActionSpace::Discrete { .. }) => {
            if pair_idx.is_multiple_of(2) {
                (Action::Discrete(1), Action::Discrete(2))
            } else {
                (Action::Discrete(2), Action::Discrete(1))
            }
        }
        ("breakout", ActionSpace::Continuous { .. }) => {
            if pair_idx.is_multiple_of(2) {
                (Action::Continuous(vec![-1.0]), Action::Continuous(vec![1.0]))
            } else {
                (Action::Continuous(vec![1.0]), Action::Continuous(vec![-1.0]))
            }
        }
        ("drive", ActionSpace::Continuous { .. }) => {
            const PAIRS: [([f32; 2], [f32; 2]); 4] = [
                ([-1.0, 0.9], [1.0, 0.9]),
                ([0.0, 1.0], [0.0, -1.0]),
                ([-0.85, 0.75], [0.85, -0.4]),
                ([0.85, 0.75], [-0.85, -0.4]),
            ];
            let (a, b) = PAIRS[pair_idx % PAIRS.len()];
            (Action::Continuous(a.to_vec()), Action::Continuous(b.to_vec()))
        }
        ("drive", ActionSpace::Discrete { .. }) => {
            const PAIRS: [(u32, u32); 2] = [(3, 4), (1, 2)];
            let (a, b) = PAIRS[pair_idx % PAIRS.len()];
            (Action::Discrete(a), Action::Discrete(b))
        }
        (_, ActionSpace::Discrete { names }) => {
            if names.len() >= 3 {
                let a = 1 + (pair_idx % (names.len() - 1));
                let b = 1 + ((pair_idx + 1) % (names.len() - 1));
                (Action::Discrete(a as u32), Action::Discrete(b as u32))
            } else if names.len() == 2 {
                (Action::Discrete(0), Action::Discrete(1))
            } else {
                (Action::Discrete(0), Action::Discrete(0))
            }
        }
        (_, ActionSpace::Continuous { dim, low, high, .. }) => {
            let mut a = vec![0.0f32; *dim];
            let mut b = vec![0.0f32; *dim];
            let d = pair_idx % (*dim).max(1);
            a[d] = low[d];
            b[d] = high[d];
            (Action::Continuous(a), Action::Continuous(b))
        }
    }
}
