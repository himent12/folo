//! Evaluation, transition validation, and terminal-aligned reward/done probes on held-out
//! [`WorldDataset`] splits.

use folo_data::world::{
    Action, ActionSpace, DoneFlag, EpisodeTransitions, ResizeMode, WorldDataset, l1, resize_frame,
};
use folo_data::{Image, mix_seed};

use super::accum::{HorizonAccum, RewardDoneAccum, StepTimer, contrasting_action};
use super::batched::evaluate_dataset_batched;
use super::{WorldEvalConfig, WorldEvalResult};
use crate::config::WorldActionConfig;
use crate::error::{Result, WorldError};
use crate::model::WorldModel;
use crate::rollout::RolloutEngine;

pub(super) struct QualifiedEpisode {
    pub ep: usize,
    pub expected_trans: usize,
    pub trans: EpisodeTransitions,
}

pub(super) fn evaluate_dataset<W: WorldModel>(
    engine: &mut RolloutEngine<W>,
    ds: &dyn WorldDataset,
    cfg: &WorldEvalConfig,
) -> Result<WorldEvalResult> {
    cfg.validate()?;
    if ds.is_empty() {
        return Err(WorldError::Invalid("cannot evaluate on an empty WorldDataset".into()));
    }
    let ctx_len = engine.model().config().context_len;
    let target_size = engine.model().config().image_size;
    let h_steps = cfg.horizon;
    let space = ds.action_space();
    let ds_act = WorldActionConfig::from_action_space(space)?;
    if ds_act != engine.model().config().action {
        return Err(WorldError::Invalid(format!(
            "evaluate_dataset: dataset action config {ds_act:?} does not match model {:?}",
            engine.model().config().action
        )));
    }

    if cfg.eval_batch_size > 1 {
        let mut qualifying = Vec::with_capacity(cfg.max_episodes.min(ds.len()));
        for ep in 0..ds.len() {
            if qualifying.len() >= cfg.max_episodes {
                break;
            }
            let n = ds.episode_len(ep);
            if n < ctx_len + h_steps {
                continue;
            }
            let trans = ds.get_transitions(ep)?;
            let expected_trans = n - 1;
            validate_episode_transitions(
                ep,
                ds.episode_id(ep),
                expected_trans,
                space,
                &trans,
                ds.has_rewards(),
                ds.has_dones(),
            )?;
            qualifying.push(QualifiedEpisode { ep, expected_trans, trans });
        }
        if qualifying.is_empty() {
            return Err(WorldError::Invalid(format!(
                "no episode in dataset had at least context_len ({ctx_len}) + horizon ({h_steps}) frames"
            )));
        }
        if qualifying.len() > 1 {
            let out = evaluate_dataset_batched(engine.model(), engine.plans_enabled(), ds, &qualifying, cfg)?;
            let acs_acc =
                if out.acs_pairs > 0 { (out.acs_acc_hits as f64 / out.acs_pairs as f64) as f32 } else { 0.0 };
            let acs_div =
                if out.acs_pairs > 0 { (out.acs_div_sum / out.acs_pairs as f64) as f32 } else { 0.0 };
            let (step_ms, fps) = out.timer.summary();
            let report = out.acc.finish_report(acs_acc, acs_div, step_ms, fps, &out.reward_acc);
            return Ok(WorldEvalResult {
                report,
                episodes_evaluated: qualifying.len(),
                mean_centroid_err_px: None,
                entity_presence_recall: None,
                mean_motion_delta_error: out.acc.mean_motion_delta_error() as f32,
            });
        }
    }

    let mut acc = HorizonAccum::new(h_steps);
    let mut reward_acc = RewardDoneAccum::default();
    let mut timer = StepTimer::new();
    let mut evaluated = 0usize;
    let mut acs_div_sum = 0.0f64;
    let mut acs_acc_hits = 0u64;
    let mut acs_pairs = 0u64;

    for ep in 0..ds.len() {
        if evaluated >= cfg.max_episodes {
            break;
        }
        let n = ds.episode_len(ep);
        if n < ctx_len + h_steps {
            continue;
        }
        let trans = ds.get_transitions(ep)?;
        let expected_trans = n - 1;
        validate_episode_transitions(
            ep,
            ds.episode_id(ep),
            expected_trans,
            space,
            &trans,
            ds.has_rewards(),
            ds.has_dones(),
        )?;
        let mut ctx_frames = Vec::with_capacity(ctx_len);
        let mut ctx_actions = Vec::with_capacity(ctx_len.saturating_sub(1));
        for k in 0..ctx_len {
            ctx_frames.push(fit_frame(ds.get_frame(ep, k)?, target_size));
            if k + 1 < ctx_len {
                ctx_actions.push(extract_action(&trans, space, k));
            }
        }
        let ctx_last = ctx_frames.last().expect("non-empty").clone();
        engine.reset_frames_with_actions(
            &ctx_frames,
            &ctx_actions,
            Some(mix_seed(&[cfg.seed, ep as u64])),
        )?;

        let branch_state = engine.fork_state();
        let mut pred_prev = ctx_last.clone();
        let mut gt_prev = ctx_last.clone();
        let mut first_gt = None;
        let mut first_pred = None;
        let mut first_act = None;
        let has_rew = ds.has_rewards() && trans.rewards.is_some();
        let has_done = ds.has_dones() && trans.dones.is_some();
        let mut gt_already_terminated = has_done
            && trans.dones.as_ref().is_some_and(|d| {
                d[..ctx_len.saturating_sub(1)].iter().any(|f| matches!(f, DoneFlag::Terminated))
            });
        let mut initial_saw_done = false;

        for step_i in 0..h_steps {
            let t_idx = ctx_len - 1 + step_i;
            let a = extract_action(&trans, space, t_idx);
            let gt_frame = fit_frame(ds.get_frame(ep, ctx_len + step_i)?, target_size);

            let t0 = timer.mark();
            let pred = engine.step_with_config(&a, &cfg.sample)?;
            let pred_checked = pred.frame_image_checked()?;
            timer.record(t0);

            if let Some(pred_img) = pred_checked {
                if step_i == 0 {
                    first_gt = Some(gt_frame.clone());
                    first_pred = Some(pred_img.clone());
                    first_act = Some(a.clone());
                }
                acc.add_step(step_i, &ctx_last, &pred_prev, &pred_img, &gt_prev, &gt_frame)?;
                pred_prev = pred_img;
            } else {
                acc.mark_non_finite(step_i);
                pred_prev = pred.frame_image()?;
            }
            if has_rew || has_done {
                let gt_r = if has_rew { trans.rewards.as_ref().map_or(0.0, |v| v[t_idx]) } else { 0.0 };
                let gt_d = if has_done {
                    trans.dones.as_ref().map_or(DoneFlag::Running, |v| v[t_idx])
                } else {
                    DoneFlag::Running
                };
                let pred_r = has_rew.then(|| pred.reward()).transpose()?.flatten();
                let pred_d = has_done.then(|| pred.done_checked()).transpose()?.flatten();
                if pred_d.is_some() {
                    initial_saw_done = true;
                }
                reward_acc.record(pred_r, gt_r, pred_d, gt_d, gt_already_terminated);
                if matches!(gt_d, DoneFlag::Terminated) {
                    gt_already_terminated = true;
                }
            }

            gt_prev = gt_frame;
        }

        // 1-step counterfactual divergence & accuracy probe against an alternative action.
        if acs_pairs < cfg.counterfactual_pairs as u64
            && let (Some(gt1), Some(pred1), Some(act1)) = (first_gt, first_pred, first_act)
            && let Some(alt) = contrasting_action(space, &act1)
        {
            engine.restore_state(branch_state)?;
            if let Some(pred_alt) = engine.step_with_config(&alt, &cfg.sample)?.frame_image_checked()? {
                let div = l1(&pred1, &pred_alt)?;
                acs_div_sum += div;
                if l1(&pred1, &gt1)? < l1(&pred_alt, &gt1)? {
                    acs_acc_hits += 1;
                }
            }
            acs_pairs += 1;
        }

        // Terminal-aligned reward/done probe for episodes whose first natural termination occurs
        // past the initial `0..ctx_len + horizon` rollout window.
        let initial_end_t = ctx_len - 1 + h_steps;
        if has_done
            && (engine.model().config().predict_reward_done || initial_saw_done)
            && let Some(term_t) =
                trans.dones.as_ref().and_then(|d| d.iter().position(|f| matches!(f, DoneFlag::Terminated)))
            && term_t >= initial_end_t
            && term_t < expected_trans
        {
            let probe_first_t = term_t + 1 - h_steps;
            let probe_ctx_start = probe_first_t - (ctx_len - 1);
            let mut probe_ctx_frames = Vec::with_capacity(ctx_len);
            let mut probe_ctx_actions = Vec::with_capacity(ctx_len.saturating_sub(1));
            for k in 0..ctx_len {
                probe_ctx_frames.push(fit_frame(ds.get_frame(ep, probe_ctx_start + k)?, target_size));
                if k + 1 < ctx_len {
                    probe_ctx_actions.push(extract_action(&trans, space, probe_ctx_start + k));
                }
            }
            engine.reset_frames_with_actions(
                &probe_ctx_frames,
                &probe_ctx_actions,
                Some(mix_seed(&[cfg.seed, 0x7E43_0001, ep as u64])),
            )?;
            for step_i in 0..h_steps {
                let t_idx = probe_first_t + step_i;
                let a = extract_action(&trans, space, t_idx);
                let pred = engine.step_with_config(&a, &cfg.sample)?;
                if t_idx >= initial_end_t {
                    let gt_r = if has_rew { trans.rewards.as_ref().map_or(0.0, |v| v[t_idx]) } else { 0.0 };
                    let gt_d = trans.dones.as_ref().map_or(DoneFlag::Running, |v| v[t_idx]);
                    let pred_r = has_rew.then(|| pred.reward()).transpose()?.flatten();
                    let pred_d = pred.done_checked()?;
                    reward_acc.record(pred_r, gt_r, pred_d, gt_d, false);
                }
            }
        }

        evaluated += 1;
    }

    if evaluated == 0 {
        return Err(WorldError::Invalid(format!(
            "no episode in dataset had at least context_len ({ctx_len}) + horizon ({h_steps}) frames"
        )));
    }

    let acs_acc = if acs_pairs > 0 { (acs_acc_hits as f64 / acs_pairs as f64) as f32 } else { 0.0 };
    let acs_div = if acs_pairs > 0 { (acs_div_sum / acs_pairs as f64) as f32 } else { 0.0 };
    let (step_ms, fps) = timer.summary();
    let report = acc.finish_report(acs_acc, acs_div, step_ms, fps, &reward_acc);

    Ok(WorldEvalResult {
        report,
        episodes_evaluated: evaluated,
        mean_centroid_err_px: None,
        entity_presence_recall: None,
        mean_motion_delta_error: acc.mean_motion_delta_error() as f32,
    })
}

fn validate_episode_transitions(
    ep: usize,
    ep_id: &str,
    expected: usize,
    space: &ActionSpace,
    trans: &EpisodeTransitions,
    has_rewards: bool,
    has_dones: bool,
) -> Result<()> {
    match space {
        ActionSpace::Discrete { .. } => {
            if trans.actions_discrete.len() < expected {
                return Err(WorldError::Invalid(format!(
                    "evaluate_dataset: episode {ep} (`{ep_id}`) has {} discrete actions, expected at least {expected}",
                    trans.actions_discrete.len()
                )));
            }
        }
        ActionSpace::Continuous { dim, .. } => {
            let need = expected.saturating_mul(*dim);
            if trans.actions_continuous.len() < need {
                return Err(WorldError::Invalid(format!(
                    "evaluate_dataset: episode {ep} (`{ep_id}`) has {} continuous action values, expected at least {need}",
                    trans.actions_continuous.len()
                )));
            }
        }
    }
    if has_rewards
        && let Some(ref r) = trans.rewards
        && r.len() < expected
    {
        return Err(WorldError::Invalid(format!(
            "evaluate_dataset: episode {ep} (`{ep_id}`) has {} rewards, expected at least {expected}",
            r.len()
        )));
    }
    if has_dones
        && let Some(ref d) = trans.dones
        && d.len() < expected
    {
        return Err(WorldError::Invalid(format!(
            "evaluate_dataset: episode {ep} (`{ep_id}`) has {} done flags, expected at least {expected}",
            d.len()
        )));
    }
    Ok(())
}

pub(super) fn extract_action(trans: &EpisodeTransitions, space: &ActionSpace, idx: usize) -> Action {
    match space {
        ActionSpace::Discrete { .. } => Action::Discrete(trans.actions_discrete[idx]),
        ActionSpace::Continuous { dim, .. } => {
            Action::Continuous(trans.actions_continuous[idx * dim..(idx + 1) * dim].to_vec())
        }
    }
}

pub(super) fn fit_frame(img: Image, target_size: [u32; 2]) -> Image {
    if [img.width, img.height] == target_size {
        img
    } else {
        resize_frame(&img, target_size, ResizeMode::default())
    }
}
