//! Evaluation, transition validation, and terminal-aligned reward/done probes on held-out
//! [`WorldDataset`] splits.

use folo_data::world::{
    Action, ActionSpace, DoneFlag, EpisodeTransitions, ResizeMode, WorldDataset, l1, resize_frame,
};
use folo_data::{Image, mix_seed};

use super::accum::{HorizonAccum, RewardDoneAccum, StepTimer, contrasting_action};
use super::batched::{evaluate_dataset_batched, load_dataset_context};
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

fn qualify_episode(
    ds: &dyn WorldDataset,
    ep: usize,
    ctx_len: usize,
    h_steps: usize,
    space: &ActionSpace,
) -> Result<Option<QualifiedEpisode>> {
    let n = ds.episode_len(ep);
    if n < ctx_len + h_steps {
        return Ok(None);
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
    Ok(Some(QualifiedEpisode { ep, expected_trans, trans }))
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

    let mut preloaded = Vec::new();
    if cfg.eval_batch_size > 1 {
        for ep in 0..ds.len() {
            if preloaded.len() >= cfg.max_episodes {
                break;
            }
            if let Some(q) = qualify_episode(ds, ep, ctx_len, h_steps, space)? {
                preloaded.push(q);
            }
        }
        if preloaded.len() > 1 {
            let out = evaluate_dataset_batched(engine.model(), engine.plans_enabled(), ds, &preloaded, cfg)?;
            return Ok(finish_dataset_eval(
                &out.acc,
                &out.reward_acc,
                &out.timer,
                out.acs_acc_hits,
                out.acs_div_sum,
                out.acs_pairs,
                preloaded.len(),
            ));
        }
    }

    let mut acc = HorizonAccum::new(h_steps);
    let mut reward_acc = RewardDoneAccum::default();
    let mut timer = StepTimer::new();
    let mut acs_div_sum = 0.0f64;
    let mut acs_acc_hits = 0u64;
    let mut acs_pairs = 0u64;
    let mut episodes_evaluated = 0usize;

    let mut ep_cursor = 0usize;
    let mut pre_iter = preloaded.into_iter();
    while episodes_evaluated < cfg.max_episodes {
        let q = if cfg.eval_batch_size > 1 {
            match pre_iter.next() {
                Some(q) => q,
                None => break,
            }
        } else {
            let mut found = None;
            while ep_cursor < ds.len() {
                let ep = ep_cursor;
                ep_cursor += 1;
                if let Some(q) = qualify_episode(ds, ep, ctx_len, h_steps, space)? {
                    found = Some(q);
                    break;
                }
            }
            match found {
                Some(q) => q,
                None => break,
            }
        };
        episodes_evaluated += 1;
        let q = &q;
        let (ep, expected_trans, trans) = (q.ep, q.expected_trans, &q.trans);
        let (ctx_frames, ctx_actions) = load_dataset_context(ds, q, space, 0, ctx_len, target_size)?;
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
        let mut gt_already_terminated = prefix_already_terminated(trans, ctx_len, has_done);
        let mut initial_saw_done = false;

        for step_i in 0..h_steps {
            let t_idx = ctx_len - 1 + step_i;
            let a = extract_action(trans, space, t_idx);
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
                let pred_r = has_rew.then(|| pred.reward()).transpose()?.flatten();
                let pred_d = has_done.then(|| pred.done_checked()).transpose()?.flatten();
                record_dataset_rd(
                    &mut reward_acc,
                    trans,
                    t_idx,
                    has_rew,
                    has_done,
                    pred_r,
                    pred_d,
                    &mut gt_already_terminated,
                    Some(&mut initial_saw_done),
                );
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
        if let Some((probe_first_t, probe_ctx_start)) = terminal_probe_window(
            trans,
            has_done,
            engine.model().config().predict_reward_done || initial_saw_done,
            ctx_len,
            h_steps,
            initial_end_t,
            expected_trans,
        ) {
            let (probe_ctx_frames, probe_ctx_actions) =
                load_dataset_context(ds, q, space, probe_ctx_start, ctx_len, target_size)?;
            engine.reset_frames_with_actions(
                &probe_ctx_frames,
                &probe_ctx_actions,
                Some(mix_seed(&[cfg.seed, 0x7E43_0001, ep as u64])),
            )?;
            for step_i in 0..h_steps {
                let t_idx = probe_first_t + step_i;
                let a = extract_action(trans, space, t_idx);
                let pred = engine.step_with_config(&a, &cfg.sample)?;
                if t_idx >= initial_end_t {
                    let pred_r = has_rew.then(|| pred.reward()).transpose()?.flatten();
                    let pred_d = pred.done_checked()?;
                    let mut dummy_term = false;
                    record_dataset_rd(
                        &mut reward_acc,
                        trans,
                        t_idx,
                        has_rew,
                        true,
                        pred_r,
                        pred_d,
                        &mut dummy_term,
                        None,
                    );
                }
            }
        }
    }

    if episodes_evaluated == 0 {
        return Err(WorldError::Invalid(format!(
            "no episode in dataset had at least context_len ({ctx_len}) + horizon ({h_steps}) frames"
        )));
    }

    Ok(finish_dataset_eval(
        &acc,
        &reward_acc,
        &timer,
        acs_acc_hits,
        acs_div_sum,
        acs_pairs,
        episodes_evaluated,
    ))
}

fn finish_dataset_eval(
    acc: &HorizonAccum,
    reward_acc: &RewardDoneAccum,
    timer: &StepTimer,
    acs_acc_hits: u64,
    acs_div_sum: f64,
    acs_pairs: u64,
    episodes_evaluated: usize,
) -> WorldEvalResult {
    let acs_acc = if acs_pairs > 0 { (acs_acc_hits as f64 / acs_pairs as f64) as f32 } else { 0.0 };
    let acs_div = if acs_pairs > 0 { (acs_div_sum / acs_pairs as f64) as f32 } else { 0.0 };
    let (step_ms, fps) = timer.summary();
    let report = acc.finish_report(acs_acc, acs_div, step_ms, fps, reward_acc);
    WorldEvalResult {
        report,
        episodes_evaluated,
        mean_centroid_err_px: None,
        entity_presence_recall: None,
        mean_motion_delta_error: acc.mean_motion_delta_error() as f32,
    }
}

pub(super) fn prefix_already_terminated(trans: &EpisodeTransitions, ctx_len: usize, has_done: bool) -> bool {
    has_done
        && trans
            .dones
            .as_ref()
            .is_some_and(|d| d[..ctx_len.saturating_sub(1)].iter().any(|f| matches!(f, DoneFlag::Terminated)))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn record_dataset_rd(
    reward_acc: &mut RewardDoneAccum,
    trans: &EpisodeTransitions,
    t_idx: usize,
    has_rew: bool,
    has_done: bool,
    pred_r: Option<f32>,
    pred_d: Option<Option<DoneFlag>>,
    gt_already_terminated: &mut bool,
    saw_done: Option<&mut bool>,
) {
    let gt_r = if has_rew { trans.rewards.as_ref().map_or(0.0, |v| v[t_idx]) } else { 0.0 };
    let gt_d = if has_done {
        trans.dones.as_ref().map_or(DoneFlag::Running, |v| v[t_idx])
    } else {
        DoneFlag::Running
    };
    if let Some(flag) = saw_done
        && pred_d.is_some()
    {
        *flag = true;
    }
    reward_acc.record(pred_r, gt_r, pred_d, gt_d, *gt_already_terminated);
    if matches!(gt_d, DoneFlag::Terminated) {
        *gt_already_terminated = true;
    }
}

pub(super) fn terminal_probe_window(
    trans: &EpisodeTransitions,
    has_done: bool,
    model_emits_done: bool,
    ctx_len: usize,
    h_steps: usize,
    initial_end_t: usize,
    expected_trans: usize,
) -> Option<(usize, usize)> {
    if !has_done || !model_emits_done {
        return None;
    }
    let term_t = trans.dones.as_ref()?.iter().position(|f| matches!(f, DoneFlag::Terminated))?;
    if term_t >= initial_end_t && term_t < expected_trans {
        let probe_first_t = term_t + 1 - h_steps;
        let probe_ctx_start = probe_first_t - (ctx_len - 1);
        Some((probe_first_t, probe_ctx_start))
    } else {
        None
    }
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
    let check_len = |got: usize, need: usize, kind: &str| {
        if got < need {
            Err(WorldError::Invalid(format!(
                "evaluate_dataset: episode {ep} (`{ep_id}`) has {got} {kind}, expected at least {need}"
            )))
        } else {
            Ok(())
        }
    };
    match space {
        ActionSpace::Discrete { .. } => {
            check_len(trans.actions_discrete.len(), expected, "discrete actions")?
        }
        ActionSpace::Continuous { dim, .. } => check_len(
            trans.actions_continuous.len(),
            expected.saturating_mul(*dim),
            "continuous action values",
        )?,
    }
    if has_rewards && let Some(ref r) = trans.rewards {
        check_len(r.len(), expected, "rewards")?;
    }
    if has_dones && let Some(ref d) = trans.dones {
        check_len(d.len(), expected, "done flags")?;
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
