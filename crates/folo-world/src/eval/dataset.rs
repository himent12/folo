//! Evaluation, transition validation, and terminal-aligned reward/done probes on held-out
//! [`WorldDataset`] splits.

use folo_data::Image;
use folo_data::world::{
    Action, ActionSpace, DoneFlag, EpisodeTransitions, ResizeMode, WorldDataset, resize_frame,
};

use super::accum::{HorizonAccum, RewardDoneAccum, StepTimer};
use super::batched::{DatasetAccum, evaluate_dataset_episodes};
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
    invalid_if!(ds.is_empty(), "cannot evaluate on an empty WorldDataset");
    let ctx_len = engine.model().config().context_len;
    let h_steps = cfg.horizon;
    let space = ds.action_space();
    let ds_act = WorldActionConfig::from_action_space(space)?;
    invalid_if!(
        ds_act != engine.model().config().action,
        "evaluate_dataset: dataset action config {ds_act:?} does not match model {:?}",
        engine.model().config().action
    );

    let mut out = DatasetAccum {
        acc: HorizonAccum::new(h_steps),
        reward_acc: RewardDoneAccum::default(),
        timer: StepTimer::new(),
        acs_div_sum: 0.0,
        acs_acc_hits: 0,
        acs_pairs: 0,
    };
    let mut episodes_evaluated = 0;
    let mut batched = Vec::new();
    for ep in 0..ds.len() {
        if episodes_evaluated == cfg.max_episodes {
            break;
        }
        let Some(q) = qualify_episode(ds, ep, ctx_len, h_steps, space)? else { continue };
        if cfg.eval_batch_size == 1 {
            // Score the terminal probe before loading the next episode. This keeps
            // only one transition array live and preserves reward accumulation order.
            evaluate_dataset_episodes(engine, ds, std::slice::from_ref(&q), cfg, &mut out)?;
        } else {
            batched.push(q);
        }
        episodes_evaluated += 1;
    }
    invalid_if!(
        episodes_evaluated == 0,
        "no episode in dataset had at least context_len ({ctx_len}) + horizon ({h_steps}) frames"
    );
    if !batched.is_empty() {
        evaluate_dataset_episodes(engine, ds, &batched, cfg, &mut out)?;
    }
    let acs_acc =
        if out.acs_pairs > 0 { (out.acs_acc_hits as f64 / out.acs_pairs as f64) as f32 } else { 0.0 };
    let acs_div = if out.acs_pairs > 0 { (out.acs_div_sum / out.acs_pairs as f64) as f32 } else { 0.0 };
    let (step_ms, fps) = out.timer.summary();
    let report = out.acc.finish_report(acs_acc, acs_div, step_ms, fps, &out.reward_acc);
    Ok(WorldEvalResult {
        report,
        episodes_evaluated,
        mean_centroid_err_px: None,
        entity_presence_recall: None,
        mean_motion_delta_error: out.acc.mean_motion_delta_error() as f32,
    })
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
