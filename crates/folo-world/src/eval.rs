//! World-model evaluation ([`WorldEvaluator`]) against built-in [`folo_data::world::Environment`]s or
//! held-out [`folo_data::world::WorldDataset`] splits.

use folo_api::{WorldEvalReport, WorldHorizonMetric};
use folo_data::world::{
    Action, ActionSpace, DoneFlag, EnvConfig, Policy, PolicyKind, ResizeMode, ScriptedPolicy, WorldDataset,
    create_env, l1, mean_tracking_error, motion_delta_error, motion_delta_l1, mse, psnr, resize_frame, ssim,
    track_entities_by_color, visibility_recall,
};
use folo_data::{Image, Rng, mix_seed};
use serde::{Deserialize, Serialize};

use crate::config::WorldActionConfig;
use crate::error::{Result, WorldError};
use crate::model::WorldModel;
use crate::rollout::RolloutEngine;
use crate::sampler::SampleConfig;

/// Finite upper cap (dB) applied to exact-match PSNR (matching `folo_bench::world::MAX_PSNR_DB`).
pub const MAX_EVAL_PSNR_DB: f64 = 100.0;

/// Configuration for [`WorldEvaluator`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WorldEvalConfig {
    /// ODE sampling configuration used during rollouts.
    pub sample: SampleConfig,
    /// Autoregressive rollout horizon `H >= 1`.
    pub horizon: usize,
    /// Maximum episodes evaluated (`>= 1`).
    pub max_episodes: usize,
    /// Number of counterfactual action-sensitivity pairs (`0` skips ACS).
    pub counterfactual_pairs: usize,
    /// Rollout length per counterfactual branch (`>= 1` when `counterfactual_pairs > 0`).
    pub counterfactual_horizon: usize,
    /// Per-channel RGB tolerance for colour-signature entity tracking on built-in environments.
    pub entity_color_tol: u8,
    /// Deterministic evaluation seed.
    pub seed: u64,
}

impl Default for WorldEvalConfig {
    fn default() -> Self {
        Self {
            sample: SampleConfig::default(),
            horizon: 8,
            max_episodes: 4,
            counterfactual_pairs: 4,
            counterfactual_horizon: 4,
            entity_color_tol: 36,
            seed: 42,
        }
    }
}

impl WorldEvalConfig {
    /// Validate evaluation settings.
    pub fn validate(&self) -> Result<()> {
        self.sample.validate()?;
        if self.horizon == 0 {
            return Err(WorldError::Invalid("WorldEvalConfig::horizon must be >= 1".into()));
        }
        if self.max_episodes == 0 {
            return Err(WorldError::Invalid("WorldEvalConfig::max_episodes must be >= 1".into()));
        }
        if self.counterfactual_pairs > 0 && self.counterfactual_horizon == 0 {
            return Err(WorldError::Invalid(
                "WorldEvalConfig::counterfactual_horizon must be >= 1 when counterfactual_pairs > 0".into(),
            ));
        }
        Ok(())
    }
}

/// Complete output of [`WorldEvaluator::evaluate_env`] or [`WorldEvaluator::evaluate_dataset`].
#[derive(Debug, Clone, PartialEq)]
pub struct WorldEvalResult {
    /// Wire-format [`WorldEvalReport`] (`folo-api`) ready for HTTP/CLI/Studio reporting.
    pub report: WorldEvalReport,
    /// Actual number of episodes scored (capped by dataset split length or `max_episodes`).
    pub episodes_evaluated: usize,
    /// Mean Euclidean entity centroid error in pixels (populated for built-in environments).
    pub mean_centroid_err_px: Option<f32>,
    /// Mean active entity visibility recall in `[0, 1]` (populated for built-in environments).
    pub entity_presence_recall: Option<f32>,
    /// Mean temporal motion-delta error across rollout steps.
    pub mean_motion_delta_error: f32,
}

/// Stateless evaluator running autoregressive rollouts, counterfactual probes, entity tracking, and
/// reward/done calibration over any [`RolloutEngine`].
pub struct WorldEvaluator;

impl WorldEvaluator {
    /// Evaluate `engine` against a built-in synthetic environment (`"arena"`, `"breakout"`, or `"drive"`).
    pub fn evaluate_env<W: WorldModel>(
        engine: &mut RolloutEngine<W>,
        env_name: &str,
        env_cfg: EnvConfig,
        cfg: &WorldEvalConfig,
    ) -> Result<WorldEvalResult> {
        cfg.validate()?;
        env_cfg.validate()?;
        let ctx_len = engine.model().config().context_len;
        let h_steps = cfg.horizon;
        let probe_env = create_env(env_name, env_cfg.clone())?;
        let env_act = WorldActionConfig::from_action_space(&probe_env.action_space())?;
        if env_act != engine.model().config().action {
            return Err(WorldError::Invalid(format!(
                "evaluate_env: environment `{env_name}` action config {env_act:?} does not match model {:?}",
                engine.model().config().action
            )));
        }
        drop(probe_env);

        let mut acc = HorizonAccum::new(h_steps);
        let mut reward_acc = RewardDoneAccum::default();
        let mut ent_err_sum = 0.0f64;
        let mut ent_err_n = 0u64;
        let mut ent_vis_sum = 0.0f64;
        let mut ent_vis_n = 0u64;
        let mut timer = StepTimer::new();

        for ep_idx in 0..cfg.max_episodes {
            let mut env = create_env(env_name, env_cfg.clone())?;
            let space = env.action_space();
            let ep_seed = mix_seed(&[cfg.seed, 0xE7A1_0001, ep_idx as u64]);
            let mut pol_rng = Rng::derive(&[cfg.seed, 0xE7A1_0002, ep_idx as u64]);
            let mut policy = ScriptedPolicy::new(PolicyKind::default());
            policy.reset();

            let init = env.reset(ep_seed);
            let mut ctx_frames = Vec::with_capacity(ctx_len);
            let mut ctx_actions = Vec::with_capacity(ctx_len.saturating_sub(1));
            ctx_frames.push(init.frame);
            let mut cur_info = init.info;
            let mut prefix_terminated = matches!(init.done, DoneFlag::Terminated);
            for _ in 0..ctx_len.saturating_sub(1) {
                let a = policy.act(env_name, &space, &cur_info, &mut pol_rng);
                let out = env.step(&a);
                if matches!(out.done, DoneFlag::Terminated) {
                    prefix_terminated = true;
                }
                ctx_actions.push(a);
                ctx_frames.push(out.frame);
                cur_info = out.info;
            }
            let ctx_last = ctx_frames.last().expect("non-empty").clone();
            engine.reset_frames_with_actions(
                &ctx_frames,
                &ctx_actions,
                Some(mix_seed(&[cfg.seed, ep_idx as u64])),
            )?;

            let mut pred_prev = ctx_last.clone();
            let mut gt_prev = ctx_last.clone();
            let mut gt_already_terminated = prefix_terminated;
            for step_i in 0..h_steps {
                let a = policy.act(env_name, &space, &cur_info, &mut pol_rng);
                let gt = env.step(&a);
                cur_info = gt.info.clone();

                let t0 = timer.mark();
                let pred = engine.step_with_config(&a, &cfg.sample)?;
                let pred_checked = pred.frame_image_checked()?;
                timer.record(t0);

                if let Some(pred_img) = pred_checked {
                    acc.add_step(step_i, &ctx_last, &pred_prev, &pred_img, &gt_prev, &gt.frame)?;
                    if !gt.info.entities.is_empty() {
                        let tracks =
                            track_entities_by_color(&pred_img, &gt.info.entities, cfg.entity_color_tol);
                        if let Some(err) = mean_tracking_error(&tracks) {
                            ent_err_sum += err as f64;
                            ent_err_n += 1;
                        }
                        ent_vis_sum += visibility_recall(&tracks) as f64;
                        ent_vis_n += 1;
                    }
                    pred_prev = pred_img;
                } else {
                    acc.mark_non_finite(step_i);
                    pred_prev = pred.frame_image()?;
                }
                reward_acc.record(
                    pred.reward()?,
                    gt.reward,
                    pred.done_checked()?,
                    gt.done,
                    gt_already_terminated,
                );
                if matches!(gt.done, DoneFlag::Terminated) {
                    gt_already_terminated = true;
                }

                gt_prev = gt.frame;
            }
        }

        // Counterfactual ACS probes using exact environment `clone_box()` + engine `fork_state()`.
        let (acs_acc, acs_div) = evaluate_env_counterfactuals(engine, env_name, &env_cfg, cfg)?;

        let (step_ms, fps) = timer.summary();
        let report = acc.finish_report(acs_acc, acs_div, step_ms, fps, &reward_acc);
        Ok(WorldEvalResult {
            report,
            episodes_evaluated: cfg.max_episodes,
            mean_centroid_err_px: (ent_err_n > 0).then(|| (ent_err_sum / ent_err_n as f64) as f32),
            entity_presence_recall: (ent_vis_n > 0).then(|| (ent_vis_sum / ent_vis_n as f64) as f32),
            mean_motion_delta_error: acc.mean_motion_delta_error() as f32,
        })
    }

    /// Evaluate `engine` against held-out episodes in a [`WorldDataset`].
    ///
    /// Frames whose native dataset resolution differs from `engine.model().config().image_size` are resized
    /// with [`ResizeMode::default`] (matching `SequenceLoader`). Because a static dataset has ground truth
    /// only for the logged trajectory, dataset counterfactual probing is 1-step (`counterfactual_horizon` is
    /// used for multi-step counterfactual rollouts in [`Self::evaluate_env`]).
    ///
    /// Horizon visual metrics (PSNR/SSIM/MSE/motion delta), timing, and ACS are always scored from frame 0
    /// (`0..context_len + horizon`). When `ds.has_dones()` and the model declares
    /// `config().predict_reward_done` or emits `done_logits` during the initial rollout, any evaluated
    /// episode whose first natural [`DoneFlag::Terminated`] transition falls after the initial rollout
    /// window (`term_t >= context_len - 1 + horizon`) also runs a dedicated terminal-aligned `horizon`-step
    /// rollout ending on `term_t`; transitions beyond the initial window are scored into `done_f1` and
    /// `reward_mae` without altering horizon visual metrics or double-counting overlapping transitions.
    /// For recurrent models (`memory_channels > 0`), the terminal probe cold-starts recurrent memory at
    /// zero at `probe_ctx_start` (matching truncated BPTT training windows).
    pub fn evaluate_dataset<W: WorldModel>(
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
                && let Some(term_t) = trans
                    .dones
                    .as_ref()
                    .and_then(|d| d.iter().position(|f| matches!(f, DoneFlag::Terminated)))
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
                        let gt_r =
                            if has_rew { trans.rewards.as_ref().map_or(0.0, |v| v[t_idx]) } else { 0.0 };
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
}

fn evaluate_env_counterfactuals<W: WorldModel>(
    engine: &mut RolloutEngine<W>,
    env_name: &str,
    env_cfg: &EnvConfig,
    cfg: &WorldEvalConfig,
) -> Result<(f32, f32)> {
    if cfg.counterfactual_pairs == 0 {
        return Ok((0.0, 0.0));
    }
    let ctx_len = engine.model().config().context_len;
    let cf_h = cfg.counterfactual_horizon;
    let mut eligible = 0u64;
    let mut matched = 0u64;
    let mut div_sum = 0.0f64;

    for pair_idx in 0..cfg.counterfactual_pairs {
        let mut env = create_env(env_name, env_cfg.clone())?;
        let space = env.action_space();
        let ep_seed = mix_seed(&[cfg.seed, 0xCF01_0001, pair_idx as u64]);
        let mut pol_rng = Rng::derive(&[cfg.seed, 0xCF01_0002, pair_idx as u64]);
        let mut policy = ScriptedPolicy::new(PolicyKind::default());
        policy.reset();

        let init = env.reset(ep_seed);
        let mut ctx_frames = Vec::with_capacity(ctx_len);
        let mut ctx_actions = Vec::with_capacity(ctx_len.saturating_sub(1));
        ctx_frames.push(init.frame);
        let mut cur_info = init.info;
        for _ in 0..ctx_len.saturating_sub(1) {
            let a = policy.act(env_name, &space, &cur_info, &mut pol_rng);
            let out = env.step(&a);
            ctx_actions.push(a);
            ctx_frames.push(out.frame);
            cur_info = out.info;
        }

        let (a1, a2) = pair_actions(&space, pair_idx);
        let mut gt_env1 = env.clone_box();
        let mut gt_env2 = env.clone_box();
        let mut gt1 = Vec::with_capacity(cf_h);
        let mut gt2 = Vec::with_capacity(cf_h);
        for _ in 0..cf_h {
            gt1.push(gt_env1.step(&a1).frame);
            gt2.push(gt_env2.step(&a2).frame);
        }

        engine.reset_frames_with_actions(
            &ctx_frames,
            &ctx_actions,
            Some(mix_seed(&[cfg.seed, 0xCF02, pair_idx as u64])),
        )?;
        let branch = engine.fork_state();
        let mut p1 = Vec::with_capacity(cf_h);
        let mut pair_finite = true;
        for _ in 0..cf_h {
            match engine.step_with_config(&a1, &cfg.sample)?.frame_image_checked()? {
                Some(img) => p1.push(img),
                None => {
                    pair_finite = false;
                    break;
                }
            }
        }
        engine.restore_state(branch)?;
        let mut p2 = Vec::with_capacity(cf_h);
        if pair_finite {
            for _ in 0..cf_h {
                match engine.step_with_config(&a2, &cfg.sample)?.frame_image_checked()? {
                    Some(img) => p2.push(img),
                    None => {
                        pair_finite = false;
                        break;
                    }
                }
            }
        }

        let mut gdiv = 0.0;
        for t in 0..cf_h {
            gdiv += l1(&gt1[t], &gt2[t])?;
        }
        if gdiv > 0.0 {
            eligible += 1;
        }
        if pair_finite {
            let (mut l11, mut l22, mut l12, mut l21, mut pdiv) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for t in 0..cf_h {
                l11 += l1(&p1[t], &gt1[t])?;
                l22 += l1(&p2[t], &gt2[t])?;
                l12 += l1(&p1[t], &gt2[t])?;
                l21 += l1(&p2[t], &gt1[t])?;
                pdiv += l1(&p1[t], &p2[t])?;
            }
            div_sum += pdiv / (cf_h as f64);
            if gdiv > 0.0 && (l11 + l22) < (l12 + l21) {
                matched += 1;
            }
        }
    }

    let acc = if eligible > 0 { (matched as f64 / eligible as f64) as f32 } else { 0.0 };
    let div = (div_sum / (cfg.counterfactual_pairs as f64)) as f32;
    Ok((acc, div))
}

fn pair_actions(space: &ActionSpace, idx: usize) -> (Action, Action) {
    match space {
        ActionSpace::Discrete { names } => {
            if names.len() >= 3 {
                let a = 1 + (idx % (names.len() - 1));
                let b = 1 + ((idx + 1) % (names.len() - 1));
                (Action::Discrete(a as u32), Action::Discrete(b as u32))
            } else if names.len() == 2 {
                (Action::Discrete(0), Action::Discrete(1))
            } else {
                (Action::Discrete(0), Action::Discrete(0))
            }
        }
        ActionSpace::Continuous { dim, low, high, .. } => {
            let mut a = vec![0.0f32; *dim];
            let mut b = vec![0.0f32; *dim];
            let d = idx % (*dim).max(1);
            a[d] = low[d];
            b[d] = high[d];
            (Action::Continuous(a), Action::Continuous(b))
        }
    }
}

fn contrasting_action(space: &ActionSpace, current: &Action) -> Option<Action> {
    match (space, current) {
        (ActionSpace::Discrete { names }, Action::Discrete(a)) if names.len() >= 2 => {
            Some(Action::Discrete((*a + 1) % (names.len() as u32)))
        }
        (ActionSpace::Continuous { dim, low, high, .. }, Action::Continuous(v)) if *dim >= 1 => {
            let mut alt = v.clone();
            let mid = 0.5 * (low[0] + high[0]);
            alt[0] = if v[0] >= mid { low[0] } else { high[0] };
            Some(Action::Continuous(alt))
        }
        _ => None,
    }
}

fn validate_episode_transitions(
    ep: usize,
    ep_id: &str,
    expected: usize,
    space: &ActionSpace,
    trans: &folo_data::world::EpisodeTransitions,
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

fn extract_action(trans: &folo_data::world::EpisodeTransitions, space: &ActionSpace, idx: usize) -> Action {
    match space {
        ActionSpace::Discrete { .. } => Action::Discrete(trans.actions_discrete[idx]),
        ActionSpace::Continuous { dim, .. } => {
            Action::Continuous(trans.actions_continuous[idx * dim..(idx + 1) * dim].to_vec())
        }
    }
}

fn fit_frame(img: Image, target_size: [u32; 2]) -> Image {
    if [img.width, img.height] == target_size {
        img
    } else {
        resize_frame(&img, target_size, ResizeMode::default())
    }
}

fn finite_psnr(a: &Image, b: &Image) -> Result<f64> {
    let raw = psnr(a, b)?;
    Ok(if raw.is_finite() { raw.clamp(0.0, MAX_EVAL_PSNR_DB) } else { MAX_EVAL_PSNR_DB })
}

struct HorizonAccum {
    counts: Vec<u64>,
    non_finite: Vec<bool>,
    psnr_sum: Vec<f64>,
    ssim_sum: Vec<f64>,
    mse_sum: Vec<f64>,
    delta_l1_sum: Vec<f64>,
    motion_err_sum: Vec<f64>,
    cl_delta_sum: Vec<f64>,
}

impl HorizonAccum {
    fn new(horizon: usize) -> Self {
        Self {
            counts: vec![0; horizon],
            non_finite: vec![false; horizon],
            psnr_sum: vec![0.0; horizon],
            ssim_sum: vec![0.0; horizon],
            mse_sum: vec![0.0; horizon],
            delta_l1_sum: vec![0.0; horizon],
            motion_err_sum: vec![0.0; horizon],
            cl_delta_sum: vec![0.0; horizon],
        }
    }

    fn mark_non_finite(&mut self, h: usize) {
        self.non_finite[h] = true;
    }

    fn add_step(
        &mut self,
        h: usize,
        ctx_last: &Image,
        pred_prev: &Image,
        pred: &Image,
        gt_prev: &Image,
        gt: &Image,
    ) -> Result<()> {
        let m = mse(pred, gt)?;
        let p = finite_psnr(pred, gt)?;
        let s = if m == 0.0 { 1.0 } else { ssim(pred, gt)? };
        let dl1 = motion_delta_l1(pred_prev, pred)?;
        let merr = motion_delta_error(pred_prev, pred, gt_prev, gt)?;
        let cl_p = finite_psnr(ctx_last, gt)?;

        self.counts[h] += 1;
        self.psnr_sum[h] += p;
        self.cl_delta_sum[h] += p - cl_p;
        self.ssim_sum[h] += s;
        self.mse_sum[h] += m;
        self.delta_l1_sum[h] += dl1;
        self.motion_err_sum[h] += merr;
        Ok(())
    }

    fn mean_motion_delta_error(&self) -> f64 {
        let total_n: u64 = self.counts.iter().sum();
        if total_n == 0 {
            return 0.0;
        }
        self.motion_err_sum.iter().sum::<f64>() / (total_n as f64)
    }

    fn finish_report(
        &self,
        acs_acc: f32,
        acs_div: f32,
        step_ms: f64,
        fps: f64,
        rd: &RewardDoneAccum,
    ) -> WorldEvalReport {
        let mut rollout = Vec::with_capacity(self.counts.len());
        let any_non_finite = self.non_finite.iter().any(|&b| b);
        for h in 0..self.counts.len() {
            let valid = !self.non_finite[h] && self.counts[h] > 0;
            let n = self.counts[h].max(1) as f64;
            let psnr_h = valid.then(|| (self.psnr_sum[h] / n) as f32);
            rollout.push(WorldHorizonMetric {
                horizon: (h + 1) as u32,
                psnr: psnr_h,
                ssim: if valid { (self.ssim_sum[h] / n) as f32 } else { 0.0 },
                mse: if valid { (self.mse_sum[h] / n) as f32 } else { 0.0 },
                delta_l1: if valid { (self.delta_l1_sum[h] / n) as f32 } else { 0.0 },
            });
        }
        let psnr_1step = rollout.first().and_then(|m| m.psnr);
        let ssim_1step = rollout.first().map_or(0.0, |m| m.ssim);
        let total_n: u64 = self.counts.iter().sum();
        let copy_last_delta_psnr = (!any_non_finite && total_n > 0)
            .then(|| (self.cl_delta_sum.iter().sum::<f64>() / total_n as f64) as f32);

        WorldEvalReport {
            psnr_1step,
            ssim_1step,
            copy_last_delta_psnr,
            acs_acc,
            acs_div,
            rollout,
            step_ms,
            fps,
            reward_mae: rd.reward_mae(),
            done_f1: rd.done_f1(),
        }
    }
}

#[derive(Default)]
struct RewardDoneAccum {
    reward_n: u64,
    reward_non_finite: bool,
    reward_abs_sum: f64,
    done_n: u64,
    done_non_finite: bool,
    done_tp: u64,
    done_fp: u64,
    done_fn: u64,
}

impl RewardDoneAccum {
    fn record(
        &mut self,
        pred_r: Option<f32>,
        gt_r: f32,
        pred_d: Option<Option<DoneFlag>>,
        gt_d: DoneFlag,
        gt_already_terminated: bool,
    ) {
        if let Some(pr) = pred_r {
            if pr.is_finite() && gt_r.is_finite() {
                self.reward_n += 1;
                self.reward_abs_sum += (f64::from(pr) - f64::from(gt_r)).abs();
            } else {
                self.reward_non_finite = true;
            }
        }
        if let Some(pd_opt) = pred_d
            && !gt_already_terminated
        {
            match pd_opt {
                Some(pd) => {
                    self.done_n += 1;
                    match (matches!(gt_d, DoneFlag::Terminated), matches!(pd, DoneFlag::Terminated)) {
                        (true, true) => self.done_tp += 1,
                        (false, true) => self.done_fp += 1,
                        (true, false) => self.done_fn += 1,
                        (false, false) => {}
                    }
                }
                None => {
                    self.done_non_finite = true;
                }
            }
        }
    }

    fn reward_mae(&self) -> Option<f32> {
        if self.reward_non_finite || self.reward_n == 0 {
            return None;
        }
        let mae = (self.reward_abs_sum / self.reward_n as f64) as f32;
        mae.is_finite().then_some(mae)
    }

    fn done_f1(&self) -> Option<f32> {
        if self.done_non_finite || self.done_n == 0 {
            return None;
        }
        let denom = 2 * self.done_tp + self.done_fp + self.done_fn;
        (denom > 0).then(|| (2 * self.done_tp) as f32 / (denom as f32))
    }
}

#[cfg(target_arch = "wasm32")]
struct StepMark;

struct StepTimer {
    total_ms: f64,
    steps: u64,
}

impl StepTimer {
    fn new() -> Self {
        Self { total_ms: 0.0, steps: 0 }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn mark(&self) -> std::time::Instant {
        std::time::Instant::now()
    }

    #[cfg(target_arch = "wasm32")]
    fn mark(&self) -> StepMark {
        StepMark
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn record(&mut self, start: std::time::Instant) {
        self.total_ms += start.elapsed().as_secs_f64() * 1000.0;
        self.steps += 1;
    }

    #[cfg(target_arch = "wasm32")]
    fn record(&mut self, _start: StepMark) {
        self.steps += 1;
    }

    fn summary(&self) -> (f64, f64) {
        if self.steps == 0 || self.total_ms <= 0.0 {
            return (0.0, 0.0);
        }
        let step_ms = self.total_ms / self.steps as f64;
        (step_ms, 1000.0 / step_ms)
    }
}
