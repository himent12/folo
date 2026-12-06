//! `wasm32`-clean terminal value bootstrapping [`BranchScorer`] ([`ValueBootstrappedScorer`])
//! pairing [`crate::WorldPlanner`] with a [`WorldValueHead`].

use folo_core::{Device, Tensor, no_grad};

use crate::error::{Result, WorldError};
use crate::model::WorldValueHead;

use super::PlannerConfig;
use super::scoring::{BranchScoreContext, BranchScorer, StepScore, checked_f64_to_f32};

enum InnerScorer<'a> {
    Owned(Box<dyn BranchScorer + 'a>),
    Borrowed(&'a mut (dyn BranchScorer + 'a)),
}

impl InnerScorer<'_> {
    fn validate_for_rollout(
        &self,
        latent_channels: usize,
        context_len: usize,
        device: Device,
        config: &PlannerConfig,
    ) -> Result<()> {
        match self {
            Self::Owned(s) => s.validate_for_rollout(latent_channels, context_len, device, config),
            Self::Borrowed(s) => s.validate_for_rollout(latent_channels, context_len, device, config),
        }
    }

    fn score_step(&mut self, ctx: &BranchScoreContext<'_>) -> Result<(Vec<f32>, Vec<f32>)> {
        match self {
            Self::Owned(s) => s.score_step(ctx),
            Self::Borrowed(s) => s.score_step(ctx),
        }
    }

    fn score_step_f64(
        &mut self,
        ctx: &BranchScoreContext<'_>,
        model_done_probs_f64: &[f64],
        model_alive_probs_f64: &[f64],
        post_context: Option<&Tensor>,
    ) -> Result<StepScore> {
        match self {
            Self::Owned(s) => {
                s.score_step_f64(ctx, model_done_probs_f64, model_alive_probs_f64, post_context)
            }
            Self::Borrowed(s) => {
                s.score_step_f64(ctx, model_done_probs_f64, model_alive_probs_f64, post_context)
            }
        }
    }
}

/// `wasm32`-clean [`BranchScorer`] that bootstraps imagined rollout returns at the terminal
/// horizon step (`ctx.rollout_step + 1 == terminal_horizon_steps`) using a [`WorldValueHead`].
///
/// On every non-final rollout step, passes through full-precision `f64` `(rewards, done_probs,
/// alive_probs)` from the optional inner [`BranchScorer`] (or directly from the world model's
/// reward/done heads when no inner scorer is attached). On the final rollout step `H - 1`, slices
/// the trailing `value_head.config().in_channels` channels of the post-step rollout context (which
/// is already clamped in pixel space and supports both single-frame `context_len == 1` and
/// multi-frame stacked `context_len <= world_context_len` critics; falls back to
/// `ctx.step.raw_latents` when invoked directly without post-step context), runs
/// `value_head.predict_value` under [`folo_core::no_grad`], and accumulates the terminal
/// contribution directly in `f64`:
///
/// - When `survival_weighting == true` (default in [`Self::new`], inherited from
///   [`PlannerConfig::survival_weighting`] in [`Self::from_planner_config`]):
///   `+ gamma^H * S_H * value_weight * V(s_H)`, where `S_H = prod_{t=0}^{H-1} (1 - d_t)` is the
///   full cumulative survival probability at the horizon (even if the accumulator itself has
///   `survival_weighting = false` while this scorer has `survival_weighting = true`).
/// - When `survival_weighting == false`:
///   `+ gamma^H * value_weight * V(s_H)` (matching unweighted step returns).
pub struct ValueBootstrappedScorer<'a> {
    value_head: &'a WorldValueHead,
    inner: Option<InnerScorer<'a>>,
    terminal_horizon_steps: usize,
    discount: f32,
    value_weight: f32,
    survival_weighting: bool,
}

impl<'a> ValueBootstrappedScorer<'a> {
    /// Construct a [`ValueBootstrappedScorer`] using model reward/done heads for intermediate steps
    /// and `value_head` for terminal bootstrapping at `terminal_horizon_steps` (`config.horizon *
    /// config.action_repeat`), with default `value_weight = 1.0` and `survival_weighting = true`.
    pub fn new(value_head: &'a WorldValueHead, terminal_horizon_steps: usize, discount: f32) -> Result<Self> {
        if terminal_horizon_steps == 0 {
            return Err(WorldError::Invalid(
                "ValueBootstrappedScorer: terminal_horizon_steps must be >= 1".into(),
            ));
        }
        if !discount.is_finite() || discount <= 0.0 || discount > 1.0 {
            return Err(WorldError::Invalid(format!(
                "ValueBootstrappedScorer: discount must be finite and in (0.0, 1.0], got {discount}"
            )));
        }
        Ok(Self {
            value_head,
            inner: None,
            terminal_horizon_steps,
            discount,
            value_weight: 1.0,
            survival_weighting: true,
        })
    }

    /// Construct a [`ValueBootstrappedScorer`] matching `config.horizon * config.action_repeat`,
    /// `config.discount`, and `config.survival_weighting`.
    pub fn from_planner_config(value_head: &'a WorldValueHead, config: &PlannerConfig) -> Result<Self> {
        let terminal_steps = config.horizon.checked_mul(config.action_repeat).ok_or_else(|| {
            WorldError::Invalid(format!(
                "ValueBootstrappedScorer: horizon ({}) * action_repeat ({}) overflows usize",
                config.horizon, config.action_repeat
            ))
        })?;
        Ok(Self::new(value_head, terminal_steps, config.discount)?
            .with_survival_weighting(config.survival_weighting))
    }

    /// Attach an owned inner [`BranchScorer`] (or closure) producing per-step `(rewards, done_probs)`.
    pub fn with_inner<S: BranchScorer + 'a>(mut self, scorer: S) -> Self {
        self.inner = Some(InnerScorer::Owned(Box::new(scorer)));
        self
    }

    /// Attach a mutably borrowed inner [`BranchScorer`] producing per-step `(rewards, done_probs)`.
    pub fn with_inner_ref(mut self, scorer: &'a mut (dyn BranchScorer + 'a)) -> Self {
        self.inner = Some(InnerScorer::Borrowed(scorer));
        self
    }

    /// Set the scalar multiplier applied to the terminal value estimate `V(s_H)` (default `1.0`,
    /// must be finite and `>= 0.0`).
    pub fn with_value_weight(mut self, value_weight: f32) -> Result<Self> {
        if !value_weight.is_finite() || value_weight < 0.0 {
            return Err(WorldError::Invalid(format!(
                "ValueBootstrappedScorer: value_weight must be finite and >= 0.0, got {value_weight}"
            )));
        }
        self.value_weight = value_weight;
        Ok(self)
    }

    /// Control whether the terminal bootstrap term `gamma^H * value_weight * V(s_H)` is multiplied
    /// by the full cumulative survival probability `S_H = prod_{t=0}^{H-1} (1 - d_t)` (`true`) or
    /// applied unweighted (`false`).
    pub fn with_survival_weighting(mut self, on: bool) -> Self {
        self.survival_weighting = on;
        self
    }

    /// Borrow the underlying [`WorldValueHead`].
    pub fn value_head(&self) -> &'a WorldValueHead {
        self.value_head
    }

    /// Total rollout transitions (`horizon * action_repeat`) at which terminal bootstrapping triggers.
    pub fn terminal_horizon_steps(&self) -> usize {
        self.terminal_horizon_steps
    }

    /// Discount factor `gamma` used for the terminal bootstrap term.
    pub fn discount(&self) -> f32 {
        self.discount
    }

    /// Scalar multiplier applied to `V(s_H)`.
    pub fn value_weight(&self) -> f32 {
        self.value_weight
    }

    /// Whether the terminal bootstrap term is weighted by cumulative survival `S_H`.
    pub fn survival_weighting(&self) -> bool {
        self.survival_weighting
    }

    fn select_value_input(
        &self,
        ctx: &BranchScoreContext<'_>,
        post_context: Option<&Tensor>,
    ) -> Result<Tensor> {
        let active = ctx.active_branches;
        let batch = ctx.step.batch_size();
        if active > batch {
            return Err(WorldError::Invalid(format!(
                "ValueBootstrappedScorer: active_branches ({active}) exceeds step batch_size ({batch})"
            )));
        }
        let need_c = self.value_head.config().in_channels;
        if let Some(post_ctx) = post_context {
            let (_, frame_c, _, _) = ctx.step.raw_latents.dims4()?;
            let (ctx_b, ctx_c, _, _) = post_ctx.dims4()?;
            if ctx_b >= active && frame_c > 0 && need_c.is_multiple_of(frame_c) && need_c <= ctx_c {
                let active_ctx =
                    if active == ctx_b { post_ctx.clone() } else { post_ctx.narrow(0, 0, active)? };
                return Ok(if need_c == ctx_c {
                    active_ctx
                } else {
                    active_ctx.narrow(1, ctx_c - need_c, need_c)?
                });
            }
        }
        if active == batch {
            Ok(ctx.step.raw_latents.clone())
        } else {
            Ok(ctx.step.raw_latents.narrow(0, 0, active)?)
        }
    }

    fn evaluate_terminal_values(
        &self,
        ctx: &BranchScoreContext<'_>,
        post_context: Option<&Tensor>,
    ) -> Result<Vec<f32>> {
        let active = ctx.active_branches;
        let input = self.select_value_input(ctx, post_context)?;
        let vals = {
            let _ng = no_grad();
            let v = self.value_head.predict_value(&input)?;
            let v_cpu = if v.device().is_cpu() { v } else { v.to_device(Device::Cpu)? };
            v_cpu.to_vec::<f32>()?
        };
        if vals.len() != active {
            return Err(WorldError::Invalid(format!(
                "ValueBootstrappedScorer: value_head returned {} values, expected {active}",
                vals.len()
            )));
        }
        for (b, &v) in vals.iter().enumerate() {
            if !v.is_finite() {
                return Err(WorldError::Invalid(format!(
                    "ValueBootstrappedScorer: branch {b} produced non-finite terminal value ({v})"
                )));
            }
        }
        Ok(vals)
    }
}

impl BranchScorer for ValueBootstrappedScorer<'_> {
    fn validate_for_rollout(
        &self,
        latent_channels: usize,
        context_len: usize,
        device: Device,
        config: &PlannerConfig,
    ) -> Result<()> {
        if let Some(ref inner) = self.inner {
            inner.validate_for_rollout(latent_channels, context_len, device, config)?;
        }
        let expected_steps = config.horizon.checked_mul(config.action_repeat).ok_or_else(|| {
            WorldError::Invalid(format!(
                "ValueBootstrappedScorer: planner horizon ({}) * action_repeat ({}) overflows usize",
                config.horizon, config.action_repeat
            ))
        })?;
        if self.terminal_horizon_steps != expected_steps {
            return Err(WorldError::Invalid(format!(
                "ValueBootstrappedScorer: terminal_horizon_steps ({}) != active planner horizon * action_repeat ({expected_steps})",
                self.terminal_horizon_steps
            )));
        }
        if (self.discount - config.discount).abs() > 1e-6 {
            return Err(WorldError::Invalid(format!(
                "ValueBootstrappedScorer: discount ({}) != active planner discount ({})",
                self.discount, config.discount
            )));
        }
        let need_c = self.value_head.config().in_channels;
        let max_c = latent_channels.saturating_mul(context_len);
        if latent_channels == 0 || !need_c.is_multiple_of(latent_channels) || need_c > max_c {
            return Err(WorldError::Invalid(format!(
                "ValueBootstrappedScorer: value_head expects {need_c} input channels, incompatible with world model latent_channels={latent_channels} and context_len={context_len} (max {max_c} channels)"
            )));
        }
        let head_dev = self.value_head.device();
        if head_dev != device {
            return Err(WorldError::Invalid(format!(
                "ValueBootstrappedScorer: value_head device {head_dev:?} != world model device {device:?}"
            )));
        }
        Ok(())
    }

    fn score_step(&mut self, ctx: &BranchScoreContext<'_>) -> Result<(Vec<f32>, Vec<f32>)> {
        let active = ctx.active_branches;
        let (mut rewards, done_probs) = match self.inner.as_mut() {
            Some(inner) => {
                let (r, d) = inner.score_step(ctx)?;
                if r.len() != active || d.len() != active {
                    return Err(WorldError::Invalid(format!(
                        "ValueBootstrappedScorer: inner scorer returned ({}, {}) entries, expected ({active}, {active})",
                        r.len(),
                        d.len()
                    )));
                }
                (r, d)
            }
            None => {
                if ctx.model_rewards.len() != active || ctx.model_done_probs.len() != active {
                    return Err(WorldError::Invalid(format!(
                        "ValueBootstrappedScorer: ctx model scores had ({}, {}) entries, expected ({active}, {active})",
                        ctx.model_rewards.len(),
                        ctx.model_done_probs.len()
                    )));
                }
                (ctx.model_rewards.to_vec(), ctx.model_done_probs.to_vec())
            }
        };

        if active == 0
            || ctx.rollout_step.saturating_add(1) != self.terminal_horizon_steps
            || self.value_weight == 0.0
        {
            return Ok((rewards, done_probs));
        }

        let vals = self.evaluate_terminal_values(ctx, None)?;
        let gamma = f64::from(self.discount);
        let weight = f64::from(self.value_weight);
        for b in 0..active {
            let r = rewards[b];
            let d = done_probs[b];
            if !r.is_finite() || !d.is_finite() {
                return Err(WorldError::Invalid(format!(
                    "ValueBootstrappedScorer: branch {b} has non-finite reward ({r}) or done_prob ({d})"
                )));
            }
            let cont = if self.survival_weighting {
                (1.0 - f64::from(d).clamp(0.0, 1.0)).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let total = f64::from(r) + gamma * cont * weight * f64::from(vals[b]);
            rewards[b] = checked_f64_to_f32(
                total,
                &format!("ValueBootstrappedScorer branch {b} bootstrapped reward"),
            )?;
        }

        Ok((rewards, done_probs))
    }

    fn score_step_f64(
        &mut self,
        ctx: &BranchScoreContext<'_>,
        model_done_probs_f64: &[f64],
        model_alive_probs_f64: &[f64],
        post_context: Option<&Tensor>,
    ) -> Result<StepScore> {
        let active = ctx.active_branches;
        let mut base = match self.inner.as_mut() {
            Some(inner) => {
                let s =
                    inner.score_step_f64(ctx, model_done_probs_f64, model_alive_probs_f64, post_context)?;
                if s.rewards.len() != active || s.done_probs.len() != active || s.alive_probs.len() != active
                {
                    return Err(WorldError::Invalid(format!(
                        "ValueBootstrappedScorer: inner scorer returned mismatched lengths ({}, {}, {}), expected {active}",
                        s.rewards.len(),
                        s.done_probs.len(),
                        s.alive_probs.len()
                    )));
                }
                s
            }
            None => {
                if ctx.model_rewards.len() != active
                    || model_done_probs_f64.len() != active
                    || model_alive_probs_f64.len() != active
                {
                    return Err(WorldError::Invalid(format!(
                        "ValueBootstrappedScorer: model score lengths ({}, {}, {}) != active_branches ({active})",
                        ctx.model_rewards.len(),
                        model_done_probs_f64.len(),
                        model_alive_probs_f64.len()
                    )));
                }
                StepScore {
                    rewards: ctx.model_rewards.iter().map(|&r| f64::from(r)).collect(),
                    done_probs: model_done_probs_f64.to_vec(),
                    alive_probs: model_alive_probs_f64.to_vec(),
                    terminal_bonus_survival_weighted: None,
                    terminal_bonus_unweighted: None,
                }
            }
        };

        if active == 0
            || ctx.rollout_step.saturating_add(1) != self.terminal_horizon_steps
            || self.value_weight == 0.0
        {
            return Ok(base);
        }

        let vals = self.evaluate_terminal_values(ctx, post_context)?;
        let scale = f64::from(self.discount) * f64::from(self.value_weight);
        let bonus: Vec<f64> = vals.iter().map(|&v| scale * f64::from(v)).collect();
        let target_slot = if self.survival_weighting {
            &mut base.terminal_bonus_survival_weighted
        } else {
            &mut base.terminal_bonus_unweighted
        };
        match target_slot {
            Some(prev) => {
                if prev.len() != active {
                    return Err(WorldError::Invalid(format!(
                        "ValueBootstrappedScorer: inner terminal_bonus len ({}) != active_branches ({active})",
                        prev.len()
                    )));
                }
                for (p, b) in prev.iter_mut().zip(&bonus) {
                    *p += *b;
                }
            }
            None => {
                *target_slot = Some(bonus);
            }
        }
        Ok(base)
    }
}
