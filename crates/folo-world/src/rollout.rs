//! Stateful autoregressive rollout engine ([`RolloutEngine`]) with device-resident context ring,
//! O(1) counterfactual state branching ([`RolloutState`]), and [`folo_gpu::ForwardPlans::run_many`]
//! command-list replay for zero-upload GPU stepping.

use std::sync::atomic::{AtomicBool, Ordering};

use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::Image;
use folo_data::world::{Action, DoneFlag};

use crate::batched_rollout::helpers::{
    RolloutPlanRunner, build_single_action_history, empty_batched_action_history, encode_context_rgb,
    init_batched_memory, sample_step_z0, validate_context_actions_len, validate_full_state,
    validate_rollout_model,
};
use crate::codec::{
    images_to_context_tensor, neg_one_tensor_to_image, neg_one_tensor_to_image_checked, tensor_all_finite,
    to_device_dtype,
};
use crate::config::WorldActionConfig;
use crate::error::{Result, WorldError};
use crate::model::{WorldModel, symexp_f32};
use crate::sampler::SampleConfig;

/// Snapshot of a [`RolloutEngine`]'s device-resident context buffer, action history ring, optional
/// recurrent spatial memory state, step count, and Philox RNG stream.
///
/// Cloning a [`RolloutState`] is O(1) (shared immutable tensor storage + counters), making counterfactual
/// action branching instantaneous and deterministic.
#[derive(Debug, Clone)]
pub struct RolloutState {
    /// Device-resident context tensor `[1, C_z * L, H_z, W_z]` (`[-1.0, 1.0]` RGB for
    /// [`crate::PixelIdentityCodec`], or scaled codec latent space for [`crate::LatentFlowWorldModel`]).
    pub context: Tensor,
    /// Device-resident rolling action history (`[1, L]` `U32` for discrete, `[1, L, dim + 1]` for continuous),
    /// right-aligned so `narrow(1, 1, L - 1)` yields the `L - 1` actions immediately preceding the next step.
    pub action_history: Tensor,
    /// Optional device-resident recurrent spatial memory state `[1, C_mem, H_b, W_b]` (`None` for
    /// stateless Markov models where [`WorldModel::memory_shape`] returns `None`).
    pub memory: Option<Tensor>,
    /// Number of transitions stepped since the last reset.
    pub step: u64,
    /// Base Philox seed for sampling noise.
    pub seed: u64,
    /// Monotonic counter deriving each step's Philox noise stream.
    pub rng_counter: u64,
}

/// Output of one autoregressive [`RolloutEngine::step`].
#[derive(Debug, Clone)]
pub struct RolloutStep {
    /// Device-resident predicted frame `[1, 3, H, W]` in `[-1.0, 1.0]`.
    pub frame: Tensor,
    /// Pre-clamp sampled latent `[1, C_z, H_z, W_z]` directly from the ODE integrator so evaluators
    /// can detect `NaN`/`±inf` before clamping or RGB conversion hides divergence.
    pub raw_latent: Tensor,
    /// Optional device-resident symlog reward `[1, 1]`.
    pub reward_tensor: Option<Tensor>,
    /// Optional device-resident 2-class done logits `[1, 2]` (`[running, done]`).
    pub done_logits: Option<Tensor>,
    /// 1-based step index after applying the action.
    pub step: u64,
}

/// Decode raw `[running, done]` logits into `(P(terminated), P(running))` in `f64` with full
/// numerical stability across extreme finite `f32` logit magnitudes.
#[inline]
pub(crate) fn softmax_done_pair_f64(running: f32, done: f32) -> Result<(f64, f64)> {
    let diff = f64::from(done) - f64::from(running);
    invalid_if!(diff.is_nan(), "done_logits produced indeterminate probability: [{running}, {done}]");
    let (p_done, p_alive) = if diff >= 0.0 {
        let e = (-diff).exp();
        let denom = 1.0 + e;
        (1.0 / denom, e / denom)
    } else {
        let e = diff.exp();
        let denom = 1.0 + e;
        (e / denom, 1.0 / denom)
    };
    Ok((p_done.clamp(0.0, 1.0), p_alive.clamp(0.0, 1.0)))
}

/// Decode raw `[running, done]` logits into `Option<DoneFlag>` (`None` on indeterminate `NaN` or
/// matching-sign infinities).
#[inline]
pub(crate) fn decode_done_flag_checked(running: f32, done: f32) -> Option<DoneFlag> {
    if (f64::from(done) - f64::from(running)).is_nan() {
        None
    } else {
        Some(if done > running { DoneFlag::Terminated } else { DoneFlag::Running })
    }
}

impl RolloutStep {
    /// Download and convert [`Self::frame`] into an RGB [`Image`].
    pub fn frame_image(&self) -> Result<Image> {
        neg_one_tensor_to_image(&self.frame)
    }

    /// Download and convert [`Self::frame`] into an RGB [`Image`], returning `Ok(None)` if either
    /// [`Self::raw_latent`] (pre-clamp) or [`Self::frame`] contains any non-finite value (`NaN`/`±inf`).
    pub fn frame_image_checked(&self) -> Result<Option<Image>> {
        if !tensor_all_finite(&self.raw_latent)? {
            return Ok(None);
        }
        neg_one_tensor_to_image_checked(&self.frame)
    }

    /// Download and invert the symlog reward scalar, if predicted.
    pub fn reward(&self) -> Result<Option<f32>> {
        let Some(ref t) = self.reward_tensor else {
            return Ok(None);
        };
        let v = t.to_dtype(DType::F32)?.to_device(Device::Cpu)?.to_vec::<f32>()?;
        let raw = v.first().copied().unwrap_or(0.0);
        Ok(Some(symexp_f32(raw)))
    }

    /// Download and decode the 2-class done logits into a [`DoneFlag`], if predicted.
    ///
    /// Returns `Ok(None)` when [`Self::done_logits`] is `None`, and an error only on device/shape
    /// failures (`done_logits` length `!= 2`). Uses direct comparison (`done > running`) so tiny
    /// positive margins that round to `0.5` in `f32` still classify as [`DoneFlag::Terminated`],
    /// and indeterminate logits (`NaN`, matching-sign infinities) fall back to [`DoneFlag::Running`]
    /// without disrupting interactive rollout sessions (parallel to [`Self::frame_image`] vs
    /// [`Self::frame_image_checked`]). Use [`Self::done_prob`] for strict probability decoding.
    pub fn done(&self) -> Result<Option<DoneFlag>> {
        let Some([running, done]) = self.done_logit_pair()? else {
            return Ok(None);
        };
        Ok(Some(if done > running { DoneFlag::Terminated } else { DoneFlag::Running }))
    }

    /// Download and decode [`Self::done_logits`] for evaluators that treat diverged/indeterminate
    /// logits (`NaN` or matching-sign infinities) as an unavailable metric (`Ok(Some(None))`)
    /// rather than aborting evaluation, while still failing on invalid tensor shapes.
    pub(crate) fn done_checked(&self) -> Result<Option<Option<DoneFlag>>> {
        Ok(self.done_logit_pair()?.map(|[running, done]| decode_done_flag_checked(running, done)))
    }

    /// Download and compute the numerically stable 2-class softmax termination probability
    /// `P(terminated)` in `[0.0, 1.0]` from [`Self::done_logits`], if predicted.
    ///
    /// Returns `Ok(None)` when [`Self::done_logits`] is `None`, and an error if the logits do not
    /// contain 2 values or yield an indeterminate difference (`NaN`, or matching-sign infinities).
    ///
    /// Note: this helper performs a synchronous host readback (`to_device(Device::Cpu)`), which works
    /// on native CPU/GPU and `wasm32` CPU tensors; browser WebGPU callers should read the logits
    /// asynchronously and pass them to [`Self::done_prob_from_logits`].
    pub fn done_prob(&self) -> Result<Option<f32>> {
        let Some([running, done]) = self.done_logit_pair()? else {
            return Ok(None);
        };
        Ok(Some(Self::done_prob_from_logits(running, done)?))
    }

    /// Numerically stable 2-class softmax termination probability `P(terminated)` in `[0.0, 1.0]`
    /// from raw `[running, done]` logits without device readback.
    ///
    /// Useful for `wasm32` / WebGPU callers that read [`Self::done_logits`] asynchronously before
    /// computing probabilities. Returns an error on indeterminate differences (`NaN`, or
    /// matching-sign infinities).
    pub fn done_prob_from_logits(running: f32, done: f32) -> Result<f32> {
        Ok((softmax_done_pair_f64(running, done)?.0 as f32).clamp(0.0, 1.0))
    }

    fn done_logit_pair(&self) -> Result<Option<[f32; 2]>> {
        let Some(ref t) = self.done_logits else {
            return Ok(None);
        };
        let v = t.to_dtype(DType::F32)?.to_device(Device::Cpu)?.to_vec::<f32>()?;
        invalid_if!(v.len() != 2, "done_logits expected 2 values, got {}", v.len());
        Ok(Some([v[0], v[1]]))
    }
}

/// Interactive autoregressive rollout runtime over any [`WorldModel`].
///
/// On GPU, each [`RolloutEngine::step`] compiles the full multi-step ODE integration plus context shift
/// into a single [`ForwardPlans::run_many`] command list and replays it with zero host-to-device uploads
/// for discrete actions (pre-cached on device at construction time).
pub struct RolloutEngine<W: WorldModel> {
    model: W,
    sample_cfg: SampleConfig,
    state: RolloutState,
    runner: RolloutPlanRunner,
    plans_enabled: AtomicBool,
    discrete_actions: Vec<Tensor>,
}

impl<W: WorldModel> RolloutEngine<W> {
    /// Create a [`RolloutEngine`] in eval mode with a zero-initialised context buffer.
    ///
    /// Call [`Self::reset_frames`] or [`Self::reset_tensor`] before stepping.
    pub fn new(model: W, sample_cfg: SampleConfig, seed: u64) -> Result<Self> {
        sample_cfg.validate_for_codec(model.codec())?;
        model.eval();
        let runner = RolloutPlanRunner::new(&model);
        let (device, dtype) = (runner.device, runner.dtype);
        let cfg = model.config();
        let (c_z, _ds, latent_h, latent_w) = validate_rollout_model(&model, "RolloutEngine::new")?;
        let context = Tensor::zeros_with([1, c_z * cfg.context_len, latent_h, latent_w], dtype, device)?;
        let action_history = empty_batched_action_history(&cfg.action, 1, cfg.context_len, dtype, device)?;
        let memory = init_batched_memory(&model, 1, [latent_h, latent_w], dtype, device)?;
        let use_history = model.supports_action_history() && cfg.context_len > 1;
        let discrete_actions = build_discrete_action_cache(&cfg.action, use_history, device)?;

        Ok(Self {
            model,
            sample_cfg,
            state: RolloutState { context, action_history, memory, step: 0, seed, rng_counter: 0 },
            runner,
            plans_enabled: AtomicBool::new(true),
            discrete_actions,
        })
    }

    /// Borrow the underlying world model.
    pub fn model(&self) -> &W {
        &self.model
    }

    /// Active sampling configuration.
    pub fn sample_config(&self) -> &SampleConfig {
        &self.sample_cfg
    }

    /// Update the active sampling configuration.
    pub fn set_sample_config(&mut self, cfg: SampleConfig) -> Result<()> {
        cfg.validate_for_codec(self.model.codec())?;
        self.sample_cfg = cfg;
        Ok(())
    }

    /// Current rollout state (context tensor, step count, Philox RNG state).
    pub fn state(&self) -> &RolloutState {
        &self.state
    }

    /// Enable or disable [`ForwardPlans::run_many`] command-list caching (enabled by default).
    pub fn set_plans_enabled(&self, on: bool) {
        self.plans_enabled.store(on, Ordering::Relaxed);
        self.runner.set_plans_enabled(on);
    }

    pub(crate) fn plans_enabled(&self) -> bool {
        self.plans_enabled.load(Ordering::Relaxed)
    }

    /// Number of GPU rollout steps answered from a cached [`ForwardPlans`] command list.
    pub fn plan_replays(&self) -> u64 {
        self.runner.plan_replays()
    }

    /// Reason the last GPU plan recording was declined, if any.
    pub fn plan_refusal(&self) -> Option<String> {
        self.runner.plan_refusal()
    }

    /// Reset the context window from RGB [`Image`]s (oldest to newest), encoding them through
    /// [`WorldModel::codec`], clearing prior action history to null tokens, and optionally reseeding noise.
    pub fn reset_frames(&mut self, frames: &[Image], seed: Option<u64>) -> Result<()> {
        self.reset_frames_with_actions(frames, &[], seed)
    }

    /// Reset the context window from RGB [`Image`]s (oldest to newest) and optional chronological
    /// `context_actions` transitioning between consecutive context frames (right-aligned into the
    /// `context_len - 1` history slots preceding the next step).
    ///
    /// Rejects `context_actions.len() > frames.len().saturating_sub(1)` so left-padded static frame
    /// slots never receive real action tokens (matching training's `step_mask` null-padding).
    pub fn reset_frames_with_actions(
        &mut self,
        frames: &[Image],
        context_actions: &[Action],
        seed: Option<u64>,
    ) -> Result<()> {
        validate_context_actions_len(
            frames.len(),
            context_actions.len(),
            "RolloutEngine::reset_frames_with_actions",
        )?;
        let cfg = self.model.config();
        let (dev, dt) = (self.runner.device, self.runner.dtype);
        let ctx_rgb = images_to_context_tensor(frames, cfg.context_len, cfg.image_size, dev, dt)?;
        let ctx = encode_context_rgb(&self.model, ctx_rgb, 1, dev, dt, false)?;
        let action_history =
            build_single_action_history(&cfg.action, cfg.context_len, context_actions, dt, dev)?;
        self.reset_tensor_with_history(ctx, action_history, seed)
    }

    /// Reset the context window directly from a `[1, C_z * L, H_z, W_z]` latent tensor, clearing prior
    /// action history to null tokens.
    pub fn reset_tensor(&mut self, context: Tensor, seed: Option<u64>) -> Result<()> {
        let cfg = self.model.config();
        let action_history = empty_batched_action_history(
            &cfg.action,
            1,
            cfg.context_len,
            self.runner.dtype,
            self.runner.device,
        )?;
        self.reset_tensor_with_history(context, action_history, seed)
    }

    fn reset_tensor_with_history(
        &mut self,
        context: Tensor,
        action_history: Tensor,
        seed: Option<u64>,
    ) -> Result<()> {
        let expected_c = self.model.codec().latent_channels() * self.model.config().context_len;
        let (b, c, h, w) = context.dims4().map_err(|_| {
            WorldError::Invalid(format!(
                "RolloutEngine::reset_tensor: expected [1, {expected_c}, H, W], got {:?}",
                context.dims()
            ))
        })?;
        invalid_if!(
            b != 1 || c != expected_c,
            "RolloutEngine::reset_tensor: shape [{b}, {c}, {h}, {w}] does not match [1, {expected_c}, _, _]"
        );
        let ctx = to_device_dtype(context.contiguous()?, self.runner.device, self.runner.dtype)?;
        let memory = init_batched_memory(&self.model, 1, [h, w], self.runner.dtype, self.runner.device)?;
        self.state = RolloutState {
            context: ctx,
            action_history,
            memory,
            step: 0,
            seed: seed.unwrap_or(self.state.seed),
            rng_counter: 0,
        };
        Ok(())
    }

    /// Snapshot the current state for O(1) counterfactual branching.
    pub fn fork_state(&self) -> RolloutState {
        self.state.clone()
    }

    /// Restore a previously snapshotted [`RolloutState`].
    pub fn restore_state(&mut self, state: RolloutState) -> Result<()> {
        validate_full_state(
            &self.model,
            &state.context,
            &state.action_history,
            &state.memory,
            1,
            self.runner.device,
            self.runner.dtype,
            "RolloutEngine::restore_state",
        )?;
        self.state = state;
        Ok(())
    }

    /// Advance the rollout by one step using `action` and the engine's active [`SampleConfig`].
    pub fn step(&mut self, action: &Action) -> Result<RolloutStep> {
        let cfg = self.sample_cfg;
        self.step_with_config(action, &cfg)
    }

    /// Advance the rollout by one step using `action` and an explicit per-step [`SampleConfig`].
    pub fn step_with_config(&mut self, action: &Action, cfg: &SampleConfig) -> Result<RolloutStep> {
        cfg.validate_for_codec(self.model.codec())?;
        let _ng = no_grad();
        with_autocast(false, || -> Result<RolloutStep> {
            let (_, _, h, w) = self.state.context.dims4()?;
            let c_z = self.model.codec().latent_channels();
            let z0 = sample_step_z0(
                1,
                c_z,
                h,
                w,
                self.state.seed,
                self.state.rng_counter,
                cfg.deterministic_init,
                self.runner.dtype,
                self.runner.device,
            )?;
            let use_history = self.model.supports_action_history() && self.model.config().context_len > 1;
            let action_tensor = self.prepare_action_tensor(action, use_history)?;
            let out = self.runner.step(
                &self.model,
                &self.state.context,
                &self.state.action_history,
                self.state.memory.as_ref(),
                &z0,
                &action_tensor,
                cfg,
                1,
                [h, w],
                use_history,
                true,
                false,
                false,
                "RolloutEngine::step",
            )?;
            if let Some(ah) = out.next_action_history {
                self.state.action_history = ah;
            }
            if let Some(mem) = out.next_memory {
                self.state.memory = Some(mem);
            }
            self.state.context = out.next_context;
            self.state.step += 1;
            self.state.rng_counter += 1;

            Ok(RolloutStep {
                frame: out.frames.expect("decoded frame output"),
                raw_latent: out.raw_latents,
                reward_tensor: out.reward_tensor,
                done_logits: out.done_logits,
                step: self.state.step,
            })
        })
    }

    /// Roll out a sequence of actions autoregressively, returning one [`RolloutStep`] per action.
    pub fn rollout(&mut self, actions: &[Action]) -> Result<Vec<RolloutStep>> {
        let mut out = Vec::with_capacity(actions.len());
        for a in actions {
            out.push(self.step(a)?);
        }
        Ok(out)
    }

    fn prepare_action_tensor(&self, action: &Action, use_history: bool) -> Result<Tensor> {
        match (&self.model.config().action, action) {
            (WorldActionConfig::Discrete { num_actions }, Action::Discrete(idx)) => {
                let i = *idx as usize;
                invalid_if!(i >= *num_actions, "discrete action {i} out of range 0..{num_actions}");
                Ok(self.discrete_actions[i].clone())
            }
            (WorldActionConfig::Continuous { dim }, Action::Continuous(vals)) => {
                invalid_if!(
                    vals.len() != *dim,
                    "continuous action length {} != expected dim {dim}",
                    vals.len()
                );
                invalid_if!(
                    vals.iter().any(|v| !v.is_finite()),
                    "continuous action contains non-finite value"
                );
                let t = if use_history {
                    let mut with_flag = Vec::with_capacity(*dim + 1);
                    with_flag.extend_from_slice(vals);
                    with_flag.push(1.0);
                    Tensor::from_vec(with_flag, [1, 1, *dim + 1])?
                } else {
                    Tensor::from_slice(vals, [1, *dim])?
                };
                to_device_dtype(t, self.runner.device, self.runner.dtype)
            }
            (cfg, act) => {
                Err(WorldError::Invalid(format!("action {act:?} does not match model action config {cfg:?}")))
            }
        }
    }
}

fn build_discrete_action_cache(
    cfg: &WorldActionConfig,
    use_history: bool,
    device: Device,
) -> Result<Vec<Tensor>> {
    match *cfg {
        WorldActionConfig::Discrete { num_actions } => {
            let mut cache = Vec::with_capacity(num_actions);
            for i in 0..num_actions {
                let t = if use_history {
                    Tensor::full_with([1, 1], i as f64, DType::U32, device)?
                } else {
                    Tensor::full_with([1], i as f64, DType::U32, device)?
                };
                cache.push(t);
            }
            Ok(cache)
        }
        WorldActionConfig::Continuous { .. } => Ok(Vec::new()),
    }
}
