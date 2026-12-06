//! Stateful autoregressive rollout engine ([`RolloutEngine`]) with device-resident context ring,
//! O(1) counterfactual state branching ([`RolloutState`]), and [`folo_gpu::ForwardPlans::run_many`]
//! command-list replay for zero-upload GPU stepping.

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::Image;
use folo_data::world::{Action, DoneFlag};
use folo_gpu::ForwardPlans;

use crate::codec::{
    images_to_context_tensor, neg_one_tensor_to_image, neg_one_tensor_to_image_checked, tensor_all_finite,
};
use crate::config::WorldActionConfig;
use crate::error::{Result, WorldError};
use crate::model::{WorldModel, symexp_f32};
use crate::sampler::{SampleConfig, canonical_f32_bits, sample_next_frame_from_noise_with_memory};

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
        let Some([running, done]) = self.done_logit_pair()? else {
            return Ok(None);
        };
        if (f64::from(done) - f64::from(running)).is_nan() {
            return Ok(Some(None));
        }
        Ok(Some(Some(if done > running { DoneFlag::Terminated } else { DoneFlag::Running })))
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
        let diff = f64::from(done) - f64::from(running);
        if diff.is_nan() {
            return Err(WorldError::Invalid(format!(
                "done_logits produced indeterminate probability: [{running}, {done}]"
            )));
        }
        let prob = if diff >= 0.0 {
            1.0 / (1.0 + (-diff).exp())
        } else {
            let e = diff.exp();
            e / (1.0 + e)
        };
        Ok((prob as f32).clamp(0.0, 1.0))
    }

    fn done_logit_pair(&self) -> Result<Option<[f32; 2]>> {
        let Some(ref t) = self.done_logits else {
            return Ok(None);
        };
        let v = t.to_dtype(DType::F32)?.to_device(Device::Cpu)?.to_vec::<f32>()?;
        if v.len() != 2 {
            return Err(WorldError::Invalid(format!("done_logits expected 2 values, got {}", v.len())));
        }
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
    plans: ForwardPlans,
    plans_enabled: AtomicBool,
    slot_masks: HashMap<([u64; 13], usize, usize), u8>,
    externals: Vec<Tensor>,
    discrete_actions: Vec<Tensor>,
    device: Device,
    dtype: DType,
}

impl<W: WorldModel> RolloutEngine<W> {
    /// Create a [`RolloutEngine`] in eval mode with a zero-initialised context buffer.
    ///
    /// Call [`Self::reset_frames`] or [`Self::reset_tensor`] before stepping.
    pub fn new(model: W, sample_cfg: SampleConfig, seed: u64) -> Result<Self> {
        sample_cfg.validate()?;
        model.eval();
        let device = model.device();
        let dtype = model.weight_dtype();
        let cfg = model.config();
        let codec = model.codec();
        let c_z = codec.latent_channels();
        let ds = codec.spatial_downsample();
        if c_z == 0 || ds == 0 {
            return Err(WorldError::Invalid(format!(
                "RolloutEngine::new: codec latent_channels ({c_z}) and spatial_downsample ({ds}) must be >= 1"
            )));
        }
        if c_z != cfg.latent_channels {
            return Err(WorldError::Invalid(format!(
                "RolloutEngine::new: codec latent_channels ({c_z}) != model.config().latent_channels ({}); wrap latent backbones with a paired SpatialCodec (e.g. LatentFlowWorldModel)",
                cfg.latent_channels
            )));
        }
        if cfg.latent_space && codec.is_pixel_identity() {
            return Err(WorldError::Invalid(
                "RolloutEngine::new: latent-space model (latent_space=true) cannot run with PixelIdentityCodec; pair it with a SpatialCodec via LatentFlowWorldModel".into(),
            ));
        }
        let [w, h] = cfg.image_size;
        if !(w as usize).is_multiple_of(ds) || !(h as usize).is_multiple_of(ds) {
            return Err(WorldError::Invalid(format!(
                "RolloutEngine::new: image_size [{w}, {h}] must be divisible by codec spatial_downsample {ds}"
            )));
        }
        let latent_h = (h as usize) / ds;
        let latent_w = (w as usize) / ds;
        let context = Tensor::zeros_with([1, c_z * cfg.context_len, latent_h, latent_w], dtype, device)?;
        let action_history = empty_action_history(&cfg.action, cfg.context_len, dtype, device)?;
        let memory = init_memory(&model, [latent_h, latent_w], dtype, device)?;
        let externals: Vec<Tensor> = model.named_tensors().into_iter().map(|nt| nt.tensor).collect();
        let use_history = model.supports_action_history() && cfg.context_len > 1;
        let discrete_actions = build_discrete_action_cache(&cfg.action, use_history, device)?;

        Ok(Self {
            model,
            sample_cfg,
            state: RolloutState { context, action_history, memory, step: 0, seed, rng_counter: 0 },
            plans: ForwardPlans::new(),
            plans_enabled: AtomicBool::new(true),
            slot_masks: HashMap::new(),
            externals,
            discrete_actions,
            device,
            dtype,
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
        cfg.validate()?;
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
        self.plans.set_enabled(on);
    }

    pub(crate) fn plans_enabled(&self) -> bool {
        self.plans_enabled.load(Ordering::Relaxed)
    }

    /// Number of GPU rollout steps answered from a cached [`ForwardPlans`] command list.
    pub fn plan_replays(&self) -> u64 {
        self.plans.replays()
    }

    /// Reason the last GPU plan recording was declined, if any.
    pub fn plan_refusal(&self) -> Option<String> {
        self.plans.refusal()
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
        if context_actions.len() > frames.len().saturating_sub(1) {
            return Err(WorldError::Invalid(format!(
                "RolloutEngine::reset_frames_with_actions: got {} context_actions for {} frames (at most {} transitions between consecutive frames)",
                context_actions.len(),
                frames.len(),
                frames.len().saturating_sub(1)
            )));
        }
        let cfg = self.model.config();
        let codec = self.model.codec();
        let c_z = codec.latent_channels();
        let ds = codec.spatial_downsample();
        let ctx_rgb =
            images_to_context_tensor(frames, cfg.context_len, cfg.image_size, self.device, self.dtype)?;
        let ctx = if codec.is_pixel_identity() {
            // Fast path exclusively for `PixelIdentityCodec` (already `[-1, 1]` matching `encode(pixels_01)`).
            ctx_rgb
        } else {
            let _ng = no_grad();
            with_autocast(false, || -> Result<Tensor> {
                let [w, h] = cfg.image_size;
                let pixels_01 = ctx_rgb
                    .reshape([cfg.context_len, 3, h as usize, w as usize])?
                    .add_scalar(1.0)?
                    .mul_scalar(0.5)?;
                let latents = codec.encode(&pixels_01)?;
                let (_, lc, lh, lw) = latents.dims4()?;
                if lc != c_z || lh != (h as usize) / ds || lw != (w as usize) / ds {
                    return Err(WorldError::Invalid(format!(
                        "codec::encode returned {:?}, expected [{}, {c_z}, {}, {}]",
                        latents.dims(),
                        cfg.context_len,
                        (h as usize) / ds,
                        (w as usize) / ds
                    )));
                }
                Ok(latents.reshape([1, c_z * cfg.context_len, lh, lw])?)
            })?
        };
        let action_history =
            build_action_history(&cfg.action, cfg.context_len, context_actions, self.dtype, self.device)?;
        self.reset_tensor_with_history(ctx, action_history, seed)
    }

    /// Reset the context window directly from a `[1, C_z * L, H_z, W_z]` latent tensor, clearing prior
    /// action history to null tokens.
    pub fn reset_tensor(&mut self, context: Tensor, seed: Option<u64>) -> Result<()> {
        let cfg = self.model.config();
        let action_history = empty_action_history(&cfg.action, cfg.context_len, self.dtype, self.device)?;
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
        if b != 1 || c != expected_c {
            return Err(WorldError::Invalid(format!(
                "RolloutEngine::reset_tensor: shape [{b}, {c}, {h}, {w}] does not match [1, {expected_c}, _, _]"
            )));
        }
        let mut ctx = context.contiguous()?;
        if ctx.dtype() != self.dtype {
            ctx = ctx.to_dtype(self.dtype)?;
        }
        if ctx.device() != self.device {
            ctx = ctx.to_device(self.device)?;
        }
        let memory = init_memory(&self.model, [h, w], self.dtype, self.device)?;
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
        let expected_c = self.model.codec().latent_channels() * self.model.config().context_len;
        let (b, c, h, w) = state.context.dims4().map_err(|_| {
            WorldError::Invalid(format!(
                "RolloutEngine::restore_state: invalid context shape {:?}",
                state.context.dims()
            ))
        })?;
        if b != 1 || c != expected_c {
            return Err(WorldError::Invalid(format!(
                "RolloutEngine::restore_state: context channels {c} != expected {expected_c}"
            )));
        }
        if state.context.device() != self.device || state.context.dtype() != self.dtype {
            return Err(WorldError::Invalid(format!(
                "RolloutEngine::restore_state: state ({:?}, {}) does not match engine ({:?}, {})",
                state.context.device(),
                state.context.dtype(),
                self.device,
                self.dtype
            )));
        }
        let cfg = self.model.config();
        let expected_ah_dt = match cfg.action {
            WorldActionConfig::Discrete { .. } => DType::U32,
            WorldActionConfig::Continuous { .. } => self.dtype,
        };
        let valid_ah_shape = match cfg.action {
            WorldActionConfig::Discrete { .. } => state.action_history.dims() == [1, cfg.context_len],
            WorldActionConfig::Continuous { dim } => {
                state.action_history.dims() == [1, cfg.context_len, dim + 1]
            }
        };
        if !valid_ah_shape
            || state.action_history.device() != self.device
            || state.action_history.dtype() != expected_ah_dt
        {
            return Err(WorldError::Invalid(format!(
                "RolloutEngine::restore_state: invalid action_history ({:?}, {:?}, {})",
                state.action_history.dims(),
                state.action_history.device(),
                state.action_history.dtype(),
            )));
        }
        match (self.model.memory_shape(1, [h, w]), &state.memory) {
            (None, None) => {}
            (Some(expected_shape), Some(mem)) => {
                if mem.dims() != expected_shape || mem.device() != self.device || mem.dtype() != self.dtype {
                    return Err(WorldError::Invalid(format!(
                        "RolloutEngine::restore_state: invalid memory ({:?}, {:?}, {}), expected ({expected_shape:?}, {:?}, {})",
                        mem.dims(),
                        mem.device(),
                        mem.dtype(),
                        self.device,
                        self.dtype,
                    )));
                }
            }
            (Some(expected_shape), None) => {
                return Err(WorldError::Invalid(format!(
                    "RolloutEngine::restore_state: missing recurrent memory tensor (expected {expected_shape:?})"
                )));
            }
            (None, Some(mem)) => {
                return Err(WorldError::Invalid(format!(
                    "RolloutEngine::restore_state: unexpected recurrent memory tensor {:?} for stateless model",
                    mem.dims()
                )));
            }
        }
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
        cfg.validate()?;
        let _ng = no_grad();
        with_autocast(false, || -> Result<RolloutStep> {
            let (_, _, h, w) = self.state.context.dims4()?;
            let codec = self.model.codec();
            let c_z = codec.latent_channels();
            let is_pixel_identity = codec.is_pixel_identity();

            let z0 = if cfg.deterministic_init {
                Tensor::zeros_with([1, c_z, h, w], self.dtype, self.device)?
            } else {
                let mut step_rng =
                    Rng::seed(folo_data::mix_seed(&[self.state.seed, self.state.rng_counter, 0x574F_524C]));
                Tensor::randn_on([1, c_z, h, w], 0.0, 1.0, self.dtype, self.device, &mut step_rng)?
            };
            let model_cfg = self.model.config();
            let context_len = model_cfg.context_len;
            let use_history = self.model.supports_action_history() && context_len > 1;
            let action_tensor = self.prepare_action_tensor(action, use_history)?;
            let has_rd = model_cfg.predict_reward_done;
            let expected_mem_shape = self.model.memory_shape(1, [h, w]);
            let has_memory = expected_mem_shape.is_some();
            if has_memory != self.state.memory.is_some() {
                return Err(WorldError::Invalid(format!(
                    "RolloutEngine::step: state memory presence ({}) disagrees with model memory_shape ({expected_mem_shape:?})",
                    self.state.memory.is_some()
                )));
            }
            let engine_device = self.device;
            let engine_dtype = self.dtype;
            let (sched_tag, sched_param_bits) = cfg.schedule.plan_key_parts();
            let plan_key = [
                cfg.solver.plan_tag(),
                cfg.num_steps as u64,
                canonical_f32_bits(cfg.cfg_scale) as u64,
                canonical_f32_bits(cfg.context_noise_level) as u64,
                u64::from(cfg.clamp_output),
                sched_tag,
                sched_param_bits,
                canonical_f32_bits(cfg.cfg_rescale) as u64,
                u64::from(cfg.deterministic_init),
                context_len as u64,
                u64::from(has_rd),
                u64::from(use_history),
                u64::from(has_memory),
            ];
            let slot_key = (plan_key, h, w);

            let externals = &self.externals;
            let list_ext = |f: &mut dyn FnMut(&Tensor)| {
                for t in externals {
                    f(t);
                }
            };

            const SLOT_NEXT_CTX: u8 = 1 << 0;
            const SLOT_RAW_LATENT: u8 = 1 << 1;
            const SLOT_REWARD: u8 = 1 << 2;
            const SLOT_DONE: u8 = 1 << 3;
            const SLOT_NEXT_ACT_HIST: u8 = 1 << 4;
            const SLOT_NEXT_MEMORY: u8 = 1 << 5;
            let recorded_mask = Cell::new(None::<u8>);

            let model = &self.model;
            // Omit `self.state.action_history` from plan inputs when `!use_history` (`context_len == 1`
            // or a single-action `WorldModel`), avoiding GPU buffer-aliasing rejections on repeated
            // discrete actions and preserving the `[B]` / `[B, A]` action contract for custom models.
            let mut active_inputs: Vec<&Tensor> = Vec::with_capacity(5);
            active_inputs.push(&self.state.context);
            active_inputs.push(&z0);
            active_inputs.push(&action_tensor);
            let hist_idx = if use_history {
                let idx = active_inputs.len();
                active_inputs.push(&self.state.action_history);
                Some(idx)
            } else {
                None
            };
            let mem_idx = if let Some(ref mem) = self.state.memory {
                let idx = active_inputs.len();
                active_inputs.push(mem);
                Some(idx)
            } else {
                None
            };
            let outs = self.plans.run_many::<WorldError>(&plan_key, &active_inputs, &list_ext, |ins| {
                let full_action = if let Some(hi) = hist_idx {
                    let tail = ins[hi].narrow(1, 1, context_len - 1)?;
                    Tensor::cat(&[tail, ins[2].clone()], 1)?
                } else {
                    ins[2].clone()
                };
                let mem_in = mem_idx.map(|mi| ins[mi]);
                let sampled = sample_next_frame_from_noise_with_memory(
                    model,
                    ins[0],
                    &full_action,
                    ins[1],
                    mem_in,
                    cfg,
                )?;
                let mut mask = 0u8;
                let mut out = Vec::with_capacity(7);
                let rgb_frame = if is_pixel_identity {
                    sampled.frame.clone()
                } else {
                    model.codec().decode(&sampled.frame)?.mul_scalar(2.0)?.sub_scalar(1.0)?
                };
                out.push(rgb_frame);
                if context_len > 1 {
                    let tail = ins[0].narrow(1, c_z, c_z * (context_len - 1))?;
                    let next_ctx = Tensor::cat(&[tail, sampled.frame], 1)?;
                    out.push(next_ctx);
                    mask |= SLOT_NEXT_CTX;
                } else if !is_pixel_identity {
                    out.push(sampled.frame);
                    mask |= SLOT_NEXT_CTX;
                }
                if (is_pixel_identity && cfg.clamp_output) || (!is_pixel_identity && context_len > 1) {
                    out.push(sampled.raw_frame);
                    mask |= SLOT_RAW_LATENT;
                }
                if let Some(r) = sampled.reward {
                    out.push(r);
                    mask |= SLOT_REWARD;
                }
                if let Some(d) = sampled.done_logits {
                    out.push(d);
                    mask |= SLOT_DONE;
                }
                if use_history {
                    out.push(full_action);
                    mask |= SLOT_NEXT_ACT_HIST;
                }
                match (expected_mem_shape, sampled.memory) {
                    (Some(exp_shape), Some(next_mem)) => {
                        if next_mem.dims() != exp_shape || next_mem.device() != engine_device {
                            return Err(WorldError::Invalid(format!(
                                "RolloutEngine::step: model returned memory ({:?}, {:?}), expected ({exp_shape:?}, {:?})",
                                next_mem.dims(),
                                next_mem.device(),
                                engine_device,
                            )));
                        }
                        let next_mem = if next_mem.dtype() == engine_dtype {
                            next_mem
                        } else {
                            next_mem.to_dtype(engine_dtype)?
                        };
                        out.push(next_mem);
                        mask |= SLOT_NEXT_MEMORY;
                    }
                    (Some(exp_shape), None) => {
                        return Err(WorldError::Invalid(format!(
                            "RolloutEngine::step: stateful model omitted memory_out (expected {exp_shape:?})"
                        )));
                    }
                    (None, Some(next_mem)) => {
                        return Err(WorldError::Invalid(format!(
                            "RolloutEngine::step: stateless model unexpectedly returned memory_out {:?}",
                            next_mem.dims()
                        )));
                    }
                    (None, None) => {}
                }
                recorded_mask.set(Some(mask));
                Ok(out)
            })?;

            let slot_mask = match recorded_mask.get() {
                Some(m) => {
                    self.slot_masks.insert(slot_key, m);
                    m
                }
                None => self.slot_masks.get(&slot_key).copied().ok_or_else(|| {
                    WorldError::Invalid(
                        "RolloutEngine: missing cached output slot mask for replayed plan".into(),
                    )
                })?,
            };

            let mut iter = outs.into_iter();
            let frame = iter.next().expect("frame output");
            let next_context = if (slot_mask & SLOT_NEXT_CTX) != 0 {
                iter.next().expect("shifted context output")
            } else {
                frame.clone()
            };
            let raw_latent = if (slot_mask & SLOT_RAW_LATENT) != 0 {
                iter.next().expect("raw latent output")
            } else if !is_pixel_identity {
                next_context.clone()
            } else {
                frame.clone()
            };
            let reward_tensor = if (slot_mask & SLOT_REWARD) != 0 { iter.next() } else { None };
            let done_logits = if (slot_mask & SLOT_DONE) != 0 { iter.next() } else { None };
            if (slot_mask & SLOT_NEXT_ACT_HIST) != 0 {
                self.state.action_history = iter.next().expect("shifted action history output");
            }
            if (slot_mask & SLOT_NEXT_MEMORY) != 0 {
                self.state.memory = Some(iter.next().expect("next memory output"));
            }

            self.state.context = next_context;
            self.state.step += 1;
            self.state.rng_counter += 1;

            Ok(RolloutStep { frame, raw_latent, reward_tensor, done_logits, step: self.state.step })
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
                if i >= *num_actions {
                    return Err(WorldError::Invalid(format!(
                        "discrete action {i} out of range 0..{num_actions}"
                    )));
                }
                Ok(self.discrete_actions[i].clone())
            }
            (WorldActionConfig::Continuous { dim }, Action::Continuous(vals)) => {
                if vals.len() != *dim {
                    return Err(WorldError::Invalid(format!(
                        "continuous action length {} != expected dim {dim}",
                        vals.len()
                    )));
                }
                if vals.iter().any(|v| !v.is_finite()) {
                    return Err(WorldError::Invalid("continuous action contains non-finite value".into()));
                }
                let mut t = if use_history {
                    let mut with_flag = Vec::with_capacity(*dim + 1);
                    with_flag.extend_from_slice(vals);
                    with_flag.push(1.0);
                    Tensor::from_vec(with_flag, [1, 1, *dim + 1])?
                } else {
                    Tensor::from_slice(vals, [1, *dim])?
                };
                if self.dtype != DType::F32 {
                    t = t.to_dtype(self.dtype)?;
                }
                if !self.device.is_cpu() {
                    t = t.to_device(self.device)?;
                }
                Ok(t)
            }
            (cfg, act) => {
                Err(WorldError::Invalid(format!("action {act:?} does not match model action config {cfg:?}")))
            }
        }
    }
}

fn init_memory<W: WorldModel>(
    model: &W,
    latent_hw: [usize; 2],
    dtype: DType,
    device: Device,
) -> Result<Option<Tensor>> {
    let Some(shape) = model.memory_shape(1, latent_hw) else {
        return Ok(None);
    };
    if shape.contains(&0) {
        return Err(WorldError::Invalid(format!(
            "RolloutEngine: invalid memory_shape {shape:?} for latent_hw {latent_hw:?}"
        )));
    }
    Ok(Some(Tensor::zeros_with(shape, dtype, device)?))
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

fn empty_action_history(
    cfg: &WorldActionConfig,
    context_len: usize,
    dtype: DType,
    device: Device,
) -> Result<Tensor> {
    Ok(match *cfg {
        WorldActionConfig::Discrete { num_actions } => {
            Tensor::full_with([1, context_len], num_actions as f64, DType::U32, device)?
        }
        WorldActionConfig::Continuous { dim } => {
            Tensor::zeros_with([1, context_len, dim + 1], dtype, device)?
        }
    })
}

fn build_action_history(
    cfg: &WorldActionConfig,
    context_len: usize,
    context_actions: &[Action],
    dtype: DType,
    device: Device,
) -> Result<Tensor> {
    let keep = context_actions.len().min(context_len.saturating_sub(1));
    if keep == 0 {
        return empty_action_history(cfg, context_len, dtype, device);
    }
    let tail_start = context_actions.len() - keep;
    let tail = &context_actions[tail_start..];
    let start_slot = context_len - keep;
    match *cfg {
        WorldActionConfig::Discrete { num_actions } => {
            let mut buf = vec![num_actions as u32; context_len];
            for (offset, act) in tail.iter().enumerate() {
                match act {
                    Action::Discrete(idx) if (*idx as usize) < num_actions => {
                        buf[start_slot + offset] = *idx;
                    }
                    other => {
                        return Err(WorldError::Invalid(format!(
                            "context_actions[{}] {other:?} invalid for Discrete({num_actions})",
                            tail_start + offset
                        )));
                    }
                }
            }
            let t = Tensor::from_vec(buf, [1, context_len])?;
            Ok(if device.is_cpu() { t } else { t.to_device(device)? })
        }
        WorldActionConfig::Continuous { dim } => {
            let mut buf = vec![0.0f32; context_len * (dim + 1)];
            for (offset, act) in tail.iter().enumerate() {
                match act {
                    Action::Continuous(vals) if vals.len() == dim && vals.iter().all(|v| v.is_finite()) => {
                        let base = (start_slot + offset) * (dim + 1);
                        buf[base..base + dim].copy_from_slice(vals);
                        buf[base + dim] = 1.0;
                    }
                    other => {
                        return Err(WorldError::Invalid(format!(
                            "context_actions[{}] {other:?} invalid for Continuous({dim})",
                            tail_start + offset
                        )));
                    }
                }
            }
            let mut t = Tensor::from_vec(buf, [1, context_len, dim + 1])?;
            if dtype != DType::F32 {
                t = t.to_dtype(dtype)?;
            }
            Ok(if device.is_cpu() { t } else { t.to_device(device)? })
        }
    }
}
