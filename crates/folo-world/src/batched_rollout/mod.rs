//! Batched autoregressive rollout engine ([`BatchedRolloutEngine`]) for real-time Model Predictive
//! Control (MPC), tree search, and parallel counterfactual imagination across `B` trajectories in a
//! single batched GPU forward/ODE pass.
//!
//! Mirrors [`crate::RolloutEngine`]'s exact semantics (context ring, action-history ring, optional
//! recurrent [`crate::SpatialMemoryCell`], Philox RNG stream, and [`folo_gpu::ForwardPlans::run_many`]
//! command-list replay) while scaling to arbitrary batch size `B >= 1` and optionally skipping
//! [`crate::SpatialCodec::decode`] during latent-space planning lookahead
//! ([`BatchedRolloutEngine::step_batch_latents`]).
//!
//! Compiles cleanly to `wasm32-unknown-unknown`.

mod helpers;
mod state;

use std::cell::Cell;
use std::collections::HashMap;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::Image;
use folo_data::world::Action;
use folo_gpu::ForwardPlans;

use self::helpers::{
    build_single_action_history, checked_shape_bytes, empty_batched_action_history, ensure_tight_dense,
    init_batched_memory, prepare_action_batch_tensor, tile_batch, validate_action_history, validate_memory,
};
use crate::codec::images_to_context_tensor;
use crate::error::{Result, WorldError};
use crate::model::WorldModel;
use crate::rollout::RolloutState;
use crate::sampler::{SampleConfig, canonical_f32_bits, sample_next_frame_from_noise_with_memory};

pub use self::state::{BatchedRolloutState, BatchedRolloutStep};

/// How per-step Gaussian noise `z0` is sampled across the `B` parallel branches of a
/// [`BatchedRolloutEngine`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum BatchedNoiseMode {
    /// Common Random Numbers (CRN): sample one `[1, C_z, H_z, W_z]` Philox Gaussian tensor from
    /// `(seed, rng_counter)` and broadcast it across all `B` branches on device.
    ///
    /// Guarantees exact parity against `B` independent [`crate::RolloutEngine`] streams seeded
    /// identically and removes inter-branch Monte Carlo noise variance during counterfactual MPC
    /// action comparison.
    #[default]
    Shared,
    /// Independent draws: sample `[B, C_z, H_z, W_z]` in one on-device Philox dispatch so each
    /// branch receives its own stochastic realization (useful for ensemble uncertainty estimation).
    Independent,
}

/// Parallel batched autoregressive rollout engine over any [`WorldModel`].
///
/// Evaluates `B` counterfactual action trajectories simultaneously in one batched ODE/UNet forward
/// pass, keeping the context ring, action-history ring, and optional recurrent memory on device and
/// compiling each `(SampleConfig, decode_frames, noise_mode)` mode into a cached
/// [`ForwardPlans::run_many`] GPU command list.
pub struct BatchedRolloutEngine<W: WorldModel> {
    model: W,
    sample_cfg: SampleConfig,
    noise_mode: BatchedNoiseMode,
    state: BatchedRolloutState,
    plans: ForwardPlans,
    slot_masks: HashMap<([u64; 15], usize, usize, usize), u8>,
    externals: Vec<Tensor>,
    device: Device,
    dtype: DType,
}

impl<W: WorldModel> BatchedRolloutEngine<W> {
    /// Create a [`BatchedRolloutEngine`] in eval mode with a zero-initialised `[batch_size, ...]`
    /// context buffer and [`BatchedNoiseMode::Shared`] (Common Random Numbers).
    ///
    /// Call [`Self::reset_broadcast`], [`Self::reset_from_rollout_state`], or [`Self::reset_tensor`]
    /// before stepping.
    pub fn new(model: W, sample_cfg: SampleConfig, batch_size: usize, seed: u64) -> Result<Self> {
        if batch_size == 0 {
            return Err(WorldError::Invalid("BatchedRolloutEngine::new: batch_size must be >= 1".into()));
        }
        if batch_size > u32::MAX as usize {
            return Err(WorldError::Invalid(format!(
                "BatchedRolloutEngine::new: batch_size {batch_size} exceeds u32::MAX"
            )));
        }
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
                "BatchedRolloutEngine::new: codec latent_channels ({c_z}) and spatial_downsample ({ds}) must be >= 1"
            )));
        }
        if c_z != cfg.latent_channels {
            return Err(WorldError::Invalid(format!(
                "BatchedRolloutEngine::new: codec latent_channels ({c_z}) != model.config().latent_channels ({}); wrap latent backbones with a paired SpatialCodec (e.g. LatentFlowWorldModel)",
                cfg.latent_channels
            )));
        }
        if cfg.latent_space && codec.is_pixel_identity() {
            return Err(WorldError::Invalid(
                "BatchedRolloutEngine::new: latent-space model (latent_space=true) cannot run with PixelIdentityCodec; pair it with a SpatialCodec via LatentFlowWorldModel".into(),
            ));
        }
        let [w, h] = cfg.image_size;
        if !(w as usize).is_multiple_of(ds) || !(h as usize).is_multiple_of(ds) {
            return Err(WorldError::Invalid(format!(
                "BatchedRolloutEngine::new: image_size [{w}, {h}] must be divisible by codec spatial_downsample {ds}"
            )));
        }
        let latent_h = (h as usize) / ds;
        let latent_w = (w as usize) / ds;
        let ctx_c = c_z.checked_mul(cfg.context_len).ok_or_else(|| {
            WorldError::Invalid(format!(
                "BatchedRolloutEngine::new: context channels {c_z} * {} overflows",
                cfg.context_len
            ))
        })?;
        checked_shape_bytes(&[batch_size, ctx_c, latent_h, latent_w], dtype, "BatchedRolloutEngine context")?;
        checked_shape_bytes(&[batch_size, c_z, latent_h, latent_w], dtype, "BatchedRolloutEngine latent")?;
        let context = Tensor::zeros_with([batch_size, ctx_c, latent_h, latent_w], dtype, device)?;
        let action_history =
            empty_batched_action_history(&cfg.action, batch_size, cfg.context_len, dtype, device)?;
        let memory = init_batched_memory(&model, batch_size, [latent_h, latent_w], dtype, device)?;
        let externals: Vec<Tensor> = model.named_tensors().into_iter().map(|nt| nt.tensor).collect();

        Ok(Self {
            model,
            sample_cfg,
            noise_mode: BatchedNoiseMode::Shared,
            state: BatchedRolloutState {
                context,
                action_history,
                memory,
                batch_size,
                step: 0,
                seed,
                rng_counter: 0,
            },
            plans: ForwardPlans::new(),
            slot_masks: HashMap::new(),
            externals,
            device,
            dtype,
        })
    }

    /// Borrow the underlying world model.
    pub fn model(&self) -> &W {
        &self.model
    }

    /// Number of parallel trajectories `B` managed by this engine.
    pub fn batch_size(&self) -> usize {
        self.state.batch_size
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

    /// Active noise sampling strategy across parallel branches.
    pub fn noise_mode(&self) -> BatchedNoiseMode {
        self.noise_mode
    }

    /// Switch between [`BatchedNoiseMode::Shared`] (Common Random Numbers) and
    /// [`BatchedNoiseMode::Independent`] (per-branch independent Gaussian draws).
    pub fn set_noise_mode(&mut self, mode: BatchedNoiseMode) {
        self.noise_mode = mode;
    }

    /// Current batched rollout state.
    pub fn state(&self) -> &BatchedRolloutState {
        &self.state
    }

    /// Enable or disable [`ForwardPlans::run_many`] command-list caching (enabled by default).
    pub fn set_plans_enabled(&self, on: bool) {
        self.plans.set_enabled(on);
    }

    /// Number of GPU batched rollout steps answered from a cached [`ForwardPlans`] command list.
    pub fn plan_replays(&self) -> u64 {
        self.plans.replays()
    }

    /// Reason the last GPU plan recording was declined, if any.
    pub fn plan_refusal(&self) -> Option<String> {
        self.plans.refusal()
    }

    /// Encode the shared visual context (`frames`, oldest to newest) and chronological
    /// `context_actions` **once** through [`WorldModel::codec`] and tile them across all `B`
    /// branches on device.
    ///
    /// Rejects `context_actions.len() > frames.len().saturating_sub(1)` so left-padded static frame
    /// slots never receive real action tokens.
    pub fn reset_broadcast(
        &mut self,
        frames: &[Image],
        context_actions: &[Action],
        seed: Option<u64>,
    ) -> Result<()> {
        if context_actions.len() > frames.len().saturating_sub(1) {
            return Err(WorldError::Invalid(format!(
                "BatchedRolloutEngine::reset_broadcast: got {} context_actions for {} frames (at most {} transitions between consecutive frames)",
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
        let _ng = no_grad();
        with_autocast(false, || -> Result<()> {
            let mut single_ctx = if codec.is_pixel_identity() {
                ctx_rgb
            } else {
                let [w, h] = cfg.image_size;
                let pixels_01 = ctx_rgb
                    .reshape([cfg.context_len, 3, h as usize, w as usize])?
                    .add_scalar(1.0)?
                    .mul_scalar(0.5)?;
                let latents = codec.encode(&pixels_01)?;
                let (lb, lc, lh, lw) = latents.dims4()?;
                if lb != cfg.context_len || lc != c_z || lh != (h as usize) / ds || lw != (w as usize) / ds {
                    return Err(WorldError::Invalid(format!(
                        "codec::encode returned {:?}, expected [{}, {c_z}, {}, {}]",
                        latents.dims(),
                        cfg.context_len,
                        (h as usize) / ds,
                        (w as usize) / ds
                    )));
                }
                latents.reshape([1, c_z * cfg.context_len, lh, lw])?
            };
            if single_ctx.dtype() != self.dtype {
                single_ctx = single_ctx.to_dtype(self.dtype)?;
            }
            if single_ctx.device() != self.device {
                single_ctx = single_ctx.to_device(self.device)?;
            }
            let single_ah = build_single_action_history(
                &cfg.action,
                cfg.context_len,
                context_actions,
                self.dtype,
                self.device,
            )?;
            let b = self.state.batch_size;
            let context = tile_batch(&single_ctx, b)?;
            let action_history = tile_batch(&single_ah, b)?;
            let (_, _, h, w) = context.dims4()?;
            let memory = init_batched_memory(&self.model, b, [h, w], self.dtype, self.device)?;
            self.state = BatchedRolloutState {
                context,
                action_history,
                memory,
                batch_size: b,
                step: 0,
                seed: seed.unwrap_or(self.state.seed),
                rng_counter: 0,
            };
            Ok(())
        })
    }

    /// Broadcast an existing single-stream [`RolloutState`] across all `B` parallel branches on
    /// device with zero pixel re-encoding, inheriting its `context`, `action_history`, optional
    /// `memory`, `step`, `seed`, and `rng_counter`.
    pub fn reset_from_rollout_state(&mut self, state: &RolloutState) -> Result<()> {
        let cfg = self.model.config();
        let expected_c = self.model.codec().latent_channels() * cfg.context_len;
        let (sb, c, h, w) = state.context.dims4().map_err(|_| {
            WorldError::Invalid(format!(
                "BatchedRolloutEngine::reset_from_rollout_state: invalid context shape {:?}",
                state.context.dims()
            ))
        })?;
        if sb != 1 || c != expected_c || h == 0 || w == 0 {
            return Err(WorldError::Invalid(format!(
                "BatchedRolloutEngine::reset_from_rollout_state: context shape [{sb}, {c}, {h}, {w}] does not match [1, {expected_c}, H>0, W>0]"
            )));
        }
        if state.context.device() != self.device || state.context.dtype() != self.dtype {
            return Err(WorldError::Invalid(format!(
                "BatchedRolloutEngine::reset_from_rollout_state: state ({:?}, {}) does not match engine ({:?}, {})",
                state.context.device(),
                state.context.dtype(),
                self.device,
                self.dtype
            )));
        }
        validate_action_history(
            &state.action_history,
            &cfg.action,
            1,
            cfg.context_len,
            self.device,
            self.dtype,
            "BatchedRolloutEngine::reset_from_rollout_state",
        )?;
        validate_memory(
            &self.model,
            &state.memory,
            1,
            [h, w],
            self.device,
            self.dtype,
            "BatchedRolloutEngine::reset_from_rollout_state",
        )?;

        let b = self.state.batch_size;
        let _ng = no_grad();
        let context = tile_batch(&state.context, b)?;
        let action_history = tile_batch(&state.action_history, b)?;
        let memory = match &state.memory {
            Some(m) => {
                let tiled = tile_batch(m, b)?;
                if let Some(exp_b) = self.model.memory_shape(b, [h, w])
                    && tiled.dims() != exp_b
                {
                    return Err(WorldError::Invalid(format!(
                        "BatchedRolloutEngine::reset_from_rollout_state: tiled memory {:?} != model memory_shape {exp_b:?}",
                        tiled.dims()
                    )));
                }
                Some(tiled)
            }
            None => None,
        };
        self.state = BatchedRolloutState {
            context,
            action_history,
            memory,
            batch_size: b,
            step: state.step,
            seed: state.seed,
            rng_counter: state.rng_counter,
        };
        Ok(())
    }

    /// Reset directly from a pre-batched `[B, C_z * L, H_z, W_z]` latent tensor, clearing action
    /// history to null tokens and zeroing optional recurrent memory.
    pub fn reset_tensor(&mut self, context: Tensor, seed: Option<u64>) -> Result<()> {
        let cfg = self.model.config();
        let b = self.state.batch_size;
        let expected_c = self.model.codec().latent_channels() * cfg.context_len;
        let (cb, c, h, w) = context.dims4().map_err(|_| {
            WorldError::Invalid(format!(
                "BatchedRolloutEngine::reset_tensor: expected [{b}, {expected_c}, H, W], got {:?}",
                context.dims()
            ))
        })?;
        if cb != b || c != expected_c || h == 0 || w == 0 {
            return Err(WorldError::Invalid(format!(
                "BatchedRolloutEngine::reset_tensor: shape [{cb}, {c}, {h}, {w}] does not match [{b}, {expected_c}, H>0, W>0]"
            )));
        }
        checked_shape_bytes(&[b, c, h, w], self.dtype, "BatchedRolloutEngine::reset_tensor")?;
        let _ng = no_grad();
        let mut ctx = ensure_tight_dense(&context)?;
        if ctx.dtype() != self.dtype {
            ctx = ctx.to_dtype(self.dtype)?;
        }
        if ctx.device() != self.device {
            ctx = ctx.to_device(self.device)?;
        }
        let action_history =
            empty_batched_action_history(&cfg.action, b, cfg.context_len, self.dtype, self.device)?;
        let memory = init_batched_memory(&self.model, b, [h, w], self.dtype, self.device)?;
        self.state = BatchedRolloutState {
            context: ctx,
            action_history,
            memory,
            batch_size: b,
            step: 0,
            seed: seed.unwrap_or(self.state.seed),
            rng_counter: 0,
        };
        Ok(())
    }

    /// Reset from a single `[1, C_z * L, H_z, W_z]` latent tensor by broadcasting it across all `B`
    /// branches on device, clearing action history to null tokens and zeroing recurrent memory.
    pub fn reset_tensor_broadcast(&mut self, context: Tensor, seed: Option<u64>) -> Result<()> {
        let cfg = self.model.config();
        let expected_c = self.model.codec().latent_channels() * cfg.context_len;
        let (cb, c, h, w) = context.dims4().map_err(|_| {
            WorldError::Invalid(format!(
                "BatchedRolloutEngine::reset_tensor_broadcast: expected [1, {expected_c}, H, W], got {:?}",
                context.dims()
            ))
        })?;
        if cb != 1 || c != expected_c || h == 0 || w == 0 {
            return Err(WorldError::Invalid(format!(
                "BatchedRolloutEngine::reset_tensor_broadcast: shape [{cb}, {c}, {h}, {w}] does not match [1, {expected_c}, H>0, W>0]"
            )));
        }
        let _ng = no_grad();
        let mut ctx = ensure_tight_dense(&context)?;
        if ctx.dtype() != self.dtype {
            ctx = ctx.to_dtype(self.dtype)?;
        }
        if ctx.device() != self.device {
            ctx = ctx.to_device(self.device)?;
        }
        let tiled = tile_batch(&ctx, self.state.batch_size)?;
        self.reset_tensor(tiled, seed)
    }

    /// Snapshot the current batched state for O(1) counterfactual tree branching.
    pub fn fork_state(&self) -> BatchedRolloutState {
        self.state.clone()
    }

    /// Restore a previously snapshotted [`BatchedRolloutState`].
    pub fn restore_state(&mut self, mut state: BatchedRolloutState) -> Result<()> {
        let b = self.state.batch_size;
        if state.batch_size != b {
            return Err(WorldError::Invalid(format!(
                "BatchedRolloutEngine::restore_state: state batch_size {} != engine batch_size {b}",
                state.batch_size
            )));
        }
        let cfg = self.model.config();
        let expected_c = self.model.codec().latent_channels() * cfg.context_len;
        let (cb, c, h, w) = state.context.dims4().map_err(|_| {
            WorldError::Invalid(format!(
                "BatchedRolloutEngine::restore_state: invalid context shape {:?}",
                state.context.dims()
            ))
        })?;
        if cb != b || c != expected_c || h == 0 || w == 0 {
            return Err(WorldError::Invalid(format!(
                "BatchedRolloutEngine::restore_state: context shape [{cb}, {c}, {h}, {w}] does not match [{b}, {expected_c}, H>0, W>0]"
            )));
        }
        if state.context.device() != self.device || state.context.dtype() != self.dtype {
            return Err(WorldError::Invalid(format!(
                "BatchedRolloutEngine::restore_state: state ({:?}, {}) does not match engine ({:?}, {})",
                state.context.device(),
                state.context.dtype(),
                self.device,
                self.dtype
            )));
        }
        validate_action_history(
            &state.action_history,
            &cfg.action,
            b,
            cfg.context_len,
            self.device,
            self.dtype,
            "BatchedRolloutEngine::restore_state",
        )?;
        validate_memory(
            &self.model,
            &state.memory,
            b,
            [h, w],
            self.device,
            self.dtype,
            "BatchedRolloutEngine::restore_state",
        )?;
        let _ng = no_grad();
        state.context = ensure_tight_dense(&state.context)?;
        state.action_history = ensure_tight_dense(&state.action_history)?;
        if let Some(ref mem) = state.memory {
            state.memory = Some(ensure_tight_dense(mem)?);
        }
        self.state = state;
        Ok(())
    }

    /// Resample / prune active branches on device by gathering `branch_indices[i]` into slot `i`
    /// (`branch_indices.len() == self.batch_size()`, every index in `0..self.batch_size()`).
    ///
    /// Useful for beam search, Sequential Monte Carlo, or multi-stage MPC where top-performing
    /// trajectories are duplicated across the batch before continuing imagination lookahead.
    /// Updates are committed atomically so a failed allocation never leaves torn state.
    pub fn select_branches(&mut self, branch_indices: &[usize]) -> Result<()> {
        let b = self.state.batch_size;
        if branch_indices.len() != b {
            return Err(WorldError::Invalid(format!(
                "BatchedRolloutEngine::select_branches: expected {b} indices, got {}",
                branch_indices.len()
            )));
        }
        let mut ids = Vec::with_capacity(b);
        for (slot, &idx) in branch_indices.iter().enumerate() {
            if idx >= b {
                return Err(WorldError::Invalid(format!(
                    "BatchedRolloutEngine::select_branches: branch_indices[{slot}] = {idx} out of range 0..{b}"
                )));
            }
            ids.push(idx as u32);
        }
        let _ng = no_grad();
        let mut idx_tensor = Tensor::from_vec(ids, [b])?;
        if !self.device.is_cpu() {
            idx_tensor = idx_tensor.to_device(self.device)?;
        }
        let next_context = ensure_tight_dense(&self.state.context.index_select(0, &idx_tensor)?)?;
        let next_action_history =
            ensure_tight_dense(&self.state.action_history.index_select(0, &idx_tensor)?)?;
        let next_memory = match &self.state.memory {
            Some(mem) => Some(ensure_tight_dense(&mem.index_select(0, &idx_tensor)?)?),
            None => None,
        };
        self.state.context = next_context;
        self.state.action_history = next_action_history;
        self.state.memory = next_memory;
        Ok(())
    }

    /// Decode a latent tensor `[N, C_z, H_z, W_z]` (e.g. `step.raw_latents` or a single winning
    /// branch slice `step.raw_latents.narrow(0, best, 1)?`) into RGB frames `[N, 3, H, W]` in
    /// `[-1.0, 1.0]` using [`WorldModel::codec`] and the engine's active [`Self::sample_config`]
    /// (`clamp_output` setting for pixel-identity codecs).
    ///
    /// To decode using an explicit per-step [`SampleConfig`], call [`Self::decode_latents_with_config`].
    pub fn decode_latents(&self, latents: &Tensor) -> Result<Tensor> {
        let cfg = self.sample_cfg;
        self.decode_latents_with_config(latents, &cfg)
    }

    /// Decode a latent tensor `[N, C_z, H_z, W_z]` into RGB frames `[N, 3, H, W]` in `[-1.0, 1.0]`
    /// using [`WorldModel::codec`] and `cfg.clamp_output` (for pixel-identity codecs).
    pub fn decode_latents_with_config(&self, latents: &Tensor, cfg: &SampleConfig) -> Result<Tensor> {
        cfg.validate()?;
        let codec = self.model.codec();
        let c_z = codec.latent_channels();
        let (n, c, h, w) = latents.dims4().map_err(|_| {
            WorldError::Invalid(format!(
                "BatchedRolloutEngine::decode_latents: expected [N, {c_z}, H_z, W_z], got {:?}",
                latents.dims()
            ))
        })?;
        if n == 0 || c != c_z || h == 0 || w == 0 {
            return Err(WorldError::Invalid(format!(
                "BatchedRolloutEngine::decode_latents: shape [{n}, {c}, {h}, {w}] does not match [N>0, {c_z}, H_z>0, W_z>0]"
            )));
        }
        if latents.device() != self.device {
            return Err(WorldError::Invalid(format!(
                "BatchedRolloutEngine::decode_latents: tensor device {:?} != engine device {:?}",
                latents.device(),
                self.device
            )));
        }
        let _ng = no_grad();
        with_autocast(false, || -> Result<Tensor> {
            let mut z = ensure_tight_dense(latents)?;
            if z.dtype() != self.dtype {
                z = z.to_dtype(self.dtype)?;
            }
            if codec.is_pixel_identity() {
                if cfg.clamp_output { Ok(z.clamp(-1.0, 1.0)?) } else { Ok(z) }
            } else {
                Ok(codec.decode(&z)?.mul_scalar(2.0)?.sub_scalar(1.0)?)
            }
        })
    }

    /// Advance all `B` parallel trajectories by one step using `actions` (`actions.len() == B`)
    /// and the engine's active [`SampleConfig`], decoding RGB frames (`frames: Some(...)`).
    pub fn step_batch(&mut self, actions: &[Action]) -> Result<BatchedRolloutStep> {
        let cfg = self.sample_cfg;
        self.step_batch_with_config(actions, &cfg)
    }

    /// Advance all `B` parallel trajectories by one step using `actions` and an explicit per-step
    /// [`SampleConfig`], decoding RGB frames (`frames: Some(...)`).
    pub fn step_batch_with_config(
        &mut self,
        actions: &[Action],
        cfg: &SampleConfig,
    ) -> Result<BatchedRolloutStep> {
        self.step_batch_inner(actions, cfg, true)
    }

    /// Advance all `B` parallel trajectories by one step in latent space **without** calling
    /// [`crate::SpatialCodec::decode`], returning `frames: None` alongside device-resident
    /// `raw_latents`, `reward_tensor`, and `done_logits`.
    ///
    /// State evolution (`context`, `action_history`, `memory`, `raw_latents`, `reward_tensor`,
    /// `done_logits`) is identical to [`Self::step_batch`], making this ideal for high-throughput
    /// 256×256+ latent MPC lookahead where pixel decoding is only needed (if at all) on the winning
    /// trajectory via [`Self::decode_latents`].
    pub fn step_batch_latents(&mut self, actions: &[Action]) -> Result<BatchedRolloutStep> {
        let cfg = self.sample_cfg;
        self.step_batch_latents_with_config(actions, &cfg)
    }

    /// Advance all `B` parallel trajectories by one step in latent space using an explicit
    /// [`SampleConfig`], skipping [`crate::SpatialCodec::decode`].
    pub fn step_batch_latents_with_config(
        &mut self,
        actions: &[Action],
        cfg: &SampleConfig,
    ) -> Result<BatchedRolloutStep> {
        self.step_batch_inner(actions, cfg, false)
    }

    /// Roll out a horizon of batched action slices (`actions_per_step[t].as_ref().len() == B`),
    /// decoding RGB frames at every step.
    pub fn rollout_batch(
        &mut self,
        actions_per_step: &[impl AsRef<[Action]>],
    ) -> Result<Vec<BatchedRolloutStep>> {
        let mut out = Vec::with_capacity(actions_per_step.len());
        for actions in actions_per_step {
            out.push(self.step_batch(actions.as_ref())?);
        }
        Ok(out)
    }

    /// Roll out a horizon of batched action slices in latent space without pixel decoding
    /// (`frames: None` on every returned step).
    pub fn rollout_batch_latents(
        &mut self,
        actions_per_step: &[impl AsRef<[Action]>],
    ) -> Result<Vec<BatchedRolloutStep>> {
        let mut out = Vec::with_capacity(actions_per_step.len());
        for actions in actions_per_step {
            out.push(self.step_batch_latents(actions.as_ref())?);
        }
        Ok(out)
    }

    fn step_batch_inner(
        &mut self,
        actions: &[Action],
        cfg: &SampleConfig,
        decode_frames: bool,
    ) -> Result<BatchedRolloutStep> {
        cfg.validate()?;
        let _ng = no_grad();
        with_autocast(false, || -> Result<BatchedRolloutStep> {
            let (batch_size, _, h, w) = self.state.context.dims4()?;
            if batch_size != self.state.batch_size {
                return Err(WorldError::Invalid(format!(
                    "BatchedRolloutEngine::step_batch: state context batch {batch_size} != engine batch_size {}",
                    self.state.batch_size
                )));
            }
            let codec = self.model.codec();
            let c_z = codec.latent_channels();
            let is_pixel_identity = codec.is_pixel_identity();
            let model_cfg = self.model.config();
            let context_len = model_cfg.context_len;
            let use_history = self.model.supports_action_history() && context_len > 1;
            let action_tensor = prepare_action_batch_tensor(
                &model_cfg.action,
                actions,
                batch_size,
                use_history,
                self.dtype,
                self.device,
            )?;

            let tile_z0 = !cfg.deterministic_init
                && matches!(self.noise_mode, BatchedNoiseMode::Shared)
                && batch_size > 1;
            let z0_input = if cfg.deterministic_init {
                Tensor::zeros_with([batch_size, c_z, h, w], self.dtype, self.device)?
            } else {
                let mut step_rng =
                    Rng::seed(folo_data::mix_seed(&[self.state.seed, self.state.rng_counter, 0x574F_524C]));
                match self.noise_mode {
                    BatchedNoiseMode::Shared => {
                        Tensor::randn_on([1, c_z, h, w], 0.0, 1.0, self.dtype, self.device, &mut step_rng)?
                    }
                    BatchedNoiseMode::Independent => Tensor::randn_on(
                        [batch_size, c_z, h, w],
                        0.0,
                        1.0,
                        self.dtype,
                        self.device,
                        &mut step_rng,
                    )?,
                }
            };

            let has_rd = model_cfg.predict_reward_done;
            let expected_mem_shape = self.model.memory_shape(batch_size, [h, w]);
            let has_memory = expected_mem_shape.is_some();
            if has_memory != self.state.memory.is_some() {
                return Err(WorldError::Invalid(format!(
                    "BatchedRolloutEngine::step_batch: state memory presence ({}) disagrees with model memory_shape ({expected_mem_shape:?})",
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
                u64::from(decode_frames),
                u64::from(tile_z0),
            ];
            let slot_key = (plan_key, batch_size, h, w);

            let externals = &self.externals;
            let list_ext = |f: &mut dyn FnMut(&Tensor)| {
                for t in externals {
                    f(t);
                }
            };

            const SLOT_RGB_FRAME: u8 = 1 << 0;
            const SLOT_NEXT_CTX: u8 = 1 << 1;
            const SLOT_RAW_LATENT: u8 = 1 << 2;
            const SLOT_REWARD: u8 = 1 << 3;
            const SLOT_DONE: u8 = 1 << 4;
            const SLOT_NEXT_ACT_HIST: u8 = 1 << 5;
            const SLOT_NEXT_MEMORY: u8 = 1 << 6;
            let recorded_mask = Cell::new(None::<u8>);

            let model = &self.model;
            let mut active_inputs: Vec<&Tensor> = Vec::with_capacity(5);
            active_inputs.push(&self.state.context);
            active_inputs.push(&z0_input);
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

            let expected_mask = self.slot_masks.get(&slot_key).copied();
            let outs = self.plans.run_many::<WorldError>(&plan_key, &active_inputs, &list_ext, |ins| {
                let z0_batch = if tile_z0 { tile_batch(ins[1], batch_size)? } else { ins[1].clone() };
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
                    &z0_batch,
                    mem_in,
                    cfg,
                )?;

                let mut mask = 0u8;
                let mut out = Vec::with_capacity(7);

                // Every tensor pushed to `out` must own a distinct whole GPU buffer so
                // `ForwardPlans::run_many` never rejects aliased outputs.
                if decode_frames {
                    let rgb_frame = if is_pixel_identity {
                        sampled.frame.clone()
                    } else {
                        model.codec().decode(&sampled.frame)?.mul_scalar(2.0)?.sub_scalar(1.0)?
                    };
                    out.push(rgb_frame);
                    mask |= SLOT_RGB_FRAME;
                }

                let next_ctx_aliases_rgb = decode_frames && is_pixel_identity && context_len == 1;
                if !next_ctx_aliases_rgb {
                    if context_len > 1 {
                        let tail = ins[0].narrow(1, c_z, c_z * (context_len - 1))?;
                        let next_ctx = Tensor::cat(&[tail, sampled.frame], 1)?;
                        out.push(next_ctx);
                    } else {
                        out.push(sampled.frame);
                    }
                    mask |= SLOT_NEXT_CTX;
                }

                let clamped_distinct = is_pixel_identity && cfg.clamp_output;
                let sampled_frame_already_emitted = (decode_frames && is_pixel_identity) || context_len == 1;
                let need_raw_slot = clamped_distinct || !sampled_frame_already_emitted;
                if need_raw_slot {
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
                                "BatchedRolloutEngine::step_batch: model returned memory ({:?}, {:?}), expected ({exp_shape:?}, {:?})",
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
                            "BatchedRolloutEngine::step_batch: stateful model omitted memory_out (expected {exp_shape:?})"
                        )));
                    }
                    (None, Some(next_mem)) => {
                        return Err(WorldError::Invalid(format!(
                            "BatchedRolloutEngine::step_batch: stateless model unexpectedly returned memory_out {:?}",
                            next_mem.dims()
                        )));
                    }
                    (None, None) => {}
                }
                if let Some(prev) = expected_mask
                    && prev != mask
                {
                    return Err(WorldError::Invalid(format!(
                        "BatchedRolloutEngine::step_batch: model changed output schema (mask {mask:#x} != cached {prev:#x}) for identical plan signature"
                    )));
                }
                recorded_mask.set(Some(mask));
                Ok(out)
            })?;

            let slot_mask = match recorded_mask.get() {
                Some(m) => {
                    self.slot_masks.insert(slot_key, m);
                    m
                }
                None => expected_mask.ok_or_else(|| {
                    WorldError::Invalid(
                        "BatchedRolloutEngine: missing cached output slot mask for replayed plan".into(),
                    )
                })?,
            };
            if outs.len() != slot_mask.count_ones() as usize {
                return Err(WorldError::Invalid(format!(
                    "BatchedRolloutEngine::step_batch: output count {} does not match slot mask {slot_mask:#x} ({} slots)",
                    outs.len(),
                    slot_mask.count_ones()
                )));
            }

            let mut iter = outs.into_iter();
            let frames = if (slot_mask & SLOT_RGB_FRAME) != 0 {
                Some(iter.next().expect("frames output"))
            } else {
                None
            };
            let next_context = if (slot_mask & SLOT_NEXT_CTX) != 0 {
                iter.next().expect("shifted context output")
            } else {
                frames.as_ref().expect("frames output when next_context aliases frames").clone()
            };
            let raw_latents = if (slot_mask & SLOT_RAW_LATENT) != 0 {
                iter.next().expect("raw latents output")
            } else if decode_frames && is_pixel_identity {
                frames.as_ref().expect("frames output when raw_latents aliases frames").clone()
            } else {
                next_context.clone()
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

            Ok(BatchedRolloutStep { frames, raw_latents, reward_tensor, done_logits, step: self.state.step })
        })
    }
}
