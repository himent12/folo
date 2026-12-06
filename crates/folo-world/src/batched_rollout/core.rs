//! Model-borrowing core ([`BatchedRolloutCore`]) backing both [`super::BatchedRolloutEngine`]
//! and [`crate::eval::WorldEvaluator`]'s batched GPU evaluation loops without requiring `W: Clone`.

use std::cell::Cell;
use std::collections::HashMap;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::Image;
use folo_data::world::Action;
use folo_gpu::ForwardPlans;

use super::BatchedNoiseMode;
use super::helpers::{
    build_batched_action_history, build_single_action_history, checked_shape_bytes,
    empty_batched_action_history, ensure_tight_dense, init_batched_memory, prepare_action_batch_tensor,
    tile_batch, validate_action_history, validate_memory,
};
use super::state::{BatchedRolloutState, BatchedRolloutStep};
use crate::codec::{images_batch_to_context_tensor, images_to_context_tensor};
use crate::error::{Result, WorldError};
use crate::model::WorldModel;
use crate::rollout::RolloutState;
use crate::sampler::{SampleConfig, canonical_f32_bits, sample_next_frame_from_noise_with_memory};

pub(crate) struct BatchedRolloutCore {
    sample_cfg: SampleConfig,
    noise_mode: BatchedNoiseMode,
    state: BatchedRolloutState,
    plans: ForwardPlans,
    slot_masks: HashMap<([u64; 15], usize, usize, usize), u8>,
    externals: Vec<Tensor>,
    device: Device,
    dtype: DType,
}

impl BatchedRolloutCore {
    pub(crate) fn new<W: WorldModel>(
        model: &W,
        sample_cfg: SampleConfig,
        batch_size: usize,
        seed: u64,
    ) -> Result<Self> {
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
        let memory = init_batched_memory(model, batch_size, [latent_h, latent_w], dtype, device)?;
        let externals: Vec<Tensor> = model.named_tensors().into_iter().map(|nt| nt.tensor).collect();

        Ok(Self {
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

    pub(crate) fn batch_size(&self) -> usize {
        self.state.batch_size
    }

    pub(crate) fn device(&self) -> Device {
        self.device
    }

    pub(crate) fn dtype(&self) -> DType {
        self.dtype
    }

    pub(crate) fn sample_config(&self) -> &SampleConfig {
        &self.sample_cfg
    }

    pub(crate) fn set_sample_config(&mut self, cfg: SampleConfig) -> Result<()> {
        cfg.validate()?;
        self.sample_cfg = cfg;
        Ok(())
    }

    pub(crate) fn noise_mode(&self) -> BatchedNoiseMode {
        self.noise_mode
    }

    pub(crate) fn set_noise_mode(&mut self, mode: BatchedNoiseMode) {
        self.noise_mode = mode;
    }

    pub(crate) fn state(&self) -> &BatchedRolloutState {
        &self.state
    }

    pub(crate) fn set_plans_enabled(&self, on: bool) {
        self.plans.set_enabled(on);
    }

    pub(crate) fn plan_replays(&self) -> u64 {
        self.plans.replays()
    }

    pub(crate) fn plan_refusal(&self) -> Option<String> {
        self.plans.refusal()
    }

    pub(crate) fn reset_broadcast<W: WorldModel>(
        &mut self,
        model: &W,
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
        let cfg = model.config();
        let codec = model.codec();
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
            let memory = init_batched_memory(model, b, [h, w], self.dtype, self.device)?;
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

    /// Encode `B` distinct episodes' visual contexts and chronological action histories in a single
    /// host-to-device upload and (for latent models) a single batched [`crate::SpatialCodec::encode`]
    /// dispatch, zeroing optional recurrent spatial memory.
    pub(crate) fn reset_batch_frames_with_actions<W: WorldModel>(
        &mut self,
        model: &W,
        episodes: &[(&[Image], &[Action])],
        seed: Option<u64>,
    ) -> Result<()> {
        let b = self.state.batch_size;
        if episodes.len() != b {
            return Err(WorldError::Invalid(format!(
                "BatchedRolloutCore::reset_batch_frames_with_actions: got {} episodes for batch_size {b}",
                episodes.len()
            )));
        }
        let mut frame_slices = Vec::with_capacity(b);
        let mut action_slices = Vec::with_capacity(b);
        for (branch, &(frames, context_actions)) in episodes.iter().enumerate() {
            if context_actions.len() > frames.len().saturating_sub(1) {
                return Err(WorldError::Invalid(format!(
                    "BatchedRolloutCore::reset_batch_frames_with_actions: branch {branch} got {} context_actions for {} frames (at most {} transitions)",
                    context_actions.len(),
                    frames.len(),
                    frames.len().saturating_sub(1)
                )));
            }
            frame_slices.push(frames);
            action_slices.push(context_actions);
        }
        let cfg = model.config();
        let codec = model.codec();
        let c_z = codec.latent_channels();
        let ds = codec.spatial_downsample();
        let ctx_rgb = images_batch_to_context_tensor(
            &frame_slices,
            cfg.context_len,
            cfg.image_size,
            self.device,
            self.dtype,
        )?;
        let _ng = no_grad();
        with_autocast(false, || -> Result<()> {
            let mut context = if codec.is_pixel_identity() {
                ctx_rgb
            } else {
                let [w, h] = cfg.image_size;
                let total_frames = b.checked_mul(cfg.context_len).ok_or_else(|| {
                    WorldError::Invalid(format!(
                        "BatchedRolloutCore::reset_batch_frames_with_actions: batch {b} * context_len {} overflows",
                        cfg.context_len
                    ))
                })?;
                let pixels_01 = ctx_rgb
                    .reshape([total_frames, 3, h as usize, w as usize])?
                    .add_scalar(1.0)?
                    .mul_scalar(0.5)?;
                let latents = codec.encode(&pixels_01)?;
                let (lb, lc, lh, lw) = latents.dims4()?;
                if lb != total_frames || lc != c_z || lh != (h as usize) / ds || lw != (w as usize) / ds {
                    return Err(WorldError::Invalid(format!(
                        "codec::encode returned {:?}, expected [{total_frames}, {c_z}, {}, {}]",
                        latents.dims(),
                        (h as usize) / ds,
                        (w as usize) / ds
                    )));
                }
                latents.reshape([b, c_z * cfg.context_len, lh, lw])?
            };
            context = ensure_tight_dense(&context)?;
            if context.dtype() != self.dtype {
                context = context.to_dtype(self.dtype)?;
            }
            if context.device() != self.device {
                context = context.to_device(self.device)?;
            }
            let action_history = build_batched_action_history(
                &cfg.action,
                cfg.context_len,
                &action_slices,
                self.dtype,
                self.device,
            )?;
            let (_, _, h, w) = context.dims4()?;
            let memory = init_batched_memory(model, b, [h, w], self.dtype, self.device)?;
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

    pub(crate) fn reset_from_rollout_state<W: WorldModel>(
        &mut self,
        model: &W,
        state: &RolloutState,
    ) -> Result<()> {
        let cfg = model.config();
        let expected_c = model.codec().latent_channels() * cfg.context_len;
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
            model,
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
                if let Some(exp_b) = model.memory_shape(b, [h, w])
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

    pub(crate) fn reset_tensor<W: WorldModel>(
        &mut self,
        model: &W,
        context: Tensor,
        seed: Option<u64>,
    ) -> Result<()> {
        let cfg = model.config();
        let b = self.state.batch_size;
        let expected_c = model.codec().latent_channels() * cfg.context_len;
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
        let memory = init_batched_memory(model, b, [h, w], self.dtype, self.device)?;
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

    pub(crate) fn reset_tensor_broadcast<W: WorldModel>(
        &mut self,
        model: &W,
        context: Tensor,
        seed: Option<u64>,
    ) -> Result<()> {
        let cfg = model.config();
        let expected_c = model.codec().latent_channels() * cfg.context_len;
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
        self.reset_tensor(model, tiled, seed)
    }

    pub(crate) fn fork_state(&self) -> BatchedRolloutState {
        self.state.clone()
    }

    pub(crate) fn restore_state<W: WorldModel>(
        &mut self,
        model: &W,
        mut state: BatchedRolloutState,
    ) -> Result<()> {
        let b = self.state.batch_size;
        if state.batch_size != b {
            return Err(WorldError::Invalid(format!(
                "BatchedRolloutEngine::restore_state: state batch_size {} != engine batch_size {b}",
                state.batch_size
            )));
        }
        let cfg = model.config();
        let expected_c = model.codec().latent_channels() * cfg.context_len;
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
            model,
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

    pub(crate) fn select_branches(&mut self, branch_indices: &[usize]) -> Result<()> {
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

    pub(crate) fn decode_latents_with_config<W: WorldModel>(
        &self,
        model: &W,
        latents: &Tensor,
        cfg: &SampleConfig,
    ) -> Result<Tensor> {
        cfg.validate()?;
        let codec = model.codec();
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

    pub(crate) fn step_batch_inner<W: WorldModel>(
        &mut self,
        model: &W,
        actions: &[Action],
        z0_override: Option<Tensor>,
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
            let codec = model.codec();
            let c_z = codec.latent_channels();
            let is_pixel_identity = codec.is_pixel_identity();
            let model_cfg = model.config();
            let context_len = model_cfg.context_len;
            let use_history = model.supports_action_history() && context_len > 1;
            let action_tensor = prepare_action_batch_tensor(
                &model_cfg.action,
                actions,
                batch_size,
                use_history,
                self.dtype,
                self.device,
            )?;

            let (tile_z0, z0_input) = if let Some(z0) = z0_override {
                if z0.dims() != [batch_size, c_z, h, w] {
                    return Err(WorldError::Invalid(format!(
                        "BatchedRolloutCore::step_batch: z0_override shape {:?} != [{batch_size}, {c_z}, {h}, {w}]",
                        z0.dims()
                    )));
                }
                if z0.device() != self.device || z0.dtype() != self.dtype {
                    return Err(WorldError::Invalid(format!(
                        "BatchedRolloutCore::step_batch: z0_override ({:?}, {}) != engine ({:?}, {})",
                        z0.device(),
                        z0.dtype(),
                        self.device,
                        self.dtype
                    )));
                }
                (false, ensure_tight_dense(&z0)?)
            } else {
                let tile_z0 = !cfg.deterministic_init
                    && matches!(self.noise_mode, BatchedNoiseMode::Shared)
                    && batch_size > 1;
                let z0_input = if cfg.deterministic_init {
                    Tensor::zeros_with([batch_size, c_z, h, w], self.dtype, self.device)?
                } else {
                    let mut step_rng = Rng::seed(folo_data::mix_seed(&[
                        self.state.seed,
                        self.state.rng_counter,
                        0x574F_524C,
                    ]));
                    match self.noise_mode {
                        BatchedNoiseMode::Shared => Tensor::randn_on(
                            [1, c_z, h, w],
                            0.0,
                            1.0,
                            self.dtype,
                            self.device,
                            &mut step_rng,
                        )?,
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
                (tile_z0, z0_input)
            };

            let has_rd = model_cfg.predict_reward_done;
            let expected_mem_shape = model.memory_shape(batch_size, [h, w]);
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
