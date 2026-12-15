//! Model-borrowing core ([`BatchedRolloutCore`]) backing both [`super::BatchedRolloutEngine`]
//! and [`crate::eval::WorldEvaluator`]'s batched GPU evaluation loops without requiring `W: Clone`.

use std::collections::HashMap;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::Image;
use folo_data::world::Action;
use folo_gpu::ForwardPlans;

use super::BatchedNoiseMode;
use super::helpers::{
    PlanSlotKey, build_batched_action_history, build_single_action_history, checked_shape_bytes,
    empty_batched_action_history, encode_context_rgb, ensure_tight_dense, init_batched_memory,
    prepare_action_batch_tensor, run_planned_rollout_step, tile_batch, validate_context_actions_len,
    validate_full_state, validate_rollout_model,
};
use super::state::{BatchedRolloutState, BatchedRolloutStep};
use crate::codec::{images_batch_to_context_tensor, images_to_context_tensor, to_device_dtype};
use crate::error::{Result, WorldError};
use crate::model::WorldModel;
use crate::rollout::RolloutState;
use crate::sampler::SampleConfig;

pub(crate) struct BatchedRolloutCore {
    sample_cfg: SampleConfig,
    noise_mode: BatchedNoiseMode,
    state: BatchedRolloutState,
    plans: ForwardPlans,
    slot_masks: HashMap<PlanSlotKey, u8>,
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
        sample_cfg.validate_for_codec(model.codec())?;
        model.eval();
        let device = model.device();
        let dtype = model.weight_dtype();
        let cfg = model.config();
        let (c_z, _ds, latent_h, latent_w) = validate_rollout_model(model, "BatchedRolloutEngine::new")?;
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

    pub(crate) fn set_sample_config(
        &mut self,
        cfg: SampleConfig,
        codec: &dyn crate::SpatialCodec,
    ) -> Result<()> {
        cfg.validate_for_codec(codec)?;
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
        validate_context_actions_len(
            frames.len(),
            context_actions.len(),
            "BatchedRolloutEngine::reset_broadcast",
        )?;
        let cfg = model.config();
        let ctx_rgb =
            images_to_context_tensor(frames, cfg.context_len, cfg.image_size, self.device, self.dtype)?;
        let single_ctx = encode_context_rgb(model, ctx_rgb, 1, self.device, self.dtype, false)?;
        let _ng = no_grad();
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
            validate_context_actions_len(
                frames.len(),
                context_actions.len(),
                format_args!("BatchedRolloutCore::reset_batch_frames_with_actions: branch {branch}"),
            )?;
            frame_slices.push(frames);
            action_slices.push(context_actions);
        }
        let cfg = model.config();
        let ctx_rgb = images_batch_to_context_tensor(
            &frame_slices,
            cfg.context_len,
            cfg.image_size,
            self.device,
            self.dtype,
        )?;
        let context = encode_context_rgb(model, ctx_rgb, b, self.device, self.dtype, true)?;
        let _ng = no_grad();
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
    }

    pub(crate) fn reset_from_rollout_state<W: WorldModel>(
        &mut self,
        model: &W,
        state: &RolloutState,
    ) -> Result<()> {
        let (h, w) = validate_full_state(
            model,
            &state.context,
            &state.action_history,
            &state.memory,
            1,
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
        let ctx = to_device_dtype(ensure_tight_dense(&context)?, self.device, self.dtype)?;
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
        let ctx = to_device_dtype(ensure_tight_dense(&context)?, self.device, self.dtype)?;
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
        validate_full_state(
            model,
            &state.context,
            &state.action_history,
            &state.memory,
            b,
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
        let codec = model.codec();
        cfg.validate_for_codec(codec)?;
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
        cfg.validate_for_codec(model.codec())?;
        let _ng = no_grad();
        with_autocast(false, || -> Result<BatchedRolloutStep> {
            let (batch_size, _, h, w) = self.state.context.dims4()?;
            if batch_size != self.state.batch_size {
                return Err(WorldError::Invalid(format!(
                    "BatchedRolloutEngine::step_batch: state context batch {batch_size} != engine batch_size {}",
                    self.state.batch_size
                )));
            }
            let c_z = model.codec().latent_channels();
            let model_cfg = model.config();
            let use_history = model.supports_action_history() && model_cfg.context_len > 1;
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
                    let noise_b =
                        if matches!(self.noise_mode, BatchedNoiseMode::Shared) { 1 } else { batch_size };
                    Tensor::randn_on([noise_b, c_z, h, w], 0.0, 1.0, self.dtype, self.device, &mut step_rng)?
                };
                (tile_z0, z0_input)
            };

            let out = run_planned_rollout_step(
                model,
                &self.plans,
                &mut self.slot_masks,
                &self.externals,
                &self.state.context,
                &self.state.action_history,
                self.state.memory.as_ref(),
                &z0_input,
                &action_tensor,
                cfg,
                batch_size,
                h,
                w,
                self.device,
                self.dtype,
                use_history,
                decode_frames,
                tile_z0,
                true,
                "BatchedRolloutEngine::step_batch",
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

            Ok(BatchedRolloutStep {
                frames: out.frames,
                raw_latents: out.raw_latents,
                reward_tensor: out.reward_tensor,
                done_logits: out.done_logits,
                step: self.state.step,
            })
        })
    }
}
