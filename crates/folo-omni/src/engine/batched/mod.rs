//! Parallel batched autoregressive rollout engine ([`BatchedOmniRolloutEngine`]) evaluating `B`
//! counterfactual trajectories in ONE batched GPU pass with [`folo_gpu::ForwardPlans::run_many`],
//! once-per-step perception context extraction, Common Random Numbers ([`BatchedNoiseMode::Shared`]),
//! on-device [`BatchedOmniRolloutEngine::select_branches`] pruning, and single-pass batched
//! [`FuturePyramid`] detection decoding ([`BatchedOmniRolloutEngine::decode_branch_detections`]).

mod helpers;
mod state;

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::Image;
use folo_data::world::Action;
use folo_gpu::ForwardPlans;
use folo_vision::nms::{Detection, NmsConfig};
use folo_world::{BatchedNoiseMode, SampleConfig};

use crate::error::{OmniError, Result};
use crate::model::{FoloOmniModel, FuturePyramid};

use super::OmniModel;
use super::helpers::{
    build_action_history, canonical_f32_bits, check_wasm_gpu_readback, checked_shape_bytes,
    empty_action_history, encode_context_frames, encode_prev_n3_from_context, ensure_tight_dense,
    future_pyramid_pixel_hw, init_memory, make_prev_n3_tag, next_engine_id, prepare_action_batch_tensor,
    tile_batch, validate_omni_model_codec,
};
use super::rollout::OmniRolloutState;
use super::sampler::sample_next_frame_omni_prepared;

use self::helpers::{
    broadcast_rollout_state, make_broadcast_root_tag, run_batched_perception_planned,
    validate_and_clone_batched_state, validate_context_shape,
};
pub use self::state::{BatchedOmniState, BatchedOmniStep};

/// Parallel batched autoregressive rollout runtime over any [`OmniModel`].
///
/// Evaluates `B` counterfactual trajectories in one batched GPU pass with [`ForwardPlans::run_many`],
/// extracting [`crate::OmniPerceptionContext`] ONCE per step outside the ODE substep loop and
/// decoding all `B` branches' anticipatory detections in one batched `decode_future_head_eval` pass
/// with zero pixel decoding or backbone re-encoding.
pub struct BatchedOmniRolloutEngine<M: OmniModel> {
    engine_id: u64,
    model: M,
    sample_cfg: SampleConfig,
    noise_mode: BatchedNoiseMode,
    state: BatchedOmniState,
    plans: ForwardPlans,
    perception_plans: ForwardPlans,
    future_head_plans: ForwardPlans,
    plans_enabled: AtomicBool,
    slot_masks: HashMap<([u64; 17], usize, usize, usize), u16>,
    externals: Vec<Tensor>,
    device: Device,
    dtype: DType,
}

impl<M: OmniModel> BatchedOmniRolloutEngine<M> {
    /// Create a [`BatchedOmniRolloutEngine`] in eval mode with [`BatchedNoiseMode::Shared`] (CRN).
    pub fn new(model: M, sample_cfg: SampleConfig, batch_size: usize, seed: u64) -> Result<Self> {
        if batch_size == 0 {
            return Err(OmniError::Invalid("BatchedOmniRolloutEngine::new: batch_size must be >= 1".into()));
        }
        if batch_size > u32::MAX as usize {
            return Err(OmniError::Invalid(format!(
                "BatchedOmniRolloutEngine::new: batch_size {batch_size} exceeds u32::MAX"
            )));
        }
        sample_cfg.validate()?;
        model.eval();
        let device = model.device();
        let dtype = model.weight_dtype();
        let cfg = model.config();
        let (c_z, _, latent_h, latent_w) =
            validate_omni_model_codec(&model, "BatchedOmniRolloutEngine::new")?;
        let ctx_c = c_z.checked_mul(cfg.context_len).ok_or_else(|| {
            OmniError::Invalid("BatchedOmniRolloutEngine::new: context channels overflow".into())
        })?;
        checked_shape_bytes(&[batch_size, ctx_c, latent_h, latent_w], dtype, "BatchedOmni context")?;
        checked_shape_bytes(&[batch_size, c_z, latent_h, latent_w], dtype, "BatchedOmni latent")?;
        let context = Tensor::zeros_with([batch_size, ctx_c, latent_h, latent_w], dtype, device)?;
        let action_history = empty_action_history(&cfg.action, batch_size, cfg.context_len, dtype, device)?;
        let memory = init_memory(
            &model,
            batch_size,
            [latent_h, latent_w],
            dtype,
            device,
            "BatchedOmniRolloutEngine::new",
        )?;
        let externals: Vec<Tensor> = model.named_tensors().into_iter().map(|nt| nt.tensor).collect();

        Ok(Self {
            engine_id: next_engine_id(),
            model,
            sample_cfg,
            noise_mode: BatchedNoiseMode::Shared,
            state: BatchedOmniState {
                context,
                action_history,
                memory,
                last_future: None,
                prev_n3: None,
                prev_n3_tag: None,
                broadcast_root: false,
                broadcast_root_tag: None,
                batch_size,
                step: 0,
                seed,
                philox_counter: 0,
            },
            plans: ForwardPlans::new(),
            perception_plans: ForwardPlans::new(),
            future_head_plans: ForwardPlans::new(),
            plans_enabled: AtomicBool::new(true),
            slot_masks: HashMap::new(),
            externals,
            device,
            dtype,
        })
    }

    /// Borrow the underlying [`OmniModel`].
    pub fn model(&self) -> &M {
        &self.model
    }

    /// Consume the engine and return the underlying [`OmniModel`].
    pub fn into_model(self) -> M {
        self.model
    }

    /// Borrow the underlying [`FoloOmniModel`].
    pub fn omni_model(&self) -> &FoloOmniModel {
        self.model.omni_model()
    }

    /// Execution device.
    pub fn device(&self) -> Device {
        self.device
    }

    /// Weight/activation dtype.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Number of parallel trajectories `B`.
    pub fn batch_size(&self) -> usize {
        self.state.batch_size
    }

    /// Active ODE sampling configuration.
    pub fn sample_config(&self) -> &SampleConfig {
        &self.sample_cfg
    }

    /// Update the active ODE sampling configuration.
    pub fn set_sample_config(&mut self, cfg: SampleConfig) -> Result<()> {
        cfg.validate()?;
        self.sample_cfg = cfg;
        Ok(())
    }

    /// Active noise sharing strategy (`Shared` CRN by default).
    pub fn noise_mode(&self) -> BatchedNoiseMode {
        self.noise_mode
    }

    /// Switch between [`BatchedNoiseMode::Shared`] (CRN) and [`BatchedNoiseMode::Independent`].
    pub fn set_noise_mode(&mut self, mode: BatchedNoiseMode) {
        self.noise_mode = mode;
    }

    /// Current batched rollout state.
    pub fn state(&self) -> &BatchedOmniState {
        &self.state
    }

    /// Enable or disable [`ForwardPlans::run_many`] command-list caching (enabled by default).
    pub fn set_plans_enabled(&self, on: bool) {
        self.plans_enabled.store(on, Ordering::Relaxed);
        self.plans.set_enabled(on);
        self.perception_plans.set_enabled(on);
        self.future_head_plans.set_enabled(on);
    }

    /// Number of GPU batched rollout steps answered from a cached [`ForwardPlans`] command list.
    pub fn plan_replays(&self) -> u64 {
        self.plans.replays()
    }

    /// Number of GPU `decode_branch_detections` calls answered from a cached [`ForwardPlans`] replay.
    pub fn future_head_plan_replays(&self) -> u64 {
        self.future_head_plans.replays()
    }

    /// Reason the last GPU plan recording was declined, if any.
    pub fn plan_refusal(&self) -> Option<String> {
        self.plans.refusal()
    }

    /// Encode shared `frames` (oldest to newest) and chronological `context_actions` **once** and
    /// tile across all `B` branches on device.
    pub fn reset_broadcast(
        &mut self,
        frames: &[Image],
        context_actions: &[Action],
        seed: Option<u64>,
    ) -> Result<()> {
        if context_actions.len() > frames.len().saturating_sub(1) {
            return Err(OmniError::Invalid(format!(
                "BatchedOmniRolloutEngine::reset_broadcast: got {} context_actions for {} frames (at most {} transitions)",
                context_actions.len(),
                frames.len(),
                frames.len().saturating_sub(1)
            )));
        }
        let cfg = self.model.config();
        let single_ctx = encode_context_frames(&self.model, frames, self.device, self.dtype)?;
        let single_ah =
            build_action_history(&cfg.action, cfg.context_len, context_actions, self.dtype, self.device)?;
        let b = self.state.batch_size;
        let _ng = no_grad();
        let context = tile_batch(&single_ctx, b)?;
        let action_history = tile_batch(&single_ah, b)?;
        let (_, _, h, w) = context.dims4()?;
        let memory = init_memory(
            &self.model,
            b,
            [h, w],
            self.dtype,
            self.device,
            "BatchedOmniRolloutEngine::reset_broadcast",
        )?;
        let prev_n3 = match encode_prev_n3_from_context(&self.model, &single_ctx, self.dtype)? {
            Some(single_n3) => Some(tile_batch(&single_n3, b)?),
            None => None,
        };
        let prev_n3_tag =
            prev_n3.as_ref().map(|_| make_prev_n3_tag(self.engine_id, &context, self.model.omni_model()));
        let broadcast_root_tag = Some(make_broadcast_root_tag(self.engine_id, &context));
        self.state = BatchedOmniState {
            context,
            action_history,
            memory,
            last_future: None,
            prev_n3,
            prev_n3_tag,
            broadcast_root: true,
            broadcast_root_tag,
            batch_size: b,
            step: 0,
            seed: seed.unwrap_or(self.state.seed),
            philox_counter: 0,
        };
        Ok(())
    }

    /// Broadcast a single-stream [`OmniRolloutState`] across all `B` branches on device with zero
    /// pixel re-encoding, inheriting `context`, `action_history`, `memory`, `last_future`, `step`,
    /// `seed`, and `philox_counter`.
    pub fn reset_from_rollout_state(&mut self, state: &OmniRolloutState) -> Result<()> {
        self.state = broadcast_rollout_state(
            &self.model,
            self.engine_id,
            state,
            self.state.batch_size,
            self.device,
            self.dtype,
            "BatchedOmniRolloutEngine::reset_from_rollout_state",
        )?;
        Ok(())
    }

    /// Reset directly from a pre-batched `[B, C_z * L, H_op, W_op]` context tensor.
    pub fn reset_tensor(&mut self, context: Tensor, seed: Option<u64>) -> Result<()> {
        let cfg = self.model.config();
        let ah = empty_action_history(
            &cfg.action,
            self.state.batch_size,
            cfg.context_len,
            self.dtype,
            self.device,
        )?;
        self.reset_tensor_with_history(context, ah, seed)
    }

    /// Reset directly from pre-batched `[B, C_z * L, H_op, W_op]` context and matching `action_history`.
    pub(crate) fn reset_tensor_with_history(
        &mut self,
        context: Tensor,
        action_history: Tensor,
        seed: Option<u64>,
    ) -> Result<()> {
        let cfg = self.model.config();
        let b = self.state.batch_size;
        let expected_c = self.model.codec().latent_channels() * cfg.context_len;
        let (h, w) =
            validate_context_shape(&context, b, expected_c, "BatchedOmniRolloutEngine::reset_tensor")?;
        checked_shape_bytes(&[b, expected_c, h, w], self.dtype, "BatchedOmniRolloutEngine::reset_tensor")?;
        let _ng = no_grad();
        let mut ctx = ensure_tight_dense(&context)?;
        if ctx.dtype() != self.dtype {
            ctx = ctx.to_dtype(self.dtype)?;
        }
        if ctx.device() != self.device {
            ctx = ctx.to_device(self.device)?;
        }
        let memory = init_memory(
            &self.model,
            b,
            [h, w],
            self.dtype,
            self.device,
            "BatchedOmniRolloutEngine::reset_tensor",
        )?;
        let prev_n3 = encode_prev_n3_from_context(&self.model, &ctx, self.dtype)?;
        let prev_n3_tag =
            prev_n3.as_ref().map(|_| make_prev_n3_tag(self.engine_id, &ctx, self.model.omni_model()));
        self.state = BatchedOmniState {
            context: ctx,
            action_history,
            memory,
            last_future: None,
            prev_n3,
            prev_n3_tag,
            broadcast_root: false,
            broadcast_root_tag: None,
            batch_size: b,
            step: 0,
            seed: seed.unwrap_or(self.state.seed),
            philox_counter: 0,
        };
        Ok(())
    }

    /// Reset from a single `[1, C_z * L, H_op, W_op]` tensor by tiling across all `B` branches.
    pub fn reset_tensor_broadcast(&mut self, context: Tensor, seed: Option<u64>) -> Result<()> {
        let cfg = self.model.config();
        let expected_c = self.model.codec().latent_channels() * cfg.context_len;
        let (h, w) = validate_context_shape(
            &context,
            1,
            expected_c,
            "BatchedOmniRolloutEngine::reset_tensor_broadcast",
        )?;
        checked_shape_bytes(
            &[self.state.batch_size, expected_c, h, w],
            self.dtype,
            "BatchedOmniRolloutEngine::reset_tensor_broadcast",
        )?;
        let _ng = no_grad();
        let mut ctx = ensure_tight_dense(&context)?;
        if ctx.dtype() != self.dtype {
            ctx = ctx.to_dtype(self.dtype)?;
        }
        if ctx.device() != self.device {
            ctx = ctx.to_device(self.device)?;
        }
        let tiled = tile_batch(&ctx, self.state.batch_size)?;
        let b = self.state.batch_size;
        let action_history = empty_action_history(&cfg.action, b, cfg.context_len, self.dtype, self.device)?;
        let memory = init_memory(
            &self.model,
            b,
            [h, w],
            self.dtype,
            self.device,
            "BatchedOmniRolloutEngine::reset_tensor_broadcast",
        )?;
        let prev_n3 = match encode_prev_n3_from_context(&self.model, &ctx, self.dtype)? {
            Some(single_n3) => Some(tile_batch(&single_n3, b)?),
            None => None,
        };
        let prev_n3_tag =
            prev_n3.as_ref().map(|_| make_prev_n3_tag(self.engine_id, &tiled, self.model.omni_model()));
        let broadcast_root_tag = Some(make_broadcast_root_tag(self.engine_id, &tiled));
        self.state = BatchedOmniState {
            context: tiled,
            action_history,
            memory,
            last_future: None,
            prev_n3,
            prev_n3_tag,
            broadcast_root: true,
            broadcast_root_tag,
            batch_size: b,
            step: 0,
            seed: seed.unwrap_or(self.state.seed),
            philox_counter: 0,
        };
        Ok(())
    }

    /// Snapshot the current batched state in O(1).
    pub fn fork_state(&self) -> BatchedOmniState {
        self.state.clone()
    }

    /// Restore a previously snapshotted [`BatchedOmniState`] with strict validation.
    pub fn restore_state(&mut self, state: &BatchedOmniState) -> Result<()> {
        self.state = validate_and_clone_batched_state(
            &self.model,
            self.engine_id,
            state,
            self.state.batch_size,
            self.device,
            self.dtype,
            "BatchedOmniRolloutEngine::restore_state",
        )?;
        Ok(())
    }

    /// Resample / prune active branches on device by gathering `branch_indices[i]` into slot `i`
    /// (`branch_indices.len() == self.batch_size()`, every index in `0..self.batch_size()`).
    pub fn select_branches(&mut self, branch_indices: &[usize]) -> Result<()> {
        let b = self.state.batch_size;
        if branch_indices.len() != b {
            return Err(OmniError::Invalid(format!(
                "BatchedOmniRolloutEngine::select_branches: expected {b} indices, got {}",
                branch_indices.len()
            )));
        }
        let mut ids = Vec::with_capacity(b);
        for (slot, &idx) in branch_indices.iter().enumerate() {
            if idx >= b {
                return Err(OmniError::Invalid(format!(
                    "BatchedOmniRolloutEngine::select_branches: branch_indices[{slot}] = {idx} out of range 0..{b}"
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
        let next_future = match &self.state.last_future {
            Some(fp) => Some(FuturePyramid {
                f3: ensure_tight_dense(&fp.f3.index_select(0, &idx_tensor)?)?,
                f4: ensure_tight_dense(&fp.f4.index_select(0, &idx_tensor)?)?,
                f5: ensure_tight_dense(&fp.f5.index_select(0, &idx_tensor)?)?,
            }),
            None => None,
        };
        let omni = self.model.omni_model();
        let cur_tag = make_prev_n3_tag(self.engine_id, &self.state.context, omni);
        let next_prev_n3 = if let Some(p) = &self.state.prev_n3
            && self.state.prev_n3_tag == Some(cur_tag)
        {
            Some(ensure_tight_dense(&p.index_select(0, &idx_tensor)?)?)
        } else {
            encode_prev_n3_from_context(&self.model, &next_context, self.dtype)?
        };
        let next_prev_n3_tag =
            next_prev_n3.as_ref().map(|_| make_prev_n3_tag(self.engine_id, &next_context, omni));
        let all_same = branch_indices.windows(2).all(|w| w[0] == w[1]);
        let broadcast_valid = self.state.broadcast_root
            && self.state.broadcast_root_tag
                == Some(make_broadcast_root_tag(self.engine_id, &self.state.context));
        let next_broadcast = broadcast_valid || all_same;
        let next_broadcast_tag =
            next_broadcast.then(|| make_broadcast_root_tag(self.engine_id, &next_context));
        self.state.context = next_context;
        self.state.action_history = next_action_history;
        self.state.memory = next_memory;
        self.state.last_future = next_future;
        self.state.prev_n3 = next_prev_n3;
        self.state.prev_n3_tag = next_prev_n3_tag;
        self.state.broadcast_root = next_broadcast;
        self.state.broadcast_root_tag = next_broadcast_tag;
        Ok(())
    }

    /// Decode a latent tensor `[N, C_z, H_op, W_op]` into RGB frames `[N, 3, H, W]` in `[-1, 1]`.
    pub fn decode_latents(&self, latents: &Tensor) -> Result<Tensor> {
        let cfg = self.sample_cfg;
        self.decode_latents_with_config(latents, &cfg)
    }

    /// Decode a latent tensor `[N, C_z, H_op, W_op]` using explicit `cfg.clamp_output`.
    pub fn decode_latents_with_config(&self, latents: &Tensor, cfg: &SampleConfig) -> Result<Tensor> {
        cfg.validate()?;
        let codec = self.model.codec();
        let c_z = codec.latent_channels();
        let (n, c, h, w) = latents.dims4().map_err(|_| {
            OmniError::Invalid(format!(
                "BatchedOmniRolloutEngine::decode_latents: expected [N, {c_z}, H, W], got {:?}",
                latents.dims()
            ))
        })?;
        if n == 0 || c != c_z || h == 0 || w == 0 {
            return Err(OmniError::Invalid(format!(
                "BatchedOmniRolloutEngine::decode_latents: invalid shape [{n}, {c}, {h}, {w}]"
            )));
        }
        if latents.device() != self.device {
            return Err(OmniError::Invalid(format!(
                "BatchedOmniRolloutEngine::decode_latents: device {:?} != engine device {:?}",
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

    /// Run ONE batched `decode_future_head_eval` pass over `step_future` (`[B, ...]`) and decode
    /// every branch's detections cleanly (ZERO pixel decode, ZERO backbone re-encode).
    pub fn decode_branch_detections(
        &self,
        step_future: &FuturePyramid,
        nms: &NmsConfig,
        iou_alpha: f32,
    ) -> Result<Vec<Vec<Detection>>> {
        let b = step_future.f3.dims().first().copied().unwrap_or(0);
        self.decode_active_branch_detections(step_future, b, nms, iou_alpha)
    }

    /// Decode only the leading `active_branches` (`<= B`) branches of `step_future` in ONE batched
    /// `decode_future_head_eval` pass so padded MPC slots skip head and NMS work.
    pub fn decode_active_branch_detections(
        &self,
        step_future: &FuturePyramid,
        active_branches: usize,
        nms: &NmsConfig,
        iou_alpha: f32,
    ) -> Result<Vec<Vec<Detection>>> {
        let (b, _, _, _) = step_future.f3.dims4().map_err(|_| {
            OmniError::Invalid(format!(
                "BatchedOmniRolloutEngine::decode_branch_detections: expected 4-D f3, got {:?}",
                step_future.f3.dims()
            ))
        })?;
        if active_branches > b {
            return Err(OmniError::Invalid(format!(
                "BatchedOmniRolloutEngine::decode_branch_detections: active_branches ({active_branches}) > batch ({b})"
            )));
        }
        if active_branches == 0 {
            return Ok(Vec::new());
        }
        check_wasm_gpu_readback(self.device, "BatchedOmniRolloutEngine::decode_branch_detections")?;
        let omni = self.model.omni_model();
        let input_hw = future_pyramid_pixel_hw(step_future, omni)?;
        let _ng = no_grad();
        with_autocast(false, || -> Result<Vec<Vec<Detection>>> {
            let sliced;
            let fp = if active_branches == b {
                step_future
            } else {
                sliced = FuturePyramid {
                    f3: step_future.f3.narrow(0, 0, active_branches)?.contiguous()?,
                    f4: step_future.f4.narrow(0, 0, active_branches)?.contiguous()?,
                    f5: step_future.f5.narrow(0, 0, active_branches)?.contiguous()?,
                };
                &sliced
            };
            omni.decode_future_detections_planned(fp, input_hw, nms, iou_alpha, Some(&self.future_head_plans))
        })
    }

    /// Advance all `B` parallel trajectories by one step, decoding RGB frames (`frames: Some(...)`).
    pub fn step_batch(&mut self, actions: &[Action]) -> Result<BatchedOmniStep> {
        let cfg = self.sample_cfg;
        self.step_batch_with_config(actions, &cfg)
    }

    /// Advance all `B` trajectories with an explicit [`SampleConfig`], decoding RGB frames.
    pub fn step_batch_with_config(
        &mut self,
        actions: &[Action],
        cfg: &SampleConfig,
    ) -> Result<BatchedOmniStep> {
        self.step_batch_inner(actions, cfg, true, true)
    }

    /// Advance all `B` trajectories in latent space **without** calling `SpatialCodec::decode`
    /// (`frames: None`, `future_pyramid: Some(...)`).
    pub fn step_batch_latents(&mut self, actions: &[Action]) -> Result<BatchedOmniStep> {
        let cfg = self.sample_cfg;
        self.step_batch_latents_with_config(actions, &cfg)
    }

    /// Advance all `B` trajectories in latent space with an explicit [`SampleConfig`].
    pub fn step_batch_latents_with_config(
        &mut self,
        actions: &[Action],
        cfg: &SampleConfig,
    ) -> Result<BatchedOmniStep> {
        self.step_batch_inner(actions, cfg, false, true)
    }

    /// Advance all `B` trajectories in latent space with explicit `emit_future` control (skipping
    /// `FuturePyramidAdapter` when `emit_future == false` for pure `NeuralReward` MPC lookahead).
    pub fn step_batch_latents_with_options(
        &mut self,
        actions: &[Action],
        cfg: &SampleConfig,
        emit_future: bool,
    ) -> Result<BatchedOmniStep> {
        self.step_batch_inner(actions, cfg, false, emit_future)
    }

    /// Roll out a horizon of batched action slices, decoding RGB frames at every step.
    pub fn rollout_batch(
        &mut self,
        actions_per_step: &[impl AsRef<[Action]>],
    ) -> Result<Vec<BatchedOmniStep>> {
        let mut out = Vec::with_capacity(actions_per_step.len());
        for actions in actions_per_step {
            out.push(self.step_batch(actions.as_ref())?);
        }
        Ok(out)
    }

    /// Roll out a horizon of batched action slices in latent space without pixel decoding.
    pub fn rollout_batch_latents(
        &mut self,
        actions_per_step: &[impl AsRef<[Action]>],
    ) -> Result<Vec<BatchedOmniStep>> {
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
        emit_future: bool,
    ) -> Result<BatchedOmniStep> {
        cfg.validate()?;
        let _ng = no_grad();
        with_autocast(false, || -> Result<BatchedOmniStep> {
            let (batch_size, _, h, w) = self.state.context.dims4()?;
            if batch_size != self.state.batch_size {
                return Err(OmniError::Invalid(format!(
                    "BatchedOmniRolloutEngine::step_batch: context batch {batch_size} != engine batch_size {}",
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
                "BatchedOmniRolloutEngine::step_batch",
            )?;

            let tile_z0 = !cfg.deterministic_init
                && matches!(self.noise_mode, BatchedNoiseMode::Shared)
                && batch_size > 1;
            let z0_input = if cfg.deterministic_init {
                Tensor::zeros_with([batch_size, c_z, h, w], self.dtype, self.device)?
            } else {
                let mut step_rng = Rng::seed(folo_data::mix_seed(&[
                    self.state.seed,
                    self.state.philox_counter,
                    0x574F_524C,
                ]));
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
                return Err(OmniError::Invalid(format!(
                    "BatchedOmniRolloutEngine::step_batch: state memory presence ({}) disagrees with model memory_shape ({expected_mem_shape:?})",
                    self.state.memory.is_some()
                )));
            }

            let engine_device = self.device;
            let engine_dtype = self.dtype;
            let omni = self.model.omni_model();
            let broadcast_valid = self.state.broadcast_root
                && self.state.broadcast_root_tag
                    == Some(make_broadcast_root_tag(self.engine_id, &self.state.context));
            let use_broadcast_root = broadcast_valid && batch_size > 1 && omni.object_prior.is_some();
            let prev_n3_valid = self.state.prev_n3.is_some()
                && self.state.prev_n3_tag
                    == Some(make_prev_n3_tag(self.engine_id, &self.state.context, omni));
            let active_prev_n3 = if prev_n3_valid { self.state.prev_n3.as_ref() } else { None };
            let want_grounding = omni.dynamics.has_reward_done();

            // Stage 1: Perception + ObjectPriorInjector + grounding in its own cached ForwardPlans
            // (runs at B=1 + tile when `broadcast_root` is true, and keeps both perception and
            // dynamics plans well under the 256 MiB F32 B=16 cap!).
            let (prepared_prior, next_prev_n3) = run_batched_perception_planned(
                omni,
                &self.perception_plans,
                &self.externals,
                &self.state.context,
                active_prev_n3,
                batch_size,
                use_broadcast_root,
                want_grounding,
            )?;

            let has_prior = prepared_prior.is_some();
            let has_grounding = prepared_prior.as_ref().is_some_and(|p| p.grounding.is_some());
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
                u64::from(emit_future),
                (u64::from(has_prior)) | (u64::from(has_grounding) << 1),
            ];
            let slot_key = (plan_key, batch_size, h, w);

            let externals = &self.externals;
            let list_ext = |f: &mut dyn FnMut(&Tensor)| {
                for t in externals {
                    f(t);
                }
            };

            const SLOT_RGB_FRAME: u16 = 1 << 0;
            const SLOT_NEXT_CTX: u16 = 1 << 1;
            const SLOT_RAW_LATENT: u16 = 1 << 2;
            const SLOT_REWARD: u16 = 1 << 3;
            const SLOT_DONE: u16 = 1 << 4;
            const SLOT_NEXT_ACT_HIST: u16 = 1 << 5;
            const SLOT_NEXT_MEMORY: u16 = 1 << 6;
            const SLOT_FUTURE_PYRAMID: u16 = 1 << 7;
            let recorded_mask = Cell::new(None::<u16>);

            let mut active_inputs: Vec<&Tensor> = Vec::with_capacity(8);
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
            let prior_idxs = if let Some(ref pp) = prepared_prior {
                let si = active_inputs.len();
                active_inputs.push(&pp.spatial);
                let ci = active_inputs.len();
                active_inputs.push(&pp.cond);
                let gi = if let Some(ref g) = pp.grounding {
                    let idx = active_inputs.len();
                    active_inputs.push(g);
                    Some(idx)
                } else {
                    None
                };
                Some((si, ci, gi))
            } else {
                None
            };

            let model = &self.model;
            let outs = self.plans.run_many::<OmniError>(&plan_key, &active_inputs, &list_ext, |ins| {
                let z0_batch = if tile_z0 { tile_batch(ins[1], batch_size)? } else { ins[1].clone() };
                let full_action = if let Some(hi) = hist_idx {
                    let tail = ins[hi].narrow(1, 1, context_len - 1)?;
                    Tensor::cat(&[tail, ins[2].clone()], 1)?
                } else {
                    ins[2].clone()
                };
                let mem_in = mem_idx.map(|mi| ins[mi]);
                let prior_in = prior_idxs.map(|(si, ci, gi)| crate::model::PreparedObjectPrior {
                    spatial: ins[si].clone(),
                    cond: ins[ci].clone(),
                    grounding: gi.map(|i| ins[i].clone()),
                });
                let sampled = sample_next_frame_omni_prepared(
                    model,
                    ins[0],
                    &full_action,
                    &z0_batch,
                    mem_in,
                    prior_in.as_ref(),
                    cfg,
                    emit_future,
                )?;

                let mut mask = 0u16;
                let mut out = Vec::with_capacity(11);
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
                if clamped_distinct || !sampled_frame_already_emitted {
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
                            return Err(OmniError::Invalid(format!(
                                "BatchedOmniRolloutEngine::step_batch: model returned memory ({:?}, {:?}), expected ({exp_shape:?}, {:?})",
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
                        return Err(OmniError::Invalid(format!(
                            "BatchedOmniRolloutEngine::step_batch: stateful model omitted memory_out (expected {exp_shape:?})"
                        )));
                    }
                    (None, Some(next_mem)) => {
                        return Err(OmniError::Invalid(format!(
                            "BatchedOmniRolloutEngine::step_batch: stateless model unexpectedly returned memory_out {:?}",
                            next_mem.dims()
                        )));
                    }
                    (None, None) => {}
                }
                if let Some(fp) = sampled.future_pyramid {
                    out.push(fp.f3);
                    out.push(fp.f4);
                    out.push(fp.f5);
                    mask |= SLOT_FUTURE_PYRAMID;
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
                    OmniError::Invalid(
                        "BatchedOmniRolloutEngine: missing cached output slot mask for replayed plan".into(),
                    )
                })?,
            };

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
            let future_pyramid = if (slot_mask & SLOT_FUTURE_PYRAMID) != 0 {
                let f3 = iter.next().expect("future f3");
                let f4 = iter.next().expect("future f4");
                let f5 = iter.next().expect("future f5");
                Some(FuturePyramid { f3, f4, f5 })
            } else {
                None
            };
            self.state.prev_n3 = next_prev_n3;

            self.state.context = next_context;
            self.state.prev_n3_tag = self
                .state
                .prev_n3
                .as_ref()
                .map(|_| make_prev_n3_tag(self.engine_id, &self.state.context, self.model.omni_model()));
            self.state.broadcast_root = false;
            self.state.broadcast_root_tag = None;
            self.state.last_future = future_pyramid.clone();
            self.state.step += 1;
            self.state.philox_counter += 1;

            Ok(BatchedOmniStep {
                frames,
                raw_latents,
                reward_tensor,
                done_logits,
                future_pyramid,
                step: self.state.step,
            })
        })
    }
}
