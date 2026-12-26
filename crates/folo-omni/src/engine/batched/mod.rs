//! Parallel batched autoregressive rollout engine ([`BatchedOmniRolloutEngine`]) evaluating `B`
//! counterfactual trajectories in ONE batched GPU pass with [`folo_gpu::ForwardPlans::run_many`],
//! once-per-step perception context extraction, Common Random Numbers ([`BatchedNoiseMode::Shared`]),
//! on-device [`BatchedOmniRolloutEngine::select_branches`] pruning, and single-pass batched
//! [`FuturePyramid`] detection decoding ([`BatchedOmniRolloutEngine::decode_branch_detections`]).

mod helpers;
mod state;
mod step;

use std::sync::atomic::{AtomicBool, Ordering};

use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::Image;
use folo_data::world::Action;
use folo_gpu::ForwardPlans;
use folo_vision::nms::{Detection, NmsConfig};
use folo_world::{BatchedNoiseMode, SampleConfig};

use crate::error::{OmniError, Result, ensure_omni};
use crate::model::{FoloOmniModel, FuturePyramid};

use super::helpers::{
    autonomous_action, build_action_history, checked_shape_bytes, collect_future_pyramid_weight_tensors,
    empty_action_history, encode_context_frames, encode_prev_n3_from_context, ensure_tight_dense,
    hash_tensor_slice, init_memory, make_prev_n3_tag, next_engine_id, null_action_batch_tensor, tile_batch,
    validate_omni_model_codec,
};
use super::rollout::OmniRolloutState;
use super::{
    AutonomousForecastMode, OmniModel, RolloutMasks, cast_dtype_device, map_future_pyramid,
    validate_context_shape,
};

use self::helpers::{
    broadcast_rollout_state, decode_active_branch_detections_inner, decode_batched_latents,
    make_broadcast_root_tag, validate_and_clone_batched_state,
};
pub use self::state::{BatchedOmniState, BatchedOmniStep, BatchedPriorMode};
use self::state::{FuturePyramidTag, PrevFutureF3Tag};

/// Parallel batched autoregressive rollout runtime over any [`OmniModel`].
pub struct BatchedOmniRolloutEngine<M: OmniModel> {
    pub(super) engine_id: u64,
    pub(super) model: M,
    pub(super) sample_cfg: SampleConfig,
    pub(super) noise_mode: BatchedNoiseMode,
    pub(super) prior_mode: BatchedPriorMode,
    pub(super) state: BatchedOmniState,
    pub(super) plans: ForwardPlans,
    pub(super) perception_plans: ForwardPlans,
    pub(super) future_head_plans: ForwardPlans,
    pub(super) plans_enabled: AtomicBool,
    pub(super) slot_masks: RolloutMasks,
    pub(super) externals: Vec<Tensor>,
    pub(super) future_weight_tensors: Vec<Tensor>,
    pub(super) future_weights_sig_cache: (u64, u64),
    pub(super) device: Device,
    pub(super) dtype: DType,
}

impl<M: OmniModel> BatchedOmniRolloutEngine<M> {
    /// Create a [`BatchedOmniRolloutEngine`] in eval mode with [`BatchedNoiseMode::Shared`] (CRN).
    pub fn new(model: M, sample_cfg: SampleConfig, batch_size: usize, seed: u64) -> Result<Self> {
        ensure_omni!(
            (1..=u32::MAX as usize).contains(&batch_size),
            "BatchedOmniRolloutEngine::new: batch_size {batch_size} must be in 1..={}",
            u32::MAX
        );
        sample_cfg.validate_for_codec(model.codec())?;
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
        let future_weight_tensors = collect_future_pyramid_weight_tensors(model.omni_model());
        let init_epoch = folo_core::backend::storage_write_epoch();
        let init_sig = hash_tensor_slice(&future_weight_tensors);

        Ok(Self {
            engine_id: next_engine_id(),
            model,
            sample_cfg,
            noise_mode: BatchedNoiseMode::Shared,
            prior_mode: BatchedPriorMode::FullEncode,
            state: BatchedOmniState::new_reset(
                context,
                action_history,
                memory,
                None,
                None,
                None,
                batch_size,
                seed,
            ),
            plans: ForwardPlans::new(),
            perception_plans: ForwardPlans::new(),
            future_head_plans: ForwardPlans::new(),
            plans_enabled: AtomicBool::new(true),
            slot_masks: RolloutMasks::new(),
            externals,
            future_weight_tensors,
            future_weights_sig_cache: (init_epoch, init_sig),
            device,
            dtype,
        })
    }

    /// Return the 64-bit `FuturePyramid` weights signature in O(1) when no tensor storage has been
    /// written since the last check, otherwise re-hashing `future_weight_tensors` with zero allocations.
    #[inline]
    pub(super) fn cached_future_weights_sig(&mut self) -> u64 {
        let cur_epoch = folo_core::backend::storage_write_epoch();
        if cur_epoch != self.future_weights_sig_cache.0 {
            self.future_weights_sig_cache = (cur_epoch, hash_tensor_slice(&self.future_weight_tensors));
        }
        self.future_weights_sig_cache.1
    }

    fn optional_future_weights_sig(&mut self, state: &BatchedOmniState) -> Option<u64> {
        (state.last_future_tag.is_some() || state.prev_future_f3_tag.is_some())
            .then(|| self.cached_future_weights_sig())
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
        cfg.validate_for_codec(self.model.codec())?;
        self.sample_cfg = cfg;
        Ok(())
    }

    /// Update the base Philox seed on the current batched state.
    pub(crate) fn set_seed(&mut self, seed: u64) {
        self.state.seed = seed;
    }

    /// Active noise sharing strategy (`Shared` CRN by default).
    pub fn noise_mode(&self) -> BatchedNoiseMode {
        self.noise_mode
    }

    /// Switch between [`BatchedNoiseMode::Shared`] (CRN) and [`BatchedNoiseMode::Independent`].
    pub fn set_noise_mode(&mut self, mode: BatchedNoiseMode) {
        self.noise_mode = mode;
    }

    /// Active Vision → World prior extraction mode (`FullEncode` by default).
    pub fn prior_mode(&self) -> BatchedPriorMode {
        self.prior_mode
    }

    /// Switch between [`BatchedPriorMode::FullEncode`] and [`BatchedPriorMode::FuturePyramidReuse`].
    pub fn set_prior_mode(&mut self, mode: BatchedPriorMode) {
        self.prior_mode = mode;
    }

    /// Builder-style setter for [`BatchedPriorMode`].
    pub fn with_prior_mode(mut self, mode: BatchedPriorMode) -> Self {
        self.prior_mode = mode;
        self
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

    /// Number of GPU Stage-1 perception/prior passes answered from a cached [`ForwardPlans`] replay.
    pub fn perception_plan_replays(&self) -> u64 {
        self.perception_plans.replays()
    }

    /// Reason the last GPU Stage-1 perception/prior plan recording was declined, if any.
    pub fn perception_plan_refusal(&self) -> Option<String> {
        self.perception_plans.refusal()
    }

    /// Number of GPU `decode_branch_detections` calls answered from a cached [`ForwardPlans`] replay.
    pub fn future_head_plan_replays(&self) -> u64 {
        self.future_head_plans.replays()
    }

    /// Reason the last GPU plan recording was declined, if any.
    pub fn plan_refusal(&self) -> Option<String> {
        self.plans.refusal()
    }

    fn finish_broadcast_reset(
        &mut self,
        single_ctx: &Tensor,
        action_history: Tensor,
        seed: Option<u64>,
        caller: &str,
    ) -> Result<()> {
        let b = self.state.batch_size;
        let _ng = no_grad();
        let context = tile_batch(single_ctx, b)?;
        let (_, _, h, w) = context.dims4()?;
        let memory = init_memory(&self.model, b, [h, w], self.dtype, self.device, caller)?;
        let prev_n3 = encode_prev_n3_from_context(&self.model, single_ctx, self.dtype)?
            .map(|n3| tile_batch(&n3, b))
            .transpose()?;
        let prev_n3_tag =
            prev_n3.as_ref().map(|_| make_prev_n3_tag(self.engine_id, &context, self.model.omni_model()));
        let broadcast_root_tag = Some(make_broadcast_root_tag(self.engine_id, &context));
        self.state = BatchedOmniState::new_reset(
            context,
            action_history,
            memory,
            prev_n3,
            prev_n3_tag,
            broadcast_root_tag,
            b,
            seed.unwrap_or(self.state.seed),
        );
        Ok(())
    }

    /// Encode shared `frames` (oldest to newest) and chronological `context_actions` **once** and
    /// tile across all `B` branches on device.
    pub fn reset_broadcast(
        &mut self,
        frames: &[Image],
        context_actions: &[Action],
        seed: Option<u64>,
    ) -> Result<()> {
        ensure_omni!(
            context_actions.len() <= frames.len().saturating_sub(1),
            "BatchedOmniRolloutEngine::reset_broadcast: got {} context_actions for {} frames (at most {} transitions)",
            context_actions.len(),
            frames.len(),
            frames.len().saturating_sub(1)
        );
        let cfg = self.model.config();
        let single_ctx = encode_context_frames(&self.model, frames, self.device, self.dtype)?;
        let single_ah =
            build_action_history(&cfg.action, cfg.context_len, context_actions, self.dtype, self.device)?;
        let action_history = {
            let _ng = no_grad();
            tile_batch(&single_ah, self.state.batch_size)?
        };
        self.finish_broadcast_reset(
            &single_ctx,
            action_history,
            seed,
            "BatchedOmniRolloutEngine::reset_broadcast",
        )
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
        let min_div = if self.model.omni_model().config().pixel_perception { 8 } else { 32 };
        let (h, w) = validate_context_shape(
            &context,
            b,
            expected_c,
            min_div,
            "BatchedOmniRolloutEngine::reset_tensor",
        )?;
        checked_shape_bytes(&[b, expected_c, h, w], self.dtype, "BatchedOmniRolloutEngine::reset_tensor")?;
        let _ng = no_grad();
        let ctx = cast_dtype_device(ensure_tight_dense(&context)?, self.dtype, self.device)?;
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
        self.state = BatchedOmniState::new_reset(
            ctx,
            action_history,
            memory,
            prev_n3,
            prev_n3_tag,
            None,
            b,
            seed.unwrap_or(self.state.seed),
        );
        Ok(())
    }

    /// Reset from a single `[1, C_z * L, H_op, W_op]` tensor by tiling across all `B` branches.
    pub fn reset_tensor_broadcast(&mut self, context: Tensor, seed: Option<u64>) -> Result<()> {
        let cfg = self.model.config();
        let b = self.state.batch_size;
        let expected_c = self.model.codec().latent_channels() * cfg.context_len;
        let min_div = if self.model.omni_model().config().pixel_perception { 8 } else { 32 };
        let (h, w) = validate_context_shape(
            &context,
            1,
            expected_c,
            min_div,
            "BatchedOmniRolloutEngine::reset_tensor_broadcast",
        )?;
        checked_shape_bytes(
            &[b, expected_c, h, w],
            self.dtype,
            "BatchedOmniRolloutEngine::reset_tensor_broadcast",
        )?;
        let ctx = {
            let _ng = no_grad();
            cast_dtype_device(ensure_tight_dense(&context)?, self.dtype, self.device)?
        };
        let action_history = empty_action_history(&cfg.action, b, cfg.context_len, self.dtype, self.device)?;
        self.finish_broadcast_reset(
            &ctx,
            action_history,
            seed,
            "BatchedOmniRolloutEngine::reset_tensor_broadcast",
        )
    }

    /// Snapshot the current batched state in O(1).
    pub fn fork_state(&self) -> BatchedOmniState {
        self.state.clone()
    }

    /// Restore a previously snapshotted [`BatchedOmniState`] with strict validation.
    pub fn restore_state(&mut self, state: &BatchedOmniState) -> Result<()> {
        let future_weights_sig = self.optional_future_weights_sig(state);
        self.state = validate_and_clone_batched_state(
            &self.model,
            self.engine_id,
            state,
            self.state.batch_size,
            self.device,
            self.dtype,
            future_weights_sig,
            "BatchedOmniRolloutEngine::restore_state",
        )?;
        Ok(())
    }

    /// Resample / prune active branches on device by gathering `branch_indices[i]` into slot `i`
    /// (`branch_indices.len() == self.batch_size()`, every index in `0..self.batch_size()`).
    pub fn select_branches(&mut self, branch_indices: &[usize]) -> Result<()> {
        let b = self.state.batch_size;
        ensure_omni!(
            branch_indices.len() == b,
            "BatchedOmniRolloutEngine::select_branches: expected {b} indices, got {}",
            branch_indices.len()
        );
        let ids: Vec<u32> = branch_indices
            .iter()
            .enumerate()
            .map(|(slot, &idx)| {
                ensure_omni!(
                    idx < b,
                    "BatchedOmniRolloutEngine::select_branches: branch_indices[{slot}] = {idx} out of range 0..{b}"
                );
                Ok(idx as u32)
            })
            .collect::<Result<_>>()?;
        let _ng = no_grad();
        let mut idx_tensor = Tensor::from_vec(ids, [b])?;
        if !self.device.is_cpu() {
            idx_tensor = idx_tensor.to_device(self.device)?;
        }
        let gather = |t: &Tensor| ensure_tight_dense(&t.index_select(0, &idx_tensor)?);
        let next_context = gather(&self.state.context)?;
        let next_action_history = gather(&self.state.action_history)?;
        let next_memory = self.state.memory.as_ref().map(gather).transpose()?;
        let next_future =
            self.state.last_future.as_ref().map(|fp| map_future_pyramid(fp, gather)).transpose()?;

        let future_weights_sig = (self.state.last_future_tag.is_some()
            || self.state.prev_future_f3_tag.is_some())
        .then(|| self.cached_future_weights_sig());
        let omni = self.model.omni_model();
        let live_ctx_tag = make_broadcast_root_tag(self.engine_id, &self.state.context);
        let next_broadcast = (self.state.broadcast_root
            && self.state.broadcast_root_tag == Some(live_ctx_tag))
            || branch_indices.windows(2).all(|w| w[0] == w[1]);
        let next_broadcast_tag =
            next_broadcast.then(|| make_broadcast_root_tag(self.engine_id, &next_context));

        let next_future_tag = if self.state.has_valid_last_future(self.engine_id, future_weights_sig)
            && let Some(sig) = future_weights_sig
        {
            next_future
                .as_ref()
                .map(|fp| FuturePyramidTag::new_with_sig(self.engine_id, &next_context, fp, sig))
        } else {
            None
        };
        let (next_prev_future_f3, next_prev_future_f3_tag) =
            if self.state.has_valid_prev_future_f3(self.engine_id, future_weights_sig)
                && let Some(sig) = future_weights_sig
            {
                let gathered = gather(self.state.prev_future_f3.as_ref().expect("checked"))?;
                let tag = PrevFutureF3Tag::new_with_sig(self.engine_id, &next_context, &gathered, sig);
                (Some(gathered), Some(tag))
            } else {
                (None, None)
            };

        let cur_tag = make_prev_n3_tag(self.engine_id, &self.state.context, omni);
        let (next_prev_n3, next_prev_n3_tag) = if let Some(p) = &self.state.prev_n3
            && self.state.prev_n3_tag == Some(cur_tag)
        {
            (Some(gather(p)?), Some(make_prev_n3_tag(self.engine_id, &next_context, omni)))
        } else if next_prev_future_f3.is_some() {
            (None, None)
        } else {
            let encoded = encode_prev_n3_from_context(&self.model, &next_context, self.dtype)?;
            let tag = encoded.as_ref().map(|_| make_prev_n3_tag(self.engine_id, &next_context, omni));
            (encoded, tag)
        };

        self.state.context = next_context;
        self.state.action_history = next_action_history;
        self.state.memory = next_memory;
        self.state.last_future = next_future;
        self.state.last_future_tag = next_future_tag;
        self.state.prev_n3 = next_prev_n3;
        self.state.prev_n3_tag = next_prev_n3_tag;
        self.state.prev_future_f3 = next_prev_future_f3;
        self.state.prev_future_f3_tag = next_prev_future_f3_tag;
        self.state.broadcast_root = next_broadcast;
        self.state.broadcast_root_tag = next_broadcast_tag;
        Ok(())
    }

    /// Decode a latent tensor `[N, C_z, H_op, W_op]` into RGB frames `[N, 3, H, W]` in `[-1, 1]`.
    /// This operation has no frame history. Decoding raw endpoints applies clamping only
    /// for RGB codecs. Use the sampled frames or the newest context slice for corrected RGB.
    pub fn decode_latents(&self, latents: &Tensor) -> Result<Tensor> {
        let cfg = self.sample_cfg;
        self.decode_latents_with_config(latents, &cfg)
    }

    /// Decode a latent tensor `[N, C_z, H_op, W_op]` using explicit `cfg.clamp_output`.
    /// This operation has no frame history. Decoding raw endpoints applies clamping only
    /// for RGB codecs. Use the sampled frames or the newest context slice for corrected RGB.
    pub fn decode_latents_with_config(&self, latents: &Tensor, cfg: &SampleConfig) -> Result<Tensor> {
        decode_batched_latents(&self.model, self.device, self.dtype, latents, cfg)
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
        decode_active_branch_detections_inner(
            self.model.omni_model(),
            self.device,
            &self.future_head_plans,
            step_future,
            active_branches,
            nms,
            iou_alpha,
        )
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
        self.step_batch_inner(actions, cfg, true, true, None)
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
        self.step_batch_inner(actions, cfg, false, true, None)
    }

    /// Advance all `B` trajectories in latent space with explicit `emit_future` control (skipping
    /// `FuturePyramidAdapter` when `emit_future == false` for pure `NeuralReward` MPC lookahead).
    pub fn step_batch_latents_with_options(
        &mut self,
        actions: &[Action],
        cfg: &SampleConfig,
        emit_future: bool,
    ) -> Result<BatchedOmniStep> {
        self.step_batch_inner(actions, cfg, false, emit_future, None)
    }

    /// Roll out a horizon of batched action slices, decoding RGB frames at every step.
    pub fn rollout_batch(
        &mut self,
        actions_per_step: &[impl AsRef<[Action]>],
    ) -> Result<Vec<BatchedOmniStep>> {
        actions_per_step.iter().map(|a| self.step_batch(a.as_ref())).collect()
    }

    /// Roll out a horizon of batched action slices in latent space without pixel decoding.
    pub fn rollout_batch_latents(
        &mut self,
        actions_per_step: &[impl AsRef<[Action]>],
    ) -> Result<Vec<BatchedOmniStep>> {
        actions_per_step.iter().map(|a| self.step_batch_latents(a.as_ref())).collect()
    }

    /// Advance all `B` parallel trajectories by one unconditioned step using the CFG null action
    /// token, automatically skipping 2× CFG batching even when `sample_config().cfg_scale != 1.0`.
    pub fn step_batch_unconditioned(&mut self) -> Result<BatchedOmniStep> {
        let cfg = self.sample_cfg;
        self.step_batch_unconditioned_with_config(&cfg)
    }

    /// Advance all `B` parallel trajectories by one unconditioned step with an explicit [`SampleConfig`]
    /// (skipping 2× CFG batching even when `cfg.cfg_scale != 1.0`).
    pub fn step_batch_unconditioned_with_config(&mut self, cfg: &SampleConfig) -> Result<BatchedOmniStep> {
        self.step_null(cfg, true)
    }

    /// Advance all `B` parallel trajectories by one unconditioned step in latent space without
    /// pixel decoding (skipping 2× CFG batching).
    pub fn step_batch_unconditioned_latents(&mut self) -> Result<BatchedOmniStep> {
        let cfg = self.sample_cfg;
        self.step_null(&cfg, false)
    }

    fn step_null(&mut self, cfg: &SampleConfig, decode: bool) -> Result<BatchedOmniStep> {
        let model_cfg = self.model.config();
        let use_history = self.model.supports_action_history() && model_cfg.context_len > 1;
        let null = null_action_batch_tensor(
            &model_cfg.action,
            self.state.batch_size,
            use_history,
            self.dtype,
            self.device,
        )?;
        self.step_batch_tensor_inner(null, cfg, decode, true, false, None)
    }

    /// Advance all `B` parallel trajectories by one autonomous action-free step under `mode`
    /// completely on-device (zero GPU→CPU readbacks).
    pub fn step_batch_autonomous(&mut self, mode: AutonomousForecastMode) -> Result<BatchedOmniStep> {
        let Some(sampling) = mode.resolve(
            self.model.omni_model().action_prior.is_some(),
            "BatchedOmniRolloutEngine::step_batch_autonomous",
        )?
        else {
            return self.step_batch_unconditioned();
        };
        let cfg = self.sample_cfg;
        let action_tensor = autonomous_action(
            &self.model,
            &self.state.context,
            self.active_prev_n3(),
            &self.state.action_history,
            self.state.memory.as_ref(),
            sampling,
            self.dtype,
            [self.state.seed, self.state.philox_counter, 0x4241_4354],
        )?;
        self.step_batch_tensor_inner(action_tensor, &cfg, true, true, true, None)
    }

    /// Roll out `horizon` autonomous action-free batched steps under `mode`.
    pub fn rollout_batch_autonomous(
        &mut self,
        horizon: usize,
        mode: AutonomousForecastMode,
    ) -> Result<Vec<BatchedOmniStep>> {
        let _ = mode.resolve(
            self.model.omni_model().action_prior.is_some(),
            "BatchedOmniRolloutEngine::rollout_batch_autonomous",
        )?;
        (0..horizon).map(|_| self.step_batch_autonomous(mode)).collect()
    }
}
