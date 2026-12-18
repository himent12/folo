//! Stateful unified autoregressive rollout engine ([`OmniRolloutEngine`]) extracting
//! [`crate::OmniPerceptionContext`] **ONCE** per environment step outside the ODE substep loop,
//! emitting [`FuturePyramid`] on the calibrated conditioned ODE evaluation (`t <= 0.5`), and
//! compiling the entire step into a single cached [`folo_gpu::ForwardPlans::run_many`] command
//! list on GPU.

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::Image;
use folo_data::world::{Action, DoneFlag};
use folo_gpu::ForwardPlans;
use folo_vision::nms::{Detection, NmsConfig};
use folo_world::codec::{neg_one_tensor_to_image_checked, tensor_all_finite};
use folo_world::{SampleConfig, WorldActionConfig, neg_one_tensor_to_image, symexp_f32};

use crate::error::{OmniError, Result, ensure_omni};
use crate::model::action_prior::decode_action_step_tensor;
use crate::model::{FoloOmniModel, FuturePyramid};

use super::helpers::{
    PrevN3Tag, build_action_history, build_discrete_action_cache, canonical_f32_bits,
    check_wasm_gpu_readback, done_prob_from_logits, empty_action_history, encode_context_frames,
    encode_prev_n3_from_context, ensure_tight_dense, future_pyramid_pixel_hw, init_memory, make_prev_n3_tag,
    next_engine_id, resolve_restored_prev_n3, validate_omni_model_codec,
};
use super::sampler::sample_next_frame_omni_cached_cfg;
use super::{
    AutonomousForecastMode, OmniModel, cast_dtype, cast_dtype_device, download_reward_and_done_scalar,
    map_future_pyramid, push_opt_input, resolve_slot_mask, take_future_pyramid, take_slot,
    validate_context_shape, validate_state_common,
};

/// Immutable device-resident snapshot of an [`OmniRolloutEngine`]'s context ring, action history
/// ring, optional recurrent spatial memory, latest [`FuturePyramid`], step index, and Philox RNG
/// stream.
///
/// Cloning an [`OmniRolloutState`] is O(1) (shared immutable tensor storage + counters), making
/// counterfactual branching instantaneous and deterministic.
#[derive(Debug, Clone)]
pub struct OmniRolloutState {
    /// Device-resident context tensor `[1, C_z * L, H_op, W_op]`.
    pub context: Tensor,
    /// Device-resident rolling action history (`[1, L]` `U32` for discrete, `[1, L, dim + 1]` for
    /// continuous), right-aligned so `narrow(1, 1, L - 1)` yields the `L - 1` actions immediately
    /// preceding the next transition.
    pub action_history: Tensor,
    /// Optional device-resident recurrent spatial memory `[1, C_mem, H_op/8, W_op/8]`.
    pub memory: Option<Tensor>,
    /// Optional device-resident [`FuturePyramid`] produced by the most recent step.
    pub last_future: Option<FuturePyramid>,
    /// Optional cached P3 neck feature `n3(c_prev)` (`[1, neck_c3, H_op/8, W_op/8]`) avoiding
    /// double-frame perception encoding across consecutive rollout steps.
    pub(crate) prev_n3: Option<Tensor>,
    /// Provenance tag validating that `prev_n3` matches this engine, `context`, and live weights.
    pub(crate) prev_n3_tag: Option<PrevN3Tag>,
    /// Number of transitions stepped since the last reset.
    pub step: u64,
    /// Base Philox seed for sampling noise.
    pub seed: u64,
    /// Monotonic counter deriving each step's Philox noise stream.
    pub philox_counter: u64,
}

/// Output of one autoregressive [`OmniRolloutEngine::step`].
#[derive(Debug, Clone)]
pub struct OmniRolloutStep {
    /// Device-resident predicted RGB frame `[1, 3, H, W]` in `[-1.0, 1.0]`.
    pub frame: Tensor,
    /// Pre-clamp sampled latent `[1, C_z, H_op, W_op]` directly from the ODE integrator.
    pub raw_latent: Tensor,
    /// Optional device-resident symlog reward `[1, 1]`.
    pub reward_tensor: Option<Tensor>,
    /// Optional device-resident 2-class done logits `[1, 2]` (`[running, done]`).
    pub done_logits: Option<Tensor>,
    /// Optional World → Vision [`FuturePyramid`] emitted on the calibrated conditioned ODE
    /// evaluation (`t <= 0.5`).
    pub future_pyramid: Option<FuturePyramid>,
    /// 1-based step index after applying the action.
    pub step: u64,
}

impl OmniRolloutStep {
    /// Download and convert [`Self::frame`] into an RGB [`Image`].
    pub fn frame_image(&self) -> Result<Image> {
        check_wasm_gpu_readback(self.frame.device(), "OmniRolloutStep::frame_image")?;
        Ok(neg_one_tensor_to_image(&self.frame)?)
    }

    /// Download and convert [`Self::frame`] into an RGB [`Image`], returning `Ok(None)` if either
    /// [`Self::raw_latent`] (pre-clamp) or [`Self::frame`] contains any non-finite value.
    pub fn frame_image_checked(&self) -> Result<Option<Image>> {
        check_wasm_gpu_readback(self.raw_latent.device(), "OmniRolloutStep::frame_image_checked")?;
        if !tensor_all_finite(&self.raw_latent)? {
            return Ok(None);
        }
        Ok(neg_one_tensor_to_image_checked(&self.frame)?)
    }

    /// Download and invert the symlog reward scalar, if predicted.
    pub fn reward(&self) -> Result<Option<f32>> {
        let Some(ref t) = self.reward_tensor else {
            return Ok(None);
        };
        check_wasm_gpu_readback(t.device(), "OmniRolloutStep::reward")?;
        let v = t.to_dtype(DType::F32)?.to_device(Device::Cpu)?.to_vec::<f32>()?;
        Ok(Some(symexp_f32(v.first().copied().unwrap_or(0.0))))
    }

    /// Download and decode the 2-class done logits into a [`DoneFlag`], if predicted.
    pub fn done(&self) -> Result<Option<DoneFlag>> {
        let Some([running, done]) = self.done_logit_pair()? else {
            return Ok(None);
        };
        ensure_omni!(
            running.is_finite() && done.is_finite(),
            "OmniRolloutStep::done: non-finite done_logits ({running}, {done})"
        );
        Ok(Some(if done > running { DoneFlag::Terminated } else { DoneFlag::Running }))
    }

    /// Download and compute the numerically stable `f64` 2-class softmax termination probability
    /// `P(terminated)` in `[0.0, 1.0]` from [`Self::done_logits`], if predicted.
    pub fn done_prob(&self) -> Result<Option<f32>> {
        let Some([running, done]) = self.done_logit_pair()? else {
            return Ok(None);
        };
        Ok(Some(Self::done_prob_from_logits(running, done)?))
    }

    /// Numerically stable `f64` 2-class softmax termination probability `P(terminated)` in
    /// `[0.0, 1.0]` from raw `[running, done]` logits without device readback.
    pub fn done_prob_from_logits(running: f32, done: f32) -> Result<f32> {
        done_prob_from_logits(running, done)
    }

    /// Decode [`Self::future_pyramid`] through `model.decode_future_head_eval` with **ZERO** pixel
    /// re-encoding, always using eval/inference head semantics (`O2o` + `PeakSuppress` when enabled).
    pub fn anticipated_detections(
        &self,
        model: &FoloOmniModel,
        nms: &NmsConfig,
        iou_alpha: f32,
    ) -> Result<Vec<Detection>> {
        let Some(ref fp) = self.future_pyramid else {
            return Ok(Vec::new());
        };
        check_wasm_gpu_readback(fp.f3.device(), "OmniRolloutStep::anticipated_detections")?;
        check_wasm_gpu_readback(model.device(), "OmniRolloutStep::anticipated_detections")?;
        let input_hw = future_pyramid_pixel_hw(fp, model)?;
        let _ng = no_grad();
        with_autocast(false, || -> Result<Vec<Detection>> {
            Ok(model
                .decode_future_detections_planned(fp, input_hw, nms, iou_alpha, None)?
                .pop()
                .unwrap_or_default())
        })
    }

    /// Download both `reward` and `done_prob` in ONE single GPU→CPU transfer when both are present.
    pub(crate) fn reward_and_done_prob(&self) -> Result<(Option<f32>, Option<f32>)> {
        download_reward_and_done_scalar(
            self.reward_tensor.as_ref(),
            self.done_logits.as_ref(),
            "OmniRolloutStep::reward_and_done_prob",
        )
    }

    fn done_logit_pair(&self) -> Result<Option<[f32; 2]>> {
        let Some(ref t) = self.done_logits else {
            return Ok(None);
        };
        check_wasm_gpu_readback(t.device(), "OmniRolloutStep::done_logits")?;
        let v = t.to_dtype(DType::F32)?.to_device(Device::Cpu)?.to_vec::<f32>()?;
        ensure_omni!(v.len() == 2, "done_logits expected 2 values, got {}", v.len());
        Ok(Some([v[0], v[1]]))
    }
}

/// Unified autoregressive rollout runtime over any [`OmniModel`] ([`FoloOmniModel`] or
/// [`crate::LatentOmniModel`]).
pub struct OmniRolloutEngine<M: OmniModel> {
    engine_id: u64,
    model: M,
    sample_cfg: SampleConfig,
    state: OmniRolloutState,
    plans: ForwardPlans,
    plans_enabled: AtomicBool,
    slot_masks: HashMap<([u64; 16], usize, usize), u16>,
    externals: Vec<Tensor>,
    discrete_actions: Vec<Tensor>,
    device: Device,
    dtype: DType,
}

impl<M: OmniModel> OmniRolloutEngine<M> {
    /// Create an [`OmniRolloutEngine`] in eval mode with a zero-initialised context buffer.
    pub fn new(model: M, sample_cfg: SampleConfig, seed: u64) -> Result<Self> {
        sample_cfg.validate_for_codec(model.codec())?;
        model.eval();
        let device = model.device();
        let dtype = model.weight_dtype();
        let cfg = model.config();
        let (c_z, _, latent_h, latent_w) = validate_omni_model_codec(&model, "OmniRolloutEngine::new")?;
        let context = Tensor::zeros_with([1, c_z * cfg.context_len, latent_h, latent_w], dtype, device)?;
        let action_history = empty_action_history(&cfg.action, 1, cfg.context_len, dtype, device)?;
        let memory = init_memory(&model, 1, [latent_h, latent_w], dtype, device, "OmniRolloutEngine::new")?;
        let externals: Vec<Tensor> = model.named_tensors().into_iter().map(|nt| nt.tensor).collect();
        let use_history = model.supports_action_history() && cfg.context_len > 1;
        let discrete_actions = build_discrete_action_cache(&cfg.action, use_history, device)?;

        Ok(Self {
            engine_id: next_engine_id(),
            model,
            sample_cfg,
            state: OmniRolloutState {
                context,
                action_history,
                memory,
                last_future: None,
                prev_n3: None,
                prev_n3_tag: None,
                step: 0,
                seed,
                philox_counter: 0,
            },
            plans: ForwardPlans::new(),
            plans_enabled: AtomicBool::new(true),
            slot_masks: HashMap::new(),
            externals,
            discrete_actions,
            device,
            dtype,
        })
    }

    /// Borrow the underlying [`OmniModel`].
    pub fn model(&self) -> &M {
        &self.model
    }

    /// Borrow the underlying [`FoloOmniModel`].
    pub fn omni_model(&self) -> &FoloOmniModel {
        self.model.omni_model()
    }

    /// Execution device of the model and state tensors.
    pub fn device(&self) -> Device {
        self.device
    }

    /// Weight / activation dtype of the model and state tensors.
    pub fn dtype(&self) -> DType {
        self.dtype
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

    /// Current rollout state.
    pub fn state(&self) -> &OmniRolloutState {
        &self.state
    }

    pub(crate) fn state_mut(&mut self) -> &mut OmniRolloutState {
        &mut self.state
    }

    pub(crate) fn externals(&self) -> &[Tensor] {
        &self.externals
    }

    pub(crate) fn make_prev_n3_tag(&self, context: &Tensor) -> PrevN3Tag {
        make_prev_n3_tag(self.engine_id, context, self.model.omni_model())
    }

    /// Enable or disable [`ForwardPlans::run_many`] command-list caching (enabled by default).
    pub fn set_plans_enabled(&self, on: bool) {
        self.plans_enabled.store(on, Ordering::Relaxed);
        self.plans.set_enabled(on);
    }

    /// Number of GPU rollout steps answered from a cached [`ForwardPlans`] command list.
    pub fn plan_replays(&self) -> u64 {
        self.plans.replays()
    }

    /// Reason the last GPU plan recording was declined, if any.
    pub fn plan_refusal(&self) -> Option<String> {
        self.plans.refusal()
    }

    /// Reset the context window from RGB [`Image`]s (oldest to newest), clearing action history to
    /// null tokens and zeroing recurrent memory.
    pub fn reset_frames(&mut self, frames: &[Image], seed: Option<u64>) -> Result<()> {
        self.reset_frames_with_actions(frames, &[], seed)
    }

    /// Reset the context window from RGB [`Image`]s (oldest to newest) and chronological
    /// `context_actions` transitioning between consecutive frames.
    pub fn reset_frames_with_actions(
        &mut self,
        frames: &[Image],
        context_actions: &[Action],
        seed: Option<u64>,
    ) -> Result<()> {
        ensure_omni!(
            context_actions.len() <= frames.len().saturating_sub(1),
            "OmniRolloutEngine::reset_frames_with_actions: got {} context_actions for {} frames (at most {} transitions)",
            context_actions.len(),
            frames.len(),
            frames.len().saturating_sub(1)
        );
        let cfg = self.model.config();
        let ctx = encode_context_frames(&self.model, frames, self.device, self.dtype)?;
        let action_history =
            build_action_history(&cfg.action, cfg.context_len, context_actions, self.dtype, self.device)?;
        self.state = self.build_reset_state_with_history(ctx, action_history, seed, None)?;
        Ok(())
    }

    /// Reset directly from a `[1, C_z * L, H_op, W_op]` context tensor, clearing action history and
    /// zeroing optional recurrent memory.
    pub fn reset_tensor(&mut self, context: Tensor, seed: Option<u64>) -> Result<()> {
        self.state = self.build_reset_state_with_prev_n3(context, seed, None)?;
        Ok(())
    }

    pub(crate) fn build_reset_state_with_prev_n3(
        &self,
        context: Tensor,
        seed: Option<u64>,
        precomputed_prev_n3: Option<Tensor>,
    ) -> Result<OmniRolloutState> {
        let cfg = self.model.config();
        let action_history = empty_action_history(&cfg.action, 1, cfg.context_len, self.dtype, self.device)?;
        self.build_reset_state_with_history(context, action_history, seed, precomputed_prev_n3)
    }

    fn build_reset_state_with_history(
        &self,
        context: Tensor,
        action_history: Tensor,
        seed: Option<u64>,
        precomputed_prev_n3: Option<Tensor>,
    ) -> Result<OmniRolloutState> {
        let expected_c = self.model.codec().latent_channels() * self.model.config().context_len;
        let min_div = if self.model.omni_model().config().pixel_perception { 8 } else { 32 };
        let (h, w) =
            validate_context_shape(&context, 1, expected_c, min_div, "OmniRolloutEngine::reset_tensor")?;
        let _ng = no_grad();
        let ctx = cast_dtype_device(ensure_tight_dense(&context)?, self.dtype, self.device)?;
        let memory =
            init_memory(&self.model, 1, [h, w], self.dtype, self.device, "OmniRolloutEngine::reset")?;
        let omni = self.model.omni_model();
        let prev_n3 = if omni.object_prior.is_some() && omni.config().context_len >= 2 {
            match precomputed_prev_n3 {
                Some(p) => Some(ensure_tight_dense(&p)?),
                None => encode_prev_n3_from_context(&self.model, &ctx, self.dtype)?,
            }
        } else {
            None
        };
        let prev_n3_tag = prev_n3.as_ref().map(|_| make_prev_n3_tag(self.engine_id, &ctx, omni));
        Ok(OmniRolloutState {
            context: ctx,
            action_history,
            memory,
            last_future: None,
            prev_n3,
            prev_n3_tag,
            step: 0,
            seed: seed.unwrap_or(self.state.seed),
            philox_counter: 0,
        })
    }

    /// Snapshot the current state for O(1) counterfactual branching.
    pub fn fork_state(&self) -> OmniRolloutState {
        self.state.clone()
    }

    /// Restore a previously snapshotted [`OmniRolloutState`] with strict shape, dtype, and device
    /// validation across `context`, `action_history`, optional `memory`, and optional `last_future`.
    pub fn restore_state(&mut self, state: &OmniRolloutState) -> Result<()> {
        let (h, w) = validate_state_common(
            &self.model,
            &state.context,
            &state.action_history,
            &state.memory,
            &state.last_future,
            1,
            self.device,
            self.dtype,
            "OmniRolloutEngine::restore_state",
        )?;
        let _ng = no_grad();
        let context = ensure_tight_dense(&state.context)?;
        let action_history = ensure_tight_dense(&state.action_history)?;
        let memory = state.memory.as_ref().map(ensure_tight_dense).transpose()?;
        let last_future =
            state.last_future.as_ref().map(|fp| map_future_pyramid(fp, ensure_tight_dense)).transpose()?;
        let (prev_n3, prev_n3_tag) = resolve_restored_prev_n3(
            &self.model,
            self.engine_id,
            &state.context,
            &context,
            &state.prev_n3,
            state.prev_n3_tag,
            1,
            [h, w],
            self.device,
            self.dtype,
            "OmniRolloutEngine::restore_state",
        )?;
        self.state = OmniRolloutState {
            context,
            action_history,
            memory,
            last_future,
            prev_n3,
            prev_n3_tag,
            step: state.step,
            seed: state.seed,
            philox_counter: state.philox_counter,
        };
        Ok(())
    }

    /// Advance the rollout by one step using `action` and the engine's active [`SampleConfig`].
    pub fn step(&mut self, action: &Action) -> Result<OmniRolloutStep> {
        let cfg = self.sample_cfg;
        self.step_with_config(action, &cfg)
    }

    /// Advance the rollout by one step using `action` and an explicit per-step [`SampleConfig`].
    pub fn step_with_config(&mut self, action: &Action, cfg: &SampleConfig) -> Result<OmniRolloutStep> {
        let use_history = self.model.supports_action_history() && self.model.config().context_len > 1;
        let action_tensor = self.prepare_action_tensor(action, use_history)?;
        self.step_tensor_with_config(action_tensor, cfg, true)
    }

    /// Advance the rollout by one unconditioned step using the CFG null action token, automatically
    /// skipping 2× CFG batching even when `sample_config().cfg_scale != 1.0`.
    ///
    /// Shifts a null token into the current action slot of `action_history` (retaining earlier
    /// action tokens from prior steps unless [`Self::reset_frames`] was used to clear history).
    pub fn step_unconditioned(&mut self) -> Result<OmniRolloutStep> {
        let cfg = self.sample_cfg;
        self.step_unconditioned_with_config(&cfg)
    }

    /// Advance the rollout by one unconditioned step using an explicit [`SampleConfig`] (skipping
    /// 2× CFG batching and CFG rescale even when `cfg.cfg_scale != 1.0`).
    pub fn step_unconditioned_with_config(&mut self, cfg: &SampleConfig) -> Result<OmniRolloutStep> {
        let use_history = self.model.supports_action_history() && self.model.config().context_len > 1;
        let null_tensor = self.null_action_step_tensor(use_history)?;
        self.step_tensor_with_config(null_tensor, cfg, false)
    }

    /// Roll out `horizon` unconditioned steps using the CFG null action token at every step.
    pub fn rollout_unconditioned(&mut self, horizon: usize) -> Result<Vec<OmniRolloutStep>> {
        (0..horizon).map(|_| self.step_unconditioned()).collect()
    }

    /// Advance the rollout by one autonomous action-free step under `mode`:
    /// - [`AutonomousForecastMode::Auto`]: uses [`crate::ActionPriorHead`] greedily when present,
    ///   otherwise falls back to unconditioned null-action stepping.
    /// - [`AutonomousForecastMode::ActionPriorGreedy`] / [`AutonomousForecastMode::ActionPriorSample`]:
    ///   predicts the next action via [`crate::ActionPriorHead`] from current perception + memory +
    ///   past-only action history (`0..L-1`) and feeds it into the cached rollout step.
    /// - [`AutonomousForecastMode::Unconditioned`]: steps with the CFG null action token.
    pub fn step_autonomous(
        &mut self,
        mode: AutonomousForecastMode,
    ) -> Result<(OmniRolloutStep, Option<Action>)> {
        if mode
            .resolve(self.model.omni_model().action_prior.is_some(), "OmniRolloutEngine::step_autonomous")?
            .is_none()
        {
            return Ok((self.step_unconditioned()?, None));
        }
        let (step, action_tensor) = self.step_autonomous_on_device(mode)?;
        let predicted_action = action_tensor
            .map(|t| {
                decode_action_step_tensor(
                    &t,
                    &self.model.config().action,
                    "OmniRolloutEngine::step_autonomous",
                )
                .map(|mut v| v.pop().expect("single action"))
            })
            .transpose()?;
        Ok((step, predicted_action))
    }

    /// Device-resident autonomous step returning `(OmniRolloutStep, Option<Tensor>)` with zero
    /// synchronous GPU→CPU readbacks (`wasm32` WebGPU safe).
    pub fn step_autonomous_on_device(
        &mut self,
        mode: AutonomousForecastMode,
    ) -> Result<(OmniRolloutStep, Option<Tensor>)> {
        let Some(sampling) = mode.resolve(
            self.model.omni_model().action_prior.is_some(),
            "OmniRolloutEngine::step_autonomous_on_device",
        )?
        else {
            return Ok((self.step_unconditioned()?, None));
        };
        let cfg = self.sample_cfg;
        let action_tensor = {
            let _ng = no_grad();
            with_autocast(false, || -> Result<Tensor> {
                let omni = self.model.omni_model();
                let model_cfg = self.model.config();
                let context_len = model_cfg.context_len;
                let use_history = self.model.supports_action_history() && context_len > 1;
                let valid_prev_n3 = (self.state.prev_n3.is_some()
                    && self.state.prev_n3_tag == Some(self.make_prev_n3_tag(&self.state.context)))
                .then_some(self.state.prev_n3.as_ref())
                .flatten();
                let pctx =
                    omni.extract_perception_context_with_prev_n3(&self.state.context, valid_prev_n3)?;
                let past_actions = if context_len > 1 {
                    Some(self.state.action_history.narrow(1, 1, context_len - 1)?)
                } else {
                    None
                };
                let prior_out =
                    omni.predict_action_prior(&pctx, self.state.memory.as_ref(), past_actions.as_ref())?;
                let mut act_rng = Rng::seed(folo_data::mix_seed(&[
                    self.state.seed,
                    self.state.philox_counter,
                    0x4143_5450,
                ]));
                let action_tensor =
                    prior_out.to_action_step_tensor(sampling, use_history, self.dtype, Some(&mut act_rng))?;
                ensure_tight_dense(&action_tensor)
            })?
        };
        let step = self.step_tensor_with_config(action_tensor.clone(), &cfg, true)?;
        Ok((step, Some(action_tensor)))
    }

    /// Roll out `horizon` autonomous action-free steps strictly on-device (zero GPU→CPU readbacks).
    pub fn rollout_autonomous_on_device(
        &mut self,
        horizon: usize,
        mode: AutonomousForecastMode,
    ) -> Result<Vec<(OmniRolloutStep, Option<Tensor>)>> {
        let _ = mode.resolve(
            self.model.omni_model().action_prior.is_some(),
            "OmniRolloutEngine::rollout_autonomous_on_device",
        )?;
        (0..horizon).map(|_| self.step_autonomous_on_device(mode)).collect()
    }

    /// Roll out `horizon` autonomous action-free steps under `mode`.
    pub fn rollout_autonomous(
        &mut self,
        horizon: usize,
        mode: AutonomousForecastMode,
    ) -> Result<Vec<(OmniRolloutStep, Option<Action>)>> {
        let _ = mode.resolve(
            self.model.omni_model().action_prior.is_some(),
            "OmniRolloutEngine::rollout_autonomous",
        )?;
        (0..horizon).map(|_| self.step_autonomous(mode)).collect()
    }

    fn step_tensor_with_config(
        &mut self,
        action_tensor: Tensor,
        cfg: &SampleConfig,
        allow_cfg: bool,
    ) -> Result<OmniRolloutStep> {
        cfg.validate_for_codec(self.model.codec())?;
        let _ng = no_grad();
        with_autocast(false, || -> Result<OmniRolloutStep> {
            let (_, _, h, w) = self.state.context.dims4()?;
            let codec = self.model.codec();
            let c_z = codec.latent_channels();
            let is_pixel_identity = codec.is_pixel_identity();

            let z0 = if cfg.deterministic_init {
                Tensor::zeros_with([1, c_z, h, w], self.dtype, self.device)?
            } else {
                let mut step_rng = Rng::seed(folo_data::mix_seed(&[
                    self.state.seed,
                    self.state.philox_counter,
                    0x574F_524C,
                ]));
                Tensor::randn_on([1, c_z, h, w], 0.0, 1.0, self.dtype, self.device, &mut step_rng)?
            };

            let model_cfg = self.model.config();
            let context_len = model_cfg.context_len;
            let use_history = self.model.supports_action_history() && context_len > 1;
            let expected_mem_shape = self.model.memory_shape(1, [h, w]);
            let has_memory = expected_mem_shape.is_some();
            ensure_omni!(
                has_memory == self.state.memory.is_some(),
                "OmniRolloutEngine::step: state memory presence ({}) disagrees with model memory_shape ({expected_mem_shape:?})",
                self.state.memory.is_some()
            );

            let engine_device = self.device;
            let mem_dtype = super::helpers::memory_dtype(&self.model, self.dtype);
            let has_prev_n3 = self.state.prev_n3.is_some()
                && self.state.prev_n3_tag == Some(self.make_prev_n3_tag(&self.state.context));
            let (sched_tag, sched_param_bits) = cfg.schedule.plan_key_parts();
            let eff_cfg_scale = if allow_cfg { cfg.cfg_scale } else { 1.0 };
            let eff_cfg_rescale = if allow_cfg { cfg.cfg_rescale } else { 0.0 };
            let plan_key = [
                cfg.solver.plan_tag(),
                cfg.num_steps as u64,
                canonical_f32_bits(eff_cfg_scale) as u64,
                canonical_f32_bits(cfg.context_noise_level) as u64,
                u64::from(cfg.clamp_output)
                    | (u64::from(cfg.color_feedback) << 1)
                    | (u64::from(cfg.motion_feedback) << 2),
                sched_tag,
                sched_param_bits,
                canonical_f32_bits(eff_cfg_rescale) as u64,
                u64::from(cfg.deterministic_init)
                    | (u64::from(cfg.antithetic_mean) << 1)
                    | (u64::from(crate::model::fused_omni_ops_enabled()) << 2),
                context_len as u64,
                u64::from(model_cfg.predict_reward_done),
                u64::from(use_history),
                u64::from(has_memory),
                1u64, // emit_future
                u64::from(has_prev_n3),
                u64::from(!allow_cfg),
            ];
            let slot_key = (plan_key, h, w);
            let externals = &self.externals;
            let list_ext = |f: &mut dyn FnMut(&Tensor)| externals.iter().for_each(f);

            const SLOT_NEXT_CTX: u16 = 1 << 0;
            const SLOT_RAW_LATENT: u16 = 1 << 1;
            const SLOT_REWARD: u16 = 1 << 2;
            const SLOT_DONE: u16 = 1 << 3;
            const SLOT_NEXT_ACT_HIST: u16 = 1 << 4;
            const SLOT_NEXT_MEMORY: u16 = 1 << 5;
            const SLOT_FUTURE_PYRAMID: u16 = 1 << 6;
            const SLOT_NEXT_PREV_N3: u16 = 1 << 7;
            let recorded_mask = Cell::new(None::<u16>);

            let model = &self.model;
            let mut active_inputs: Vec<&Tensor> = Vec::with_capacity(6);
            active_inputs.extend([&self.state.context, &z0, &action_tensor]);
            let hist_idx =
                push_opt_input(&mut active_inputs, use_history.then_some(&self.state.action_history));
            let mem_idx = push_opt_input(&mut active_inputs, self.state.memory.as_ref());
            let prev_n3_idx = push_opt_input(
                &mut active_inputs,
                has_prev_n3.then_some(self.state.prev_n3.as_ref()).flatten(),
            );

            let outs = self.plans.run_many::<OmniError>(&plan_key, &active_inputs, &list_ext, |ins| {
                let full_action = if let Some(hi) = hist_idx {
                    Tensor::cat(&[ins[hi].narrow(1, 1, context_len - 1)?, ins[2].clone()], 1)?
                } else {
                    ins[2].clone()
                };
                let (sampled, next_prev_n3) = sample_next_frame_omni_cached_cfg(
                    model,
                    ins[0],
                    &full_action,
                    ins[1],
                    mem_idx.map(|mi| ins[mi]),
                    None,
                    prev_n3_idx.map(|pi| ins[pi]),
                    cfg,
                    true,
                    false,
                    allow_cfg,
                )?;
                let mut mask = 0u16;
                let mut out = Vec::with_capacity(11);
                let rgb_frame = if is_pixel_identity {
                    sampled.frame.clone()
                } else {
                    model.codec().decode(&sampled.frame)?.mul_scalar(2.0)?.sub_scalar(1.0)?
                };
                out.push(rgb_frame);
                if context_len > 1 {
                    let tail = ins[0].narrow(1, c_z, c_z * (context_len - 1))?;
                    out.push(Tensor::cat(&[tail, sampled.frame], 1)?);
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
                            return Err(OmniError::Invalid(format!(
                                "OmniRolloutEngine::step: model returned memory ({:?}, {:?}), expected ({exp_shape:?}, {:?})",
                                next_mem.dims(),
                                next_mem.device(),
                                engine_device,
                            )));
                        }
                        out.push(cast_dtype(next_mem, mem_dtype)?);
                        mask |= SLOT_NEXT_MEMORY;
                    }
                    (Some(exp_shape), None) => {
                        return Err(OmniError::Invalid(format!(
                            "OmniRolloutEngine::step: stateful model omitted memory_out (expected {exp_shape:?})"
                        )));
                    }
                    (None, Some(next_mem)) => {
                        return Err(OmniError::Invalid(format!(
                            "OmniRolloutEngine::step: stateless model unexpectedly returned memory_out {:?}",
                            next_mem.dims()
                        )));
                    }
                    (None, None) => {}
                }
                if let Some(fp) = sampled.future_pyramid {
                    out.extend([fp.f3, fp.f4, fp.f5]);
                    mask |= SLOT_FUTURE_PYRAMID;
                }
                if let Some(pn3) = next_prev_n3 {
                    out.push(pn3);
                    mask |= SLOT_NEXT_PREV_N3;
                }
                recorded_mask.set(Some(mask));
                Ok(out)
            })?;

            let slot_mask =
                resolve_slot_mask(recorded_mask.get(), &mut self.slot_masks, slot_key, "OmniRolloutEngine")?;
            let mut iter = outs.into_iter();
            let frame = iter.next().expect("frame output");
            let next_context =
                take_slot(slot_mask, SLOT_NEXT_CTX, &mut iter).unwrap_or_else(|| frame.clone());
            let raw_latent = take_slot(slot_mask, SLOT_RAW_LATENT, &mut iter)
                .unwrap_or_else(|| if !is_pixel_identity { next_context.clone() } else { frame.clone() });
            let reward_tensor = take_slot(slot_mask, SLOT_REWARD, &mut iter);
            let done_logits = take_slot(slot_mask, SLOT_DONE, &mut iter);
            if let Some(ah) = take_slot(slot_mask, SLOT_NEXT_ACT_HIST, &mut iter) {
                self.state.action_history = ah;
            }
            if let Some(mem) = take_slot(slot_mask, SLOT_NEXT_MEMORY, &mut iter) {
                self.state.memory = Some(mem);
            }
            let future_pyramid = take_future_pyramid(slot_mask, SLOT_FUTURE_PYRAMID, &mut iter);
            self.state.prev_n3 = match take_slot(slot_mask, SLOT_NEXT_PREV_N3, &mut iter) {
                Some(pn3) => Some(if has_prev_n3 { pn3 } else { ensure_tight_dense(&pn3)? }),
                None => None,
            };

            self.state.context = next_context;
            self.state.prev_n3_tag = self
                .state
                .prev_n3
                .as_ref()
                .map(|_| make_prev_n3_tag(self.engine_id, &self.state.context, self.model.omni_model()));
            self.state.last_future = future_pyramid.clone();
            self.state.step += 1;
            self.state.philox_counter += 1;

            Ok(OmniRolloutStep {
                frame,
                raw_latent,
                reward_tensor,
                done_logits,
                future_pyramid,
                step: self.state.step,
            })
        })
    }

    /// Roll out a sequence of actions autoregressively, returning one [`OmniRolloutStep`] per action.
    pub fn rollout(&mut self, actions: &[Action]) -> Result<Vec<OmniRolloutStep>> {
        actions.iter().map(|a| self.step(a)).collect()
    }

    pub(crate) fn prepare_action_tensor(&self, action: &Action, use_history: bool) -> Result<Tensor> {
        match (&self.model.config().action, action) {
            (WorldActionConfig::Discrete { num_actions }, Action::Discrete(idx)) => {
                let i = *idx as usize;
                ensure_omni!(i < *num_actions, "discrete action {i} out of range 0..{num_actions}");
                Ok(self.discrete_actions[i].clone())
            }
            (WorldActionConfig::Continuous { dim }, Action::Continuous(vals)) => {
                ensure_omni!(
                    vals.len() == *dim,
                    "continuous action length {} != expected dim {dim}",
                    vals.len()
                );
                ensure_omni!(
                    vals.iter().all(|v| v.is_finite()),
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
                cast_dtype_device(t, self.dtype, self.device)
            }
            (cfg, act) => {
                Err(OmniError::Invalid(format!("action {act:?} does not match model action config {cfg:?}")))
            }
        }
    }

    /// Single-step null action tensor (pre-cached on device for discrete actions; zero tensor with
    /// `cond_flag = 0.0` for continuous actions).
    pub(crate) fn null_action_step_tensor(&self, use_history: bool) -> Result<Tensor> {
        match &self.model.config().action {
            WorldActionConfig::Discrete { num_actions } => Ok(self.discrete_actions[*num_actions].clone()),
            WorldActionConfig::Continuous { dim } => {
                if use_history {
                    Ok(Tensor::zeros_with([1, 1, *dim + 1], self.dtype, self.device)?)
                } else {
                    Ok(Tensor::zeros_with([1, *dim + 1], self.dtype, self.device)?)
                }
            }
        }
    }
}
