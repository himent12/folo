//! Unified Vision + World model modules: [`FoloOmniModel`], [`LatentOmniModel`], and their
//! perception, neck, detection head, bridge, and dynamics sub-modules.

pub mod action_prior;
pub mod bridge;
pub mod bridge_mod;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod cpu_adagn;
pub mod detect_head;
pub mod diff_attn_block;
pub mod dynamics;
pub mod encoder;
pub(crate) mod fast_infer;
pub mod fused_gpu;
mod latent;
pub mod memory_gate;
pub mod neck;
pub mod ops;
#[cfg(not(target_arch = "wasm32"))]
mod upsample;

use folo_api::OmniModelSummary;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::Image;
use folo_gpu::ForwardPlans;
use folo_nn::Module;
use folo_vision::model::HeadMode;
use folo_vision::model::v2::HeadOutputV2;
use folo_vision::nms::{Detection, NmsConfig};
use folo_world::{VelocityOutput, WorldModel, WorldModelConfig, image_to_neg_one_tensor};

use crate::config::OmniModelConfig;
use crate::engine::tiled::{OmniTileConfig, OmniTiledOutput};
use crate::error::{OmniError, Result, ensure_omni, omni_to_world_err};

pub use action_prior::{ActionForecastSampling, ActionPriorHead, ActionPriorOutput};
pub(crate) use bridge::PreparedObjectPrior;
pub use bridge::{
    EquilibriumBridgeOutput, FuturePyramid, FuturePyramidAdapter, ObjectPriorInjector, OmniPerceptionContext,
    bridge_damping_omega, damped_relax_neck,
};
pub use bridge_mod::{BridgeStepModulator, bridge_step_mod_dim};
pub use detect_head::{OmniBoxBranch, OmniClsBranch, OmniDetectHead, OmniHeadLevel, OmniO2oLevel};
pub use diff_attn_block::DiffBottleneckAttnBlock;
use dynamics::{DynamicsInput, EncoderMidOutput, ObjGrounding, TrunkPath};
pub use dynamics::{OmniDynamicsCore, OmniRewardDoneHead};
pub use encoder::{OmniPerceptionEncoder, OmniSppf, PerceptionPyramid};
pub use fused_gpu::{fused_omni_ops_enabled, set_fused_omni_ops_enabled};
pub use latent::LatentOmniModel;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use latent::validate_latent_omni_vae_compat;
pub use memory_gate::MemoryWriteGate;
pub use neck::{OmniNeck, OmniNeckFeatures, PredictiveFusionGate, PredictiveFusionLevel};
pub use ops::{ConvGnSilu, GnResBlock};

/// Internal execution options for [`FoloOmniModel::predict_velocity_omni_opts`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct OmniVelocityOpts {
    /// Emit [`FuturePyramid`] via [`FuturePyramidAdapter`].
    pub emit_future: bool,
    /// Evaluate [`OmniRewardDoneHead`] (skip on calls that discard reward/done).
    pub compute_reward_done: bool,
}

/// Output of one unified FOLO-Omni velocity evaluation ([`FoloOmniModel::predict_velocity_omni`]).
#[derive(Debug, Clone)]
pub struct OmniVelocityOutput {
    /// Predicted rectified-flow velocity `[B, C_z, H_op, W_op]`.
    pub velocity: Tensor,
    /// Optional predicted scalar reward in symlog space `[B, 1]`.
    pub reward: Option<Tensor>,
    /// Optional 2-class termination logits `[B, 2]` (`[running, done]`).
    pub done_logits: Option<Tensor>,
    /// Optional updated recurrent spatial memory state `[B, C_mem, H_op/8, W_op/8]`.
    pub memory_out: Option<Tensor>,
    /// Optional World → Vision future feature pyramid (`emit_future = true`).
    pub future_pyramid: Option<FuturePyramid>,
}

/// Unified Vision + World Model (`FoloOmniModel`).
///
/// Combines a pure GroupNorm + SiLU perception pyramid ([`OmniPerceptionEncoder`]), lossless
/// `SPD-P2 -> P3` PAN-FPN neck ([`OmniNeck`]), zero-init [`PredictiveFusionGate`], decoupled
/// anchor-free [`OmniDetectHead`], zero-init Vision → World [`ObjectPriorInjector`], World → Vision
/// [`FuturePyramidAdapter`], and 4-level AdaGN + 2-D RoPE Rectified Flow [`OmniDynamicsCore`].
///
/// Implements both [`Module`] and [`folo_world::WorldModel`], so it works directly with
/// `folo_world::RolloutEngine`, `BatchedRolloutEngine`, `WorldPlanner`, and `WorldEvaluator`.
pub struct FoloOmniModel {
    config: OmniModelConfig,
    world_config: WorldModelConfig,
    /// Multi-scale GroupNorm + SiLU perception pyramid encoder.
    pub encoder: OmniPerceptionEncoder,
    /// Lossless SPD-P2→P3 PAN-FPN neck.
    pub neck: OmniNeck,
    /// Optional zero-init World → Vision gated residual fusion.
    pub predictive_gate: Option<PredictiveFusionGate>,
    /// Optional zero-init learned per-step FiLM modulator across equilibrium bridge loops (`bridge_step_mod`).
    pub bridge_step_mod: Option<BridgeStepModulator>,
    /// Decoupled anchor-free detection head emitting [`HeadOutputV2`].
    pub detect_head: OmniDetectHead,
    /// Optional zero-init Vision → World object/motion/scene prior injector.
    pub object_prior: Option<ObjectPriorInjector>,
    /// World → Vision future feature pyramid adapter.
    pub future_adapter: FuturePyramidAdapter,
    /// 4-level AdaGN + 2-D RoPE Rectified Flow dynamics UNet + optional reward/done head.
    pub dynamics: OmniDynamicsCore,
    /// Optional causal action-prior head predicting the next action from perception + past history.
    pub action_prior: Option<ActionPriorHead>,
    /// Cached GPU [`ForwardPlans`] for single-frame eval detection (`detect_image`) & `n3` seeding.
    pub(crate) vision_plans: ForwardPlans,
    /// Cached GPU [`ForwardPlans`] for anticipatory [`FuturePyramid`] detection decoding.
    pub(crate) future_head_plans: ForwardPlans,
}

pub(crate) fn each_module_tensor(m: &dyn Module, f: &mut dyn FnMut(&Tensor)) {
    m.visit_tensors(&mut |_, t, _| f(t));
    m.visit_children(&mut |_, child| each_module_tensor(child, f));
}

#[derive(Default)]
struct ObjectPriorEval {
    spatial: Option<Tensor>,
    cond: Option<Tensor>,
    grounding: Option<(Tensor, Tensor)>,
}

impl FoloOmniModel {
    /// Construct and validate a new [`FoloOmniModel`] deterministically from `rng`.
    pub fn new(config: OmniModelConfig, rng: &mut Rng) -> Result<Self> {
        config.validate()?;
        let world_config = config.to_world_model_config();
        let spec = config.scale.spec();

        let encoder = OmniPerceptionEncoder::new(&config, rng)?;
        let neck = OmniNeck::new(&config, rng)?;
        let predictive_gate =
            config.predictive_fusion.then(|| PredictiveFusionGate::new(spec.neck, rng)).transpose()?;
        let bridge_step_mod =
            config.bridge_step_mod.then(|| BridgeStepModulator::new(&config, rng)).transpose()?;
        let detect_head = OmniDetectHead::new(&config, rng)?;
        let object_prior = config.object_prior.then(|| ObjectPriorInjector::new(&config, rng)).transpose()?;
        let future_adapter = FuturePyramidAdapter::new(&config, rng)?;
        let dynamics = OmniDynamicsCore::new(&config, rng)?;
        let action_prior =
            config.action_prior_head.then(|| ActionPriorHead::new(&config, rng)).transpose()?;

        Ok(Self {
            config,
            world_config,
            encoder,
            neck,
            predictive_gate,
            bridge_step_mod,
            detect_head,
            object_prior,
            future_adapter,
            dynamics,
            action_prior,
            vision_plans: ForwardPlans::new(),
            future_head_plans: ForwardPlans::new(),
        })
    }

    /// Enable or disable GPU [`ForwardPlans`] caching for single-frame eval detection (`detect_image`)
    /// and anticipatory [`FuturePyramid`] head decoding.
    pub fn set_vision_plans_enabled(&self, on: bool) {
        self.vision_plans.set_enabled(on);
        self.future_head_plans.set_enabled(on);
    }

    /// Number of single-frame GPU `detect_image` calls answered from a cached [`ForwardPlans`] replay.
    pub fn vision_plan_replays(&self) -> u64 {
        self.vision_plans.replays()
    }

    /// Number of GPU `decode_future_head_eval` / `decode_branch_detections` calls answered from a
    /// cached [`ForwardPlans`] replay.
    pub fn future_head_plan_replays(&self) -> u64 {
        self.future_head_plans.replays()
    }

    /// Unified model configuration.
    pub fn config(&self) -> &OmniModelConfig {
        &self.config
    }

    /// Cached [`WorldModelConfig`] view for `folo-world` runtime compatibility.
    pub fn world_config(&self) -> &WorldModelConfig {
        &self.world_config
    }

    /// Total learnable parameter count (buffers excluded).
    pub fn param_count(&self) -> u64 {
        self.num_parameters() as u64
    }

    /// Wire summary (`folo_api::OmniModelSummary`) describing capabilities and parameter count.
    pub fn summary(&self) -> OmniModelSummary {
        self.config.to_api_summary(self.param_count())
    }

    /// Device on which the model's parameters reside (`Device::Cpu` if parameterless).
    pub fn device(&self) -> Device {
        self.named_tensors().first().map_or(Device::Cpu, |nt| nt.tensor.device())
    }

    /// Floating dtype of the model's parameters (`F32` or `F16`).
    pub fn weight_dtype(&self) -> DType {
        Module::dtype(self)
    }

    /// Enable or disable activation checkpointing for subsequent training forwards.
    pub fn set_grad_checkpoint(&mut self, on: bool) {
        self.config.grad_checkpoint = on;
        self.world_config.grad_checkpoint = on;
        self.encoder.set_grad_checkpoint(on);
        self.dynamics.set_grad_checkpoint(on);
    }

    /// Select evaluation detection head mode (`O2m` or `O2o`).
    pub fn set_head_mode(&mut self, mode: HeadMode) -> Result<()> {
        self.detect_head.set_head_mode(mode)
    }

    fn check_vision_input(&self, x: &Tensor) -> Result<[usize; 2]> {
        let in_ch = self.config.perception_in_channels();
        let (_, c, h, w) = x.dims4().map_err(|_| {
            OmniError::Invalid(format!(
                "FoloOmniModel::forward_vision: expected [B, {in_ch}, H, W], got {:?}",
                x.dims()
            ))
        })?;
        ensure_omni!(c == in_ch, "FoloOmniModel::forward_vision: expected {in_ch} channels, got {c}");
        if h < 32 || w < 32 || !h.is_multiple_of(32) || !w.is_multiple_of(32) {
            let space =
                if self.config.latent_space && !self.config.pixel_perception { " (latent)" } else { "" };
            return Err(OmniError::Invalid(format!(
                "FoloOmniModel::forward_vision{space}: spatial size {h}x{w} must be >= 32 and divisible by 32"
            )));
        }
        let ds = self.config.perception_downsample();
        let px_h = h.checked_mul(ds).ok_or_else(|| {
            OmniError::Invalid(format!(
                "FoloOmniModel::forward_vision: pixel height {h} * {ds} overflows usize"
            ))
        })?;
        let px_w = w.checked_mul(ds).ok_or_else(|| {
            OmniError::Invalid(format!(
                "FoloOmniModel::forward_vision: pixel width {w} * {ds} overflows usize"
            ))
        })?;
        Ok([px_h, px_w])
    }

    pub(crate) fn encode_neck_raw(&self, image_neg1_to_1: &Tensor) -> Result<([usize; 2], OmniNeckFeatures)> {
        let pixel_hw = self.check_vision_input(image_neg1_to_1)?;
        let x = ops::match_dtype(image_neg1_to_1, self.weight_dtype())?;
        let pyr = self.encoder.forward_neck_inputs_opt(&x, false)?;
        let neck = self.neck.forward_from_inputs(&pyr)?;
        Ok((pixel_hw, neck))
    }

    pub(crate) fn forward_vision_inner(
        &self,
        image_neg1_to_1: &Tensor,
        prior: Option<&FuturePyramid>,
        eval_mode: bool,
    ) -> Result<(HeadOutputV2, OmniNeckFeatures, [Tensor; 3])> {
        let (pixel_hw, neck) = self.encode_neck_raw(image_neg1_to_1)?;
        let neck = match (prior, &self.predictive_gate) {
            (Some(p), Some(gate)) => gate.forward(&neck, p)?,
            _ => neck,
        };
        let (head, cls_maps) = self.detect_head.forward_with_cls_maps_mode(&neck, pixel_hw, eval_mode)?;
        Ok((head, neck, cls_maps))
    }

    /// Pure single-frame vision forward pass (`[-1, 1]` pixels or latents) with ZERO dynamics compute.
    ///
    /// Returns `(HeadOutputV2, OmniNeckFeatures, [cls_logits_p3, cls_logits_p4, cls_logits_p5])`.
    pub fn forward_vision(
        &self,
        image_neg1_to_1: &Tensor,
    ) -> Result<(HeadOutputV2, OmniNeckFeatures, [Tensor; 3])> {
        self.forward_vision_inner(image_neg1_to_1, None, false)
    }

    /// Single-frame vision forward pass returning both `O2m` (`box_raw`, `cls_raw`, `iou_raw`) and
    /// optional `O2o` (`head.o2o`) tensors in one forward pass without mutating model mode.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn forward_vision_both_heads(&self, image_neg1_to_1: &Tensor) -> Result<HeadOutputV2> {
        let (pixel_hw, neck) = self.encode_neck_raw(image_neg1_to_1)?;
        self.detect_head.forward_both_heads(&neck, pixel_hw)
    }

    /// Internal temporal vision forward pass returning `(HeadOutputV2, raw_pre_gate_neck)` so
    /// [`crate::OmniObjective`] can reuse detached uncorrupted rows of `raw_pre_gate_neck` as
    /// clean JEPA `target_neck` features without re-running `encoder + neck`.
    pub(crate) fn forward_vision_with_prior_raw_neck(
        &self,
        image_neg1_to_1: &Tensor,
        prior: &FuturePyramid,
    ) -> Result<(HeadOutputV2, OmniNeckFeatures)> {
        let (pixel_hw, neck_raw) = self.encode_neck_raw(image_neg1_to_1)?;
        let neck_fused = match &self.predictive_gate {
            Some(gate) => gate.forward(&neck_raw, prior)?,
            None => neck_raw.clone(),
        };
        let (head, _) = self.detect_head.forward_with_cls_maps_mode(&neck_fused, pixel_hw, false)?;
        Ok((head, neck_raw))
    }

    /// Temporal vision forward pass blending current neck features with a world-predicted
    /// [`FuturePyramid`] via [`PredictiveFusionGate`] (when enabled).
    ///
    /// Returns `(HeadOutputV2, fused_neck, [cls_logits_p3, cls_logits_p4, cls_logits_p5])`.
    pub fn forward_vision_with_prior(
        &self,
        image_neg1_to_1: &Tensor,
        prior: &FuturePyramid,
    ) -> Result<(HeadOutputV2, OmniNeckFeatures, [Tensor; 3])> {
        self.forward_vision_inner(image_neg1_to_1, Some(prior), false)
    }

    fn check_pixel_image_hw(&self, image: &Image) -> Result<[usize; 2]> {
        let (h, w) = (image.height as usize, image.width as usize);
        ensure_omni!(
            h >= 32 && w >= 32 && h.is_multiple_of(32) && w.is_multiple_of(32),
            "FoloOmniModel::forward_vision: spatial size {h}x{w} must be >= 32 and divisible by 32"
        );
        Ok([h, w])
    }

    pub(super) fn detect_image_inner(
        &self,
        image: &Image,
        prior: Option<&FuturePyramid>,
        nms: &NmsConfig,
        iou_alpha: f32,
    ) -> Result<Vec<Detection>> {
        ensure_omni!(
            !self.config.latent_space || self.config.pixel_perception,
            "FoloOmniModel::detect_image: latent-space models must run via LatentOmniModel::detect_image"
        );
        #[cfg(target_arch = "wasm32")]
        if !self.device().is_cpu() {
            return Err(OmniError::Invalid(
                "FoloOmniModel::detect_image: synchronous GPU readback is unsupported on wasm32 WebGPU; call forward_vision (or forward_vision_with_prior) and download asynchronously"
                    .into(),
            ));
        }
        let _g = no_grad();
        let dev = self.device();
        if prior.is_none() && !dev.is_cpu() {
            let pixel_hw = self.check_pixel_image_hw(image)?;
            if let Some(u8_img) = fast_infer::upload_rgb8_image_gpu(image, dev)? {
                if let Some(dets) = self.detect_image_gpu_planned(&u8_img, pixel_hw, nms, iou_alpha)? {
                    return Ok(dets);
                }
                let head = self.forward_vision_eval_u8_planned(&u8_img, pixel_hw)?;
                let mut batch = head.detections(nms, iou_alpha)?;
                return Ok(batch.pop().unwrap_or_default());
            }
        }
        let x = image_to_neg_one_tensor(image, dev, self.weight_dtype())?;
        let head = self.forward_vision_inner(&x, prior, true)?.0;
        let mut batch = head.detections(nms, iou_alpha)?;
        Ok(batch.pop().unwrap_or_default())
    }

    /// Detect objects on an RGB [`Image`] (pixel-space models only; converts RGB `u8` -> `[-1, 1]`
    /// tensor, executes the inference detection head path honoring `o2o_head` even before `.eval()`,
    /// and decodes + NMS/O2O post-processes).
    ///
    /// On `wasm32-unknown-unknown`, only CPU-resident models support synchronous readback; GPU
    /// (WebGPU) models return [`OmniError::Invalid`] and should run [`Self::forward_vision`] with
    /// async readback instead.
    pub fn detect_image(&self, image: &Image, nms: &NmsConfig, iou_alpha: f32) -> Result<Vec<Detection>> {
        self.detect_image_inner(image, None, nms, iou_alpha)
    }

    /// Detect objects on an arbitrarily sized RGB [`Image`] by aspect-ratio-preserving letterboxing
    /// to `self.config().image_size`, running [`Self::detect_image`], and unmapping boxes back to
    /// original source pixel coordinates via [`folo_data::Letterbox::unmap_xyxy`].
    pub fn detect_image_letterboxed(
        &self,
        image: &Image,
        nms: &NmsConfig,
        iou_alpha: f32,
    ) -> Result<Vec<Detection>> {
        let (prepared, lb) = crate::engine::preprocess::prepare_frame_for_policy(
            image,
            self.config.image_size,
            crate::engine::OmniResizePolicy::Letterbox,
            "FoloOmniModel::detect_image_letterboxed",
        )?;
        let mut dets = self.detect_image(&prepared, nms, iou_alpha)?;
        crate::engine::preprocess::unmap_detections(&mut dets, lb.as_ref());
        Ok(dets)
    }

    /// Detect objects on an RGB [`Image`] while fusing a world-predicted [`FuturePyramid`] via
    /// [`PredictiveFusionGate`] (when enabled), always using inference head semantics (`o2o_head`
    /// honored even before `.eval()`).
    ///
    /// On `wasm32-unknown-unknown`, GPU (WebGPU) models return [`OmniError::Invalid`] because
    /// synchronous readback is unsupported; use [`Self::forward_vision_with_prior`] with async
    /// readback instead.
    pub fn detect_image_with_prior(
        &self,
        image: &Image,
        prior: &FuturePyramid,
        nms: &NmsConfig,
        iou_alpha: f32,
    ) -> Result<Vec<Detection>> {
        self.detect_image_inner(image, Some(prior), nms, iou_alpha)
    }

    /// Detect objects on an arbitrary-resolution RGB [`Image`] using SAHI-style tiled inference
    /// ([`crate::detect_image_tiled`]), preserving small objects in high-resolution frames.
    ///
    /// Pixel-space models only; latent-space models must run via [`LatentOmniModel::detect_image_tiled`].
    pub fn detect_image_tiled(
        &self,
        image: &Image,
        nms: &NmsConfig,
        iou_alpha: f32,
        tile_cfg: &OmniTileConfig,
    ) -> Result<OmniTiledOutput> {
        crate::engine::tiled::detect_image_tiled(self, image, nms, iou_alpha, tile_cfg)
    }

    /// Extract [`OmniPerceptionContext`] ONCE per environment step from stacked `context`
    /// (`[B, C_z * L, H_op, W_op]`).
    ///
    /// When `context_len >= 2`, encodes `[c_prev, c_last]` together in a single batched pass so
    /// `delta_n3 = n3_last - n3_prev` runs with zero extra GPU dispatch overhead.
    pub fn extract_perception_context(&self, context: &Tensor) -> Result<OmniPerceptionContext> {
        self.extract_perception_context_with_prev_n3(context, None)
    }

    /// Extract [`OmniPerceptionContext`] from `context`, reusing a cached `prev_n3` (`[B, neck_c3, H/8, W/8]`)
    /// from the immediately preceding frame when provided so `encoder + neck` runs on `B` frames
    /// (`c_last` only) instead of `2 * B` frames (`[c_prev, c_last]`).
    ///
    /// Because `FoloOmniModel` uses pure GroupNorm + SiLU (zero BatchNorm), reusing `prev_n3` is
    /// mathematically identical to encoding `[c_prev, c_last]` together while halving perception
    /// compute during autoregressive rollouts and GPU MPC planning.
    pub fn extract_perception_context_with_prev_n3(
        &self,
        context: &Tensor,
        prev_n3: Option<&Tensor>,
    ) -> Result<OmniPerceptionContext> {
        Ok(self.extract_perception_context_inner(context, prev_n3, false)?.0)
    }

    /// Extract [`OmniPerceptionContext`] and optional stride-4 `n2` (`Some` iff `p2_head = true`)
    /// from perception-space `context` (supports RGB frames when `pixel_perception = true`).
    pub fn extract_perception_context_with_n2(
        &self,
        context: &Tensor,
    ) -> Result<(OmniPerceptionContext, Option<Tensor>)> {
        self.extract_perception_context_inner(context, None, true)
    }

    fn extract_perception_context_inner(
        &self,
        context: &Tensor,
        prev_n3: Option<&Tensor>,
        include_p2: bool,
    ) -> Result<(OmniPerceptionContext, Option<Tensor>)> {
        let c_in = self.config.perception_in_channels();
        let l = self.config.context_len;
        let expected_cc = c_in * l;
        let (b, cc, h, w) = context.dims4().map_err(|_| {
            OmniError::Invalid(format!(
                "FoloOmniModel::extract_perception_context: expected [B, {expected_cc}, H, W], got {:?}",
                context.dims()
            ))
        })?;
        ensure_omni!(
            cc == expected_cc,
            "FoloOmniModel::extract_perception_context: context has {cc} channels, expected {expected_cc}"
        );
        ensure_omni!(
            h >= 32 && w >= 32 && h.is_multiple_of(32) && w.is_multiple_of(32),
            "FoloOmniModel::extract_perception_context: spatial size {h}x{w} must be >= 32 and divisible by 32"
        );

        let ctx_cast = ops::match_dtype(context, self.weight_dtype())?;
        let c_last = if l >= 2 { ctx_cast.narrow(1, c_in * (l - 1), c_in)? } else { ctx_cast.clone() };
        let eff_prev_n3 = if l >= 2 { prev_n3 } else { None };
        let c_prev = if l >= 2 && eff_prev_n3.is_none() {
            Some(ctx_cast.narrow(1, c_in * (l - 2), c_in)?)
        } else {
            None
        };
        let _ = b;
        self.extract_perception_context_from_frames_opt(&c_last, c_prev.as_ref(), eff_prev_n3, include_p2)
    }

    /// Extract [`OmniPerceptionContext`] directly from perception-space `c_last` (`[B, C_in, H, W]`)
    /// and optional `c_prev` or cached `prev_n3`.
    pub(crate) fn extract_perception_context_from_frames(
        &self,
        c_last: &Tensor,
        c_prev: Option<&Tensor>,
        prev_n3: Option<&Tensor>,
    ) -> Result<OmniPerceptionContext> {
        Ok(self.extract_perception_context_from_frames_opt(c_last, c_prev, prev_n3, false)?.0)
    }

    fn extract_perception_context_from_frames_opt(
        &self,
        c_last: &Tensor,
        c_prev: Option<&Tensor>,
        prev_n3: Option<&Tensor>,
        include_p2: bool,
    ) -> Result<(OmniPerceptionContext, Option<Tensor>)> {
        let (b, _, _, _) = c_last.dims4()?;
        let last_cast = ops::match_dtype(c_last, self.weight_dtype())?;
        let (neck_last, delta_n3, scene_vec) = if let Some(n3_prev) = prev_n3 {
            let pyr_last = self.encoder.forward_neck_inputs(&last_cast)?;
            let neck_last = self.neck.forward_from_inputs_opt(&pyr_last, include_p2)?;
            let scene_vec = pyr_last.scene_vec;
            drop((pyr_last.s2, pyr_last.p3, pyr_last.p4, pyr_last.p5));
            let n3_prev_c = ops::match_dtype(n3_prev, neck_last.n3.dtype())?;
            ensure_omni!(
                n3_prev_c.dims() == neck_last.n3.dims(),
                "FoloOmniModel::extract_perception_context_with_prev_n3: prev_n3 shape {:?} != n3 shape {:?}",
                n3_prev_c.dims(),
                neck_last.n3.dims()
            );
            let delta_n3 = neck_last.n3.sub(&n3_prev_c)?;
            (neck_last, delta_n3, scene_vec)
        } else if let Some(prev_f) = c_prev {
            let prev_cast = ops::match_dtype(prev_f, self.weight_dtype())?;
            let pair = Tensor::cat(&[prev_cast, last_cast], 0)?;
            let pyr_pair = self.encoder.forward_neck_inputs(&pair)?;
            let (neck_last, n3_prev) =
                self.neck.forward_pair_inputs_last_with_prev_n3_opt(&pyr_pair, b, include_p2)?;
            let scene_vec = pyr_pair.scene_vec.narrow(0, b, b)?;
            drop(pyr_pair);
            let delta_n3 = neck_last.n3.sub(&n3_prev)?;
            (neck_last, delta_n3, scene_vec)
        } else {
            let pyr = self.encoder.forward_neck_inputs(&last_cast)?;
            let neck = self.neck.forward_from_inputs_opt(&pyr, include_p2)?;
            let scene_vec = pyr.scene_vec;
            drop((pyr.s2, pyr.p3, pyr.p4, pyr.p5));
            let delta_n3 = Tensor::zeros_with(neck.n3.dims(), neck.n3.dtype(), neck.n3.device())?;
            (neck, delta_n3, scene_vec)
        };

        let [cls3, cls4, cls5] = self.detect_head.forward_cls_maps_only(&neck_last)?;
        let s3 = cls3.sigmoid()?;
        let s4 = cls4.sigmoid()?;
        let s5 = cls5.sigmoid()?;

        Ok((
            OmniPerceptionContext {
                n3: neck_last.n3,
                n4: neck_last.n4,
                n5: neck_last.n5,
                s3,
                s4,
                s5,
                delta_n3,
                scene_vec,
            },
            neck_last.n2,
        ))
    }

    /// Compute the P3 neck feature map `n3` (`[B, neck_c3, H/8, W/8]`) for a single frame/latent
    /// tensor `[B, C_z, H_op, W_op]` to seed `prev_n3` caches on engine reset without occupying
    /// a hot-path `vision_plans` slot.
    pub(crate) fn encode_frame_n3(&self, frame: &Tensor) -> Result<Tensor> {
        let x = ops::match_dtype(frame, self.weight_dtype())?;
        let pyr = self.encoder.forward_neck_inputs_opt(&x, false)?;
        self.neck.forward_n3_only(&pyr)
    }

    /// Unified velocity-field evaluation with optional cached [`OmniPerceptionContext`] (skipping
    /// redundant encoder/neck passes across ODE substeps) and optional [`FuturePyramid`] emission.
    #[allow(clippy::too_many_arguments)]
    pub fn predict_velocity_omni(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
        memory: Option<&Tensor>,
        cached_ctx: Option<&OmniPerceptionContext>,
        emit_future: bool,
    ) -> Result<OmniVelocityOutput> {
        let opts = OmniVelocityOpts { emit_future, compute_reward_done: true };
        self.predict_velocity_omni_opts(x_t, context, t, tau, action, memory, cached_ctx, opts)
    }

    fn eval_object_prior(
        &self,
        input: DynamicsInput<'_>,
        cached_ctx: Option<&OmniPerceptionContext>,
        want_grounding: bool,
    ) -> Result<ObjectPriorEval> {
        let DynamicsInput { context, tau, action, memory, .. } = input;
        let Some(injector) = &self.object_prior else {
            return Ok(ObjectPriorEval::default());
        };
        let owned;
        let base_ctx = match cached_ctx {
            Some(c) => c,
            None => {
                ensure_omni!(
                    !self.config.pixel_perception,
                    "FoloOmniModel::eval_object_prior: pixel_perception=true requires precomputed cached_ctx from full-resolution RGB frames (or calling through LatentOmniModel)"
                );
                owned = self.extract_perception_context(context)?;
                &owned
            }
        };
        let refined = bridge::refine_ctx_for_dynamics(self, base_ctx, context, tau, action, memory)?;
        let ctx = refined.as_ref().unwrap_or(base_ctx);
        let (sp, cd) = injector.forward(ctx)?;
        let grounding = want_grounding.then(|| (ctx.s3.clone(), ctx.delta_n3.clone()));
        Ok(ObjectPriorEval { spatial: Some(sp), cond: Some(cd), grounding })
    }

    /// Internal velocity-field evaluation with fine-grained [`OmniVelocityOpts`] (allowing callers
    /// that discard reward/done outputs to skip [`OmniRewardDoneHead`]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn predict_velocity_omni_opts(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
        memory: Option<&Tensor>,
        cached_ctx: Option<&OmniPerceptionContext>,
        opts: OmniVelocityOpts,
    ) -> Result<OmniVelocityOutput> {
        let input = DynamicsInput { x_t, context, t, tau, action, memory };
        let ObjectPriorEval { spatial: prior_spatial, cond: prior_cond, grounding } =
            self.eval_object_prior(input, cached_ctx, opts.compute_reward_done)?;
        self.velocity_with_prior(
            input,
            prior_spatial.as_ref(),
            prior_cond.as_ref(),
            grounding.as_ref().map(|(s, d)| ObjGrounding::Raw(s, d)),
            opts,
        )
    }

    fn velocity_with_prior(
        &self,
        input: DynamicsInput<'_>,
        spatial: Option<&Tensor>,
        cond: Option<&Tensor>,
        grounding: Option<ObjGrounding<'_>>,
        opts: OmniVelocityOpts,
    ) -> Result<OmniVelocityOutput> {
        let dyn_out =
            self.dynamics.forward_velocity(input, spatial, cond, grounding, opts.compute_reward_done)?;
        let future_pyramid = opts
            .emit_future
            .then(|| self.future_adapter.forward(&dyn_out.d3, &dyn_out.cond_eff))
            .transpose()?;
        Ok(OmniVelocityOutput {
            velocity: dyn_out.velocity,
            reward: dyn_out.reward,
            done_logits: dyn_out.done_logits,
            memory_out: dyn_out.memory_out,
            future_pyramid,
        })
    }

    /// Run `dynamics.forward_encoder_mid` ONCE for the full batch `B`, emit [`FuturePyramid`] for
    /// all `B` rows, and run the UNet upsampling decoder (`up_levels` + `out_norm/film/conv`,
    /// skipping [`OmniRewardDoneHead`]) ONLY on the `subset_idx` rows (`K <= B`).
    ///
    /// Designed for `no_grad` temporal causal prior + high-`t` calibration: avoids decoding the
    /// UNet upsampling path on low-`t` rows while producing mathematically identical outputs.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn predict_future_pyramid_and_subset_velocity(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
        memory: Option<&Tensor>,
        cached_ctx: Option<&OmniPerceptionContext>,
        subset_idx: &[u32],
    ) -> Result<(FuturePyramid, Tensor)> {
        let b = x_t.dims4()?.0;
        let k = subset_idx.len();
        ensure_omni!(
            k > 0 && k <= b,
            "predict_future_pyramid_and_subset_velocity: invalid subset len {k} for batch {b}"
        );

        let input = DynamicsInput { x_t, context, t, tau, action, memory };
        let ObjectPriorEval { spatial: prior_spatial, cond: prior_cond, .. } =
            self.eval_object_prior(input, cached_ctx, false)?;
        let enc = self.dynamics.forward_encoder_mid(
            input,
            prior_spatial.as_ref(),
            prior_cond.as_ref(),
            TrunkPath::Decoder,
        )?;
        let fp = self.future_adapter.forward(&enc.d3, &enc.cond_eff)?;

        // `vel_sub` is only consumed as a detached causal high-`t` reference; run the UNet decoder
        // under `no_grad()` so `temporal_prior_grad = true` never retains unused decoder activations.
        let vel_sub = {
            let _ng = no_grad();
            let d3_det = enc.d3.detach();
            let cond_det = enc.cond_eff.detach();
            let skips_det: Vec<Tensor> = enc.skips.into_iter().map(|sk| sk.detach()).collect();
            let c_z = self.config.latent_channels;
            let c_last_full = context.narrow(1, c_z * (self.config.context_len - 1), c_z)?;
            if k == b && subset_idx.iter().enumerate().all(|(i, &v)| v as usize == i) {
                self.dynamics
                    .decode_velocity(
                        &d3_det,
                        &cond_det,
                        skips_det,
                        None,
                        x_t,
                        &c_last_full,
                        t,
                        tau,
                        None,
                        false,
                    )?
                    .0
            } else {
                let dev = x_t.device();
                let idx_cpu = Tensor::from_slice(subset_idx, [k])?;
                let idx_dev = if dev.is_cpu() { idx_cpu } else { idx_cpu.to_device(dev)? };
                let skips_sub = skips_det
                    .into_iter()
                    .map(|sk| sk.index_select(0, &idx_dev))
                    .collect::<folo_core::Result<Vec<_>>>()?;
                self.dynamics
                    .decode_velocity(
                        &d3_det.index_select(0, &idx_dev)?,
                        &cond_det.index_select(0, &idx_dev)?,
                        skips_sub,
                        None,
                        &x_t.index_select(0, &idx_dev)?,
                        &c_last_full.index_select(0, &idx_dev)?,
                        &t.index_select(0, &idx_dev)?,
                        &tau.index_select(0, &idx_dev)?,
                        None,
                        false,
                    )?
                    .0
            }
        };
        Ok((fp, vel_sub))
    }

    /// Decoder-skipping [`FuturePyramid`] evaluation running only the dynamics encoder + bottleneck
    /// (`d3, cond_eff`) and [`FuturePyramidAdapter`], avoiding the UNet upsampling decoder, output
    /// conv, and reward/done head while producing a bit-identical [`FuturePyramid`] to
    /// [`Self::predict_velocity_omni`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn predict_future_pyramid_only(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
        memory: Option<&Tensor>,
        cached_ctx: Option<&OmniPerceptionContext>,
    ) -> Result<FuturePyramid> {
        let input = DynamicsInput { x_t, context, t, tau, action, memory };
        let ObjectPriorEval { spatial: prior_spatial, cond: prior_cond, .. } =
            self.eval_object_prior(input, cached_ctx, false)?;
        let EncoderMidOutput { d3, cond_eff, .. } = self.dynamics.forward_encoder_mid(
            input,
            prior_spatial.as_ref(),
            prior_cond.as_ref(),
            TrunkPath::Bottleneck,
        )?;
        self.future_adapter.forward(&d3, &cond_eff)
    }

    /// Predict the causal next-action distribution from shared perception features `ctx`,
    /// optional spatial `memory`, and optional *past-only* action history (`0..L-1`).
    pub fn predict_action_prior(
        &self,
        ctx: &OmniPerceptionContext,
        memory: Option<&Tensor>,
        past_actions: Option<&Tensor>,
    ) -> Result<ActionPriorOutput> {
        let head = self.action_prior.as_ref().ok_or_else(|| {
            OmniError::Invalid(
                "FoloOmniModel::predict_action_prior: action_prior_head is disabled in OmniModelConfig"
                    .into(),
            )
        })?;
        head.forward(ctx, memory, past_actions)
    }

    /// Decode a world-predicted [`FuturePyramid`] into anticipatory [`HeadOutputV2`] detections
    /// at pixel resolution `input_hw = [height_px, width_px]`.
    pub fn decode_future_head(&self, future: &FuturePyramid, input_hw: [usize; 2]) -> Result<HeadOutputV2> {
        self.detect_head.forward(&future.as_neck_features(), input_hw)
    }

    /// Decode a world-predicted [`FuturePyramid`] into anticipatory [`HeadOutputV2`] detections
    /// at pixel resolution `input_hw = [height_px, width_px]` using strict evaluation head semantics
    /// (`HeadMode::O2o` + `PeakSuppress` when `o2o_head == true`, even before `.eval()`).
    pub fn decode_future_head_eval(
        &self,
        future: &FuturePyramid,
        input_hw: [usize; 2],
    ) -> Result<HeadOutputV2> {
        Ok(self.detect_head.forward_with_cls_maps_mode(&future.as_neck_features(), input_hw, true)?.0)
    }

    /// Allocate an independent [`FoloOmniModel`] with identical config, device, dtype, head mode,
    /// and copied tensor values (useful for EMA shadows or isolated evaluation copies).
    pub fn clone_weights(&self) -> Result<Self> {
        let mut copy = Self::new(self.config.clone(), &mut Rng::seed(0))?;
        copy.detect_head.set_head_mode(self.detect_head.head_mode())?;
        copy.detect_head.o2o_detach = self.detect_head.o2o_detach;
        let dt = self.weight_dtype();
        let dev = self.device();
        if dt != DType::F32 {
            copy.to_dtype(dt)?;
        }
        if !dev.is_cpu() {
            copy.to_device(dev)?;
        }
        {
            let _g = no_grad();
            for (dst, src) in copy.named_tensors().iter().zip(self.named_tensors()) {
                debug_assert_eq!(dst.name, src.name);
                dst.tensor.copy_from(&src.tensor)?;
            }
        }
        if !self.is_training() {
            copy.eval();
        }
        Ok(copy)
    }
}

impl Module for FoloOmniModel {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("encoder", &self.encoder);
        f("neck", &self.neck);
        if let Some(gate) = &self.predictive_gate {
            f("predictive_gate", gate);
        }
        if let Some(sm) = &self.bridge_step_mod {
            f("bridge_step_mod", sm);
        }
        f("detect_head", &self.detect_head);
        if let Some(prior) = &self.object_prior {
            f("object_prior", prior);
        }
        f("future_adapter", &self.future_adapter);
        f("dynamics", &self.dynamics);
        if let Some(ap) = &self.action_prior {
            f("action_prior", ap);
        }
    }
}

/// Generic [`WorldModel`] adapter enabling drop-in interop with `folo_world::RolloutEngine`,
/// `BatchedRolloutEngine`, `WorldPlanner`, and `WorldEvaluator`.
///
/// Note on perception context caching: [`WorldModel::predict_velocity_with_memory`] computes
/// [`FoloOmniModel::extract_perception_context`] per call so generic `RolloutEngine` callers work
/// unchanged without extra state. Dedicated multi-step ODE callers (such as `OmniRolloutEngine`)
/// should call [`FoloOmniModel::extract_perception_context`] ONCE per environment step outside the
/// ODE substep loop and pass `cached_ctx: Some(&ctx)` to [`FoloOmniModel::predict_velocity_omni`].
impl WorldModel for FoloOmniModel {
    fn config(&self) -> &WorldModelConfig {
        &self.world_config
    }

    fn supports_action_history(&self) -> bool {
        true
    }

    fn memory_shape(&self, batch: usize, latent_hw: [usize; 2]) -> Option<[usize; 4]> {
        if self.config.memory_channels == 0 {
            None
        } else {
            Some([batch, self.config.memory_channels, latent_hw[0] / 8, latent_hw[1] / 8])
        }
    }

    fn predict_velocity(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
    ) -> folo_world::Result<VelocityOutput> {
        self.predict_velocity_with_memory(x_t, context, t, tau, action, None)
    }

    fn predict_velocity_with_memory(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
        memory: Option<&Tensor>,
    ) -> folo_world::Result<VelocityOutput> {
        let out = self
            .predict_velocity_omni(x_t, context, t, tau, action, memory, None, false)
            .map_err(omni_to_world_err)?;
        Ok(VelocityOutput {
            velocity: out.velocity,
            reward: out.reward,
            done_logits: out.done_logits,
            memory_out: out.memory_out,
        })
    }
}

#[cfg(test)]
mod tests {
    use folo_core::rng::Rng;
    use folo_core::{Tensor, no_grad};
    use folo_nn::Module;

    use super::FoloOmniModel;
    use crate::test_util::tiny_disc_cfg;

    #[test]
    fn predict_future_pyramid_only_matches_full_velocity_pass_bit_identically() {
        for (object_prior, memory_channels) in [(true, 8usize), (false, 0usize)] {
            let mut rng = Rng::seed(101 + memory_channels as u64);
            let cfg = tiny_disc_cfg(3).with_object_prior(object_prior).with_memory_channels(memory_channels);
            let model = FoloOmniModel::new(cfg, &mut rng).unwrap();
            {
                let _ng = no_grad();
                for (name, p) in model.named_parameters() {
                    if name.contains("spatial_proj.") || name.contains("cond_fc2.") {
                        p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.2, &mut rng)).unwrap();
                    }
                }
            }
            let x_t = Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut rng);
            let ctx = Tensor::randn([2, 6, 32, 32], 0.0, 0.5, &mut rng);
            let t = Tensor::from_slice(&[0.25f32, 0.75], [2]).unwrap();
            let tau = Tensor::zeros([2]);
            let act = Tensor::from_vec(vec![0u32, 1, 2, 3], [2, 2]).unwrap();
            let mem =
                (memory_channels > 0).then(|| Tensor::randn([2, memory_channels, 4, 4], 0.0, 0.3, &mut rng));
            let pctx = object_prior.then(|| model.extract_perception_context(&ctx).unwrap());

            let full = model
                .predict_velocity_omni(&x_t, &ctx, &t, &tau, &act, mem.as_ref(), pctx.as_ref(), true)
                .unwrap()
                .future_pyramid
                .expect("future_pyramid emitted");
            let fast = model
                .predict_future_pyramid_only(&x_t, &ctx, &t, &tau, &act, mem.as_ref(), pctx.as_ref())
                .unwrap();

            for (lvl, a, b) in
                [("f3", &full.f3, &fast.f3), ("f4", &full.f4, &fast.f4), ("f5", &full.f5, &fast.f5)]
            {
                let va: Vec<u32> = a.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
                let vb: Vec<u32> = b.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
                assert_eq!(va, vb, "object_prior={object_prior}, mem={memory_channels}, {lvl} mismatch");
            }
        }
    }
}
