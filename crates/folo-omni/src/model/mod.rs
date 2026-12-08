//! Unified Vision + World model modules: [`FoloOmniModel`], [`LatentOmniModel`], and their
//! perception, neck, detection head, bridge, and dynamics sub-modules.

pub mod bridge;
pub mod detect_head;
pub mod dynamics;
pub mod encoder;
pub mod neck;
pub mod ops;

use folo_api::OmniModelSummary;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::Image;
use folo_gpu::ForwardPlans;
use folo_nn::Module;
use folo_vision::decode::make_anchors;
use folo_vision::model::HeadMode;
use folo_vision::model::v2::HeadOutputV2;
use folo_vision::nms::{Detection, NmsConfig};
use folo_world::{
    SpatialCodec, VelocityOutput, WorldModel, WorldModelConfig, WorldVae, image_to_neg_one_tensor,
};

use crate::config::OmniModelConfig;
use crate::error::{OmniError, Result, omni_to_world_err};

pub use bridge::{FuturePyramid, FuturePyramidAdapter, ObjectPriorInjector, OmniPerceptionContext};
pub use detect_head::{OmniBoxBranch, OmniClsBranch, OmniDetectHead, OmniHeadLevel, OmniO2oLevel};
pub use dynamics::{OmniDynamicsCore, OmniRewardDoneHead};
pub use encoder::{OmniPerceptionEncoder, OmniSppf, PerceptionPyramid};
pub use neck::{OmniNeck, OmniNeckFeatures, PredictiveFusionGate, PredictiveFusionLevel};
pub use ops::{ConvGnSilu, GnResBlock};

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
    /// Decoupled anchor-free detection head emitting [`HeadOutputV2`].
    pub detect_head: OmniDetectHead,
    /// Optional zero-init Vision → World object/motion/scene prior injector.
    pub object_prior: Option<ObjectPriorInjector>,
    /// World → Vision future feature pyramid adapter.
    pub future_adapter: FuturePyramidAdapter,
    /// 4-level AdaGN + 2-D RoPE Rectified Flow dynamics UNet + optional reward/done head.
    pub dynamics: OmniDynamicsCore,
    /// Cached GPU [`ForwardPlans`] for single-frame eval detection (`detect_image`).
    vision_plans: ForwardPlans,
}

fn each_module_tensor(m: &dyn Module, f: &mut dyn FnMut(&Tensor)) {
    m.visit_tensors(&mut |_, t, _| f(t));
    m.visit_children(&mut |_, child| each_module_tensor(child, f));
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
        let detect_head = OmniDetectHead::new(&config, rng)?;
        let object_prior = config.object_prior.then(|| ObjectPriorInjector::new(&config, rng)).transpose()?;
        let future_adapter = FuturePyramidAdapter::new(&config, rng)?;
        let dynamics = OmniDynamicsCore::new(&config, rng)?;

        Ok(Self {
            config,
            world_config,
            encoder,
            neck,
            predictive_gate,
            detect_head,
            object_prior,
            future_adapter,
            dynamics,
            vision_plans: ForwardPlans::new(),
        })
    }

    /// Enable or disable GPU [`ForwardPlans`] caching for single-frame eval detection (`detect_image`).
    pub fn set_vision_plans_enabled(&self, on: bool) {
        self.vision_plans.set_enabled(on);
    }

    /// Number of single-frame GPU `detect_image` calls answered from a cached [`ForwardPlans`] replay.
    pub fn vision_plan_replays(&self) -> u64 {
        self.vision_plans.replays()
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
        let (_, c, h, w) = x.dims4().map_err(|_| {
            OmniError::Invalid(format!(
                "FoloOmniModel::forward_vision: expected [B, {}, H, W], got {:?}",
                self.config.latent_channels,
                x.dims()
            ))
        })?;
        if c != self.config.latent_channels {
            return Err(OmniError::Invalid(format!(
                "FoloOmniModel::forward_vision: expected {} channels, got {c}",
                self.config.latent_channels
            )));
        }
        if h < 32 || w < 32 || !h.is_multiple_of(32) || !w.is_multiple_of(32) {
            let space = if self.config.latent_space { " (latent)" } else { "" };
            return Err(OmniError::Invalid(format!(
                "FoloOmniModel::forward_vision{space}: spatial size {h}x{w} must be >= 32 and divisible by 32"
            )));
        }
        let ds = self.config.effective_downsample();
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

    pub(crate) fn forward_vision_inner(
        &self,
        image_neg1_to_1: &Tensor,
        prior: Option<&FuturePyramid>,
        eval_mode: bool,
    ) -> Result<(HeadOutputV2, OmniNeckFeatures, [Tensor; 3])> {
        let pixel_hw = self.check_vision_input(image_neg1_to_1)?;
        let x = ops::match_dtype(image_neg1_to_1, self.weight_dtype())?;
        let pyr = self.encoder.forward(&x)?;
        let neck = self.neck.forward(&pyr)?;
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

    fn forward_vision_eval_planned(&self, x: &Tensor, pixel_hw: [usize; 2]) -> Result<HeadOutputV2> {
        let [px_h, px_w] = pixel_hw;
        let eval_o2o = self.detect_head.head_mode() == HeadMode::O2o && self.detect_head.o2o_cls.is_some();
        let has_iou_head = self.detect_head.has_iou_head;
        let strides = self.detect_head.strides;
        let reg_max = self.detect_head.reg_max;
        let num_classes = self.detect_head.num_classes;
        let dt_tag = match x.dtype() {
            DType::F16 => 1u64,
            _ => 0u64,
        };
        let plan_key = [eval_o2o as u64, has_iou_head as u64, dt_tag, px_h as u64, px_w as u64];
        let list_ext = |f: &mut dyn FnMut(&Tensor)| {
            each_module_tensor(&self.encoder, f);
            each_module_tensor(&self.neck, f);
            each_module_tensor(&self.detect_head, f);
        };
        let mut outs = self.vision_plans.run_many::<OmniError>(&plan_key, &[x], &list_ext, |ins| {
            let pyr = self.encoder.forward(ins[0])?;
            let neck = self.neck.forward(&pyr)?;
            let (head, _) = self.detect_head.forward_with_cls_maps_mode(&neck, pixel_hw, true)?;
            let mut tensors = Vec::with_capacity(if has_iou_head { 3 } else { 2 });
            tensors.push(head.box_raw);
            tensors.push(head.cls_raw);
            if let Some(iou) = head.iou_raw {
                tensors.push(iou);
            }
            Ok(tensors)
        })?;
        let iou_raw = if has_iou_head { outs.pop() } else { None };
        let (Some(cls_raw), Some(box_raw)) = (outs.pop(), outs.pop()) else {
            return Err(OmniError::Invalid(
                "FoloOmniModel::forward_vision_eval_planned: missing outputs".into(),
            ));
        };
        Ok(HeadOutputV2 {
            box_raw,
            cls_raw,
            iou_raw,
            mode: if eval_o2o { HeadMode::O2o } else { HeadMode::O2m },
            o2o: None,
            anchors: make_anchors(px_h as u32, px_w as u32, &strides, 0.5),
            reg_max,
            num_classes,
        })
    }

    fn detect_image_inner(
        &self,
        image: &Image,
        prior: Option<&FuturePyramid>,
        nms: &NmsConfig,
        iou_alpha: f32,
    ) -> Result<Vec<Detection>> {
        if self.config.latent_space {
            return Err(OmniError::Invalid(
                "FoloOmniModel::detect_image: latent-space models must run via LatentOmniModel::detect_image"
                    .into(),
            ));
        }
        #[cfg(target_arch = "wasm32")]
        if !self.device().is_cpu() {
            return Err(OmniError::Invalid(
                "FoloOmniModel::detect_image: synchronous GPU readback is unsupported on wasm32 WebGPU; call forward_vision (or forward_vision_with_prior) and download asynchronously"
                    .into(),
            ));
        }
        let _g = no_grad();
        let x = image_to_neg_one_tensor(image, self.device(), self.weight_dtype())?;
        let head = if prior.is_none() && !x.device().is_cpu() {
            let pixel_hw = self.check_vision_input(&x)?;
            self.forward_vision_eval_planned(&x, pixel_hw)?
        } else {
            self.forward_vision_inner(&x, prior, true)?.0
        };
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
        let c_z = self.config.latent_channels;
        let l = self.config.context_len;
        let expected_cc = c_z * l;
        let (b, cc, h, w) = context.dims4().map_err(|_| {
            OmniError::Invalid(format!(
                "FoloOmniModel::extract_perception_context: expected [B, {expected_cc}, H, W], got {:?}",
                context.dims()
            ))
        })?;
        if cc != expected_cc {
            return Err(OmniError::Invalid(format!(
                "FoloOmniModel::extract_perception_context: context has {cc} channels, expected {expected_cc}"
            )));
        }
        if h < 32 || w < 32 || !h.is_multiple_of(32) || !w.is_multiple_of(32) {
            return Err(OmniError::Invalid(format!(
                "FoloOmniModel::extract_perception_context: spatial size {h}x{w} must be >= 32 and divisible by 32"
            )));
        }

        let ctx_cast = ops::match_dtype(context, self.weight_dtype())?;
        let (neck_last, delta_n3, scene_vec) = if l >= 2 {
            let c_last = ctx_cast.narrow(1, c_z * (l - 1), c_z)?;
            if let Some(n3_prev) = prev_n3 {
                let pyr_last = self.encoder.forward(&c_last)?;
                let neck_last = self.neck.forward(&pyr_last)?;
                let n3_prev_c = ops::match_dtype(n3_prev, neck_last.n3.dtype())?;
                if n3_prev_c.dims() != neck_last.n3.dims() {
                    return Err(OmniError::Invalid(format!(
                        "FoloOmniModel::extract_perception_context_with_prev_n3: prev_n3 shape {:?} != n3 shape {:?}",
                        n3_prev_c.dims(),
                        neck_last.n3.dims()
                    )));
                }
                let delta_n3 = neck_last.n3.sub(&n3_prev_c)?;
                (neck_last, delta_n3, pyr_last.scene_vec)
            } else {
                let c_prev = ctx_cast.narrow(1, c_z * (l - 2), c_z)?;
                let pair = Tensor::cat(&[c_prev, c_last], 0)?;
                let pyr_pair = self.encoder.forward(&pair)?;
                let neck_pair = self.neck.forward(&pyr_pair)?;
                let n3_prev = neck_pair.n3.narrow(0, 0, b)?;
                let n3_last = neck_pair.n3.narrow(0, b, b)?;
                let n4_last = neck_pair.n4.narrow(0, b, b)?;
                let n5_last = neck_pair.n5.narrow(0, b, b)?;
                let scene_vec = pyr_pair.scene_vec.narrow(0, b, b)?;
                let delta_n3 = n3_last.sub(&n3_prev)?;
                (OmniNeckFeatures { n3: n3_last, n4: n4_last, n5: n5_last }, delta_n3, scene_vec)
            }
        } else {
            let pyr = self.encoder.forward(&ctx_cast)?;
            let neck = self.neck.forward(&pyr)?;
            let delta_n3 = Tensor::zeros_with(neck.n3.dims(), neck.n3.dtype(), neck.n3.device())?;
            (neck, delta_n3, pyr.scene_vec)
        };

        let [cls3, cls4, cls5] = self.detect_head.forward_cls_maps_only(&neck_last)?;
        let s3 = cls3.sigmoid()?;
        let s4 = cls4.sigmoid()?;
        let s5 = cls5.sigmoid()?;

        Ok(OmniPerceptionContext {
            n3: neck_last.n3,
            n4: neck_last.n4,
            n5: neck_last.n5,
            s3,
            s4,
            s5,
            delta_n3,
            scene_vec,
        })
    }

    /// Compute the P3 neck feature map `n3` (`[B, neck_c3, H/8, W/8]`) for a single frame/latent
    /// tensor `[B, C_z, H_op, W_op]` to seed `prev_n3` caches on engine reset.
    pub(crate) fn encode_frame_n3(&self, frame: &Tensor) -> Result<Tensor> {
        let x = ops::match_dtype(frame, self.weight_dtype())?;
        let pyr = self.encoder.forward(&x)?;
        Ok(self.neck.forward(&pyr)?.n3)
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
        let owned_ctx;
        let (prior_spatial, prior_cond, obj_grounding) = match &self.object_prior {
            Some(injector) => {
                let ctx = match cached_ctx {
                    Some(c) => c,
                    None => {
                        owned_ctx = self.extract_perception_context(context)?;
                        &owned_ctx
                    }
                };
                let (sp, cd) = injector.forward(ctx)?;
                (Some(sp), Some(cd), Some((&ctx.s3, &ctx.delta_n3)))
            }
            None => (None, None, None),
        };

        let dyn_out = self.dynamics.forward(
            x_t,
            context,
            t,
            tau,
            action,
            memory,
            prior_spatial.as_ref(),
            prior_cond.as_ref(),
            obj_grounding,
        )?;

        let future_pyramid = if emit_future {
            Some(self.future_adapter.forward(&dyn_out.d3, &dyn_out.cond_eff)?)
        } else {
            None
        };

        Ok(OmniVelocityOutput {
            velocity: dyn_out.velocity,
            reward: dyn_out.reward,
            done_logits: dyn_out.done_logits,
            memory_out: dyn_out.memory_out,
            future_pyramid,
        })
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
        let owned_ctx;
        let (prior_spatial, prior_cond) = match &self.object_prior {
            Some(injector) => {
                let ctx = match cached_ctx {
                    Some(c) => c,
                    None => {
                        owned_ctx = self.extract_perception_context(context)?;
                        &owned_ctx
                    }
                };
                let (sp, cd) = injector.forward(ctx)?;
                (Some(sp), Some(cd))
            }
            None => (None, None),
        };

        let (d3, cond_eff) = self.dynamics.forward_bottleneck(
            x_t,
            context,
            t,
            tau,
            action,
            memory,
            prior_spatial.as_ref(),
            prior_cond.as_ref(),
        )?;
        self.future_adapter.forward(&d3, &cond_eff)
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
        f("detect_head", &self.detect_head);
        if let Some(prior) = &self.object_prior {
            f("object_prior", prior);
        }
        f("future_adapter", &self.future_adapter);
        f("dynamics", &self.dynamics);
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

/// Latent-space unified Vision + World model pairing a latent-mode [`FoloOmniModel`]
/// (`config.latent_space == true`) with an owned [`WorldVae`] [`SpatialCodec`].
///
/// Mirrors [`folo_world::LatentFlowWorldModel`]: registers both `omni` and `vae` as [`Module`]
/// children and returns `&self.vae` from [`WorldModel::codec`].
pub struct LatentOmniModel {
    omni: FoloOmniModel,
    vae: WorldVae,
}

impl LatentOmniModel {
    /// Pair a validated latent-space [`FoloOmniModel`] with an owned compatible [`WorldVae`].
    pub fn new(omni: FoloOmniModel, vae: WorldVae) -> Result<Self> {
        let ocfg = omni.config();
        let vcfg = vae.config();
        if !ocfg.latent_space {
            return Err(OmniError::Invalid(
                "LatentOmniModel: FoloOmniModel config must have latent_space = true (use OmniModelConfig::with_latent)"
                    .into(),
            ));
        }
        if ocfg.latent_channels != vcfg.latent_channels {
            return Err(OmniError::Invalid(format!(
                "LatentOmniModel: FoloOmniModel latent_channels ({}) != WorldVae latent_channels ({})",
                ocfg.latent_channels, vcfg.latent_channels
            )));
        }
        let ds = vae.spatial_downsample();
        if ocfg.latent_downsample != ds {
            return Err(OmniError::Invalid(format!(
                "LatentOmniModel: FoloOmniModel latent_downsample ({}) != WorldVae spatial_downsample ({ds})",
                ocfg.latent_downsample
            )));
        }
        let [w, h] = ocfg.image_size;
        if !w.is_multiple_of(ds) || !h.is_multiple_of(ds) {
            return Err(OmniError::Invalid(format!(
                "LatentOmniModel: image_size [{w}, {h}] must be divisible by WorldVae downsample {ds}"
            )));
        }
        let (lw, lh) = (w / ds, h / ds);
        if lw < 32 || lh < 32 || !lw.is_multiple_of(32) || !lh.is_multiple_of(32) {
            return Err(OmniError::Invalid(format!(
                "LatentOmniModel: latent spatial size {lw}x{lh} (from {w}x{h} / {ds}) must be >= 32 and divisible by 32"
            )));
        }
        if omni.device() != vae.device() {
            return Err(OmniError::Invalid(format!(
                "LatentOmniModel: FoloOmniModel device ({:?}) != WorldVae device ({:?})",
                omni.device(),
                vae.device()
            )));
        }
        if omni.weight_dtype() != vae.weight_dtype() {
            return Err(OmniError::Invalid(format!(
                "LatentOmniModel: FoloOmniModel dtype ({}) != WorldVae dtype ({})",
                omni.weight_dtype(),
                vae.weight_dtype()
            )));
        }
        Ok(Self { omni, vae })
    }

    /// Borrow the underlying latent-space [`FoloOmniModel`].
    pub fn omni(&self) -> &FoloOmniModel {
        &self.omni
    }

    /// Borrow the underlying [`WorldVae`] spatial codec.
    pub fn vae(&self) -> &WorldVae {
        &self.vae
    }

    /// Consume `self` and return `(omni, vae)`.
    pub fn into_parts(self) -> (FoloOmniModel, WorldVae) {
        (self.omni, self.vae)
    }

    fn detect_image_inner(
        &self,
        image: &Image,
        prior: Option<&FuturePyramid>,
        nms: &NmsConfig,
        iou_alpha: f32,
    ) -> Result<Vec<Detection>> {
        #[cfg(target_arch = "wasm32")]
        if !self.omni.device().is_cpu() {
            return Err(OmniError::Invalid(
                "LatentOmniModel::detect_image: synchronous GPU readback is unsupported on wasm32 WebGPU; encode via vae(), call omni().forward_vision (or forward_vision_with_prior), and download asynchronously"
                    .into(),
            ));
        }
        let _g = no_grad();
        let neg1 = image_to_neg_one_tensor(image, self.omni.device(), self.omni.weight_dtype())?;
        let unit = neg1.add_scalar(1.0)?.mul_scalar(0.5)?;
        let z = self.vae.encode(&unit)?;
        let (head, _, _) = self.omni.forward_vision_inner(&z, prior, true)?;
        let mut batch = head.detections(nms, iou_alpha)?;
        Ok(batch.pop().unwrap_or_default())
    }

    /// Encode an RGB [`Image`] into VAE latent space and run single-frame detection using inference
    /// head semantics (`o2o_head` honored even before `.eval()`).
    ///
    /// On `wasm32-unknown-unknown`, GPU (WebGPU) models return [`OmniError::Invalid`] because
    /// synchronous readback is unsupported; encode via [`Self::vae`], run
    /// `self.omni().forward_vision(&z)`, and download asynchronously instead.
    pub fn detect_image(&self, image: &Image, nms: &NmsConfig, iou_alpha: f32) -> Result<Vec<Detection>> {
        self.detect_image_inner(image, None, nms, iou_alpha)
    }

    /// Encode an RGB [`Image`] into VAE latent space and run detection fused with a world-predicted
    /// [`FuturePyramid`] via [`PredictiveFusionGate`] (when enabled), always using inference head
    /// semantics (`o2o_head` honored even before `.eval()`).
    ///
    /// On `wasm32-unknown-unknown`, GPU (WebGPU) models return [`OmniError::Invalid`] because
    /// synchronous readback is unsupported.
    pub fn detect_image_with_prior(
        &self,
        image: &Image,
        prior: &FuturePyramid,
        nms: &NmsConfig,
        iou_alpha: f32,
    ) -> Result<Vec<Detection>> {
        self.detect_image_inner(image, Some(prior), nms, iou_alpha)
    }
}

impl Module for LatentOmniModel {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("omni", &self.omni);
        f("vae", &self.vae);
    }
}

impl WorldModel for LatentOmniModel {
    fn config(&self) -> &WorldModelConfig {
        &self.omni.world_config
    }

    fn codec(&self) -> &dyn SpatialCodec {
        &self.vae
    }

    fn supports_action_history(&self) -> bool {
        self.omni.supports_action_history()
    }

    fn memory_shape(&self, batch: usize, latent_hw: [usize; 2]) -> Option<[usize; 4]> {
        self.omni.memory_shape(batch, latent_hw)
    }

    fn predict_velocity(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
    ) -> folo_world::Result<VelocityOutput> {
        self.omni.predict_velocity(x_t, context, t, tau, action)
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
        self.omni.predict_velocity_with_memory(x_t, context, t, tau, action, memory)
    }
}

#[cfg(test)]
mod tests {
    use folo_core::rng::Rng;
    use folo_core::{Tensor, no_grad};
    use folo_nn::Module;
    use folo_world::WorldActionConfig;

    use crate::config::{OmniModelConfig, OmniScale};

    use super::FoloOmniModel;

    #[test]
    fn predict_future_pyramid_only_matches_full_velocity_pass_bit_identically() {
        for (object_prior, memory_channels) in [(true, 8usize), (false, 0usize)] {
            let mut rng = Rng::seed(101 + memory_channels as u64);
            let cfg = OmniModelConfig::new(
                OmniScale::TinyTest,
                [32, 32],
                3,
                2,
                WorldActionConfig::Discrete { num_actions: 4 },
            )
            .with_object_prior(object_prior)
            .with_memory_channels(memory_channels);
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
