//! Latent-space unified Vision + World model ([`LatentOmniModel`]) pairing a latent-mode
//! [`FoloOmniModel`] with an owned [`WorldVae`] [`SpatialCodec`].

use folo_core::{Tensor, no_grad};
use folo_data::Image;
use folo_nn::Module;
use folo_vision::nms::{Detection, NmsConfig};
use folo_world::{
    SpatialCodec, VelocityOutput, WorldModel, WorldModelConfig, WorldVae, image_to_neg_one_tensor,
};

use super::{FoloOmniModel, FuturePyramid};
use crate::config::OmniModelConfig;
use crate::error::{Result, ensure_omni};

pub(crate) fn validate_latent_omni_vae_compat(
    mcfg: &OmniModelConfig,
    vae: &WorldVae,
    caller: &str,
) -> Result<()> {
    ensure_omni!(
        mcfg.latent_space,
        "{caller}: FoloOmniModel config must have latent_space = true (use OmniModelConfig::with_latent)"
    );
    ensure_omni!(
        mcfg.latent_channels == vae.latent_channels(),
        "{caller}: model.latent_channels ({}) != WorldVae latent_channels ({})",
        mcfg.latent_channels,
        vae.latent_channels()
    );
    let ds = vae.spatial_downsample();
    ensure_omni!(
        mcfg.latent_downsample == ds,
        "{caller}: model.latent_downsample ({}) != WorldVae spatial_downsample ({ds})",
        mcfg.latent_downsample
    );
    let [w, h] = mcfg.image_size;
    ensure_omni!(
        w.is_multiple_of(ds) && h.is_multiple_of(ds),
        "{caller}: image_size [{w}, {h}] must be divisible by WorldVae downsample {ds}"
    );
    let (lw, lh) = (w / ds, h / ds);
    ensure_omni!(
        lw >= 32 && lh >= 32 && lw.is_multiple_of(32) && lh.is_multiple_of(32),
        "{caller}: latent spatial size {lw}x{lh} (from {w}x{h} / {ds}) must be >= 32 and divisible by 32"
    );
    Ok(())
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
        validate_latent_omni_vae_compat(omni.config(), &vae, "LatentOmniModel")?;
        ensure_omni!(
            omni.device() == vae.device(),
            "LatentOmniModel: FoloOmniModel device ({:?}) != WorldVae device ({:?})",
            omni.device(),
            vae.device()
        );
        ensure_omni!(
            omni.weight_dtype() == vae.weight_dtype(),
            "LatentOmniModel: FoloOmniModel dtype ({}) != WorldVae dtype ({})",
            omni.weight_dtype(),
            vae.weight_dtype()
        );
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
    /// [`FuturePyramid`] via [`crate::PredictiveFusionGate`] (when enabled), always using inference
    /// head semantics (`o2o_head` honored even before `.eval()`).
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
        self.omni.world_config()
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
