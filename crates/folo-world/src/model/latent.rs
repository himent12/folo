//! Latent-space Rectified Flow world model ([`LatentFlowWorldModel`]) pairing a
//! [`FlowWorldModel`] with an owned [`WorldVae`] [`SpatialCodec`].

use folo_core::Tensor;
use folo_nn::Module;

use super::{FlowWorldModel, VelocityOutput, WorldModel};
use crate::codec::SpatialCodec;
use crate::config::WorldModelConfig;
use crate::error::{Result, WorldError};
use crate::vae::WorldVae;

/// Action-conditioned latent-space flow-matching world model pairing a [`FlowWorldModel`] operating
/// on `[B, C_z, H / s, W / s]` latents with an owned [`WorldVae`] [`SpatialCodec`] decoding predicted
/// latents back to `[B, 3, H, W]` RGB frames.
///
/// Owning the [`WorldVae`] directly (rather than sharing an `Arc`) guarantees that calling
/// `Module::to_device` or `Module::to_dtype` on one wrapper never mutates another wrapper's VAE
/// tensors in place. Callers who want multiple independent wrappers from one trained VAE can pass
/// `vae.clone_weights()?`.
///
/// Registering both `flow` and `vae` as [`Module`] children ensures `to_device`, `to_dtype`, `eval`,
/// and [`crate::RolloutEngine`]'s [`folo_gpu::ForwardPlans::run_many`] external-tensor tracking cover
/// the full end-to-end latent ODE + VAE decode pipeline with zero host uploads.
pub struct LatentFlowWorldModel {
    flow: FlowWorldModel,
    vae: WorldVae,
}

impl LatentFlowWorldModel {
    /// Pair a validated latent-space [`FlowWorldModel`] (`config.latent_space == true`) with an owned
    /// compatible [`WorldVae`].
    ///
    /// Rejects non-latent backbones (`!flow.config().latent_space`), mismatches in `latent_channels`,
    /// RGB `image_size` divisibility by `vae.spatial_downsample()` (and latent-grid divisibility by `8`
    /// required by the 4-level UNet), device, or floating dtype.
    pub fn new(flow: FlowWorldModel, vae: WorldVae) -> Result<Self> {
        let fcfg = flow.config();
        let vcfg = vae.config();
        if !fcfg.latent_space {
            return Err(WorldError::Invalid(
                "LatentFlowWorldModel: FlowWorldModel config must have latent_space = true (use with_latent_channels or with_latent_space(true))".into(),
            ));
        }
        if fcfg.latent_channels != vcfg.latent_channels {
            return Err(WorldError::Invalid(format!(
                "LatentFlowWorldModel: FlowWorldModel latent_channels ({}) != WorldVae latent_channels ({})",
                fcfg.latent_channels, vcfg.latent_channels
            )));
        }
        let ds = vae.spatial_downsample();
        let [w, h] = fcfg.image_size;
        if !(w as usize).is_multiple_of(ds) || !(h as usize).is_multiple_of(ds) {
            return Err(WorldError::Invalid(format!(
                "LatentFlowWorldModel: image_size [{w}, {h}] must be divisible by WorldVae downsample {ds}"
            )));
        }
        let (lw, lh) = ((w as usize) / ds, (h as usize) / ds);
        if lw < 8 || lh < 8 || !lw.is_multiple_of(8) || !lh.is_multiple_of(8) {
            return Err(WorldError::Invalid(format!(
                "LatentFlowWorldModel: latent spatial size {lw}x{lh} (from {w}x{h} / {ds}) must be >= 8 and divisible by 8"
            )));
        }
        if flow.device() != vae.device() {
            return Err(WorldError::Invalid(format!(
                "LatentFlowWorldModel: FlowWorldModel device ({:?}) != WorldVae device ({:?})",
                flow.device(),
                vae.device()
            )));
        }
        if flow.weight_dtype() != vae.weight_dtype() {
            return Err(WorldError::Invalid(format!(
                "LatentFlowWorldModel: FlowWorldModel dtype ({}) != WorldVae dtype ({})",
                flow.weight_dtype(),
                vae.weight_dtype()
            )));
        }
        Ok(Self { flow, vae })
    }

    /// Borrow the underlying latent-space [`FlowWorldModel`].
    pub fn flow(&self) -> &FlowWorldModel {
        &self.flow
    }

    /// Borrow the underlying [`WorldVae`] spatial codec.
    pub fn vae(&self) -> &WorldVae {
        &self.vae
    }

    /// Consume `self` and return `(flow, vae)`.
    pub fn into_parts(self) -> (FlowWorldModel, WorldVae) {
        (self.flow, self.vae)
    }
}

impl Module for LatentFlowWorldModel {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("flow", &self.flow);
        f("vae", &self.vae);
    }
}

impl WorldModel for LatentFlowWorldModel {
    fn config(&self) -> &WorldModelConfig {
        self.flow.config()
    }

    fn codec(&self) -> &dyn SpatialCodec {
        &self.vae
    }

    fn supports_action_history(&self) -> bool {
        self.flow.supports_action_history()
    }

    fn memory_shape(&self, batch: usize, latent_hw: [usize; 2]) -> Option<[usize; 4]> {
        self.flow.memory_shape(batch, latent_hw)
    }

    fn predict_velocity(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
    ) -> Result<VelocityOutput> {
        self.flow.predict_velocity(x_t, context, t, tau, action)
    }

    fn predict_velocity_with_memory(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
        memory: Option<&Tensor>,
    ) -> Result<VelocityOutput> {
        self.flow.predict_velocity_with_memory(x_t, context, t, tau, action, memory)
    }
}
