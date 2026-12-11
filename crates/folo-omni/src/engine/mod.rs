//! Unified `wasm32`-clean inference runtimes for [`FoloOmniModel`] and [`LatentOmniModel`]:
//! - [`OmniModel`]: unified trait implemented by both [`FoloOmniModel`] and [`LatentOmniModel`].
//! - [`OmniRolloutEngine`]: single-stream autoregressive rollout engine extracting
//!   [`crate::OmniPerceptionContext`] ONCE per step and compiling the entire step into a cached
//!   [`folo_gpu::ForwardPlans::run_many`] GPU plan.
//! - [`TemporalDetectEngine`]: real-time streaming object detector augmented by world-model
//!   physics priors ([`crate::PredictiveFusionGate`]) and multi-step box anticipation.
//! - [`BatchedOmniRolloutEngine`]: parallel `B`-branch counterfactual rollout engine with Common
//!   Random Numbers, on-device [`BatchedOmniRolloutEngine::select_branches`], and single-pass
//!   batched [`crate::FuturePyramid`] detection decoding.

pub mod batched;
pub(crate) mod helpers;
pub mod reflex;
pub mod rollout;
pub mod sampler;
pub mod temporal_detect;

use folo_world::WorldModel;

use crate::model::{FoloOmniModel, LatentOmniModel};

pub use batched::{BatchedOmniRolloutEngine, BatchedOmniState, BatchedOmniStep, BatchedPriorMode};
pub use reflex::{OmniReflexRunner, ReflexOutput};
pub use rollout::{OmniRolloutEngine, OmniRolloutState, OmniRolloutStep};
pub use sampler::{OmniSampleOutput, sample_next_frame_omni};
pub use temporal_detect::{AnticipatedStep, TemporalDetectEngine, TemporalDetectOutput};

/// Unified trait extending [`WorldModel`] with direct access to the underlying [`FoloOmniModel`],
/// implemented for both pixel-space [`FoloOmniModel`] and VAE latent-space [`LatentOmniModel`].
///
/// Allows [`OmniRolloutEngine`], [`TemporalDetectEngine`], [`BatchedOmniRolloutEngine`], and
/// [`crate::OmniPlanner`] to run identically over both pixel-space and 256×256+ latent-space
/// models with zero code duplication.
pub trait OmniModel: WorldModel {
    /// Borrow the underlying [`FoloOmniModel`] (perception encoder, neck, detect head, bridges,
    /// and dynamics core).
    fn omni_model(&self) -> &FoloOmniModel;
}

impl OmniModel for FoloOmniModel {
    #[inline]
    fn omni_model(&self) -> &FoloOmniModel {
        self
    }
}

impl OmniModel for LatentOmniModel {
    #[inline]
    fn omni_model(&self) -> &FoloOmniModel {
        self.omni()
    }
}
