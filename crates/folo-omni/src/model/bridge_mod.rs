//! Learned per-step FiLM modulation ([`BridgeStepModulator`]) for multi-step bidirectional
//! Perception ↔ Dynamics equilibrium loops (`bridge_loops > 1`), wrapping three zero-initialised
//! [`folo_nn::LoopedStepModulator`] instances across the `{ n3, n4, n5 }` neck pyramid.

use folo_core::rng::Rng;
use folo_nn::{LoopedStepModulator, Module};

use super::neck::OmniNeckFeatures;
use crate::config::{MAX_BRIDGE_LOOPS, OmniModelConfig};
use crate::error::Result;

/// Step embedding width derived from `cond_dim` for [`BridgeStepModulator`].
#[inline]
pub const fn bridge_step_mod_dim(cond_dim: usize) -> usize {
    let q = cond_dim / 4;
    if q < 16 { 16 } else { q }
}

/// Multi-scale learned step-index conditioner applied across looped bidirectional equilibrium
/// bridge iterations (`k in 0..MAX_BRIDGE_LOOPS`).
///
/// Each scale (`n3`, `n4`, `n5`) owns a zero-initialised [`LoopedStepModulator`] (`proj.weight = 0`,
/// `proj.bias = 0`), guaranteeing bit-identical identity modulation (`x * (1 + 0) + 0 == x`) at
/// initialisation while letting multi-step looped perception ↔ dynamics refinement specialize per
/// iteration with zero host-to-device uploads (`ForwardPlans`- and `wasm32`-safe).
///
/// Tensor names: `{n3,n4,n5}.{step_embed.weight,proj.weight,proj.bias}`.
pub struct BridgeStepModulator {
    /// Stride-8 neck step modulator (`neck_c3`).
    pub n3: LoopedStepModulator,
    /// Stride-16 neck step modulator (`neck_c4`).
    pub n4: LoopedStepModulator,
    /// Stride-32 neck step modulator (`neck_c5`).
    pub n5: LoopedStepModulator,
}

impl BridgeStepModulator {
    /// Construct a zero-initialised [`BridgeStepModulator`] matching `config`.
    pub fn new(config: &OmniModelConfig, rng: &mut Rng) -> Result<Self> {
        let spec = config.scale.spec();
        let [nc3, nc4, nc5] = spec.neck;
        let step_dim = bridge_step_mod_dim(spec.cond_dim);
        Ok(Self {
            n3: LoopedStepModulator::new(MAX_BRIDGE_LOOPS, step_dim, nc3, rng)?,
            n4: LoopedStepModulator::new(MAX_BRIDGE_LOOPS, step_dim, nc4, rng)?,
            n5: LoopedStepModulator::new(MAX_BRIDGE_LOOPS, step_dim, nc5, rng)?,
        })
    }

    /// Modulate `{ n3, n4, n5 }` for 0-based equilibrium iteration `step` (`0..MAX_BRIDGE_LOOPS`).
    pub fn modulate_neck(&self, neck: &OmniNeckFeatures, step: usize) -> Result<OmniNeckFeatures> {
        Ok(OmniNeckFeatures {
            n2: neck.n2.clone(),
            n3: self.n3.modulate_4d(&neck.n3, step)?,
            n4: self.n4.modulate_4d(&neck.n4, step)?,
            n5: self.n5.modulate_4d(&neck.n5, step)?,
        })
    }
}

impl Module for BridgeStepModulator {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("n3", &self.n3);
        f("n4", &self.n4);
        f("n5", &self.n5);
    }
}
