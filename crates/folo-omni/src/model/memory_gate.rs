//! Object-grounded occlusion write gate ([`MemoryWriteGate`]) inserted immediately before
//! [`folo_world::SpatialMemoryCell`] in [`super::dynamics::OmniDynamicsCore`].
//!
//! Resolves the bottleneck ordering gap where [`super::bridge::ObjectPriorInjector`]'s spatial
//! prior (`prior_spatial` at `H/8`, derived from `[n3, s3, delta_n3]`) previously entered only
//! *after* `SpatialMemoryCell`. [`MemoryWriteGate`] projects `prior_spatial` into:
//!
//! 1. A zero-initialised additive semantic residual injected into `mid1` *before* `SpatialMemoryCell`
//!    runs (`mid1_in = mid1 + prior_proj(SiLU(prior_norm(prior_spatial)))`).
//! 2. A per-cell write gate `write_gate = sigmoid(gate_conv(gate_norm(cat[mid1, prior_spatial])))`
//!    (`[B, 1, H/8, W/8]` in `(0, 1)`) passed to `SpatialMemoryCell::forward_gated` so occluded
//!    spatial cells suppress memory overwrites while visible objects write cleanly.

use folo_core::rng::Rng;
use folo_core::{NormAct, Tensor};
use folo_nn::{Conv2d, Conv2dConfig, Forward, GroupNorm, Module};

use super::fused_gpu::group_norm_film_act_infer;
use super::ops::{match_dtype, match_dtype_into, safe_groups};
use crate::error::{OmniError, Result, ensure_omni};

/// Maximum projection elements (`c_mid * c_mid`) allowed by [`MemoryWriteGate::new`] to guard
/// against `usize` overflow on `wasm32` and runaway single-layer weight allocations.
const MAX_GATE_PROJ_ELEMS: usize = 64 * 1024 * 1024;

/// Object-grounded pre-memory semantic injector and per-cell occlusion write gate.
///
/// Both `prior_proj` and `gate_conv` are zero-initialised so at step 0:
/// - `mid1_in == mid1` numerically for all finite inputs (`mid1 + 0.0 == mid1`), and
/// - `write_gate == 0.5` uniformly (maximum sigmoid gradient for immediate learning).
pub struct MemoryWriteGate {
    /// Pre-activation GroupNorm on incoming `prior_spatial` (`c_mid`).
    pub prior_norm: GroupNorm,
    /// Zero-initialised `Conv1x1(c_mid -> c_mid)` additive semantic residual into `mid1`.
    pub prior_proj: Conv2d,
    /// GroupNorm over `cat[mid1, prior_spatial]` (`2 * c_mid`).
    pub gate_norm: GroupNorm,
    /// Zero-initialised `Conv1x1(2 * c_mid -> 1)` producing pre-sigmoid write-gate logits.
    pub gate_conv: Conv2d,
    c_mid: usize,
}

impl MemoryWriteGate {
    /// Construct a zero-initialised [`MemoryWriteGate`] for bottleneck width `c_mid` and nominal
    /// GroupNorm group count `groups`.
    pub fn new(c_mid: usize, groups: usize, _rng: &mut Rng) -> Result<Self> {
        ensure_omni!(c_mid > 0, "MemoryWriteGate: c_mid must be > 0");
        let two_mid = c_mid
            .checked_mul(2)
            .ok_or_else(|| OmniError::Invalid("MemoryWriteGate: 2 * c_mid overflow".into()))?;
        let proj_elems = c_mid
            .checked_mul(c_mid)
            .ok_or_else(|| OmniError::Invalid("MemoryWriteGate: c_mid * c_mid overflow".into()))?;
        let proj_bytes = proj_elems
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| OmniError::Invalid("MemoryWriteGate: projection byte count overflow".into()))?;
        ensure_omni!(
            proj_elems <= MAX_GATE_PROJ_ELEMS && proj_bytes <= isize::MAX as usize,
            "MemoryWriteGate: c_mid={c_mid} projection ({proj_elems} elems) exceeds limit {MAX_GATE_PROJ_ELEMS}"
        );
        let prior_norm = GroupNorm::new(safe_groups(groups, c_mid), c_mid)?;
        let prior_proj = Conv2d::from_tensors(
            Conv2dConfig::new(c_mid, c_mid, 1).padding(0),
            Tensor::zeros([c_mid, c_mid, 1, 1]).requires_grad_(),
            Some(Tensor::zeros([c_mid]).requires_grad_()),
        )?;
        let gate_norm = GroupNorm::new(safe_groups(groups, two_mid), two_mid)?;
        let gate_conv = Conv2d::from_tensors(
            Conv2dConfig::new(two_mid, 1, 1).padding(0),
            Tensor::zeros([1, two_mid, 1, 1]).requires_grad_(),
            Some(Tensor::zeros([1]).requires_grad_()),
        )?;
        Ok(Self { prior_norm, prior_proj, gate_norm, gate_conv, c_mid })
    }

    /// Bottleneck channel width (`c_mid`).
    pub const fn channels(&self) -> usize {
        self.c_mid
    }

    /// Compute `(mid1_with_prior [B, c_mid, H/8, W/8], write_gate [B, 1, H/8, W/8])`.
    pub fn forward(&self, mid1: &Tensor, prior_spatial: &Tensor) -> Result<(Tensor, Tensor)> {
        let (b, c, h, w) = mid1.dims4().map_err(|_| {
            OmniError::Invalid(format!(
                "MemoryWriteGate: mid1 must be [B, {}, H/8, W/8], got {:?}",
                self.c_mid,
                mid1.dims()
            ))
        })?;
        ensure_omni!(c == self.c_mid, "MemoryWriteGate: mid1 channels {c} != expected {}", self.c_mid);
        let (bp, cp, hp, wp) = prior_spatial.dims4().map_err(|_| {
            OmniError::Invalid(format!(
                "MemoryWriteGate: prior_spatial must be [{b}, {}, {h}, {w}], got {:?}",
                self.c_mid,
                prior_spatial.dims()
            ))
        })?;
        ensure_omni!(
            (bp, cp, hp, wp) == (b, self.c_mid, h, w),
            "MemoryWriteGate: prior_spatial shape [{bp}, {cp}, {hp}, {wp}] != expected [{b}, {}, {h}, {w}]",
            self.c_mid
        );
        ensure_omni!(
            prior_spatial.device() == mid1.device(),
            "MemoryWriteGate: prior_spatial device {:?} != mid1 device {:?}",
            prior_spatial.device(),
            mid1.device()
        );

        let dt = mid1.dtype();
        let ps = match_dtype(prior_spatial, dt)?;
        let mid1_out = {
            let p_act = group_norm_film_act_infer(&self.prior_norm, &ps, None, None, NormAct::Silu)?;
            let p_delta = self.prior_proj.forward(&p_act)?;
            drop(p_act);
            mid1.add(&match_dtype_into(p_delta, dt)?)?
        };
        let write_gate = {
            let g_norm = {
                let cat = Tensor::cat(&[mid1.clone(), ps], 1)?;
                group_norm_film_act_infer(&self.gate_norm, &cat, None, None, NormAct::None)?
            };
            let logits = self.gate_conv.forward(&g_norm)?;
            drop(g_norm);
            logits.sigmoid()?
        };
        Ok((mid1_out, write_gate))
    }
}

impl Module for MemoryWriteGate {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("prior_norm", &self.prior_norm);
        f("prior_proj", &self.prior_proj);
        f("gate_norm", &self.gate_norm);
        f("gate_conv", &self.gate_conv);
    }
}
