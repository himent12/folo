//! Device-resident recurrent spatial bottleneck memory cell ([`SpatialMemoryCell`], ConvGRU).
//!
//! Operates at the UNet bottleneck resolution (`[B, C_mem, H/8, W/8]`), enabling long-horizon
//! persistence (off-screen state, destroyed objects, delayed cues) well beyond the fixed `context_len`
//! frame window while staying `wasm32`-clean and recordable under [`folo_gpu::ForwardPlans::run_many`].

use folo_core::Tensor;
use folo_core::rng::Rng;
use folo_nn::{Conv2d, Conv2dConfig, Forward, GroupNorm, Module};

use super::match_dtype;
use crate::config::MAX_MEMORY_CHANNELS;
use crate::error::{Result, WorldError};

/// Initial update-gate bias for the ConvGRU cell (`sigmoid(-1.5) ≈ 0.18`), favouring state retention
/// across early BPTT unroll steps so gradients propagate cleanly over long horizons.
const INITIAL_UPDATE_BIAS: f32 = -1.5;

/// Maximum total weight elements permitted in a single [`SpatialMemoryCell`] (prevents allocation
/// overflow on `wasm32` and runaway host allocations from untrusted dimensions).
const MAX_MEMORY_CELL_WEIGHT_ELEMS: usize = 32_000_000;

/// Gated 2-D convolutional GRU cell ([`SpatialMemoryCell`]) attached at `FlowWorldModel`'s bottleneck.
///
/// Given bottleneck features `feat [B, C_mid, H_b, W_b]` and previous spatial memory state
/// `h_prev [B, C_mem, H_b, W_b]`:
///
/// 1. `feat_proj = proj_in(norm(feat))` (`GroupNorm` + `Conv1x1: C_mid -> C_mem`)
/// 2. `[r, z] = sigmoid(gates_conv(cat([feat_proj, h_prev], 1)))` (`Conv3x3: 2 * C_mem -> 2 * C_mem`)
/// 3. `h_cand = tanh(cand_conv(cat([feat_proj, r * h_prev], 1)))` (`Conv3x3: 2 * C_mem -> C_mem`)
/// 4. `h_next = (1 - z) * h_prev + z * h_cand`
/// 5. `feat_out = feat + fuse_out(out_norm(h_next))` (zero-initialised `Conv1x1: C_mem -> C_mid` residual injection)
///
/// Because `fuse_out` is zero-initialised, a newly constructed memory-enabled model behaves identically
/// to the stateless Markov baseline at step 0 and smoothly learns to inject persistent spatial memory.
pub struct SpatialMemoryCell {
    /// Pre-projection group normalisation stabilizing unnormalized bottleneck residual inputs.
    pub norm: GroupNorm,
    /// Input bottleneck projection (`Conv1x1: C_mid -> C_mem`).
    pub proj_in: Conv2d,
    /// Joint reset (`r`) and update (`z`) gate convolution (`Conv3x3: 2 * C_mem -> 2 * C_mem`).
    pub gates_conv: Conv2d,
    /// Candidate memory state convolution (`Conv3x3: 2 * C_mem -> C_mem`).
    pub cand_conv: Conv2d,
    /// Group normalisation applied to `h_next` before `fuse_out` so injected memory has consistent scale
    /// across arbitrary rollout lengths without altering the recurrent state `h_next`.
    pub out_norm: GroupNorm,
    /// Zero-initialised residual fusion projection back into bottleneck space (`Conv1x1: C_mem -> C_mid`).
    pub fuse_out: Conv2d,
    in_channels: usize,
    mem_channels: usize,
}

fn safe_gn_groups(channels: usize) -> usize {
    [8, 4, 2, 1].into_iter().find(|&g| channels.is_multiple_of(g) && channels / g >= 4).unwrap_or(1)
}

impl SpatialMemoryCell {
    /// Construct a [`SpatialMemoryCell`] bridging bottleneck width `in_channels` and recurrent memory
    /// width `mem_channels`.
    pub fn new(in_channels: usize, mem_channels: usize, rng: &mut Rng) -> Result<Self> {
        if in_channels == 0 || mem_channels == 0 {
            return Err(WorldError::Invalid(format!(
                "SpatialMemoryCell: in_channels ({in_channels}) and mem_channels ({mem_channels}) must be > 0"
            )));
        }
        if mem_channels > MAX_MEMORY_CHANNELS {
            return Err(WorldError::Invalid(format!(
                "SpatialMemoryCell: mem_channels ({mem_channels}) exceeds maximum {MAX_MEMORY_CHANNELS}"
            )));
        }
        let two_mem = mem_channels
            .checked_mul(2)
            .ok_or_else(|| WorldError::Invalid("SpatialMemoryCell: mem_channels overflow".into()))?;
        let total_weight_elems = in_channels
            .checked_mul(mem_channels)
            .and_then(|p| p.checked_mul(2))
            .and_then(|p| {
                let gates = two_mem.checked_mul(two_mem)?.checked_mul(9)?;
                let cand = mem_channels.checked_mul(two_mem)?.checked_mul(9)?;
                p.checked_add(gates)?.checked_add(cand)
            })
            .ok_or_else(|| {
                WorldError::Invalid(format!(
                    "SpatialMemoryCell: weight element count overflow for in_channels={in_channels}, mem_channels={mem_channels}"
                ))
            })?;
        if total_weight_elems > MAX_MEMORY_CELL_WEIGHT_ELEMS {
            return Err(WorldError::Invalid(format!(
                "SpatialMemoryCell: weight element count {total_weight_elems} exceeds maximum {MAX_MEMORY_CELL_WEIGHT_ELEMS} (in_channels={in_channels}, mem_channels={mem_channels})"
            )));
        }
        let norm = GroupNorm::new(safe_gn_groups(in_channels), in_channels)?;
        let proj_in = Conv2d::try_new(Conv2dConfig::new(in_channels, mem_channels, 1).padding(0), rng)?;
        let gates_cfg = Conv2dConfig::new(two_mem, two_mem, 3).padding(1);
        let gates_init = Conv2d::try_new(gates_cfg, rng)?;
        let mut gates_bias = vec![0.0f32; two_mem];
        for b in &mut gates_bias[mem_channels..] {
            *b = INITIAL_UPDATE_BIAS;
        }
        let gates_conv = Conv2d::from_tensors(
            gates_cfg,
            gates_init.weight,
            Some(Tensor::from_vec(gates_bias, [two_mem])?.requires_grad_()),
        )?;
        let cand_conv = Conv2d::try_new(Conv2dConfig::new(two_mem, mem_channels, 3).padding(1), rng)?;
        let out_norm = GroupNorm::new(safe_gn_groups(mem_channels), mem_channels)?;
        // Zero-initialise residual injection so step-0 behaviour matches the stateless baseline.
        let fuse_out = Conv2d::from_tensors(
            Conv2dConfig::new(mem_channels, in_channels, 1).padding(0),
            Tensor::zeros([in_channels, mem_channels, 1, 1]).requires_grad_(),
            Some(Tensor::zeros([in_channels]).requires_grad_()),
        )?;
        Ok(Self { norm, proj_in, gates_conv, cand_conv, out_norm, fuse_out, in_channels, mem_channels })
    }

    /// Bottleneck feature channel count (`C_mid`).
    pub const fn in_channels(&self) -> usize {
        self.in_channels
    }

    /// Recurrent spatial memory channel count (`C_mem`).
    pub const fn mem_channels(&self) -> usize {
        self.mem_channels
    }

    /// Update the recurrent spatial memory state and inject it residually into `feat`.
    ///
    /// Returns `(feat_out [B, C_mid, H_b, W_b], h_next [B, C_mem, H_b, W_b])`.
    pub fn forward(&self, feat: &Tensor, h_prev: &Tensor) -> Result<(Tensor, Tensor)> {
        let (b, c_in, h, w) = feat.dims4().map_err(|_| {
            WorldError::Invalid(format!(
                "SpatialMemoryCell: feat must be [B, {}, H_b, W_b], got {:?}",
                self.in_channels,
                feat.dims()
            ))
        })?;
        if c_in != self.in_channels {
            return Err(WorldError::Invalid(format!(
                "SpatialMemoryCell: feat channels {c_in} != expected {}",
                self.in_channels
            )));
        }
        let (bh, c_mem, hh, wh) = h_prev.dims4().map_err(|_| {
            WorldError::Invalid(format!(
                "SpatialMemoryCell: h_prev must be [{b}, {}, {h}, {w}], got {:?}",
                self.mem_channels,
                h_prev.dims()
            ))
        })?;
        if (bh, c_mem, hh, wh) != (b, self.mem_channels, h, w) {
            return Err(WorldError::Invalid(format!(
                "SpatialMemoryCell: h_prev shape [{bh}, {c_mem}, {hh}, {wh}] does not match expected [{b}, {}, {h}, {w}]",
                self.mem_channels
            )));
        }
        if h_prev.device() != feat.device() {
            return Err(WorldError::Invalid(format!(
                "SpatialMemoryCell: h_prev device {:?} does not match feat device {:?}",
                h_prev.device(),
                feat.device()
            )));
        }

        let feat_norm = self.norm.forward(feat)?;
        let feat_proj = self.proj_in.forward(&feat_norm)?;
        let h_in = match_dtype(h_prev, feat_proj.dtype())?;
        let gate_in = Tensor::cat(&[feat_proj.clone(), h_in.clone()], 1)?;
        let gates = self.gates_conv.forward(&gate_in)?;
        let r = gates.narrow(1, 0, self.mem_channels)?.sigmoid()?;
        let z = gates.narrow(1, self.mem_channels, self.mem_channels)?.sigmoid()?;

        let rh = r.mul(&match_dtype(&h_in, r.dtype())?)?;
        let cand_in = Tensor::cat(&[match_dtype(&feat_proj, rh.dtype())?, rh], 1)?;
        let h_cand = self.cand_conv.forward(&cand_in)?.tanh()?;

        let z_c = match_dtype(&z, h_cand.dtype())?;
        let h_in_c = match_dtype(&h_in, h_cand.dtype())?;
        let h_next = z_c.rsub_scalar(1.0)?.mul(&h_in_c)?.add(&z_c.mul(&h_cand)?)?;

        let h_norm = self.out_norm.forward(&h_next)?;
        let delta = self.fuse_out.forward(&h_norm)?;
        let feat_c = match_dtype(feat, delta.dtype())?;
        let feat_out = feat_c.add(&delta)?;
        Ok((feat_out, h_next))
    }
}

impl Module for SpatialMemoryCell {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("norm", &self.norm);
        f("proj_in", &self.proj_in);
        f("gates_conv", &self.gates_conv);
        f("cand_conv", &self.cand_conv);
        f("out_norm", &self.out_norm);
        f("fuse_out", &self.fuse_out);
    }
}
