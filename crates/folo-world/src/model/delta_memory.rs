//! Matrix-valued associative spatial bottleneck memory cell ([`DeltaMemoryCell`]), combining
//! Gated DeltaNet's strictly contractive rank-1 Householder erasure with Titans/MIRAS
//! surprise-driven test-time associative updates.
//!
//! Operates at the UNet or DiT bottleneck (`[B, C_mid, H_b, W_b]`) while maintaining a
//! resolution-independent matrix memory state `S_t` packed as `[B, C_mem, head_dim, 1]`
//! (`C_mem = num_heads * head_dim`) so [`crate::RolloutState`], [`crate::BatchedRolloutState`],
//! and [`folo_gpu::ForwardPlans::run_many`] work seamlessly and `wasm32`-cleanly.

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, with_autocast};
use folo_nn::{Conv2d, Conv2dConfig, Forward, GroupNorm, Linear, Module};

use super::memory::safe_gn_groups;
use super::{match_dtype, zero_conv2d};
use crate::config::MAX_MEMORY_CHANNELS;
use crate::error::{Result, WorldError};

/// Fast-head chrono timescale for retention decay `alpha = 1 - 1 / tau`.
const DELTA_FAST_TAU: f64 = 16.0;

/// Long-horizon head chrono timescale for retention decay `alpha = 1 - 1 / tau`.
const DELTA_SLOW_TAU: f64 = 256.0;

/// Single-head chrono timescale when `num_heads == 1`.
const DELTA_SINGLE_HEAD_TAU: f64 = 64.0;

/// Fast-head initial Householder write-rate logit (`sigmoid(-1.5) ≈ 0.18`).
const DELTA_FAST_BETA_BIAS: f32 = -1.5;

/// Slow-head initial Householder write-rate logit (`sigmoid(-2.5) ≈ 0.076`), keeping the
/// worst-case collinear transition eigenvalue `alpha * (1 - beta) >= 0.92` for clean BPTT
/// gradient flow across long distractor corridors.
const DELTA_SLOW_BETA_BIAS: f32 = -2.5;

/// Single-head initial Householder write-rate logit (`sigmoid(-2.0) ≈ 0.12`).
const DELTA_SINGLE_BETA_BIAS: f32 = -2.0;

/// L2-normalization floor preventing division by zero and preserving smooth finite gradients at `0`.
const L2_NORM_EPS: f32 = 1e-6;

/// Maximum total weight elements permitted in a single [`DeltaMemoryCell`].
const MAX_DELTA_CELL_WEIGHT_ELEMS: usize = 32_000_000;

/// Default multi-head partitioning for a [`DeltaMemoryCell`] of width `mem_channels`.
///
/// Guarantees `mem_channels % num_heads == 0` and `head_dim = mem_channels / num_heads >= 4`
/// for every valid `mem_channels` (multiples of 4 in `4..=512`).
pub const fn default_delta_heads(mem_channels: usize) -> usize {
    if mem_channels >= 128 && mem_channels.is_multiple_of(8) {
        8
    } else if mem_channels >= 16 && mem_channels.is_multiple_of(4) {
        4
    } else if mem_channels >= 8 && mem_channels.is_multiple_of(2) {
        2
    } else {
        1
    }
}

fn fill_chrono_gate_biases(alpha_dst: &mut [f32], beta_dst: &mut [f32]) {
    let h = alpha_dst.len();
    debug_assert_eq!(h, beta_dst.len());
    if h == 1 {
        alpha_dst[0] = (DELTA_SINGLE_HEAD_TAU - 1.0).ln() as f32;
        beta_dst[0] = DELTA_SINGLE_BETA_BIAS;
        return;
    }
    let ratio = DELTA_SLOW_TAU / DELTA_FAST_TAU;
    for i in 0..h {
        let frac = (i as f64) / ((h - 1) as f64);
        let tau = DELTA_FAST_TAU * ratio.powf(frac);
        alpha_dst[i] = (tau - 1.0).ln() as f32;
        beta_dst[i] = DELTA_FAST_BETA_BIAS + (DELTA_SLOW_BETA_BIAS - DELTA_FAST_BETA_BIAS) * (frac as f32);
    }
}

fn l2_normalize_dim2(x: &Tensor) -> Result<Tensor> {
    let norm = x.square()?.sum(2, true)?.add_scalar(L2_NORM_EPS)?.sqrt()?;
    Ok(x.div(&norm)?)
}

/// Matrix-valued Gated DeltaNet + Titans/MIRAS associative spatial bottleneck memory cell.
///
/// Given bottleneck features `feat [B, C_mid, H_b, W_b]` and previous associative matrix state
/// `s_prev [B, C_mem, d, 1]` (reshaped to `[B, H, d, d]` with `H * d = C_mem`):
///
/// 1. `feat_n = norm(feat)` (`GroupNorm`), `q, k_map, v_map = split(proj_qkv(feat_n))` (`Conv1x1`).
/// 2. Per-head spatial write attention `w = softmax(write_attn(feat_n), dim=HW)` pools
///    `k_raw = k_map @ w`, `v = v_map @ w` (`[B, H, d, 1]`); global-average-pooled `feat_n`
///    projects via `proj_gates` to chrono-initialized retention decay `alpha = sigmoid(w_alpha)`
///    and Householder write rate `beta = sigmoid(w_beta)` (`[B, H, 1, 1]`).
/// 3. In strict `F32` (never quantized under AMP `F16`):
///    - L2-normalize `k` and spatial queries `q` (`||k||_2 <= 1`, `||q||_2 <= 1`).
///    - Decay prior state `S_bar = alpha * S_{t-1}`.
///    - Compute associative prediction error ("surprise"): `e_t = v_t - S_bar k_t`.
///    - Apply exact **rank-1 Householder erasure + write**:
///      `S_t = S_bar + beta_t * e_t k_t^T = alpha_t * S_{t-1}(I - beta_t k_t k_t^T) + beta_t * v_t k_t^T`,
///      whose transition operator has spectral norm `<= alpha_t < 1` so `S_t` stays strictly
///      contractive over arbitrarily long rollouts while cleanly overwriting stale key bindings
///      without disturbing orthogonal keys.
///    - Read spatially across every bottleneck cell: `o_t = S_t q_t` (`[B, H, d, H_b * W_b]`).
/// 4. Inject via `feat_out = feat + fuse_out(out_norm(o_t))` with a **zero-initialized**
///    `Conv1x1` `fuse_out` so step-0 behavior is an exact identity residual.
pub struct DeltaMemoryCell {
    /// Pre-projection group normalization stabilizing bottleneck residual inputs.
    pub norm: GroupNorm,
    /// Joint spatial query, key, and value projection (`Conv1x1: C_mid -> 3 * C_mem`).
    pub proj_qkv: Conv2d,
    /// Bias-free per-head spatial salience pooling projection (`Conv1x1: C_mid -> H_heads`).
    pub write_attn: Conv2d,
    /// Per-head retention decay (`alpha`) and Householder write-rate (`beta`) gate projection
    /// (`Linear: C_mid -> 2 * H_heads`).
    pub proj_gates: Linear,
    /// Group normalization applied to retrieved spatial features `o_t` before `fuse_out`.
    pub out_norm: GroupNorm,
    /// Zero-initialized residual fusion projection back into bottleneck space
    /// (`Conv1x1: C_mem -> C_mid`).
    pub fuse_out: Conv2d,
    in_channels: usize,
    mem_channels: usize,
    num_heads: usize,
    head_dim: usize,
}

impl DeltaMemoryCell {
    /// Construct a [`DeltaMemoryCell`] with [`default_delta_heads`] heads bridging bottleneck
    /// width `in_channels` and associative memory width `mem_channels`.
    pub fn new(in_channels: usize, mem_channels: usize, rng: &mut Rng) -> Result<Self> {
        let num_heads = default_delta_heads(mem_channels);
        Self::new_with_heads(in_channels, mem_channels, num_heads, rng)
    }

    /// Construct a [`DeltaMemoryCell`] with an explicit head count `num_heads` dividing
    /// `mem_channels` (`head_dim = mem_channels / num_heads >= 2`).
    pub fn new_with_heads(
        in_channels: usize,
        mem_channels: usize,
        num_heads: usize,
        rng: &mut Rng,
    ) -> Result<Self> {
        if in_channels == 0 || mem_channels == 0 {
            return Err(WorldError::Invalid(format!(
                "DeltaMemoryCell: in_channels ({in_channels}) and mem_channels ({mem_channels}) must be > 0"
            )));
        }
        if mem_channels > MAX_MEMORY_CHANNELS {
            return Err(WorldError::Invalid(format!(
                "DeltaMemoryCell: mem_channels ({mem_channels}) exceeds maximum {MAX_MEMORY_CHANNELS}"
            )));
        }
        if num_heads == 0 || !mem_channels.is_multiple_of(num_heads) {
            return Err(WorldError::Invalid(format!(
                "DeltaMemoryCell: mem_channels ({mem_channels}) must be divisible by num_heads ({num_heads})"
            )));
        }
        let head_dim = mem_channels / num_heads;
        if head_dim < 2 {
            return Err(WorldError::Invalid(format!(
                "DeltaMemoryCell: head_dim ({head_dim} = {mem_channels} / {num_heads}) must be >= 2"
            )));
        }
        let three_mem = mem_channels
            .checked_mul(3)
            .ok_or_else(|| WorldError::Invalid("DeltaMemoryCell: mem_channels overflow".into()))?;
        let two_heads = num_heads
            .checked_mul(2)
            .ok_or_else(|| WorldError::Invalid("DeltaMemoryCell: num_heads overflow".into()))?;
        let total_weight_elems = in_channels
            .checked_mul(three_mem)
            .and_then(|qkv| qkv.checked_add(in_channels.checked_mul(num_heads)?))
            .and_then(|s| s.checked_add(in_channels.checked_mul(two_heads)?))
            .and_then(|s| s.checked_add(in_channels.checked_mul(mem_channels)?))
            .ok_or_else(|| {
                WorldError::Invalid(format!(
                    "DeltaMemoryCell: weight element count overflow for in_channels={in_channels}, mem_channels={mem_channels}"
                ))
            })?;
        if total_weight_elems > MAX_DELTA_CELL_WEIGHT_ELEMS {
            return Err(WorldError::Invalid(format!(
                "DeltaMemoryCell: weight element count {total_weight_elems} exceeds maximum {MAX_DELTA_CELL_WEIGHT_ELEMS}"
            )));
        }

        let norm = GroupNorm::new(safe_gn_groups(in_channels), in_channels)?;
        let proj_qkv = Conv2d::try_new(Conv2dConfig::new(in_channels, three_mem, 1).padding(0), rng)?;
        // Bias-free so softmax over spatial locations has no shift-invariant dead bias parameter.
        let write_attn =
            Conv2d::try_new(Conv2dConfig::new(in_channels, num_heads, 1).padding(0).bias(false), rng)?;

        // Small initial gate weights keep initial retention close to the chrono-initialized alpha
        // biases and conservative beta write rates so BPTT gradients flow over long horizons.
        let gate_std = 0.05f32 / (in_channels as f32).sqrt();
        let gate_w = Tensor::randn([two_heads, in_channels], 0.0, gate_std, rng).requires_grad_();
        let mut gate_b = vec![0.0f32; two_heads];
        let (alpha_b, beta_b) = gate_b.split_at_mut(num_heads);
        fill_chrono_gate_biases(alpha_b, beta_b);
        let proj_gates =
            Linear::from_tensors(gate_w, Some(Tensor::from_vec(gate_b, [two_heads])?.requires_grad_()))?;

        let out_norm = GroupNorm::new(safe_gn_groups(mem_channels), mem_channels)?;
        let fuse_out = zero_conv2d(Conv2dConfig::new(mem_channels, in_channels, 1).padding(0))?;

        Ok(Self {
            norm,
            proj_qkv,
            write_attn,
            proj_gates,
            out_norm,
            fuse_out,
            in_channels,
            mem_channels,
            num_heads,
            head_dim,
        })
    }

    /// Bottleneck feature channel count (`C_mid`).
    pub const fn in_channels(&self) -> usize {
        self.in_channels
    }

    /// Associative memory channel width (`C_mem = num_heads * head_dim`).
    pub const fn mem_channels(&self) -> usize {
        self.mem_channels
    }

    /// Number of independent associative memory heads (`H`).
    pub const fn num_heads(&self) -> usize {
        self.num_heads
    }

    /// Per-head key and value dimension (`d_k = d_v = mem_channels / num_heads`).
    pub const fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Packed 4-D tensor shape `[batch, C_mem, head_dim, 1]` for [`crate::WorldModel::memory_shape`].
    pub const fn state_shape(&self, batch: usize) -> [usize; 4] {
        [batch, self.mem_channels, self.head_dim, 1]
    }

    /// Update the associative matrix memory `s_prev` (`[B, C_mem, head_dim, 1]`) and inject the
    /// retrieved spatial readout residually into `feat` (`[B, C_mid, H_b, W_b]`).
    ///
    /// Returns `(feat_out [B, C_mid, H_b, W_b], s_next [B, C_mem, head_dim, 1])` where `s_next`
    /// is always computed and carried in strict `F32`.
    pub fn forward(&self, feat: &Tensor, s_prev: &Tensor) -> Result<(Tensor, Tensor)> {
        self.forward_opt(feat, Some(s_prev))
    }

    /// Update the associative matrix memory with an optional incoming state `s_prev` (zero-filled
    /// in `F32` when `None`).
    pub fn forward_opt(&self, feat: &Tensor, s_prev: Option<&Tensor>) -> Result<(Tensor, Tensor)> {
        let (b, c_in, h, w) = feat.dims4().map_err(|_| {
            WorldError::Invalid(format!(
                "DeltaMemoryCell: feat must be [B, {}, H_b, W_b], got {:?}",
                self.in_channels,
                feat.dims()
            ))
        })?;
        if c_in != self.in_channels {
            return Err(WorldError::Invalid(format!(
                "DeltaMemoryCell: feat channels {c_in} != expected {}",
                self.in_channels
            )));
        }
        let expected_s = self.state_shape(b);
        let owned_s0;
        let s_prev_ref = match s_prev {
            Some(sp) => {
                if sp.dims() != expected_s {
                    return Err(WorldError::Invalid(format!(
                        "DeltaMemoryCell: state shape {:?} does not match expected {expected_s:?}",
                        sp.dims()
                    )));
                }
                if sp.device() != feat.device() {
                    return Err(WorldError::Invalid(format!(
                        "DeltaMemoryCell: state device {:?} does not match feat device {:?}",
                        sp.device(),
                        feat.device()
                    )));
                }
                sp
            }
            None => {
                owned_s0 = Tensor::zeros_with(expected_s, DType::F32, feat.device())?;
                &owned_s0
            }
        };

        let feat_norm = self.norm.forward(feat)?;
        let qkv = self.proj_qkv.forward(&feat_norm)?;
        let comp_dt = qkv.dtype();
        let write_logits = self.write_attn.forward(&feat_norm)?;
        let gate_pool = feat_norm.mean([2, 3], false)?;
        let gate_logits = self.proj_gates.forward(&gate_pool)?;

        let n = h * w;
        let h_heads = self.num_heads;
        let d = self.head_dim;
        let c_mem = self.mem_channels;

        // Strictly execute key/query L2 normalization, gate sigmoids, rank-1 Householder erasure,
        // surprise write, and associative readout in F32 so AMP/F16 never breaks contractivity.
        let (o_f32, s_next_4d) = with_autocast(false, || -> Result<(Tensor, Tensor)> {
            let qkv_f32 = match_dtype(&qkv, DType::F32)?;
            let write_f32 = match_dtype(&write_logits, DType::F32)?;
            let gates_f32 = match_dtype(&gate_logits, DType::F32)?;
            let s_prev_f32 = match_dtype(s_prev_ref, DType::F32)?;

            let q_raw = qkv_f32.narrow(1, 0, c_mem)?.contiguous()?.reshape([b, h_heads, d, n])?;
            let k_raw = qkv_f32.narrow(1, c_mem, c_mem)?.contiguous()?.reshape([b, h_heads, d, n])?;
            let v_raw = qkv_f32.narrow(1, 2 * c_mem, c_mem)?.contiguous()?.reshape([b, h_heads, d, n])?;

            let attn_w = write_f32.contiguous()?.reshape([b, h_heads, n, 1])?.softmax(2)?;
            let k_pooled = k_raw.matmul(&attn_w)?;
            let v_pooled = v_raw.matmul(&attn_w)?;

            let k = l2_normalize_dim2(&k_pooled)?;
            let q = l2_normalize_dim2(&q_raw)?;

            let alpha =
                gates_f32.narrow(1, 0, h_heads)?.contiguous()?.sigmoid()?.reshape([b, h_heads, 1, 1])?;
            let beta = gates_f32
                .narrow(1, h_heads, h_heads)?
                .contiguous()?
                .sigmoid()?
                .reshape([b, h_heads, 1, 1])?;

            let s_prev_mat = s_prev_f32.contiguous()?.reshape([b, h_heads, d, d])?;
            let s_decayed = s_prev_mat.mul(&alpha)?;
            // Associative prediction error ("surprise"): e_t = v_t - (alpha_t * S_{t-1}) k_t.
            let v_pred = s_decayed.matmul(&k)?;
            let surprise = v_pooled.sub(&v_pred)?;
            // Rank-1 Householder erasure + surprise write:
            // S_t = alpha_t * S_{t-1} (I - beta_t k_t k_t^T) + beta_t * v_t k_t^T.
            let k_t = k.reshape([b, h_heads, 1, d])?;
            let write_mat = surprise.mul(&beta)?.matmul(&k_t)?;
            let s_next_mat = s_decayed.add(&write_mat)?;

            // Spatial associative retrieval across all N = H_b * W_b bottleneck positions.
            let o_f32 = s_next_mat.matmul(&q)?.reshape([b, c_mem, h, w])?;
            let s_next_4d = s_next_mat.reshape([b, c_mem, d, 1])?;
            Ok((o_f32, s_next_4d))
        })?;

        let o_comp = match_dtype(&o_f32, comp_dt)?;
        let o_norm = self.out_norm.forward(&o_comp)?;
        let feat_c = match_dtype(feat, o_norm.dtype())?;
        let fuse_p = self.fuse_out.config().params();
        let feat_out =
            o_norm.conv2d_add(&self.fuse_out.weight, self.fuse_out.bias.as_ref(), &feat_c, &fuse_p)?;
        Ok((feat_out, s_next_4d))
    }
}

impl Module for DeltaMemoryCell {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("norm", &self.norm);
        f("proj_qkv", &self.proj_qkv);
        f("write_attn", &self.write_attn);
        f("proj_gates", &self.proj_gates);
        f("out_norm", &self.out_norm);
        f("fuse_out", &self.fuse_out);
    }
}
