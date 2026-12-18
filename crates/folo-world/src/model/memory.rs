//! Device-resident recurrent spatial bottleneck memory cell ([`SpatialMemoryCell`], ConvGRU).
//!
//! Operates at the UNet bottleneck resolution (`[B, C_mem, H/8, W/8]`), enabling long-horizon
//! persistence (off-screen state, destroyed objects, delayed cues) well beyond the fixed `context_len`
//! frame window while staying `wasm32`-clean and recordable under [`folo_gpu::ForwardPlans::run_many`].

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, UnaryOp};
use folo_nn::{Conv2d, Conv2dConfig, Forward, GroupNorm, Module};

use super::{match_dtype, zero_conv2d};
use crate::config::MAX_MEMORY_CHANNELS;
use crate::error::{Result, WorldError};

/// Initial update-gate bias for the legacy ConvGRU cell (`sigmoid(-1.5) ≈ 0.18`), favouring state
/// retention across early BPTT unroll steps so gradients propagate cleanly over short horizons.
const INITIAL_UPDATE_BIAS: f32 = -1.5;

/// Minimum horizon (in steps) supported by multi-timescale chrono-initialization (`tau_c >= 4`).
const MIN_CHRONO_HORIZON_STEPS: usize = 4;

/// Upper bound of the fast-lane chrono timescale `[4, 24]` when `max_horizon_steps > 0`.
const FAST_LANE_MAX_TAU: f64 = 24.0;

/// Maximum total weight elements permitted in a single [`SpatialMemoryCell`] (prevents allocation
/// overflow on `wasm32` and runaway host allocations from untrusted dimensions).
const MAX_MEMORY_CELL_WEIGHT_ELEMS: usize = 32_000_000;

/// Gated 2-D convolutional GRU cell ([`SpatialMemoryCell`]) attached at `FlowWorldModel`'s bottleneck.
///
/// Given bottleneck features `feat [B, C_mid, H_b, W_b]`, previous spatial memory state
/// `h_prev [B, C_mem, H_b, W_b]`, and an optional external write gate `write_gate`
/// (`[B, 1, H_b, W_b]` or `[B, C_mem, H_b, W_b]` in `[0, 1]`):
///
/// 1. `feat_proj = proj_in(norm(feat))` (`GroupNorm` + `Conv1x1: C_mid -> C_mem`)
/// 2. `[r, z] = sigmoid(gates_conv(cat([feat_proj, h_prev], 1)))` (`Conv3x3: 2 * C_mem -> 2 * C_mem`)
/// 3. `h_cand = tanh(cand_conv(cat([feat_proj, r * h_prev], 1)))` (`Conv3x3: 2 * C_mem -> C_mem`)
/// 4. `z_eff = z * write_gate` (or `z` when `write_gate` is `None`)
/// 5. `h_next = (1 - z_eff) * h_prev + z_eff * h_cand` (computed and carried in strict `F32` when
///    `max_horizon_steps > 0` so long-horizon gates never quantize to `0` in `F16`)
/// 6. `feat_out = feat + fuse_out(out_norm(h_next))` (zero-initialised `Conv1x1: C_mem -> C_mid` residual injection)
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
    max_horizon_steps: usize,
}

pub(super) fn safe_gn_groups(channels: usize) -> usize {
    [8, 4, 2, 1].into_iter().find(|&g| channels.is_multiple_of(g) && channels / g >= 4).unwrap_or(1)
}

fn chrono_update_bias(tau: f64) -> f32 {
    -((tau - 1.0).ln()) as f32
}

fn fill_chrono_update_biases(dst: &mut [f32], max_horizon_steps: usize) {
    let n = dst.len();
    let fast_n = n / 2;
    let slow_n = n - fast_n;
    let hi = max_horizon_steps as f64;
    let mid = FAST_LANE_MAX_TAU.min(hi);
    let lo = MIN_CHRONO_HORIZON_STEPS as f64;
    for (i, slot) in dst[..fast_n].iter_mut().enumerate() {
        let frac = if fast_n <= 1 { 0.5 } else { i as f64 / (fast_n - 1) as f64 };
        let tau = lo * (mid / lo).powf(frac);
        *slot = chrono_update_bias(tau);
    }
    for (j, slot) in dst[fast_n..].iter_mut().enumerate() {
        let frac = if slow_n <= 1 { 1.0 } else { j as f64 / (slow_n - 1) as f64 };
        let tau = mid * (hi / mid).powf(frac);
        *slot = chrono_update_bias(tau);
    }
}

impl SpatialMemoryCell {
    /// Construct a legacy [`SpatialMemoryCell`] (`max_horizon_steps = 0`, uniform `-1.5` update bias)
    /// bridging bottleneck width `in_channels` and recurrent memory width `mem_channels`.
    pub fn new(in_channels: usize, mem_channels: usize, rng: &mut Rng) -> Result<Self> {
        Self::new_with_horizon(in_channels, mem_channels, 0, rng)
    }

    /// Construct a [`SpatialMemoryCell`] with optional multi-timescale chrono-initialization and
    /// strict `F32` recurrent state carry (`max_horizon_steps > 0`).
    ///
    /// - `max_horizon_steps == 0`: bit-identical to [`Self::new`] (uniform `-1.5` update bias).
    /// - `max_horizon_steps >= 4`: log-uniformly initializes the first half of `gates_conv`'s update
    ///   biases across fast timescales `tau_c in [4, min(24, max_horizon_steps)]` and the second half
    ///   across slow timescales `tau_c in [min(24, max_horizon_steps), max_horizon_steps]` using
    ///   `b_c = -ln(tau_c - 1)`, and executes the recurrent state carry in strict `F32`.
    pub fn new_with_horizon(
        in_channels: usize,
        mem_channels: usize,
        max_horizon_steps: usize,
        rng: &mut Rng,
    ) -> Result<Self> {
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
        if max_horizon_steps > 0 && max_horizon_steps < MIN_CHRONO_HORIZON_STEPS {
            return Err(WorldError::Invalid(format!(
                "SpatialMemoryCell: max_horizon_steps ({max_horizon_steps}) must be 0 or >= {MIN_CHRONO_HORIZON_STEPS}"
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
        if max_horizon_steps > 0 {
            fill_chrono_update_biases(&mut gates_bias[mem_channels..], max_horizon_steps);
        } else {
            for b in &mut gates_bias[mem_channels..] {
                *b = INITIAL_UPDATE_BIAS;
            }
        }
        let gates_conv = Conv2d::from_tensors(
            gates_cfg,
            gates_init.weight,
            Some(Tensor::from_vec(gates_bias, [two_mem])?.requires_grad_()),
        )?;
        let cand_conv = Conv2d::try_new(Conv2dConfig::new(two_mem, mem_channels, 3).padding(1), rng)?;
        let out_norm = GroupNorm::new(safe_gn_groups(mem_channels), mem_channels)?;
        // Zero-initialise residual injection so step-0 behaviour matches the stateless baseline.
        let fuse_out = zero_conv2d(Conv2dConfig::new(mem_channels, in_channels, 1).padding(0))?;
        Ok(Self {
            norm,
            proj_in,
            gates_conv,
            cand_conv,
            out_norm,
            fuse_out,
            in_channels,
            mem_channels,
            max_horizon_steps,
        })
    }

    /// Bottleneck feature channel count (`C_mid`).
    pub const fn in_channels(&self) -> usize {
        self.in_channels
    }

    /// Recurrent spatial memory channel count (`C_mem`).
    pub const fn mem_channels(&self) -> usize {
        self.mem_channels
    }

    /// Configured multi-timescale chrono horizon in steps (`0` = legacy single-timescale cell).
    pub const fn max_horizon_steps(&self) -> usize {
        self.max_horizon_steps
    }

    /// Update the recurrent spatial memory state and inject it residually into `feat`.
    ///
    /// Returns `(feat_out [B, C_mid, H_b, W_b], h_next [B, C_mem, H_b, W_b])`.
    pub fn forward(&self, feat: &Tensor, h_prev: &Tensor) -> Result<(Tensor, Tensor)> {
        self.forward_gated(feat, Some(h_prev), None)
    }

    /// Update the recurrent spatial memory state with optional initial state `h_prev` (zero-filled
    /// when `None`) and optional external per-cell/per-channel `write_gate` (`[B, 1, H_b, W_b]` or
    /// `[B, C_mem, H_b, W_b]` in `[0, 1]`) modulating `z_eff = z * write_gate`.
    ///
    /// When `self.max_horizon_steps > 0`, the recurrent carry `h_next = (1 - z_eff) * h_prev + z_eff * h_cand`
    /// runs and stays in strict `F32` while `out_norm` / `fuse_out` run in the compute dtype, avoiding
    /// `F16` quantization of slow update gates across hundreds of frames.
    pub fn forward_gated(
        &self,
        feat: &Tensor,
        h_prev: Option<&Tensor>,
        write_gate: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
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
        let owned_h0;
        let h_prev_ref = match h_prev {
            Some(hp) => {
                let (bh, c_mem, hh, wh) = hp.dims4().map_err(|_| {
                    WorldError::Invalid(format!(
                        "SpatialMemoryCell: h_prev must be [{b}, {}, {h}, {w}], got {:?}",
                        self.mem_channels,
                        hp.dims()
                    ))
                })?;
                if (bh, c_mem, hh, wh) != (b, self.mem_channels, h, w) {
                    return Err(WorldError::Invalid(format!(
                        "SpatialMemoryCell: h_prev shape [{bh}, {c_mem}, {hh}, {wh}] does not match expected [{b}, {}, {h}, {w}]",
                        self.mem_channels
                    )));
                }
                if hp.device() != feat.device() {
                    return Err(WorldError::Invalid(format!(
                        "SpatialMemoryCell: h_prev device {:?} does not match feat device {:?}",
                        hp.device(),
                        feat.device()
                    )));
                }
                hp
            }
            None => {
                let init_dt = if self.max_horizon_steps > 0 { DType::F32 } else { feat.dtype() };
                owned_h0 = Tensor::zeros_with([b, self.mem_channels, h, w], init_dt, feat.device())?;
                &owned_h0
            }
        };
        if let Some(wg) = write_gate {
            let (bw, cw, hw, ww) = wg.dims4().map_err(|_| {
                WorldError::Invalid(format!(
                    "SpatialMemoryCell: write_gate must be [{b}, 1|{}, {h}, {w}], got {:?}",
                    self.mem_channels,
                    wg.dims()
                ))
            })?;
            if (bw, hw, ww) != (b, h, w) || (cw != 1 && cw != self.mem_channels) {
                return Err(WorldError::Invalid(format!(
                    "SpatialMemoryCell: write_gate shape [{bw}, {cw}, {hw}, {ww}] does not match expected [{b}, 1|{}, {h}, {w}]",
                    self.mem_channels
                )));
            }
            if wg.device() != feat.device() {
                return Err(WorldError::Invalid(format!(
                    "SpatialMemoryCell: write_gate device {:?} does not match feat device {:?}",
                    wg.device(),
                    feat.device()
                )));
            }
        }

        let feat_norm = self.norm.forward(feat)?;
        let feat_proj = self.proj_in.forward(&feat_norm)?;
        let comp_dt = feat_proj.dtype();
        let h_in = match_dtype(h_prev_ref, comp_dt)?;
        let is_gpu = feat.device().is_gpu();
        // Gate zero-copy `conv2d_act_cat` + fused activation on GPU: on CPU, `conv2d_act_cat`
        // dispatches Winograd / fused epilogue only under `no_grad()`, breaking bit-exact parity
        // with grad-enabled CPU passes across CPU ISAs.
        let (z_f32_opt, z_raw_opt, h_cand) = if is_gpu {
            let gates_p = self.gates_conv.config().params();
            if self.max_horizon_steps > 0 {
                // Keep update-gate logits in F32 before sigmoid so tiny slow-lane rates
                // (e.g. logit <= -20 or huge chrono horizons) never underflow to exact 0.0 in F16.
                let gates = Tensor::conv2d_act_cat(
                    &[&feat_proj, &h_in],
                    &self.gates_conv.weight,
                    self.gates_conv.bias.as_ref(),
                    &gates_p,
                    None,
                )?;
                let r = gates.narrow(1, 0, self.mem_channels)?.sigmoid()?;
                let z_f32 = match_dtype(&gates.narrow(1, self.mem_channels, self.mem_channels)?, DType::F32)?
                    .sigmoid()?;
                let h_in_r = match_dtype(&h_in, r.dtype())?;
                let rh = r.mul(&h_in_r)?;
                let feat_proj_c = match_dtype(&feat_proj, rh.dtype())?;
                let cand_p = self.cand_conv.config().params();
                let h_cand = Tensor::conv2d_act_cat(
                    &[&feat_proj_c, &rh],
                    &self.cand_conv.weight,
                    self.cand_conv.bias.as_ref(),
                    &cand_p,
                    Some(UnaryOp::Tanh),
                )?;
                (Some(z_f32), None, h_cand)
            } else {
                let gates = Tensor::conv2d_act_cat(
                    &[&feat_proj, &h_in],
                    &self.gates_conv.weight,
                    self.gates_conv.bias.as_ref(),
                    &gates_p,
                    Some(UnaryOp::Sigmoid),
                )?;
                let r = gates.narrow(1, 0, self.mem_channels)?;
                let z = gates.narrow(1, self.mem_channels, self.mem_channels)?;
                let h_in_r = match_dtype(&h_in, r.dtype())?;
                let rh = r.mul(&h_in_r)?;
                let feat_proj_c = match_dtype(&feat_proj, rh.dtype())?;
                let cand_p = self.cand_conv.config().params();
                let h_cand = Tensor::conv2d_act_cat(
                    &[&feat_proj_c, &rh],
                    &self.cand_conv.weight,
                    self.cand_conv.bias.as_ref(),
                    &cand_p,
                    Some(UnaryOp::Tanh),
                )?;
                (None, Some(z), h_cand)
            }
        } else {
            let gate_in = Tensor::cat(&[feat_proj.clone(), h_in.clone()], 1)?;
            let gates = self.gates_conv.forward(&gate_in)?;
            let r = gates.narrow(1, 0, self.mem_channels)?.sigmoid()?;
            let z_logits = gates.narrow(1, self.mem_channels, self.mem_channels)?;
            let (z_f32_opt, z_raw_opt) = if self.max_horizon_steps > 0 {
                (Some(match_dtype(&z_logits, DType::F32)?.sigmoid()?), None)
            } else {
                (None, Some(z_logits.sigmoid()?))
            };
            let rh = r.mul(&match_dtype(&h_in, r.dtype())?)?;
            let cand_in = Tensor::cat(&[match_dtype(&feat_proj, rh.dtype())?, rh], 1)?;
            let h_cand = self.cand_conv.forward(&cand_in)?.tanh()?;
            (z_f32_opt, z_raw_opt, h_cand)
        };

        // Algebraically identical to `(1 - z_eff) * h_prev + z_eff * h_cand`: during GPU `no_grad`
        // inference use `h_prev + z_eff * (h_cand - h_prev)` to eliminate the `1 - z_eff` dispatch,
        // while keeping the exact grad-invariant formula on CPU and when autograd is enabled.
        let (h_next, h_for_norm) = if self.max_horizon_steps > 0 {
            let z_f32 = z_f32_opt.expect("chrono z_f32");
            let z_eff = match write_gate {
                Some(wg) => z_f32.mul(&match_dtype(wg, DType::F32)?)?,
                None => z_f32,
            };
            let h_prev_f32 = match_dtype(h_prev_ref, DType::F32)?;
            let h_cand_f32 = match_dtype(&h_cand, DType::F32)?;
            let h_next = if !is_gpu || folo_core::is_grad_enabled() {
                z_eff.rsub_scalar(1.0)?.mul(&h_prev_f32)?.add(&z_eff.mul(&h_cand_f32)?)?
            } else {
                h_prev_f32.add(&z_eff.mul(&h_cand_f32.sub(&h_prev_f32)?)?)?
            };
            let h_for_norm = match_dtype(&h_next, comp_dt)?;
            (h_next, h_for_norm)
        } else {
            let z = z_raw_opt.expect("legacy z");
            let z_c = match_dtype(&z, h_cand.dtype())?;
            let z_eff = match write_gate {
                Some(wg) => z_c.mul(&match_dtype(wg, h_cand.dtype())?)?,
                None => z_c,
            };
            let h_in_c = match_dtype(&h_in, h_cand.dtype())?;
            let h_next = if !is_gpu || folo_core::is_grad_enabled() {
                z_eff.rsub_scalar(1.0)?.mul(&h_in_c)?.add(&z_eff.mul(&h_cand)?)?
            } else {
                h_in_c.add(&z_eff.mul(&h_cand.sub(&h_in_c)?)?)?
            };
            let h_for_norm = h_next.clone();
            (h_next, h_for_norm)
        };

        let h_norm = self.out_norm.forward(&h_for_norm)?;
        let feat_c = match_dtype(feat, h_norm.dtype())?;
        let fuse_p = self.fuse_out.config().params();
        let feat_out =
            h_norm.conv2d_add(&self.fuse_out.weight, self.fuse_out.bias.as_ref(), &feat_c, &fuse_p)?;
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

#[cfg(test)]
mod tests {
    use folo_core::rng::Rng;
    use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
    use folo_nn::{Forward, Module};

    use super::{SpatialMemoryCell, match_dtype};
    use crate::codec::{copy_module_weights, move_module_to, tensor_to_cpu_f32};

    fn assert_close(got: &Tensor, want: &Tensor, tol: f32, label: &str) {
        assert_eq!(got.dims(), want.dims(), "{label}: shape mismatch");
        for (i, (a, b)) in
            tensor_to_cpu_f32(got).unwrap().into_iter().zip(tensor_to_cpu_f32(want).unwrap()).enumerate()
        {
            assert!((a - b).abs() <= tol + tol * b.abs(), "{label}[{i}]: {a} vs {b} (tol={tol})");
        }
    }

    fn clone_cell_to(src: &SpatialMemoryCell, dev: Device, dt: DType) -> SpatialMemoryCell {
        let mut dst =
            SpatialMemoryCell::new(src.in_channels(), src.mem_channels(), &mut Rng::seed(0)).unwrap();
        copy_module_weights(&dst, src).unwrap();
        move_module_to(&mut dst, dt, dev).unwrap();
        dst
    }

    fn ref_memory_forward(cell: &SpatialMemoryCell, feat: &Tensor, h_prev: &Tensor) -> (Tensor, Tensor) {
        let fp = cell.proj_in.forward(&cell.norm.forward(feat).unwrap()).unwrap();
        let hi = match_dtype(h_prev, fp.dtype()).unwrap();
        let gates = cell.gates_conv.forward(&Tensor::cat(&[fp.clone(), hi.clone()], 1).unwrap()).unwrap();
        let c = cell.mem_channels();
        let (r, z) = (
            gates.narrow(1, 0, c).unwrap().sigmoid().unwrap(),
            gates.narrow(1, c, c).unwrap().sigmoid().unwrap(),
        );
        let rh = r.mul(&match_dtype(&hi, r.dtype()).unwrap()).unwrap();
        let hc = cell
            .cand_conv
            .forward(&Tensor::cat(&[match_dtype(&fp, rh.dtype()).unwrap(), rh], 1).unwrap())
            .unwrap()
            .tanh()
            .unwrap();
        let (zc, hic) = (match_dtype(&z, hc.dtype()).unwrap(), match_dtype(&hi, hc.dtype()).unwrap());
        let hn = zc.rsub_scalar(1.0).unwrap().mul(&hic).unwrap().add(&zc.mul(&hc).unwrap()).unwrap();
        let delta = cell.fuse_out.forward(&cell.out_norm.forward(&hn).unwrap()).unwrap();
        (match_dtype(feat, delta.dtype()).unwrap().add(&delta).unwrap(), hn)
    }

    #[test]
    fn spatial_memory_cell_fused_parity_cpu_gpu_f16_amp_and_trace() {
        let mut rng = Rng::seed(1501);
        let cell_cpu = SpatialMemoryCell::new(16, 8, &mut rng).unwrap();
        {
            let _ng = no_grad();
            cell_cpu
                .fuse_out
                .weight
                .copy_from(&Tensor::randn(cell_cpu.fuse_out.weight.dims(), 0.0, 0.3, &mut rng))
                .unwrap();
            if let Some(ref b) = cell_cpu.fuse_out.bias {
                b.copy_from(&Tensor::randn(b.dims(), 0.0, 0.2, &mut rng)).unwrap();
            }
        }

        // 1. CPU grad vs no_grad vs unfused reference bit-exact parity (B=1 & B=2).
        for batch in [1usize, 2] {
            let (feat, h0) = (
                Tensor::randn([batch, 16, 4, 4], 0.0, 0.5, &mut rng),
                Tensor::randn([batch, 8, 4, 4], 0.0, 0.5, &mut rng),
            );
            let (y_grad, h_grad) = cell_cpu.forward(&feat, &h0).unwrap();
            let _ng = no_grad();
            let (y_got, h_got) = cell_cpu.forward(&feat, &h0).unwrap();
            let (y_ref, h_ref) = ref_memory_forward(&cell_cpu, &feat, &h0);
            for (g, w) in [(&y_grad, &y_got), (&h_grad, &h_got), (&y_got, &y_ref), (&h_got, &h_ref)] {
                assert_eq!(g.dims(), w.dims(), "B={batch} shape");
                let bits = |t: &Tensor| {
                    tensor_to_cpu_f32(t).unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>()
                };
                assert_eq!(bits(g), bits(w), "B={batch} not bit-identical");
            }
        }

        // 2. CPU 2-step BPTT autograd forward & backward parity.
        let (f1, f2, h0) = (
            Tensor::randn([2, 16, 4, 4], 0.0, 0.5, &mut rng),
            Tensor::randn([2, 16, 4, 4], 0.0, 0.5, &mut rng),
            Tensor::randn([2, 8, 4, 4], 0.0, 0.5, &mut rng),
        );
        let (wy, wh) = (
            Tensor::randn([2, 16, 4, 4], 0.0, 0.3, &mut rng),
            Tensor::randn([2, 8, 4, 4], 0.0, 0.3, &mut rng),
        );
        let run_bptt = |step: &dyn Fn(&Tensor, &Tensor) -> (Tensor, Tensor),
                        a: &Tensor,
                        b: &Tensor,
                        h: &Tensor,
                        wy: &Tensor,
                        wh: &Tensor| {
            let (la, lb, lh) =
                (a.detach().requires_grad_(), b.detach().requires_grad_(), h.detach().requires_grad_());
            let (y1, h1) = step(&la, &lh);
            let (y2, h2) = step(&lb, &h1);
            let loss = y1
                .mul(wy)
                .unwrap()
                .mean_all()
                .unwrap()
                .add(&y2.mul(wy).unwrap().mean_all().unwrap())
                .unwrap()
                .add(&h2.mul(wh).unwrap().mean_all().unwrap())
                .unwrap();
            (y1, h1, y2, h2, la, lh, loss.backward().unwrap())
        };
        let (_, _, y2_t, h2_t, f1_t, h0_t, g_t) =
            run_bptt(&|x, h| cell_cpu.forward(x, h).unwrap(), &f1, &f2, &h0, &wy, &wh);
        let (y1_r, h1_r, y2_r, h2_r, f1_r, h0_r, g_r) =
            run_bptt(&|x, h| ref_memory_forward(&cell_cpu, x, h), &f1, &f2, &h0, &wy, &wh);
        for (got, want, tag) in [
            (&y2_t, &y2_r, "cpu y2"),
            (&h2_t, &h2_r, "cpu h2"),
            (g_t.get(&f1_t).unwrap(), g_r.get(&f1_r).unwrap(), "cpu df1"),
            (g_t.get(&h0_t).unwrap(), g_r.get(&h0_r).unwrap(), "cpu dh0"),
        ] {
            assert_close(got, want, 1e-5, tag);
        }
        for (name, p) in cell_cpu.named_parameters() {
            assert_close(g_t.get(&p).unwrap(), g_r.get(&p).unwrap(), 1e-5, &format!("cpu grad {name}"));
        }

        // 3. GPU F32, GPU F16, AMP (GradScaler), and isolated GPU fusion trace.
        let Some(dev) = folo_gpu::GpuContext::shared().ok().and_then(|ctx| {
            (ctx.summary().device_type != "Cpu" || std::env::var("FOLO_GPU_TEST_SOFTWARE").is_ok())
                .then(|| folo_gpu::init().ok())
                .flatten()
        }) else {
            return;
        };
        let cell_gpu = clone_cell_to(&cell_cpu, dev, DType::F32);
        let (f1_g, f2_g, h0_g) =
            (f1.to_device(dev).unwrap(), f2.to_device(dev).unwrap(), h0.to_device(dev).unwrap());
        let (wy_g, wh_g) = (wy.to_device(dev).unwrap(), wh.to_device(dev).unwrap());

        // Trace GPU no_grad dispatches on a private GpuContext.
        let (pctx, pdev) = (folo_gpu::GpuContext::new().unwrap(), Device::Gpu(8));
        folo_gpu::register(pctx.clone(), pdev).unwrap();
        let cell_trace = clone_cell_to(&cell_cpu, pdev, DType::F32);
        let (f1_p, h0_p) = (f1.to_device(pdev).unwrap(), h0.to_device(pdev).unwrap());
        let (y1_ge, h1_ge, ops) = {
            let _ng = no_grad();
            let _ = cell_trace.forward(&f1_p, &h0_p).unwrap();
            pctx.trace_begin();
            let (y, h) = cell_trace.forward(&f1_p, &h0_p).unwrap();
            (y, h, pctx.trace_end())
        };
        assert!(!ops.is_empty());
        assert_close(&y1_ge, &y1_r, 3e-4, "gpu y1");
        assert_close(&h1_ge, &h1_r, 3e-4, "gpu h1");
        assert_eq!(ops.iter().filter(|o| o.name == "ew1" || o.name == "unary").count(), 0);
        if pctx.caps().max_storage_buffers >= folo_gpu::kernels::gemm_cat::CAT_STORAGE_BUFFERS {
            assert_eq!(ops.iter().filter(|o| o.name == "gemm_cat" || o.name == "coop_gemm_cat").count(), 2);
        }
        if pctx.caps().max_storage_buffers >= 5 {
            assert_eq!(
                ops.iter()
                    .filter(|o| matches!(o.name, "gemm_res" | "coop_gemm_res" | "conv_split_finish_res"))
                    .count(),
                1
            );
        }

        // GPU F32 2-step BPTT backward parity.
        let (_, _, y2_gt, h2_gt, f1_gt, h0_gt, g_gt) =
            run_bptt(&|x, h| cell_gpu.forward(x, h).unwrap(), &f1_g, &f2_g, &h0_g, &wy_g, &wh_g);
        assert_close(&y2_gt, &y2_r, 3e-4, "gpu train y2");
        assert_close(&h2_gt, &h2_r, 3e-4, "gpu train h2");
        assert_close(g_gt.get(&f1_gt).unwrap(), g_r.get(&f1_r).unwrap(), 6e-4, "gpu df1");
        assert_close(g_gt.get(&h0_gt).unwrap(), g_r.get(&h0_r).unwrap(), 6e-4, "gpu dh0");
        for ((name, pc), (_, pg)) in cell_cpu.named_parameters().into_iter().zip(cell_gpu.named_parameters())
        {
            assert_close(g_gt.get(&pg).unwrap(), g_r.get(&pc).unwrap(), 8e-4, &format!("gpu grad {name}"));
        }

        if folo_core::backend::computes_f16(dev) {
            let (f1_a, h0_a) = (
                f1_g.to_dtype(DType::F16).unwrap().detach().requires_grad_(),
                h0_g.to_dtype(DType::F16).unwrap().detach().requires_grad_(),
            );
            let (y1_a, h1_a) = with_autocast(true, || cell_gpu.forward(&f1_a, &h0_a).unwrap());
            assert_eq!((y1_a.dtype(), h1_a.dtype()), (DType::F16, DType::F16));
            assert_close(&y1_a, &y1_r, 3e-2, "amp y1");
            assert_close(&h1_a, &h1_r, 3e-2, "amp h1");
            let g_a = y1_a
                .to_dtype(DType::F32)
                .unwrap()
                .mul(&wy_g)
                .unwrap()
                .mean_all()
                .unwrap()
                .add(&h1_a.to_dtype(DType::F32).unwrap().mul(&wh_g).unwrap().mean_all().unwrap())
                .unwrap()
                .mul_scalar(65_536.0)
                .unwrap()
                .backward()
                .unwrap();
            for (name, p) in cell_gpu.named_parameters() {
                let g = g_a.get(&p).unwrap_or_else(|| panic!("amp missing grad {name}"));
                assert_eq!(g.dtype(), DType::F32);
                assert!(tensor_to_cpu_f32(g).unwrap().iter().all(|v| v.is_finite()));
            }

            let cell_f16 = clone_cell_to(&cell_cpu, dev, DType::F16);
            let _ng = no_grad();
            let (f1_f16, h0_f16) = (f1_g.to_dtype(DType::F16).unwrap(), h0_g.to_dtype(DType::F16).unwrap());
            for (f_in, h_in, y_ref_in, h_ref_in, tag) in [
                (
                    f1_f16.narrow(0, 0, 1).unwrap(),
                    h0_f16.narrow(0, 0, 1).unwrap(),
                    y1_r.narrow(0, 0, 1).unwrap(),
                    h1_r.narrow(0, 0, 1).unwrap(),
                    "f16 B=1",
                ),
                (f1_f16.clone(), h0_f16, y1_r.clone(), h1_r.clone(), "f16 B=2"),
                (f1_f16.clone(), h0_g.clone(), y1_r.clone(), h1_r.clone(), "f16 mixed-h"),
            ] {
                let (yf, hf) = cell_f16.forward(&f_in, &h_in).unwrap();
                assert_eq!((yf.dtype(), hf.dtype()), (DType::F16, DType::F16), "{tag}");
                assert_close(&yf, &y_ref_in, 3e-2, tag);
                assert_close(&hf, &h_ref_in, 3e-2, tag);
            }
            let (ym, hm) = with_autocast(true, || cell_gpu.forward(&f1_f16, &h0_g).unwrap());
            assert_eq!((ym.dtype(), hm.dtype()), (DType::F16, DType::F16));
            assert_close(&ym, &y1_r, 3e-2, "amp mixed-h y1");
            assert_close(&hm, &h1_r, 3e-2, "amp mixed-h h1");
        }
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b) {
            let (xf, yf) = (f64::from(x), f64::from(y));
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        let denom = na.sqrt() * nb.sqrt();
        if denom == 0.0 { 0.0 } else { (dot / denom) as f32 }
    }

    fn zero_blank_biases(cell: &SpatialMemoryCell) {
        let _ng = no_grad();
        if let Some(ref b) = cell.proj_in.bias {
            b.copy_from(&Tensor::zeros(b.dims())).unwrap();
        }
        if let Some(ref b) = cell.cand_conv.bias {
            b.copy_from(&Tensor::zeros(b.dims())).unwrap();
        }
    }

    #[test]
    fn chrono_horizon_300_step_retention_and_write_gate_grad_check() {
        assert!(SpatialMemoryCell::new_with_horizon(16, 16, 3, &mut Rng::seed(1)).is_err());

        // 1. Verify chrono-initialized biases and 300-step blank/zero retention vs legacy -1.5 bias.
        let cell_chrono = SpatialMemoryCell::new_with_horizon(16, 16, 900, &mut Rng::seed(4201)).unwrap();
        let cell_legacy = SpatialMemoryCell::new(16, 16, &mut Rng::seed(4201)).unwrap();
        assert_eq!((cell_chrono.max_horizon_steps(), cell_legacy.max_horizon_steps()), (900, 0));

        let cb = tensor_to_cpu_f32(cell_chrono.gates_conv.bias.as_ref().unwrap()).unwrap();
        let lb = tensor_to_cpu_f32(cell_legacy.gates_conv.bias.as_ref().unwrap()).unwrap();
        assert!(lb[16..].iter().all(|&v| (v - -1.5).abs() < 1e-6));
        assert!((cb[16] - -(3.0f32).ln()).abs() < 1e-4, "fast tau=4 bias: {}", cb[16]);
        assert!((cb[23] - -(23.0f32).ln()).abs() < 1e-4, "fast tau=24 bias: {}", cb[23]);
        assert!((cb[24] - -(23.0f32).ln()).abs() < 1e-4, "slow tau=24 bias: {}", cb[24]);
        assert!((cb[31] - -(899.0f32).ln()).abs() < 1e-4, "slow tau=900 bias: {}", cb[31]);
        for w in cb[16..].windows(2) {
            assert!(w[1] <= w[0] + 1e-6, "chrono update biases must be non-increasing: {:?}", &cb[16..]);
        }

        // Zero additive blank-input biases so `h = 0` is an exact blank fixed point, then unroll
        // 300 blank/zero steps starting from a seeded memory state `h0`.
        zero_blank_biases(&cell_chrono);
        zero_blank_biases(&cell_legacy);
        let mut rng = Rng::seed(4202);
        let h0 = Tensor::randn([1, 16, 2, 2], 0.0, 1.0, &mut rng);
        let blank_feat = Tensor::zeros([1, 16, 2, 2]);
        let gate_05 = Tensor::full_with([1, 1, 2, 2], 0.05, DType::F32, Device::Cpu).unwrap();

        let slow_slice = |t: &Tensor| tensor_to_cpu_f32(&t.narrow(1, 8, 8).unwrap()).unwrap();
        let h0_slow = slow_slice(&h0);

        let (mut h_legacy, mut h_chrono, mut h_gated) = (h0.clone(), h0.clone(), h0.clone());
        {
            let _ng = no_grad();
            for _ in 0..300 {
                h_legacy = cell_legacy.forward(&blank_feat, &h_legacy).unwrap().1;
                h_chrono = cell_chrono.forward_gated(&blank_feat, Some(&h_chrono), None).unwrap().1;
                h_gated = cell_chrono.forward_gated(&blank_feat, Some(&h_gated), Some(&gate_05)).unwrap().1;
            }
        }
        let legacy_norm: f32 = slow_slice(&h_legacy).iter().map(|v| v * v).sum::<f32>().sqrt()
            / h0_slow.iter().map(|v| v * v).sum::<f32>().sqrt();
        let sim_chrono = cosine_sim(&h0_slow, &slow_slice(&h_chrono));
        let sim_gated = cosine_sim(&h0_slow, &slow_slice(&h_gated));
        assert!(legacy_norm < 1e-5, "legacy -1.5 bias should decay below 1e-5, got {legacy_norm}");
        assert!(sim_chrono > 0.50, "chrono 900 slow-lane 300-step cosine sim {sim_chrono} <= 0.50");
        assert!(sim_gated > 0.90, "chrono 900 + write_gate=0.05 cosine sim {sim_gated} <= 0.90");

        // 2. Finite-difference gradient check on `forward_gated` (feat, h_prev, write_gate).
        let mut g_rng = Rng::seed(4203);
        let cell_g = SpatialMemoryCell::new_with_horizon(8, 4, 300, &mut g_rng).unwrap();
        {
            let _ng = no_grad();
            cell_g.fuse_out.weight.copy_from(&Tensor::randn([8, 4, 1, 1], 0.0, 0.35, &mut g_rng)).unwrap();
            if let Some(ref b) = cell_g.fuse_out.bias {
                b.copy_from(&Tensor::randn([8], 0.0, 0.2, &mut g_rng)).unwrap();
            }
        }
        let feat = Tensor::randn([1, 8, 2, 2], 0.0, 0.4, &mut g_rng).requires_grad_();
        let h_in = Tensor::randn([1, 4, 2, 2], 0.0, 0.4, &mut g_rng).requires_grad_();
        let wg = Tensor::rand_uniform([1, 1, 2, 2], 0.1, 0.9, &mut g_rng).requires_grad_();
        let wf = Tensor::randn([1, 8, 2, 2], 0.0, 0.5, &mut g_rng);
        let wh = Tensor::randn([1, 4, 2, 2], 0.0, 0.5, &mut g_rng);

        // Also check `h_prev = None` works cleanly.
        let (y_none, h_none) = cell_g.forward_gated(&feat.detach(), None, Some(&wg.detach())).unwrap();
        assert_eq!(
            (y_none.dims(), h_none.dims(), h_none.dtype()),
            ([1, 8, 2, 2].as_slice(), [1, 4, 2, 2].as_slice(), DType::F32)
        );

        let eval = |f: &Tensor, h: &Tensor, g: &Tensor| {
            let (yo, ho) = cell_g.forward_gated(f, Some(h), Some(g)).unwrap();
            yo.mul(&wf).unwrap().sum_all().unwrap().add(&ho.mul(&wh).unwrap().sum_all().unwrap()).unwrap()
        };
        let grads = eval(&feat, &h_in, &wg).backward().unwrap();
        for (name, p) in cell_g.named_parameters() {
            let v = grads.get(&p).unwrap().to_vec::<f32>().unwrap();
            assert!(v.iter().all(|x| x.is_finite()), "non-finite grad on {name}");
        }
        let eps = 1e-3f32;
        for (label, target, kind) in [("feat", &feat, 0u8), ("h_in", &h_in, 1u8), ("write_gate", &wg, 2u8)] {
            let ana = grads.get(target).unwrap().to_vec::<f32>().unwrap();
            let base = target.detach().to_vec::<f32>().unwrap();
            for idx in 0..base.len().min(6) {
                let (mut p, mut m) = (base.clone(), base.clone());
                p[idx] += eps;
                m[idx] -= eps;
                let (tp, tm) = (
                    Tensor::from_vec(p, target.dims()).unwrap(),
                    Tensor::from_vec(m, target.dims()).unwrap(),
                );
                let (lp, lm) = match kind {
                    0 => (
                        eval(&tp, &h_in.detach(), &wg.detach()).item::<f32>().unwrap(),
                        eval(&tm, &h_in.detach(), &wg.detach()).item::<f32>().unwrap(),
                    ),
                    1 => (
                        eval(&feat.detach(), &tp, &wg.detach()).item::<f32>().unwrap(),
                        eval(&feat.detach(), &tm, &wg.detach()).item::<f32>().unwrap(),
                    ),
                    _ => (
                        eval(&feat.detach(), &h_in.detach(), &tp).item::<f32>().unwrap(),
                        eval(&feat.detach(), &h_in.detach(), &tm).item::<f32>().unwrap(),
                    ),
                };
                let fd = (lp - lm) / (2.0 * eps);
                assert!(
                    (ana[idx] - fd).abs() < 5e-3 + 2e-2 * fd.abs(),
                    "{label}[{idx}]: {} vs {fd}",
                    ana[idx]
                );
            }
        }

        // 3. GPU F16 / AMP strict F32 state carry check.
        let Some(dev) = folo_gpu::GpuContext::shared().ok().and_then(|ctx| {
            (ctx.summary().device_type != "Cpu" || std::env::var("FOLO_GPU_TEST_SOFTWARE").is_ok())
                .then(|| folo_gpu::init().ok())
                .flatten()
        }) else {
            return;
        };
        if !folo_core::backend::computes_f16(dev) {
            return;
        }
        let mut cell_f16 = SpatialMemoryCell::new_with_horizon(8, 4, 300, &mut Rng::seed(0)).unwrap();
        copy_module_weights(&cell_f16, &cell_g).unwrap();
        move_module_to(&mut cell_f16, DType::F16, dev).unwrap();
        // Exercise B = 2 (non-contiguous narrow view in F16 -> F32 cast and [B, 1, H, W] broadcast).
        let feat_b2 = Tensor::cat(&[feat.detach(), feat.detach().mul_scalar(-0.5).unwrap()], 0).unwrap();
        let h_in_b2 = Tensor::cat(&[h_in.detach(), h_in.detach().mul_scalar(0.25).unwrap()], 0).unwrap();
        let wg_b2 = Tensor::cat(&[wg.detach(), wg.detach().mul_scalar(0.5).unwrap()], 0).unwrap();
        let (y_ref, h_ref) = {
            let _ng = no_grad();
            cell_g.forward_gated(&feat_b2, Some(&h_in_b2), Some(&wg_b2)).unwrap()
        };
        {
            let _ng = no_grad();
            let f16 = feat_b2.to_device(dev).unwrap().to_dtype(DType::F16).unwrap();
            let h32 = h_in_b2.to_device(dev).unwrap();
            let wg16 = wg_b2.to_device(dev).unwrap().to_dtype(DType::F16).unwrap();
            let (yf, hf) = cell_f16.forward_gated(&f16, Some(&h32), Some(&wg16)).unwrap();
            assert_eq!((yf.dtype(), hf.dtype()), (DType::F16, DType::F32));
            assert_close(&yf, &y_ref, 3e-2, "gpu f16 chrono y (B=2)");
            assert_close(&hf, &h_ref, 3e-2, "gpu f16 chrono h_f32 (B=2)");
        }
        // Extreme slow-lane update (logit -20, sigmoid ~2e-9 < F16 min subnormal 6e-8) from zero
        // previous state with nonzero candidate must NOT underflow to exact 0.0 under F16!
        {
            let _ng = no_grad();
            let mut slow = SpatialMemoryCell::new_with_horizon(4, 2, 100_000_000, &mut Rng::seed(7)).unwrap();
            slow.gates_conv.weight.copy_from(&Tensor::zeros(slow.gates_conv.weight.dims())).unwrap();
            if let Some(b) = slow.gates_conv.bias.as_ref() {
                b.copy_from(&Tensor::from_vec(vec![0.0f32, 0.0, -20.0, -20.0], [4]).unwrap()).unwrap();
            }
            slow.cand_conv.weight.copy_from(&Tensor::zeros(slow.cand_conv.weight.dims())).unwrap();
            if let Some(b) = slow.cand_conv.bias.as_ref() {
                b.copy_from(&Tensor::from_vec(vec![1.0f32, 1.0], [2]).unwrap()).unwrap();
            }
            move_module_to(&mut slow, DType::F16, dev).unwrap();
            let f16 = Tensor::ones([1, 4, 2, 2]).to_dtype(DType::F16).unwrap().to_device(dev).unwrap();
            let h0 = Tensor::zeros_with([1, 2, 2, 2], DType::F32, dev).unwrap();
            let (_, h1) = slow.forward_gated(&f16, Some(&h0), None).unwrap();
            assert_eq!(h1.dtype(), DType::F32);
            let h1_vals = tensor_to_cpu_f32(&h1).unwrap();
            assert!(
                h1_vals.iter().all(|&v| v > 1e-10 && v.is_finite()),
                "F16 chrono update gate with logit -20 must preserve nonzero F32 update, got {h1_vals:?}"
            );
        }
        let mut cell_amp = SpatialMemoryCell::new_with_horizon(8, 4, 300, &mut Rng::seed(0)).unwrap();
        copy_module_weights(&cell_amp, &cell_g).unwrap();
        move_module_to(&mut cell_amp, DType::F32, dev).unwrap();
        let f_amp = feat.detach().to_device(dev).unwrap().to_dtype(DType::F16).unwrap().requires_grad_();
        let h_amp = h_in.detach().to_device(dev).unwrap().requires_grad_();
        let wg_amp = wg.detach().to_device(dev).unwrap().to_dtype(DType::F16).unwrap().requires_grad_();
        let (ya, ha) =
            with_autocast(true, || cell_amp.forward_gated(&f_amp, Some(&h_amp), Some(&wg_amp)).unwrap());
        assert_eq!((ya.dtype(), ha.dtype()), (DType::F16, DType::F32));
        let ga = ya
            .to_dtype(DType::F32)
            .unwrap()
            .mul(&wf.to_device(dev).unwrap())
            .unwrap()
            .mean_all()
            .unwrap()
            .add(&ha.mul(&wh.to_device(dev).unwrap()).unwrap().mean_all().unwrap())
            .unwrap()
            .mul_scalar(65_536.0)
            .unwrap()
            .backward()
            .unwrap();
        for (name, p) in cell_amp.named_parameters() {
            let g = ga.get(&p).unwrap_or_else(|| panic!("amp chrono missing grad {name}"));
            assert!(tensor_to_cpu_f32(g).unwrap().iter().all(|v| v.is_finite()));
        }
    }
}
