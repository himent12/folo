//! Device-resident recurrent spatial bottleneck memory cell ([`SpatialMemoryCell`], ConvGRU).
//!
//! Operates at the UNet bottleneck resolution (`[B, C_mem, H/8, W/8]`), enabling long-horizon
//! persistence (off-screen state, destroyed objects, delayed cues) well beyond the fixed `context_len`
//! frame window while staying `wasm32`-clean and recordable under [`folo_gpu::ForwardPlans::run_many`].

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, UnaryOp};
use folo_nn::{Conv2d, Conv2dConfig, Forward, GroupNorm};

use super::{match_dtype, match_dtype_into, residual_fuse_out, zero_conv2d};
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

pub(super) fn check_memory_channels(cell: &str, in_channels: usize, mem_channels: usize) -> Result<()> {
    invalid_if!(
        in_channels == 0 || mem_channels == 0,
        "{cell}: in_channels ({in_channels}) and mem_channels ({mem_channels}) must be > 0"
    );
    invalid_if!(
        mem_channels > MAX_MEMORY_CHANNELS,
        "{cell}: mem_channels ({mem_channels}) exceeds maximum {MAX_MEMORY_CHANNELS}"
    );
    Ok(())
}

#[inline]
pub(super) fn check_memory_features(
    cell: &str,
    feat: &Tensor,
    expected: usize,
) -> Result<(usize, usize, usize)> {
    let (b, c, h, w) = expect_dims!(feat, dims4, "{cell}: feat must be [B, {expected}, H_b, W_b]")?;
    invalid_if!(c != expected, "{cell}: feat channels {c} != expected {expected}");
    Ok((b, h, w))
}

fn fill_chrono_update_biases(dst: &mut [f32], max_horizon_steps: usize) {
    let (fast_n, lo, hi) = (dst.len() / 2, MIN_CHRONO_HORIZON_STEPS as f64, max_horizon_steps as f64);
    let mid = FAST_LANE_MAX_TAU.min(hi);
    let fill = |slice: &mut [f32], a: f64, b: f64, solo: f64| {
        let len = slice.len();
        for (i, slot) in slice.iter_mut().enumerate() {
            let frac = if len <= 1 { solo } else { i as f64 / (len - 1) as f64 };
            *slot = -((a * (b / a).powf(frac) - 1.0).ln()) as f32;
        }
    };
    fill(&mut dst[..fast_n], lo, mid, 0.5);
    fill(&mut dst[fast_n..], mid, hi, 1.0);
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
        check_memory_channels("SpatialMemoryCell", in_channels, mem_channels)?;
        invalid_if!(
            max_horizon_steps > 0 && max_horizon_steps < MIN_CHRONO_HORIZON_STEPS,
            "SpatialMemoryCell: max_horizon_steps ({max_horizon_steps}) must be 0 or >= {MIN_CHRONO_HORIZON_STEPS}"
        );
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
        invalid_if!(
            total_weight_elems > MAX_MEMORY_CELL_WEIGHT_ELEMS,
            "SpatialMemoryCell: weight element count {total_weight_elems} exceeds maximum {MAX_MEMORY_CELL_WEIGHT_ELEMS} (in_channels={in_channels}, mem_channels={mem_channels})"
        );
        let norm = GroupNorm::new(safe_gn_groups(in_channels), in_channels)?;
        let proj_in = Conv2d::try_new(Conv2dConfig::new(in_channels, mem_channels, 1).padding(0), rng)?;
        let gates_cfg = Conv2dConfig::new(two_mem, two_mem, 3).padding(1);
        let gates_init = Conv2d::try_new(gates_cfg, rng)?;
        let mut gates_bias = vec![0.0f32; two_mem];
        if max_horizon_steps > 0 {
            fill_chrono_update_biases(&mut gates_bias[mem_channels..], max_horizon_steps);
        } else {
            gates_bias[mem_channels..].fill(INITIAL_UPDATE_BIAS);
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
        let (b, h, w) = check_memory_features("SpatialMemoryCell", feat, self.in_channels)?;
        let (chrono, c) = (self.max_horizon_steps > 0, self.mem_channels);
        let check_aux = |t: &Tensor, name: &str, allow_one: bool| -> Result<()> {
            let (bt, ct, ht, wt) = expect_dims!(t, dims4, "SpatialMemoryCell: {name} must be 4-D")?;
            invalid_if!(
                (bt, ht, wt) != (b, h, w) || (ct != c && !(allow_one && ct == 1)),
                "SpatialMemoryCell: {name} shape [{bt}, {ct}, {ht}, {wt}] != [{b}, {}, {h}, {w}]",
                if allow_one { format!("1|{c}") } else { c.to_string() }
            );
            invalid_if!(
                t.device() != feat.device(),
                "SpatialMemoryCell: {name} device {:?} != feat device {:?}",
                t.device(),
                feat.device()
            );
            Ok(())
        };
        let owned_h0;
        let h_prev_ref = match h_prev {
            Some(hp) => {
                check_aux(hp, "h_prev", false)?;
                hp
            }
            None => {
                let init_dt = if chrono { DType::F32 } else { feat.dtype() };
                owned_h0 = Tensor::zeros_with([b, c, h, w], init_dt, feat.device())?;
                &owned_h0
            }
        };
        if let Some(wg) = write_gate {
            check_aux(wg, "write_gate", true)?;
        }

        let feat_proj = self.proj_in.forward(&self.norm.forward(feat)?)?;
        let (comp_dt, is_gpu) = (feat_proj.dtype(), feat.device().is_gpu());
        let h_in = match_dtype(h_prev_ref, comp_dt)?;

        // Gate zero-copy `conv2d_act_cat` + fused activation on GPU: on CPU, `conv2d_act_cat`
        // dispatches Winograd / fused epilogue only under `no_grad()`, breaking bit-exact parity
        // with grad-enabled CPU passes across CPU ISAs.
        let h_next = {
            let gates = if is_gpu {
                // Keep update-gate logits in F32 before sigmoid when chrono-initialized so tiny
                // slow-lane rates never underflow to exact 0.0 in F16.
                Tensor::conv2d_act_cat(
                    &[&feat_proj, &h_in],
                    &self.gates_conv.weight,
                    self.gates_conv.bias.as_ref(),
                    &self.gates_conv.config().params(),
                    (!chrono).then_some(UnaryOp::Sigmoid),
                )?
            } else {
                self.gates_conv.forward(&Tensor::cat(&[feat_proj.clone(), h_in.clone()], 1)?)?
            };
            let fused_sig = is_gpu && !chrono;
            let r_raw = gates.narrow(1, 0, c)?;
            let r = if fused_sig { r_raw } else { r_raw.sigmoid()? };
            let z_raw = gates.narrow(1, c, c)?;
            let z = if fused_sig {
                z_raw
            } else if chrono {
                match_dtype(&z_raw, DType::F32)?.sigmoid()?
            } else {
                z_raw.sigmoid()?
            };
            drop(gates);
            let rh = r.mul(&match_dtype(&h_in, r.dtype())?)?;
            drop(r);
            let feat_proj_c = match_dtype_into(feat_proj, rh.dtype())?;
            let h_cand = if is_gpu {
                Tensor::conv2d_act_cat(
                    &[&feat_proj_c, &rh],
                    &self.cand_conv.weight,
                    self.cand_conv.bias.as_ref(),
                    &self.cand_conv.config().params(),
                    Some(UnaryOp::Tanh),
                )?
            } else {
                self.cand_conv.forward(&Tensor::cat(&[feat_proj_c, rh], 1)?)?.tanh()?
            };

            let carry_dt = if chrono { DType::F32 } else { h_cand.dtype() };
            let h_base = if chrono {
                drop(h_in);
                match_dtype(h_prev_ref, DType::F32)?
            } else {
                match_dtype_into(h_in, carry_dt)?
            };
            let (h_cand_c, z_c) = (match_dtype_into(h_cand, carry_dt)?, match_dtype_into(z, carry_dt)?);
            let z_eff = match write_gate {
                Some(wg) => z_c.mul(&match_dtype(wg, carry_dt)?)?,
                None => z_c,
            };
            // Algebraically identical to `(1 - z_eff) * h_prev + z_eff * h_cand`: during GPU `no_grad`
            // inference use `h_prev + z_eff * (h_cand - h_prev)` to eliminate the `1 - z_eff` dispatch,
            // while keeping the exact grad-invariant formula on CPU and when autograd is enabled.
            if !is_gpu || folo_core::is_grad_enabled() {
                let keep = z_eff.rsub_scalar(1.0)?.mul(&h_base)?;
                drop(h_base);
                let write = z_eff.mul(&h_cand_c)?;
                drop((z_eff, h_cand_c));
                keep.add(&write)?
            } else {
                let diff = h_cand_c.sub(&h_base)?;
                drop(h_cand_c);
                let delta = z_eff.mul(&diff)?;
                drop((z_eff, diff));
                h_base.add(&delta)?
            }
        };
        let h_for_norm = if chrono { match_dtype(&h_next, comp_dt)? } else { h_next.clone() };
        let feat_out = residual_fuse_out(&self.out_norm, &self.fuse_out, &h_for_norm, feat)?;
        Ok((feat_out, h_next))
    }
}

folo_nn::impl_module_children!(SpatialMemoryCell =>
    norm, proj_in, gates_conv, cand_conv, out_norm, fuse_out,
);

#[cfg(test)]
mod tests {
    use folo_core::rng::Rng;
    use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
    use folo_nn::{Forward, Module};

    use super::{SpatialMemoryCell, match_dtype};
    use crate::codec::{copy_module_weights, move_module_to, tensor_to_cpu_f32 as to_f32};

    #[track_caller]
    fn assert_close(got: &Tensor, want: &Tensor, tol: f32, label: &str) {
        assert_eq!(got.dims(), want.dims(), "{label}: shape mismatch");
        for (i, (a, b)) in to_f32(got).unwrap().into_iter().zip(to_f32(want).unwrap()).enumerate() {
            assert!(
                a.is_finite() && b.is_finite() && (a - b).abs() <= tol + tol * b.abs(),
                "{label}[{i}]: {a} vs {b} (tol={tol})"
            );
        }
    }

    fn test_gpu_device() -> Option<Device> {
        folo_gpu::GpuContext::shared()
            .ok()
            .filter(|c| c.summary().device_type != "Cpu" || std::env::var("FOLO_GPU_TEST_SOFTWARE").is_ok())
            .and_then(|_| folo_gpu::init().ok())
    }

    fn randomize_fuse_out(cell: &SpatialMemoryCell, std: f32, rng: &mut Rng) {
        let _ng = no_grad();
        cell.fuse_out.weight.copy_from(&Tensor::randn(cell.fuse_out.weight.dims(), 0.0, std, rng)).unwrap();
        if let Some(ref b) = cell.fuse_out.bias {
            b.copy_from(&Tensor::randn(b.dims(), 0.0, 0.2, rng)).unwrap();
        }
    }

    fn clone_cell_to(src: &SpatialMemoryCell, dev: Device, dt: DType) -> SpatialMemoryCell {
        let mut dst = SpatialMemoryCell::new_with_horizon(
            src.in_channels(),
            src.mem_channels(),
            src.max_horizon_steps(),
            &mut Rng::seed(0),
        )
        .unwrap();
        copy_module_weights(&dst, src).unwrap();
        move_module_to(&mut dst, dt, dev).unwrap();
        dst
    }

    #[track_caller]
    fn assert_amp_grads_finite(
        cell: &SpatialMemoryCell,
        y: &Tensor,
        h: &Tensor,
        wy: &Tensor,
        wh: &Tensor,
        check_f32: bool,
        tag: &str,
    ) {
        let term =
            |t: &Tensor, w: &Tensor| match_dtype(t, DType::F32).unwrap().mul(w).unwrap().mean_all().unwrap();
        let grads = term(y, wy).add(&term(h, wh)).unwrap().mul_scalar(65_536.0).unwrap().backward().unwrap();
        for (name, p) in cell.named_parameters() {
            let g = grads.get(&p).unwrap_or_else(|| panic!("{tag} missing grad {name}"));
            assert!(
                (!check_f32 || g.dtype() == DType::F32) && to_f32(g).unwrap().iter().all(|v| v.is_finite())
            );
        }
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
        randomize_fuse_out(&cell_cpu, 0.3, &mut rng);

        let bits = |t: &Tensor| to_f32(t).unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>();
        for batch in [1usize, 2] {
            let (feat, h0) = (
                Tensor::randn([batch, 16, 4, 4], 0.0, 0.5, &mut rng),
                Tensor::randn([batch, 8, 4, 4], 0.0, 0.5, &mut rng),
            );
            let (yg, hg) = cell_cpu.forward(&feat, &h0).unwrap();
            let _ng = no_grad();
            let (yn, hn) = cell_cpu.forward(&feat, &h0).unwrap();
            let (yr, hr) = ref_memory_forward(&cell_cpu, &feat, &h0);
            for (g, w) in [(&yg, &yn), (&hg, &hn), (&yn, &yr), (&hn, &hr)] {
                assert_eq!((g.dims(), bits(g)), (w.dims(), bits(w)), "B={batch}");
            }
        }

        let [f1, f2] = [0; 2].map(|_| Tensor::randn([2, 16, 4, 4], 0.0, 0.5, &mut rng));
        let (h0, wy, wh) = (
            Tensor::randn([2, 8, 4, 4], 0.0, 0.5, &mut rng),
            Tensor::randn([2, 16, 4, 4], 0.0, 0.3, &mut rng),
            Tensor::randn([2, 8, 4, 4], 0.0, 0.3, &mut rng),
        );
        let run_bptt = |step: &dyn Fn(&Tensor, &Tensor) -> (Tensor, Tensor),
                        [a, b, h, wy, wh]: [&Tensor; 5]| {
            let [la, lb, lh] = [a, b, h].map(|t| t.detach().requires_grad_());
            let (y1, h1) = step(&la, &lh);
            let (y2, h2) = step(&lb, &h1);
            let term = |t: &Tensor, w: &Tensor| t.mul(w).unwrap().mean_all().unwrap();
            let loss = term(&y1, wy).add(&term(&y2, wy)).unwrap().add(&term(&h2, wh)).unwrap();
            (y1, h1, y2, h2, la, lh, loss.backward().unwrap())
        };
        let (_, _, y2_t, h2_t, f1_t, h0_t, g_t) =
            run_bptt(&|x, h| cell_cpu.forward(x, h).unwrap(), [&f1, &f2, &h0, &wy, &wh]);
        let (y1_r, h1_r, y2_r, h2_r, f1_r, h0_r, g_r) =
            run_bptt(&|x, h| ref_memory_forward(&cell_cpu, x, h), [&f1, &f2, &h0, &wy, &wh]);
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

        let Some(dev) = test_gpu_device() else { return };
        let cell_gpu = clone_cell_to(&cell_cpu, dev, DType::F32);
        let [f1_g, f2_g, h0_g, wy_g, wh_g] = [&f1, &f2, &h0, &wy, &wh].map(|t| t.to_device(dev).unwrap());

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
        let count_ops = |f: fn(&str) -> bool| ops.iter().filter(|o| f(o.name)).count();
        assert_eq!(count_ops(|n| matches!(n, "ew1" | "unary")), 0);
        if pctx.caps().max_storage_buffers >= folo_gpu::kernels::gemm_cat::CAT_STORAGE_BUFFERS {
            assert_eq!(count_ops(|n| matches!(n, "gemm_cat" | "coop_gemm_cat")), 2);
        }
        if pctx.caps().max_storage_buffers >= 5 {
            assert_eq!(count_ops(|n| matches!(n, "gemm_res" | "coop_gemm_res" | "conv_split_finish_res")), 1);
        }

        let (_, _, y2_gt, h2_gt, f1_gt, h0_gt, g_gt) =
            run_bptt(&|x, h| cell_gpu.forward(x, h).unwrap(), [&f1_g, &f2_g, &h0_g, &wy_g, &wh_g]);
        for (got, want, tol, tag) in [
            (&y2_gt, &y2_r, 3e-4, "gpu train y2"),
            (&h2_gt, &h2_r, 3e-4, "gpu train h2"),
            (g_gt.get(&f1_gt).unwrap(), g_r.get(&f1_r).unwrap(), 6e-4, "gpu df1"),
            (g_gt.get(&h0_gt).unwrap(), g_r.get(&h0_r).unwrap(), 6e-4, "gpu dh0"),
        ] {
            assert_close(got, want, tol, tag);
        }
        for ((name, pc), (_, pg)) in cell_cpu.named_parameters().into_iter().zip(cell_gpu.named_parameters())
        {
            assert_close(g_gt.get(&pg).unwrap(), g_r.get(&pc).unwrap(), 8e-4, &format!("gpu grad {name}"));
        }

        if folo_core::backend::computes_f16(dev) {
            let chk_f16 = |y: &Tensor, h: &Tensor, yr: &Tensor, hr: &Tensor, tag: &str| {
                assert_eq!((y.dtype(), h.dtype()), (DType::F16, DType::F16), "{tag}");
                assert_close(y, yr, 3e-2, tag);
                assert_close(h, hr, 3e-2, tag);
            };
            let [f1_a, h0_a] =
                [&f1_g, &h0_g].map(|t| t.to_dtype(DType::F16).unwrap().detach().requires_grad_());
            let (y1_a, h1_a) = with_autocast(true, || cell_gpu.forward(&f1_a, &h0_a).unwrap());
            chk_f16(&y1_a, &h1_a, &y1_r, &h1_r, "amp");
            assert_amp_grads_finite(&cell_gpu, &y1_a, &h1_a, &wy_g, &wh_g, true, "amp");

            let cell_f16 = clone_cell_to(&cell_cpu, dev, DType::F16);
            let _ng = no_grad();
            let [f1_f16, h0_f16] = [&f1_g, &h0_g].map(|t| t.to_dtype(DType::F16).unwrap());
            let b0 = |t: &Tensor| t.narrow(0, 0, 1).unwrap();
            for (f_in, h_in, yr, hr, tag) in [
                (b0(&f1_f16), b0(&h0_f16), b0(&y1_r), b0(&h1_r), "f16 B=1"),
                (f1_f16.clone(), h0_f16, y1_r.clone(), h1_r.clone(), "f16 B=2"),
                (f1_f16.clone(), h0_g.clone(), y1_r.clone(), h1_r.clone(), "f16 mixed-h"),
            ] {
                let (yf, hf) = cell_f16.forward(&f_in, &h_in).unwrap();
                chk_f16(&yf, &hf, &yr, &hr, tag);
            }
            let (ym, hm) = with_autocast(true, || cell_gpu.forward(&f1_f16, &h0_g).unwrap());
            chk_f16(&ym, &hm, &y1_r, &h1_r, "amp mixed-h");
        }
    }

    #[test]
    fn chrono_horizon_300_step_retention_and_write_gate_grad_check() {
        assert!(SpatialMemoryCell::new_with_horizon(16, 16, 3, &mut Rng::seed(1)).is_err());
        let cell_chrono = SpatialMemoryCell::new_with_horizon(16, 16, 900, &mut Rng::seed(4201)).unwrap();
        let cell_legacy = SpatialMemoryCell::new(16, 16, &mut Rng::seed(4201)).unwrap();
        assert_eq!((cell_chrono.max_horizon_steps(), cell_legacy.max_horizon_steps()), (900, 0));

        let (cb, lb) = (
            to_f32(cell_chrono.gates_conv.bias.as_ref().unwrap()).unwrap(),
            to_f32(cell_legacy.gates_conv.bias.as_ref().unwrap()).unwrap(),
        );
        assert!(lb[16..].iter().all(|&v| (v - -1.5).abs() < 1e-6));
        assert!(
            [(16, 3.0f32), (23, 23.0), (24, 23.0), (31, 899.0)]
                .into_iter()
                .all(|(i, t)| (cb[i] - -t.ln()).abs() < 1e-4)
        );
        assert!(cb[16..].windows(2).all(|w| w[1] <= w[0] + 1e-6));

        {
            let _ng = no_grad();
            for cell in [&cell_chrono, &cell_legacy] {
                for b in [cell.proj_in.bias.as_ref(), cell.cand_conv.bias.as_ref()].into_iter().flatten() {
                    b.copy_from(&Tensor::zeros(b.dims())).unwrap();
                }
            }
        }
        let h0 = Tensor::randn([1, 16, 2, 2], 0.0, 1.0, &mut Rng::seed(4202));
        let (blank, gate_05) = (
            Tensor::zeros([1, 16, 2, 2]),
            Tensor::full_with([1, 1, 2, 2], 0.05, DType::F32, Device::Cpu).unwrap(),
        );
        let slow_slice = |t: &Tensor| to_f32(&t.narrow(1, 8, 8).unwrap()).unwrap();
        let h0_slow = slow_slice(&h0);
        let (mut h_leg, mut h_chr, mut h_gat) = (h0.clone(), h0.clone(), h0);
        {
            let _ng = no_grad();
            for _ in 0..300 {
                h_leg = cell_legacy.forward(&blank, &h_leg).unwrap().1;
                h_chr = cell_chrono.forward_gated(&blank, Some(&h_chr), None).unwrap().1;
                h_gat = cell_chrono.forward_gated(&blank, Some(&h_gat), Some(&gate_05)).unwrap().1;
            }
        }
        let cosine = |a: &[f32], b: &[f32]| {
            let (d, x, y) = a.iter().zip(b).fold((0.0f64, 0.0, 0.0), |(d, x, y), (&a, &b)| {
                (
                    d + f64::from(a) * f64::from(b),
                    x + f64::from(a) * f64::from(a),
                    y + f64::from(b) * f64::from(b),
                )
            });
            (d / (x.sqrt() * y.sqrt())) as f32
        };
        let norm = |s: &[f32]| s.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(norm(&slow_slice(&h_leg)) / norm(&h0_slow) < 1e-5);
        assert!(cosine(&h0_slow, &slow_slice(&h_chr)) > 0.50 && cosine(&h0_slow, &slow_slice(&h_gat)) > 0.90);

        let mut g_rng = Rng::seed(4203);
        let cell_g = SpatialMemoryCell::new_with_horizon(8, 4, 300, &mut g_rng).unwrap();
        randomize_fuse_out(&cell_g, 0.35, &mut g_rng);
        let feat = Tensor::randn([1, 8, 2, 2], 0.0, 0.4, &mut g_rng).requires_grad_();
        let h_in = Tensor::randn([1, 4, 2, 2], 0.0, 0.4, &mut g_rng).requires_grad_();
        let wg = Tensor::rand_uniform([1, 1, 2, 2], 0.1, 0.9, &mut g_rng).requires_grad_();
        let (wf, wh) = (
            Tensor::randn([1, 8, 2, 2], 0.0, 0.5, &mut g_rng),
            Tensor::randn([1, 4, 2, 2], 0.0, 0.5, &mut g_rng),
        );

        let (y_none, h_none) = cell_g.forward_gated(&feat.detach(), None, Some(&wg.detach())).unwrap();
        assert_eq!(
            (y_none.dims(), h_none.dims(), h_none.dtype()),
            (&[1, 8, 2, 2][..], &[1, 4, 2, 2][..], DType::F32)
        );

        let eval = |f: &Tensor, h: &Tensor, g: &Tensor| {
            let (yo, ho) = cell_g.forward_gated(f, Some(h), Some(g)).unwrap();
            yo.mul(&wf).unwrap().sum_all().unwrap().add(&ho.mul(&wh).unwrap().sum_all().unwrap()).unwrap()
        };
        let grads = eval(&feat, &h_in, &wg).backward().unwrap();
        assert!(
            cell_g
                .named_parameters()
                .iter()
                .all(|(_, p)| to_f32(grads.get(p).unwrap()).unwrap().iter().all(|x| x.is_finite()))
        );
        let eps = 1e-3f32;
        for (label, target, kind) in [("feat", &feat, 0u8), ("h_in", &h_in, 1u8), ("write_gate", &wg, 2u8)] {
            let (ana, base) =
                (to_f32(grads.get(target).unwrap()).unwrap(), to_f32(&target.detach()).unwrap());
            for idx in 0..base.len().min(6) {
                let run_delta = |delta: f32| {
                    let mut v = base.clone();
                    v[idx] += delta;
                    let t = Tensor::from_vec(v, target.dims()).unwrap();
                    match kind {
                        0 => eval(&t, &h_in.detach(), &wg.detach()),
                        1 => eval(&feat.detach(), &t, &wg.detach()),
                        _ => eval(&feat.detach(), &h_in.detach(), &t),
                    }
                    .item::<f32>()
                    .unwrap()
                };
                let fd = (run_delta(eps) - run_delta(-eps)) / (2.0 * eps);
                assert!(
                    (ana[idx] - fd).abs() < 5e-3 + 2e-2 * fd.abs(),
                    "{label}[{idx}]: {} vs {fd}",
                    ana[idx]
                );
            }
        }

        let Some(dev) = test_gpu_device().filter(|&d| folo_core::backend::computes_f16(d)) else { return };
        let cell_f16 = clone_cell_to(&cell_g, dev, DType::F16);
        let mk_b2 =
            |t: &Tensor, s: f32| Tensor::cat(&[t.detach(), t.detach().mul_scalar(s).unwrap()], 0).unwrap();
        let (feat_b2, h_in_b2, wg_b2) = (mk_b2(&feat, -0.5), mk_b2(&h_in, 0.25), mk_b2(&wg, 0.5));
        let (y_ref, h_ref) = {
            let _ng = no_grad();
            cell_g.forward_gated(&feat_b2, Some(&h_in_b2), Some(&wg_b2)).unwrap()
        };
        let to_f16 = |t: &Tensor| t.to_device(dev).unwrap().to_dtype(DType::F16).unwrap();
        {
            let _ng = no_grad();
            let (yf, hf) = cell_f16
                .forward_gated(
                    &to_f16(&feat_b2),
                    Some(&h_in_b2.to_device(dev).unwrap()),
                    Some(&to_f16(&wg_b2)),
                )
                .unwrap();
            assert_eq!((yf.dtype(), hf.dtype()), (DType::F16, DType::F32));
            assert_close(&yf, &y_ref, 3e-2, "gpu f16 chrono y (B=2)");
            assert_close(&hf, &h_ref, 3e-2, "gpu f16 chrono h_f32 (B=2)");

            let mut slow = SpatialMemoryCell::new_with_horizon(4, 2, 100_000_000, &mut Rng::seed(7)).unwrap();
            for (dst, src) in [
                (&slow.gates_conv.weight, Tensor::zeros(slow.gates_conv.weight.dims())),
                (
                    slow.gates_conv.bias.as_ref().unwrap(),
                    Tensor::from_slice(&[0.0f32, 0.0, -20.0, -20.0], [4]).unwrap(),
                ),
                (&slow.cand_conv.weight, Tensor::zeros(slow.cand_conv.weight.dims())),
                (slow.cand_conv.bias.as_ref().unwrap(), Tensor::from_slice(&[1.0f32, 1.0], [2]).unwrap()),
            ] {
                dst.copy_from(&src).unwrap();
            }
            move_module_to(&mut slow, DType::F16, dev).unwrap();
            let (_, h1) = slow
                .forward_gated(
                    &to_f16(&Tensor::ones([1, 4, 2, 2])),
                    Some(&Tensor::zeros_with([1, 2, 2, 2], DType::F32, dev).unwrap()),
                    None,
                )
                .unwrap();
            assert!(
                h1.dtype() == DType::F32 && to_f32(&h1).unwrap().iter().all(|&v| v > 1e-10 && v.is_finite())
            );
        }
        let cell_amp = clone_cell_to(&cell_g, dev, DType::F32);
        let (f_amp, h_amp, wg_amp) = (
            to_f16(&feat.detach()).requires_grad_(),
            h_in.detach().to_device(dev).unwrap().requires_grad_(),
            to_f16(&wg.detach()).requires_grad_(),
        );
        let (ya, ha) =
            with_autocast(true, || cell_amp.forward_gated(&f_amp, Some(&h_amp), Some(&wg_amp)).unwrap());
        assert_eq!((ya.dtype(), ha.dtype()), (DType::F16, DType::F32));
        assert_amp_grads_finite(
            &cell_amp,
            &ya,
            &ha,
            &wf.to_device(dev).unwrap(),
            &wh.to_device(dev).unwrap(),
            false,
            "amp chrono",
        );
    }
}
