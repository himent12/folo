//! Device-resident recurrent spatial bottleneck memory cell ([`SpatialMemoryCell`], ConvGRU).
//!
//! Operates at the UNet bottleneck resolution (`[B, C_mem, H/8, W/8]`), enabling long-horizon
//! persistence (off-screen state, destroyed objects, delayed cues) well beyond the fixed `context_len`
//! frame window while staying `wasm32`-clean and recordable under [`folo_gpu::ForwardPlans::run_many`].

use folo_core::rng::Rng;
use folo_core::{Tensor, UnaryOp};
use folo_nn::{Conv2d, Conv2dConfig, Forward, GroupNorm, Module};

use super::{match_dtype, zero_conv2d};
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
        let fuse_out = zero_conv2d(Conv2dConfig::new(mem_channels, in_channels, 1).padding(0))?;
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
        let is_gpu = feat.device().is_gpu();
        // Gate zero-copy `conv2d_act_cat` + fused activation on GPU: on CPU, `conv2d_act_cat`
        // dispatches Winograd / fused epilogue only under `no_grad()`, breaking bit-exact parity
        // with grad-enabled CPU passes across CPU ISAs.
        let (z, h_cand) = if is_gpu {
            let gates_p = self.gates_conv.config().params();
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
            (z, h_cand)
        } else {
            let gate_in = Tensor::cat(&[feat_proj.clone(), h_in.clone()], 1)?;
            let gates = self.gates_conv.forward(&gate_in)?;
            let r = gates.narrow(1, 0, self.mem_channels)?.sigmoid()?;
            let z = gates.narrow(1, self.mem_channels, self.mem_channels)?.sigmoid()?;
            let rh = r.mul(&match_dtype(&h_in, r.dtype())?)?;
            let cand_in = Tensor::cat(&[match_dtype(&feat_proj, rh.dtype())?, rh], 1)?;
            let h_cand = self.cand_conv.forward(&cand_in)?.tanh()?;
            (z, h_cand)
        };

        // Algebraically identical to `(1 - z) * h_prev + z * h_cand`: during GPU `no_grad`
        // inference use `h_prev + z * (h_cand - h_prev)` to eliminate the `1 - z` dispatch, while
        // keeping the exact grad-invariant formula on CPU and when autograd is enabled.
        let z_c = match_dtype(&z, h_cand.dtype())?;
        let h_in_c = match_dtype(&h_in, h_cand.dtype())?;
        let h_next = if !is_gpu || folo_core::is_grad_enabled() {
            z_c.rsub_scalar(1.0)?.mul(&h_in_c)?.add(&z_c.mul(&h_cand)?)?
        } else {
            h_in_c.add(&z_c.mul(&h_cand.sub(&h_in_c)?)?)?
        };

        let h_norm = self.out_norm.forward(&h_next)?;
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
}
