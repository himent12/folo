//! Birkhoff-constrained multi-scale neck context mixing ([`BirkhoffNeckMix`]).
//!
//! Building on manifold-constrained hyper-connections (DeepSeek mHC, `arXiv:2512.24880`), couples
//! pooled global scene descriptors across `{P3, P4, P5}` through a differentiable 4-step
//! Sinkhorn-Knopp projection onto the Birkhoff polytope of `3×3` doubly-stochastic matrices
//! (`H >= 0`, `H 1 = 1`, `H^T 1 = 1`), guaranteeing spectral norm `||H||_2 <= 1` for every input and
//! weight state.
//!
//! Initialized near `I_3` with zero-initialized output FiLM projections so step 0 is exact identity
//! while adding negligible FLOPs and ~12.7k parameters on `folo2-n`.

use std::sync::RwLock;

use folo_core::{DType, Device, Tensor, TensorId, is_grad_enabled, no_grad};
use folo_nn::{Error, Forward, Linear, Module, Result, TensorKind, init};
use rayon::prelude::*;

use crate::model::attn_simd::{self, BorrowedF32, is_cpu_f32};
use crate::model::blocks::Init;
use crate::model::v2::blocks::FullPadGate;

const IN_NAMES: [&str; 3] = ["in_p3", "in_p4", "in_p5"];
const OUT_NAMES: [&str; 3] = ["out_p3", "out_p4", "out_p5"];

/// Number of alternating column/row Sinkhorn-Knopp normalizations after log-stabilized softmax.
pub const SINKHORN_STEPS: usize = 4;

/// Diagonal logit bias at initialization (`exp(4) / (exp(4) + 2) ≈ 0.965`, near `I_3`).
const BIRKHOFF_DIAG_INIT: f32 = 4.0;

/// Small additive denominator guard inside Sinkhorn-Knopp normalization steps.
pub(crate) const SINKHORN_EPS: f32 = 1e-7;

fn to_f32_if_needed(t: Tensor) -> folo_core::Result<Tensor> {
    if t.dtype() == DType::F32 { Ok(t) } else { t.to_dtype(DType::F32) }
}

fn cast_if_no_autocast(t: &Tensor, target: DType) -> folo_core::Result<Tensor> {
    if t.dtype() != target && folo_core::autocast_dtype().is_none() {
        t.to_dtype(target)
    } else {
        Ok(t.clone())
    }
}

/// Differentiable 4-step Sinkhorn-Knopp projection of a `[3, 3]` unconstrained logit matrix onto
/// the Birkhoff polytope of doubly-stochastic matrices (`H >= 0`, `H 1 = 1`, `H^T 1 = 1`, `||H||_2 <= 1`).
///
/// Always executes in `F32` for AMP/`F16` stability.
pub fn sinkhorn_knopp_3x3(logits: &Tensor) -> Result<Tensor> {
    if logits.dims() != [3, 3] {
        return Err(Error::Invalid(format!(
            "sinkhorn_knopp_3x3: expected [3, 3] logits, got {:?}",
            logits.dims()
        )));
    }
    folo_core::with_autocast(false, || -> Result<Tensor> {
        let l = to_f32_if_needed(logits.clone())?;
        let mut m = l.softmax(1)?;
        for _ in 0..SINKHORN_STEPS {
            let col_sum = m.sum(0, true)?.add_scalar(SINKHORN_EPS)?;
            m = m.div(&col_sum)?;
            let row_sum = m.sum(1, true)?.add_scalar(SINKHORN_EPS)?;
            m = m.div(&row_sum)?;
        }
        // Exact differentiable Birkhoff marginal completion: cap row/column sums at 1 and fill any
        // remaining nonnegative marginal deficit via a rank-1 outer product so H >= 0, H 1 = 1,
        // H^T 1 = 1, and ||H||_2 <= 1 hold even for saturated/rank-deficient logit matrices.
        let one = Tensor::full_with([1, 1], 1.0, DType::F32, m.device())?;
        let row_s = m.sum(1, true)?;
        let row_cap = row_s.gt_scalar(1.0)?.where_cond(&row_s, &one)?;
        m = m.div(&row_cap)?;
        let col_s = m.sum(0, true)?;
        let col_cap = col_s.gt_scalar(1.0)?.where_cond(&col_s, &one)?;
        m = m.div(&col_cap)?;
        let u = one.sub(&m.sum(1, true)?)?.relu()?;
        let v = one.sub(&m.sum(0, true)?)?.relu()?;
        let s = u.sum_all()?.add_scalar(1e-12)?;
        m = m.add(&u.mul(&v)?.div(&s)?)?;
        Ok(m)
    })
}

#[derive(Clone)]
struct CachedMixingMatrix {
    device: Device,
    dtype: DType,
    id: TensorId,
    version: u64,
    h: Tensor,
}

/// Birkhoff doubly-stochastic multi-scale context mixer over `{P3, P4, P5}` head inputs.
///
/// Tensor names under `neck.mhc_mix.*`:
/// `in_{p3,p4,p5}.{weight,bias}`, `mix_logits` (`[9]`), `out_{p3,p4,p5}.{weight,bias}`.
pub struct BirkhoffNeckMix {
    /// Per-level input projections `c_l → d_ctx` on globally pooled `{P3, P4, P5}` descriptors.
    pub proj_in: [Linear; 3],
    /// Unconstrained `3×3` Sinkhorn-Knopp logits stored flat as `[9]` (1-D so `StandardGroups`
    /// keeps it out of weight decay and Muon orthogonalization), initialized to `4.0 · I_3`.
    pub mix_logits: Tensor,
    /// Zero-initialized per-level output FiLM projections `d_ctx → c_l` (`1 + tanh(out(z_mix))`).
    pub proj_out: [Linear; 3],
    /// Channel widths `[c_p3, c_p4, c_p5]`.
    pub channels: [usize; 3],
    /// Shared cross-scale context descriptor width `d_ctx`.
    pub d_ctx: usize,
    /// Inference-only cache of the `[3, 3]` F32 Sinkhorn matrix `H` keyed by `mix_logits` state
    /// (skipped by `visit_tensors` so `.folo` serialization and module state stay unchanged).
    h_cache: RwLock<Option<CachedMixingMatrix>>,
}

impl BirkhoffNeckMix {
    /// Default compact descriptor width `d_ctx` for pyramid channels `[c_p3, c_p4, c_p5]`:
    /// `(c_p3 / 4).clamp(16, 48)` (`16` on `folo2-n`, `32` on `s`, `48` on `m/l/x`).
    pub fn default_d_ctx(channels: [usize; 3]) -> usize {
        (channels[0] / 4).clamp(16, 48)
    }

    /// Build a step-0-identity `BirkhoffNeckMix` for `[c_p3, c_p4, c_p5]` with shared descriptor width `d_ctx`.
    pub fn new(channels: [usize; 3], d_ctx: usize, init_ctx: &mut Init) -> Result<Self> {
        if d_ctx == 0 || channels.contains(&0) {
            return Err(Error::Invalid(format!(
                "BirkhoffNeckMix::new: channels {channels:?} and d_ctx {d_ctx} must be positive"
            )));
        }
        let proj_in = [
            Linear::new(channels[0], d_ctx, true, init_ctx.rng),
            Linear::new(channels[1], d_ctx, true, init_ctx.rng),
            Linear::new(channels[2], d_ctx, true, init_ctx.rng),
        ];
        let mut init_logits = [0.0f32; 9];
        init_logits[0] = BIRKHOFF_DIAG_INIT;
        init_logits[4] = BIRKHOFF_DIAG_INIT;
        init_logits[8] = BIRKHOFF_DIAG_INIT;
        let mix_logits = Tensor::from_slice(&init_logits, [9])?.requires_grad_();
        let make_zero_linear = |c_out: usize, rng: &mut folo_core::rng::Rng| -> Result<Linear> {
            let lin = Linear::new(d_ctx, c_out, true, rng);
            init::constant_(&lin.weight, 0.0)?;
            if let Some(b) = &lin.bias {
                init::constant_(b, 0.0)?;
            }
            Ok(lin)
        };
        let proj_out = [
            make_zero_linear(channels[0], init_ctx.rng)?,
            make_zero_linear(channels[1], init_ctx.rng)?,
            make_zero_linear(channels[2], init_ctx.rng)?,
        ];
        Ok(Self { proj_in, mix_logits, proj_out, channels, d_ctx, h_cache: RwLock::new(None) })
    }

    /// Compute the active `[3, 3]` Birkhoff doubly-stochastic mixing matrix `H` in `F32`, returning an
    /// independent tensor so caller mutations cannot poison internal inference caches.
    pub fn mixing_matrix(&self) -> Result<Tensor> {
        if is_grad_enabled() {
            return sinkhorn_knopp_3x3(&self.mix_logits.reshape([3, 3])?);
        }
        let cached = self.cached_mixing_matrix()?;
        let _g = no_grad();
        let copy = Tensor::zeros_with(cached.shape(), cached.dtype(), cached.device())?;
        copy.copy_from(&cached)?;
        Ok(copy)
    }

    /// Return the internal cached `[3, 3]` `F32` Sinkhorn matrix `H` during inference (`!is_grad_enabled()`),
    /// keyed by `(device, dtype, tensor_id, storage_version)`. Kept crate-private so external callers cannot
    /// mutate the cached storage cell in place.
    pub(crate) fn cached_mixing_matrix(&self) -> Result<Tensor> {
        if is_grad_enabled() {
            return sinkhorn_knopp_3x3(&self.mix_logits.reshape([3, 3])?);
        }
        let key = (
            self.mix_logits.device(),
            self.mix_logits.dtype(),
            self.mix_logits.id(),
            self.mix_logits.storage_version(),
        );
        {
            let guard = self.h_cache.read().expect("mhc h_cache lock");
            if let Some(c) = guard.as_ref()
                && (c.device, c.dtype, c.id, c.version) == key
            {
                return Ok(c.h.clone());
            }
        }
        let h = {
            let _g = no_grad();
            sinkhorn_knopp_3x3(&self.mix_logits.reshape([3, 3])?)?
        };
        let mut guard = self.h_cache.write().expect("mhc h_cache lock");
        if let Some(c) = guard.as_ref()
            && (c.device, c.dtype, c.id, c.version) == key
        {
            return Ok(c.h.clone());
        }
        *guard =
            Some(CachedMixingMatrix { device: key.0, dtype: key.1, id: key.2, version: key.3, h: h.clone() });
        Ok(h)
    }

    /// Compute `[g_mhc_p3, g_mhc_p4, g_mhc_p5]` (`1 + tanh(proj_out[l]((H Z)_l))`, each `[b * c_l]`)
    /// directly on CPU `F32` slices from per-level spatial means `means[l]` (`[b * c_l]`), returning
    /// `Ok(None)` if weights are not CPU `F32` or grad is enabled.
    pub(crate) fn compute_mhc_gates_from_means_cpu(
        &self,
        means: [&[f32]; 3],
        b: usize,
    ) -> Result<Option<[Vec<f32>; 3]>> {
        if is_grad_enabled() || b == 0 {
            return Ok(None);
        }
        let d = self.d_ctx;
        for l in 0..3 {
            let c = self.channels[l];
            if means[l].len() != b * c
                || !is_cpu_f32(&self.proj_in[l].weight, &[d, c])
                || self.proj_in[l].bias.as_ref().is_some_and(|t| !is_cpu_f32(t, &[d]))
                || !is_cpu_f32(&self.proj_out[l].weight, &[c, d])
                || self.proj_out[l].bias.as_ref().is_some_and(|t| !is_cpu_f32(t, &[c]))
            {
                return Ok(None);
            }
        }
        if !self.mix_logits.device().is_cpu() {
            return Ok(None);
        }
        let h_t = self.cached_mixing_matrix()?;
        let mut h_vals = [0.0f32; 9];
        h_t.with_f32_slice(|hs| h_vals.copy_from_slice(&hs[..9]))?;

        // z[l]: [b, d_ctx]
        let mut z = [vec![0.0f32; b * d], vec![0.0f32; b * d], vec![0.0f32; b * d]];
        for l in 0..3 {
            let c = self.channels[l];
            let lin = &self.proj_in[l];
            let bias = BorrowedF32::prepare_opt(lin.bias.as_ref(), &[&lin.weight])?;
            lin.weight.with_f32_slice(|ws| {
                BorrowedF32::with_opt_slice(bias.as_ref(), |bs| {
                    for bi in 0..b {
                        let s_row = &means[l][bi * c..(bi + 1) * c];
                        let z_row = &mut z[l][bi * d..(bi + 1) * d];
                        for r in 0..d {
                            let wr = &ws[r * c..(r + 1) * c];
                            let mut acc = 0.0f32;
                            for (&wv, &sv) in wr.iter().zip(s_row) {
                                acc = wv.mul_add(sv, acc);
                            }
                            let v = acc + bs.map_or(0.0, |b_s| b_s[r]);
                            z_row[r] = folo_core::cpu::silu(v);
                        }
                    }
                    Ok(())
                })
            })??;
        }

        // z_mix[l][bi, j] = sum_k H[l, k] * z[k][bi, j], then proj_out[l] + 1 + tanh
        let mut gates = [
            vec![0.0f32; b * self.channels[0]],
            vec![0.0f32; b * self.channels[1]],
            vec![0.0f32; b * self.channels[2]],
        ];
        let mut z_mix_row = vec![0.0f32; d];
        for l in 0..3 {
            let c = self.channels[l];
            let lin = &self.proj_out[l];
            let bias = BorrowedF32::prepare_opt(lin.bias.as_ref(), &[&lin.weight])?;
            let [h0, h1, h2] = [h_vals[l * 3], h_vals[l * 3 + 1], h_vals[l * 3 + 2]];
            lin.weight.with_f32_slice(|ws| {
                BorrowedF32::with_opt_slice(bias.as_ref(), |bs| {
                    for bi in 0..b {
                        let (z0, z1, z2) = (
                            &z[0][bi * d..(bi + 1) * d],
                            &z[1][bi * d..(bi + 1) * d],
                            &z[2][bi * d..(bi + 1) * d],
                        );
                        for j in 0..d {
                            z_mix_row[j] = h0 * z0[j] + h1 * z1[j] + h2 * z2[j];
                        }
                        attn_simd::fullpad_gate_values_row(
                            ws,
                            bs,
                            &z_mix_row,
                            c,
                            d,
                            &mut gates[l][bi * c..(bi + 1) * c],
                        );
                    }
                    Ok(())
                })
            })??;
        }
        Ok(Some(gates))
    }

    fn validate_feats(&self, feats: &[Tensor; 3]) -> Result<(usize, [usize; 3])> {
        let mut batch = None;
        let mut hws = [0usize; 3];
        for (l, feat) in feats.iter().enumerate() {
            let (b, c, h, w) = feat.dims4().map_err(|_| {
                Error::Invalid(format!("BirkhoffNeckMix: level {l} expected NCHW, got {:?}", feat.dims()))
            })?;
            if c != self.channels[l] {
                return Err(Error::Invalid(format!(
                    "BirkhoffNeckMix: level {l} channels {c} != expected {}",
                    self.channels[l]
                )));
            }
            if let Some(b0) = batch
                && b0 != b
            {
                return Err(Error::Invalid(format!(
                    "BirkhoffNeckMix: level {l} batch {b} != level 0 batch {b0}"
                )));
            }
            batch = Some(b);
            hws[l] = h * w;
        }
        Ok((batch.expect("3 levels"), hws))
    }

    /// Fused `FullPadGate × BirkhoffNeckMix` over raw `[out3_raw, out4_raw, out5]` neck outputs.
    ///
    /// Exploits linearity of spatial mean (`mean(g_pad * x) == g_pad * mean(x)`) during inference
    /// (`!is_grad_enabled()`) so each pyramid level is scaled ONCE by `g_pad * g_mhc` (eliminating
    /// separate `FullPadGate` full-resolution passes and `F16 ↔ F32` casts). Under `F16` inference,
    /// this fusion intentionally computes spatial mean and combined gate scaling in `F32` without an
    /// intermediate `F16` saturation round-trip. Under `is_grad_enabled()`, executes the exact unfused
    /// differentiable graph.
    pub(crate) fn forward_with_fullpad(
        &self,
        feats: [Tensor; 3],
        pads: [Option<&FullPadGate>; 2],
        g_scene: &Tensor,
    ) -> Result<[Tensor; 3]> {
        if is_grad_enabled() {
            let [p3_raw, p4_raw, out5] = feats;
            let p3 = match pads[0] {
                Some(g) => g.forward(&p3_raw, g_scene)?,
                None => p3_raw,
            };
            let p4 = match pads[1] {
                Some(g) => g.forward(&p4_raw, g_scene)?,
                None => p4_raw,
            };
            return self.forward([p3, p4, out5]);
        }
        let (b, hws) = self.validate_feats(&feats)?;
        if let Some(out) = self.forward_cpu_f32_fused(&feats, b, hws, Some((pads, g_scene)))? {
            return Ok(out);
        }
        let pad_gates: [Option<Tensor>; 3] = [
            pads[0].map(|g| g.gate_tensor_f32(g_scene)).transpose()?,
            pads[1].map(|g| g.gate_tensor_f32(g_scene)).transpose()?,
            None,
        ];
        self.forward_generic_with_pad_gates(feats, b, pad_gates)
    }

    fn forward_cpu_f32_fused(
        &self,
        feats: &[Tensor; 3],
        b: usize,
        hws: [usize; 3],
        fullpad: Option<([Option<&FullPadGate>; 2], &Tensor)>,
    ) -> Result<Option<[Tensor; 3]>> {
        if is_grad_enabled()
            || b == 0
            || hws.contains(&0)
            || !feats.iter().all(|f| f.device().is_cpu() && f.dtype() == DType::F32)
        {
            return Ok(None);
        }
        let mut g_pad: [Option<Vec<f32>>; 3] = [None, None, None];
        if let Some((pads, g_scene)) = fullpad {
            for l in 0..2 {
                if let Some(pad) = pads[l] {
                    let mut buf = vec![0.0f32; b * self.channels[l]];
                    if !pad.gate_values_cpu(g_scene, b, self.channels[l], &mut buf)? {
                        return Ok(None);
                    }
                    g_pad[l] = Some(buf);
                }
            }
        }
        // Materialise contiguous buffers outside Rayon so no storage read guard is held across a strided copy.
        let contig = [feats[0].contiguous()?, feats[1].contiguous()?, feats[2].contiguous()?];
        // Compute spatial means per level in parallel across the 3 distinct tensors (serial inside
        // each `with_f32_slice` so no storage `RwLockReadGuard` is ever held across Rayon work).
        let means: Vec<Vec<f32>> = (0..3)
            .into_par_iter()
            .map(|l| -> Result<Vec<f32>> {
                let c = self.channels[l];
                let hw = hws[l];
                let inv_hw = 1.0 / hw as f32;
                let mut m = vec![0.0f32; b * c];
                contig[l].with_f32_slice(|fs| {
                    for (idx, dst) in m.iter_mut().enumerate() {
                        *dst = sum_f32_slice(&fs[idx * hw..(idx + 1) * hw]) * inv_hw;
                    }
                })?;
                if let Some(gp) = &g_pad[l] {
                    for (mv, &gv) in m.iter_mut().zip(gp) {
                        *mv *= gv;
                    }
                }
                Ok(m)
            })
            .collect::<Result<_>>()?;
        let Some(mut gates) = self.compute_mhc_gates_from_means_cpu([&means[0], &means[1], &means[2]], b)?
        else {
            return Ok(None);
        };
        for l in 0..2 {
            if let Some(gp) = &g_pad[l] {
                for (gm, &gv) in gates[l].iter_mut().zip(gp) {
                    *gm *= gv;
                }
            }
        }
        // Single fused scaling pass per level (parallel across the 3 distinct tensors, serial inside
        // each `with_f32_slice`).
        let outs: Vec<Tensor> = (0..3)
            .into_par_iter()
            .map(|l| -> Result<Tensor> {
                let (_, c, h, w) = contig[l].dims4()?;
                let hw = h * w;
                let g = &gates[l];
                let mut out = folo_core::cpu::take_buffer(b * c * hw);
                contig[l].with_f32_slice(|fs| {
                    for (idx, dst) in out.chunks_exact_mut(hw).enumerate() {
                        scale_f32_plane(&fs[idx * hw..(idx + 1) * hw], g[idx], dst);
                    }
                })?;
                Ok(Tensor::from_vec(out, [b, c, h, w])?)
            })
            .collect::<Result<_>>()?;
        Ok(Some(outs.try_into().expect("3 mixed feature maps")))
    }

    fn forward_generic_with_pad_gates(
        &self,
        feats: [Tensor; 3],
        b: usize,
        pad_gates: [Option<Tensor>; 3],
    ) -> Result<[Tensor; 3]> {
        let mut zs = Vec::with_capacity(3);
        for l in 0..3 {
            let raw_mean = to_f32_if_needed(feats[l].mean([2usize, 3usize], false)?)?;
            let s = match &pad_gates[l] {
                Some(gp) => raw_mean.mul(gp)?,
                None => raw_mean,
            };
            let lin = &self.proj_in[l];
            let z = to_f32_if_needed(lin.forward(&cast_if_no_autocast(&s, lin.weight.dtype())?)?)?.silu()?;
            zs.push(z.unsqueeze(1)?);
        }
        let z_stack = Tensor::cat(&[&zs[0], &zs[1], &zs[2]], 1)?; // [B, 3, d_ctx]
        let h = self.cached_mixing_matrix()?; // [3, 3]
        let z_mix =
            folo_core::with_autocast(false, || h.unsqueeze(0)?.broadcast_to([b, 3, 3])?.matmul(&z_stack))?; // [B, 3, d_ctx]

        let mut outs = Vec::with_capacity(3);
        for (l, feat) in feats.into_iter().enumerate() {
            let zl = z_mix.narrow(1, l, 1)?.squeeze(1)?;
            let lin = &self.proj_out[l];
            let delta =
                to_f32_if_needed(lin.forward(&cast_if_no_autocast(&zl, lin.weight.dtype())?)?)?.tanh()?;
            let gate_mhc = delta.add_scalar(1.0)?;
            let gate_2d = match &pad_gates[l] {
                Some(gp) => gp.mul(&gate_mhc)?,
                None => gate_mhc,
            };
            outs.push(scale_feature_with_f32_gate(&feat, &gate_2d)?);
        }
        Ok(outs.try_into().expect("3 mixed feature maps"))
    }

    /// Mix `{P3, P4, P5}` scene descriptors through the `3×3` Birkhoff matrix and apply bounded
    /// FiLM modulation `P_l' = P_l * (1 + tanh(proj_out[l]((H Z)_l)))`.
    pub fn forward(&self, feats: [Tensor; 3]) -> Result<[Tensor; 3]> {
        let (b, hws) = self.validate_feats(&feats)?;
        if let Some(out) = self.forward_cpu_f32_fused(&feats, b, hws, None)? {
            return Ok(out);
        }
        self.forward_generic_with_pad_gates(feats, b, [None, None, None])
    }
}

/// Scale NCHW `feat` (`F32` or `F16`) by per-`(batch, channel)` `F32` `gate` (`[B, C]`), using the
/// single-dispatch GPU `channel_scale_f32_gate` kernel during inference when available.
pub(crate) fn scale_feature_with_f32_gate(feat: &Tensor, gate_bc: &Tensor) -> Result<Tensor> {
    if !is_grad_enabled()
        && !feat.device().is_cpu()
        && let Some(y) = folo_gpu::try_channel_scale_f32_gate(feat, gate_bc)?
    {
        return Ok(y);
    }
    let (b, c, _, _) = feat.dims4()?;
    let gate = gate_bc.reshape([b, c, 1, 1])?;
    let dt = feat.dtype();
    if dt == DType::F32 {
        Ok(feat.mul(&gate)?)
    } else {
        Ok(feat.to_dtype(DType::F32)?.mul(&gate)?.to_dtype(dt)?)
    }
}

#[inline]
pub(crate) fn sum_f32_slice(src: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if attn_simd::has_avx2_fma() && src.len() >= 8 {
        // SAFETY: AVX2 detected above.
        return unsafe { sum_f32_slice_avx2(src) };
    }
    src.iter().copied().sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn sum_f32_slice_avx2(src: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let len = src.len();
    let ptr = src.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0;
    // SAFETY: loop bounds ensure `i + 16 <= len` and `i + 8 <= len`.
    unsafe {
        while i + 16 <= len {
            acc0 = _mm256_add_ps(acc0, _mm256_loadu_ps(ptr.add(i)));
            acc1 = _mm256_add_ps(acc1, _mm256_loadu_ps(ptr.add(i + 8)));
            i += 16;
        }
        while i + 8 <= len {
            acc0 = _mm256_add_ps(acc0, _mm256_loadu_ps(ptr.add(i)));
            i += 8;
        }
    }
    let v = _mm256_add_ps(acc0, acc1);
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let s1 = _mm_add_ps(lo, hi);
    let s2 = _mm_add_ps(s1, _mm_movehl_ps(s1, s1));
    let mut sum = _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps::<1>(s2, s2)));
    for &x in &src[i..] {
        sum += x;
    }
    sum
}

#[inline]
pub(crate) fn scale_f32_plane(src: &[f32], g: f32, dst: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if attn_simd::has_avx2_fma() && src.len() >= 8 {
        // SAFETY: AVX2 detected above and caller passes matching slices.
        unsafe { scale_f32_plane_avx2(src, g, dst) };
        return;
    }
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = s * g;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn scale_f32_plane_avx2(src: &[f32], g: f32, dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let len = src.len().min(dst.len());
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let vg = _mm256_set1_ps(g);
    let mut i = 0;
    // SAFETY: loop bounds ensure `i + 16 <= len` and `i + 8 <= len`.
    unsafe {
        while i + 16 <= len {
            _mm256_storeu_ps(dp.add(i), _mm256_mul_ps(_mm256_loadu_ps(sp.add(i)), vg));
            _mm256_storeu_ps(dp.add(i + 8), _mm256_mul_ps(_mm256_loadu_ps(sp.add(i + 8)), vg));
            i += 16;
        }
        while i + 8 <= len {
            _mm256_storeu_ps(dp.add(i), _mm256_mul_ps(_mm256_loadu_ps(sp.add(i)), vg));
            i += 8;
        }
    }
    for (d, &s) in dst[i..len].iter_mut().zip(&src[i..len]) {
        *d = s * g;
    }
}

impl Module for BirkhoffNeckMix {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        f("mix_logits", &self.mix_logits, TensorKind::Parameter);
    }

    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        for l in 0..3 {
            f(IN_NAMES[l], &self.proj_in[l]);
            f(OUT_NAMES[l], &self.proj_out[l]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use folo_core::rng::Rng;
    use folo_core::testing::{GradCheck, grad_check_with};

    /// Spectral norm `||H||_2` of a 3×3 matrix via power iteration on `H^T H`.
    fn spectral_norm_3x3(h: &[f32]) -> f64 {
        let mut g = [[0.0f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    g[i][j] += f64::from(h[k * 3 + i]) * f64::from(h[k * 3 + j]);
                }
            }
        }
        let mut v = [1.0f64 / 3.0f64.sqrt(); 3];
        let mut lam = 0.0;
        for _ in 0..64 {
            let mut w = [0.0f64; 3];
            for i in 0..3 {
                w[i] = g[i][0] * v[0] + g[i][1] * v[1] + g[i][2] * v[2];
            }
            let n = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt();
            lam = n;
            if n > 0.0 {
                v = [w[0] / n, w[1] / n, w[2] / n];
            }
        }
        lam.sqrt()
    }

    #[test]
    fn birkhoff_doubly_stochastic_spectral_bound_and_step0_identity() {
        let mut rng = Rng::seed(41);
        let mhc = BirkhoffNeckMix::new([64, 128, 192], 16, &mut Init::new(&mut rng)).unwrap();
        assert_eq!(mhc.num_parameters(), 12_729);

        // Near-identity doubly-stochastic H at init
        let h0 = mhc.mixing_matrix().unwrap().to_vec::<f32>().unwrap();
        assert!(h0[0] > 0.96 && h0[4] > 0.96 && h0[8] > 0.96);
        assert!(h0.iter().all(|&v| v >= 0.0));
        for i in 0..3 {
            let rsum: f32 = (0..3).map(|j| h0[i * 3 + j]).sum();
            let csum: f32 = (0..3).map(|j| h0[j * 3 + i]).sum();
            assert!((rsum - 1.0).abs() < 1e-5 && (csum - 1.0).abs() < 1e-5);
        }
        assert!(spectral_norm_3x3(&h0) <= 1.0 + 1e-5);

        // Step-0 exact identity on pyramid features
        let feats = [
            Tensor::rand_uniform([2, 64, 8, 8], -1.0, 1.0, &mut rng),
            Tensor::rand_uniform([2, 128, 4, 4], -1.0, 1.0, &mut rng),
            Tensor::rand_uniform([2, 192, 2, 2], -1.0, 1.0, &mut rng),
        ];
        let out = mhc.forward(feats.clone()).unwrap();
        for l in 0..3 {
            assert_eq!(out[l].to_vec::<f32>().unwrap(), feats[l].to_vec::<f32>().unwrap());
        }

        // Doubly-stochastic & spectral norm <= 1 across typical learned logits [-2, 2]
        for seed in 0..12u64 {
            let l = Tensor::rand_uniform([3, 3], -2.0, 2.0, &mut Rng::seed(seed + 100));
            let hv = sinkhorn_knopp_3x3(&l).unwrap().to_vec::<f32>().unwrap();
            assert!(hv.iter().all(|&v| v.is_finite() && v >= 0.0));
            for i in 0..3 {
                let rsum: f32 = (0..3).map(|j| hv[i * 3 + j]).sum();
                let csum: f32 = (0..3).map(|j| hv[j * 3 + i]).sum();
                assert!((rsum - 1.0).abs() < 1e-5, "row {i} sum = {rsum}");
                assert!((csum - 1.0).abs() < 0.025, "col {i} sum = {csum}");
            }
            let sn = spectral_norm_3x3(&hv);
            assert!(sn <= 1.015, "spectral norm {sn} exceeded 1.015");
        }
        // Extreme dynamic range [-4, 4]: stays finite, non-negative, row-exact, and strictly contracts col error
        for seed in 0..6u64 {
            let l = Tensor::rand_uniform([3, 3], -4.0, 4.0, &mut Rng::seed(seed + 200));
            let s0 = l.softmax(1).unwrap().to_vec::<f32>().unwrap();
            let err0: f32 =
                (0..3).map(|i| ((0..3).map(|j| s0[j * 3 + i]).sum::<f32>() - 1.0).abs()).fold(0.0, f32::max);
            let hv = sinkhorn_knopp_3x3(&l).unwrap().to_vec::<f32>().unwrap();
            assert!(hv.iter().all(|&v| v.is_finite() && v >= 0.0));
            let mut err4 = 0.0f32;
            for i in 0..3 {
                let rsum: f32 = (0..3).map(|j| hv[i * 3 + j]).sum();
                let csum: f32 = (0..3).map(|j| hv[j * 3 + i]).sum();
                assert!((rsum - 1.0).abs() < 1e-5, "extreme row {i} sum = {rsum}");
                err4 = err4.max((csum - 1.0).abs());
            }
            assert!(err4 < err0.min(0.25), "expected contraction: err4={err4}, err0={err0}");
            let sn = spectral_norm_3x3(&hv);
            assert!(sn <= 1.15, "extreme spectral norm {sn} exceeded bound");
        }
    }

    #[test]
    fn birkhoff_neck_mix_finite_difference_grad_check() {
        let mut rng = Rng::seed(53);
        let mhc = BirkhoffNeckMix::new([4, 6, 8], 4, &mut Init::new(&mut rng)).unwrap();
        init::copy_(&mhc.mix_logits, &Tensor::rand_uniform([9], -1.5, 1.5, &mut rng)).unwrap();
        for lin in &mhc.proj_out {
            init::copy_(
                &lin.weight,
                &Tensor::rand_uniform(lin.weight.shape().clone(), -0.35, 0.35, &mut rng),
            )
            .unwrap();
            init::copy_(
                lin.bias.as_ref().unwrap(),
                &Tensor::rand_uniform(lin.bias.as_ref().unwrap().shape().clone(), -0.2, 0.2, &mut rng),
            )
            .unwrap();
        }
        let inputs = [
            Tensor::rand_uniform([1, 4, 4, 4], -0.8, 0.8, &mut rng),
            Tensor::rand_uniform([1, 6, 2, 2], -0.8, 0.8, &mut rng),
            Tensor::rand_uniform([1, 8, 2, 2], -0.8, 0.8, &mut rng),
        ];
        let weights = [
            Tensor::randn([1, 4, 4, 4], 0.0, 0.3, &mut rng),
            Tensor::randn([1, 6, 2, 2], 0.0, 0.3, &mut rng),
            Tensor::randn([1, 8, 2, 2], 0.0, 0.3, &mut rng),
        ];
        let opts = GradCheck { eps: 5e-3, atol: 3e-3, rtol: 2e-2, max_checks: 32, seed: 59 };
        grad_check_with(
            |v| {
                let outs = mhc
                    .forward([v[0].clone(), v[1].clone(), v[2].clone()])
                    .map_err(|e| folo_core::Error::Autograd(e.to_string()))?;
                outs[0]
                    .mul(&weights[0])?
                    .mean_all()?
                    .add(&outs[1].mul(&weights[1])?.mean_all()?)?
                    .add(&outs[2].mul(&weights[2])?.mean_all()?)
            },
            &inputs,
            &opts,
        )
        .unwrap();

        // Direct finite-difference check on Sinkhorn-Knopp logits themselves
        let l_probe = Tensor::rand_uniform([3, 3], -1.5, 1.5, &mut rng);
        let w_h = Tensor::randn([3, 3], 0.0, 0.5, &mut rng);
        grad_check_with(
            |v| {
                sinkhorn_knopp_3x3(&v[0])
                    .map_err(|e| folo_core::Error::Autograd(e.to_string()))?
                    .mul(&w_h)?
                    .sum_all()
            },
            &[l_probe],
            &opts,
        )
        .unwrap();

        // Verify all module parameters receive finite non-zero gradients
        let outs = mhc.forward(inputs).unwrap();
        let loss = outs[0]
            .mul(&weights[0])
            .unwrap()
            .mean_all()
            .unwrap()
            .add(&outs[1].mul(&weights[1]).unwrap().mean_all().unwrap())
            .unwrap()
            .add(&outs[2].mul(&weights[2]).unwrap().mean_all().unwrap())
            .unwrap();
        let grads = loss.backward().unwrap();
        for (name, p) in mhc.named_parameters() {
            let g = grads.get(&p).unwrap_or_else(|| panic!("missing grad for {name}"));
            let vals = g.to_vec::<f32>().unwrap();
            assert!(
                vals.iter().all(|v| v.is_finite()) && vals.iter().any(|v| v.abs() > 1e-7),
                "non-finite or zero grad on {name}"
            );
        }
    }

    #[test]
    fn mhc_sinkhorn_cache_invalidation_and_fullpad_fusion_parity() {
        let mut rng = Rng::seed(2027);
        let mut init_ctx = Init::new(&mut rng);
        let mut mhc = BirkhoffNeckMix::new([16, 24, 32], 12, &mut init_ctx).unwrap();
        let mut pad3 = FullPadGate::new(16, 16, &mut init_ctx).unwrap();
        let mut pad4 = FullPadGate::new(16, 24, &mut init_ctx).unwrap();
        init::copy_(&mhc.mix_logits, &Tensor::rand_uniform([9], -1.2, 1.2, &mut rng)).unwrap();
        for lin in &mhc.proj_out {
            init::copy_(
                &lin.weight,
                &Tensor::rand_uniform(lin.weight.shape().clone(), -0.25, 0.25, &mut rng),
            )
            .unwrap();
            init::copy_(
                lin.bias.as_ref().unwrap(),
                &Tensor::rand_uniform(lin.bias.as_ref().unwrap().shape().clone(), -0.1, 0.1, &mut rng),
            )
            .unwrap();
        }
        for pad in [&pad3, &pad4] {
            init::copy_(
                &pad.proj.weight,
                &Tensor::rand_uniform(pad.proj.weight.shape().clone(), -0.2, 0.2, &mut rng),
            )
            .unwrap();
            init::copy_(
                pad.proj.bias.as_ref().unwrap(),
                &Tensor::rand_uniform(pad.proj.bias.as_ref().unwrap().shape().clone(), -0.1, 0.1, &mut rng),
            )
            .unwrap();
        }
        // 1. Sinkhorn H cache hit, external mutation isolation, and invalidation on mix_logits copy_from
        {
            let _g = folo_core::no_grad();
            let h1 = mhc.cached_mixing_matrix().unwrap();
            let h2 = mhc.cached_mixing_matrix().unwrap();
            assert_eq!(h1.id(), h2.id(), "expected cached Sinkhorn H reuse on second call");
            // Public `mixing_matrix()` returns an independent tensor so caller mutations cannot poison cache.
            let pub_h = mhc.mixing_matrix().unwrap();
            assert!(!pub_h.same_storage(&h1), "public mixing_matrix() must not alias cached H storage");
            let before_vals = h1.to_vec::<f32>().unwrap();
            pub_h.fill_assign(99.0).unwrap();
            assert_eq!(mhc.cached_mixing_matrix().unwrap().to_vec::<f32>().unwrap(), before_vals);
            init::copy_(&mhc.mix_logits, &Tensor::rand_uniform([9], -1.5, 1.5, &mut rng)).unwrap();
            let h3 = mhc.cached_mixing_matrix().unwrap();
            assert_ne!(h1.id(), h3.id(), "mix_logits update must invalidate Sinkhorn H cache");
            let h_ref = sinkhorn_knopp_3x3(&mhc.mix_logits.reshape([3, 3]).unwrap()).unwrap();
            for (a, b) in h3.to_vec::<f32>().unwrap().iter().zip(h_ref.to_vec::<f32>().unwrap()) {
                assert!((a - b).abs() < 1e-6);
            }
        }
        // 2. FullPadGate x BirkhoffNeckMix fused CPU F32 matches unfused reference
        let f3 = Tensor::rand_uniform([2, 16, 8, 8], -1.0, 1.0, &mut rng);
        let f4 = Tensor::rand_uniform([2, 24, 4, 4], -1.0, 1.0, &mut rng);
        let f5 = Tensor::rand_uniform([2, 32, 2, 2], -1.0, 1.0, &mut rng);
        let g_scene = Tensor::rand_uniform([2, 16], -1.0, 1.0, &mut rng);
        let ref_outs = {
            // Training-mode path computes explicit unfused FullPadGate -> BirkhoffNeckMix.
            let p3 = pad3.forward(&f3, &g_scene).unwrap();
            let p4 = pad4.forward(&f4, &g_scene).unwrap();
            mhc.forward([p3, p4, f5.clone()]).unwrap()
        };
        let fused_cpu = {
            let _g = folo_core::no_grad();
            mhc.forward_with_fullpad(
                [f3.clone(), f4.clone(), f5.clone()],
                [Some(&pad3), Some(&pad4)],
                &g_scene,
            )
            .unwrap()
        };
        for l in 0..3 {
            for (a, b) in
                fused_cpu[l].to_vec::<f32>().unwrap().iter().zip(ref_outs[l].to_vec::<f32>().unwrap())
            {
                assert!((a - b).abs() < 1e-5, "cpu fullpad x mhc mismatch l={l}: {a} vs {b}");
            }
        }
        // 3. GPU F32 + F16 parity (skipped when no hardware GPU)
        let Ok(ctx) = folo_gpu::GpuContext::shared() else { return };
        if ctx.summary().device_type == "Cpu" {
            return;
        }
        let Ok(dev) = folo_gpu::init() else { return };
        mhc.to_device(dev).unwrap();
        pad3.to_device(dev).unwrap();
        pad4.to_device(dev).unwrap();
        let (f3g, f4g, f5g, gsg) = (
            f3.to_device(dev).unwrap(),
            f4.to_device(dev).unwrap(),
            f5.to_device(dev).unwrap(),
            g_scene.to_device(dev).unwrap(),
        );
        let fused_gpu = {
            let _g = folo_core::no_grad();
            mhc.forward_with_fullpad(
                [f3g.clone(), f4g.clone(), f5g.clone()],
                [Some(&pad3), Some(&pad4)],
                &gsg,
            )
            .unwrap()
        };
        for l in 0..3 {
            let got = fused_gpu[l].to_device(folo_core::Device::Cpu).unwrap().to_vec::<f32>().unwrap();
            for (a, b) in got.iter().zip(ref_outs[l].to_vec::<f32>().unwrap()) {
                assert!((a - b).abs() < 1e-4, "gpu f32 fullpad x mhc mismatch l={l}: {a} vs {b}");
            }
        }
        if ctx.caps().shader_f16 {
            mhc.to_dtype(DType::F16).unwrap();
            pad3.to_dtype(DType::F16).unwrap();
            pad4.to_dtype(DType::F16).unwrap();
            let f16_in = [
                f3g.to_dtype(DType::F16).unwrap(),
                f4g.to_dtype(DType::F16).unwrap(),
                f5g.to_dtype(DType::F16).unwrap(),
            ];
            let gs16 = gsg.to_dtype(DType::F16).unwrap();
            let fused_f16 = {
                let _g = folo_core::no_grad();
                mhc.forward_with_fullpad(f16_in.clone(), [Some(&pad3), Some(&pad4)], &gs16).unwrap()
            };
            let unfused_f16 = {
                let _g = folo_core::no_grad();
                let p3 = pad3.forward(&f16_in[0], &gs16).unwrap();
                let p4 = pad4.forward(&f16_in[1], &gs16).unwrap();
                mhc.forward([p3, p4, f16_in[2].clone()]).unwrap()
            };
            for l in 0..3 {
                assert_eq!(fused_f16[l].dtype(), DType::F16);
                let got = fused_f16[l]
                    .to_dtype(DType::F32)
                    .unwrap()
                    .to_device(folo_core::Device::Cpu)
                    .unwrap()
                    .to_vec::<f32>()
                    .unwrap();
                let unf = unfused_f16[l]
                    .to_dtype(DType::F32)
                    .unwrap()
                    .to_device(folo_core::Device::Cpu)
                    .unwrap()
                    .to_vec::<f32>()
                    .unwrap();
                for ((a, b), u) in got.iter().zip(ref_outs[l].to_vec::<f32>().unwrap()).zip(&unf) {
                    assert!((a - b).abs() < 5e-3, "gpu f16 vs f32 fullpad x mhc l={l}: {a} vs {b}");
                    assert!((a - u).abs() < 5e-3, "gpu f16 fused vs unfused fullpad x mhc l={l}: {a} vs {u}");
                }
            }
        }
    }
}
