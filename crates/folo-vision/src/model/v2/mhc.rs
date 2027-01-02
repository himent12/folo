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

use folo_core::{DType, Device, Tensor, TensorId, is_grad_enabled, with_autocast, with_no_grad};
use folo_nn::{Error, Forward, Linear, Module, Result, TensorKind};
use rayon::prelude::*;

use crate::model::attn_simd::{self, BorrowedF32, is_cpu_f32};
use crate::model::blocks::Init;
use crate::model::init::LayerInit;
use crate::model::v2::blocks::FullPadGate;

const IN_NAMES: [&str; 3] = ["in_p3", "in_p4", "in_p5"];
const OUT_NAMES: [&str; 3] = ["out_p3", "out_p4", "out_p5"];

/// Number of alternating column/row Sinkhorn-Knopp normalizations after log-stabilized softmax.
pub const SINKHORN_STEPS: usize = 4;

/// Diagonal logit bias at initialization (`exp(4) / (exp(4) + 2) ≈ 0.965`, near `I_3`).
const BIRKHOFF_DIAG_INIT: f32 = 4.0;

/// Small additive denominator guard inside Sinkhorn-Knopp normalization steps.
pub(crate) const SINKHORN_EPS: f32 = 1e-7;

use super::{cast_if_no_autocast, to_f32 as to_f32_if_needed};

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
    with_autocast(false, || -> Result<Tensor> {
        let mut m = to_f32_if_needed(logits.clone())?.softmax(1)?;
        for _ in 0..SINKHORN_STEPS {
            m = m.div(&m.sum(0, true)?.add_scalar(SINKHORN_EPS)?)?;
            m = m.div(&m.sum(1, true)?.add_scalar(SINKHORN_EPS)?)?;
        }
        // Exact differentiable Birkhoff marginal completion so H >= 0, H 1 = 1, H^T 1 = 1, ||H||_2 <= 1.
        let one = Tensor::full_with([1, 1], 1.0, DType::F32, m.device())?;
        for dim in [1usize, 0] {
            let s = m.sum(dim, true)?;
            m = m.div(&s.gt_scalar(1.0)?.where_cond(&s, &one)?)?;
        }
        let (u, v) = (one.sub(&m.sum(1, true)?)?.relu()?, one.sub(&m.sum(0, true)?)?.relu()?);
        Ok(m.add(&u.mul(&v)?.div(&u.sum_all()?.add_scalar(1e-12)?)?)?)
    })
}

type CachedMixingMatrix = ((Device, DType, TensorId, u64), Tensor);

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
        Self::build(channels, d_ctx, &mut init_ctx.layers())
    }

    pub(super) fn build(channels: [usize; 3], d_ctx: usize, init_ctx: &mut LayerInit) -> Result<Self> {
        if d_ctx == 0 || channels.contains(&0) {
            return Err(Error::Invalid(format!(
                "BirkhoffNeckMix::new: channels {channels:?} and d_ctx {d_ctx} must be positive"
            )));
        }
        let proj_in = channels.map(|c| init_ctx.linear(c, d_ctx));
        let mut init_logits = [0.0f32; 9];
        [0, 4, 8].into_iter().for_each(|i| init_logits[i] = BIRKHOFF_DIAG_INIT);
        let mix_logits = Tensor::from_slice(&init_logits, [9])?.requires_grad_();
        let proj_out = [
            init_ctx.zero_linear(d_ctx, channels[0])?,
            init_ctx.zero_linear(d_ctx, channels[1])?,
            init_ctx.zero_linear(d_ctx, channels[2])?,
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
        with_no_grad(|| {
            let copy = Tensor::zeros_with(cached.shape(), cached.dtype(), cached.device())?;
            copy.copy_from(&cached)?;
            Ok(copy)
        })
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
        if let Some((ck, h)) = self.h_cache.read().expect("mhc h_cache lock").as_ref()
            && *ck == key
        {
            return Ok(h.clone());
        }
        let h = with_no_grad(|| sinkhorn_knopp_3x3(&self.mix_logits.reshape([3, 3])?))?;
        let mut guard = self.h_cache.write().expect("mhc h_cache lock");
        if let Some((ck, existing)) = guard.as_ref()
            && *ck == key
        {
            return Ok(existing.clone());
        }
        *guard = Some((key, h.clone()));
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
        for (l, mean) in means.iter().enumerate() {
            let c = self.channels[l];
            if mean.len() != b * c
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

        let mut z = [(); 3].map(|_| vec![0.0f32; b * d]);
        for l in 0..3 {
            let (c, lin) = (self.channels[l], &self.proj_in[l]);
            let bias = BorrowedF32::prepare_opt(lin.bias.as_ref(), &[&lin.weight])?;
            lin.weight.with_f32_slice(|ws| {
                BorrowedF32::with_opt_slice(bias.as_ref(), |bs| {
                    for bi in 0..b {
                        let (s_row, z_row) =
                            (&means[l][bi * c..(bi + 1) * c], &mut z[l][bi * d..(bi + 1) * d]);
                        for r in 0..d {
                            let acc = ws[r * c..(r + 1) * c]
                                .iter()
                                .zip(s_row)
                                .fold(0.0f32, |a, (&wv, &sv)| wv.mul_add(sv, a));
                            z_row[r] = folo_core::cpu::silu(acc + bs.map_or(0.0, |b_s| b_s[r]));
                        }
                    }
                    Ok(())
                })
            })??;
        }

        let mut gates = self.channels.map(|c| vec![0.0f32; b * c]);
        let mut z_mix_row = vec![0.0f32; d];
        for l in 0..3 {
            let (c, lin) = (self.channels[l], &self.proj_out[l]);
            let bias = BorrowedF32::prepare_opt(lin.bias.as_ref(), &[&lin.weight])?;
            let [h0, h1, h2] = [h_vals[l * 3], h_vals[l * 3 + 1], h_vals[l * 3 + 2]];
            lin.weight.with_f32_slice(|ws| {
                BorrowedF32::with_opt_slice(bias.as_ref(), |bs| {
                    for bi in 0..b {
                        let [z0, z1, z2] = z.each_ref().map(|v| &v[bi * d..(bi + 1) * d]);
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
            let [p3, p4, out5] = feats;
            let p3 = match pads[0] {
                Some(g) => g.forward(&p3, g_scene)?,
                None => p3,
            };
            let p4 = match pads[1] {
                Some(g) => g.forward(&p4, g_scene)?,
                None => p4,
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
        let mul_opt = |dst: &mut [f32], src: Option<&[f32]>| {
            if let Some(s) = src {
                dst.iter_mut().zip(s).for_each(|(a, &b)| *a *= b);
            }
        };
        let contig = [feats[0].contiguous()?, feats[1].contiguous()?, feats[2].contiguous()?];
        let means: Vec<Vec<f32>> = (0..3)
            .into_par_iter()
            .map(|l| -> Result<Vec<f32>> {
                let mut m = f32_spatial_means(&contig[l], b, self.channels[l], hws[l])?;
                mul_opt(&mut m, g_pad[l].as_deref());
                Ok(m)
            })
            .collect::<Result<_>>()?;
        let Some(mut gates) = self.compute_mhc_gates_from_means_cpu([&means[0], &means[1], &means[2]], b)?
        else {
            return Ok(None);
        };
        for l in 0..2 {
            mul_opt(&mut gates[l], g_pad[l].as_deref());
        }
        let outs: Vec<Tensor> = (0..3)
            .into_par_iter()
            .map(|l| -> Result<Tensor> {
                let (_, c, h, w) = contig[l].dims4()?;
                scale_f32_tensor(&contig[l], [b, c, h, w], &gates[l])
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
            let mut s = to_f32_if_needed(feats[l].mean([2usize, 3usize], false)?)?;
            if let Some(gp) = &pad_gates[l] {
                s = s.mul(gp)?;
            }
            let lin = &self.proj_in[l];
            let z = to_f32_if_needed(lin.forward(&cast_if_no_autocast(&s, lin.weight.dtype())?)?)?.silu()?;
            zs.push(z.unsqueeze(1)?);
        }
        let z_stack = Tensor::cat(&[&zs[0], &zs[1], &zs[2]], 1)?;
        let h = self.cached_mixing_matrix()?;
        let z_mix = with_autocast(false, || h.unsqueeze(0)?.broadcast_to([b, 3, 3])?.matmul(&z_stack))?;
        let mut outs = Vec::with_capacity(3);
        for (l, feat) in feats.into_iter().enumerate() {
            let (zl, lin) = (z_mix.narrow(1, l, 1)?.squeeze(1)?, &self.proj_out[l]);
            let mut gate = to_f32_if_needed(lin.forward(&cast_if_no_autocast(&zl, lin.weight.dtype())?)?)?
                .tanh()?
                .add_scalar(1.0)?;
            if let Some(gp) = &pad_gates[l] {
                gate = gp.mul(&gate)?;
            }
            outs.push(scale_feature_with_f32_gate(&feat, &gate)?);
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
/// single-dispatch GPU `channel_scale_f32_gate` kernel (and its fused backward) when available.
pub(crate) fn scale_feature_with_f32_gate(feat: &Tensor, gate_bc: &Tensor) -> Result<Tensor> {
    if !feat.device().is_cpu()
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

pub(crate) fn f32_spatial_means(feat: &Tensor, b: usize, c: usize, hw: usize) -> Result<Vec<f32>> {
    let inv_hw = 1.0 / hw as f32;
    let mut m = vec![0.0f32; b * c];
    feat.with_f32_slice(|fs| {
        for (idx, dst) in m.iter_mut().enumerate() {
            *dst = sum_f32_slice(&fs[idx * hw..(idx + 1) * hw]) * inv_hw;
        }
    })?;
    Ok(m)
}

pub(crate) fn scale_f32_tensor(feat: &Tensor, [b, c, h, w]: [usize; 4], gates: &[f32]) -> Result<Tensor> {
    let hw = h * w;
    let mut out = folo_core::cpu::take_buffer(b * c * hw);
    feat.with_f32_slice(|fs| {
        for (idx, dst) in out.chunks_exact_mut(hw).enumerate() {
            scale_f32_plane(&fs[idx * hw..(idx + 1) * hw], gates[idx], dst);
        }
    })?;
    Ok(Tensor::from_vec(out, [b, c, h, w])?)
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
    // SAFETY: AVX2 enabled by target_feature.
    let mut sum = unsafe { attn_simd::hsum_avx2(_mm256_add_ps(acc0, acc1)) };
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
    use crate::test_util::{
        assert_all_params_finite_nonzero, assert_tensors_close, copy_uniform, f32v, hardware_gpu,
        randomize_linear,
    };
    use folo_core::rng::Rng;
    use folo_core::testing::{GradCheck, grad_check_with};

    fn spectral_norm_3x3(h: &[f32]) -> f64 {
        let g = std::array::from_fn::<[f64; 3], 3, _>(|i| {
            std::array::from_fn(|j| (0..3).map(|k| f64::from(h[k * 3 + i]) * f64::from(h[k * 3 + j])).sum())
        });
        let (mut v, mut lam) = ([1.0 / 3.0f64.sqrt(); 3], 0.0);
        for _ in 0..64 {
            let w = [0, 1, 2].map(|i| g[i][0] * v[0] + g[i][1] * v[1] + g[i][2] * v[2]);
            lam = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt();
            if lam > 0.0 {
                v = w.map(|x| x / lam);
            }
        }
        lam.sqrt()
    }

    fn assert_stochastic_3x3(h: &[f32], col_tol: f32, spec_max: f64, tag: &str) -> f32 {
        assert!(h.iter().all(|&v| v.is_finite() && v >= 0.0), "{tag}: invalid entry");
        let mut max_col_err = 0.0f32;
        for i in 0..3 {
            let (rsum, csum): (f32, f32) =
                ((0..3).map(|j| h[i * 3 + j]).sum(), (0..3).map(|j| h[j * 3 + i]).sum());
            assert!((rsum - 1.0).abs() < 1e-5, "{tag} row {i} sum = {rsum}");
            let cerr = (csum - 1.0).abs();
            assert!(cerr < col_tol, "{tag} col {i} sum = {csum}");
            max_col_err = max_col_err.max(cerr);
        }
        let sn = spectral_norm_3x3(h);
        assert!(sn <= spec_max, "{tag} spectral norm {sn} exceeded {spec_max}");
        max_col_err
    }

    fn weighted_mean3(outs: &[Tensor; 3], weights: &[Tensor; 3]) -> folo_core::Result<Tensor> {
        outs[0]
            .mul(&weights[0])?
            .mean_all()?
            .add(&outs[1].mul(&weights[1])?.mean_all()?)?
            .add(&outs[2].mul(&weights[2])?.mean_all()?)
    }

    #[test]
    fn birkhoff_doubly_stochastic_spectral_bound_and_step0_identity() {
        let mut rng = Rng::seed(41);
        let mhc = BirkhoffNeckMix::new([64, 128, 192], 16, &mut Init::new(&mut rng)).unwrap();
        assert_eq!(mhc.num_parameters(), 12_729);
        let h0 = f32v(&mhc.mixing_matrix().unwrap());
        assert!(h0[0] > 0.96 && h0[4] > 0.96 && h0[8] > 0.96);
        assert_stochastic_3x3(&h0, 1e-5, 1.0 + 1e-5, "init");

        let feats = [[2, 64, 8, 8], [2, 128, 4, 4], [2, 192, 2, 2]]
            .map(|s| Tensor::rand_uniform(s, -1.0, 1.0, &mut rng));
        let out = mhc.forward(feats.clone()).unwrap();
        for l in 0..3 {
            assert_eq!(f32v(&out[l]), f32v(&feats[l]));
        }
        for seed in 0..12u64 {
            let l = Tensor::rand_uniform([3, 3], -2.0, 2.0, &mut Rng::seed(seed + 100));
            assert_stochastic_3x3(&f32v(&sinkhorn_knopp_3x3(&l).unwrap()), 0.025, 1.015, "typical");
        }
        for seed in 0..6u64 {
            let l = Tensor::rand_uniform([3, 3], -4.0, 4.0, &mut Rng::seed(seed + 200));
            let s0 = f32v(&l.softmax(1).unwrap());
            let err0: f32 =
                (0..3).map(|i| ((0..3).map(|j| s0[j * 3 + i]).sum::<f32>() - 1.0).abs()).fold(0.0, f32::max);
            let err4 = assert_stochastic_3x3(&f32v(&sinkhorn_knopp_3x3(&l).unwrap()), 0.25, 1.15, "extreme");
            assert!(err4 < err0, "expected contraction: err4={err4}, err0={err0}");
        }
    }

    #[test]
    fn birkhoff_neck_mix_finite_difference_grad_check() {
        let mut rng = Rng::seed(53);
        let mhc = BirkhoffNeckMix::new([4, 6, 8], 4, &mut Init::new(&mut rng)).unwrap();
        copy_uniform(&mhc.mix_logits, -1.5, 1.5, &mut rng);
        mhc.proj_out.iter().for_each(|lin| randomize_linear(lin, 0.35, 0.2, &mut rng));
        let shapes = [[1, 4, 4, 4], [1, 6, 2, 2], [1, 8, 2, 2]];
        let inputs = shapes.map(|s| Tensor::rand_uniform(s, -0.8, 0.8, &mut rng));
        let weights = shapes.map(|s| Tensor::randn(s, 0.0, 0.3, &mut rng));
        let opts = GradCheck { eps: 5e-3, atol: 3e-3, rtol: 2e-2, max_checks: 32, seed: 59 };
        grad_check_with(
            |v| {
                let outs = mhc
                    .forward([v[0].clone(), v[1].clone(), v[2].clone()])
                    .map_err(|e| folo_core::Error::Autograd(e.to_string()))?;
                weighted_mean3(&outs, &weights)
            },
            &inputs,
            &opts,
        )
        .unwrap();
        let (l_probe, w_h) =
            (Tensor::rand_uniform([3, 3], -1.5, 1.5, &mut rng), Tensor::randn([3, 3], 0.0, 0.5, &mut rng));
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
        let loss = weighted_mean3(&mhc.forward(inputs).unwrap(), &weights).unwrap();
        assert_all_params_finite_nonzero(&mhc, &loss.backward().unwrap(), 1e-7);
    }

    #[test]
    fn mhc_sinkhorn_cache_invalidation_and_fullpad_fusion_parity() {
        let mut rng = Rng::seed(2027);
        let mut init_ctx = Init::new(&mut rng);
        let mut mhc = BirkhoffNeckMix::new([16, 24, 32], 12, &mut init_ctx).unwrap();
        let mut pad3 = FullPadGate::new(16, 16, &mut init_ctx).unwrap();
        let mut pad4 = FullPadGate::new(16, 24, &mut init_ctx).unwrap();
        copy_uniform(&mhc.mix_logits, -1.2, 1.2, &mut rng);
        mhc.proj_out.iter().for_each(|lin| randomize_linear(lin, 0.25, 0.1, &mut rng));
        [&pad3, &pad4].into_iter().for_each(|p| randomize_linear(&p.proj, 0.2, 0.1, &mut rng));
        with_no_grad(|| {
            let (h1, h2, pub_h) = (
                mhc.cached_mixing_matrix().unwrap(),
                mhc.cached_mixing_matrix().unwrap(),
                mhc.mixing_matrix().unwrap(),
            );
            assert!(h1.id() == h2.id() && !pub_h.same_storage(&h1));
            let before_vals = f32v(&h1);
            pub_h.fill_assign(99.0).unwrap();
            assert_eq!(f32v(&mhc.cached_mixing_matrix().unwrap()), before_vals);
            copy_uniform(&mhc.mix_logits, -1.5, 1.5, &mut rng);
            let h3 = mhc.cached_mixing_matrix().unwrap();
            assert_ne!(h1.id(), h3.id());
            assert_tensors_close(
                &h3,
                &sinkhorn_knopp_3x3(&mhc.mix_logits.reshape([3, 3]).unwrap()).unwrap(),
                1e-6,
                "sinkhorn cache",
            );
        });
        let check3 = |got: &[Tensor; 3], want: &[Tensor; 3], tol: f32, tag: &str| {
            for l in 0..3 {
                assert_tensors_close(&got[l], &want[l], tol, &format!("{tag} l={l}"));
            }
        };
        let run_fused =
            |mhc: &BirkhoffNeckMix, p3: &FullPadGate, p4: &FullPadGate, f: &[Tensor; 3], gs: &Tensor| {
                with_no_grad(|| mhc.forward_with_fullpad(f.clone(), [Some(p3), Some(p4)], gs).unwrap())
            };
        let run_unfused =
            |mhc: &BirkhoffNeckMix, p3: &FullPadGate, p4: &FullPadGate, f: &[Tensor; 3], gs: &Tensor| {
                mhc.forward([p3.forward(&f[0], gs).unwrap(), p4.forward(&f[1], gs).unwrap(), f[2].clone()])
                    .unwrap()
            };
        let f_cpu = [[2, 16, 8, 8], [2, 24, 4, 4], [2, 32, 2, 2]]
            .map(|s| Tensor::rand_uniform(s, -1.0, 1.0, &mut rng));
        let g_scene = Tensor::rand_uniform([2, 16], -1.0, 1.0, &mut rng);
        let ref_outs = run_unfused(&mhc, &pad3, &pad4, &f_cpu, &g_scene);
        check3(&run_fused(&mhc, &pad3, &pad4, &f_cpu, &g_scene), &ref_outs, 1e-5, "cpu fullpad x mhc");

        let Some((dev, ctx)) = hardware_gpu() else { return };
        [&mut mhc as &mut dyn Module, &mut pad3, &mut pad4]
            .into_iter()
            .for_each(|m| m.to_device(dev).unwrap());
        let (f_gpu, gsg) = (f_cpu.map(|t| t.to_device(dev).unwrap()), g_scene.to_device(dev).unwrap());
        check3(&run_fused(&mhc, &pad3, &pad4, &f_gpu, &gsg), &ref_outs, 1e-4, "gpu f32 fullpad x mhc");
        if ctx.caps().shader_f16 {
            [&mut mhc as &mut dyn Module, &mut pad3, &mut pad4]
                .into_iter()
                .for_each(|m| m.to_dtype(DType::F16).unwrap());
            let (f16_in, gs16) =
                (f_gpu.map(|t| t.to_dtype(DType::F16).unwrap()), gsg.to_dtype(DType::F16).unwrap());
            let fused_f16 = run_fused(&mhc, &pad3, &pad4, &f16_in, &gs16);
            let unfused_f16 = with_no_grad(|| run_unfused(&mhc, &pad3, &pad4, &f16_in, &gs16));
            assert!(fused_f16.iter().all(|t| t.dtype() == DType::F16));
            check3(&fused_f16, &ref_outs, 5e-3, "gpu f16 vs f32");
            check3(&fused_f16, &unfused_f16, 5e-3, "gpu f16 fused");
        }
    }
}
