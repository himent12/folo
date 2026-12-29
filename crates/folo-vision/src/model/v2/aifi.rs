//! RT-DETR / D-FINE style P5 Attention-based Intra-scale Feature Interaction (`AIFI`) encoder block.
//!
//! Operates on P5 (`20×20 = 400` tokens at 640 px) after `HyperContext` with:
//! - deterministic analytical 2-D sinusoidal positional encoding (zero extra parameters, computed on the fly
//!   for any `(H, W)` and cached per `(Device, DType, H, W)`, added to `Q` and `K`),
//! - Pre-Norm `LayerNorm` in `F32` + multi-head scaled dot-product self-attention via fused `flash_attn`
//!   (`F16` Tensor Cores under AMP or `F16` inference with `F32` online softmax/LSE, `F32` otherwise),
//! - Pre-Norm `LayerNorm` in `F32` + `2×` SiLU MLP FFN (`Linear(c → 2·c) → SiLU → Linear(2·c → c)`),
//! - zero-initialized 1-D LayerScale residuals in `F32` (`gamma1`, `gamma2`, excluded from WD/Muon via
//!   `StandardGroups`) so step 0 is exact identity for smooth checkpoint transfer and AMP stability.

use std::sync::RwLock;

use folo_core::{DType, Device, Tensor};
use folo_nn::{Error, Forward, LayerNorm, Linear, Module, Result, TensorKind};

use super::{active_attn_dtype, cast_if_no_autocast, to_dtype_if_needed, to_f32};
use crate::model::blocks::{Fuse, Init};
use crate::model::init::LayerInit;

fn layer_norm_f32(norm: &LayerNorm, x: &Tensor) -> Result<Tensor> {
    let w = norm.weight.as_ref().map(|t| to_f32(t.clone())).transpose()?;
    let b = norm.bias.as_ref().map(|t| to_f32(t.clone())).transpose()?;
    Ok(x.layer_norm(w.as_ref(), b.as_ref(), norm.epsilon() as f32)?)
}

/// Choose a valid head count dividing `channels`, targeting `head_dim = 64` (preferring `head_dim % 16 == 0`).
pub fn default_aifi_heads(channels: usize) -> usize {
    super::default_heads(channels, 64, 2)
}

/// Analytical 2-D sinusoidal positional encoding of length `h * w * c` (`[1, H·W, C]` in `F32`).
///
/// Matches RT-DETR `build_2d_sincos_position_embedding(temperature = 10000.0)`: for each spatial site
/// `(y, x)`, encodes `[sin(x·ω), cos(x·ω), sin(y·ω), cos(y·ω)]` with `pos_dim = c / 4` and
/// `ω_i = 10000^(-i / pos_dim)`. Any remainder `c % 4` is zero-padded.
pub fn build_2d_sincos_pe_vec(h: usize, w: usize, c: usize) -> Vec<f32> {
    let pos_dim = c / 4;
    let mut out = vec![0.0f32; h * w * c];
    if pos_dim == 0 || h == 0 || w == 0 {
        return out;
    }
    let omega: Vec<f64> = (0..pos_dim).map(|i| 1.0 / 10_000.0_f64.powf(i as f64 / pos_dim as f64)).collect();
    for y in 0..h {
        let yf = y as f64;
        for x in 0..w {
            let xf = x as f64;
            let row = &mut out[(y * w + x) * c..(y * w + x + 1) * c];
            for (i, &om) in omega.iter().enumerate() {
                let (sx, cx) = (xf * om).sin_cos();
                let (sy, cy) = (yf * om).sin_cos();
                row[i] = sx as f32;
                row[pos_dim + i] = cx as f32;
                row[2 * pos_dim + i] = sy as f32;
                row[3 * pos_dim + i] = cy as f32;
            }
        }
    }
    out
}

type PeCacheKey = (Device, DType, usize, usize);
type PeCacheEntry = (PeCacheKey, Tensor);

fn promote_lru(cache: &mut Vec<PeCacheEntry>, key: PeCacheKey) -> Option<Tensor> {
    let pos = cache.iter().rposition(|(k, _)| *k == key)?;
    let entry = cache.remove(pos);
    let existing = entry.1.clone();
    cache.push(entry);
    Some(existing)
}

/// Bounded LRU cache capacity for [`AifiBlock`] 2-D sinusoidal PE tensors: large enough for multi-shape
/// inference (`--rect`, TTA, 4-view pyramids) without invalidating GPU `ForwardPlans`, while preventing
/// unbounded growth across multi-scale training.
const PE_CACHE_CAPACITY: usize = 16;

/// P5 2-D Sinusoidal-PE Transformer Encoder layer (`AIFI`) with zero-init LayerScale residuals.
///
/// Tensor / child names: `norm1`, `qkv`, `proj`, `gamma1`, `norm2`, `ffn1`, `ffn2`, `gamma2`.
pub struct AifiBlock {
    /// Pre-attention `LayerNorm(c)`.
    pub norm1: LayerNorm,
    /// `Linear(c → 3·c, bias=true)` producing `[Q, K, V]`.
    pub qkv: Linear,
    /// `Linear(c → c, bias=true)` attention output projection.
    pub proj: Linear,
    /// Zero-initialized 1-D LayerScale `[c]` on the attention residual (`StandardGroups::bn`, no WD/Muon).
    pub gamma1: Tensor,
    /// Pre-FFN `LayerNorm(c)`.
    pub norm2: LayerNorm,
    /// `Linear(c → 2·c, bias=true)` FFN expansion (followed by `SiLU`).
    pub ffn1: Linear,
    /// `Linear(2·c → c, bias=true)` FFN contraction.
    pub ffn2: Linear,
    /// Zero-initialized 1-D LayerScale `[c]` on the FFN residual (`StandardGroups::bn`, no WD/Muon).
    pub gamma2: Tensor,
    /// Feature dimension `C` (positive multiple of 4, divisible by `heads`).
    pub channels: usize,
    /// Number of attention heads (`channels % heads == 0`).
    pub heads: usize,
    /// Bounded LRU cache of analytical 2-D sinusoidal PE `[1, H·W, C]` keyed by `(Device, DType, H, W)`.
    pe_cache: RwLock<Vec<PeCacheEntry>>,
}

impl AifiBlock {
    /// Build `AifiBlock(channels, heads)` with zero-initialized `gamma1`/`gamma2`.
    pub fn new(channels: usize, heads: usize, init_ctx: &mut Init) -> Result<Self> {
        Self::build(channels, heads, &mut init_ctx.layers())
    }

    pub(super) fn build(channels: usize, heads: usize, init_ctx: &mut LayerInit) -> Result<Self> {
        if channels == 0 || !channels.is_multiple_of(4) || heads == 0 || !channels.is_multiple_of(heads) {
            return Err(Error::Invalid(format!(
                "AifiBlock: channels ({channels}) must be a positive multiple of 4 and divisible by heads ({heads})"
            )));
        }
        Ok(Self {
            norm1: LayerNorm::new(channels)?,
            qkv: init_ctx.linear(channels, 3 * channels),
            proj: init_ctx.linear(channels, channels),
            gamma1: Tensor::zeros([channels]).requires_grad_(),
            norm2: LayerNorm::new(channels)?,
            ffn1: init_ctx.linear(channels, 2 * channels),
            ffn2: init_ctx.linear(2 * channels, channels),
            gamma2: Tensor::zeros([channels]).requires_grad_(),
            channels,
            heads,
            pe_cache: RwLock::new(Vec::new()),
        })
    }

    /// Per-head dimension (`channels / heads`).
    pub fn head_dim(&self) -> usize {
        self.channels / self.heads
    }

    /// Return the cached analytical 2-D sinusoidal PE `[1, H·W, C]` in `dt` on `dev`.
    pub(crate) fn cached_pe(&self, dev: Device, dt: DType, h: usize, w: usize) -> Result<Tensor> {
        let key = (dev, dt, h, w);
        let hit = {
            let cache = self.pe_cache.read().expect("pe_cache poisoned");
            cache
                .iter()
                .rposition(|(k, _)| *k == key)
                .map(|pos| (cache[pos].1.clone(), pos + 1 == cache.len()))
        };
        if let Some((pe, is_mru)) = hit {
            return Ok(if is_mru {
                pe
            } else {
                promote_lru(&mut self.pe_cache.write().expect("pe_cache poisoned"), key).unwrap_or(pe)
            });
        }
        let pe = {
            let _g = folo_core::no_grad();
            let data = build_2d_sincos_pe_vec(h, w, self.channels);
            to_dtype_if_needed(Tensor::from_vec(data, [1, h * w, self.channels])?, dt)?.to_device(dev)?
        };
        let mut cache = self.pe_cache.write().expect("pe_cache poisoned");
        if let Some(existing) = promote_lru(&mut cache, key) {
            return Ok(existing);
        }
        if cache.len() >= PE_CACHE_CAPACITY {
            cache.remove(0);
        }
        cache.push((key, pe.clone()));
        Ok(pe)
    }
}

impl Module for AifiBlock {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        f("gamma1", &self.gamma1, TensorKind::Parameter);
        f("gamma2", &self.gamma2, TensorKind::Parameter);
    }

    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("norm1", &self.norm1);
        f("qkv", &self.qkv);
        f("proj", &self.proj);
        f("norm2", &self.norm2);
        f("ffn1", &self.ffn1);
        f("ffn2", &self.ffn2);
    }
}

impl Fuse for AifiBlock {
    fn fuse_(&mut self) -> Result<()> {
        Ok(())
    }
}

fn linear_no_bias_gpu<'a>(layer: &'a Linear, inp: &Tensor) -> Result<(Tensor, Option<&'a Tensor>)> {
    if !folo_core::is_grad_enabled()
        && inp.device().is_gpu()
        && inp.dtype() == layer.weight.dtype()
        && folo_core::autocast_dtype().is_none()
        && let Some(bias) = layer.bias.as_ref()
        && inp.rank() >= 2
    {
        let (o, i) = layer.weight.dims2()?;
        let rows = inp.numel() / i.max(1);
        let mut out_shape = inp.dims().to_vec();
        *out_shape.last_mut().expect("rank >= 2") = o;
        let y = inp.reshape([rows, i])?.matmul(&layer.weight.t()?)?.reshape(out_shape)?;
        return Ok((y, Some(bias)));
    }
    Ok((layer.forward(inp)?, None))
}

impl Forward for AifiBlock {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, c, h, w) = super::validate_nchw_channels("AifiBlock", x, self.channels)?;
        let (n, out_dtype) = (h * w, x.dtype());
        let attn_dt = active_attn_dtype(x.device(), out_dtype);
        let hd = self.head_dim();
        let scale = (hd as f64).powf(-0.5) as f32;

        let lin =
            |layer: &Linear, inp: &Tensor| layer.forward(&cast_if_no_autocast(inp, layer.weight.dtype())?);
        let res_scale = |base: &Tensor, delta: &Tensor, gamma: &Tensor| -> Result<Tensor> {
            Ok(folo_core::with_autocast(false, || -> folo_core::Result<Tensor> {
                base.add(&delta.mul(&to_f32(gamma.clone())?.reshape([1, 1, c])?)?)
            })?)
        };

        // Flatten [B, C, H, W] → tokens [B, N, C] in F32 (Pre-Norm and LayerScale residuals stay F32).
        let t0 = to_f32(x.reshape([b, c, n])?.transpose(1, 2)?.contiguous()?)?;

        // Pre-Norm 1 + QKV projection in `attn_dt`.
        let qkv = to_dtype_if_needed(lin(&self.qkv, &layer_norm_f32(&self.norm1, &t0)?)?, attn_dt)?;

        // Add deterministic 2-D sinusoidal PE to Q and K (not V) and run FlashAttention in `attn_dt`
        // (`F16` under AMP / F16 inference for Tensor-Core `coop_f16` with online `F32` softmax).
        let pe = self.cached_pe(x.device(), attn_dt, h, w)?;
        let attn = folo_core::with_autocast(false, || -> folo_core::Result<Tensor> {
            let head_view = |off: usize, add_pe: bool| -> folo_core::Result<Tensor> {
                let s = qkv.narrow(2, off, c)?;
                let s = if add_pe { s.add(&pe)? } else { s };
                s.reshape([b, n, self.heads, hd])?.transpose(1, 2)?.contiguous()
            };
            let (q, k, v) = (head_view(0, true)?, head_view(c, true)?, head_view(2 * c, false)?);
            Tensor::flash_attn_with(&q, &k, &v, scale, false, 0, true)?.reshape([b, n, c])
        })?;

        let gpu_infer =
            !folo_core::is_grad_enabled() && folo_core::autocast_dtype().is_none() && x.device().is_gpu();
        let (t1, f1_in) = if gpu_infer {
            let proj_in = cast_if_no_autocast(&attn, self.proj.weight.dtype())?;
            let (proj_d, proj_b) = linear_no_bias_gpu(&self.proj, &proj_in)?;
            if let Some((Some(t1_f), n2_f)) = folo_gpu::try_norm_residual_affine(
                &t0,
                &proj_d,
                proj_b,
                Some(&self.gamma1),
                self.norm2.weight.as_ref(),
                self.norm2.bias.as_ref(),
                self.norm2.epsilon() as f32,
                true,
                self.ffn1.weight.dtype(),
            )? {
                (t1_f, n2_f)
            } else {
                let p_out = match proj_b {
                    Some(b) => proj_d.add(b)?,
                    None => proj_d,
                };
                let t1 = res_scale(&t0, &to_f32(p_out)?, &self.gamma1)?;
                let n2 = cast_if_no_autocast(&layer_norm_f32(&self.norm2, &t1)?, self.ffn1.weight.dtype())?;
                (t1, n2)
            }
        } else {
            let t1 = res_scale(&t0, &to_f32(lin(&self.proj, &attn)?)?, &self.gamma1)?;
            let n2 = cast_if_no_autocast(&layer_norm_f32(&self.norm2, &t1)?, self.ffn1.weight.dtype())?;
            (t1, n2)
        };

        // Pre-Norm 2 + 2× SiLU MLP (in native `attn_dt`) + F32 LayerScale residual.
        let f1 = to_dtype_if_needed(self.ffn1.forward(&f1_in)?, attn_dt)?.silu()?;
        let t2_out = if gpu_infer {
            let ffn2_in = cast_if_no_autocast(&f1, self.ffn2.weight.dtype())?;
            let (ffn2_d, ffn2_b) = linear_no_bias_gpu(&self.ffn2, &ffn2_in)?;
            if let Some(y) =
                folo_gpu::try_gated_residual_add(&t1, &ffn2_d, ffn2_b, Some(&self.gamma2), out_dtype)?
            {
                y
            } else {
                let f2_out = match ffn2_b {
                    Some(b) => ffn2_d.add(b)?,
                    None => ffn2_d,
                };
                to_dtype_if_needed(res_scale(&t1, &to_f32(f2_out)?, &self.gamma2)?, out_dtype)?
            }
        } else {
            to_dtype_if_needed(res_scale(&t1, &to_f32(lin(&self.ffn2, &f1)?)?, &self.gamma2)?, out_dtype)?
        };

        Ok(t2_out.transpose(1, 2)?.contiguous()?.reshape([b, c, h, w])?)
    }
}

#[cfg(test)]
mod tests {
    use folo_core::DType;
    use folo_core::rng::Rng;
    use folo_nn::{Forward, Module};

    use super::*;
    use crate::test_util::{check_layerscale_block_identity_and_grad, f32v};

    #[test]
    fn aifi_identity_pe_shapes_and_grad_check() {
        for (c, expected) in [(192, 3), (256, 4), (384, 6), (512, 8), (672, 7), (800, 10), (960, 15)] {
            let h = default_aifi_heads(c);
            assert_eq!(h, expected, "c={c}");
            assert!(c.is_multiple_of(h) && (c / h).is_multiple_of(16), "c={c}, h={h}");
        }

        // Deterministic 2-D PE differs across spatial locations and has finite values in [-1, 1].
        let pe = build_2d_sincos_pe_vec(3, 4, 16);
        assert_eq!(pe.len(), 3 * 4 * 16);
        assert!(pe.iter().all(|v| v.is_finite() && (-1.0001..=1.0001).contains(v)));
        assert_ne!(&pe[0..16], &pe[16..32]);
        assert_ne!(&pe[0..16], &pe[4 * 16..5 * 16]);

        let mut rng = Rng::seed(23);
        let blk = AifiBlock::new(8, 2, &mut Init::new(&mut rng)).unwrap();
        blk.eval();
        let x_g = check_layerscale_block_identity_and_grad(
            &blk,
            &blk.gamma1,
            &blk.gamma2,
            &[(2, 2), (2, 3), (3, 5)],
            (2, 3),
            27,
            &mut rng,
        );

        // On non-F16 backends (CPU), F16 input with F32 weights falls back to F32 internally without DTypeMismatch.
        let x_f16 = x_g.to_dtype(DType::F16).unwrap();
        for autocast in [false, true] {
            let y_f16 = folo_core::with_autocast(autocast, || blk.forward(&x_f16)).unwrap();
            assert_eq!(y_f16.dtype(), DType::F16);
            assert!(
                f32v(&y_f16).iter().all(|v| v.is_finite()),
                "CPU F16 fallback non-finite (autocast={autocast})"
            );
        }

        // Channels must be a positive multiple of 4 (matching exact 4-part 2-D sincos PE).
        assert!(AifiBlock::new(6, 2, &mut Init::new(&mut rng)).is_err());
        assert!(AifiBlock::new(0, 1, &mut Init::new(&mut rng)).is_err());

        // Bounded LRU pe_cache preserves stable TensorIds across alternating (DType, H, W) keys without eviction.
        let blk2 = AifiBlock::new(8, 2, &mut Init::new(&mut rng)).unwrap();
        let a1 = blk2.cached_pe(Device::Cpu, DType::F32, 2, 3).unwrap();
        let b1 = blk2.cached_pe(Device::Cpu, DType::F32, 3, 2).unwrap();
        let h1 = blk2.cached_pe(Device::Cpu, DType::F16, 2, 3).unwrap();
        assert_eq!(a1.id(), blk2.cached_pe(Device::Cpu, DType::F32, 2, 3).unwrap().id());
        assert_eq!(b1.id(), blk2.cached_pe(Device::Cpu, DType::F32, 3, 2).unwrap().id());
        assert_eq!(h1.id(), blk2.cached_pe(Device::Cpu, DType::F16, 2, 3).unwrap().id());
        assert!(a1.id() != b1.id() && a1.id() != h1.id() && h1.dtype() == DType::F16);
        assert!(!a1.requires_grad() && !b1.requires_grad() && !h1.requires_grad());
        for s in 1..=PE_CACHE_CAPACITY + 4 {
            let _ = blk2.cached_pe(Device::Cpu, DType::F32, s, s + 1).unwrap();
        }
        assert_eq!(blk2.pe_cache.read().unwrap().len(), PE_CACHE_CAPACITY);
    }
}
