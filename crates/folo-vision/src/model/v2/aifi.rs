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

use crate::model::blocks::{Fuse, Init};

fn to_dtype_if_needed(t: Tensor, dt: DType) -> folo_core::Result<Tensor> {
    if t.dtype() == dt { Ok(t) } else { t.to_dtype(dt) }
}

fn to_f32(t: Tensor) -> folo_core::Result<Tensor> {
    to_dtype_if_needed(t, DType::F32)
}

fn active_attn_dtype(dev: Device, out_dtype: DType) -> DType {
    if folo_core::backend::computes_f16(dev) {
        folo_core::autocast_dtype().unwrap_or(out_dtype)
    } else {
        out_dtype
    }
}

fn cast_if_no_autocast(t: &Tensor, target: DType) -> folo_core::Result<Tensor> {
    if t.dtype() != target && folo_core::autocast_dtype().is_none() {
        t.to_dtype(target)
    } else {
        Ok(t.clone())
    }
}

fn layer_norm_f32(norm: &LayerNorm, x: &Tensor) -> Result<Tensor> {
    let w = norm.weight.as_ref().map(|t| to_f32(t.clone())).transpose()?;
    let b = norm.bias.as_ref().map(|t| to_f32(t.clone())).transpose()?;
    Ok(x.layer_norm(w.as_ref(), b.as_ref(), norm.epsilon() as f32)?)
}

/// Choose a valid head count dividing `channels`, targeting `head_dim = 64` (preferring `head_dim % 16 == 0`).
pub fn default_aifi_heads(channels: usize) -> usize {
    let desired = (channels / 64).max(2).min(channels.max(1));
    if let Some(h) =
        (1..=desired).rev().find(|&h| channels.is_multiple_of(h) && (channels / h).is_multiple_of(16))
    {
        return h;
    }
    (1..=desired).rev().find(|&h| channels.is_multiple_of(h)).unwrap_or(1)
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

type PeCacheEntry = ((Device, DType, usize, usize), Tensor);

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
        if channels == 0 || !channels.is_multiple_of(4) || heads == 0 || !channels.is_multiple_of(heads) {
            return Err(Error::Invalid(format!(
                "AifiBlock: channels ({channels}) must be a positive multiple of 4 and divisible by heads ({heads})"
            )));
        }
        Ok(Self {
            norm1: LayerNorm::new(channels)?,
            qkv: Linear::new(channels, 3 * channels, true, init_ctx.rng),
            proj: Linear::new(channels, channels, true, init_ctx.rng),
            gamma1: Tensor::zeros([channels]).requires_grad_(),
            norm2: LayerNorm::new(channels)?,
            ffn1: Linear::new(channels, 2 * channels, true, init_ctx.rng),
            ffn2: Linear::new(2 * channels, channels, true, init_ctx.rng),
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
        {
            let cache = self.pe_cache.read().expect("pe_cache poisoned");
            if let Some(pos) = cache.iter().rposition(|(k, _)| *k == key) {
                let pe = cache[pos].1.clone();
                if pos + 1 == cache.len() {
                    return Ok(pe);
                }
                drop(cache);
                let mut wcache = self.pe_cache.write().expect("pe_cache poisoned");
                if let Some(wpos) = wcache.iter().rposition(|(k, _)| *k == key) {
                    let entry = wcache.remove(wpos);
                    let existing = entry.1.clone();
                    wcache.push(entry);
                    return Ok(existing);
                }
                return Ok(pe);
            }
        }
        let pe = {
            let _g = folo_core::no_grad();
            let data = build_2d_sincos_pe_vec(h, w, self.channels);
            let t = Tensor::from_vec(data, [1, h * w, self.channels])?;
            let t = if dt == DType::F32 { t } else { t.to_dtype(dt)? };
            t.to_device(dev)?
        };
        let mut cache = self.pe_cache.write().expect("pe_cache poisoned");
        if let Some(pos) = cache.iter().rposition(|(k, _)| *k == key) {
            let entry = cache.remove(pos);
            let existing = entry.1.clone();
            cache.push(entry);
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

impl Forward for AifiBlock {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, c, h, w) =
            x.dims4().map_err(|_| Error::Invalid(format!("AifiBlock: expected NCHW, got {:?}", x.dims())))?;
        if c != self.channels {
            return Err(Error::Invalid(format!("AifiBlock: expected {} channels, got {c}", self.channels)));
        }
        let (n, out_dtype) = (h * w, x.dtype());
        let attn_dt = active_attn_dtype(x.device(), out_dtype);
        let hd = self.head_dim();
        let scale = (hd as f64).powf(-0.5) as f32;

        // Flatten [B, C, H, W] → tokens [B, N, C] in F32 (Pre-Norm and LayerScale residuals stay F32).
        let t0 = to_f32(x.reshape([b, c, n])?.transpose(1, 2)?.contiguous()?)?;

        // Pre-Norm 1 + QKV projection in `attn_dt`.
        let h1 = layer_norm_f32(&self.norm1, &t0)?;
        let qkv = to_dtype_if_needed(
            self.qkv.forward(&cast_if_no_autocast(&h1, self.qkv.weight.dtype())?)?,
            attn_dt,
        )?;

        // Add deterministic 2-D sinusoidal PE to Q and K (not V) and run FlashAttention in `attn_dt`
        // (`F16` under AMP / F16 inference for Tensor-Core `coop_f16` with online `F32` softmax).
        let pe = self.cached_pe(x.device(), attn_dt, h, w)?;
        let attn = folo_core::with_autocast(false, || -> folo_core::Result<Tensor> {
            let q = qkv
                .narrow(2, 0, c)?
                .add(&pe)?
                .reshape([b, n, self.heads, hd])?
                .transpose(1, 2)?
                .contiguous()?;
            let k = qkv
                .narrow(2, c, c)?
                .add(&pe)?
                .reshape([b, n, self.heads, hd])?
                .transpose(1, 2)?
                .contiguous()?;
            let v =
                qkv.narrow(2, 2 * c, c)?.reshape([b, n, self.heads, hd])?.transpose(1, 2)?.contiguous()?;
            Tensor::flash_attn_with(&q, &k, &v, scale, false, 0, true)?.reshape([b, n, c])
        })?;

        let o = to_f32(self.proj.forward(&cast_if_no_autocast(&attn, self.proj.weight.dtype())?)?)?;
        let t1 = folo_core::with_autocast(false, || -> folo_core::Result<Tensor> {
            let g1 = to_f32(self.gamma1.clone())?.reshape([1, 1, c])?;
            t0.add(&o.mul(&g1)?)
        })?;

        // Pre-Norm 2 + 2× SiLU MLP (in native `attn_dt`) + F32 LayerScale residual.
        let h2 = layer_norm_f32(&self.norm2, &t1)?;
        let f1 = to_dtype_if_needed(
            self.ffn1.forward(&cast_if_no_autocast(&h2, self.ffn1.weight.dtype())?)?,
            attn_dt,
        )?
        .silu()?;
        let f2 = to_f32(self.ffn2.forward(&cast_if_no_autocast(&f1, self.ffn2.weight.dtype())?)?)?;
        let t2 = folo_core::with_autocast(false, || -> folo_core::Result<Tensor> {
            let g2 = to_f32(self.gamma2.clone())?.reshape([1, 1, c])?;
            t1.add(&f2.mul(&g2)?)
        })?;

        Ok(to_dtype_if_needed(t2, out_dtype)?.transpose(1, 2)?.contiguous()?.reshape([b, c, h, w])?)
    }
}

#[cfg(test)]
mod tests {
    use folo_core::rng::Rng;
    use folo_core::testing::{GradCheck, grad_check_with};
    use folo_core::{DType, no_grad};
    use folo_nn::{Forward, Module, init};

    use super::*;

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

        // Step-0 identity across arbitrary (H, W).
        for (h, w) in [(2, 2), (2, 3), (3, 5)] {
            let x = init::uniform([1, 8, h, w], 0.5, &mut rng);
            let y = {
                let _g = no_grad();
                blk.forward(&x).unwrap()
            };
            assert_eq!(y.to_vec::<f32>().unwrap(), x.to_vec::<f32>().unwrap(), "{h}x{w}");
        }

        // Non-zero gamma1/gamma2: finite-difference gradient check and AMP finiteness.
        init::copy_(&blk.gamma1, &init::uniform([8], 0.3, &mut rng)).unwrap();
        init::copy_(&blk.gamma2, &init::uniform([8], 0.3, &mut rng)).unwrap();
        let x_g = init::uniform([1, 8, 2, 3], 0.3, &mut rng);
        let w_g = init::uniform([1, 8, 2, 3], 0.5, &mut rng);
        let cfg = GradCheck { eps: 5e-3, atol: 3e-3, rtol: 2e-2, max_checks: 32, seed: 27 };
        grad_check_with(
            |v| {
                blk.forward(&v[0])
                    .map_err(|e| folo_core::Error::Autograd(e.to_string()))?
                    .mul(&w_g)?
                    .mean_all()
            },
            std::slice::from_ref(&x_g),
            &cfg,
        )
        .unwrap();
        let loss = blk.forward(&x_g.clone().requires_grad_()).unwrap().mul(&w_g).unwrap().mean_all().unwrap();
        let grads = loss.backward().unwrap();
        for (name, p) in blk.named_parameters() {
            let g = grads.get(&p).unwrap_or_else(|| panic!("missing grad for {name}"));
            let vals = g.to_vec::<f32>().unwrap();
            assert!(
                vals.iter().all(|v| v.is_finite()) && vals.iter().any(|v| v.abs() > 1e-8),
                "non-finite or zero grad on {name}"
            );
        }

        let y_amp = folo_core::with_autocast(true, || blk.forward(&x_g)).unwrap();
        assert!(y_amp.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap().iter().all(|v| v.is_finite()));

        // Channels must be a positive multiple of 4 (matching exact 4-part 2-D sincos PE).
        assert!(AifiBlock::new(6, 2, &mut Init::new(&mut rng)).is_err());
        assert!(AifiBlock::new(0, 1, &mut Init::new(&mut rng)).is_err());

        // Bounded LRU pe_cache preserves stable TensorIds across alternating (DType, H, W) keys without eviction.
        let blk2 = AifiBlock::new(8, 2, &mut Init::new(&mut rng)).unwrap();
        let a1 = blk2.cached_pe(Device::Cpu, DType::F32, 2, 3).unwrap();
        let b1 = blk2.cached_pe(Device::Cpu, DType::F32, 3, 2).unwrap();
        let h1 = blk2.cached_pe(Device::Cpu, DType::F16, 2, 3).unwrap();
        let a2 = blk2.cached_pe(Device::Cpu, DType::F32, 2, 3).unwrap();
        let b2 = blk2.cached_pe(Device::Cpu, DType::F32, 3, 2).unwrap();
        let h2 = blk2.cached_pe(Device::Cpu, DType::F16, 2, 3).unwrap();
        assert_eq!(a1.id(), a2.id());
        assert_eq!(b1.id(), b2.id());
        assert_eq!(h1.id(), h2.id());
        assert_ne!(a1.id(), b1.id());
        assert_ne!(a1.id(), h1.id());
        assert_eq!(h1.dtype(), DType::F16);
        assert!(!a1.requires_grad() && !b1.requires_grad() && !h1.requires_grad());
        // Fill beyond capacity and verify LRU stays bounded at PE_CACHE_CAPACITY while keeping MRU entries.
        for s in 1..=PE_CACHE_CAPACITY + 4 {
            let _ = blk2.cached_pe(Device::Cpu, DType::F32, s, s + 1).unwrap();
        }
        assert_eq!(blk2.pe_cache.read().unwrap().len(), PE_CACHE_CAPACITY);
    }
}
