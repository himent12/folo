//! Geometry-biased multi-head self-attention + 2× SiLU FFN decoder layer for [`super::SparseQueryRefiner`].

use folo_core::{DType, Tensor};
use folo_nn::{Error, Forward, LayerNorm, Linear, Module, Result, TensorKind};

use super::super::{cast_if_no_autocast, linear_no_bias_gpu, to_f32};
use super::sample::{TopkBoxes, pairwise_box_relations, pairwise_box_relations_xyxy};
use crate::model::blocks::{Fuse, Init};
use crate::model::init::LayerInit;

/// Hidden width of the 2-layer pairwise geometric relation bias MLP (`5 → GEO_HIDDEN → heads`).
pub(super) const GEO_HIDDEN: usize = 16;

/// Maximum rows per GEMM chunk for the `[B·K·K, 5] → [B·K·K, heads]` geometric bias MLP.
///
/// Multiple of 16 (`4095 * 16 = 65,520 <= 65,535`) so even `B = 32, K = 512` (`8,388,608` pairs)
/// never exceeds wgpu's 65,535 workgroup-per-dimension dispatch cap.
pub(super) const GEO_MLP_MAX_ROWS: usize = 65_520;

/// Apply `LayerNorm` strictly in `F32` (casting 1-D weight/bias from `F16` when needed).
pub(super) fn layer_norm_f32(norm: &LayerNorm, x: &Tensor) -> Result<Tensor> {
    let w = norm.weight.as_ref().map(|t| to_f32(t.clone())).transpose()?;
    let b = norm.bias.as_ref().map(|t| to_f32(t.clone())).transpose()?;
    Ok(x.layer_norm(w.as_ref(), b.as_ref(), norm.epsilon() as f32)?)
}

/// Apply a `Linear` layer with active-precision/weight-dtype casting and return `F32`.
pub(super) fn lin_f32(layer: &Linear, inp: &Tensor) -> Result<Tensor> {
    let y = layer.forward(&cast_if_no_autocast(inp, layer.weight.dtype())?)?;
    Ok(to_f32(y)?)
}

/// One Geometry-Biased Query Self-Attention + 2× SiLU FFN decoder layer with zero-init LayerScale.
///
/// Tensor / child names: `norm1`, `qkv`, `proj`, `geo1`, `geo2`, `gamma1`, `norm2`, `ffn1`, `ffn2`, `gamma2`.
pub struct SparseRefineLayer {
    /// Pre-attention `LayerNorm(d_q)`.
    pub norm1: LayerNorm,
    /// `Linear(d_q → 3·d_q, bias=true)` producing `[Q, K, V]`.
    pub qkv: Linear,
    /// `Linear(d_q → d_q, bias=true)` attention output projection.
    pub proj: Linear,
    /// Pairwise geometric relation bias MLP layer 1: `Linear(5 → geo_hidden, bias=true)`.
    pub geo1: Linear,
    /// Pairwise geometric relation bias MLP layer 2: `Linear(geo_hidden → heads, bias=false)`
    /// (bias-free because attention softmax over keys is shift-invariant per head).
    pub geo2: Linear,
    /// Zero-initialized 1-D LayerScale `[d_q]` on the attention residual (`StandardGroups::bn`, no WD/Muon).
    pub gamma1: Tensor,
    /// Pre-FFN `LayerNorm(d_q)`.
    pub norm2: LayerNorm,
    /// `Linear(d_q → 2·d_q, bias=true)` FFN expansion (followed by `SiLU`).
    pub ffn1: Linear,
    /// `Linear(2·d_q → d_q, bias=true)` FFN contraction.
    pub ffn2: Linear,
    /// Zero-initialized 1-D LayerScale `[d_q]` on the FFN residual (`StandardGroups::bn`, no WD/Muon).
    pub gamma2: Tensor,
    /// Query hidden dimension `d_q` (multiple of `heads`).
    pub d_q: usize,
    /// Number of attention heads (`d_q % heads == 0`).
    pub heads: usize,
    /// Hidden width of the pairwise geometric relation bias MLP (`5 → geo_hidden → heads`).
    pub geo_hidden: usize,
}

impl SparseRefineLayer {
    /// Construct a `SparseRefineLayer(d_q, heads)` with zero-initialized LayerScale `gamma1`/`gamma2`.
    pub fn new(d_q: usize, heads: usize, init_ctx: &mut Init) -> Result<Self> {
        Self::build(d_q, heads, &mut init_ctx.layers())
    }

    pub(super) fn build(d_q: usize, heads: usize, init_ctx: &mut LayerInit) -> Result<Self> {
        if d_q == 0 || heads == 0 || !d_q.is_multiple_of(heads) {
            return Err(Error::Invalid(format!(
                "SparseRefineLayer: d_q ({d_q}) must be positive and divisible by heads ({heads})"
            )));
        }
        Ok(Self {
            norm1: LayerNorm::new(d_q)?,
            qkv: init_ctx.linear(d_q, 3 * d_q),
            proj: init_ctx.linear(d_q, d_q),
            geo1: init_ctx.linear(5, GEO_HIDDEN),
            geo2: init_ctx.linear_no_bias(GEO_HIDDEN, heads),
            gamma1: Tensor::zeros([d_q]).requires_grad_(),
            norm2: LayerNorm::new(d_q)?,
            ffn1: init_ctx.linear(d_q, 2 * d_q),
            ffn2: init_ctx.linear(2 * d_q, d_q),
            gamma2: Tensor::zeros([d_q]).requires_grad_(),
            d_q,
            heads,
            geo_hidden: GEO_HIDDEN,
        })
    }

    /// Per-head dimension (`d_q / heads`).
    pub fn head_dim(&self) -> usize {
        self.d_q / self.heads
    }

    /// Project pairwise geometric features `[B, K, K, 5]` into additive per-head attention bias
    /// `[B, heads, K, K]` strictly in `F32` (disabling autocast and promoting `geo1`/`geo2`
    /// weights/biases to `F32` to match the fused GPU kernel and `SparseRefineLayer`'s `F32`
    /// attention), chunking rows into slices of at most `max_rows` to stay below wgpu's 65,535
    /// workgroup-per-dimension limit at large `(B, K)`.
    pub(super) fn project_geo_bias_with_chunk(&self, geo_rel: &Tensor, max_rows: usize) -> Result<Tensor> {
        let (b, k, k2, _) = geo_rel.dims4()?;
        let total_rows = b * k * k2;
        let max_rows = max_rows.max(1);
        folo_core::with_autocast(false, || -> Result<Tensor> {
            let geo_flat = to_f32(geo_rel.clone())?.reshape([total_rows, 5])?;
            let w1_t = to_f32(self.geo1.weight.clone())?.t()?;
            let b1 = self.geo1.bias.as_ref().map(|t| to_f32(t.clone())).transpose()?;
            let w2_t = to_f32(self.geo2.weight.clone())?.t()?;
            let b2 = self.geo2.bias.as_ref().map(|t| to_f32(t.clone())).transpose()?;
            let apply_mlp = |rows: &Tensor| -> folo_core::Result<Tensor> {
                let mut h = rows.matmul(&w1_t)?;
                if let Some(bias) = &b1 {
                    h = h.add(bias)?;
                }
                let h = h.silu()?;
                let mut y = h.matmul(&w2_t)?;
                if let Some(bias) = &b2 {
                    y = y.add(bias)?;
                }
                Ok(y)
            };
            let out_flat = if total_rows <= max_rows {
                apply_mlp(&geo_flat)?
            } else {
                let mut parts = Vec::with_capacity(total_rows.div_ceil(max_rows));
                let mut start = 0;
                while start < total_rows {
                    let len = max_rows.min(total_rows - start);
                    let chunk = geo_flat.narrow(0, start, len)?.contiguous()?;
                    parts.push(apply_mlp(&chunk)?);
                    start += len;
                }
                Tensor::cat(&parts, 0)?
            };
            Ok(out_flat.reshape([b, k, k2, self.heads])?.transpose(2, 3)?.transpose(1, 2)?)
        })
    }

    /// Try computing the additive per-head pairwise geometric bias `[B, heads, N, N]` in `F32` directly
    /// from packed `boxes_xyxy: [B, N, 4]` via the fused GPU WGSL kernel (`folo_gpu::try_sparse_geo_bias`),
    /// returning `Ok(None)` on CPU or when weights/shapes fall outside the fused kernel contract.
    pub(super) fn try_geo_bias_from_boxes(&self, boxes_xyxy: &Tensor) -> Result<Option<Tensor>> {
        if boxes_xyxy.device().is_cpu() {
            return Ok(None);
        }
        let (Some(b1), None) = (&self.geo1.bias, &self.geo2.bias) else {
            return Ok(None);
        };
        Ok(folo_gpu::try_sparse_geo_bias(boxes_xyxy, &self.geo1.weight, b1, &self.geo2.weight)?)
    }

    /// Run one Geometry-Biased Self-Attention + FFN layer on `x: [B, K, d_q]` and `geo_rel: [B, K, K, 5]`
    /// (both `F32`), returning `[B, K, d_q]` in `F32`.
    pub fn forward_with_geo(&self, x: &Tensor, geo_rel: &Tensor) -> Result<Tensor> {
        self.forward_with_geo_and_mask(x, geo_rel, None)
    }

    /// Run one Geometry-Biased Self-Attention + FFN layer on `x: [B, N, d_q]` and `geo_rel: [B, N, N, 5]`
    /// with an optional additive `F32` attention mask `attn_mask` broadcastable to `[B, heads, N, N]`
    /// (`0.0` for allowed keys, `-1e9` for blocked keys), returning `[B, N, d_q]` in `F32`.
    pub fn forward_with_geo_and_mask(
        &self,
        x: &Tensor,
        geo_rel: &Tensor,
        attn_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (_, _, d_q) = x.dims3()?;
        if d_q != self.d_q {
            return Err(Error::Invalid(format!("SparseRefineLayer: expected d_q={}, got {d_q}", self.d_q)));
        }
        let geo_bias = self.project_geo_bias_with_chunk(geo_rel, GEO_MLP_MAX_ROWS)?;
        self.forward_with_bias_and_mask(x, &geo_bias, attn_mask)
    }

    /// Run one Geometry-Biased Self-Attention + FFN layer on `x: [B, N, d_q]` directly from packed
    /// `boxes_xyxy: [B, N, 4]` (`F32`, `[x1, y1, x2, y2]` in input pixels) with an optional additive
    /// `F32` attention mask `attn_mask`, using the fused GPU WGSL kernel when available and falling
    /// back to `pairwise_box_relations` + `project_geo_bias_with_chunk` otherwise.
    pub fn forward_with_boxes_and_mask(
        &self,
        x: &Tensor,
        boxes_xyxy: &Tensor,
        attn_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (b, n, d_q) = x.dims3()?;
        if d_q != self.d_q {
            return Err(Error::Invalid(format!("SparseRefineLayer: expected d_q={}, got {d_q}", self.d_q)));
        }
        if boxes_xyxy.dims() != [b, n, 4] {
            return Err(Error::Invalid(format!(
                "SparseRefineLayer: boxes_xyxy {:?} does not match expected [{b}, {n}, 4]",
                boxes_xyxy.dims()
            )));
        }
        if let Some(geo_bias) = self.try_geo_bias_from_boxes(boxes_xyxy)? {
            return self.forward_with_bias_and_mask(x, &geo_bias, attn_mask);
        }
        let geo_rel = folo_core::with_autocast(false, || pairwise_box_relations_xyxy(boxes_xyxy))?;
        let geo_bias = self.project_geo_bias_with_chunk(&geo_rel, GEO_MLP_MAX_ROWS)?;
        self.forward_with_bias_and_mask(x, &geo_bias, attn_mask)
    }

    /// Shared multi-layer helper for [`super::SparseQueryRefiner`] and CDN: tries the fused GPU
    /// `try_sparse_geo_bias` path from lazily packed `boxes_xyxy` (skipping `pairwise_box_relations`
    /// completely on GPU), or lazily materializes and reuses `cached_geo_rel` on CPU / fallback.
    pub(super) fn forward_with_topk_boxes_and_mask(
        &self,
        x: &Tensor,
        boxes: &TopkBoxes,
        boxes_xyxy: &mut Option<Tensor>,
        cached_geo_rel: &mut Option<Tensor>,
        attn_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (_, _, d_q) = x.dims3()?;
        if d_q != self.d_q {
            return Err(Error::Invalid(format!("SparseRefineLayer: expected d_q={}, got {d_q}", self.d_q)));
        }
        if !x.device().is_cpu() {
            let xyxy = match boxes_xyxy {
                Some(t) => t,
                None => boxes_xyxy.insert(folo_core::with_autocast(false, || boxes.as_xyxy())?),
            };
            if let Some(geo_bias) = self.try_geo_bias_from_boxes(xyxy)? {
                return self.forward_with_bias_and_mask(x, &geo_bias, attn_mask);
            }
        }
        let geo_rel = match cached_geo_rel {
            Some(t) => t,
            None => cached_geo_rel.insert(folo_core::with_autocast(false, || pairwise_box_relations(boxes))?),
        };
        let geo_bias = self.project_geo_bias_with_chunk(geo_rel, GEO_MLP_MAX_ROWS)?;
        self.forward_with_bias_and_mask(x, &geo_bias, attn_mask)
    }

    fn forward_with_bias_and_mask(
        &self,
        x: &Tensor,
        geo_bias: &Tensor,
        attn_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (b, k, d_q) = x.dims3()?;
        let hd = self.head_dim();
        let scale = (hd as f64).powf(-0.5) as f32;
        let gpu_fused = x.device().is_gpu() && x.dtype() == DType::F32;

        // Pre-LN 1 + QKV projection.
        let h1 = layer_norm_f32(&self.norm1, x)?;
        let qkv = lin_f32(&self.qkv, &h1)?;

        // Multi-head attention with additive geometric bias (and optional block mask) strictly in F32.
        let attn_out = folo_core::with_autocast(false, || -> folo_core::Result<Tensor> {
            let (q, k_t, v) = if gpu_fused
                && let Some((q_f, k_f, v_f)) = folo_gpu::try_qkv_split_heads(&qkv, self.heads)?
            {
                (q_f, k_f.transpose(2, 3)?, v_f)
            } else {
                let head_view = |off: usize| -> folo_core::Result<Tensor> {
                    qkv.narrow(2, off, d_q)?.reshape([b, k, self.heads, hd])?.transpose(1, 2)
                };
                (head_view(0)?, head_view(d_q)?.transpose(2, 3)?, head_view(2 * d_q)?)
            };
            let scores = q.matmul_scaled_as(&k_t, scale, DType::F32)?;
            let probs = if gpu_fused
                && let Some(p) = folo_gpu::try_bias_mask_softmax(&scores, geo_bias, attn_mask)?
            {
                p
            } else {
                let mut s = scores.add(geo_bias)?;
                if let Some(mask) = attn_mask {
                    s = s.add(mask)?;
                }
                s.softmax(3)?
            };
            probs.matmul(&v)?.transpose(1, 2)?.contiguous()?.reshape([b, k, d_q])
        })?;

        let res_scale = |base: &Tensor, delta: &Tensor, gamma: &Tensor| -> Result<Tensor> {
            Ok(folo_core::with_autocast(false, || -> folo_core::Result<Tensor> {
                base.add(&delta.mul(&to_f32(gamma.clone())?.reshape([1, 1, d_q])?)?)
            })?)
        };
        let finish_res =
            |base: &Tensor, d: Tensor, b_opt: Option<&Tensor>, gamma: &Tensor| -> Result<Tensor> {
                if let Some(y) = folo_gpu::try_gated_residual_add(base, &d, b_opt, Some(gamma), DType::F32)? {
                    return Ok(y);
                }
                let d32 = match b_opt {
                    Some(bi) => folo_core::with_autocast(false, || to_f32(d)?.add(&to_f32(bi.clone())?))?,
                    None => to_f32(d)?,
                };
                res_scale(base, &d32, gamma)
            };

        // Output projection + F32 LayerScale residual 1 + Pre-LN 2.
        let (t1, h2) = if gpu_fused {
            let (proj_d, proj_b) =
                linear_no_bias_gpu(&self.proj, &cast_if_no_autocast(&attn_out, self.proj.weight.dtype())?)?;
            if let Some((Some(t1_f), h2_f)) = folo_gpu::try_norm_residual_affine(
                x,
                &proj_d,
                proj_b,
                Some(&self.gamma1),
                self.norm2.weight.as_ref(),
                self.norm2.bias.as_ref(),
                self.norm2.epsilon() as f32,
                true,
                DType::F32,
            )? {
                (t1_f, h2_f)
            } else {
                let t1 = finish_res(x, proj_d, proj_b, &self.gamma1)?;
                let h2 = layer_norm_f32(&self.norm2, &t1)?;
                (t1, h2)
            }
        } else {
            let attn_proj = lin_f32(&self.proj, &attn_out)?;
            let t1 = res_scale(x, &attn_proj, &self.gamma1)?;
            let h2 = layer_norm_f32(&self.norm2, &t1)?;
            (t1, h2)
        };

        // 2× SiLU FFN + F32 LayerScale residual 2.
        let f1 = if gpu_fused {
            let (f1_d, f1_b) =
                linear_no_bias_gpu(&self.ffn1, &cast_if_no_autocast(&h2, self.ffn1.weight.dtype())?)?;
            if let Some(y) = folo_gpu::try_bias_act(&f1_d, f1_b, folo_gpu::BiasAct::Silu, DType::F32)? {
                y
            } else {
                let pre = match f1_b {
                    Some(bi) => folo_core::with_autocast(false, || to_f32(f1_d)?.add(&to_f32(bi.clone())?))?,
                    None => to_f32(f1_d)?,
                };
                pre.silu()?
            }
        } else {
            lin_f32(&self.ffn1, &h2)?.silu()?
        };
        if gpu_fused {
            let (f2_d, f2_b) =
                linear_no_bias_gpu(&self.ffn2, &cast_if_no_autocast(&f1, self.ffn2.weight.dtype())?)?;
            return finish_res(&t1, f2_d, f2_b, &self.gamma2);
        }
        let f2 = lin_f32(&self.ffn2, &f1)?;
        res_scale(&t1, &f2, &self.gamma2)
    }
}

impl Module for SparseRefineLayer {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        f("gamma1", &self.gamma1, TensorKind::Parameter);
        f("gamma2", &self.gamma2, TensorKind::Parameter);
    }

    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("norm1", &self.norm1);
        f("qkv", &self.qkv);
        f("proj", &self.proj);
        f("geo1", &self.geo1);
        f("geo2", &self.geo2);
        f("norm2", &self.norm2);
        f("ffn1", &self.ffn1);
        f("ffn2", &self.ffn2);
    }
}

impl Fuse for SparseRefineLayer {
    fn fuse_(&mut self) -> Result<()> {
        Ok(())
    }
}
