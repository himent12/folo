//! Pure-Rust/WGSL Windowed+Global Vision Transformer + Spatial Tuning Adapter (`VitStaBackbone`)
//! for FOLO v2 (`folo2-*` with `vit_backbone = Some("dinov2_s" | "dinov2_s_reg4" | "vit_t")`).
//!
//! Pairs a DINOv2-compatible 12-layer Pre-LN Vision Transformer (`patch_embed` `16×16`, learned
//! 2-D bilinearly interpolated `pos_embed`, optional register tokens, ViTDet/RF-DETR windowed+global
//! FlashAttention schedule with `{2, 5, 8, 11}` global layers, GELU `4×` MLP, and `F32` LayerScale
//! residuals) with a lightweight 3-stage Spatial Tuning Adapter (STA) detail conv stream that fuses
//! high-resolution spatial detail with ViT taps `{5, 8, 11}` into the exact `[P2, P3, P4, P5, g_scene]`
//! pyramid expected by [`super::NeckV2`].

use std::sync::{Arc, RwLock};

use folo_core::{DType, Device, Tensor};
use folo_nn::{
    Activation, Conv2d, Conv2dConfig, ConvBnAct, Error, Forward, LayerNorm, Linear, Module, ModuleList,
    Result, TensorKind,
};

mod window;

use window::{WindowMaskCache, WindowPlan, cached_window_mask, new_window_mask_cache, promote_lru};
pub use window::{build_window_attn_mask, resolve_window_grid};

use super::{active_attn_dtype, linear_no_bias_gpu, to_dtype_if_needed, to_f32};
use crate::model::blocks::{Fuse, Init, impl_fuse};
use crate::model::init::LayerInit;

/// LayerNorm epsilon matching DINOv2 (`1e-6`).
pub const VIT_NORM_EPS: f64 = 1e-6;

/// Initial value for `VitBlock` LayerScale vectors (`ls1`, `ls2`) when built from scratch.
/// Overwritten verbatim when loading pretrained DINOv2 weights via `--weights`.
pub const VIT_LAYERSCALE_INIT: f32 = 1e-2;

/// Bounded LRU cache capacity for 1-D bilinear interpolation weight matrices in [`VitStaBackbone`].
const INTERP_CACHE_CAPACITY: usize = 16;

type InterpCacheKey = (Device, usize, usize);
type InterpCacheEntry = (InterpCacheKey, Tensor);

/// Architectural hyperparameters for a [`VitStaBackbone`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VitBackboneSpec {
    /// Canonical config name (`"dinov2_s"`, `"dinov2_s_reg4"`, `"vit_t"`, or `"custom"`).
    pub name: &'static str,
    /// Transformer embedding dimension (`384` for `dinov2_s*`, `192` for `vit_t`).
    pub dim: usize,
    /// Number of Pre-LN Transformer blocks (`12`).
    pub depth: usize,
    /// Number of self-attention heads (`6` for `dinov2_s*`, `3` for `vit_t`).
    pub heads: usize,
    /// MLP hidden expansion ratio (`4`).
    pub mlp_ratio: usize,
    /// Square patch embedding kernel and stride (`16`).
    pub patch_size: usize,
    /// Window side length in patch tokens (`10` -> `4×4` windows of `10×10` at 640 px).
    pub window_size: usize,
    /// Block indices using global attention (only `..num_global_layers` are active).
    pub global_layers: [usize; 4],
    /// Number of active entries in `global_layers`.
    pub num_global_layers: usize,
    /// Number of learnable register tokens (`0` or `4`).
    pub num_register_tokens: usize,
    /// Square base grid size `(base_h, base_w)` of learned `pos_embed` (`40` for 640 px / patch 16).
    pub base_grid: usize,
    /// Block indices tapped for `[P3 (2× up), P4 (1×), P5 (final norm + 2× down)]`.
    pub tap_layers: [usize; 3],
    /// STA detail stream channels `[c_s4, c_s8, c_s16]`.
    pub sta_channels: [usize; 3],
}

impl VitBackboneSpec {
    /// DINOv2-Small (`dim=384, depth=12, heads=6, patch=16, window=10`, no registers, Apache-2.0).
    pub const DINOV2_S: Self = Self {
        name: "dinov2_s",
        dim: 384,
        depth: 12,
        heads: 6,
        mlp_ratio: 4,
        patch_size: 16,
        window_size: 10,
        global_layers: [2, 5, 8, 11],
        num_global_layers: 4,
        num_register_tokens: 0,
        base_grid: 40,
        tap_layers: [5, 8, 11],
        sta_channels: [48, 96, 192],
    };

    /// DINOv2-Small with 4 register tokens (`facebook/dinov2-with-registers-small`, Apache-2.0).
    pub const DINOV2_S_REG4: Self = Self { name: "dinov2_s_reg4", num_register_tokens: 4, ..Self::DINOV2_S };

    /// Compact ViT-Tiny (`dim=192, depth=12, heads=3, patch=16, window=10`) for `folo2-s`.
    pub const VIT_T: Self = Self {
        name: "vit_t",
        dim: 192,
        depth: 12,
        heads: 3,
        mlp_ratio: 4,
        patch_size: 16,
        window_size: 10,
        global_layers: [2, 5, 8, 11],
        num_global_layers: 4,
        num_register_tokens: 0,
        base_grid: 40,
        tap_layers: [5, 8, 11],
        sta_channels: [32, 64, 128],
    };

    /// Look up a built-in ViT backbone specification by config name.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "dinov2_s" => Some(Self::DINOV2_S),
            "dinov2_s_reg4" => Some(Self::DINOV2_S_REG4),
            "vit_t" => Some(Self::VIT_T),
            _ => None,
        }
    }

    /// True if transformer block `idx` runs global self-attention rather than windowed attention.
    pub fn is_global_layer(&self, idx: usize) -> bool {
        self.global_layers[..self.num_global_layers.min(4)].contains(&idx)
    }

    /// Validate all structural invariants of this specification.
    pub fn validate(&self) -> Result<()> {
        if self.dim == 0 || self.heads == 0 || !self.dim.is_multiple_of(self.heads) {
            return Err(Error::Invalid(format!(
                "VitBackboneSpec: dim ({}) must be positive and divisible by heads ({})",
                self.dim, self.heads
            )));
        }
        if self.depth == 0 || self.mlp_ratio == 0 || self.base_grid == 0 {
            return Err(Error::Invalid(format!(
                "VitBackboneSpec: depth ({}), mlp_ratio ({}), and base_grid ({}) must be positive",
                self.depth, self.mlp_ratio, self.base_grid
            )));
        }
        if self.patch_size != 16 {
            return Err(Error::Invalid(format!(
                "VitBackboneSpec: patch_size ({}) must be 16 (matching STA P3/P4/P5 strides)",
                self.patch_size
            )));
        }
        if self.num_global_layers > self.global_layers.len() {
            return Err(Error::Invalid(format!(
                "VitBackboneSpec: num_global_layers ({}) exceeds {}",
                self.num_global_layers,
                self.global_layers.len()
            )));
        }
        if self.tap_layers.iter().any(|&t| t >= self.depth) || self.tap_layers[2] != self.depth - 1 {
            return Err(Error::Invalid(format!(
                "VitBackboneSpec: tap_layers {:?} must be < depth ({}) with tap_layers[2] == depth - 1",
                self.tap_layers, self.depth
            )));
        }
        if self.sta_channels.contains(&0) {
            return Err(Error::Invalid(format!(
                "VitBackboneSpec: sta_channels {:?} must be positive",
                self.sta_channels
            )));
        }
        Ok(())
    }
}

/// Build a row-major `[dst_len, src_len]` 1-D bilinear interpolation matrix matching PyTorch
/// `F.interpolate(..., mode="bilinear", align_corners=False)`.
pub fn build_bilinear_matrix_1d(src_len: usize, dst_len: usize) -> Vec<f32> {
    let mut mat = vec![0.0f32; dst_len * src_len];
    if src_len == 0 || dst_len == 0 {
        return mat;
    }
    let scale = src_len as f64 / dst_len as f64;
    let max_src = (src_len - 1) as f64;
    for y in 0..dst_len {
        let pos = ((y as f64 + 0.5) * scale - 0.5).clamp(0.0, max_src);
        let i0 = pos.floor() as usize;
        let i1 = (i0 + 1).min(src_len - 1);
        let w1 = (pos - i0 as f64) as f32;
        mat[y * src_len + i0] += 1.0 - w1;
        mat[y * src_len + i1] += w1;
    }
    mat
}

fn align_input_dtype(x: &Tensor, target: DType) -> folo_core::Result<Tensor> {
    let active_ac = folo_core::autocast_dtype().is_some() && folo_core::backend::computes_f16(x.device());
    if x.dtype() != target && !active_ac { x.to_dtype(target) } else { Ok(x.clone()) }
}

fn layer_norm_f32(norm: &LayerNorm, x: &Tensor) -> Result<Tensor> {
    Ok(folo_core::with_autocast(false, || -> folo_core::Result<Tensor> {
        let w = norm.weight.as_ref().map(|t| to_f32(t.clone())).transpose()?;
        let b = norm.bias.as_ref().map(|t| to_f32(t.clone())).transpose()?;
        x.layer_norm(w.as_ref(), b.as_ref(), norm.epsilon() as f32)
    })?)
}

/// DINOv2-compatible Pre-LN Transformer block with global/divisible FlashAttention or ViTDet padded
/// masked windowed attention (`F32` softmax with finite `-1e9` key-padding mask), GELU MLP, and
/// `F32` LayerScale residuals (`ls1`, `ls2`).
///
/// Tensor / child names: `norm1`, `qkv`, `proj`, `ls1`, `norm2`, `fc1`, `fc2`, `ls2`.
pub struct VitBlock {
    /// Pre-attention `LayerNorm(dim, eps=1e-6)`.
    pub norm1: LayerNorm,
    /// `Linear(dim → 3·dim, bias=true)` producing `[Q, K, V]`.
    pub qkv: Linear,
    /// `Linear(dim → dim, bias=true)` attention output projection.
    pub proj: Linear,
    /// 1-D LayerScale `[dim]` on the attention residual (`StandardGroups::bn`, no WD/Muon).
    pub ls1: Tensor,
    /// Pre-MLP `LayerNorm(dim, eps=1e-6)`.
    pub norm2: LayerNorm,
    /// `Linear(dim → mlp_ratio·dim, bias=true)` MLP expansion (followed by `GELU`).
    pub fc1: Linear,
    /// `Linear(mlp_ratio·dim → dim, bias=true)` MLP contraction.
    pub fc2: Linear,
    /// 1-D LayerScale `[dim]` on the MLP residual (`StandardGroups::bn`, no WD/Muon).
    pub ls2: Tensor,
    /// Embedding dimension `D`.
    pub dim: usize,
    /// Number of attention heads (`dim % heads == 0`).
    pub heads: usize,
    /// Spatial window size (`0` = global attention).
    pub window_size: usize,
    /// Shared bounded LRU cache of `[1, num_win, 1, seq_w]` `F32` padded window masks.
    window_mask_cache: WindowMaskCache,
}

impl VitBlock {
    /// Build a `VitBlock(dim, heads, mlp_ratio, window_size)` with `ls1`/`ls2` initialized to [`VIT_LAYERSCALE_INIT`].
    pub fn new(
        dim: usize,
        heads: usize,
        mlp_ratio: usize,
        window_size: usize,
        init_ctx: &mut Init,
    ) -> Result<Self> {
        Self::build(dim, heads, mlp_ratio, window_size, new_window_mask_cache(), &mut init_ctx.layers())
    }

    pub(super) fn build(
        dim: usize,
        heads: usize,
        mlp_ratio: usize,
        window_size: usize,
        window_mask_cache: WindowMaskCache,
        init_ctx: &mut LayerInit,
    ) -> Result<Self> {
        if dim == 0 || heads == 0 || !dim.is_multiple_of(heads) || mlp_ratio == 0 {
            return Err(Error::Invalid(format!(
                "VitBlock: invalid dim={dim}, heads={heads}, mlp_ratio={mlp_ratio}"
            )));
        }
        let hidden = dim * mlp_ratio;
        Ok(Self {
            norm1: LayerNorm::new(dim)?.eps(VIT_NORM_EPS)?,
            qkv: init_ctx.linear(dim, 3 * dim),
            proj: init_ctx.linear(dim, dim),
            ls1: Tensor::full([dim], VIT_LAYERSCALE_INIT).requires_grad_(),
            norm2: LayerNorm::new(dim)?.eps(VIT_NORM_EPS)?,
            fc1: init_ctx.linear(dim, hidden),
            fc2: init_ctx.linear(hidden, dim),
            ls2: Tensor::full([dim], VIT_LAYERSCALE_INIT).requires_grad_(),
            dim,
            heads,
            window_size,
            window_mask_cache,
        })
    }

    /// Per-head dimension (`dim / heads`).
    pub fn head_dim(&self) -> usize {
        self.dim / self.heads
    }

    fn shallow_clone(&self) -> Self {
        let lin = |l: &Linear| Linear { weight: l.weight.clone(), bias: l.bias.clone() };
        let norm = |n: &LayerNorm| {
            LayerNorm::from_tensors(n.dim(), n.weight.clone(), n.bias.clone(), n.epsilon())
                .expect("valid LayerNorm")
        };
        Self {
            norm1: norm(&self.norm1),
            qkv: lin(&self.qkv),
            proj: lin(&self.proj),
            ls1: self.ls1.clone(),
            norm2: norm(&self.norm2),
            fc1: lin(&self.fc1),
            fc2: lin(&self.fc2),
            ls2: self.ls2.clone(),
            dim: self.dim,
            heads: self.heads,
            window_size: self.window_size,
            window_mask_cache: Arc::clone(&self.window_mask_cache),
        }
    }

    fn forward_tokens_checkpointed(
        &self,
        x: &Tensor,
        gh: usize,
        gw: usize,
        num_reg: usize,
        attn_dt: DType,
    ) -> Result<Tensor> {
        let blk = self.shallow_clone();
        // Fused QKV/windowed attention and LayerScale residual/LayerNorm ops support both `no_grad`
        // forward and `with_grad` recomputation; pass `in_checkpoint = true` so adapters with fewer
        // than 9 storage buffer slots degrade identically in both passes.
        folo_nn::checkpoint_module(self, &[x], move |xs| {
            blk.forward_tokens_impl(&xs[0], gh, gw, num_reg, attn_dt, true)
        })
    }

    fn run_flash_attn(
        &self,
        qkv: &Tensor,
        batch: usize,
        seq: usize,
        scale: f32,
    ) -> folo_core::Result<Tensor> {
        let (c, h, hd) = (self.dim, self.heads, self.head_dim());
        let head_view = |off: usize| -> folo_core::Result<Tensor> {
            qkv.narrow(2, off, c)?.reshape([batch, seq, h, hd])?.transpose(1, 2)?.contiguous()
        };
        let (q, k, v) = (head_view(0)?, head_view(c)?, head_view(2 * c)?);
        Tensor::flash_attn_with(&q, &k, &v, scale, false, 0, true)?.reshape([batch, seq, c])
    }

    fn run_masked_attn(
        &self,
        qkv: &Tensor,
        b: usize,
        num_win: usize,
        seq: usize,
        scale: f32,
        mask: &Tensor,
    ) -> folo_core::Result<Tensor> {
        let (c, h, hd) = (self.dim, self.heads, self.head_dim());
        let batch = b * num_win;
        let attn_dt = qkv.dtype();
        let head_view = |off: usize| -> folo_core::Result<Tensor> {
            qkv.narrow(2, off, c)?.reshape([batch, seq, h, hd])?.transpose(1, 2)
        };
        let q = head_view(0)?;
        let k_t = head_view(c)?.transpose(2, 3)?;
        let v = head_view(2 * c)?;
        let scores = q
            .matmul_scaled_as(&k_t, scale, DType::F32)?
            .reshape([b, num_win, h * seq, seq])?
            .add(mask)?
            .reshape([batch, h, seq, seq])?;
        let probs = scores.softmax(3)?;
        let mm_dt = if folo_core::backend::computes_f16(qkv.device()) { attn_dt } else { DType::F32 };
        let probs_mm = to_dtype_if_needed(probs, mm_dt)?;
        let v_mm = to_dtype_if_needed(v, mm_dt)?;
        let out = probs_mm.matmul(&v_mm)?.transpose(1, 2)?.contiguous()?.reshape([batch, seq, c])?;
        to_dtype_if_needed(out, attn_dt)
    }

    /// Forward pass on `F32` tokens `[B, num_reg + gh * gw, dim]`, returning `F32` tokens of the same shape.
    pub fn forward_tokens(
        &self,
        x: &Tensor,
        gh: usize,
        gw: usize,
        num_reg: usize,
        attn_dt: DType,
    ) -> Result<Tensor> {
        self.forward_tokens_impl(x, gh, gw, num_reg, attn_dt, false)
    }

    fn forward_tokens_impl(
        &self,
        x: &Tensor,
        gh: usize,
        gw: usize,
        num_reg: usize,
        attn_dt: DType,
        in_checkpoint: bool,
    ) -> Result<Tensor> {
        let (b, total_n, c) = x
            .dims3()
            .map_err(|_| Error::Invalid(format!("VitBlock: expected [B, N, C], got {:?}", x.dims())))?;
        if gh == 0 || gw == 0 {
            return Err(Error::Invalid(format!("VitBlock: grid dims ({gh}, {gw}) must be positive")));
        }
        let sp_n = gh
            .checked_mul(gw)
            .ok_or_else(|| Error::Invalid(format!("VitBlock: grid dims ({gh}, {gw}) overflow")))?;
        if c != self.dim || total_n != num_reg + sp_n {
            return Err(Error::Invalid(format!(
                "VitBlock: expected [B, {}, {}], got {:?}",
                num_reg + sp_n,
                self.dim,
                x.dims()
            )));
        }
        let scale = (self.head_dim() as f64).powf(-0.5) as f32;
        let lin =
            |layer: &Linear, inp: &Tensor| layer.forward(&align_input_dtype(inp, layer.weight.dtype())?);
        let res_scale = |base: &Tensor, delta: &Tensor, ls: &Tensor| -> Result<Tensor> {
            Ok(folo_core::with_autocast(false, || -> folo_core::Result<Tensor> {
                base.add(&delta.mul(&to_f32(ls.clone())?.reshape([1, 1, c])?)?)
            })?)
        };

        let qkv = to_dtype_if_needed(lin(&self.qkv, &layer_norm_f32(&self.norm1, x)?)?, attn_dt)?;
        let wp = WindowPlan::resolve(gh, gw, self.window_size);
        let pad_mask = wp
            .is_padded()
            .then(|| {
                cached_window_mask(&self.window_mask_cache, qkv.device(), gh, gw, self.window_size, num_reg)
            })
            .transpose()?;
        let slots = folo_gpu::effective_storage_slots(x.device()).unwrap_or(0);
        let (fuse_attn, fuse_nr, fuse_add) =
            (!in_checkpoint || slots >= 8, !in_checkpoint || slots >= 9, !in_checkpoint || slots >= 7);
        let attn = folo_core::with_autocast(false, || -> folo_core::Result<Tensor> {
            let win_opt = (!wp.is_global() && !wp.is_padded()).then_some((gh, gw, wp.wh, wp.ww, num_reg));
            if fuse_attn
                && (wp.is_global() || !wp.is_padded())
                && let Some(y) = folo_gpu::try_vit_qkv_flash_attn(&qkv, self.heads, scale, win_opt)?
            {
                return Ok(y);
            }
            if wp.is_global() {
                return self.run_flash_attn(&qkv, b, total_n, scale);
            }
            let (wh, ww, nw_h, nw_w) = (wp.wh, wp.ww, wp.nw_h, wp.nw_w);
            let num_win = wp.num_windows();
            let win_tok = wp.win_tokens();
            let c3 = 3 * c;
            let partition = |sp: &Tensor| -> folo_core::Result<Tensor> {
                sp.reshape([b * nw_h, wh, nw_w, ww * c3])?.transpose(1, 2)?.contiguous()?.reshape([
                    b * num_win,
                    win_tok,
                    c3,
                ])
            };
            let unpartition = |w_sp: &Tensor| -> folo_core::Result<Tensor> {
                let grid = w_sp.reshape([b * nw_h, nw_w, wh, ww * c])?.transpose(1, 2)?.contiguous()?;
                if wp.is_padded() {
                    grid.reshape([b, wp.ph, wp.pw, c])?
                        .narrow(1, 0, gh)?
                        .narrow(2, 0, gw)?
                        .contiguous()?
                        .reshape([b, sp_n, c])
                } else {
                    grid.reshape([b, sp_n, c])
                }
            };
            let run_win_attn = |qkv_w: &Tensor, seq_w: usize| -> folo_core::Result<Tensor> {
                if let Some(mask) = pad_mask.as_ref() {
                    self.run_masked_attn(qkv_w, b, num_win, seq_w, scale, mask)
                } else {
                    self.run_flash_attn(qkv_w, b * num_win, seq_w, scale)
                }
            };
            let prepare_sp = |sp: &Tensor| -> folo_core::Result<Tensor> {
                if wp.is_padded() {
                    let padded =
                        sp.reshape([b, gh, gw, c3])?.pad(&[(0, wp.pad_h), (0, wp.pad_w), (0, 0)], 0.0)?;
                    partition(&padded)
                } else {
                    partition(sp)
                }
            };
            if num_reg == 0 {
                let qkv_w = prepare_sp(&qkv)?;
                let out_w = run_win_attn(&qkv_w, win_tok)?;
                unpartition(&out_w)
            } else {
                let qkv_reg = qkv.narrow(1, 0, num_reg)?;
                let qkv_sp = qkv.narrow(1, num_reg, sp_n)?;
                let qkv_reg_w =
                    qkv_reg.unsqueeze(1)?.repeat(&[1, num_win, 1, 1])?.reshape([b * num_win, num_reg, c3])?;
                let qkv_sp_w = prepare_sp(&qkv_sp)?;
                let qkv_w = Tensor::cat(&[&qkv_reg_w, &qkv_sp_w], 1)?;
                let out_w = run_win_attn(&qkv_w, num_reg + win_tok)?;
                let out_reg =
                    out_w.narrow(1, 0, num_reg)?.reshape([b, num_win, num_reg, c])?.mean(1, false)?;
                let out_sp = unpartition(&out_w.narrow(1, num_reg, win_tok)?)?;
                Tensor::cat(&[&out_reg, &out_sp], 1)
            }
        })?;

        let gpu_fused = x.device().is_gpu() && x.dtype() == DType::F32;
        let finish_res = |base: &Tensor, d: Tensor, b: Option<&Tensor>, ls: &Tensor| -> Result<Tensor> {
            if fuse_add && let Some(y) = folo_gpu::try_gated_residual_add(base, &d, b, Some(ls), DType::F32)?
            {
                return Ok(y);
            }
            let d32 = match b {
                Some(b) => folo_core::with_autocast(false, || to_f32(d)?.add(&to_f32(b.clone())?))?,
                None => to_f32(d)?,
            };
            res_scale(base, &d32, ls)
        };
        let (t1, fc1_in) = if gpu_fused && (fuse_nr || fuse_add) {
            let (proj_d, proj_b) =
                linear_no_bias_gpu(&self.proj, &align_input_dtype(&attn, self.proj.weight.dtype())?)?;
            // Keep `n2` in `F32` under active AMP (matching `align_input_dtype`) so `fc1` backward
            // computes `d_n2` in `F32` and scaled gradients never overflow `F16`.
            let active_ac =
                folo_core::autocast_dtype().is_some() && folo_core::backend::computes_f16(x.device());
            let n2_dt = if active_ac { DType::F32 } else { self.fc1.weight.dtype() };
            if fuse_nr
                && let Some((Some(t1_f), n2_f)) = folo_gpu::try_norm_residual_affine(
                    x,
                    &proj_d,
                    proj_b,
                    Some(&self.ls1),
                    self.norm2.weight.as_ref(),
                    self.norm2.bias.as_ref(),
                    self.norm2.epsilon() as f32,
                    true,
                    n2_dt,
                )?
            {
                (t1_f, n2_f)
            } else {
                let t1 = finish_res(x, proj_d, proj_b, &self.ls1)?;
                let n2 = align_input_dtype(&layer_norm_f32(&self.norm2, &t1)?, self.fc1.weight.dtype())?;
                (t1, n2)
            }
        } else {
            let t1 = res_scale(x, &to_f32(lin(&self.proj, &attn)?)?, &self.ls1)?;
            let n2 = align_input_dtype(&layer_norm_f32(&self.norm2, &t1)?, self.fc1.weight.dtype())?;
            (t1, n2)
        };
        let h = to_dtype_if_needed(self.fc1.forward(&fc1_in)?, attn_dt)?.gelu()?;
        if gpu_fused && fuse_add {
            let (fc2_d, fc2_b) =
                linear_no_bias_gpu(&self.fc2, &align_input_dtype(&h, self.fc2.weight.dtype())?)?;
            return finish_res(&t1, fc2_d, fc2_b, &self.ls2);
        }
        res_scale(&t1, &to_f32(lin(&self.fc2, &h)?)?, &self.ls2)
    }
}

impl Module for VitBlock {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        f("ls1", &self.ls1, TensorKind::Parameter);
        f("ls2", &self.ls2, TensorKind::Parameter);
    }

    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("norm1", &self.norm1);
        f("qkv", &self.qkv);
        f("proj", &self.proj);
        f("norm2", &self.norm2);
        f("fc1", &self.fc1);
        f("fc2", &self.fc2);
    }
}

impl Fuse for VitBlock {
    fn fuse_(&mut self) -> Result<()> {
        Ok(())
    }
}

/// Windowed+Global Vision Transformer + Spatial Tuning Adapter (`VitStaBackbone`).
///
/// Tensor / child names under `backbone.`:
/// - ViT stream: `patch_embed`, `pos_embed`, optional `register_tokens`, `block0..block{depth-1}`, `norm`.
/// - STA detail stream & pyramid projections: `sta_stem`, `sta_s4`, `sta_s8`, `sta_s16`,
///   `sta_p2_proj`, `sta_p3_proj`, `sta_p4_proj`, `sta_p5_down`, `sta_p5_proj`.
pub struct VitStaBackbone {
    /// Active ViT + STA specification.
    pub spec: VitBackboneSpec,
    /// `Conv2d(in_channels → dim, k=patch_size, s=patch_size, p=0, bias=true)`.
    pub patch_embed: Conv2d,
    /// Learned spatial positional embedding `[1, base_grid * base_grid, dim]` (bilinearly interpolated on the fly).
    pub pos_embed: Tensor,
    /// Optional learnable register tokens `[1, num_register_tokens, dim]` (`dinov2_s_reg4`).
    pub register_tokens: Option<Tensor>,
    /// `depth` Pre-LN Transformer blocks (`block0..block{depth-1}`).
    pub blocks: ModuleList<VitBlock>,
    /// Final `LayerNorm(dim, eps=1e-6)` applied to the last block output (DINOv2-compatible).
    pub norm: LayerNorm,
    /// STA stride-2 stem `Conv(in_channels → sta_c[0], 3×3, s=2)`.
    pub sta_stem: ConvBnAct,
    /// STA stride-4 detail stage `Conv(sta_c[0] → sta_c[0], 3×3, s=2)` (P2 detail).
    pub sta_s4: ConvBnAct,
    /// STA stride-8 detail stage `Conv(sta_c[0] → sta_c[1], 3×3, s=2)` (P3 detail).
    pub sta_s8: ConvBnAct,
    /// STA stride-16 detail stage `Conv(sta_c[1] → sta_c[2], 3×3, s=2)` (P4 detail).
    pub sta_s16: ConvBnAct,
    /// `Conv(sta_c[0] → c_p2, 1×1)` projecting STA stride-4 detail into `NeckV2` P2 width.
    pub sta_p2_proj: ConvBnAct,
    /// `Conv(dim + sta_c[1] → c_p3, 1×1)` fusing `up2(tap0)` + STA stride-8 detail into P3 width.
    pub sta_p3_proj: ConvBnAct,
    /// `Conv(dim + sta_c[2] → c_p4, 1×1)` fusing `tap1` + STA stride-16 detail into P4 width.
    pub sta_p4_proj: ConvBnAct,
    /// Depthwise `Conv(dim → dim, 3×3, s=2, g=dim, act=Identity)` downsampling post-`norm` `tap2` to P5/32.
    pub sta_p5_down: ConvBnAct,
    /// `Conv(dim → c_p5, 1×1)` projecting downsampled ViT P5 features into `NeckV2` P5 width.
    pub sta_p5_proj: ConvBnAct,
    /// Target output pyramid channels `[c_p2, c_p3, c_p4, c_p5]`.
    pub out_channels: [usize; 4],
    /// Opt-in per-block activation checkpointing during training (`is_grad_enabled()`).
    grad_checkpoint: bool,
    /// Bounded LRU cache of 1-D bilinear interpolation matrices `[dst, src]` in `F32`.
    interp_cache: RwLock<Vec<InterpCacheEntry>>,
}

impl VitStaBackbone {
    /// Construct a `VitStaBackbone` from `spec`, `in_channels`, and target pyramid channels
    /// `[c_p2, c_p3, c_p4, c_p5]`.
    pub fn new(
        spec: VitBackboneSpec,
        in_channels: usize,
        out_channels: [usize; 4],
        init_ctx: &mut Init,
    ) -> Result<Self> {
        Self::build(spec, in_channels, out_channels, &mut init_ctx.layers())
    }

    pub(super) fn build(
        spec: VitBackboneSpec,
        in_channels: usize,
        out_channels: [usize; 4],
        i: &mut LayerInit,
    ) -> Result<Self> {
        spec.validate()?;
        let [c_p2, c_p3, c_p4, c_p5] = out_channels;
        if in_channels == 0 || out_channels.contains(&0) || !c_p5.is_multiple_of(2) {
            return Err(Error::Invalid(format!(
                "VitStaBackbone: invalid in_channels={in_channels}, out_channels={out_channels:?} (c_p5 must be even)"
            )));
        }
        let dim = spec.dim;
        let patch_cfg = Conv2dConfig::new(in_channels, dim, spec.patch_size)
            .stride(spec.patch_size)
            .padding(0)
            .bias(true);
        let patch_embed = i.conv2d(patch_cfg);
        let pos_embed = i.randn([1, spec.base_grid * spec.base_grid, dim], 0.02).requires_grad_();
        let register_tokens = (spec.num_register_tokens > 0)
            .then(|| i.randn([1, spec.num_register_tokens, dim], 0.02).requires_grad_());
        let window_mask_cache = new_window_mask_cache();
        let mut blocks = Vec::with_capacity(spec.depth);
        for idx in 0..spec.depth {
            let ws = if spec.is_global_layer(idx) { 0 } else { spec.window_size };
            blocks.push(VitBlock::build(
                dim,
                spec.heads,
                spec.mlp_ratio,
                ws,
                Arc::clone(&window_mask_cache),
                i,
            )?);
        }
        let [cs4, cs8, cs16] = spec.sta_channels;
        Ok(Self {
            spec,
            patch_embed,
            pos_embed,
            register_tokens,
            blocks: ModuleList::with_prefix("block", blocks),
            norm: LayerNorm::new(dim)?.eps(VIT_NORM_EPS)?,
            sta_stem: i.conv(in_channels, cs4, 3, 2),
            sta_s4: i.conv(cs4, cs4, 3, 2),
            sta_s8: i.conv(cs4, cs8, 3, 2),
            sta_s16: i.conv(cs8, cs16, 3, 2),
            sta_p2_proj: i.conv(cs4, c_p2, 1, 1),
            sta_p3_proj: i.conv(dim + cs8, c_p3, 1, 1),
            sta_p4_proj: i.conv(dim + cs16, c_p4, 1, 1),
            sta_p5_down: i.conv_with(dim, dim, 3, 2, dim, Activation::Identity),
            sta_p5_proj: i.conv(dim, c_p5, 1, 1),
            out_channels,
            grad_checkpoint: false,
            interp_cache: RwLock::new(Vec::new()),
        })
    }

    /// Enable or disable per-block activation (gradient) checkpointing during training.
    pub fn set_grad_checkpoint(&mut self, on: bool) {
        self.grad_checkpoint = on;
    }

    /// Whether per-block gradient checkpointing is enabled for training forwards.
    pub fn grad_checkpoint(&self) -> bool {
        self.grad_checkpoint
    }

    fn cached_interp_1d(&self, dev: Device, src_len: usize, dst_len: usize) -> Result<Tensor> {
        let key = (dev, src_len, dst_len);
        let hit = {
            let cache = self.interp_cache.read().expect("interp_cache poisoned");
            cache
                .iter()
                .rposition(|(k, _)| *k == key)
                .map(|pos| (cache[pos].1.clone(), pos + 1 == cache.len()))
        };
        if let Some((mat, is_mru)) = hit {
            return Ok(if is_mru {
                mat
            } else {
                promote_lru(&mut self.interp_cache.write().expect("interp_cache poisoned"), &key)
                    .unwrap_or(mat)
            });
        }
        let mat = {
            let _g = folo_core::no_grad();
            Tensor::from_vec(build_bilinear_matrix_1d(src_len, dst_len), [dst_len, src_len])?
                .to_device(dev)?
        };
        let mut cache = self.interp_cache.write().expect("interp_cache poisoned");
        if let Some(existing) = promote_lru(&mut cache, &key) {
            return Ok(existing);
        }
        if cache.len() >= INTERP_CACHE_CAPACITY {
            cache.remove(0);
        }
        cache.push((key, mat.clone()));
        Ok(mat)
    }

    /// Pre-populate and collect cached bilinear interpolation & padded window mask tensors for GPU
    /// [`folo_gpu::ForwardPlans`].
    pub(crate) fn extra_plan_tensors(&self, dev: Device, h: usize, w: usize) -> Result<Vec<Tensor>> {
        let (gh, gw, base) = (h / self.spec.patch_size, w / self.spec.patch_size, self.spec.base_grid);
        let mut out = Vec::new();
        if gh != base {
            out.push(self.cached_interp_1d(dev, base, gh)?);
        }
        if gw != base && gw != gh {
            out.push(self.cached_interp_1d(dev, base, gw)?);
        }
        let num_reg = self.register_tokens.as_ref().map_or(0, |r| r.dims()[1]);
        let mut seen = Vec::new();
        for blk in self.blocks.items() {
            let ws = blk.window_size;
            let key = (Arc::as_ptr(&blk.window_mask_cache), ws);
            if ws > 0 && !seen.contains(&key) {
                seen.push(key);
                if WindowPlan::resolve(gh, gw, ws).is_padded() {
                    out.push(cached_window_mask(&blk.window_mask_cache, dev, gh, gw, ws, num_reg)?);
                }
            }
        }
        Ok(out)
    }

    /// Return `pos_embed` in `F32` bilinearly interpolated to `[1, gh * gw, dim]` (differentiable).
    pub fn interpolated_pos_embed(&self, gh: usize, gw: usize, dev: Device) -> Result<Tensor> {
        let (base, dim) = (self.spec.base_grid, self.spec.dim);
        let pe = to_f32(self.pos_embed.clone())?;
        if gh == base && gw == base {
            return Ok(pe);
        }
        let mh = (gh != base).then(|| self.cached_interp_1d(dev, base, gh)).transpose()?;
        let mw = (gw != base).then(|| self.cached_interp_1d(dev, base, gw)).transpose()?;
        Ok(folo_core::with_autocast(false, || -> folo_core::Result<Tensor> {
            let cur = if let Some(mh) = &mh {
                mh.matmul(&pe.reshape([base, base * dim])?)?
            } else {
                pe.reshape([base, base * dim])?
            };
            let cur = if let Some(mw) = &mw {
                let h_t =
                    cur.reshape([gh, base, dim])?.transpose(0, 1)?.contiguous()?.reshape([base, gh * dim])?;
                mw.matmul(&h_t)?.reshape([gw, gh, dim])?.transpose(0, 1)?.contiguous()?
            } else {
                cur
            };
            cur.reshape([1, gh * gw, dim])
        })?)
    }

    /// Forward pass returning `(P2, P3, P4, P5, g_scene)` matching [`super::BackboneV2`] outputs.
    pub fn forward_pyramid(&self, x: &Tensor) -> Result<(Tensor, Tensor, Tensor, Tensor, Tensor)> {
        let (b, c_in, h, w) = x
            .dims4()
            .map_err(|_| Error::Invalid(format!("VitStaBackbone: expected NCHW, got {:?}", x.dims())))?;
        let expect_in = self.patch_embed.config().in_channels;
        if c_in != expect_in {
            return Err(Error::Invalid(format!(
                "VitStaBackbone: expected {expect_in} input channels, got {c_in}"
            )));
        }
        if h == 0 || w == 0 || !h.is_multiple_of(32) || !w.is_multiple_of(32) {
            return Err(Error::Invalid(format!(
                "VitStaBackbone: spatial dims ({h}, {w}) must be positive multiples of 32"
            )));
        }
        let (dev, out_dtype, dim, ps) = (x.device(), x.dtype(), self.spec.dim, self.spec.patch_size);
        let (gh, gw) = (h / ps, w / ps);
        let attn_dt = active_attn_dtype(dev, out_dtype);
        let num_reg = self.register_tokens.as_ref().map_or(0, |r| r.dims()[1]);

        // 1. Patch embedding + bilinearly interpolated learned 2-D pos_embed (+ optional register tokens) in F32.
        let patches = self.patch_embed.forward(&align_input_dtype(x, self.patch_embed.weight.dtype())?)?;
        let tokens = to_f32(patches.reshape([b, dim, gh * gw])?.transpose(1, 2)?.contiguous()?)?;
        let pos = self.interpolated_pos_embed(gh, gw, dev)?;
        let mut tokens = folo_core::with_autocast(false, || tokens.add(&pos))?;
        if let Some(reg) = &self.register_tokens {
            let reg_b = to_f32(reg.clone())?.repeat(&[b, 1, 1])?;
            tokens = folo_core::with_autocast(false, || Tensor::cat(&[&reg_b, &tokens], 1))?;
        }

        // 2. Run Transformer blocks, capturing taps [tap0 -> P3, tap1 -> P4, norm(tap2) -> P5].
        let [t_p3, t_p4, _] = self.spec.tap_layers;
        let ckpt = self.grad_checkpoint && folo_core::is_grad_enabled();
        let (mut tap3, mut tap4) = (None, None);
        for (idx, blk) in self.blocks.items().iter().enumerate() {
            tokens = if ckpt {
                blk.forward_tokens_checkpointed(&tokens, gh, gw, num_reg, attn_dt)?
            } else {
                blk.forward_tokens(&tokens, gh, gw, num_reg, attn_dt)?
            };
            if idx == t_p3 {
                tap3 = Some(tokens.clone());
            }
            if idx == t_p4 {
                tap4 = Some(tokens.clone());
            }
        }
        let tap5 = layer_norm_f32(&self.norm, &tokens)?;

        let to_nchw = |tok: Tensor, dt: DType| -> Result<Tensor> {
            let sp = if num_reg > 0 { tok.narrow(1, num_reg, gh * gw)? } else { tok };
            Ok(to_dtype_if_needed(sp, dt)?.transpose(1, 2)?.contiguous()?.reshape([b, dim, gh, gw])?)
        };

        // 3. Spatial Tuning Adapter (STA) detail stream on the input image.
        let sta_in = align_input_dtype(x, self.sta_stem.conv.weight.dtype())?;
        let s2 = self.sta_stem.forward(&sta_in)?;
        let s4 = self.sta_s4.forward(&s2)?;
        drop(s2);
        let s8 = self.sta_s8.forward(&s4)?;
        let s16 = self.sta_s16.forward(&s8)?;

        let p2 = self.sta_p2_proj.forward(&s4)?;
        drop(s4);

        let vit_p3 = to_nchw(tap3.expect("tap_p3 captured"), s8.dtype())?.upsample_nearest2d(2)?;
        let p3 = self.sta_p3_proj.forward_cat(&[&vit_p3, &s8])?;
        drop((vit_p3, s8));

        let vit_p4 = to_nchw(tap4.expect("tap_p4 captured"), s16.dtype())?;
        let p4 = self.sta_p4_proj.forward_cat(&[&vit_p4, &s16])?;
        drop((vit_p4, s16));

        let active_ac = folo_core::autocast_dtype().is_some() && folo_core::backend::computes_f16(dev);
        let p5_in_dt = if active_ac { p4.dtype() } else { self.sta_p5_down.conv.weight.dtype() };
        let vit_p5 = to_nchw(tap5, p5_in_dt)?;
        let p5_down = self.sta_p5_down.forward(&vit_p5)?;
        drop(vit_p5);
        let p5 = self.sta_p5_proj.forward(&p5_down)?;
        drop(p5_down);

        // Global scene vector `g_scene: [B, c_p5 / 2]` in F32 for NeckV2 FullPadGate.
        let c_p5 = self.out_channels[3];
        let g_scene = folo_core::with_autocast(false, || -> folo_core::Result<Tensor> {
            let gap = to_f32(p5.clone())?.reshape([b, c_p5, (h / 32) * (w / 32)])?.mean(2, false)?;
            gap.reshape([b, c_p5 / 2, 2])?.mean(2, false)
        })?;
        Ok((p2, p3, p4, p5, g_scene))
    }
}

impl Module for VitStaBackbone {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        f("pos_embed", &self.pos_embed, TensorKind::Parameter);
        if let Some(reg) = &self.register_tokens {
            f("register_tokens", reg, TensorKind::Parameter);
        }
    }

    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("patch_embed", &self.patch_embed);
        self.blocks.visit_children(f);
        f("norm", &self.norm);
        f("sta_stem", &self.sta_stem);
        f("sta_s4", &self.sta_s4);
        f("sta_s8", &self.sta_s8);
        f("sta_s16", &self.sta_s16);
        f("sta_p2_proj", &self.sta_p2_proj);
        f("sta_p3_proj", &self.sta_p3_proj);
        f("sta_p4_proj", &self.sta_p4_proj);
        f("sta_p5_down", &self.sta_p5_down);
        f("sta_p5_proj", &self.sta_p5_proj);
    }
}

impl_fuse!(
    VitStaBackbone => blocks, sta_stem, sta_s4, sta_s8, sta_s16,
        sta_p2_proj, sta_p3_proj, sta_p4_proj, sta_p5_down, sta_p5_proj
);

/// Backbone of [`super::FoloV2Model`]: either the default CNN [`super::BackboneV2`] or the opt-in
/// [`VitStaBackbone`] (`vit_backbone = Some(...)`).
pub enum V2Backbone {
    /// Default FOLO v2 CNN backbone (`StemV2`, `FoloBlock` stages 2–5, `SPPF`, `HyperContext`).
    Cnn(Box<super::BackboneV2>),
    /// Windowed+Global ViT + Spatial Tuning Adapter (STA) hybrid backbone.
    Vit(Box<VitStaBackbone>),
}

impl V2Backbone {
    /// Borrow the CNN backbone if this model uses `BackboneV2`.
    pub fn as_cnn(&self) -> Option<&super::BackboneV2> {
        match self {
            Self::Cnn(b) => Some(b),
            Self::Vit(_) => None,
        }
    }

    /// Mutably borrow the CNN backbone if this model uses `BackboneV2`.
    pub fn as_cnn_mut(&mut self) -> Option<&mut super::BackboneV2> {
        match self {
            Self::Cnn(b) => Some(b),
            Self::Vit(_) => None,
        }
    }

    /// Borrow the CNN backbone (panics on a ViT-STA model).
    pub fn cnn(&self) -> &super::BackboneV2 {
        self.as_cnn().expect("expected CNN BackboneV2 (model uses vit_backbone)")
    }

    /// Mutably borrow the CNN backbone (panics on a ViT-STA model).
    pub fn cnn_mut(&mut self) -> &mut super::BackboneV2 {
        self.as_cnn_mut().expect("expected CNN BackboneV2 (model uses vit_backbone)")
    }

    /// Borrow the ViT + STA backbone if this model uses `vit_backbone`.
    pub fn as_vit(&self) -> Option<&VitStaBackbone> {
        match self {
            Self::Cnn(_) => None,
            Self::Vit(v) => Some(v),
        }
    }

    /// Mutably borrow the ViT + STA backbone if this model uses `vit_backbone`.
    pub fn as_vit_mut(&mut self) -> Option<&mut VitStaBackbone> {
        match self {
            Self::Cnn(_) => None,
            Self::Vit(v) => Some(v),
        }
    }

    /// Representative first backbone weight tensor (used to query the model's active device and dtype).
    pub fn first_weight(&self) -> &Tensor {
        match self {
            Self::Cnn(b) => &b.stem.conv.conv.weight,
            Self::Vit(v) => &v.patch_embed.weight,
        }
    }
}

impl Module for V2Backbone {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        match self {
            Self::Cnn(b) => b.visit_tensors(f),
            Self::Vit(v) => v.visit_tensors(f),
        }
    }

    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        match self {
            Self::Cnn(b) => b.visit_children(f),
            Self::Vit(v) => v.visit_children(f),
        }
    }
}

impl Fuse for V2Backbone {
    fn fuse_(&mut self) -> Result<()> {
        match self {
            Self::Cnn(b) => b.fuse_(),
            Self::Vit(v) => v.fuse_(),
        }
    }
}

#[cfg(test)]
mod tests;
