//! Pure-Rust/WGSL Windowed+Global Vision Transformer + Spatial Tuning Adapter (`VitStaBackbone`)
//! for FOLO v2 (`folo2-*` with `vit_backbone = Some("dinov2_s" | "dinov2_s_reg4" | "vit_t")`).
//!
//! Pairs a DINOv2-compatible 12-layer Pre-LN Vision Transformer (`patch_embed` `16×16`, learned
//! 2-D bilinearly interpolated `pos_embed`, optional register tokens, ViTDet/RF-DETR windowed+global
//! FlashAttention schedule with `{2, 5, 8, 11}` global layers, GELU `4×` MLP, and `F32` LayerScale
//! residuals) with a lightweight 3-stage Spatial Tuning Adapter (STA) detail conv stream that fuses
//! high-resolution spatial detail with ViT taps `{5, 8, 11}` into the exact `[P2, P3, P4, P5, g_scene]`
//! pyramid expected by [`super::NeckV2`].

use std::sync::RwLock;

use folo_core::{DType, Device, Tensor};
use folo_nn::{
    Activation, Conv2d, Conv2dConfig, ConvBnAct, Error, Forward, LayerNorm, Linear, Module, ModuleList,
    Result, TensorKind,
};

use super::{active_attn_dtype, to_dtype_if_needed, to_f32};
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

/// Choose exact non-overlapping `(wh, ww)` window dimensions dividing `(gh, gw)` with zero padding bias.
///
/// Uses `(ws, ws)` whenever `gh % ws == 0 && gw % ws == 0` (e.g. `40×40 -> 4×4` windows of `10×10` at
/// 640 px, `30×30 -> 3×3` windows of `10×10` at 480 px). For other multiples of 32 (e.g. `384×640` ->
/// `24×40`), selects the largest divisor of each axis in `ceil(ws/2)..=ws` (`8×10` windows), or falls
/// back cleanly to global attention `(gh, gw)` when no clean divisor exists.
pub fn resolve_window_grid(gh: usize, gw: usize, ws: usize) -> (usize, usize) {
    if ws == 0 || (gh <= ws && gw <= ws) {
        return (gh, gw);
    }
    let pick = |g: usize| -> Option<usize> {
        if g <= ws {
            return Some(g);
        }
        let lo = ws.div_ceil(2).max(1);
        (lo..=ws).rev().find(|&d| g.is_multiple_of(d))
    };
    match (pick(gh), pick(gw)) {
        (Some(wh), Some(ww)) => (wh, ww),
        _ => (gh, gw),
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

fn promote_lru(cache: &mut Vec<InterpCacheEntry>, key: InterpCacheKey) -> Option<Tensor> {
    let pos = cache.iter().rposition(|(k, _)| *k == key)?;
    let entry = cache.remove(pos);
    let existing = entry.1.clone();
    cache.push(entry);
    Some(existing)
}

/// DINOv2-compatible Pre-LN Transformer block with windowed or global FlashAttention, GELU MLP,
/// and `F32` LayerScale residuals (`ls1`, `ls2`).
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
        Self::build(dim, heads, mlp_ratio, window_size, &mut init_ctx.layers())
    }

    pub(super) fn build(
        dim: usize,
        heads: usize,
        mlp_ratio: usize,
        window_size: usize,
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
        })
    }

    /// Per-head dimension (`dim / heads`).
    pub fn head_dim(&self) -> usize {
        self.dim / self.heads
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

    /// Forward pass on `F32` tokens `[B, num_reg + gh * gw, dim]`, returning `F32` tokens of the same shape.
    pub fn forward_tokens(
        &self,
        x: &Tensor,
        gh: usize,
        gw: usize,
        num_reg: usize,
        attn_dt: DType,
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
        let (wh, ww) = resolve_window_grid(gh, gw, self.window_size);
        let (nw_h, nw_w) = (gh / wh, gw / ww);
        let attn = folo_core::with_autocast(false, || -> folo_core::Result<Tensor> {
            if nw_h == 1 && nw_w == 1 {
                return self.run_flash_attn(&qkv, b, total_n, scale);
            }
            let num_win = nw_h * nw_w;
            let win_tok = wh * ww;
            let c3 = 3 * c;
            let partition = |sp: &Tensor| -> folo_core::Result<Tensor> {
                sp.reshape([b * nw_h, wh, nw_w, ww * c3])?.transpose(1, 2)?.contiguous()?.reshape([
                    b * num_win,
                    win_tok,
                    c3,
                ])
            };
            let unpartition = |w_sp: &Tensor| -> folo_core::Result<Tensor> {
                w_sp.reshape([b * nw_h, nw_w, wh, ww * c])?
                    .transpose(1, 2)?
                    .contiguous()?
                    .reshape([b, sp_n, c])
            };
            if num_reg == 0 {
                let qkv_w = partition(&qkv)?;
                let out_w = self.run_flash_attn(&qkv_w, b * num_win, win_tok, scale)?;
                unpartition(&out_w)
            } else {
                let qkv_reg = qkv.narrow(1, 0, num_reg)?;
                let qkv_sp = qkv.narrow(1, num_reg, sp_n)?;
                let qkv_reg_w =
                    qkv_reg.unsqueeze(1)?.repeat(&[1, num_win, 1, 1])?.reshape([b * num_win, num_reg, c3])?;
                let qkv_sp_w = partition(&qkv_sp)?;
                let qkv_w = Tensor::cat(&[&qkv_reg_w, &qkv_sp_w], 1)?;
                let out_w = self.run_flash_attn(&qkv_w, b * num_win, num_reg + win_tok, scale)?;
                let out_reg =
                    out_w.narrow(1, 0, num_reg)?.reshape([b, num_win, num_reg, c])?.mean(1, false)?;
                let out_sp = unpartition(&out_w.narrow(1, num_reg, win_tok)?)?;
                Tensor::cat(&[&out_reg, &out_sp], 1)
            }
        })?;

        let t1 = res_scale(x, &to_f32(lin(&self.proj, &attn)?)?, &self.ls1)?;
        let h = to_dtype_if_needed(lin(&self.fc1, &layer_norm_f32(&self.norm2, &t1)?)?, attn_dt)?.gelu()?;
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
        let mut blocks = Vec::with_capacity(spec.depth);
        for idx in 0..spec.depth {
            let ws = if spec.is_global_layer(idx) { 0 } else { spec.window_size };
            blocks.push(VitBlock::build(dim, spec.heads, spec.mlp_ratio, ws, i)?);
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
            interp_cache: RwLock::new(Vec::new()),
        })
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
                promote_lru(&mut self.interp_cache.write().expect("interp_cache poisoned"), key)
                    .unwrap_or(mat)
            });
        }
        let mat = {
            let _g = folo_core::no_grad();
            Tensor::from_vec(build_bilinear_matrix_1d(src_len, dst_len), [dst_len, src_len])?
                .to_device(dev)?
        };
        let mut cache = self.interp_cache.write().expect("interp_cache poisoned");
        if let Some(existing) = promote_lru(&mut cache, key) {
            return Ok(existing);
        }
        if cache.len() >= INTERP_CACHE_CAPACITY {
            cache.remove(0);
        }
        cache.push((key, mat.clone()));
        Ok(mat)
    }

    /// Pre-populate and collect cached bilinear interpolation tensors for GPU [`folo_gpu::ForwardPlans`].
    pub(crate) fn extra_plan_tensors(&self, dev: Device, h: usize, w: usize) -> Result<Vec<Tensor>> {
        let (gh, gw, base) = (h / self.spec.patch_size, w / self.spec.patch_size, self.spec.base_grid);
        let mut out = Vec::new();
        if gh != base {
            out.push(self.cached_interp_1d(dev, base, gh)?);
        }
        if gw != base && gw != gh {
            out.push(self.cached_interp_1d(dev, base, gw)?);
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
        let (mut tap3, mut tap4) = (None, None);
        for (idx, blk) in self.blocks.items().iter().enumerate() {
            tokens = blk.forward_tokens(&tokens, gh, gw, num_reg, attn_dt)?;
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
mod tests {
    use folo_core::rng::Rng;
    use folo_core::testing::{GradCheck, grad_check_with};
    use folo_core::{DType, Tensor, no_grad};
    use folo_nn::Module;

    use super::*;
    use crate::test_util::{f32v, max_abs_diff};

    fn tiny_spec(num_register_tokens: usize) -> VitBackboneSpec {
        VitBackboneSpec {
            name: "custom",
            dim: 16,
            depth: 2,
            heads: 2,
            mlp_ratio: 2,
            patch_size: 16,
            window_size: 2,
            global_layers: [1, 0, 0, 0],
            num_global_layers: 1,
            num_register_tokens,
            base_grid: 2,
            tap_layers: [0, 0, 1],
            sta_channels: [4, 8, 8],
        }
    }

    #[test]
    fn resolve_window_grid_and_bilinear_matrix_properties() {
        assert_eq!(resolve_window_grid(40, 40, 10), (10, 10));
        assert_eq!(resolve_window_grid(30, 30, 10), (10, 10));
        assert_eq!(resolve_window_grid(24, 40, 10), (8, 10));
        assert_eq!(resolve_window_grid(32, 32, 10), (8, 8));
        assert_eq!(resolve_window_grid(26, 40, 10), (26, 40));
        assert_eq!(resolve_window_grid(8, 10, 10), (8, 10));
        assert_eq!(resolve_window_grid(4, 4, 2), (2, 2));
        assert_eq!(resolve_window_grid(40, 40, 0), (40, 40));

        // 1-D bilinear matrix rows always sum to 1 and preserve constant/identity vectors.
        for (src, dst) in [(4, 4), (4, 6), (6, 4), (1, 5), (40, 30), (40, 24)] {
            let m = build_bilinear_matrix_1d(src, dst);
            assert_eq!(m.len(), src * dst);
            for y in 0..dst {
                let s: f32 = m[y * src..(y + 1) * src].iter().sum();
                assert!((s - 1.0).abs() < 1e-6, "src={src} dst={dst} row={y} sum={s}");
            }
            if src == dst {
                for y in 0..dst {
                    for x in 0..src {
                        let want = if x == y { 1.0 } else { 0.0 };
                        assert!((m[y * src + x] - want).abs() < 1e-6);
                    }
                }
            }
        }
    }

    #[test]
    fn tiny_vit_sta_multiscale_fuse_and_finite_diff_grad_check() {
        for num_reg in [0usize, 4] {
            let mut rng = Rng::seed(101 + num_reg as u64);
            let mut bb =
                VitStaBackbone::new(tiny_spec(num_reg), 3, [8, 16, 16, 16], &mut Init::new(&mut rng))
                    .unwrap();
            bb.eval();

            // Multi-scale & rectangular inputs: 32×32 (exact base_grid), 64×64 (2×2 windows + pos interp),
            // and 64×96 (rectangular windows + asymmetric pos interp).
            for (h, w) in [(32usize, 32usize), (64, 64), (64, 96)] {
                let x = Tensor::randn([1, 3, h, w], 0.0, 0.5, &mut rng);
                let _g = no_grad();
                let (p2, p3, p4, p5, gs) = bb.forward_pyramid(&x).unwrap();
                assert_eq!(p2.dims(), [1, 8, h / 4, w / 4]);
                assert_eq!(p3.dims(), [1, 16, h / 8, w / 8]);
                assert_eq!(p4.dims(), [1, 16, h / 16, w / 16]);
                assert_eq!(p5.dims(), [1, 16, h / 32, w / 32]);
                assert_eq!(gs.dims(), [1, 8]);
                assert!(f32v(&p3).iter().chain(f32v(&p5).iter()).all(|v| v.is_finite()));
            }

            // Finite-difference gradient check through windowed + global ViT + pos_embed interp + STA.
            let x = Tensor::randn([1, 3, 64, 64], 0.0, 0.4, &mut rng);
            let (wp2, wp3, wp4, wp5, wgs) = (
                Tensor::randn([1, 8, 16, 16], 0.0, 0.5, &mut rng),
                Tensor::randn([1, 16, 8, 8], 0.0, 0.5, &mut rng),
                Tensor::randn([1, 16, 4, 4], 0.0, 0.5, &mut rng),
                Tensor::randn([1, 16, 2, 2], 0.0, 0.5, &mut rng),
                Tensor::randn([1, 8], 0.0, 0.5, &mut rng),
            );
            let loss_fn = |inp: &Tensor| -> folo_core::Result<Tensor> {
                let (p2, p3, p4, p5, gs) =
                    bb.forward_pyramid(inp).map_err(|e| folo_core::Error::Autograd(e.to_string()))?;
                p2.mul(&wp2)?
                    .mean_all()?
                    .add(&p3.mul(&wp3)?.mean_all()?)?
                    .add(&p4.mul(&wp4)?.mean_all()?)?
                    .add(&p5.mul(&wp5)?.mean_all()?)?
                    .add(&gs.mul(&wgs)?.mean_all()?)
            };
            grad_check_with(
                |xs| loss_fn(&xs[0]),
                std::slice::from_ref(&x),
                &GradCheck { eps: 5e-3, atol: 3e-3, rtol: 2e-2, max_checks: 24, seed: 13 + num_reg as u64 },
            )
            .unwrap();

            // Every ViT & STA parameter receives a finite non-zero gradient (including pos_embed,
            // register_tokens, ls1, ls2, final norm, and all STA stages/projections).
            let grads = loss_fn(&x.clone().requires_grad_()).unwrap().backward().unwrap();
            for (name, p) in bb.named_parameters() {
                let g = grads.get(&p).unwrap_or_else(|| panic!("missing grad for `{name}` (reg={num_reg})"));
                let gv = f32v(g);
                assert!(gv.iter().all(|v| v.is_finite()), "non-finite grad for `{name}`");
                assert!(gv.iter().any(|v| v.abs() > 0.0), "zero grad for `{name}` (reg={num_reg})");
            }

            // Fuse parity check.
            let before = {
                let _g = no_grad();
                let (p2, p3, p4, p5, gs) = bb.forward_pyramid(&x).unwrap();
                (f32v(&p2), f32v(&p3), f32v(&p4), f32v(&p5), f32v(&gs))
            };
            bb.fuse_().unwrap();
            let after = {
                let _g = no_grad();
                let (p2, p3, p4, p5, gs) = bb.forward_pyramid(&x).unwrap();
                (f32v(&p2), f32v(&p3), f32v(&p4), f32v(&p5), f32v(&gs))
            };
            for (tag, a, b) in [
                ("p2", &before.0, &after.0),
                ("p3", &before.1, &after.1),
                ("p4", &before.2, &after.2),
                ("p5", &before.3, &after.3),
                ("gs", &before.4, &after.4),
            ] {
                let d = max_abs_diff(a, b);
                assert!(d < 1e-4, "fuse parity {tag} (reg={num_reg}): diff={d}");
            }

            // Validate patch_size == 16, zero grid rejection in forward_tokens, and unique extra_plan_tensors.
            assert!(VitBackboneSpec { patch_size: 8, ..tiny_spec(num_reg) }.validate().is_err());
            assert!(VitBackboneSpec { patch_size: 32, ..tiny_spec(num_reg) }.validate().is_err());
            assert!(
                bb.blocks.items()[0]
                    .forward_tokens(&Tensor::zeros([1, num_reg, 16]), 0, 4, num_reg, DType::F32)
                    .is_err()
            );
            assert!(bb.extra_plan_tensors(Device::Cpu, 32, 32).unwrap().is_empty());
            assert_eq!(bb.extra_plan_tensors(Device::Cpu, 64, 64).unwrap().len(), 1);
            assert_eq!(bb.extra_plan_tensors(Device::Cpu, 64, 96).unwrap().len(), 2);

            // CPU F16 input fallback under autocast=false and autocast=true.
            let x_f16 = x.to_dtype(DType::F16).unwrap();
            for ac in [false, true] {
                let _g = no_grad();
                let (p2, p3, p4, p5, gs) =
                    folo_core::with_autocast(ac, || bb.forward_pyramid(&x_f16)).unwrap();
                assert!(
                    [&p2, &p3, &p4, &p5, &gs].iter().all(|t| f32v(t).iter().all(|v| v.is_finite())),
                    "CPU F16 fallback non-finite (reg={num_reg}, ac={ac})"
                );
            }
        }
    }
}
