//! Pure-Rust/WGSL Windowed+Global Vision Transformer + Spatial Tuning Adapter (`VitStaBackbone`)
//! for FOLO v2 (`folo2-*` with `vit_backbone = Some("dinov2_s" | "dinov2_s_reg4" | "dinov2_b" |
//! "dinov2_b_reg4" | "dinov2_l_reg4" | "vit_t")`).
//!
//! Pairs a DINOv2-compatible 12- or 24-layer Pre-LN Vision Transformer (`patch_embed` `16×16`,
//! learned 2-D bilinearly interpolated `pos_embed`, optional register tokens, ViTDet/RF-DETR
//! windowed+global FlashAttention schedule with `{2, 5, 8, 11}` or `{5, 11, 17, 23}` global
//! layers, GELU `4×` MLP, and `F32` LayerScale residuals) with a lightweight 3-stage Spatial Tuning
//! Adapter (STA) detail conv stream that fuses high-resolution spatial detail with ViT taps
//! (`{5, 8, 11}` or `{11, 17, 23}`) into the exact `[P2, P3, P4, P5, g_scene]` pyramid expected by
//! [`super::NeckV2`].

use std::sync::{Arc, RwLock};

use folo_core::{DType, Device, Tensor};
use folo_nn::{
    Activation, Conv2d, Conv2dConfig, ConvBnAct, Error, Forward, LayerNorm, Module, ModuleList, Result,
    TensorKind,
};

mod block;
mod spec;
mod window;

pub use block::VitBlock;
pub use spec::VitBackboneSpec;
use window::{WindowPlan, cached_window_mask, new_window_mask_cache, promote_lru};
pub use window::{build_window_attn_mask, resolve_window_grid};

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
