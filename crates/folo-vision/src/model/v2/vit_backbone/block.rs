//! Pre-LN Vision Transformer block ([`VitBlock`]) for [`super::VitStaBackbone`].

use std::sync::Arc;

use folo_core::{DType, Tensor};
use folo_nn::{Error, Forward, LayerNorm, Linear, Module, Result, TensorKind};

use super::super::{linear_no_bias_gpu, to_dtype_if_needed, to_f32};
use super::window::{WindowMaskCache, WindowPlan, cached_window_mask, new_window_mask_cache};
use super::{VIT_LAYERSCALE_INIT, VIT_NORM_EPS, align_input_dtype, layer_norm_f32};
use crate::model::blocks::{Fuse, Init};
use crate::model::init::LayerInit;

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
    pub(super) window_mask_cache: WindowMaskCache,
}

/// `qkv` with the bias that no fused attention has taken yet, in `qkv`'s dtype. Like the fused split, it adds in `F32`
/// and rounds once, so the bias gradient is an `F32` sum, and a device without `shader-f16` can add at all.
fn add_qkv_bias(qkv: &Tensor, bias: Option<&Tensor>) -> folo_core::Result<Tensor> {
    let Some(bias) = bias else { return Ok(qkv.clone()) };
    folo_core::with_autocast(false, || {
        let sum = to_f32(qkv.clone())?.add(&to_f32(bias.clone())?)?;
        to_dtype_if_needed(sum, qkv.dtype())
    })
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

    pub(super) fn forward_tokens_checkpointed(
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

    pub(super) fn run_flash_attn(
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
        qkv_bias: Option<&Tensor>,
        (b, num_win, seq): (usize, usize, usize),
        scale: f32,
        mask: &Tensor,
        fuse_attn: bool,
    ) -> folo_core::Result<Tensor> {
        let (c, h, hd, batch, attn_dt) = (self.dim, self.heads, self.head_dim(), b * num_win, qkv.dtype());
        let key_mask = mask.reshape([num_win, seq])?;
        if fuse_attn
            && let Some(out) =
                folo_gpu::try_vit_qkv_bias_flash_attn_key_mask(qkv, qkv_bias, h, &key_mask, scale)?
        {
            return Ok(out);
        }
        let qkv = &add_qkv_bias(qkv, qkv_bias)?;
        let view = |off| qkv.narrow(2, off, c)?.reshape([batch, seq, h, hd])?.transpose(1, 2);
        let (q, k, v) = (view(0)?, view(c)?, view(2 * c)?);
        if fuse_attn
            && let Some(out) =
                folo_gpu::try_flash_attn_key_mask(&q, &k, &v, &key_mask, scale, false, 0, true)?
        {
            return out.reshape([batch, seq, c]);
        }
        let probs = q
            .matmul_scaled_as(&k.transpose(2, 3)?, scale, DType::F32)?
            .reshape([b, num_win, h * seq, seq])?
            .add(mask)?
            .reshape([batch, h, seq, seq])?
            .softmax(3)?;
        let mm_dt = if folo_core::backend::computes_f16(qkv.device()) { attn_dt } else { DType::F32 };
        let (probs_mm, v_mm) = (to_dtype_if_needed(probs, mm_dt)?, to_dtype_if_needed(v, mm_dt)?);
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

        let wp = WindowPlan::resolve(gh, gw, self.window_size);
        let slots = folo_gpu::effective_storage_slots(x.device()).unwrap_or(0);
        let (fuse_attn, fuse_nr, fuse_add, fuse_act) = (
            !in_checkpoint || slots >= 8,
            !in_checkpoint || slots >= 9,
            !in_checkpoint || slots >= 7,
            !in_checkpoint || slots >= 5,
        );
        let padded = wp.is_padded() && !wp.is_global();
        // In training, the fused attention also adds the `qkv` bias and sums its gradient. Both passes of a checkpoint
        // must do so: `Linear` rounds an `F32` bias to `F16` before it adds, the fused split only afterwards.
        let (qkv, qkv_bias) = {
            let n1 = align_input_dtype(&layer_norm_f32(&self.norm1, x)?, self.qkv.weight.dtype())?;
            if fuse_attn && x.device().is_gpu() && (in_checkpoint || folo_core::is_grad_enabled()) {
                linear_no_bias_gpu(&self.qkv, &n1)?
            } else {
                (self.qkv.forward(&n1)?, None)
            }
        };
        // A cast between the projection and the bias could overflow where their sum would not.
        let (qkv, qkv_bias) =
            if qkv.dtype() == attn_dt { (qkv, qkv_bias) } else { (add_qkv_bias(&qkv, qkv_bias)?, None) };
        let qkv = to_dtype_if_needed(qkv, attn_dt)?;
        let pad_mask = wp
            .is_padded()
            .then(|| {
                cached_window_mask(&self.window_mask_cache, qkv.device(), gh, gw, self.window_size, num_reg)
            })
            .transpose()?;
        let attn = folo_core::with_autocast(false, || -> folo_core::Result<Tensor> {
            let win_opt = (!wp.is_global() && !wp.is_padded()).then_some((gh, gw, wp.wh, wp.ww, num_reg));
            if fuse_attn
                && !padded
                && let Some(y) =
                    folo_gpu::try_vit_qkv_bias_flash_attn(&qkv, qkv_bias, self.heads, scale, win_opt)?
            {
                return Ok(y);
            }
            // Padded windows hand the bias on to the masked attention.
            let (qkv, qkv_bias) =
                if padded { (qkv.clone(), qkv_bias) } else { (add_qkv_bias(&qkv, qkv_bias)?, None) };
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
                    self.run_masked_attn(qkv_w, qkv_bias, (b, num_win, seq_w), scale, mask, fuse_attn)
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
        let h = if x.device().is_gpu() && fuse_act {
            let (fc1_d, fc1_b) = linear_no_bias_gpu(&self.fc1, &fc1_in)?;
            if let Some(y) = folo_gpu::try_bias_act(&fc1_d, fc1_b, folo_gpu::BiasAct::Gelu, attn_dt)? {
                y
            } else {
                let pre = match fc1_b {
                    Some(b) if fc1_d.dtype() == b.dtype() => fc1_d.add(b)?,
                    Some(b) => folo_core::with_autocast(false, || to_f32(fc1_d)?.add(&to_f32(b.clone())?))?,
                    None => fc1_d,
                };
                to_dtype_if_needed(pre, attn_dt)?.gelu()?
            }
        } else {
            to_dtype_if_needed(self.fc1.forward(&fc1_in)?, attn_dt)?.gelu()?
        };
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
