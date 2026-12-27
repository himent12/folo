//! YOLO12-style P4 Area Self-Attention (`A2`) with `DWConv7×7` positional encoding and zero-init LayerScale.
//!
//! Splits an `NCHW` feature map `[B, C, H, W]` into `areas` contiguous row-major spatial strips (default `4`,
//! giving `4 × 400` tokens on `40×40` P4 at 640 px — `O(N · N / 4)` attention cost, comparable to P5), runs
//! multi-head scaled dot-product attention via fused online-softmax `flash_attn` (in `F16` Tensor Cores under
//! AMP or `F16` inference with `F32` online softmax/LSE, `F32` otherwise), injects local spatial position via
//! `DWConv7×7(V)` (zero extra attention FLOPs), projects back to `C`, and wraps both attention and the `2×`
//! SiLU MLP FFN with zero-initialized 1-D per-channel LayerScale (`gamma1`, `gamma2`) in `F32` so step 0 is
//! exact identity for smooth checkpoint transfer and AMP stability.

use folo_core::{DType, Tensor};
use folo_nn::{Activation, ConvBnAct, Error, Forward, Module, Result, TensorKind};

use super::{active_attn_dtype, cast_if_no_autocast, to_dtype_if_needed, to_f32};
use crate::model::blocks::{Init, impl_fuse};
use crate::model::init::LayerInit;

/// Default number of spatial strips for P4 Area Self-Attention (`40×40 → 4 × 400` tokens at 640 px).
pub const DEFAULT_AREA_ATTN_AREAS: usize = 4;

fn add_layerscale_residual(x: &Tensor, delta: &Tensor, gamma: &Tensor, out_dtype: DType) -> Result<Tensor> {
    let c = x.dims4()?.1;
    let out = folo_core::with_autocast(false, || -> folo_core::Result<Tensor> {
        let xf = to_f32(x.clone())?;
        let df = to_f32(delta.clone())?;
        let gf = to_f32(gamma.clone())?.reshape([1, c, 1, 1])?;
        xf.add(&df.mul(&gf)?)
    })?;
    Ok(if out.dtype() == out_dtype { out } else { out.to_dtype(out_dtype)? })
}

/// Choose a valid head count dividing `channels` targeting `head_dim = 32` (preferring `head_dim % 16 == 0`).
pub fn default_area_heads(channels: usize) -> usize {
    super::default_heads(channels, 32, 1)
}

/// Largest area divisor `<= max_areas` dividing `h * w` cleanly.
///
/// For every multiple-of-32 detector input, P4 has even `(H, W)` so `H * W` is always divisible by `4`,
/// yielding `4` contiguous horizontal strips matching ONNX export with zero dynamic branching.
pub fn effective_areas(h: usize, w: usize, max_areas: usize) -> usize {
    let n = h.saturating_mul(w);
    if n == 0 || max_areas <= 1 {
        return 1;
    }
    let cap = max_areas.min(n);
    (1..=cap).rev().find(|&a| n.is_multiple_of(a)).unwrap_or(1)
}

/// Area Self-Attention block (`A2`) with `DWConv7×7` value PE and zero-init LayerScale residuals.
///
/// Tensor / child names: `qkv`, `pe`, `proj`, `gamma1`, `ffn1`, `ffn2`, `gamma2`.
pub struct AreaAttentionBlock {
    /// `Conv(c → 3·c, 1×1, act=Identity)` producing `[Q, K, V]`.
    pub qkv: ConvBnAct,
    /// `DWConv7×7(c → c, g=c, act=Identity)` residual positional encoding on spatial `V`.
    pub pe: ConvBnAct,
    /// `Conv(c → c, 1×1, act=Identity)` attention output projection.
    pub proj: ConvBnAct,
    /// Zero-initialized 1-D LayerScale `[c]` on the attention residual (`StandardGroups::bn`, no WD/Muon).
    pub gamma1: Tensor,
    /// `Conv(c → 2·c, 1×1, SiLU)` FFN expansion.
    pub ffn1: ConvBnAct,
    /// `Conv(2·c → c, 1×1, Identity)` FFN contraction.
    pub ffn2: ConvBnAct,
    /// Zero-initialized 1-D LayerScale `[c]` on the FFN residual (`StandardGroups::bn`, no WD/Muon).
    pub gamma2: Tensor,
    /// Channel width `C`.
    pub channels: usize,
    /// Number of attention heads (`channels % heads == 0`).
    pub heads: usize,
    /// Target number of spatial strips (`>= 1`).
    pub areas: usize,
}

impl AreaAttentionBlock {
    /// Build `AreaAttentionBlock(channels, heads, areas)` with zero-initialized `gamma1`/`gamma2`.
    pub fn new(channels: usize, heads: usize, areas: usize, init_ctx: &mut Init) -> Result<Self> {
        Self::build(channels, heads, areas, &mut init_ctx.layers())
    }

    pub(super) fn build(
        channels: usize,
        heads: usize,
        areas: usize,
        init_ctx: &mut LayerInit,
    ) -> Result<Self> {
        if channels == 0 || heads == 0 || !channels.is_multiple_of(heads) {
            return Err(Error::Invalid(format!(
                "AreaAttentionBlock: channels ({channels}) must be positive and divisible by heads ({heads})"
            )));
        }
        if areas == 0 {
            return Err(Error::Invalid("AreaAttentionBlock: areas must be >= 1".into()));
        }
        Ok(Self {
            qkv: init_ctx.conv_with(channels, 3 * channels, 1, 1, 1, Activation::Identity),
            pe: init_ctx.conv_with(channels, channels, 7, 1, channels, Activation::Identity),
            proj: init_ctx.conv_with(channels, channels, 1, 1, 1, Activation::Identity),
            gamma1: Tensor::zeros([channels]).requires_grad_(),
            ffn1: init_ctx.conv_with(channels, 2 * channels, 1, 1, 1, Activation::Silu),
            ffn2: init_ctx.conv_with(2 * channels, channels, 1, 1, 1, Activation::Identity),
            gamma2: Tensor::zeros([channels]).requires_grad_(),
            channels,
            heads,
            areas,
        })
    }

    /// Per-head dimension (`channels / heads`).
    pub fn head_dim(&self) -> usize {
        self.channels / self.heads
    }
}

impl Module for AreaAttentionBlock {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        f("gamma1", &self.gamma1, TensorKind::Parameter);
        f("gamma2", &self.gamma2, TensorKind::Parameter);
    }

    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("qkv", &self.qkv);
        f("pe", &self.pe);
        f("proj", &self.proj);
        f("ffn1", &self.ffn1);
        f("ffn2", &self.ffn2);
    }
}

impl_fuse!(AreaAttentionBlock => qkv, pe, proj, ffn1, ffn2);

impl Forward for AreaAttentionBlock {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, c, h, w) = super::validate_nchw_channels("AreaAttentionBlock", x, self.channels)?;
        let out_dtype = x.dtype();
        let attn_dt = active_attn_dtype(x.device(), out_dtype);
        let a = effective_areas(h, w, self.areas);
        let l = (h * w) / a;
        let hd = self.head_dim();
        let scale = (hd as f64).powf(-0.5) as f32;

        let qkv = self.qkv.forward(x)?;
        let v_sp = qkv.narrow(1, 2 * c, c)?;

        // Run scaled dot-product attention in `attn_dt` (`F16` under AMP / F16 inference for
        // Tensor-Core `coop_f16` FlashAttention with online `F32` softmax, `F32` otherwise) using a
        // single rank-5 permute + contiguous copy per Q/K/V and a single output permute.
        let attn = folo_core::with_autocast(false, || -> folo_core::Result<Tensor> {
            let prep = |sp: Tensor| -> folo_core::Result<Tensor> {
                to_dtype_if_needed(sp, attn_dt)?
                    .reshape([b, self.heads, hd, a, l])?
                    .permute([0, 3, 1, 4, 2])?
                    .contiguous()?
                    .reshape([b * a, self.heads, l, hd])
            };
            let q = prep(qkv.narrow(1, 0, c)?)?;
            let k = prep(qkv.narrow(1, c, c)?)?;
            let v = prep(v_sp.clone())?;
            let o = Tensor::flash_attn_with(&q, &k, &v, scale, false, 0, true)?;
            o.reshape([b, a, l, c])?.permute([0, 3, 1, 2])?.contiguous()?.reshape([b, c, h, w])
        })?;

        let pe = to_dtype_if_needed(
            self.pe.forward(&cast_if_no_autocast(&v_sp, self.pe.conv.weight.dtype())?)?,
            attn_dt,
        )?;
        let combined = folo_core::with_autocast(false, || attn.add(&pe))?;
        let proj = self.proj.forward(&cast_if_no_autocast(&combined, self.proj.conv.weight.dtype())?)?;
        let mid = add_layerscale_residual(x, &proj, &self.gamma1, out_dtype)?;

        let ffn_out = self.ffn2.forward(&self.ffn1.forward(&mid)?)?;
        add_layerscale_residual(&mid, &ffn_out, &self.gamma2, out_dtype)
    }
}

#[cfg(test)]
mod tests {
    use crate::model::blocks::Fuse;
    use folo_core::no_grad;
    use folo_core::rng::Rng;
    use folo_nn::{Forward, Module, init};

    use super::*;
    use crate::test_util::{assert_tensors_close, check_layerscale_block_identity_and_grad, f32v};

    #[test]
    fn area_attn_identity_shapes_fuse_and_grad_check() {
        assert_eq!((default_area_heads(128), default_area_heads(256), default_area_heads(512)), (4, 8, 16));
        assert_eq!(
            (
                effective_areas(40, 40, 4),
                effective_areas(6, 6, 4),
                effective_areas(5, 5, 4),
                effective_areas(3, 5, 4)
            ),
            (4, 4, 1, 3)
        );

        let mut rng = Rng::seed(11);
        let mut blk = AreaAttentionBlock::new(8, 2, 4, &mut Init::new(&mut rng)).unwrap();
        blk.eval();
        check_layerscale_block_identity_and_grad(
            &blk,
            &blk.gamma1,
            &blk.gamma2,
            &[(4, 4), (4, 6), (5, 5), (3, 5)],
            (4, 4),
            13,
            &mut rng,
        );

        let x = init::uniform([1, 8, 4, 4], 0.4, &mut rng);
        let y_unfused = {
            let _g = no_grad();
            blk.forward(&x).unwrap()
        };
        blk.fuse_().unwrap();
        let y_fused = {
            let _g = no_grad();
            blk.forward(&x).unwrap()
        };
        assert_tensors_close(&y_fused, &y_unfused, 1e-4, "AreaAttentionBlock fuse");
        let y_amp = folo_core::with_autocast(true, || blk.forward(&x)).unwrap();
        assert!(f32v(&y_amp).iter().all(|v| v.is_finite()));
    }
}
