//! YOLO12-style P4 Area Self-Attention (`A2`) with `DWConv7×7` positional encoding and zero-init LayerScale.
//!
//! Splits an `NCHW` feature map `[B, C, H, W]` into `areas` contiguous row-major spatial strips (default `4`,
//! giving `4 × 400` tokens on `40×40` P4 at 640 px — `O(N · N / 4)` attention cost, comparable to P5), runs
//! multi-head scaled dot-product attention via fused online-softmax `flash_attn` (in `F16` Tensor Cores under
//! AMP or `F16` inference with `F32` online softmax/LSE, `F32` otherwise), injects local spatial position via
//! `DWConv7×7(V)` (zero extra attention FLOPs), projects back to `C`, and wraps both attention and the `2×`
//! SiLU MLP FFN with zero-initialized 1-D per-channel LayerScale (`gamma1`, `gamma2`) in `F32` so step 0 is
//! exact identity for smooth checkpoint transfer and AMP stability.

use folo_core::{DType, Device, Tensor};
use folo_nn::{Activation, ConvBnAct, Error, Forward, Module, Result, TensorKind};

use crate::model::blocks::{Init, impl_fuse};

/// Default number of spatial strips for P4 Area Self-Attention (`40×40 → 4 × 400` tokens at 640 px).
pub const DEFAULT_AREA_ATTN_AREAS: usize = 4;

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
    let desired = (channels / 32).max(1).min(channels.max(1));
    if let Some(h) =
        (1..=desired).rev().find(|&h| channels.is_multiple_of(h) && (channels / h).is_multiple_of(16))
    {
        return h;
    }
    (1..=desired).rev().find(|&h| channels.is_multiple_of(h)).unwrap_or(1)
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
        let (b, c, h, w) = x
            .dims4()
            .map_err(|_| Error::Invalid(format!("AreaAttentionBlock: expected NCHW, got {:?}", x.dims())))?;
        if c != self.channels {
            return Err(Error::Invalid(format!(
                "AreaAttentionBlock: expected {0} channels, got {c}",
                self.channels
            )));
        }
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
    use folo_core::rng::Rng;
    use folo_core::testing::{GradCheck, grad_check_with};
    use folo_core::{DType, no_grad};
    use folo_nn::{Forward, Module, init};

    use super::*;

    #[test]
    fn area_attn_identity_shapes_fuse_and_grad_check() {
        assert_eq!(default_area_heads(128), 4);
        assert_eq!(default_area_heads(256), 8);
        assert_eq!(default_area_heads(512), 16);
        assert_eq!(effective_areas(40, 40, 4), 4);
        assert_eq!(effective_areas(6, 6, 4), 4);
        assert_eq!(effective_areas(5, 5, 4), 1);
        assert_eq!(effective_areas(3, 5, 4), 3);

        let mut rng = Rng::seed(11);
        let mut blk = AreaAttentionBlock::new(8, 2, 4, &mut Init::new(&mut rng)).unwrap();
        blk.eval();

        // Step-0 zero-init LayerScale is exact identity across regular, rectangular, and odd shapes.
        for (h, w) in [(4, 4), (4, 6), (5, 5), (3, 5)] {
            let x = init::uniform([1, 8, h, w], 0.5, &mut rng);
            let y = {
                let _g = no_grad();
                blk.forward(&x).unwrap()
            };
            assert_eq!(y.to_vec::<f32>().unwrap(), x.to_vec::<f32>().unwrap(), "{h}x{w}");
        }

        // Non-zero gamma1/gamma2: finite-difference gradient check + parameter grads (unfused) and fuse parity < 1e-4.
        init::copy_(&blk.gamma1, &init::uniform([8], 0.3, &mut rng)).unwrap();
        init::copy_(&blk.gamma2, &init::uniform([8], 0.3, &mut rng)).unwrap();
        let x_g = init::uniform([1, 8, 4, 4], 0.3, &mut rng);
        let w_g = init::uniform([1, 8, 4, 4], 0.5, &mut rng);
        let cfg = GradCheck { eps: 5e-3, atol: 3e-3, rtol: 2e-2, max_checks: 32, seed: 13 };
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

        let x = init::uniform([1, 8, 4, 4], 0.4, &mut rng);
        let y_unfused = {
            let _g = no_grad();
            blk.forward(&x).unwrap().to_vec::<f32>().unwrap()
        };
        blk.fuse_().unwrap();
        let y_fused = {
            let _g = no_grad();
            blk.forward(&x).unwrap().to_vec::<f32>().unwrap()
        };
        let max_diff = y_unfused.iter().zip(&y_fused).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "AreaAttentionBlock fuse diff {max_diff}");

        // F16 autocast stays finite.
        let y_amp = folo_core::with_autocast(true, || blk.forward(&x)).unwrap();
        assert!(y_amp.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap().iter().all(|v| v.is_finite()));
    }
}
