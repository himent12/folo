//! YOLO12-style P4 Area Self-Attention (`A2`) with `DWConv7×7` positional encoding and zero-init LayerScale.
//!
//! Splits an `NCHW` feature map `[B, C, H, W]` into `areas` contiguous row-major spatial strips (default `4`,
//! giving `4 × 400` tokens on `40×40` P4 at 640 px — `O(N · N / 4)` attention cost, comparable to P5), runs
//! multi-head scaled dot-product attention via fused online-softmax `flash_attn` (in `F16` Tensor Cores under
//! AMP or `F16` inference with `F32` online softmax/LSE, direct L1-tiled CPU SIMD online softmax under CPU
//! `F32` `no_grad`, `F32` `flash_attn` otherwise), injects local spatial position via `DWConv7×7(V)` (zero
//! extra attention FLOPs), projects back to `C`, and wraps both attention and the `2×` SiLU MLP FFN with
//! zero-initialized 1-D per-channel LayerScale (`gamma1`, `gamma2`) in `F32` so step 0 is exact identity for
//! smooth checkpoint transfer and AMP stability.

#[cfg(target_arch = "x86_64")]
mod avx2;
mod cpu;
mod layerscale;

use folo_core::{DType, Tensor};
use folo_nn::{Activation, ConvBnAct, Error, Forward, Module, Result, TensorKind};

use super::{active_attn_dtype, cast_if_no_autocast, to_dtype_if_needed, to_f32};
use crate::model::blocks::{Init, impl_fuse};
use crate::model::init::LayerInit;

/// Default number of spatial strips for P4 Area Self-Attention (`40×40 → 4 × 400` tokens at 640 px).
pub const DEFAULT_AREA_ATTN_AREAS: usize = 4;

fn add_layerscale_residual_reference(
    x: &Tensor,
    delta: &Tensor,
    gamma: &Tensor,
    out_dtype: DType,
) -> Result<Tensor> {
    let c = x.dims4()?.1;
    let out = folo_core::with_autocast(false, || -> folo_core::Result<Tensor> {
        let xf = to_f32(x.clone())?;
        let df = to_f32(delta.clone())?;
        let gf = to_f32(gamma.clone())?.reshape([1, c, 1, 1])?;
        xf.add(&df.mul(&gf)?)
    })?;
    Ok(if out.dtype() == out_dtype { out } else { out.to_dtype(out_dtype)? })
}

fn add_layerscale_residual(x: &Tensor, delta: Tensor, gamma: &Tensor, out_dtype: DType) -> Result<Tensor> {
    match layerscale::try_layerscale_residual_cpu(x, delta, gamma, out_dtype)? {
        layerscale::ResidualOutcome::Computed(out) => Ok(out),
        layerscale::ResidualOutcome::Fallback(delta) => {
            add_layerscale_residual_reference(x, &delta, gamma, out_dtype)
        }
    }
}

fn add_layerscale_residual_owned(
    x: Tensor,
    delta: Tensor,
    gamma: &Tensor,
    out_dtype: DType,
) -> Result<Tensor> {
    match layerscale::try_layerscale_residual_cpu_owned(x, delta, gamma, out_dtype)? {
        layerscale::OwnedResidualOutcome::Computed(out) => Ok(out),
        layerscale::OwnedResidualOutcome::Fallback { x, delta } => {
            add_layerscale_residual_reference(&x, &delta, gamma, out_dtype)
        }
    }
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

    #[allow(clippy::too_many_arguments)]
    fn area_attn_reference(
        &self,
        qkv: &Tensor,
        v_sp: &Tensor,
        b: usize,
        c: usize,
        h: usize,
        w: usize,
        a: usize,
        l: usize,
        hd: usize,
        scale: f32,
        attn_dt: DType,
    ) -> folo_core::Result<Tensor> {
        // Run scaled dot-product attention in `attn_dt` (`F16` under AMP / F16 inference for
        // Tensor-Core `coop_f16` FlashAttention with online `F32` softmax, `F32` otherwise) using a
        // single rank-5 permute + contiguous copy per Q/K/V and a single output permute.
        folo_core::with_autocast(false, || -> folo_core::Result<Tensor> {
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
        })
    }

    /// Unfused reference forward used by parity tests and paired latency benchmarks.
    #[cfg(test)]
    fn forward_reference(&self, x: &Tensor) -> Result<Tensor> {
        let (b, c, h, w) = super::validate_nchw_channels("AreaAttentionBlock", x, self.channels)?;
        let out_dtype = x.dtype();
        let attn_dt = active_attn_dtype(x.device(), out_dtype);
        let a = effective_areas(h, w, self.areas);
        let l = (h * w) / a;
        let hd = self.head_dim();
        let scale = (hd as f64).powf(-0.5) as f32;

        let qkv = self.qkv.forward(x)?;
        let v_sp = qkv.narrow(1, 2 * c, c)?;
        let attn = self.area_attn_reference(&qkv, &v_sp, b, c, h, w, a, l, hd, scale, attn_dt)?;
        let pe = to_dtype_if_needed(
            self.pe.forward(&cast_if_no_autocast(&v_sp, self.pe.conv.weight.dtype())?)?,
            attn_dt,
        )?;
        let combined = folo_core::with_autocast(false, || attn.add(&pe))?;
        let proj = self.proj.forward(&cast_if_no_autocast(&combined, self.proj.conv.weight.dtype())?)?;
        let mid = add_layerscale_residual_reference(x, &proj, &self.gamma1, out_dtype)?;

        let ffn_out = self.ffn2.forward(&self.ffn1.forward(&mid)?)?;
        add_layerscale_residual_reference(&mid, &ffn_out, &self.gamma2, out_dtype)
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

        let use_cpu_fast = !folo_core::is_grad_enabled()
            && out_dtype == DType::F32
            && attn_dt == DType::F32
            && b > 0
            && h > 0
            && w > 0
            && l > 0
            && hd > 0
            && self.heads.saturating_mul(hd) == c
            && a.saturating_mul(l) == h * w
            && x.device().is_cpu()
            && x.is_contiguous()
            && qkv.device().is_cpu()
            && qkv.dtype() == DType::F32
            && qkv.is_contiguous()
            && qkv.dims() == [b, 3 * c, h, w];

        let combined = if use_cpu_fast {
            let pe = to_dtype_if_needed(
                self.pe.forward(&cast_if_no_autocast(&v_sp, self.pe.conv.weight.dtype())?)?,
                DType::F32,
            )?;
            drop(v_sp);
            match cpu::area_attn_plus_pe_cpu(qkv, pe, b, self.heads, hd, a, l, h, w, scale)? {
                cpu::AreaAttnOutcome::Computed(out) => out,
                cpu::AreaAttnOutcome::Fallback { qkv, pe } => {
                    let v_sp = qkv.narrow(1, 2 * c, c)?;
                    let attn = self.area_attn_reference(&qkv, &v_sp, b, c, h, w, a, l, hd, scale, attn_dt)?;
                    folo_core::with_autocast(false, || attn.add(&pe))?
                }
            }
        } else {
            let attn = self.area_attn_reference(&qkv, &v_sp, b, c, h, w, a, l, hd, scale, attn_dt)?;
            let pe = to_dtype_if_needed(
                self.pe.forward(&cast_if_no_autocast(&v_sp, self.pe.conv.weight.dtype())?)?,
                attn_dt,
            )?;
            folo_core::with_autocast(false, || attn.add(&pe))?
        };

        let proj = self.proj.forward(&cast_if_no_autocast(&combined, self.proj.conv.weight.dtype())?)?;
        let mid = add_layerscale_residual(x, proj, &self.gamma1, out_dtype)?;

        let ffn_out = self.ffn2.forward(&self.ffn1.forward(&mid)?)?;
        add_layerscale_residual_owned(mid, ffn_out, &self.gamma2, out_dtype)
    }
}

#[cfg(test)]
mod tests {
    use crate::model::blocks::Fuse;
    use folo_core::no_grad;
    use folo_core::rng::Rng;
    use folo_nn::{Forward, Module, init};

    use super::*;
    use crate::test_util::{
        assert_tensors_close, check_layerscale_block_identity_and_grad, copy_uniform, f32v, max_abs_diff,
    };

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

    fn randomize_area_attn_block(blk: &AreaAttentionBlock, rng: &mut Rng) {
        let _g = no_grad();
        copy_uniform(&blk.gamma1, -0.45, 0.45, rng);
        copy_uniform(&blk.gamma2, -0.45, 0.45, rng);
        for t in blk.named_tensors() {
            if t.name.ends_with("running_mean") {
                copy_uniform(&t.tensor, -0.25, 0.25, rng);
            } else if t.name.ends_with("running_var") {
                copy_uniform(&t.tensor, 0.5, 1.5, rng);
            } else if t.name.ends_with(".bn.weight") {
                copy_uniform(&t.tensor, 0.6, 1.4, rng);
            } else if t.name.ends_with(".bn.bias") {
                copy_uniform(&t.tensor, -0.2, 0.2, rng);
            }
        }
    }

    #[test]
    fn area_attn_cpu_fast_matches_reference_across_shapes_and_modes() {
        let cases: &[(usize, usize, usize, usize, usize, usize)] = &[
            (1, 8, 4, 4, 2, 4),     // tiny, hd=4 < 8
            (2, 16, 5, 5, 2, 4),    // b=2, non-divisible areas -> a=1, l=25
            (2, 24, 3, 5, 3, 4),    // b=2, non-divisible areas -> a=3, l=5
            (1, 39, 9, 11, 3, 4),   // odd hd=13, a=1, l=99
            (2, 64, 16, 18, 2, 4),  // b=2, hd=32, a=4, l=72
            (1, 64, 24, 24, 2, 4),  // hd=32, a=4, l=144 > BK=128 (multi-block online softmax)
            (1, 128, 32, 32, 4, 4), // 4KiB stride n=1024, hd=32, a=4, l=256 (parallel + multi-block)
        ];

        let mut rng = Rng::seed(2026);
        for &(b, c, h, w, heads, areas) in cases {
            let mut blk = AreaAttentionBlock::new(c, heads, areas, &mut Init::new(&mut rng)).unwrap();
            randomize_area_attn_block(&blk, &mut rng);
            blk.eval();
            let x = init::uniform([b, c, h, w], 0.5, &mut rng);

            for stage in ["unfused", "fused"] {
                if stage == "fused" {
                    blk.fuse_().unwrap();
                }
                let (got, want) = {
                    let _g = no_grad();
                    (blk.forward(&x).unwrap(), blk.forward_reference(&x).unwrap())
                };
                assert_eq!(got.dims(), want.dims());
                let diff = max_abs_diff(&f32v(&got), &f32v(&want));
                assert!(
                    diff <= 1e-5,
                    "shape ({b},{c},{h},{w}) heads={heads} areas={areas} ({stage}): max_abs_diff={diff}"
                );
            }

            // Verify non-contiguous input and F16 output fallback keep parity with reference.
            if h == w && b == 1 && c == 8 {
                let x_nc = x.transpose(2, 3).unwrap();
                assert!(!x_nc.is_contiguous());
                let (got_nc, want_nc) = {
                    let _g = no_grad();
                    (blk.forward(&x_nc).unwrap(), blk.forward_reference(&x_nc).unwrap())
                };
                assert!(
                    max_abs_diff(&f32v(&got_nc), &f32v(&want_nc)) <= 1e-6,
                    "non-contiguous fallback mismatch"
                );

                // F16 out_dtype must bypass CPU F32 LayerScale fast path and match reference bit-for-bit.
                let delta_f32 = init::uniform([b, c, h, w], 0.5, &mut rng);
                let (got_f16, want_f16) = {
                    let _g = no_grad();
                    (
                        add_layerscale_residual(&x, delta_f32.clone(), &blk.gamma1, DType::F16).unwrap(),
                        add_layerscale_residual_reference(&x, &delta_f32, &blk.gamma1, DType::F16).unwrap(),
                    )
                };
                assert_eq!(got_f16.dtype(), DType::F16);
                assert_eq!(f32v(&got_f16), f32v(&want_f16), "F16 LayerScale fallback mismatch");
            }
        }
    }

    #[test]
    fn area_attn_cpu_fast_is_deterministic_across_thread_counts() {
        let mut rng = Rng::seed(77);
        for &(b, c, h, w, heads, areas) in &[(1, 64, 32, 32, 2, 4), (1, 32, 32, 32, 1, 1)] {
            let mut blk = AreaAttentionBlock::new(c, heads, areas, &mut Init::new(&mut rng)).unwrap();
            randomize_area_attn_block(&blk, &mut rng);
            blk.eval();
            blk.fuse_().unwrap();
            let x = init::uniform([b, c, h, w], 0.5, &mut rng);

            let run_with_threads = |threads: usize| -> Vec<u32> {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
                pool.install(|| {
                    let _g = no_grad();
                    f32v(&blk.forward(&x).unwrap()).into_iter().map(f32::to_bits).collect()
                })
            };

            let bits_1 = run_with_threads(1);
            let bits_2 = run_with_threads(2);
            let bits_4 = run_with_threads(4);
            assert_eq!(bits_1, bits_2, "thread-count drift (1 vs 2) for ({b},{c},{h},{w})");
            assert_eq!(bits_1, bits_4, "thread-count drift (1 vs 4) for ({b},{c},{h},{w})");
        }
    }

    #[test]
    fn area_attn_simd_scalar_parity_inplace_and_non_finite() {
        let mut rng = Rng::seed(99);
        // 1. Scalar vs AVX2 parity on multi-block odd head_dim for overwrite & accumulate modes.
        for &(b, heads, hd, a, l) in &[(2, 3, 13, 2, 160), (1, 2, 32, 4, 144)] {
            let (c, n) = (heads * hd, a * l);
            let qkv: Vec<f32> = (0..b * 3 * c * n)
                .map(|i| ((i as f32 * 0.13).sin() * 0.7) + ((i as f32 * 0.05).cos() * 0.3))
                .collect();
            let base: Vec<f32> = (0..b * c * n).map(|i| (i as f32 * 0.07).cos() * 0.25).collect();
            let scale = (hd as f64).powf(-0.5) as f32;

            for accumulate in [false, true] {
                let mut out_scalar = if accumulate { base.clone() } else { vec![0.0; b * c * n] };
                let mut out_fast = if accumulate { base.clone() } else { vec![0.0; b * c * n] };
                cpu::area_attn_nchw_slices_impl(
                    &qkv,
                    &mut out_scalar,
                    b,
                    heads,
                    hd,
                    a,
                    l,
                    scale,
                    accumulate,
                    false,
                );
                cpu::area_attn_nchw_slices(&qkv, &mut out_fast, b, heads, hd, a, l, scale, accumulate);
                let diff = max_abs_diff(&out_fast, &out_scalar);
                assert!(
                    diff <= 1e-6,
                    "scalar vs fast mismatch ({b},{heads},{hd},{a},{l}) acc={accumulate}: {diff}"
                );
            }
        }

        // 2. LayerScale in-place reuse when uniquely owned vs non-mutating when cloned/narrowed/offset.
        let x = init::uniform([2, 16, 8, 9], 0.5, &mut rng);
        let delta = init::uniform([2, 16, 8, 9], 0.5, &mut rng);
        let gamma = init::uniform([16], 0.4, &mut rng);
        let want = add_layerscale_residual_reference(&x, &delta, &gamma, DType::F32).unwrap();
        {
            let _g = no_grad();
            // Cloned `delta` (no boolean flag!): must not mutate original `delta`.
            let delta_shared = delta.clone();
            let delta_before = f32v(&delta);
            let out_shared = add_layerscale_residual(&x, delta_shared, &gamma, DType::F32).unwrap();
            assert_eq!(f32v(&delta), delta_before, "cloned delta must not be mutated");
            assert!(max_abs_diff(&f32v(&out_shared), &f32v(&want)) <= 1e-6);

            // Cloned `delta` with owned `x`: must not mutate original `delta` either.
            let out_owned_shared =
                add_layerscale_residual_owned(x.contiguous().unwrap(), delta.clone(), &gamma, DType::F32)
                    .unwrap();
            assert_eq!(f32v(&delta), delta_before, "cloned delta must not be mutated (owned x)");
            assert!(max_abs_diff(&f32v(&out_owned_shared), &f32v(&want)) <= 1e-6);

            // Uniquely owned `delta`: reuses backing buffer in place with zero copy.
            let delta_unique = Tensor::from_vec(delta_before.clone(), [2, 16, 8, 9]).unwrap();
            let data_ptr = delta_unique.with_f32_slice(|s| s.as_ptr() as usize).unwrap();
            let out_inplace = add_layerscale_residual(&x, delta_unique, &gamma, DType::F32).unwrap();
            assert_eq!(
                out_inplace.with_f32_slice(|s| s.as_ptr() as usize).unwrap(),
                data_ptr,
                "unique delta should reuse backing Vec in place"
            );
            assert!(max_abs_diff(&f32v(&out_inplace), &f32v(&want)) <= 1e-6);

            // Uniquely owned `x` + `delta` above parallel threshold: reuses `delta` buffer in parallel.
            let big_shape = [1, 64, 48, 48];
            let big_total = 64 * 48 * 48;
            assert!(big_total > layerscale::LAYERSCALE_PAR_MIN);
            let big_x = Tensor::from_vec(vec![0.25f32; big_total], big_shape).unwrap();
            let big_d = Tensor::from_vec(vec![2.0f32; big_total], big_shape).unwrap();
            let big_g = Tensor::from_vec(vec![0.5f32; 64], [64]).unwrap();
            let big_ptr = big_d.with_f32_slice(|s| s.as_ptr() as usize).unwrap();
            let big_out = add_layerscale_residual_owned(big_x, big_d, &big_g, DType::F32).unwrap();
            assert_eq!(
                big_out.with_f32_slice(|s| s.as_ptr() as usize).unwrap(),
                big_ptr,
                "owned x + owned delta must reuse delta buffer in place even above LAYERSCALE_PAR_MIN"
            );
            assert!(f32v(&big_out).iter().all(|&v| (v - 1.25).abs() <= 1e-6));
        }

        // 3. Non-finite scores (NaN / +Inf) match exact IEEE semantics without corrupting sibling queries.
        let (b, heads, hd, a, l) = (1, 2, 16, 1, 136);
        let (c, n) = (heads * hd, a * l);
        let mut qkv_nf: Vec<f32> = (0..3 * c * n).map(|i| ((i as f32 * 0.11).sin()) * 0.5).collect();
        let pe_base: Vec<f32> = (0..c * n).map(|i| ((i as f32 * 0.09).cos()) * 0.3).collect();
        // Inject NaN into query 1 of head 0, and +Inf into query 5 (different BQ=4 tile) of head 1.
        qkv_nf[1] = f32::NAN;
        qkv_nf[hd * n + 5] = f32::INFINITY;
        let scale = (hd as f64).powf(-0.5) as f32;

        let qkv_t = Tensor::from_vec(qkv_nf.clone(), [b, 3 * c, 1, n]).unwrap();
        let pe_t = Tensor::from_vec(pe_base.clone(), [b, c, 1, n]).unwrap();
        let blk = AreaAttentionBlock::new(c, heads, a, &mut Init::new(&mut rng)).unwrap();
        let ref_attn = {
            let _g = no_grad();
            let v_sp = qkv_t.narrow(1, 2 * c, c).unwrap();
            blk.area_attn_reference(&qkv_t, &v_sp, b, c, 1, n, a, l, hd, scale, DType::F32)
                .unwrap()
                .add(&pe_t)
                .unwrap()
        };
        let want_nf = f32v(&ref_attn);
        for force_scalar in [true, false] {
            let mut got_nf = pe_base.clone();
            if force_scalar {
                cpu::area_attn_nchw_slices_impl(&qkv_nf, &mut got_nf, b, heads, hd, a, l, scale, true, false);
            } else {
                cpu::area_attn_nchw_slices(&qkv_nf, &mut got_nf, b, heads, hd, a, l, scale, true);
            }
            for (i, (&g, &w)) in got_nf.iter().zip(&want_nf).enumerate() {
                if w.is_nan() {
                    assert!(g.is_nan(), "force_scalar={force_scalar} idx={i}: expected NaN, got {g}");
                } else {
                    assert!(
                        g.is_finite() && (g - w).abs() <= 1e-5,
                        "force_scalar={force_scalar} idx={i}: got {g}, want {w}"
                    );
                }
            }
        }
    }

    #[test]
    fn area_attn_finite_v_overflow_matches_normalized_reference() {
        let mut rng = Rng::seed(314);
        // Large finite V values whose unnormalized `sum(exp * V)` overflows `f32::MAX` before
        // dividing by `sum_w`: both scalar and AVX2 paths must replay exact normalized attention
        // and stay finite in both overwrite and accumulate modes (including mixed channels).
        for &(hd, v_val, mixed_ch0) in &[(1usize, 1e38f32, false), (8, 2e38, false), (8, 2e38, true)] {
            let (b, heads, a, l) = (1, 1, 1, 4);
            let (c, n) = (heads * hd, a * l);
            let scale = (hd as f64).powf(-0.5) as f32;
            let mut qkv = vec![0.0f32; 3 * c * n];
            for d in 0..c {
                let val = if mixed_ch0 && d == 0 { 1.0 } else { v_val };
                for j in 0..n {
                    qkv[(2 * c + d) * n + j] = val;
                }
            }
            let pe_vals: Vec<f32> = (0..c * n).map(|i| (i as f32) * 0.25 - 0.5).collect();
            let qkv_t = Tensor::from_vec(qkv.clone(), [b, 3 * c, 1, n]).unwrap();
            let pe_t = Tensor::from_vec(pe_vals.clone(), [b, c, 1, n]).unwrap();
            let blk = AreaAttentionBlock::new(c, heads, a, &mut Init::new(&mut rng)).unwrap();

            for accumulate in [false, true] {
                let want = {
                    let _g = no_grad();
                    let v_sp = qkv_t.narrow(1, 2 * c, c).unwrap();
                    let attn = blk
                        .area_attn_reference(&qkv_t, &v_sp, b, c, 1, n, a, l, hd, scale, DType::F32)
                        .unwrap();
                    f32v(&if accumulate { attn.add(&pe_t).unwrap() } else { attn })
                };
                assert!(want.iter().all(|v| v.is_finite()), "reference itself must be finite");

                for force_scalar in [true, false] {
                    let mut got = if accumulate { pe_vals.clone() } else { vec![0.0; c * n] };
                    if force_scalar {
                        cpu::area_attn_nchw_slices_impl(
                            &qkv, &mut got, b, heads, hd, a, l, scale, accumulate, false,
                        );
                    } else {
                        cpu::area_attn_nchw_slices(&qkv, &mut got, b, heads, hd, a, l, scale, accumulate);
                    }
                    for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                        assert!(
                            g.is_finite() && (g - w).abs() <= w.abs() * 1e-6 + 1e-6,
                            "hd={hd} v={v_val:e} mixed={mixed_ch0} acc={accumulate} scalar={force_scalar} idx={i}: got {g:e}, want {w:e}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn area_attn_and_layerscale_reject_cloned_prefix_and_offset_storage_reuse() {
        let mut rng = Rng::seed(512);
        let (b, c, h, w, heads, areas) = (1, 8, 4, 4, 2, 4);
        let (hd, a, l) = (c / heads, effective_areas(h, w, areas), (h * w) / effective_areas(h, w, areas));
        let scale = (hd as f64).powf(-0.5) as f32;
        let expected_numel = b * c * h * w;

        let blk = AreaAttentionBlock::new(c, heads, areas, &mut Init::new(&mut rng)).unwrap();
        let qkv = init::uniform([b, 3 * c, h, w], 0.4, &mut rng);
        let pe = init::uniform([b, c, h, w], 0.4, &mut rng);
        let pe_before = f32v(&pe);
        let want_attn_pe = {
            let _g = no_grad();
            let v_sp = qkv.narrow(1, 2 * c, c).unwrap();
            blk.area_attn_reference(&qkv, &v_sp, b, c, h, w, a, l, hd, scale, DType::F32)
                .unwrap()
                .add(&pe)
                .unwrap()
        };

        let _g = no_grad();
        // 1. Unique `pe` reuses backing Vec in place; cloned `pe` refuses in-place mutation.
        let pe_unique = Tensor::from_vec(pe_before.clone(), [b, c, h, w]).unwrap();
        let pe_ptr = pe_unique.with_f32_slice(|s| s.as_ptr() as usize).unwrap();
        let cpu::AreaAttnOutcome::Computed(out_unique) =
            cpu::area_attn_plus_pe_cpu(qkv.clone(), pe_unique, b, heads, hd, a, l, h, w, scale).unwrap()
        else {
            panic!("expected Computed for unique pe");
        };
        assert_eq!(out_unique.with_f32_slice(|s| s.as_ptr() as usize).unwrap(), pe_ptr);
        assert!(max_abs_diff(&f32v(&out_unique), &f32v(&want_attn_pe)) <= 1e-6);

        let cpu::AreaAttnOutcome::Computed(out_cloned) =
            cpu::area_attn_plus_pe_cpu(qkv.clone(), pe.clone(), b, heads, hd, a, l, h, w, scale).unwrap()
        else {
            panic!("expected Computed for cloned pe");
        };
        assert_eq!(f32v(&pe), pe_before, "cloned pe must not be mutated");
        assert!(max_abs_diff(&f32v(&out_cloned), &f32v(&want_attn_pe)) <= 1e-6);

        // 2. Prefix-narrowed (offset == 0, oversized) and offset (offset > 0) `pe` fall back to tight storage.
        let pe_parent = Tensor::cat(&[&pe, &Tensor::full([b, c, h, w], 9.0)], 0).unwrap();
        let pe_prefix = pe_parent.narrow(0, 0, b).unwrap();
        let pe_offset_parent = Tensor::cat(&[&Tensor::full([b, c, h, w], -9.0), &pe], 0).unwrap();
        let pe_offset = pe_offset_parent.narrow(0, b, b).unwrap();
        drop(pe_parent);
        drop(pe_offset_parent);
        assert!(pe_prefix.layout().offset() == 0 && pe_prefix.is_contiguous());
        assert!(pe_offset.layout().offset() > 0 && pe_offset.is_contiguous());

        for (label, view) in [("prefix pe", pe_prefix), ("offset pe", pe_offset)] {
            let cpu::AreaAttnOutcome::Computed(out) =
                cpu::area_attn_plus_pe_cpu(qkv.clone(), view, b, heads, hd, a, l, h, w, scale).unwrap()
            else {
                panic!("expected Computed for {label}");
            };
            assert!(max_abs_diff(&f32v(&out), &f32v(&want_attn_pe)) <= 1e-6, "{label} value mismatch");
            assert_eq!(out.layout().offset(), 0, "{label} output must have zero offset");
            let tight = out.try_into_unique_cpu_f32().expect("output must have tight backing storage");
            assert_eq!(tight.len(), expected_numel, "{label} output storage must be tight");
        }

        // 3. Prefix-narrowed and offset `delta` fall back to tight output storage in LayerScale.
        let x = init::uniform([b, c, h, w], 0.4, &mut rng);
        let delta = init::uniform([b, c, h, w], 0.4, &mut rng);
        let gamma = init::uniform([c], 0.4, &mut rng);
        let want_ls = add_layerscale_residual_reference(&x, &delta, &gamma, DType::F32).unwrap();

        let d_prefix_parent = Tensor::cat(&[&delta, &Tensor::full([b, c, h, w], 7.0)], 0).unwrap();
        let d_prefix = d_prefix_parent.narrow(0, 0, b).unwrap();
        let d_offset_parent = Tensor::cat(&[&Tensor::full([b, c, h, w], -7.0), &delta], 0).unwrap();
        let d_offset = d_offset_parent.narrow(0, b, b).unwrap();
        drop(d_prefix_parent);
        drop(d_offset_parent);

        for (label, view) in [("prefix delta", d_prefix), ("offset delta", d_offset)] {
            let out = add_layerscale_residual(&x, view, &gamma, DType::F32).unwrap();
            assert!(max_abs_diff(&f32v(&out), &f32v(&want_ls)) <= 1e-6, "{label} value mismatch");
            assert_eq!(out.layout().offset(), 0, "{label} output must have zero offset");
            let tight = out.try_into_unique_cpu_f32().expect("output must have tight backing storage");
            assert_eq!(tight.len(), expected_numel, "{label} output storage must be tight");
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn layerscale_fifo_concurrent_writer_never_deadlocks_or_tears() {
        let (c, h, w) = (64, 48, 48);
        let elem_count = c * h * w;
        assert!(elem_count > layerscale::LAYERSCALE_PAR_MIN);

        for threads in [1usize, 2] {
            #[allow(deprecated)]
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).breadth_first().build().unwrap();
            for disjoint in [true, false] {
                let storage = Tensor::zeros([2, c, h, w]);
                let x = storage.narrow(0, 0, 1).unwrap();
                let dst = if disjoint { storage.narrow(0, 1, 1).unwrap() } else { x.clone() };
                let delta = Tensor::ones([1, c, h, w]);
                let gamma = Tensor::full([c], 0.5);
                let (tx, rx) = std::sync::mpsc::channel();
                pool.spawn(move || {
                    let (out, ()) = rayon::join(
                        || {
                            let _g = no_grad();
                            add_layerscale_residual(&x, delta, &gamma, DType::F32).unwrap()
                        },
                        || {
                            let _g = no_grad();
                            dst.update_f32(|v| v.fill(2.0)).unwrap()
                        },
                    );
                    tx.send(out).unwrap();
                });
                let out = rx
                    .recv_timeout(std::time::Duration::from_secs(10))
                    .expect("LayerScale deadlocked with concurrent writer on FIFO Rayon pool");
                let vals = f32v(&out);
                if disjoint {
                    assert!(
                        vals.iter().all(|&v| v == 0.5),
                        "threads={threads} disjoint: unexpected output value"
                    );
                } else {
                    assert!(
                        vals.iter().all(|&v| v == 0.5) || vals.iter().all(|&v| v == 2.5),
                        "threads={threads} non-disjoint: torn read across concurrent write"
                    );
                }
            }
        }
    }
}
