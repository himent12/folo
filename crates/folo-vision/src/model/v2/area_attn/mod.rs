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

fn add_layerscale_residual(
    x: &Tensor,
    delta: Tensor,
    gamma: &Tensor,
    out_dtype: DType,
    delta_exclusive: bool,
) -> Result<Tensor> {
    match layerscale::try_layerscale_residual_cpu(x, delta, gamma, out_dtype, delta_exclusive)? {
        layerscale::ResidualOutcome::Computed(out) => Ok(out),
        layerscale::ResidualOutcome::Fallback(delta) => {
            add_layerscale_residual_reference(x, &delta, gamma, out_dtype)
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
            cpu::area_attn_plus_pe_cpu(&qkv, pe, b, self.heads, hd, a, l, h, w, scale, true)?
        } else {
            let attn = self.area_attn_reference(&qkv, &v_sp, b, c, h, w, a, l, hd, scale, attn_dt)?;
            let pe = to_dtype_if_needed(
                self.pe.forward(&cast_if_no_autocast(&v_sp, self.pe.conv.weight.dtype())?)?,
                attn_dt,
            )?;
            folo_core::with_autocast(false, || attn.add(&pe))?
        };

        let proj = self.proj.forward(&cast_if_no_autocast(&combined, self.proj.conv.weight.dtype())?)?;
        let mid = add_layerscale_residual(x, proj, &self.gamma1, out_dtype, true)?;

        let ffn_out = self.ffn2.forward(&self.ffn1.forward(&mid)?)?;
        add_layerscale_residual(&mid, ffn_out, &self.gamma2, out_dtype, true)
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
                        add_layerscale_residual(&x, delta_f32.clone(), &blk.gamma1, DType::F16, true)
                            .unwrap(),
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

        // 2. LayerScale in-place reuse when uniquely owned vs non-mutating out-of-place when shared.
        let x = init::uniform([2, 16, 8, 9], 0.5, &mut rng);
        let delta = init::uniform([2, 16, 8, 9], 0.5, &mut rng);
        let gamma = init::uniform([16], 0.4, &mut rng);
        let want = add_layerscale_residual_reference(&x, &delta, &gamma, DType::F32).unwrap();
        {
            let _g = no_grad();
            // Shared `delta` (`delta_exclusive = false`): must not mutate original `delta`.
            let delta_shared = delta.clone();
            let delta_before = f32v(&delta);
            let out_shared = add_layerscale_residual(&x, delta_shared, &gamma, DType::F32, false).unwrap();
            assert_eq!(f32v(&delta), delta_before, "shared delta must not be mutated");
            assert!(max_abs_diff(&f32v(&out_shared), &f32v(&want)) <= 1e-6);

            // Uniquely owned `delta` (`delta_exclusive = true`): mutates in place (same storage, zero allocation).
            let delta_unique = Tensor::from_vec(delta_before, [2, 16, 8, 9]).unwrap();
            let ptr_id = delta_unique.storage_ptr_id();
            let out_inplace = add_layerscale_residual(&x, delta_unique, &gamma, DType::F32, true).unwrap();
            assert_eq!(out_inplace.storage_ptr_id(), ptr_id, "unique delta should reuse storage in place");
            assert!(max_abs_diff(&f32v(&out_inplace), &f32v(&want)) <= 1e-6);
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
}
