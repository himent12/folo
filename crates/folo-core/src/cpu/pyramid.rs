//! Reuse the coarse prefix of a 1×1 projection after 2× nearest-neighbor expansion.
//! The prefix either ends at a K block boundary or supplies the initial registers
//! of a single K block, preserving the unfactored dot product's rounding.

use super::gemm::{self, BiasAct, KC, Strided};
use super::{alloc_uninit, contiguous_f32, pool, recycle};
use crate::ops::with_views_of;
use crate::{DType, Result, Tensor, UnaryOp};

// Splitting a parallel GEMM introduces an extra synchronization. Require at
// least one parallel GEMM's worth of saved work per worker (three copies of
// the prefix). A serial projection doesn't have this scheduling cost.
fn worth_splitting(out: usize, n: usize, lo: usize, cin: usize, threads: usize) -> bool {
    threads == 1
        || gemm::gemm_flops(out, n, cin) < gemm::PAR_FLOPS
        || gemm::gemm_flops(out, n / 4, lo).saturating_mul(3) >= gemm::PAR_FLOPS.saturating_mul(threads)
}

/// Fused batch-one F32 inference on CPU. Returns `None` when the caller should use
/// `conv2d_act_cat(&[&coarse.upsample_nearest2d(2)?, fine], …)` instead. The kernel is
/// pointwise, with unit stride and no padding. The bias and activation apply exactly once.
/// A parallel projection can decline if it saves too little work per worker.
pub fn try_project_upcat2x(
    coarse: &Tensor,
    fine: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    act: Option<UnaryOp>,
) -> Result<Option<Tensor>> {
    let ts = [coarse, fine, weight, bias];
    if crate::is_grad_enabled() || ts.iter().any(|t| !t.device().is_cpu() || t.dtype() != DType::F32) {
        return Ok(None);
    }
    let ([1, lo, h, w], [1, hi, fh, fw], [out, cin, 1, 1]) = (coarse.dims(), fine.dims(), weight.dims())
    else {
        return Ok(None);
    };
    let (lo, hi, h, w, fh, fw, out, cin) = (*lo, *hi, *h, *w, *fh, *fw, *out, *cin);
    let Some(n) = fh.checked_mul(fw) else { return Ok(None) };
    // The prefix must end at a normal GEMM K block boundary or stay in one block
    // with the suffix. Restrict continuation to full-width, non-tiny tiles.
    if lo == 0
        || hi == 0
        || out == 0
        || h == 0
        || w == 0
        || lo > KC
        || hi > KC
        || lo + hi != cin
        || bias.dims() != [out]
        || h.checked_mul(2) != Some(fh)
        || w.checked_mul(2) != Some(fw)
        || (lo != KC && cin > KC)
        || out > lo
        || n < 256
        || !n.is_multiple_of(gemm::NR)
        || out.checked_mul(n).is_none_or(|elems| elems > isize::MAX as usize / size_of::<f32>())
    {
        return Ok(None);
    }
    let threads = rayon::current_num_threads();
    if !worth_splitting(out, n, lo, cin, threads) {
        return Ok(None);
    }
    with_views_of(ts, |[x, y, wt, b]| {
        let x = contiguous_f32(&x, "project_upcat2x")?;
        let y = contiguous_f32(&y, "project_upcat2x")?;
        let wt = contiguous_f32(&wt, "project_upcat2x")?;
        let b = contiguous_f32(&b, "project_upcat2x")?;
        let mut prefix = alloc_uninit(out * h * w);
        let a = Strided::lhs(&wt, 0, cin, 1);
        let rhs = Strided::rhs(&x, 0, h * w, 1);
        gemm::gemm_ex(out, h * w, lo, &a, &rhs, &mut prefix, h * w, false, threads, None);
        let mut dst = pool::upsample_nearest2d(&prefix, (out, h, w), [2, 2]);
        recycle(prefix);
        let a = Strided::lhs(&wt, lo, cin, 1);
        let rhs = Strided::rhs(&y, 0, n, 1);
        let epi = BiasAct { bias: Some(&b), act };
        // A complete block is normally rounded separately, then added to the
        // preceding partial sum. Inside a block the suffix must instead start
        // with the partial sum in the accumulator, before its first FMA.
        if lo == KC {
            gemm::gemm_ex(out, n, hi, &a, &rhs, &mut dst, n, true, threads, Some(epi));
        } else {
            gemm::gemm_continue(out, n, hi, &a, &rhs, &mut dst, threads, epi);
        }
        Tensor::from_vec(dst, [1, out, fh, fw]).map(Some)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Conv2dParams, no_grad, rng::Rng};

    #[test]
    fn large_pools_keep_small_parallel_projections_in_one_gemm() {
        // (output channels, fine-map stride, prefix channels, total channels)
        for (out, stride, lo, cin) in [(128, 16, 256, 384), (64, 8, 128, 256)] {
            let sites = |w: usize, h: usize| (w / stride) * (h / stride);
            assert!(worth_splitting(out, sites(320, 320), lo, cin, 8));
            assert!(!worth_splitting(out, sites(320, 320), lo, cin, 16));
            assert!(worth_splitting(out, sites(640, 384), lo, cin, 16));
            assert!(!worth_splitting(out, sites(640, 384), lo, cin, 28));
            assert!(worth_splitting(out, sites(640, 640), lo, cin, 28));
        }
    }

    #[test]
    fn both_prefix_positions_are_bit_exact_including_row_tails_and_strides() -> Result<()> {
        let _guard = no_grad();
        let mut rng = Rng::seed(2316);
        #[cfg(not(target_arch = "wasm32"))]
        let pools = [1, 4].map(|n| rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap());
        for (lo, hi, out) in [(128, 128, 64), (256, 128, 128), (13, 18, 7), (24, 17, 11)] {
            // Both projections in each detector case exceed the parallel work threshold.
            let coarse = Tensor::randn([1, lo, 12, 16], 0., 0.45, &mut rng).transpose(2, 3)?;
            let fine = Tensor::randn([1, hi, 32, 24], 0., 0.45, &mut rng);
            let weight = Tensor::randn([out, lo + hi, 1, 1], 0., 0.15, &mut rng);
            let bias = Tensor::randn([out], 0., 0.25, &mut rng);
            for act in [None, Some(UnaryOp::Silu), Some(UnaryOp::Sigmoid)] {
                let up = coarse.upsample_nearest2d(2)?;
                let reference = Tensor::conv2d_act_cat(
                    &[&up, &fine],
                    &weight,
                    Some(&bias),
                    &Conv2dParams::default(),
                    act,
                )?;
                let check = || -> Result<()> {
                    // Gradient mode is thread-local, including on pool workers.
                    let _guard = no_grad();
                    let got = try_project_upcat2x(&coarse, &fine, &weight, &bias, act)?.unwrap();
                    assert_eq!(got.dims(), reference.dims());
                    let bits = |x: &Tensor| x.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits);
                    assert!(bits(&got).eq(bits(&reference)), "{lo}+{hi} → {out}, {act:?}");
                    Ok(())
                };
                #[cfg(not(target_arch = "wasm32"))]
                for pool in &pools {
                    pool.install(check)?;
                }
                #[cfg(target_arch = "wasm32")]
                check()?;
            }
        }
        Ok(())
    }

    #[test]
    fn unsupported_shapes_and_gradients_stay_on_the_original_path() -> Result<()> {
        let low = Tensor::zeros([1, 16, 8, 8]).requires_grad_();
        let skip = Tensor::zeros([1, 8, 16, 16]);
        let w = Tensor::zeros([7, 24, 1, 1]);
        let b = Tensor::zeros([7]);
        assert!(try_project_upcat2x(&low, &skip, &w, &b, None)?.is_none());
        let _guard = no_grad();
        assert!(try_project_upcat2x(&low, &skip, &w, &b, None)?.is_some());
        let wide = Tensor::zeros([17, 24, 1, 1]);
        assert!(try_project_upcat2x(&low, &skip, &wide, &Tensor::zeros([17]), None)?.is_none());
        let large = Tensor::zeros([1, 250, 16, 16]);
        let crossing = Tensor::zeros([7, 266, 1, 1]);
        assert!(try_project_upcat2x(&low, &large, &crossing, &b, None)?.is_none());
        assert!(try_project_upcat2x(&low, &low, &w, &b, None)?.is_none());
        let batch2 = low.broadcast_to([2, 16, 8, 8])?;
        let skip2 = skip.broadcast_to([2, 8, 16, 16])?;
        assert!(try_project_upcat2x(&batch2, &skip2, &w, &b, None)?.is_none());
        let odd = Tensor::zeros([1, 16, 9, 9]);
        let skip_odd = Tensor::zeros([1, 8, 18, 18]);
        assert!(try_project_upcat2x(&odd, &skip_odd, &w, &b, None)?.is_none());
        assert!(try_project_upcat2x(&low, &skip, &w, &b.to_dtype(DType::F16)?, None)?.is_none());
        Ok(())
    }
}
