//! Factor a nearest-2× decoder convolution into coarse channel projections and a fixed spatial sum.

use folo_core::{DType, Result, Tensor};
use folo_nn::Conv2d;
use rayon::prelude::*;

/// Only run without autograd. The regular convolution saves the original weight version for
/// backward and avoids retaining the nine-plane projection across training steps.
pub(super) fn coarse_projection(x: &Tensor, conv: &Conv2d) -> Result<Option<Tensor>> {
    let cfg = conv.config();
    if folo_core::is_grad_enabled()
        || !x.device().is_cpu()
        || x.dtype() != DType::F32
        || cfg.kernel != 3
        || cfg.stride != 1
        || cfg.padding != 1
        || cfg.dilation != 1
        || cfg.groups != 1
        || conv.weight.dims() != [cfg.out_channels, cfg.in_channels, 3, 3]
        || conv.bias.as_ref().is_some_and(|b| b.dims() != [cfg.out_channels])
        || std::iter::once(&conv.weight)
            .chain(&conv.bias)
            .any(|t| !t.device().is_cpu() || t.dtype() != DType::F32)
    {
        return Ok(None);
    }
    let (b, c, h, w) = x.dims4()?;
    // Bound the nine-plane temporary to 64 MiB. Larger grids use the
    // original convolution, which can stream its fine-grid rows.
    let area = h.saturating_mul(w);
    if c != cfg.in_channels
        || b == 0
        || c == 0
        || area < 64
        || b.saturating_mul(cfg.out_channels).saturating_mul(area) > (1 << 24) / 9
    {
        return Ok(None);
    }
    project_and_sum(x, &conv.weight, conv.bias.as_ref()).map(Some)
}

// Each input site appears four times. Contract channels just once for each of the nine
// learned taps, then distribute each result to its four destinations. GroupNorm and
// activation must stay after the spatial sum.
fn project_and_sum(x: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    let (b, c, h, w) = x.dims4()?;
    let o = weight.dims()[0];
    let packed = weight.reshape([o, c, 9])?.transpose(1, 2)?.contiguous()?.reshape([o * 9, c, 1, 1])?;
    let q = x.conv2d(&packed, None, 1, 0, 1, 1)?;
    let plane = h * w;
    let mut y = vec![0.0; b * o * 4 * plane];
    let zeros = vec![0.0; w];
    let offsets = bias.map(Tensor::to_vec::<f32>).transpose()?;
    q.with_f32_slice(|src| {
        let draw = |(i, dst): (usize, &mut [f32])| {
            let taps = &src[i * 9 * plane..(i + 1) * 9 * plane];
            let offset = offsets.as_ref().map_or(0.0, |v| v[i % o]);
            sum_plane(taps, dst, h, w, offset, &zeros);
        };
        if y.len() >= 16 * 1024 && rayon::current_num_threads() > 1 {
            y.par_chunks_mut(4 * plane).enumerate().for_each(draw);
        } else {
            y.chunks_mut(4 * plane).enumerate().for_each(draw);
        }
    })?;
    Tensor::from_vec(y, [b, o, 2 * h, 2 * w])
}

// In one dimension the two phases read (left[i-1], center[i], right[i]) and
// (left[i], center[i], right[i+1]). Apply vertically first, then reuse the
// horizontal boundary left[i] + right[i+1] on both sides of that boundary.
fn sum_plane(q: &[f32], out: &mut [f32], h: usize, w: usize, bias: f32, zeros: &[f32]) {
    let area = h * w;
    for (y, dst) in out.chunks_exact_mut(2 * w).enumerate() {
        let row = |tap: usize, i: usize| &q[tap * area + i * w..tap * area + (i + 1) * w];
        let column = |k: usize| {
            let top = if y == 0 { zeros } else { row(k, (y - 1) / 2) };
            let mid = row(k + 3, y / 2);
            let bottom = if y + 1 == 2 * h { zeros } else { row(k + 6, y.div_ceil(2)) };
            move |x: usize| top[x] + mid[x] + bottom[x]
        };
        let (left, center, right) = (column(0), column(1), column(2));
        let mut cur = center(0) + bias;
        dst[0] = cur + right(0);
        for x in 0..w - 1 {
            let edge = left(x) + right(x + 1);
            dst[2 * x + 1] = cur + edge;
            cur = center(x + 1) + bias;
            dst[2 * x + 2] = cur + edge;
        }
        dst[2 * w - 1] = cur + left(w - 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::assert_close;
    use folo_core::rng::Rng;
    use folo_nn::Conv2dConfig;

    #[test]
    fn dispatch_preserves_small_grids_mixed_precision_and_the_scratch_limit() -> Result<()> {
        let mut rng = Rng::seed(93);
        let conv = Conv2d::new(Conv2dConfig::new(2, 3, 3), &mut rng);
        let grid = Tensor::zeros([1, 2, 8, 8]);
        assert!(coarse_projection(&grid, &conv)?.is_none());
        let _guard = folo_core::no_grad();
        assert!(coarse_projection(&grid, &conv)?.is_some());
        assert!(coarse_projection(&Tensor::zeros([4, 2, 7, 9]), &conv)?.is_none());
        assert!(coarse_projection(&grid.to_dtype(DType::F16)?, &conv)?.is_none());
        assert!(coarse_projection(&Tensor::zeros([0, 2, 8, 8]), &conv)?.is_none());
        for cfg in [
            Conv2dConfig::new(2, 4, 1),
            Conv2dConfig::new(2, 4, 3).stride(2),
            Conv2dConfig::new(2, 4, 3).padding(0),
            Conv2dConfig::new(2, 4, 3).dilation(2),
            Conv2dConfig::new(2, 4, 3).groups(2),
        ] {
            assert!(coarse_projection(&grid, &Conv2d::new(cfg, &mut rng))?.is_none());
        }
        // Each sample would fit separately. The bound applies to the complete batch.
        let large = Tensor::zeros([1, 2, 1, 1]).broadcast_to([3, 2, 512, 512])?;
        assert!(coarse_projection(&large, &conv)?.is_none());
        Ok(())
    }

    #[test]
    fn impulses_identify_every_kernel_offset_even_at_cropped_corners() -> Result<()> {
        let _guard = folo_core::no_grad();
        // Each output channel selects a different tap. Exact integer arithmetic
        // catches swapped phases and out-of-image contributions independently.
        let mut bank = vec![0.0f32; 81];
        for i in 0..9 {
            bank[10 * i] = 1.0;
        }
        let k = Tensor::from_vec(bank, [9, 1, 3, 3])?;
        let x = Tensor::from_slice(&[1.0f32, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0, 5.0], [1, 1, 3, 3])?;
        let want = x.upsample_nearest2d(2)?.conv2d(&k, None, 1, 1, 1, 1)?;
        assert_close(&project_and_sum(&x, &k, None)?, &want, 0.0, 0.0, "impulse");
        Ok(())
    }

    #[test]
    fn matches_resize_conv_on_strided_batches() -> Result<()> {
        let _guard = folo_core::no_grad();
        let mut rng = Rng::seed(2316);
        for bias in [false, true] {
            let conv = Conv2d::new(Conv2dConfig::new(7, 5, 3).bias(bias), &mut rng);
            let x = Tensor::randn([2, 7, 17, 11], 0.0, 0.5, &mut rng).slice(2, 0, 17, 2)?;
            let y = coarse_projection(&x, &conv)?.expect("coarse route");
            let reference = x.conv2d_up2x(&conv.weight, conv.bias.as_ref())?;
            assert_eq!(y.dims(), [2, 5, 18, 22]);
            assert_close(&y, &reference, 2e-6, 2e-6, "forward");
        }
        Ok(())
    }
}
