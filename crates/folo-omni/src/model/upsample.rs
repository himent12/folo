//! Dispatch Omni's decoder and future pyramid to the shared CPU resize convolution.

use folo_core::{Result, Tensor};
use folo_nn::Conv2d;

pub(super) fn coarse_projection(x: &Tensor, conv: &Conv2d) -> Result<Option<Tensor>> {
    let cfg = conv.config();
    if (cfg.kernel, cfg.stride, cfg.padding, cfg.dilation, cfg.groups) != (3, 1, 1, 1, 1)
        || conv.weight.dims() != [cfg.out_channels, cfg.in_channels, 3, 3]
    {
        return Ok(None);
    }
    folo_core::cpu::try_project_up2x(x, &conv.weight, conv.bias.as_ref())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::assert_close;
    use folo_core::{DType, rng::Rng};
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
        let mut sites = vec![0f32; 64];
        for (i, pos) in [0, 7, 27, 56, 63].into_iter().enumerate() {
            sites[pos] = (i + 1) as f32;
        }
        let x = Tensor::from_vec(sites, [1, 1, 8, 8])?;
        let want = x.upsample_nearest2d(2)?.conv2d(&k, None, 1, 1, 1, 1)?;
        assert_close(&folo_core::cpu::try_project_up2x(&x, &k, None)?.unwrap(), &want, 0.0, 0.0, "impulse");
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
