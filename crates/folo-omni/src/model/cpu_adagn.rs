//! Exercise CPU inference through Omni's shared World blocks, including
//! repeats with different FiLM coefficients and shared encoder skips.

use crate::error::Result;
use crate::model::ops::run_adagn_res_block;
use crate::test_util::assert_close;
use folo_core::{Tensor, no_grad, rng::Rng, with_grad};
use folo_nn::Module;
use folo_world::AdaGnResBlock;
use std::sync::Arc;

#[test]
fn overflowing_filter_transforms_fall_back_to_direct_products() -> Result<()> {
    let _ng = no_grad();
    let mut rng = Rng::seed(2316);
    let block = Arc::new(AdaGnResBlock::new(64, 64, 16, 8, &mut rng)?);
    let weight = &block.conv1.weight;
    weight.copy_from(&Tensor::from_vec(vec![2e38; weight.numel()], weight.dims())?)?;
    let cond = Tensor::zeros([1, 16]);
    // A zero input times finite weights must stay finite, even if a
    // transformed filter coefficient cannot be represented in f32.
    for (h, w) in [(16, 64), (32, 32)] {
        let x = Tensor::zeros([1, 64, h, w]);
        let want = with_grad(|| block.forward(&x, &cond))?;
        let got = run_adagn_res_block(&block, &x, &cond, false)?;
        assert!(got.to_vec::<f32>()?.iter().all(|v| v.is_finite()));
        assert_close(&got, &want, 5e-5, 1e-5, "overflow fallback");
    }
    Ok(())
}

#[test]
fn repeated_blocks_match_direct_convolution_and_leave_skip_intact() -> Result<()> {
    let _ng = no_grad();
    let mut rng = Rng::seed(2316);
    // Identity and projected skips, including a partial 4x4 boundary tile.
    for input_channels in [64, 128] {
        let block = Arc::new(AdaGnResBlock::new(input_channels, 64, 16, 8, &mut rng)?);
        for (_, p) in block.film.named_parameters() {
            p.copy_from(&Tensor::randn(p.dims(), 0., 0.05, &mut rng))?;
        }
        let small = Tensor::randn([1, input_channels, 16, 16], 0., 0.5, &mut rng);
        let cond = Tensor::randn([1, 16], 0., 0.5, &mut rng);
        let small_before = small.to_vec::<f32>()?;
        let got = run_adagn_res_block(&block, &small, &cond, false)?;
        assert_eq!(small.to_vec::<f32>()?, small_before);
        assert_close(&got, &with_grad(|| block.forward(&small, &cond))?, 0., 0., "direct products");
        let x = Tensor::randn([1, input_channels, 29, 37], 0., 0.5, &mut rng);
        let before = x.to_vec::<f32>()?;
        for _ in 0..2 {
            let cond = Tensor::randn([1, 16], 0., 0.5, &mut rng);
            let want = with_grad(|| block.forward(&x, &cond))?;
            let got = run_adagn_res_block(&block, &x, &cond, false)?;
            assert_close(&got, &want, 5e-5, 1e-5, "AdaGN");
            assert_eq!(x.to_vec::<f32>()?, before);
        }
    }
    Ok(())
}
