//! Native F32 inference for the AdaGN blocks repeated at every flow evaluation.

use folo_core::{DType, NormAct, Tensor, is_grad_enabled};
use folo_nn::{Conv2d, Forward, GroupNorm};
use folo_world::AdaGnResBlock;
use rayon::prelude::*;

use super::ops::match_dtype;
use crate::error::Result;

pub(super) fn eligible(x: &Tensor) -> bool {
    x.device().is_cpu() && x.dtype() == DType::F32 && x.numel() >= 16 * 1024 && !is_grad_enabled()
}

// Only use the inference dispatch on a conservative subset of the core's
// F(4x4) geometries. F(2x2) lacks the overflow fallback for transformed weights.
fn conv3(conv: &Conv2d, x: &Tensor, tiled: bool) -> Result<Tensor> {
    let cfg = conv.config();
    if tiled && (32..=1024).contains(&cfg.in_channels) && (64..=1024).contains(&cfg.out_channels) {
        Ok(x.conv2d_act(&conv.weight, conv.bias.as_ref(), &cfg.params(), None)?)
    } else {
        Ok(conv.forward(x)?)
    }
}

pub(super) fn residual(block: &AdaGnResBlock, x: &Tensor, cond: &Tensor) -> Result<Tensor> {
    debug_assert!(eligible(x));
    let (_, _, h, w) = x.dims4()?;
    let tiled = h >= 24 && w >= 24 && h * w >= 1024;
    let hidden = conv3(&block.conv1, &gelu(&block.norm1, x, None)?, tiled)?;
    let (scale, shift) = block.film.project(cond)?;
    let hidden = gelu(&block.norm2, &hidden, Some((&scale, &shift)))?;
    let skip = match &block.skip {
        Some(proj) => proj.forward(x)?,
        None => x.clone(),
    };
    let y = conv3(&block.conv2, &hidden, tiled)?;
    // Only the fresh convolution output is writable. The input may also
    // be in the skip stack or be shared by another branch of the rollout.
    y.add_assign(&match_dtype(&skip, y.dtype())?)?;
    Ok(y)
}

/// Apply the channel affine and sample-specific FiLM together on the freshly
/// normalized planes. Keep all four operations in order, including both biases.
pub(super) fn gelu(norm: &GroupNorm, x: &Tensor, film: Option<(&Tensor, &Tensor)>) -> Result<Tensor> {
    let (n, c, h, w) = x.dims4()?;
    let valid = |t: &Tensor| t.device().is_cpu() && t.dtype() == DType::F32;
    if eligible(x)
        && c == norm.num_channels()
        && let (Some(gamma), Some(beta)) = (&norm.weight, &norm.bias)
        && [gamma, beta].into_iter().all(|p| valid(p) && p.dims() == [c])
        && film.is_none_or(|(s, t)| [s, t].into_iter().all(|p| valid(p) && p.dims() == [n, c]))
    {
        let y = x.group_norm(norm.num_groups(), None, None, norm.epsilon() as f32)?;
        // FiLM returns two strided views of one projection. Gather only the
        // small coefficient vectors, once, before parallelizing over planes.
        let gamma = gamma.to_vec::<f32>()?;
        let beta = beta.to_vec::<f32>()?;
        let film = match film {
            Some((s, t)) => Some((s.to_vec::<f32>()?, t.to_vec::<f32>()?)),
            None => None,
        };
        y.update_f32(|values| {
            values.par_chunks_mut(h * w).enumerate().for_each(|(i, plane)| {
                let (g, b) = (gamma[i % c], beta[i % c]);
                if let Some((scale, shift)) = &film {
                    let (a, d) = (1.0 + scale[i], shift[i]);
                    for v in plane {
                        *v = (*v * g + b) * a + d;
                    }
                } else {
                    for v in plane {
                        *v = *v * g + b;
                    }
                }
            });
        })?;
        return Ok(y.gelu()?);
    }
    Ok(norm.forward_film_act(x, film.map(|(s, _)| s), film.map(|(_, t)| t), NormAct::Gelu)?)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use folo_core::{no_grad, rng::Rng};
    use folo_nn::Module;

    use super::*;
    use crate::model::ops::run_adagn_res_block;
    use crate::test_util::assert_close;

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
            let want = block.forward(&x, &cond)?;
            let got = run_adagn_res_block(&block, &x, &cond, false)?;
            assert!(got.to_vec::<f32>()?.iter().all(|v| v.is_finite()));
            assert_close(&got, &want, 5e-5, 1e-5, "overflow fallback");
        }
        Ok(())
    }

    #[test]
    fn preserves_affine_order_for_strided_film_and_distinct_samples() -> Result<()> {
        let mut rng = Rng::seed(264);
        let x = Tensor::randn([2, 16, 19, 29], 0., 1., &mut rng).transpose(2, 3)?;
        assert!(!eligible(&x));
        let _ng = no_grad();
        assert!(eligible(&x));
        assert!(!eligible(&x.to_dtype(DType::F16)?));
        assert!(!eligible(&x.narrow(0, 0, 1)?));
        let norm = GroupNorm::from_tensors(
            4,
            16,
            Some(Tensor::randn([16], 1., 0.4, &mut rng)),
            Some(Tensor::randn([16], 0., 0.2, &mut rng)),
            1e-4,
        )?;
        let p = Tensor::randn([2, 32], 0., 0.3, &mut rng);
        let (s, t) = (p.narrow(1, 0, 16)?, p.narrow(1, 16, 16)?);
        let want = norm.forward_film_act(&x, Some(&s), Some(&t), NormAct::Gelu)?;
        assert_close(&gelu(&norm, &x, Some((&s, &t)))?, &want, 0., 0., "FiLM");
        let plain = GroupNorm::new(4, 16)?.affine(false);
        for layer in [&norm, &plain] {
            let want = layer.forward_act(&x, NormAct::Gelu)?;
            assert_close(&gelu(layer, &x, None)?, &want, 0., 0., "without FiLM");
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
            let got = run_adagn_res_block(&block, &small, &cond, false)?;
            assert_close(&got, &block.forward(&small, &cond)?, 0., 0., "direct products");
            let x = Tensor::randn([1, input_channels, 29, 37], 0., 0.5, &mut rng);
            let before = x.to_vec::<f32>()?;
            for _ in 0..2 {
                let cond = Tensor::randn([1, 16], 0., 0.5, &mut rng);
                let want = block.forward(&x, &cond)?;
                let got = run_adagn_res_block(&block, &x, &cond, false)?;
                assert_close(&got, &want, 5e-5, 1e-5, "AdaGN");
                assert_eq!(x.to_vec::<f32>()?, before);
            }
        }
        Ok(())
    }
}
