//! Exact function-preserving Floor Conv+BN Gauge Normalization for transfer learning and continuations.

use folo_core::{DType, Tensor, no_grad};
use folo_nn::{ConvBnAct, Module};

use crate::error::Result;

/// Canonical per-output-channel Kaiming L2 floor (`√2`).
pub const GAUGE_TARGET_NORM: f32 = std::f32::consts::SQRT_2;
const MIN_LIVE_NORM: f32 = 1e-4;
const MAX_ALPHA: f32 = 4.0;

/// Summary of [`apply_floor_gauge_norm`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GaugeNormReport {
    /// Unfused bias-free `ConvBnAct` layers visited.
    pub layers_visited: usize,
    /// Layers that had at least one channel rescaled upward.
    pub layers_rescaled: usize,
    /// Output channels rescaled upward (`α_c > 1.0`).
    pub channels_rescaled: usize,
    /// Total output channels inspected.
    pub total_channels: usize,
}

/// Apply exact function-preserving Floor Conv+BN Gauge Normalization in place to every unfused, bias-free
/// [`ConvBnAct`] inside `model`.
pub fn apply_floor_gauge_norm(model: &dyn Module) -> Result<GaugeNormReport> {
    let _g = no_grad();
    let (mut report, mut err) = (GaugeNormReport::default(), None);
    let mut visit = |m: &dyn Module| {
        if err.is_some() {
            return;
        }
        let Some(block) = (m as &dyn std::any::Any).downcast_ref::<ConvBnAct>() else { return };
        let Some(bn) = &block.bn else { return };
        if block.conv.bias.is_some()
            || [block.conv.weight.dtype(), bn.running_mean.dtype(), bn.running_var.dtype()] != [DType::F32; 3]
        {
            return;
        }
        match rescale_conv_bn(&block.conv.weight, &bn.running_mean, &bn.running_var, bn.eps as f32) {
            Ok((rescaled, total)) => {
                report.layers_visited += 1;
                report.layers_rescaled += usize::from(rescaled > 0);
                report.channels_rescaled += rescaled;
                report.total_channels += total;
            }
            Err(e) => err = Some(e),
        }
    };
    visit(model);
    model.for_each_module(&mut |_, m| visit(m));
    err.map_or(Ok(report), Err)
}

fn rescale_conv_bn(
    weight: &Tensor,
    running_mean: &Tensor,
    running_var: &Tensor,
    eps: f32,
) -> Result<(usize, usize)> {
    let dims = weight.dims();
    if dims.len() != 4 || dims[0] == 0 {
        return Ok((0, 0));
    }
    let (c_out, fan, dev) = (dims[0], weight.numel() / dims[0], weight.device());
    let (mut w, mut mu, mut var) = if running_mean.device() == dev
        && running_var.device() == dev
        && let Some(ctx) = folo_gpu::context_for(dev)
    {
        let mut host = folo_gpu::download_many(&ctx, &[weight, running_mean, running_var])?;
        let var = host.pop().expect("running_var").to_vec::<f32>()?;
        let mu = host.pop().expect("running_mean").to_vec::<f32>()?;
        (host.pop().expect("weight").to_vec::<f32>()?, mu, var)
    } else {
        (weight.to_vec::<f32>()?, running_mean.to_vec::<f32>()?, running_var.to_vec::<f32>()?)
    };
    if mu.len() != c_out || var.len() != c_out {
        return Ok((0, c_out));
    }
    let mut rescaled = 0usize;
    for c in 0..c_out {
        let row = &mut w[c * fan..(c + 1) * fan];
        let norm = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt() as f32;
        if norm <= MIN_LIVE_NORM || norm >= GAUGE_TARGET_NORM {
            continue;
        }
        let alpha = (GAUGE_TARGET_NORM / norm).clamp(1.0, MAX_ALPHA);
        if alpha <= 1.0 {
            continue;
        }
        row.iter_mut().for_each(|v| *v *= alpha);
        mu[c] *= alpha;
        let a2 = f64::from(alpha) * f64::from(alpha);
        var[c] = ((a2 * (f64::from(var[c]) + f64::from(eps)) - f64::from(eps)) as f32).max(0.0);
        rescaled += 1;
    }
    if rescaled > 0 {
        let w_t = Tensor::from_vec(w, weight.shape())?.to_device(dev)?;
        let mu_t = Tensor::from_vec(mu, running_mean.shape())?.to_device(dev)?;
        let var_t = Tensor::from_vec(var, running_var.shape())?.to_device(dev)?;
        for (src, dst) in [(&w_t, weight), (&mu_t, running_mean), (&var_t, running_var)] {
            dst.copy_from(src)?;
        }
    }
    Ok((rescaled, c_out))
}
