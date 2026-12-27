//! Final weight and BatchNorm fold for WS-QARep. Training still uses the differentiable tensor operations.

use folo_core::{Tensor, no_grad};
use folo_nn::{Result, fuse_conv_bn};

use super::WsQARepConv3x3;

pub(super) fn fold(layer: &WsQARepConv3x3) -> Result<(Tensor, Tensor)> {
    let w_eff = {
        let _g = no_grad();
        #[cfg(not(target_arch = "wasm32"))]
        if let Some((weight, bias)) = fold_cpu(layer) {
            let (co, ci) = (layer.out_channels, layer.in_channels);
            return Ok((Tensor::from_vec(weight, [co, ci, 3, 3])?, Tensor::from_vec(bias, [co])?));
        }
        layer.effective_weight()?
    };
    let bn = layer.bn.as_ref().expect("unfused WsQARepConv3x3 has bn");
    let dtype = w_eff.dtype();
    let (w, b) = fuse_conv_bn(&w_eff, None, &bn.weight, &bn.bias, &bn.running_mean, &bn.running_var, bn.eps)?;
    Ok((w.to_dtype(dtype)?, b.to_dtype(dtype)?))
}

/// Write each CPU F32 kernel once, without padded branches, a dense identity or an intermediate W_eff.
#[cfg(not(target_arch = "wasm32"))]
fn fold_cpu(layer: &WsQARepConv3x3) -> Option<(Vec<f32>, Vec<f32>)> {
    use folo_core::{CpuStorage, Storage, cpu::take_buffer};

    let (br, bn) = (layer.branches.as_ref()?, layer.bn.as_ref()?);
    let (co, ci) = (layer.out_channels, layer.in_channels);
    if !br.w3x3.device().is_cpu()
        || br.w3x3.dims() != [co, ci, 3, 3]
        || br.w3x3.layout().contiguous_range().is_none()
        || co == 0
        || ci == 0
        || (br.gamma_id.is_some() && co != ci)
    {
        return None;
    }
    let mut inputs = Vec::with_capacity(9);
    inputs.extend([&br.w3x3, &br.w1x3, &br.w3x1, &br.w1x1]);
    inputs.extend([&bn.weight, &bn.bias, &bn.running_mean, &bn.running_var]);
    inputs.extend(br.gamma_id.as_ref());

    // Poisoning a reused buffer can run Rayon tasks. Allocate before taking
    // any read guards, so a queued writer can run on this worker.
    let mut weight = take_buffer(br.w3x3.numel());
    let mut bias = take_buffer(co);
    // One read lock per storage, including when two branches are views of the same weights.
    Tensor::try_with_views(&inputs, |views| {
        let mut views = views.iter();
        let mut next = |dims: &[usize]| {
            let view = views.next()?;
            let Storage::Cpu(CpuStorage::F32(data)) = view.storage else { return None };
            if view.layout.dims() != dims {
                return None;
            }
            data.get(view.layout.contiguous_range()?)
        };
        let w3x3 = next(&[co, ci, 3, 3])?.as_chunks::<9>().0;
        let w1x3 = next(&[co, ci, 1, 3])?.as_chunks::<3>().0;
        let w3x1 = next(&[co, ci, 3, 1])?.as_chunks::<3>().0;
        let w1x1 = next(&[co, ci, 1, 1])?;
        let (gamma, beta, mean, var) = (next(&[co])?, next(&[co])?, next(&[co])?, next(&[co])?);
        let identity = if br.gamma_id.is_some() { Some(next(&[co])?) } else { None };

        let out = weight.as_chunks_mut::<9>().0;
        for o in 0..co {
            // Match fuse_conv_bn's division, rounding and bias order.
            let k = gamma[o] / (var[o] + bn.eps as f32).sqrt();
            bias[o] = beta[o] - mean[o] * k;
            for i in 0..ci {
                let j = o * ci + i;
                let a = w3x3[j];
                let [left, h, right] = w1x3[j];
                let [top, v, bottom] = w3x1[j];
                let mut center = a[4] + h + v + w1x1[j];
                if let Some(id) = identity {
                    // Off diagonal, even gamma * 0 matters for signed zero and non-finite gamma.
                    center += id[o] * f32::from(o == i);
                }
                // Every non-center tap gets a padded +0 after its last contribution, turning -0 into +0.
                out[j] = [
                    a[0] + 0.0,
                    a[1] + 0.0 + top + 0.0,
                    a[2] + 0.0,
                    a[3] + left + 0.0,
                    center,
                    a[5] + right + 0.0,
                    a[6] + 0.0,
                    a[7] + 0.0 + bottom + 0.0,
                    a[8] + 0.0,
                ]
                .map(|value| value * k);
            }
        }
        Some((weight, bias))
    })?
}
