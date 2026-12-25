//! Exact function-preserving Floor Conv+BN Gauge Normalization for transfer learning and continuations.
//!
//! Visits both unfused, bias-free `F32` [`ConvBnAct`] layers (FOLO v1 and v2) and unfused `F32`
//! [`WsQARepConv3x3`] multi-branch blocks (`w3x3 + pad(w1x3) + pad(w3x1) + pad(w1x1) + diag(gamma_id)`
//! before shared post-sum BatchNorm in FOLO v2).

use folo_core::{DType, Device, Tensor, no_grad};
use folo_nn::{ConvBnAct, Module};

use crate::error::Result;
use crate::model::v2::WsQARepConv3x3;

/// Canonical per-output-channel Kaiming L2 floor (`√2`).
pub const GAUGE_TARGET_NORM: f32 = std::f32::consts::SQRT_2;
const MIN_LIVE_NORM: f32 = 1e-4;
const MAX_ALPHA: f32 = 4.0;
/// Soft per-submission byte target for GPU `download_many` batching (keeps small/medium models to 1–6 syncs).
/// A single oversized layer (e.g. legacy `spec: 2` `folo2-x` 640→640 ≈ 25 MiB) flushes any prior batch and
/// downloads solo in one `download_many` submission rather than introducing extra GPU syncs, well within
/// `wgpu` limits.
const MAX_GPU_DOWNLOAD_BYTES: usize = 16 * 1024 * 1024;

/// Summary of [`apply_floor_gauge_norm`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GaugeNormReport {
    /// Total unfused bias-free `ConvBnAct` and `WsQARepConv3x3` layers visited.
    pub layers_visited: usize,
    /// Total layers that had at least one channel rescaled upward.
    pub layers_rescaled: usize,
    /// Output channels rescaled upward (`α_c > 1.0`).
    pub channels_rescaled: usize,
    /// Total output channels inspected.
    pub total_channels: usize,
    /// Unfused `WsQARepConv3x3` layers visited (included in `layers_visited`).
    pub rep_layers_visited: usize,
    /// Unfused `WsQARepConv3x3` layers with at least one channel rescaled upward (included in `layers_rescaled`).
    pub rep_layers_rescaled: usize,
}

impl GaugeNormReport {
    fn record(&mut self, is_rep: bool, rescaled: usize, total: usize) {
        self.layers_visited += 1;
        self.layers_rescaled += usize::from(rescaled > 0);
        self.channels_rescaled += rescaled;
        self.total_channels += total;
        if is_rep {
            self.rep_layers_visited += 1;
            self.rep_layers_rescaled += usize::from(rescaled > 0);
        }
    }
}

enum GaugeLayer {
    ConvBn {
        weight: Tensor,
        running_mean: Tensor,
        running_var: Tensor,
        eps: f32,
    },
    WsQARep {
        w3x3: Tensor,
        w1x3: Tensor,
        w3x1: Tensor,
        w1x1: Tensor,
        gamma_id: Option<Tensor>,
        running_mean: Tensor,
        running_var: Tensor,
        eps: f32,
        c_out: usize,
        c_in: usize,
    },
}

impl GaugeLayer {
    fn is_rep(&self) -> bool {
        matches!(self, Self::WsQARep { .. })
    }

    fn tensor_count(&self) -> usize {
        match self {
            Self::ConvBn { .. } => 3,
            Self::WsQARep { gamma_id, .. } => 6 + usize::from(gamma_id.is_some()),
        }
    }

    fn push_tensors<'a>(&'a self, out: &mut Vec<&'a Tensor>) {
        match self {
            Self::ConvBn { weight, running_mean, running_var, .. } => {
                out.extend([weight, running_mean, running_var]);
            }
            Self::WsQARep { w3x3, w1x3, w3x1, w1x1, gamma_id, running_mean, running_var, .. } => {
                out.extend([w3x3, w1x3, w3x1, w1x1]);
                if let Some(g) = gamma_id {
                    out.push(g);
                }
                out.extend([running_mean, running_var]);
            }
        }
    }

    fn uniform_gpu_device(&self) -> Option<Device> {
        let mut refs = Vec::with_capacity(self.tensor_count());
        self.push_tensors(&mut refs);
        let dev = refs.first()?.device();
        if dev.is_cpu() || !refs.iter().all(|t| t.device() == dev) || folo_gpu::context_for(dev).is_none() {
            return None;
        }
        Some(dev)
    }

    fn total_bytes(&self) -> usize {
        let mut refs = Vec::with_capacity(self.tensor_count());
        self.push_tensors(&mut refs);
        refs.iter().map(|t| t.numel().saturating_mul(std::mem::size_of::<f32>())).sum()
    }
}

/// Apply exact function-preserving Floor Conv+BN Gauge Normalization in place to every unfused, bias-free
/// `F32` [`ConvBnAct`] and unfused `F32` [`WsQARepConv3x3`] inside `model`.
///
/// For each `WsQARepConv3x3`, computes each output channel's equivalent folded `3×3` filter norm
/// `‖W_eff[c]‖₂` across `w3x3`, padded `w1x3`, padded `w3x1`, padded `w1x1`, and optional diagonal
/// `gamma_id[c]`. Whenever `1e-4 < ‖W_eff[c]‖₂ < √2`, all active linear branches for channel `c`
/// (including `gamma_id[c]`) and `bn.running_mean[c]` are scaled by `α = clamp(√2 / norm, 1, 4)` while
/// `bn.running_var[c]` becomes `(α² · (var + ε) − ε).max(0)`, preserving `eval()` outputs and `fuse()`
/// weights identically.
pub fn apply_floor_gauge_norm(model: &dyn Module) -> Result<GaugeNormReport> {
    let _g = no_grad();
    let mut layers = Vec::new();
    let mut collect = |m: &dyn Module| {
        if let Some(layer) = extract_layer(m) {
            layers.push(layer);
        }
    };
    collect(model);
    model.for_each_module(&mut |_, m| collect(m));

    let mut report = GaugeNormReport::default();
    let mut gpu_dev: Option<Device> = None;
    let mut gpu_batch: Vec<GaugeLayer> = Vec::new();
    let mut gpu_bytes = 0usize;

    for layer in layers {
        if let Some(dev) = layer.uniform_gpu_device() {
            let bytes = layer.total_bytes();
            let switch_dev = gpu_dev.is_some_and(|d| d != dev);
            let over_budget =
                !gpu_batch.is_empty() && gpu_bytes.saturating_add(bytes) > MAX_GPU_DOWNLOAD_BYTES;
            if switch_dev || over_budget {
                flush_gpu_batch(gpu_dev.expect("pending gpu dev"), &mut gpu_batch, &mut report)?;
                gpu_bytes = 0;
            }
            gpu_dev = Some(dev);
            gpu_bytes = gpu_bytes.saturating_add(bytes);
            gpu_batch.push(layer);
        } else {
            if let Some(dev) = gpu_dev.take() {
                flush_gpu_batch(dev, &mut gpu_batch, &mut report)?;
                gpu_bytes = 0;
            }
            let (rescaled, total) = apply_layer_direct(&layer)?;
            report.record(layer.is_rep(), rescaled, total);
        }
    }
    if let Some(dev) = gpu_dev {
        flush_gpu_batch(dev, &mut gpu_batch, &mut report)?;
    }
    Ok(report)
}

fn extract_layer(m: &dyn Module) -> Option<GaugeLayer> {
    let any = m as &dyn std::any::Any;
    if let Some(block) = any.downcast_ref::<ConvBnAct>() {
        let bn = block.bn.as_ref()?;
        if block.conv.bias.is_some()
            || [block.conv.weight.dtype(), bn.running_mean.dtype(), bn.running_var.dtype()] != [DType::F32; 3]
        {
            return None;
        }
        return Some(GaugeLayer::ConvBn {
            weight: block.conv.weight.clone(),
            running_mean: bn.running_mean.clone(),
            running_var: bn.running_var.clone(),
            eps: bn.eps as f32,
        });
    }
    if let Some(block) = any.downcast_ref::<WsQARepConv3x3>() {
        if block.is_fused() {
            return None;
        }
        let (branches, bn) = (block.branches.as_ref()?, block.bn.as_ref()?);
        let dtypes_ok = [
            branches.w3x3.dtype(),
            branches.w1x3.dtype(),
            branches.w3x1.dtype(),
            branches.w1x1.dtype(),
            bn.running_mean.dtype(),
            bn.running_var.dtype(),
        ] == [DType::F32; 6]
            && branches.gamma_id.as_ref().is_none_or(|g| g.dtype() == DType::F32);
        if !dtypes_ok {
            return None;
        }
        let dims = branches.w3x3.dims();
        if dims.len() != 4 || dims[2] != 3 || dims[3] != 3 || dims[0] == 0 || dims[1] == 0 {
            return None;
        }
        let (c_out, c_in) = (dims[0], dims[1]);
        if c_out != block.out_channels
            || c_in != block.in_channels
            || branches.w1x3.dims() != [c_out, c_in, 1, 3]
            || branches.w3x1.dims() != [c_out, c_in, 3, 1]
            || branches.w1x1.dims() != [c_out, c_in, 1, 1]
            || bn.running_mean.dims() != [c_out]
            || bn.running_var.dims() != [c_out]
            || branches.gamma_id.as_ref().is_some_and(|g| c_in != c_out || g.dims() != [c_out])
        {
            return None;
        }
        return Some(GaugeLayer::WsQARep {
            w3x3: branches.w3x3.clone(),
            w1x3: branches.w1x3.clone(),
            w3x1: branches.w3x1.clone(),
            w1x1: branches.w1x1.clone(),
            gamma_id: branches.gamma_id.clone(),
            running_mean: bn.running_mean.clone(),
            running_var: bn.running_var.clone(),
            eps: bn.eps as f32,
            c_out,
            c_in,
        });
    }
    None
}

fn flush_gpu_batch(dev: Device, batch: &mut Vec<GaugeLayer>, report: &mut GaugeNormReport) -> Result<()> {
    if batch.is_empty() {
        return Ok(());
    }
    let ctx = folo_gpu::context_for(dev).expect("gpu batch device has context");
    let mut refs: Vec<&Tensor> = Vec::with_capacity(batch.iter().map(GaugeLayer::tensor_count).sum());
    for layer in batch.iter() {
        layer.push_tensors(&mut refs);
    }
    let mut downloaded = folo_gpu::download_many(&ctx, &refs)?.into_iter();
    for layer in batch.drain(..) {
        let mut next =
            || -> Result<Vec<f32>> { Ok(downloaded.next().expect("downloaded tensor").to_vec::<f32>()?) };
        let (rescaled, total) = apply_layer_with(&layer, &mut next)?;
        report.record(layer.is_rep(), rescaled, total);
    }
    Ok(())
}

fn apply_layer_direct(layer: &GaugeLayer) -> Result<(usize, usize)> {
    let mut refs = Vec::with_capacity(layer.tensor_count());
    layer.push_tensors(&mut refs);
    let mut iter = refs.into_iter();
    let mut next = || -> Result<Vec<f32>> { Ok(iter.next().expect("layer tensor").to_vec::<f32>()?) };
    apply_layer_with(layer, &mut next)
}

fn apply_layer_with(
    layer: &GaugeLayer,
    next: &mut impl FnMut() -> Result<Vec<f32>>,
) -> Result<(usize, usize)> {
    match layer {
        GaugeLayer::ConvBn { weight, running_mean, running_var, eps } => {
            let (w, mu, var) = (next()?, next()?, next()?);
            rescale_conv_bn_host(weight, running_mean, running_var, *eps, w, mu, var)
        }
        GaugeLayer::WsQARep {
            w3x3,
            w1x3,
            w3x1,
            w1x1,
            gamma_id,
            running_mean,
            running_var,
            eps,
            c_out,
            c_in,
        } => {
            let (v33, v13, v31, v11) = (next()?, next()?, next()?, next()?);
            let vg = gamma_id.is_some().then(&mut *next).transpose()?;
            let (mu, var) = (next()?, next()?);
            rescale_ws_qarep_host(
                w3x3,
                w1x3,
                w3x1,
                w1x1,
                gamma_id.as_ref(),
                running_mean,
                running_var,
                *eps,
                *c_out,
                *c_in,
                v33,
                v13,
                v31,
                v11,
                vg,
                mu,
                var,
            )
        }
    }
}

#[inline]
fn channel_alpha(norm: f32) -> Option<f32> {
    if !(norm > MIN_LIVE_NORM && norm < GAUGE_TARGET_NORM) {
        return None;
    }
    let alpha = (GAUGE_TARGET_NORM / norm).clamp(1.0, MAX_ALPHA);
    (alpha > 1.0).then_some(alpha)
}

#[inline]
fn try_rescale_bn_channel(mu: f32, var: f32, alpha: f32, eps: f32) -> Option<(f32, f32)> {
    if !mu.is_finite() || !var.is_finite() || var < 0.0 || !eps.is_finite() {
        return None;
    }
    let new_mu = mu * alpha;
    let a2 = f64::from(alpha) * f64::from(alpha);
    let new_var = (a2 * (f64::from(var) + f64::from(eps)) - f64::from(eps)) as f32;
    if !new_mu.is_finite() || !new_var.is_finite() {
        return None;
    }
    Some((new_mu, new_var.max(0.0)))
}

fn write_back_f32(dst: &Tensor, data: Vec<f32>) -> Result<()> {
    let src = Tensor::from_vec(data, dst.shape())?.to_device(dst.device())?;
    dst.copy_from(&src)?;
    Ok(())
}

fn rescale_conv_bn_host(
    weight: &Tensor,
    running_mean: &Tensor,
    running_var: &Tensor,
    eps: f32,
    mut w: Vec<f32>,
    mut mu: Vec<f32>,
    mut var: Vec<f32>,
) -> Result<(usize, usize)> {
    let dims = weight.dims();
    if dims.len() != 4 || dims[0] == 0 {
        return Ok((0, 0));
    }
    let (c_out, fan) = (dims[0], weight.numel() / dims[0]);
    if mu.len() != c_out || var.len() != c_out {
        return Ok((0, c_out));
    }
    let mut rescaled = 0usize;
    for c in 0..c_out {
        let row = &mut w[c * fan..(c + 1) * fan];
        let norm = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt() as f32;
        let Some(alpha) = channel_alpha(norm) else { continue };
        let Some((new_mu, new_var)) = try_rescale_bn_channel(mu[c], var[c], alpha, eps) else { continue };
        row.iter_mut().for_each(|v| *v *= alpha);
        (mu[c], var[c]) = (new_mu, new_var);
        rescaled += 1;
    }
    if rescaled > 0 {
        write_back_f32(weight, w)?;
        write_back_f32(running_mean, mu)?;
        write_back_f32(running_var, var)?;
    }
    Ok((rescaled, c_out))
}

#[allow(clippy::too_many_arguments)]
fn rescale_ws_qarep_host(
    w3x3_t: &Tensor,
    w1x3_t: &Tensor,
    w3x1_t: &Tensor,
    w1x1_t: &Tensor,
    gamma_id_t: Option<&Tensor>,
    running_mean: &Tensor,
    running_var: &Tensor,
    eps: f32,
    c_out: usize,
    c_in: usize,
    mut w3x3: Vec<f32>,
    mut w1x3: Vec<f32>,
    mut w3x1: Vec<f32>,
    mut w1x1: Vec<f32>,
    mut gamma_id: Option<Vec<f32>>,
    mut mu: Vec<f32>,
    mut var: Vec<f32>,
) -> Result<(usize, usize)> {
    let mut rescaled = 0usize;
    for c in 0..c_out {
        let gamma_c = gamma_id.as_ref().map_or(0.0, |g| f64::from(g[c]));
        let base_c = c * c_in;
        let mut sum_sq = 0.0f64;
        for ci in 0..c_in {
            let b11 = base_c + ci;
            let b33 = b11 * 9;
            let b13 = b11 * 3;
            let id = if ci == c { gamma_c } else { 0.0 };
            // Exact equivalent 3x3 filter matching WsQARepConv3x3::effective_weight():
            // W_eff = w3x3 + pad(w1x3) + pad(w3x1) + pad(w1x1) + diag_3x3(gamma_id).
            let k = [
                f64::from(w3x3[b33]),
                f64::from(w3x3[b33 + 1]) + f64::from(w3x1[b13]),
                f64::from(w3x3[b33 + 2]),
                f64::from(w3x3[b33 + 3]) + f64::from(w1x3[b13]),
                f64::from(w3x3[b33 + 4])
                    + f64::from(w1x3[b13 + 1])
                    + f64::from(w3x1[b13 + 1])
                    + f64::from(w1x1[b11])
                    + id,
                f64::from(w3x3[b33 + 5]) + f64::from(w1x3[b13 + 2]),
                f64::from(w3x3[b33 + 6]),
                f64::from(w3x3[b33 + 7]) + f64::from(w3x1[b13 + 2]),
                f64::from(w3x3[b33 + 8]),
            ];
            for v in k {
                sum_sq += v * v;
            }
        }
        let norm = sum_sq.sqrt() as f32;
        let Some(alpha) = channel_alpha(norm) else { continue };
        let Some((new_mu, new_var)) = try_rescale_bn_channel(mu[c], var[c], alpha, eps) else { continue };
        let r33 = base_c * 9..(base_c + c_in) * 9;
        let r13 = base_c * 3..(base_c + c_in) * 3;
        let r11 = base_c..(base_c + c_in);
        w3x3[r33].iter_mut().for_each(|v| *v *= alpha);
        w1x3[r13.clone()].iter_mut().for_each(|v| *v *= alpha);
        w3x1[r13].iter_mut().for_each(|v| *v *= alpha);
        w1x1[r11].iter_mut().for_each(|v| *v *= alpha);
        if let Some(g) = &mut gamma_id {
            g[c] *= alpha;
        }
        (mu[c], var[c]) = (new_mu, new_var);
        rescaled += 1;
    }
    if rescaled > 0 {
        write_back_f32(w3x3_t, w3x3)?;
        write_back_f32(w1x3_t, w1x3)?;
        write_back_f32(w3x1_t, w3x1)?;
        write_back_f32(w1x1_t, w1x1)?;
        if let (Some(gt), Some(g)) = (gamma_id_t, gamma_id) {
            write_back_f32(gt, g)?;
        }
        write_back_f32(running_mean, mu)?;
        write_back_f32(running_var, var)?;
    }
    Ok((rescaled, c_out))
}

#[cfg(test)]
mod tests {
    use folo_core::rng::Rng;
    use folo_core::{DType, Tensor, no_grad};
    use folo_nn::{Activation, BatchNorm2d, Conv2d, Conv2dConfig, ConvBnAct, Forward, Module};

    use super::*;
    use crate::model::blocks::{Fuse, Init};
    use crate::model::v2::WsQARepConv3x3;

    fn rep_effective_channel_norms(rep: &WsQARepConv3x3) -> Vec<f32> {
        let w = rep.effective_weight().unwrap().to_vec::<f32>().unwrap();
        let c_out = rep.out_channels;
        let fan = w.len() / c_out;
        (0..c_out)
            .map(|c| {
                w[c * fan..(c + 1) * fan].iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt()
                    as f32
            })
            .collect()
    }

    fn clone_rep(src: &WsQARepConv3x3, seed: u64) -> WsQARepConv3x3 {
        let mut rng = Rng::seed(seed);
        let dst =
            WsQARepConv3x3::with_act(src.in_channels, src.out_channels, src.act, &mut Init::new(&mut rng));
        let _g = no_grad();
        for (a, b) in src.named_tensors().iter().zip(dst.named_tensors()) {
            assert_eq!(a.name, b.name);
            b.tensor.copy_from(&a.tensor).unwrap();
        }
        dst
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        assert!(a.iter().chain(b).all(|v| v.is_finite()), "non-finite value in parity comparison");
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
    }

    #[test]
    fn ws_qarep_gauge_norm_preserves_eval_explicit_and_fuse_with_and_without_gamma_id() {
        for &(c_in, c_out, seed) in &[(8usize, 8usize, 101u64), (12, 8, 202)] {
            let mut rng = Rng::seed(seed);
            let mut rep = WsQARepConv3x3::new(c_in, c_out, &mut Init::new(&mut rng));
            rep.eval();
            {
                let _g = no_grad();
                let b = rep.branches.as_ref().unwrap();
                let bn = rep.bn.as_ref().unwrap();
                // Shrink conv branches heavily so channels fall into dead, capped (< √2/4),
                // lifted (√2/4..√2), and healthy (>= √2) regimes.
                for w in [&b.w3x3, &b.w1x3, &b.w3x1, &b.w1x1] {
                    let mut vals = w.to_vec::<f32>().unwrap();
                    let fan = vals.len() / c_out;
                    for c in 0..c_out {
                        let scale = match c {
                            0 => 0.0,  // dead channel (if gamma_id == 0 too)
                            1 => 0.08, // severely shrunken -> hits MAX_ALPHA = 4.0 cap
                            2 | 3 => 0.35,
                            4 => 2.5, // already healthy (>= √2) -> untouched
                            _ => 0.55,
                        };
                        vals[c * fan..(c + 1) * fan].iter_mut().for_each(|v| *v *= scale);
                    }
                    w.copy_from(&Tensor::from_vec(vals, w.shape()).unwrap()).unwrap();
                }
                if let Some(g) = &b.gamma_id {
                    // Mix dead (0.0), tiny positive, negative, healthy (> √2), and moderate gamma_id.
                    let g_vals: Vec<f32> = (0..c_out)
                        .map(|c| match c {
                            0 => 0.0,
                            1 => 0.12,
                            2 => -0.45,
                            3 => 0.30,
                            4 => 1.80,
                            _ => -0.25,
                        })
                        .collect();
                    g.copy_from(&Tensor::from_vec(g_vals, [c_out]).unwrap()).unwrap();
                }
                bn.weight.copy_from(&Tensor::rand_uniform([c_out], 0.4, 1.8, &mut rng)).unwrap();
                bn.bias.copy_from(&Tensor::rand_uniform([c_out], -0.6, 0.6, &mut rng)).unwrap();
                bn.running_mean.copy_from(&Tensor::rand_uniform([c_out], -0.8, 0.8, &mut rng)).unwrap();
                bn.running_var.copy_from(&Tensor::rand_uniform([c_out], 0.05, 1.5, &mut rng)).unwrap();
            }

            let mut rep_before_fuse = clone_rep(&rep, seed + 1);
            rep_before_fuse.eval();
            rep_before_fuse.fuse_().unwrap();

            let x = Tensor::randn([2, c_in, 7, 7], 0.0, 1.0, &mut rng);
            let (y_before, y_exp_before, norms_before) = {
                let _g = no_grad();
                (
                    rep.forward(&x).unwrap().to_vec::<f32>().unwrap(),
                    rep.forward_explicit_branches(&x).unwrap().to_vec::<f32>().unwrap(),
                    rep_effective_channel_norms(&rep),
                )
            };

            let report = apply_floor_gauge_norm(&rep).unwrap();
            assert_eq!(
                (
                    report.layers_visited,
                    report.layers_rescaled,
                    report.rep_layers_visited,
                    report.rep_layers_rescaled,
                    report.total_channels
                ),
                (1, 1, 1, 1, c_out),
                "c_in={c_in} c_out={c_out}"
            );
            assert!(report.channels_rescaled >= 5 && report.channels_rescaled < c_out);

            let (y_after, y_exp_after, norms_after) = {
                let _g = no_grad();
                (
                    rep.forward(&x).unwrap().to_vec::<f32>().unwrap(),
                    rep.forward_explicit_branches(&x).unwrap().to_vec::<f32>().unwrap(),
                    rep_effective_channel_norms(&rep),
                )
            };
            let diff_eval = max_abs_diff(&y_before, &y_after);
            let diff_exp = max_abs_diff(&y_exp_before, &y_exp_after);
            assert!(diff_eval < 1e-5, "c_in={c_in} c_out={c_out}: eval diff {diff_eval:.3e}");
            assert!(diff_exp < 1e-5, "c_in={c_in} c_out={c_out}: explicit diff {diff_exp:.3e}");

            for (c, (&b, &a)) in norms_before.iter().zip(&norms_after).enumerate() {
                let want = if b <= MIN_LIVE_NORM || b >= GAUGE_TARGET_NORM {
                    b
                } else {
                    (b * MAX_ALPHA).min(GAUGE_TARGET_NORM)
                };
                assert!(
                    (a - want).abs() <= 1e-5 * want.max(1.0),
                    "c_in={c_in} c_out={c_out} ch {c}: norm before={b}, after={a}, want={want}"
                );
            }

            // Fusing before vs after gauge norm must produce identical dense 3x3 conv weights & biases.
            rep.fuse_().unwrap();
            let f0 = rep_before_fuse.fused.as_ref().unwrap();
            let f1 = rep.fused.as_ref().unwrap();
            let w_diff =
                max_abs_diff(&f0.weight.to_vec::<f32>().unwrap(), &f1.weight.to_vec::<f32>().unwrap());
            let b_diff = max_abs_diff(
                &f0.bias.as_ref().unwrap().to_vec::<f32>().unwrap(),
                &f1.bias.as_ref().unwrap().to_vec::<f32>().unwrap(),
            );
            assert!(w_diff < 1e-5, "c_in={c_in} c_out={c_out}: fused weight diff {w_diff:.3e}");
            assert!(b_diff < 1e-5, "c_in={c_in} c_out={c_out}: fused bias diff {b_diff:.3e}");
        }
    }

    #[test]
    fn guards_skip_fused_f16_and_biased_layers() {
        let mut rng = Rng::seed(77);
        // 1. Fused WsQARepConv3x3 is skipped.
        let mut fused_rep = WsQARepConv3x3::new(8, 8, &mut Init::new(&mut rng));
        fused_rep.fuse_().unwrap();
        assert_eq!(apply_floor_gauge_norm(&fused_rep).unwrap(), GaugeNormReport::default());

        // 2. Non-F32 (F16) WsQARepConv3x3 is skipped.
        let mut f16_rep = WsQARepConv3x3::new(8, 8, &mut Init::new(&mut rng));
        f16_rep.to_dtype(DType::F16).unwrap();
        assert_eq!(apply_floor_gauge_norm(&f16_rep).unwrap(), GaugeNormReport::default());

        // 3. Biased ConvBnAct and fused ConvBnAct are skipped.
        let biased = ConvBnAct {
            conv: Conv2d::new(Conv2dConfig::new(4, 8, 3).bias(true), &mut rng),
            bn: Some(BatchNorm2d::new(8)),
            act: Activation::Silu,
        };
        assert!(biased.conv.bias.is_some());
        assert_eq!(apply_floor_gauge_norm(&biased).unwrap(), GaugeNormReport::default());

        let mut fused_cba = ConvBnAct::with_config(
            Conv2dConfig::new(4, 8, 3).bias(false),
            Activation::Silu,
            1e-3,
            0.03,
            &mut rng,
        );
        fused_cba.fuse_().unwrap();
        assert_eq!(apply_floor_gauge_norm(&fused_cba).unwrap(), GaugeNormReport::default());

        // 4. Corrupt/non-finite/overflowing BN running stats skip the affected channels untouched
        //    instead of turning NaN into 0.0 via `.max(0.0)` or scaling weights without BN.
        let rep_bad_bn = WsQARepConv3x3::new(4, 6, &mut Init::new(&mut rng));
        let (bn_bad, w33_before) = {
            let _g = no_grad();
            let bn = rep_bad_bn.bn.as_ref().unwrap();
            let mu = [f32::NAN, 0.1, 0.2, 0.3, f32::MAX, 0.25];
            let var = [0.5, f32::NAN, f32::INFINITY, -0.25, 0.5, 0.5];
            bn.running_mean.copy_from(&Tensor::from_slice(&mu, [6]).unwrap()).unwrap();
            bn.running_var.copy_from(&Tensor::from_slice(&var, [6]).unwrap()).unwrap();
            (bn, rep_bad_bn.branches.as_ref().unwrap().w3x3.to_vec::<f32>().unwrap())
        };
        let bad_rep = apply_floor_gauge_norm(&rep_bad_bn).unwrap();
        assert_eq!(bad_rep.channels_rescaled, 1, "only the healthy channel (ch 5) should rescale");
        let mu_after = bn_bad.running_mean.to_vec::<f32>().unwrap();
        let var_after = bn_bad.running_var.to_vec::<f32>().unwrap();
        let w33_after = rep_bad_bn.branches.as_ref().unwrap().w3x3.to_vec::<f32>().unwrap();
        assert!(mu_after[0].is_nan() && var_after[1].is_nan());
        assert!(var_after[2].is_infinite() && var_after[3] == -0.25 && mu_after[4] == f32::MAX);
        assert!(mu_after[5].is_finite() && mu_after[5] > 0.25 && var_after[5].is_finite());
        let fan33 = w33_before.len() / 6;
        for ch in 0..5 {
            assert_eq!(
                &w33_after[ch * fan33..(ch + 1) * fan33],
                &w33_before[ch * fan33..(ch + 1) * fan33],
                "corrupt BN channel {ch} weights must stay untouched"
            );
        }
    }
}
