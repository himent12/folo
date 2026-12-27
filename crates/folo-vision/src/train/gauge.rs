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

struct WsQARepLayer {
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
}

enum GaugeLayer {
    ConvBn { weight: Tensor, running_mean: Tensor, running_var: Tensor, eps: f32 },
    WsQARep(Box<WsQARepLayer>),
}

impl GaugeLayer {
    fn is_rep(&self) -> bool {
        matches!(self, Self::WsQARep(_))
    }

    fn tensor_count(&self) -> usize {
        match self {
            Self::ConvBn { .. } => 3,
            Self::WsQARep(r) => 6 + usize::from(r.gamma_id.is_some()),
        }
    }

    fn push_tensors<'a>(&'a self, out: &mut Vec<&'a Tensor>) {
        match self {
            Self::ConvBn { weight, running_mean, running_var, .. } => {
                out.extend([weight, running_mean, running_var]);
            }
            Self::WsQARep(r) => {
                out.extend([&r.w3x3, &r.w1x3, &r.w3x1, &r.w1x1]);
                out.extend(r.gamma_id.as_ref());
                out.extend([&r.running_mean, &r.running_var]);
            }
        }
    }

    fn uniform_gpu_device(&self) -> Option<Device> {
        let mut refs = Vec::with_capacity(self.tensor_count());
        self.push_tensors(&mut refs);
        let dev = refs.first()?.device();
        (!dev.is_cpu() && refs.iter().all(|t| t.device() == dev) && folo_gpu::context_for(dev).is_some())
            .then_some(dev)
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
    let mut collect = |m: &dyn Module| layers.extend(extract_layer(m));
    collect(model);
    model.for_each_module(&mut |_, m| collect(m));

    let (mut report, mut gpu_dev, mut gpu_batch, mut gpu_bytes) =
        (GaugeNormReport::default(), None::<Device>, Vec::new(), 0usize);
    for layer in layers {
        if let Some(dev) = layer.uniform_gpu_device() {
            let bytes = layer.total_bytes();
            let flush = gpu_dev.is_some_and(|d| d != dev)
                || (!gpu_batch.is_empty() && gpu_bytes.saturating_add(bytes) > MAX_GPU_DOWNLOAD_BYTES);
            if flush {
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
        let ok = block.conv.bias.is_none()
            && [block.conv.weight.dtype(), bn.running_mean.dtype(), bn.running_var.dtype()]
                == [DType::F32; 3];
        return ok.then(|| GaugeLayer::ConvBn {
            weight: block.conv.weight.clone(),
            running_mean: bn.running_mean.clone(),
            running_var: bn.running_var.clone(),
            eps: bn.eps as f32,
        });
    }
    let block = any.downcast_ref::<WsQARepConv3x3>().filter(|b| !b.is_fused())?;
    let (b, bn) = (block.branches.as_ref()?, block.bn.as_ref()?);
    let f32s = [&b.w3x3, &b.w1x3, &b.w3x1, &b.w1x1, &bn.running_mean, &bn.running_var];
    let dims = b.w3x3.dims();
    let (c_out, c_in) = (block.out_channels, block.in_channels);
    let ok = f32s.iter().all(|t| t.dtype() == DType::F32)
        && b.gamma_id
            .as_ref()
            .is_none_or(|g| g.dtype() == DType::F32 && c_in == c_out && g.dims() == [c_out])
        && c_out > 0
        && c_in > 0
        && dims == [c_out, c_in, 3, 3]
        && b.w1x3.dims() == [c_out, c_in, 1, 3]
        && b.w3x1.dims() == [c_out, c_in, 3, 1]
        && b.w1x1.dims() == [c_out, c_in, 1, 1]
        && bn.running_mean.dims() == [c_out]
        && bn.running_var.dims() == [c_out];
    ok.then(|| {
        GaugeLayer::WsQARep(Box::new(WsQARepLayer {
            w3x3: b.w3x3.clone(),
            w1x3: b.w1x3.clone(),
            w3x1: b.w3x1.clone(),
            w1x1: b.w1x1.clone(),
            gamma_id: b.gamma_id.clone(),
            running_mean: bn.running_mean.clone(),
            running_var: bn.running_var.clone(),
            eps: bn.eps as f32,
            c_out,
            c_in,
        }))
    })
}

fn flush_gpu_batch(dev: Device, batch: &mut Vec<GaugeLayer>, report: &mut GaugeNormReport) -> Result<()> {
    if batch.is_empty() {
        return Ok(());
    }
    let ctx = folo_gpu::context_for(dev).expect("gpu batch device has context");
    let mut refs: Vec<&Tensor> = Vec::with_capacity(batch.iter().map(GaugeLayer::tensor_count).sum());
    batch.iter().for_each(|l| l.push_tensors(&mut refs));
    let mut downloaded = folo_gpu::download_many(&ctx, &refs)?.into_iter();
    for layer in batch.drain(..) {
        let mut next = || Ok(downloaded.next().expect("downloaded tensor").to_vec::<f32>()?);
        let (rescaled, total) = apply_layer_with(&layer, &mut next)?;
        report.record(layer.is_rep(), rescaled, total);
    }
    Ok(())
}

fn apply_layer_direct(layer: &GaugeLayer) -> Result<(usize, usize)> {
    let mut refs = Vec::with_capacity(layer.tensor_count());
    layer.push_tensors(&mut refs);
    let mut iter = refs.into_iter();
    apply_layer_with(layer, &mut || Ok(iter.next().expect("layer tensor").to_vec::<f32>()?))
}

fn apply_layer_with(
    layer: &GaugeLayer,
    next: &mut impl FnMut() -> Result<Vec<f32>>,
) -> Result<(usize, usize)> {
    match layer {
        GaugeLayer::ConvBn { weight, running_mean, running_var, eps } => {
            rescale_conv_bn_host(weight, running_mean, running_var, *eps, next()?, next()?, next()?)
        }
        GaugeLayer::WsQARep(r) => {
            let ws = [next()?, next()?, next()?, next()?];
            let vg = r.gamma_id.is_some().then(&mut *next).transpose()?;
            rescale_ws_qarep_host(r, ws, vg, next()?, next()?)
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
    let (new_mu, a2) = (mu * alpha, f64::from(alpha) * f64::from(alpha));
    let new_var = (a2 * (f64::from(var) + f64::from(eps)) - f64::from(eps)) as f32;
    (new_mu.is_finite() && new_var.is_finite()).then(|| (new_mu, new_var.max(0.0)))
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
        for (dst, data) in [(weight, w), (running_mean, mu), (running_var, var)] {
            write_back_f32(dst, data)?;
        }
    }
    Ok((rescaled, c_out))
}

fn rescale_ws_qarep_host(
    r: &WsQARepLayer,
    [mut w3x3, mut w1x3, mut w3x1, mut w1x1]: [Vec<f32>; 4],
    mut gamma_id: Option<Vec<f32>>,
    mut mu: Vec<f32>,
    mut var: Vec<f32>,
) -> Result<(usize, usize)> {
    let mut rescaled = 0usize;
    for c in 0..r.c_out {
        let (gamma_c, base_c) = (gamma_id.as_ref().map_or(0.0, |g| f64::from(g[c])), c * r.c_in);
        let mut sum_sq = 0.0f64;
        for ci in 0..r.c_in {
            let (b11, b33, b13) = (base_c + ci, (base_c + ci) * 9, (base_c + ci) * 3);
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
            sum_sq += k.iter().map(|&v| v * v).sum::<f64>();
        }
        let Some(alpha) = channel_alpha(sum_sq.sqrt() as f32) else { continue };
        let Some((new_mu, new_var)) = try_rescale_bn_channel(mu[c], var[c], alpha, r.eps) else { continue };
        let (r33, r13, r11) =
            (base_c * 9..(base_c + r.c_in) * 9, base_c * 3..(base_c + r.c_in) * 3, base_c..(base_c + r.c_in));
        for slice in [&mut w3x3[r33], &mut w1x3[r13.clone()], &mut w3x1[r13], &mut w1x1[r11]] {
            slice.iter_mut().for_each(|v| *v *= alpha);
        }
        if let Some(g) = &mut gamma_id {
            g[c] *= alpha;
        }
        (mu[c], var[c]) = (new_mu, new_var);
        rescaled += 1;
    }
    if rescaled > 0 {
        for (dst, data) in [
            (&r.w3x3, w3x3),
            (&r.w1x3, w1x3),
            (&r.w3x1, w3x1),
            (&r.w1x1, w1x1),
            (&r.running_mean, mu),
            (&r.running_var, var),
        ] {
            write_back_f32(dst, data)?;
        }
        if let (Some(gt), Some(g)) = (&r.gamma_id, gamma_id) {
            write_back_f32(gt, g)?;
        }
    }
    Ok((rescaled, r.c_out))
}

#[cfg(test)]
mod tests {
    use folo_core::rng::Rng;
    use folo_core::{DType, Tensor, no_grad};
    use folo_nn::{Activation, BatchNorm2d, Conv2d, Conv2dConfig, ConvBnAct, Forward, Module};

    use super::*;
    use crate::model::blocks::{Fuse, Init};
    use crate::model::v2::WsQARepConv3x3;
    use crate::test_util::max_abs_diff;

    fn rep_effective_channel_norms(rep: &WsQARepConv3x3) -> Vec<f32> {
        let w = rep.effective_weight().unwrap().to_vec::<f32>().unwrap();
        let fan = w.len() / rep.out_channels;
        (0..rep.out_channels)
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
        let (source, target) = (src.named_tensors(), dst.named_tensors());
        assert_eq!(source.len(), target.len());
        for (a, b) in source.iter().zip(target) {
            assert_eq!(a.name, b.name);
            b.tensor.copy_from(&a.tensor).unwrap();
        }
        dst
    }

    #[test]
    fn ws_qarep_gauge_norm_preserves_eval_explicit_and_fuse_with_and_without_gamma_id() {
        let scales = [0.0f32, 0.08, 0.35, 0.35, 2.5, 0.55, 0.55, 0.55];
        let g_init = [0.0f32, 0.12, -0.45, 0.30, 1.80, -0.25, -0.25, -0.25];
        for &(c_in, c_out, seed) in &[(8usize, 8usize, 101u64), (12, 8, 202)] {
            let mut rng = Rng::seed(seed);
            let mut rep = WsQARepConv3x3::new(c_in, c_out, &mut Init::new(&mut rng));
            rep.eval();
            {
                let _g = no_grad();
                let (b, bn) = (rep.branches.as_ref().unwrap(), rep.bn.as_ref().unwrap());
                for w in [&b.w3x3, &b.w1x3, &b.w3x1, &b.w1x1] {
                    let mut vals = w.to_vec::<f32>().unwrap();
                    let fan = vals.len() / c_out;
                    for (c, &s) in scales.iter().enumerate().take(c_out) {
                        vals[c * fan..(c + 1) * fan].iter_mut().for_each(|v| *v *= s);
                    }
                    w.copy_from(&Tensor::from_vec(vals, w.shape()).unwrap()).unwrap();
                }
                if let Some(g) = &b.gamma_id {
                    g.copy_from(&Tensor::from_slice(&g_init[..c_out], [c_out]).unwrap()).unwrap();
                }
                for (t, lo, hi) in [
                    (&bn.weight, 0.4, 1.8),
                    (&bn.bias, -0.6, 0.6),
                    (&bn.running_mean, -0.8, 0.8),
                    (&bn.running_var, 0.05, 1.5),
                ] {
                    t.copy_from(&Tensor::rand_uniform([c_out], lo, hi, &mut rng)).unwrap();
                }
            }

            let mut rep_before_fuse = clone_rep(&rep, seed + 1);
            rep_before_fuse.eval();
            rep_before_fuse.fuse_().unwrap();
            let x = Tensor::randn([2, c_in, 7, 7], 0.0, 1.0, &mut rng);
            let snapshot = |r: &WsQARepConv3x3| {
                let _g = no_grad();
                (
                    r.forward(&x).unwrap().to_vec::<f32>().unwrap(),
                    r.forward_explicit_branches(&x).unwrap().to_vec::<f32>().unwrap(),
                    rep_effective_channel_norms(r),
                )
            };
            let (y_before, y_exp_before, norms_before) = snapshot(&rep);
            let report = apply_floor_gauge_norm(&rep).unwrap();
            assert_eq!(
                [
                    report.layers_visited,
                    report.layers_rescaled,
                    report.rep_layers_visited,
                    report.rep_layers_rescaled,
                    report.total_channels,
                ],
                [1, 1, 1, 1, c_out],
                "c_in={c_in} c_out={c_out}"
            );
            assert!(report.channels_rescaled >= 5 && report.channels_rescaled < c_out);

            let (y_after, y_exp_after, norms_after) = snapshot(&rep);
            assert!(max_abs_diff(&y_before, &y_after) < 1e-5, "c_in={c_in} c_out={c_out}: eval diff");
            assert!(
                max_abs_diff(&y_exp_before, &y_exp_after) < 1e-5,
                "c_in={c_in} c_out={c_out}: explicit diff"
            );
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

            rep.fuse_().unwrap();
            let (f0, f1) = (rep_before_fuse.fused.as_ref().unwrap(), rep.fused.as_ref().unwrap());
            let w_diff =
                max_abs_diff(&f0.weight.to_vec::<f32>().unwrap(), &f1.weight.to_vec::<f32>().unwrap());
            let b_diff = max_abs_diff(
                &f0.bias.as_ref().unwrap().to_vec::<f32>().unwrap(),
                &f1.bias.as_ref().unwrap().to_vec::<f32>().unwrap(),
            );
            assert!(
                w_diff < 1e-5 && b_diff < 1e-5,
                "c_in={c_in} c_out={c_out}: w={w_diff:.3e} b={b_diff:.3e}"
            );
        }
    }

    #[test]
    fn guards_skip_fused_f16_and_biased_layers() {
        let mut rng = Rng::seed(77);
        let mut fused_rep = WsQARepConv3x3::new(8, 8, &mut Init::new(&mut rng));
        fused_rep.fuse_().unwrap();
        let mut f16_rep = WsQARepConv3x3::new(8, 8, &mut Init::new(&mut rng));
        f16_rep.to_dtype(DType::F16).unwrap();
        let biased = ConvBnAct {
            conv: Conv2d::new(Conv2dConfig::new(4, 8, 3).bias(true), &mut rng),
            bn: Some(BatchNorm2d::new(8)),
            act: Activation::Silu,
        };
        let mut fused_cba = ConvBnAct::with_config(
            Conv2dConfig::new(4, 8, 3).bias(false),
            Activation::Silu,
            1e-3,
            0.03,
            &mut rng,
        );
        fused_cba.fuse_().unwrap();
        for m in [&fused_rep as &dyn Module, &f16_rep, &biased, &fused_cba] {
            assert_eq!(apply_floor_gauge_norm(m).unwrap(), GaugeNormReport::default());
        }

        // Corrupt/non-finite/overflowing BN stats skip affected channels untouched.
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
        assert_eq!(apply_floor_gauge_norm(&rep_bad_bn).unwrap().channels_rescaled, 1);
        let (mu_after, var_after) =
            (bn_bad.running_mean.to_vec::<f32>().unwrap(), bn_bad.running_var.to_vec::<f32>().unwrap());
        let w33_after = rep_bad_bn.branches.as_ref().unwrap().w3x3.to_vec::<f32>().unwrap();
        assert!(mu_after[0].is_nan() && var_after[1].is_nan());
        assert!(var_after[2].is_infinite() && var_after[3] == -0.25 && mu_after[4] == f32::MAX);
        assert!(mu_after[5].is_finite() && mu_after[5] > 0.25 && var_after[5].is_finite());
        let fan33 = w33_before.len() / 6;
        for ch in 0..5 {
            assert_eq!(&w33_after[ch * fan33..(ch + 1) * fan33], &w33_before[ch * fan33..(ch + 1) * fan33]);
        }
    }
}
