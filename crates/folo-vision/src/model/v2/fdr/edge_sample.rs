//! Differentiable 4-edge bilinear (axis-aligned 1-D linear) feature sampling for [`super::LoopedFdrHead`].
//!
//! Given compressed edge features `feat: [B, C_e, H, W]` (`F32`/`F16`) and 4-side offsets
//! `offsets: [B, C_off, H, W]` (`C_off ∈ {4, 8}`, reading channels `0..4` scaled by `offset_scale`),
//! samples the four predicted boundary midpoints:
//! - Left (`side = 0`): `(clamp(x - d_l, 0, W - 1), y)`
//! - Top (`side = 1`): `(x, clamp(y - d_t, 0, H - 1))`
//! - Right (`side = 2`): `(clamp(x + d_r, 0, W - 1), y)`
//! - Bottom (`side = 3`): `(x, clamp(y + d_b, 0, H - 1))`
//!
//! All interpolation arithmetic runs in `F32` for AMP stability, returning `[B, 4·C_e, H, W]` in
//! `feat.dtype()`. Dispatches to fused WGSL kernels (`folo_gpu::try_fdr_edge_sample`) on GPU and a
//! row-buffered contiguous `F32` kernel (with `Tensor::custom_op` backward) on CPU.

use folo_core::{DType, Error as CoreError, Tensor, is_grad_enabled, no_grad};
use folo_nn::{Error, Result};
use rayon::prelude::*;

const PAR_ELEMS_THRESHOLD: usize = 32_768;

#[derive(Clone, Copy)]
struct EdgeTap {
    p0: usize,
    p1: usize,
    w0: f32,
    w1: f32,
    in_bounds: bool,
    is_nan: bool,
}

#[inline]
fn decode_edge_tap(d: f32, side: usize, y: usize, x: usize, h: usize, w: usize) -> EdgeTap {
    if d.is_nan() {
        return EdgeTap { p0: 0, p1: 0, w0: 0.0, w1: 0.0, in_bounds: false, is_nan: true };
    }
    let horiz = side == 0 || side == 2;
    let sign = if side < 2 { -1.0f32 } else { 1.0f32 };
    let lim = if horiz { w - 1 } else { h - 1 };
    let max_c = lim as f32;
    let base_c = if horiz { x as f32 } else { y as f32 };
    let raw = base_c + sign * d;
    let u = raw.clamp(0.0, max_c);
    let c0 = (u.floor() as usize).min(lim);
    let c1 = (c0 + 1).min(lim);
    let w1 = u - c0 as f32;
    let w0 = 1.0 - w1;
    let (p0, p1) = if horiz { (y * w + c0, y * w + c1) } else { (c0 * w + x, c1 * w + x) };
    let in_bounds = raw > 0.0 && raw < max_c;
    EdgeTap { p0, p1, w0, w1, in_bounds, is_nan: false }
}

fn fill_row_taps(
    taps: &mut [EdgeTap],
    off_row: &[f32],
    side: usize,
    y: usize,
    h: usize,
    w: usize,
    offset_scale: f32,
) {
    for (x, (tap, &d_in)) in taps.iter_mut().zip(off_row).enumerate() {
        *tap = decode_edge_tap(d_in * offset_scale, side, y, x, h, w);
    }
}

fn cpu_fwd_bs(
    feat_b: &[f32],
    off_bs: &[f32],
    out_bs: &mut [f32],
    side: usize,
    [c_e, h, w]: [usize; 3],
    offset_scale: f32,
) {
    let hw = h * w;
    let mut taps = vec![EdgeTap { p0: 0, p1: 0, w0: 0.0, w1: 0.0, in_bounds: false, is_nan: false }; w];
    for y in 0..h {
        let row = y * w;
        fill_row_taps(&mut taps, &off_bs[row..row + w], side, y, h, w, offset_scale);
        for c in 0..c_e {
            let fc = &feat_b[c * hw..(c + 1) * hw];
            let oc = &mut out_bs[c * hw + row..c * hw + row + w];
            for (dst, &tap) in oc.iter_mut().zip(&taps) {
                *dst = if tap.is_nan {
                    f32::NAN
                } else if tap.w1 == 0.0 {
                    fc[tap.p0]
                } else {
                    tap.w1.mul_add(fc[tap.p1], tap.w0 * fc[tap.p0])
                };
            }
        }
    }
}

fn fdr_edge_sample_cpu_fwd(
    feat: &[f32],
    off: &[f32],
    [b, c_e, h, w]: [usize; 4],
    c_off: usize,
    offset_scale: f32,
) -> Vec<f32> {
    let hw = h * w;
    let total = b * 4 * c_e * hw;
    let mut out = folo_core::cpu::take_buffer(total);
    let side_out = c_e * hw;
    let batch_feat = c_e * hw;
    let batch_off = c_off * hw;
    if total >= PAR_ELEMS_THRESHOLD {
        out.par_chunks_mut(side_out).enumerate().for_each(|(bs, out_bs)| {
            let bi = bs >> 2;
            let side = bs & 3;
            let feat_b = &feat[bi * batch_feat..(bi + 1) * batch_feat];
            let off_s0 = bi * batch_off + side * hw;
            let off_bs = &off[off_s0..off_s0 + hw];
            cpu_fwd_bs(feat_b, off_bs, out_bs, side, [c_e, h, w], offset_scale);
        });
    } else {
        for bs in 0..b * 4 {
            let bi = bs >> 2;
            let side = bs & 3;
            let feat_b = &feat[bi * batch_feat..(bi + 1) * batch_feat];
            let off_s0 = bi * batch_off + side * hw;
            let off_bs = &off[off_s0..off_s0 + hw];
            let out_bs = &mut out[bs * side_out..(bs + 1) * side_out];
            cpu_fwd_bs(feat_b, off_bs, out_bs, side, [c_e, h, w], offset_scale);
        }
    }
    out
}

fn cpu_bwd_batch(
    feat_b: &[f32],
    off_b: &[f32],
    grad_b: &[f32],
    mut d_feat_b: Option<&mut [f32]>,
    mut d_off_b: Option<&mut [f32]>,
    [c_e, h, w]: [usize; 3],
    offset_scale: f32,
) {
    let hw = h * w;
    let side_out = c_e * hw;
    let mut taps = vec![EdgeTap { p0: 0, p1: 0, w0: 0.0, w1: 0.0, in_bounds: false, is_nan: false }; w];
    for side in 0..4 {
        let sign_scale = (if side < 2 { -1.0f32 } else { 1.0f32 }) * offset_scale;
        let off_side = &off_b[side * hw..(side + 1) * hw];
        let grad_side = &grad_b[side * side_out..(side + 1) * side_out];
        let mut d_off_side = d_off_b.as_deref_mut().map(|s| &mut s[side * hw..(side + 1) * hw]);
        for y in 0..h {
            let row = y * w;
            fill_row_taps(&mut taps, &off_side[row..row + w], side, y, h, w, offset_scale);
            if let Some(df) = d_feat_b.as_deref_mut() {
                for c in 0..c_e {
                    let df_c = &mut df[c * hw..(c + 1) * hw];
                    let g_row = &grad_side[c * hw + row..c * hw + row + w];
                    for (&g, &tap) in g_row.iter().zip(&taps) {
                        if tap.is_nan {
                            continue;
                        }
                        let g0 = g * tap.w0;
                        if g0 != 0.0 {
                            df_c[tap.p0] += g0;
                        }
                        if tap.w1 != 0.0 {
                            let g1 = g * tap.w1;
                            if g1 != 0.0 {
                                df_c[tap.p1] += g1;
                            }
                        }
                    }
                }
            }
            if let Some(do_s) = d_off_side.as_deref_mut() {
                let do_row = &mut do_s[row..row + w];
                for (x, (dst, &tap)) in do_row.iter_mut().zip(&taps).enumerate() {
                    if tap.is_nan {
                        *dst = f32::NAN;
                    } else if !tap.in_bounds {
                        *dst = 0.0;
                    } else {
                        let p = row + x;
                        let mut acc = 0.0f32;
                        for c in 0..c_e {
                            let fc = c * hw;
                            let g = grad_side[fc + p];
                            acc = g.mul_add(feat_b[fc + tap.p1] - feat_b[fc + tap.p0], acc);
                        }
                        *dst = acc * sign_scale;
                    }
                }
            }
        }
    }
}

fn check_inputs(
    feat: &Tensor,
    offsets: &Tensor,
    c_off_allow_8: bool,
    offset_scale: f32,
) -> Result<(usize, usize, usize, usize, usize)> {
    const OP: &str = "fdr_edge_sample";
    if feat.device() != offsets.device() {
        return Err(Error::Core(CoreError::DeviceMismatch {
            op: OP,
            lhs: feat.device(),
            rhs: offsets.device(),
        }));
    }
    if !offset_scale.is_finite() {
        return Err(Error::Invalid(format!("{OP}: offset_scale must be finite, got {offset_scale}")));
    }
    for (name, dt) in [("feat", feat.dtype()), ("offsets", offsets.dtype())] {
        if !matches!(dt, DType::F32 | DType::F16) {
            return Err(Error::Invalid(format!("{OP}: {name} must be F32 or F16, got {dt:?}")));
        }
    }
    let (b, c_e, h, w) = feat
        .dims4()
        .map_err(|_| Error::Invalid(format!("{OP}: feat must be [B, C_e, H, W], got {:?}", feat.dims())))?;
    let (ob, c_off, oh, ow) = offsets.dims4().map_err(|_| {
        Error::Invalid(format!("{OP}: offsets must be [B, C_off, H, W], got {:?}", offsets.dims()))
    })?;
    let valid_c = c_off == 4 || (c_off_allow_8 && c_off == 8);
    if !valid_c || ob != b || oh != h || ow != w {
        let want_c = if c_off_allow_8 { "4 or 8" } else { "4" };
        return Err(Error::Invalid(format!(
            "{OP}: offsets {:?} incompatible with feat [{b}, {c_e}, {h}, {w}] (expected C_off = {want_c})",
            offsets.dims()
        )));
    }
    Ok((b, c_e, h, w, c_off))
}

fn fdr_edge_sample_impl(
    feat: &Tensor,
    offsets: &Tensor,
    c_off_allow_8: bool,
    offset_scale: f32,
) -> Result<Tensor> {
    let (b, c_e, h, w, c_off) = check_inputs(feat, offsets, c_off_allow_8, offset_scale)?;
    if !feat.device().is_cpu() {
        return folo_gpu::try_fdr_edge_sample(feat, offsets, offset_scale)?.ok_or_else(|| {
            Error::Invalid(format!(
                "fdr_edge_sample: GPU kernel unavailable for feat={:?} offsets={:?}",
                feat.dims(),
                offsets.dims()
            ))
        });
    }

    let (feat_dt, off_dt) = (feat.dtype(), offsets.dtype());
    let track = is_grad_enabled() && (feat.requires_grad() || offsets.requires_grad());
    let hw = h * w;
    let out_elems = b * 4 * c_e * hw;
    let out = if out_elems == 0 {
        let _ng = no_grad();
        let z = Tensor::zeros([b, 4 * c_e, h, w]);
        if feat_dt == DType::F32 { z } else { z.to_dtype(feat_dt)? }
    } else {
        let _ng = no_grad();
        let f_f32 = if feat_dt == DType::F32 { feat.detach() } else { feat.detach().to_dtype(DType::F32)? };
        let o_f32 =
            if off_dt == DType::F32 { offsets.detach() } else { offsets.detach().to_dtype(DType::F32)? };
        let out_vec = f_f32.with_f32_slice(|fs| {
            o_f32.with_f32_slice(|os| fdr_edge_sample_cpu_fwd(fs, os, [b, c_e, h, w], c_off, offset_scale))
        })??;
        let t = Tensor::from_vec(out_vec, [b, 4 * c_e, h, w])?;
        if feat_dt == DType::F32 { t } else { t.to_dtype(feat_dt)? }
    };
    if !track {
        return Ok(out);
    }

    let (need_feat, need_off) = (feat.requires_grad(), offsets.requires_grad());
    let (feat_saved, off_saved) = (feat.detach(), offsets.detach());
    Ok(Tensor::custom_op("fdr_edge_sample_cpu", &[feat, offsets], out, move |g| {
        const OP_BWD: &str = "fdr_edge_sample_bwd";
        if !g.device().is_cpu() {
            return Err(CoreError::DeviceMismatch {
                op: OP_BWD,
                lhs: folo_core::Device::Cpu,
                rhs: g.device(),
            });
        }
        if g.dims() != [b, 4 * c_e, h, w] {
            return Err(CoreError::ShapeMismatch {
                op: OP_BWD,
                lhs: folo_core::Shape::new(&[b, 4 * c_e, h, w]),
                rhs: g.shape().clone(),
            });
        }
        if !matches!(g.dtype(), DType::F32 | DType::F16) {
            return Err(CoreError::UnsupportedDType { op: OP_BWD, dtype: g.dtype() });
        }
        let _ng = no_grad();
        if out_elems == 0 {
            let df = need_feat
                .then(|| {
                    let z = Tensor::zeros([b, c_e, h, w]);
                    if feat_dt == DType::F32 { Ok(z) } else { z.to_dtype(feat_dt) }
                })
                .transpose()?;
            let doff = need_off
                .then(|| {
                    let z = Tensor::zeros([b, c_off, h, w]);
                    if off_dt == DType::F32 { Ok(z) } else { z.to_dtype(off_dt) }
                })
                .transpose()?;
            return Ok(vec![df, doff]);
        }
        let f_f32 =
            if feat_dt == DType::F32 { feat_saved.clone() } else { feat_saved.to_dtype(DType::F32)? };
        let o_f32 = if off_dt == DType::F32 { off_saved.clone() } else { off_saved.to_dtype(DType::F32)? };
        let g_f32 = if g.dtype() == DType::F32 { g.detach() } else { g.detach().to_dtype(DType::F32)? };
        let mut df_vec = if need_feat { vec![0.0f32; b * c_e * hw] } else { Vec::new() };
        let mut do_vec = if need_off { vec![0.0f32; b * c_off * hw] } else { Vec::new() };

        let batch_feat = c_e * hw;
        let batch_off = c_off * hw;
        let batch_grad = 4 * c_e * hw;
        f_f32.with_f32_slice(|fs| {
            o_f32.with_f32_slice(|os| {
                g_f32.with_f32_slice(|gs| {
                    if out_elems >= PAR_ELEMS_THRESHOLD && b > 1 {
                        let df_chunks: Vec<Option<&mut [f32]>> = if need_feat {
                            df_vec.chunks_mut(batch_feat).map(Some).collect()
                        } else {
                            (0..b).map(|_| None).collect()
                        };
                        let do_chunks: Vec<Option<&mut [f32]>> = if need_off {
                            do_vec.chunks_mut(batch_off).map(Some).collect()
                        } else {
                            (0..b).map(|_| None).collect()
                        };
                        df_chunks.into_par_iter().zip(do_chunks).enumerate().for_each(|(bi, (dfc, doc))| {
                            cpu_bwd_batch(
                                &fs[bi * batch_feat..(bi + 1) * batch_feat],
                                &os[bi * batch_off..(bi + 1) * batch_off],
                                &gs[bi * batch_grad..(bi + 1) * batch_grad],
                                dfc,
                                doc,
                                [c_e, h, w],
                                offset_scale,
                            );
                        });
                    } else {
                        for bi in 0..b {
                            let dfc = need_feat.then(|| &mut df_vec[bi * batch_feat..(bi + 1) * batch_feat]);
                            let doc = need_off.then(|| &mut do_vec[bi * batch_off..(bi + 1) * batch_off]);
                            cpu_bwd_batch(
                                &fs[bi * batch_feat..(bi + 1) * batch_feat],
                                &os[bi * batch_off..(bi + 1) * batch_off],
                                &gs[bi * batch_grad..(bi + 1) * batch_grad],
                                dfc,
                                doc,
                                [c_e, h, w],
                                offset_scale,
                            );
                        }
                    }
                })
            })
        })???;

        let d_feat = need_feat
            .then(|| {
                let t = Tensor::from_vec(df_vec, [b, c_e, h, w])?;
                if feat_dt == DType::F32 { Ok(t) } else { t.to_dtype(feat_dt) }
            })
            .transpose()?;
        let d_off = need_off
            .then(|| {
                let t = Tensor::from_vec(do_vec, [b, c_off, h, w])?;
                if off_dt == DType::F32 { Ok(t) } else { t.to_dtype(off_dt) }
            })
            .transpose()?;
        Ok(vec![d_feat, d_off])
    })?)
}

/// Differentiable 4-edge bilinear (axis-aligned 1-D linear) feature sampling.
///
/// Given compressed edge feature map `feat: [B, C_e, H, W]` (`F32` or `F16`) and 4-side grid offsets
/// `offsets: [B, 4, H, W]` (`[d_l, d_t, d_r, d_b]` in grid cells, `F32` or `F16`), samples at:
/// - Left: `(clamp(x - d_l, 0, W - 1), y)`
/// - Top: `(x, clamp(y - d_t, 0, H - 1))`
/// - Right: `(clamp(x + d_r, 0, W - 1), y)`
/// - Bottom: `(x, clamp(y + d_b, 0, H - 1))`
///
/// Interpolation runs in `F32` for AMP stability, returning `[B, 4·C_e, H, W]` in `feat.dtype()`.
pub fn fdr_edge_sample(feat: &Tensor, offsets: &Tensor) -> Result<Tensor> {
    fdr_edge_sample_impl(feat, offsets, false, 1.0)
}

/// Internal variant accepting `C_off ∈ {4, 8}` (reading channels `0..4` directly from `fdr_summary`) and
/// scaling grid offsets by `offset_scale` (`reg_max - 1`) without intermediate allocations or dispatches.
pub(super) fn fdr_edge_sample_scaled(feat: &Tensor, offsets: &Tensor, offset_scale: f32) -> Result<Tensor> {
    fdr_edge_sample_impl(feat, offsets, true, offset_scale)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::blocks::Init;
    use crate::model::v2::fdr::{LoopedFdrHead, randomize_fdr};
    use crate::test_util::{assert_all_params_finite_nonzero, assert_tensors_close, f32v, test_gpu_context};
    use folo_core::rng::Rng;
    use folo_core::testing::{GradCheck, grad_check_with};
    use folo_core::with_autocast;
    use folo_nn::Module;

    #[test]
    fn fdr_edge_sample_cpu_grad_check_both_inputs_and_summary_scaled() {
        let mut rng = Rng::seed(7701);
        let feat = Tensor::rand_uniform([2, 4, 4, 5], -1.0, 1.0, &mut rng);
        // Pick offsets strictly away from integer grid kinks so centered FD matches analytical slope cleanly.
        let mut off_data = Vec::with_capacity(2 * 4 * 4 * 5);
        for _ in 0..2 * 4 * 4 * 5 {
            let k = rng.uniform(0.0, 3.0).floor();
            let frac = rng.uniform(0.15, 0.85);
            off_data.push(k + frac);
        }
        let offsets = Tensor::from_vec(off_data.clone(), [2, 4, 4, 5]).unwrap();
        let w = Tensor::randn([2, 16, 4, 5], 0.0, 0.35, &mut rng);
        let opts = GradCheck { eps: 5e-3, atol: 2e-3, rtol: 2e-2, max_checks: 64, seed: 7702 };
        grad_check_with(
            |v| {
                fdr_edge_sample(&v[0], &v[1])
                    .map_err(|e| CoreError::Autograd(e.to_string()))?
                    .mul(&w)?
                    .mean_all()
            },
            &[feat.clone(), offsets.clone()],
            &opts,
        )
        .unwrap();

        // Also check C_off = 8 scaled mode (channels 4..8 get exact zero grad).
        let scale = 3.0f32;
        let off8_data: Vec<f32> = (0..2)
            .flat_map(|bi| {
                let s0 = bi * 4 * 20;
                off_data[s0..s0 + 4 * 20].iter().map(move |&v| v / scale).chain((0..4 * 20).map(|_| 0.42f32))
            })
            .collect();
        let off8 = Tensor::from_vec(off8_data, [2, 8, 4, 5]).unwrap();
        grad_check_with(
            |v| {
                fdr_edge_sample_scaled(&v[0], &v[1], scale)
                    .map_err(|e| CoreError::Autograd(e.to_string()))?
                    .mul(&w)?
                    .mean_all()
            },
            &[feat.clone(), off8.clone()],
            &opts,
        )
        .unwrap();

        let off8_leaf = off8.detach().requires_grad_();
        let out8 = fdr_edge_sample_scaled(&feat.detach().requires_grad_(), &off8_leaf, scale).unwrap();
        let gs = out8.mul(&w).unwrap().mean_all().unwrap().backward().unwrap();
        let do8 = f32v(gs.get(&off8_leaf).unwrap());
        for bi in 0..2 {
            assert!(do8[bi * 160 + 80..(bi + 1) * 160].iter().all(|&v| v == 0.0));
        }

        // 1x1 spatial clamping + validation checks.
        let f1 = Tensor::from_vec(vec![1.5, -2.5], [1, 2, 1, 1]).unwrap();
        let o1 = Tensor::from_vec(vec![3.0, 2.0, 4.0, 1.0], [1, 4, 1, 1]).unwrap().requires_grad_();
        let y1 = fdr_edge_sample(&f1, &o1).unwrap();
        assert_eq!(f32v(&y1), vec![1.5, -2.5, 1.5, -2.5, 1.5, -2.5, 1.5, -2.5]);
        assert_eq!(f32v(y1.sum_all().unwrap().backward().unwrap().get(&o1).unwrap()), vec![0.0; 4]);
        assert!(fdr_edge_sample(&feat, &Tensor::zeros([2, 8, 4, 5])).is_err());
        assert!(fdr_edge_sample_scaled(&feat, &offsets, f32::NAN).is_err());
    }

    #[test]
    fn fdr_edge_sample_cpu_gpu_parity_f32_and_f16_amp() {
        let Some((dev, ctx)) = test_gpu_context() else { return };
        if ctx.caps().max_storage_buffers < 5 {
            return;
        }
        let mut rng = Rng::seed(7711);
        for &(b, c_e, h, w, c_off, scale) in
            &[(2usize, 8usize, 6usize, 7usize, 4usize, 1.0f32), (2, 16, 5, 6, 8, 15.0)]
        {
            let feat_cpu = Tensor::rand_uniform([b, c_e, h, w], -1.5, 1.5, &mut rng);
            let off_cpu = Tensor::rand_uniform([b, c_off, h, w], -0.2, 1.2, &mut rng);
            let up_cpu = Tensor::rand_uniform([b, 4 * c_e, h, w], -1.0, 1.0, &mut rng);

            let (fc, oc) = (feat_cpu.detach().requires_grad_(), off_cpu.detach().requires_grad_());
            let yc = fdr_edge_sample_scaled(&fc, &oc, scale).unwrap();
            let gc = yc.backward_with(&up_cpu).unwrap();

            // GPU F32 parity.
            let (fg, og) = (
                feat_cpu.to_device(dev).unwrap().detach().requires_grad_(),
                off_cpu.to_device(dev).unwrap().detach().requires_grad_(),
            );
            let yg = fdr_edge_sample_scaled(&fg, &og, scale).unwrap();
            let gg = yg.backward_with(&up_cpu.to_device(dev).unwrap()).unwrap();
            assert_tensors_close(&yg, &yc, 1e-5, "gpu f32 edge fwd");
            assert_tensors_close(gg.get(&fg).unwrap(), gc.get(&fc).unwrap(), 2e-5, "gpu f32 edge d_feat");
            assert_tensors_close(gg.get(&og).unwrap(), gc.get(&oc).unwrap(), 2e-5, "gpu f32 edge d_off");

            // GPU F16 AMP parity (both shader_f16 native and F16-on-F32 fallback).
            let (fc16, oc16) = (
                feat_cpu.to_dtype(DType::F16).unwrap().detach().requires_grad_(),
                off_cpu.to_dtype(DType::F16).unwrap().detach().requires_grad_(),
            );
            let up16 = up_cpu.to_dtype(DType::F16).unwrap();
            let yc16 = fdr_edge_sample_scaled(&fc16, &oc16, scale).unwrap();
            let gc16 = yc16.backward_with(&up16).unwrap();

            let (fg16, og16) = (
                fc16.to_device(dev).unwrap().detach().requires_grad_(),
                oc16.to_device(dev).unwrap().detach().requires_grad_(),
            );
            let yg16 = fdr_edge_sample_scaled(&fg16, &og16, scale).unwrap();
            assert_eq!(yg16.dtype(), DType::F16);
            let gg16 = yg16.backward_with(&up16.to_device(dev).unwrap()).unwrap();
            assert_eq!(gg16.get(&fg16).unwrap().dtype(), DType::F16);
            assert_eq!(gg16.get(&og16).unwrap().dtype(), DType::F16);
            assert_tensors_close(&yg16, &yc16, 2e-3, "gpu f16 edge fwd");
            assert_tensors_close(gg16.get(&fg16).unwrap(), gc16.get(&fc16).unwrap(), 2e-2, "gpu f16 edge df");
            assert_tensors_close(gg16.get(&og16).unwrap(), gc16.get(&oc16).unwrap(), 5e-2, "gpu f16 edge do");
        }
        assert!(
            ctx.kernels_without_registry().is_empty(),
            "unregistered: {:?}",
            ctx.kernels_without_registry()
        );
    }

    #[test]
    fn looped_fdr_edge_sample_zero_init_budget_rng_and_grad_check() {
        // 1. Parameter budget and same-seed base+cls_ctx RNG preservation.
        let base = LoopedFdrHead::new_with_cls_ctx(
            32,
            64,
            16,
            80,
            1,
            true,
            true,
            &mut Init::new(&mut Rng::seed(41)),
        )
        .unwrap();
        let edge = LoopedFdrHead::new_with_options(
            32,
            64,
            16,
            80,
            1,
            true,
            true,
            true,
            &mut Init::new(&mut Rng::seed(41)),
        )
        .unwrap();
        assert_eq!(edge.c_edge, 8);
        assert_eq!(edge.num_parameters() - base.num_parameters(), 1_280);
        // Base + cls_proj weights must be bit-identical on the same seed.
        assert_eq!(f32v(&edge.in_proj.weight), f32v(&base.in_proj.weight));
        assert_eq!(f32v(&edge.dw_conv.weight), f32v(&base.dw_conv.weight));
        assert_eq!(
            f32v(&edge.cls_proj.as_ref().unwrap().weight),
            f32v(&base.cls_proj.as_ref().unwrap().weight)
        );

        let base_l = LoopedFdrHead::new(64, 16, 80, 1, false, &mut Init::new(&mut Rng::seed(42))).unwrap();
        let edge_l = LoopedFdrHead::new_with_options(
            64,
            0,
            16,
            80,
            1,
            false,
            false,
            true,
            &mut Init::new(&mut Rng::seed(42)),
        )
        .unwrap();
        assert_eq!(edge_l.c_edge, 16);
        assert_eq!(edge_l.num_parameters() - base_l.num_parameters(), 5_120);

        // 2. Step-0 exact identity (edge_proj is zero-initialized).
        let mut rng = Rng::seed(43);
        let feat = Tensor::rand_uniform([2, 32, 5, 6], -1.0, 1.0, &mut rng);
        let feat_cls = Tensor::rand_uniform([2, 64, 5, 6], -1.0, 1.0, &mut rng);
        let bx0 = Tensor::rand_uniform([2, 64, 5, 6], -2.0, 2.0, &mut rng);
        let cx0 = Tensor::rand_uniform([2, 80, 5, 6], -2.0, 2.0, &mut rng);
        let ix0 = Tensor::rand_uniform([2, 1, 5, 6], -1.0, 1.0, &mut rng);
        let (bx_b, cx_b, ix_b, _) = base
            .refine_level_with_cls_feat(
                &feat,
                Some(&feat_cls),
                bx0.clone(),
                cx0.clone(),
                Some(ix0.clone()),
                false,
            )
            .unwrap();
        let (bx_e, cx_e, ix_e, _) = edge
            .refine_level_with_cls_feat(
                &feat,
                Some(&feat_cls),
                bx0.clone(),
                cx0.clone(),
                Some(ix0.clone()),
                false,
            )
            .unwrap();
        assert_eq!(f32v(&bx_e), f32v(&bx_b));
        assert_eq!(f32v(&cx_e), f32v(&cx_b));
        assert_eq!(f32v(&ix_e.unwrap()), f32v(&ix_b.unwrap()));
        // Also exact identity even after base delta weights are randomized, as long as edge_proj stays 0.
        randomize_fdr(&base, 0.2, 0.3, 0.15, &mut Rng::seed(44));
        randomize_fdr(&edge, 0.2, 0.3, 0.15, &mut Rng::seed(44));
        folo_nn::init::constant_(&edge.edge_proj.as_ref().unwrap().weight, 0.0).unwrap();
        let (bx_b2, cx_b2, ix_b2, _) = base
            .refine_level_with_cls_feat(
                &feat,
                Some(&feat_cls),
                bx0.clone(),
                cx0.clone(),
                Some(ix0.clone()),
                false,
            )
            .unwrap();
        let (bx_e2, cx_e2, ix_e2, _) =
            edge.refine_level_with_cls_feat(&feat, Some(&feat_cls), bx0, cx0, Some(ix0), false).unwrap();
        assert_tensors_close(&bx_e2, &bx_b2, 1e-6, "zero edge_proj box identity");
        assert_tensors_close(&cx_e2, &cx_b2, 1e-6, "zero edge_proj cls identity");
        assert_tensors_close(&ix_e2.unwrap(), &ix_b2.unwrap(), 1e-6, "zero edge_proj iou identity");

        // 3. End-to-end LoopedFdrHead finite-difference grad check with fdr_edge_sample = true (2 loops).
        let mut rng = Rng::seed(47);
        let fdr = LoopedFdrHead::new_with_options(4, 6, 4, 3, 2, true, true, true, &mut Init::new(&mut rng))
            .unwrap();
        randomize_fdr(&fdr, 0.25, 0.35, 0.2, &mut rng);
        let feat = Tensor::rand_uniform([1, 4, 4, 4], -0.8, 0.8, &mut rng);
        let feat_cls = Tensor::rand_uniform([1, 6, 4, 4], -0.8, 0.8, &mut rng);
        let bx0 = Tensor::rand_uniform([1, 16, 4, 4], -1.2, 1.2, &mut rng);
        let cx0 = Tensor::rand_uniform([1, 3, 4, 4], -1.0, 1.0, &mut rng);
        let ix0 = Tensor::rand_uniform([1, 1, 4, 4], -0.8, 0.8, &mut rng);
        let (wb, wc, wi) = (
            Tensor::randn([1, 16, 4, 4], 0.0, 0.3, &mut rng),
            Tensor::randn([1, 3, 4, 4], 0.0, 0.3, &mut rng),
            Tensor::randn([1, 1, 4, 4], 0.0, 0.3, &mut rng),
        );
        let opts = GradCheck { eps: 5e-3, atol: 3e-3, rtol: 2e-2, max_checks: 32, seed: 49 };
        grad_check_with(
            |v| {
                let (bx, cx, ix, _) = fdr
                    .refine_level_with_cls_feat(
                        &v[0],
                        Some(&v[4]),
                        v[1].clone(),
                        v[2].clone(),
                        Some(v[3].clone()),
                        false,
                    )
                    .map_err(|e| CoreError::Autograd(e.to_string()))?;
                bx.mul(&wb)?
                    .mean_all()?
                    .add(&cx.mul(&wc)?.mean_all()?)?
                    .add(&ix.unwrap().mul(&wi)?.mean_all()?)
            },
            &[feat.clone(), bx0.clone(), cx0.clone(), ix0.clone(), feat_cls.clone()],
            &opts,
        )
        .unwrap();

        let (bx, cx, ix, aux) =
            fdr.refine_level_with_cls_feat(&feat, Some(&feat_cls), bx0, cx0, Some(ix0), true).unwrap();
        assert_eq!(aux.len(), 2);
        let loss = bx
            .mul(&wb)
            .unwrap()
            .mean_all()
            .unwrap()
            .add(&cx.mul(&wc).unwrap().mean_all().unwrap())
            .unwrap()
            .add(&ix.unwrap().mul(&wi).unwrap().mean_all().unwrap())
            .unwrap();
        assert_all_params_finite_nonzero(&fdr, &loss.backward().unwrap(), 1e-7);

        // 4. GPU F32 & F16-AMP end-to-end LoopedFdrHead parity with fdr_edge_sample = true.
        let Some((dev, ctx)) = test_gpu_context() else { return };
        if ctx.caps().max_storage_buffers < 6 {
            return;
        }
        let mut modes = vec![("F32", false, 5e-4, 1e-3)];
        if ctx.caps().shader_f16 {
            modes.push(("F16-AMP", true, 3e-2, 6e-2));
        }
        for (tag, amp, fwd_tol, bwd_tol) in modes {
            let mut rng = Rng::seed(7733);
            let fdr_cpu =
                LoopedFdrHead::new_with_options(16, 12, 16, 5, 2, true, true, true, &mut Init::new(&mut rng))
                    .unwrap();
            randomize_fdr(&fdr_cpu, 0.2, 0.5, 0.2, &mut Rng::seed(7734));
            let mut fdr_gpu = LoopedFdrHead::new_with_options(
                16,
                12,
                16,
                5,
                2,
                true,
                true,
                true,
                &mut Init::new(&mut Rng::seed(7733)),
            )
            .unwrap();
            randomize_fdr(&fdr_gpu, 0.2, 0.5, 0.2, &mut Rng::seed(7734));
            fdr_gpu.to_device(dev).unwrap();

            let (b, h, w) = (2usize, 6usize, 7usize);
            let ins_cpu: [Tensor; 5] = [16, 12, 64, 5, 1]
                .map(|c| Tensor::rand_uniform([b, c, h, w], -1.0, 1.0, &mut rng).detach().requires_grad_());
            let ins_gpu: [Tensor; 5] = std::array::from_fn(|i| {
                let t = ins_cpu[i].to_device(dev).unwrap();
                let t = if amp { t.to_dtype(DType::F16).unwrap() } else { t };
                t.detach().requires_grad_()
            });
            let [wb, wc, wi] = [64, 5, 1].map(|c| Tensor::randn([b, c, h, w], 0.0, 0.3, &mut rng));
            let [wbg, wcg, wig] = [&wb, &wc, &wi].map(|t| {
                let d = t.to_device(dev).unwrap();
                if amp { d.to_dtype(DType::F16).unwrap() } else { d }
            });
            let eval_loss = |bx: &Tensor, cx: &Tensor, ix: &Tensor, w1: &Tensor, w2: &Tensor, w3: &Tensor| {
                let term = |x: &Tensor, wt: &Tensor| {
                    x.mul(wt).unwrap().mean_all().unwrap().to_dtype(DType::F32).unwrap()
                };
                term(bx, w1).add(&term(cx, w2)).unwrap().add(&term(ix, w3)).unwrap()
            };

            let (bxc, cxc, ixc, _) = fdr_cpu
                .refine_level_with_cls_feat(
                    &ins_cpu[0],
                    Some(&ins_cpu[1]),
                    ins_cpu[2].clone(),
                    ins_cpu[3].clone(),
                    Some(ins_cpu[4].clone()),
                    true,
                )
                .unwrap();
            let ixc = ixc.unwrap();
            let gc = eval_loss(&bxc, &cxc, &ixc, &wb, &wc, &wi).backward().unwrap();

            let ((bxg, cxg, ixg), gg) = with_autocast(amp, || {
                let (bx, cx, ix, _) = fdr_gpu
                    .refine_level_with_cls_feat(
                        &ins_gpu[0],
                        Some(&ins_gpu[1]),
                        ins_gpu[2].clone(),
                        ins_gpu[3].clone(),
                        Some(ins_gpu[4].clone()),
                        true,
                    )
                    .unwrap();
                let ix = ix.unwrap();
                let g = eval_loss(&bx, &cx, &ix, &wbg, &wcg, &wig).backward().unwrap();
                ((bx, cx, ix), g)
            });

            for (name, g, c) in [("box", &bxg, &bxc), ("cls", &cxg, &cxc), ("iou", &ixg, &ixc)] {
                assert_tensors_close(g, c, fwd_tol, &format!("{tag} fdr_edge {name}"));
            }
            for ((name, pc), (_, pg)) in
                fdr_cpu.named_parameters().into_iter().zip(fdr_gpu.named_parameters())
            {
                let (gv, cv) = (f32v(gg.get(&pg).unwrap()), f32v(gc.get(&pc).unwrap()));
                for (i, (&a, &bv)) in gv.iter().zip(&cv).enumerate() {
                    assert!(
                        a.is_finite() && bv.is_finite() && (a - bv).abs() <= bwd_tol + bwd_tol * bv.abs(),
                        "{tag} param.{name}[{i}]: {a} vs {bv} (tol={bwd_tol})"
                    );
                }
            }
        }
    }
}
