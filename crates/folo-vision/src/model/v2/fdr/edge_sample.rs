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

use super::super::{to_dtype_if_needed, to_f32};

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
    let run_bs = |bs: usize, out_bs: &mut [f32]| {
        let (bi, side) = (bs >> 2, bs & 3);
        let feat_b = &feat[bi * batch_feat..(bi + 1) * batch_feat];
        let off_s0 = bi * batch_off + side * hw;
        cpu_fwd_bs(feat_b, &off[off_s0..off_s0 + hw], out_bs, side, [c_e, h, w], offset_scale);
    };
    if total >= PAR_ELEMS_THRESHOLD {
        out.par_chunks_mut(side_out).enumerate().for_each(|(bs, out_bs)| run_bs(bs, out_bs));
    } else {
        for (bs, out_bs) in out.chunks_exact_mut(side_out).enumerate() {
            run_bs(bs, out_bs);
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
        to_dtype_if_needed(Tensor::zeros([b, 4 * c_e, h, w]), feat_dt)?
    } else {
        let _ng = no_grad();
        let (f_f32, o_f32) = (to_f32(feat.detach())?, to_f32(offsets.detach())?);
        let out_vec = f_f32.with_f32_slice(|fs| {
            o_f32.with_f32_slice(|os| fdr_edge_sample_cpu_fwd(fs, os, [b, c_e, h, w], c_off, offset_scale))
        })??;
        to_dtype_if_needed(Tensor::from_vec(out_vec, [b, 4 * c_e, h, w])?, feat_dt)?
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
            let df =
                need_feat.then(|| to_dtype_if_needed(Tensor::zeros([b, c_e, h, w]), feat_dt)).transpose()?;
            let doff =
                need_off.then(|| to_dtype_if_needed(Tensor::zeros([b, c_off, h, w]), off_dt)).transpose()?;
            return Ok(vec![df, doff]);
        }
        let (f_f32, o_f32, g_f32) =
            (to_f32(feat_saved.clone())?, to_f32(off_saved.clone())?, to_f32(g.detach())?);
        let mut df_vec = if need_feat { vec![0.0f32; b * c_e * hw] } else { Vec::new() };
        let mut do_vec = if need_off { vec![0.0f32; b * c_off * hw] } else { Vec::new() };

        let batch_feat = c_e * hw;
        let batch_off = c_off * hw;
        let batch_grad = 4 * c_e * hw;
        f_f32.with_f32_slice(|fs| {
            o_f32.with_f32_slice(|os| {
                g_f32.with_f32_slice(|gs| {
                    if out_elems >= PAR_ELEMS_THRESHOLD && b > 1 {
                        fn opt_chunks(
                            buf: &mut [f32],
                            need: bool,
                            stride: usize,
                            b: usize,
                        ) -> Vec<Option<&mut [f32]>> {
                            if need {
                                buf.chunks_mut(stride).map(Some).collect()
                            } else {
                                (0..b).map(|_| None).collect()
                            }
                        }
                        let (df_chunks, do_chunks) = (
                            opt_chunks(&mut df_vec, need_feat, batch_feat, b),
                            opt_chunks(&mut do_vec, need_off, batch_off, b),
                        );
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
            .then(|| to_dtype_if_needed(Tensor::from_vec(df_vec, [b, c_e, h, w])?, feat_dt))
            .transpose()?;
        let d_off = need_off
            .then(|| to_dtype_if_needed(Tensor::from_vec(do_vec, [b, c_off, h, w])?, off_dt))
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
    use crate::model::v2::fdr::{LoopedFdrHead, check_fdr_grad_and_backward, randomize_fdr};
    use crate::test_util::{assert_tensors_close, f32v, test_gpu_context};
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

            for (tag, dt, fwd_tol, df_tol, do_tol) in
                [("f32", DType::F32, 1e-5, 2e-5, 2e-5), ("f16", DType::F16, 2e-3, 2e-2, 5e-2)]
            {
                let prep = |t: &Tensor, on_gpu: bool, grad: bool| {
                    let t = if dt == DType::F16 { t.to_dtype(dt).unwrap() } else { t.clone() };
                    let t = if on_gpu { t.to_device(dev).unwrap() } else { t };
                    if grad { t.detach().requires_grad_() } else { t }
                };
                let (fc, oc, uc) =
                    (prep(&feat_cpu, false, true), prep(&off_cpu, false, true), prep(&up_cpu, false, false));
                let yc = fdr_edge_sample_scaled(&fc, &oc, scale).unwrap();
                let gc = yc.backward_with(&uc).unwrap();
                let (fg, og, ug) =
                    (prep(&feat_cpu, true, true), prep(&off_cpu, true, true), prep(&up_cpu, true, false));
                let yg = fdr_edge_sample_scaled(&fg, &og, scale).unwrap();
                let gg = yg.backward_with(&ug).unwrap();
                assert_eq!(
                    (yg.dtype(), gg.get(&fg).unwrap().dtype(), gg.get(&og).unwrap().dtype()),
                    (dt, dt, dt)
                );
                assert_tensors_close(&yg, &yc, fwd_tol, &format!("gpu {tag} edge fwd"));
                assert_tensors_close(
                    gg.get(&fg).unwrap(),
                    gc.get(&fc).unwrap(),
                    df_tol,
                    &format!("gpu {tag} edge df"),
                );
                assert_tensors_close(
                    gg.get(&og).unwrap(),
                    gc.get(&oc).unwrap(),
                    do_tol,
                    &format!("gpu {tag} edge do"),
                );
            }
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
        assert_eq!((edge.c_edge, edge.num_parameters() - base.num_parameters()), (8, 1_280));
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
        assert_eq!((edge_l.c_edge, edge_l.num_parameters() - base_l.num_parameters()), (16, 5_120));

        // 2. Step-0 exact identity (edge_proj is zero-initialized).
        let mut rng = Rng::seed(43);
        let [feat, feat_cls, bx0, cx0, ix0] = [(32, 1.0), (64, 1.0), (64, 2.0), (80, 2.0), (1, 1.0)]
            .map(|(c, lim)| Tensor::rand_uniform([2, c, 5, 6], -lim, lim, &mut rng));
        let run_ref = |h: &LoopedFdrHead| {
            h.refine_level_with_cls_feat(
                &feat,
                Some(&feat_cls),
                bx0.clone(),
                cx0.clone(),
                Some(ix0.clone()),
                false,
            )
            .unwrap()
        };
        let ((bx_b, cx_b, ix_b, _), (bx_e, cx_e, ix_e, _)) = (run_ref(&base), run_ref(&edge));
        assert_eq!(
            (f32v(&bx_e), f32v(&cx_e), f32v(&ix_e.unwrap())),
            (f32v(&bx_b), f32v(&cx_b), f32v(&ix_b.unwrap()))
        );
        // Also exact identity even after base delta weights are randomized, as long as edge_proj stays 0.
        randomize_fdr(&base, 0.2, 0.3, 0.15, &mut Rng::seed(44));
        randomize_fdr(&edge, 0.2, 0.3, 0.15, &mut Rng::seed(44));
        folo_nn::init::constant_(&edge.edge_proj.as_ref().unwrap().weight, 0.0).unwrap();
        let ((bx_b2, cx_b2, ix_b2, _), (bx_e2, cx_e2, ix_e2, _)) = (run_ref(&base), run_ref(&edge));
        for (nm, e, b) in
            [("box", &bx_e2, &bx_b2), ("cls", &cx_e2, &cx_b2), ("iou", &ix_e2.unwrap(), &ix_b2.unwrap())]
        {
            assert_tensors_close(e, b, 1e-6, &format!("zero edge_proj {nm} identity"));
        }

        // 3. End-to-end LoopedFdrHead finite-difference grad check with fdr_edge_sample = true (2 loops).
        check_fdr_grad_and_backward(true, 4, 47, 49, 0.25, 0.35);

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
            let mk_fdr = || {
                let h = LoopedFdrHead::new_with_options(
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
                randomize_fdr(&h, 0.2, 0.5, 0.2, &mut Rng::seed(7734));
                h
            };
            let (fdr_cpu, mut fdr_gpu) = (mk_fdr(), mk_fdr());
            fdr_gpu.to_device(dev).unwrap();
            let mut rng = Rng::seed(7735);
            let (b, h, w) = (2usize, 6usize, 7usize);
            let ins_cpu: [Tensor; 5] = [16, 12, 64, 5, 1]
                .map(|c| Tensor::rand_uniform([b, c, h, w], -1.0, 1.0, &mut rng).detach().requires_grad_());
            let to_gpu = |t: &Tensor| {
                let d = t.to_device(dev).unwrap();
                if amp { d.to_dtype(DType::F16).unwrap() } else { d }
            };
            let ins_gpu: [Tensor; 5] = ins_cpu.each_ref().map(|t| to_gpu(t).detach().requires_grad_());
            let ws_cpu = [64, 5, 1].map(|c| Tensor::randn([b, c, h, w], 0.0, 0.3, &mut rng));
            let ws_gpu = ws_cpu.each_ref().map(to_gpu);
            let run_fdr = |head: &LoopedFdrHead, ins: &[Tensor; 5], ws: &[Tensor; 3]| {
                let (bx, cx, ix, _) = head
                    .refine_level_with_cls_feat(
                        &ins[0],
                        Some(&ins[1]),
                        ins[2].clone(),
                        ins[3].clone(),
                        Some(ins[4].clone()),
                        true,
                    )
                    .unwrap();
                let ix = ix.unwrap();
                let term = |x: &Tensor, wt: &Tensor| {
                    x.mul(wt).unwrap().mean_all().unwrap().to_dtype(DType::F32).unwrap()
                };
                let g = term(&bx, &ws[0])
                    .add(&term(&cx, &ws[1]))
                    .unwrap()
                    .add(&term(&ix, &ws[2]))
                    .unwrap()
                    .backward()
                    .unwrap();
                ([bx, cx, ix], g)
            };
            let (out_c, gc) = run_fdr(&fdr_cpu, &ins_cpu, &ws_cpu);
            let (out_g, gg) = with_autocast(amp, || run_fdr(&fdr_gpu, &ins_gpu, &ws_gpu));
            for (name, g, c) in
                ["box", "cls", "iou"].into_iter().zip(&out_g).zip(&out_c).map(|((n, g), c)| (n, g, c))
            {
                assert_tensors_close(g, c, fwd_tol, &format!("{tag} fdr_edge {name}"));
            }
            for ((name, pc), (_, pg)) in
                fdr_cpu.named_parameters().into_iter().zip(fdr_gpu.named_parameters())
            {
                for (i, (&a, &bv)) in
                    f32v(gg.get(&pg).unwrap()).iter().zip(&f32v(gc.get(&pc).unwrap())).enumerate()
                {
                    assert!(
                        a.is_finite() && bv.is_finite() && (a - bv).abs() <= bwd_tol + bwd_tol * bv.abs(),
                        "{tag} param.{name}[{i}]: {a} vs {bv} (tol={bwd_tol})"
                    );
                }
            }
        }
    }
}
