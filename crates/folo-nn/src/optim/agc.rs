//! Adaptive Gradient Clipping (AGC; Brock et al. 2021, NFNet).
//!
//! Clips each output unit's gradient L2 norm proportionally to the corresponding parameter unit's L2 norm:
//!
//! ```text
//! ||W_i||_F^* = max(||W_i||_F, eps)
//! G_i <- (clip_factor * ||W_i||_F^* / ||G_i||_F) * G_i    if ||G_i||_F > clip_factor * ||W_i||_F^*
//! ```
//!
//! For tensors of rank >= 2 (`[out_c, in_c, kH, kW]` convolutions or `[out_f, in_f]` linear weights), axis `0`
//! indexes the output units; for 1-D or 0-D tensors, the whole tensor is treated as one unit (or skipped when
//! `skip_1d` is set in [`super::GradAccumulator::clip_grad_agc`]).
//!
//! Unit norms are accumulated in `f64` (exact, overflow- and underflow-free across the entire finite `f32`
//! range). Units with non-finite weights or gradients are left untouched so upstream NaN/Inf detection is
//! preserved.

use folo_core::{DType, Tensor, no_grad};

use super::cpu_fast_disjoint;
use super::simd::{scale_slice_f64, sum_sq_f64_slice};
use crate::Result;

/// Default AGC clipping factor `lambda` from Brock et al. 2021 (`0.01`).
pub const AGC_DEFAULT_CLIP_FACTOR: f64 = 0.01;
/// Default AGC weight-norm floor `eps` from Brock et al. 2021 (`1e-3`).
pub const AGC_DEFAULT_EPS: f64 = 1e-3;

/// Summary statistics returned by [`clip_grad_agc_tensor`] and [`super::GradAccumulator::clip_grad_agc`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AgcStats {
    /// Number of units whose gradient was scaled down.
    pub clipped_units: usize,
    /// Total number of units inspected (excluding skipped 1-D/0-D parameters or zero-element tensors).
    pub total_units: usize,
    /// Maximum pre-clipping norm ratio `||G_i||_F / max(||W_i||_F, eps)` across inspected units
    /// (`0.0` if no units were inspected; `NaN` if any inspected unit had non-finite `W` or `G`;
    /// `+Inf` if any finite unit had `max(||W_i||_F, eps) == 0` with `||G_i||_F > 0`).
    pub max_ratio: f64,
}

impl AgcStats {
    #[inline]
    pub(crate) fn merge(self, other: Self) -> Self {
        let max_ratio = if self.max_ratio.is_nan() || other.max_ratio.is_nan() {
            f64::NAN
        } else {
            self.max_ratio.max(other.max_ratio)
        };
        Self {
            clipped_units: self.clipped_units + other.clipped_units,
            total_units: self.total_units + other.total_units,
            max_ratio,
        }
    }
}

/// Validate `clip_factor` (`finite && > 0`) and `eps` (`finite && >= 0`).
pub(crate) fn validate_agc_params(clip_factor: f64, eps: f64) -> Result<()> {
    invalid_if!(
        !(clip_factor.is_finite() && clip_factor > 0.0),
        "clip_grad_agc: clip_factor must be finite and > 0, got {clip_factor}"
    );
    invalid_if!(!(eps.is_finite() && eps >= 0.0), "clip_grad_agc: eps must be finite and >= 0, got {eps}");
    Ok(())
}

/// Core per-unit AGC pass over contiguous `F32` slices `w` and `g` partitioned into `num_units` equal chunks.
fn agc_slices(w: &[f32], g: &mut [f32], num_units: usize, clip_factor: f64, eps: f64) -> AgcStats {
    debug_assert_eq!(w.len(), g.len());
    if num_units == 0 || w.is_empty() {
        return AgcStats::default();
    }
    let unit_len = w.len() / num_units;
    debug_assert_eq!(unit_len * num_units, w.len());

    let (mut clipped, mut max_ratio) = (0usize, 0.0f64);
    for (wu, gu) in w.chunks_exact(unit_len).zip(g.chunks_exact_mut(unit_len)) {
        let (w_norm, g_norm) = (sum_sq_f64_slice(wu).sqrt(), sum_sq_f64_slice(gu).sqrt());
        if !w_norm.is_finite() || !g_norm.is_finite() {
            max_ratio = f64::NAN;
            continue;
        }
        let w_star = w_norm.max(eps);
        let ratio = if w_star > 0.0 {
            g_norm / w_star
        } else if g_norm > 0.0 {
            f64::INFINITY
        } else {
            0.0
        };
        if !max_ratio.is_nan() && ratio > max_ratio {
            max_ratio = ratio;
        }
        let max_norm = clip_factor * w_star;
        if g_norm > max_norm {
            scale_slice_f64(gu, max_norm / g_norm);
            clipped += 1;
        }
    }
    AgcStats { clipped_units: clipped, total_units: num_units, max_ratio }
}

/// Apply Adaptive Gradient Clipping (Brock et al. 2021) in place to `grad` given its parameter `param`.
///
/// - Rank >= 2 tensors are partitioned along axis `0` (`dims[0]` units).
/// - Rank <= 1 tensors are treated as a single unit.
/// - Works on CPU (zero-copy fast path for contiguous `F32`) and on any other device (bit-exact `f64`
///   unit norm evaluation).
/// - Leaves units with non-finite weights or gradients untouched.
///
/// # Errors
/// Returns [`Error::Invalid`](crate::Error::Invalid) if `clip_factor` is not finite/`> 0`, `eps` is not finite/`>= 0`, `param` and
/// `grad` differ in shape/device, or either tensor is not `F32`.
pub fn clip_grad_agc_tensor(param: &Tensor, grad: &Tensor, clip_factor: f64, eps: f64) -> Result<AgcStats> {
    validate_agc_params(clip_factor, eps)?;
    for (name, t) in [("param", param), ("grad", grad)] {
        invalid_if!(t.dtype() != DType::F32, "clip_grad_agc: {name} dtype is {}, expected f32", t.dtype());
    }
    invalid_if!(
        param.shape() != grad.shape(),
        "clip_grad_agc: shape mismatch param {:?} vs grad {:?}",
        param.dims(),
        grad.dims()
    );
    invalid_if!(
        param.device() != grad.device(),
        "clip_grad_agc: device mismatch param {:?} vs grad {:?}",
        param.device(),
        grad.device()
    );
    if param.numel() == 0 {
        return Ok(AgcStats::default());
    }
    let dims = param.dims();
    let num_units = if dims.len() >= 2 { dims[0] } else { 1 };
    let _g = no_grad();

    if cpu_fast_disjoint(&[grad], param) {
        return Ok(param
            .with_f32_slice(|ws| grad.update_f32(|gs| agc_slices(ws, gs, num_units, clip_factor, eps)))??);
    }

    // Aliased CPU storage, non-contiguous tensor, or device tensor: evaluate exact f64 per-unit norms on host
    // and write back only when at least one unit was clipped.
    let w_vec = param.to_vec::<f32>()?;
    let mut g_vec = grad.to_vec::<f32>()?;
    let stats = agc_slices(&w_vec, &mut g_vec, num_units, clip_factor, eps);
    if stats.clipped_units > 0 {
        grad.copy_from(&Tensor::from_vec(g_vec, grad.shape().clone())?.to_device(grad.device())?)?;
    }
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optim::{GradAccumulator, GradSource};
    use folo_core::{Grads, rng::Rng};

    #[test]
    fn agc_across_tensors_matches_one_tensor_at_a_time_for_any_thread_count() {
        let mut rng = Rng::seed(44);
        let shapes: [&[usize]; 7] =
            [&[64, 32, 3, 3], &[128, 300], &[7, 5], &[300], &[256, 128], &[0, 4], &[96, 1, 5, 5]];
        let params: Vec<_> =
            shapes.iter().map(|s| Tensor::randn(*s, 0.0, 0.1, &mut rng).requires_grad_()).collect();
        let grads: Vec<_> = shapes.iter().map(|s| Tensor::randn(*s, 0.0, 2e-3, &mut rng)).collect();
        assert!(params.iter().map(Tensor::numel).sum::<usize>() > crate::optim::PAR_THRESHOLD);
        let bits = |t: &Tensor| t.to_vec::<f32>().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for skip_1d in [false, true] {
            let (mut want, mut want_stats) = (Vec::new(), AgcStats::default());
            for (p, g) in params.iter().zip(&grads) {
                let g = g.mul_scalar(1.0).unwrap();
                if !(skip_1d && p.dims().len() < 2) {
                    want_stats = want_stats.merge(clip_grad_agc_tensor(p, &g, 0.02, 1e-3).unwrap());
                }
                want.push(bits(&g));
            }
            assert!(want_stats.clipped_units > 0 && want_stats.clipped_units < want_stats.total_units);
            for threads in [1, 4] {
                let mut acc = GradAccumulator::new(&params);
                let mut all = Grads::default();
                params.iter().zip(&grads).for_each(|(p, g)| all.insert(p, g.clone()));
                acc.add(&all).unwrap();
                let stats =
                    crate::test_device::in_threads(threads, || acc.clip_grad_agc(0.02, 1e-3, skip_1d));
                assert_eq!(stats.unwrap(), want_stats, "{threads} threads");
                let got: Vec<_> = params.iter().map(|p| bits(acc.grad(p).unwrap())).collect();
                assert_eq!(got, want, "{threads} threads");
            }
        }
    }

    #[test]
    fn agc_per_unit_math_conv_skip1d_and_edge_cases() {
        let w = Tensor::from_slice(&[3.0f32, 4.0, 0.0, 0.0, 0.0, 0.0], [2, 3]).unwrap();
        let g = Tensor::from_slice(&[6.0f32, 8.0, 0.0, 0.0, 3e-4, 4e-4], [2, 3]).unwrap();
        let st = clip_grad_agc_tensor(&w, &g, 0.1, 1e-2).unwrap();
        assert_eq!((st.clipped_units, st.total_units), (1, 2));
        assert!((st.max_ratio - 2.0).abs() < 1e-12);
        let gv = g.to_vec::<f32>().unwrap();
        assert!((gv[0] - 0.3).abs() < 1e-6 && (gv[1] - 0.4).abs() < 1e-6 && gv[2] == 0.0 && gv[4] == 3e-4);

        let mut rng = Rng::seed(42);
        let (w4, b1) = (
            Tensor::rand_uniform([4, 2, 3, 3], -1.0, 1.0, &mut rng).requires_grad_(),
            Tensor::zeros([4]).requires_grad_(),
        );
        let mut grads = Grads::default();
        grads.insert(&w4, Tensor::full([4, 2, 3, 3], 10.0));
        grads.insert(&b1, Tensor::full([4], 10.0));
        for (skip_1d, want_units) in [(true, 4), (false, 5)] {
            let mut acc = GradAccumulator::new(&[w4.clone(), b1.clone()]);
            acc.add(&grads).unwrap();
            let s = acc.clip_grad_agc(0.01, 1e-3, skip_1d).unwrap();
            assert_eq!((s.total_units, s.clipped_units), (want_units, want_units));
            let bv = acc.grad(&b1).unwrap().to_vec::<f32>().unwrap();
            if skip_1d {
                assert_eq!(bv, vec![10.0; 4]);
                let (wv, gv) = (w4.to_vec::<f32>().unwrap(), acc.grad(&w4).unwrap().to_vec::<f32>().unwrap());
                for c in 0..4 {
                    let wn = sum_sq_f64_slice(&wv[c * 18..(c + 1) * 18]).sqrt().max(1e-3);
                    assert!(
                        (sum_sq_f64_slice(&gv[c * 18..(c + 1) * 18]).sqrt() - 0.01 * wn).abs() < 1e-5 * wn
                    );
                }
            } else {
                assert!((sum_sq_f64_slice(&bv).sqrt() - 1e-5).abs() < 1e-8);
            }
        }

        // Subnormal scale, Inf grad, aliased param==grad, zero weight eps==0, NaN weight, non-contiguous, empty & invalid.
        let (wt, gh) = (
            Tensor::from_slice(&[1e-20f32, 0.0], [1, 2]).unwrap(),
            Tensor::from_slice(&[1e35f32, 0.0], [1, 2]).unwrap(),
        );
        assert_eq!(clip_grad_agc_tensor(&wt, &gh, 0.01, 0.0).unwrap().clipped_units, 1);
        assert!((gh.to_vec::<f32>().unwrap()[0] - 1e-22).abs() < 1e-25);

        let (w2, gi) = (
            Tensor::from_slice(&[1.0f32, 0.0, 1.0, 0.0], [2, 2]).unwrap(),
            Tensor::from_slice(&[f32::INFINITY, 1.0, 100.0, 0.0], [2, 2]).unwrap(),
        );
        let st_nf = clip_grad_agc_tensor(&w2, &gi, 0.1, 1e-3).unwrap();
        let gvi = gi.to_vec::<f32>().unwrap();
        assert!(
            st_nf.clipped_units == 1
                && st_nf.max_ratio.is_nan()
                && gvi[0].is_infinite()
                && (gvi[2] - 0.1).abs() < 1e-6
        );

        let aliased = Tensor::from_slice(&[3.0f32, 4.0], [1, 2]).unwrap();
        assert_eq!(clip_grad_agc_tensor(&aliased, &aliased, 0.5, 1e-3).unwrap().clipped_units, 1);
        let av = aliased.to_vec::<f32>().unwrap();
        assert!((av[0] - 1.5).abs() < 1e-6 && (av[1] - 2.0).abs() < 1e-6);

        let (wz, gz) = (Tensor::zeros([2, 2]), Tensor::from_slice(&[3.0f32, 4.0, 0.0, 0.0], [2, 2]).unwrap());
        let st_z = clip_grad_agc_tensor(&wz, &gz, 0.01, 0.0).unwrap();
        assert!(
            st_z.clipped_units == 1
                && st_z.max_ratio == f64::INFINITY
                && gz.to_vec::<f32>().unwrap() == [0.0; 4]
        );
        let st_zz = clip_grad_agc_tensor(&wz, &gz, 0.01, 0.0).unwrap();
        assert_eq!((st_zz.clipped_units, st_zz.max_ratio), (0, 0.0));

        let (wn, gok) = (
            Tensor::from_slice(&[f32::NAN, 1.0], [1, 2]).unwrap(),
            Tensor::from_slice(&[10.0f32, 0.0], [1, 2]).unwrap(),
        );
        let st_wn = clip_grad_agc_tensor(&wn, &gok, 0.1, 1e-3).unwrap();
        assert!(
            st_wn.clipped_units == 0
                && st_wn.max_ratio.is_nan()
                && gok.to_vec::<f32>().unwrap() == [10.0, 0.0]
        );

        let w_nc = Tensor::from_slice(&[3.0f32, 0.0, 4.0, 0.0], [2, 2]).unwrap().t().unwrap();
        let g_nc = Tensor::from_slice(&[6.0f32, 0.0, 8.0, 0.0], [2, 2]).unwrap().t().unwrap();
        assert_eq!(clip_grad_agc_tensor(&w_nc, &g_nc, 0.1, 1e-3).unwrap().clipped_units, 1);
        let gv_nc = g_nc.to_vec::<f32>().unwrap();
        assert!((gv_nc[0] - 0.3).abs() < 1e-6 && (gv_nc[1] - 0.4).abs() < 1e-6);

        let empty = Tensor::zeros([0, 4]);
        assert_eq!(clip_grad_agc_tensor(&empty, &empty, 0.01, 1e-3).unwrap(), AgcStats::default());
        for (cf, eps) in [(0.0, 1e-3), (-0.1, 1e-3), (f64::NAN, 1e-3), (0.01, -1e-3), (0.01, f64::INFINITY)] {
            assert!(clip_grad_agc_tensor(&w2, &w2, cf, eps).is_err());
        }
        assert!(clip_grad_agc_tensor(&w2, &Tensor::zeros([2, 3]), 0.01, 1e-3).is_err());
    }
}
