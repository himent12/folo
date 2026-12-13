//! Fused AVX2+FMA `rms_norm` forward and backward CPU kernels, delegating to shared [`super`] loops.

use super::{chunked_sum_f64, norm_backward, norm_forward};
use crate::cpu::reduce::sum_sq_row;

/// Cold-path `f64` RMS statistic when `f32` mean-square overflows or underflows near `eps == 0`.
#[cold]
fn rms_rstd_f64(row: &[f32], eps: f32) -> f32 {
    let inv_d = 1.0 / row.len() as f64;
    let ms64 = chunked_sum_f64(row, |c| c.iter().map(|&v| (v as f64) * (v as f64)).sum()) * inv_d;
    (1.0 / (ms64 + eps as f64).sqrt()) as f32
}

#[inline]
fn rms_row_stats(row: &[f32], inv_d: f32, eps: f32) -> (f32, f32) {
    let ms = sum_sq_row(row) * inv_d;
    let r = if !ms.is_finite() || (ms < 1e-30 && eps < 1e-30) {
        rms_rstd_f64(row, eps)
    } else {
        1.0 / (ms + eps).sqrt()
    };
    (0.0, r)
}

/// RmsNorm forward over `[outer, d]`, returning `(y [outer*d], rstd [outer])`.
pub(crate) fn rms_norm(
    x: &[f32],
    weight: Option<&[f32]>,
    outer: usize,
    d: usize,
    eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    assert!(
        x.len() == outer.checked_mul(d).expect("rms_norm: outer * d overflow")
            && weight.is_none_or(|w| w.len() == d)
    );
    if outer == 0 || d == 0 {
        return (Vec::new(), Vec::new());
    }
    let (y, _, rstd) = norm_forward::<false>(x, weight, None, outer, d, eps, rms_row_stats);
    (y, rstd)
}

/// RmsNorm backward over `[outer, d]`, returning `(dx, dweight)`.
pub(crate) fn rms_norm_backward(
    x: &[f32],
    grad: &[f32],
    weight: Option<&[f32]>,
    rstd: &[f32],
    outer: usize,
    d: usize,
    need_weight: bool,
) -> (Vec<f32>, Option<Vec<f32>>) {
    let total = outer.checked_mul(d).expect("rms_norm_backward: outer * d overflow");
    assert!(
        x.len() == total && grad.len() == total && rstd.len() == outer && weight.is_none_or(|w| w.len() == d)
    );
    let (dx, dw, _) = norm_backward::<false>(x, grad, weight, &[], rstd, outer, d, need_weight, false);
    (dx, dw)
}
