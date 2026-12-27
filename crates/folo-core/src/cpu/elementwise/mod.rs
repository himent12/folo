//! Copies, casts and elementwise kernels.

#[cfg(target_arch = "x86_64")]
mod avx512_ops;
#[cfg(all(test, target_arch = "x86_64"))]
mod avx512_tests;
mod cat;
mod inplace_simd;
mod simd;
#[cfg(target_arch = "x86_64")]
mod simd_binary;
mod simd_log_tanh;
#[cfg(target_arch = "x86_64")]
mod simd_ops;
#[cfg(test)]
mod tests;
mod transpose;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod transpose_wasm;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm_ops;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm_simd;
mod where_cond;

use super::pool_alloc::alloc_uninit;
use super::{CHUNK, PAR_MIN};
use crate::Layout;
use crate::backend::{BinaryOp, UnaryOp};
use crate::cpu::{par_chunks, par_for};
use crate::layout::RowPlan;

pub(crate) use cat::cat_contiguous_slices;
pub(crate) use inplace_simd::{InplaceOp, add_slices_inplace, binary_inplace, mul_scalar_inplace};

#[cfg(target_arch = "x86_64")]
pub(crate) use avx512_ops::{gelu16, has_avx512f, silu16};
pub use simd::SILU_MAX_REL_ERR;
pub(crate) use simd::{exp_scalar, silu_bias_inplace, silu_epilogue_scalar};
#[cfg(target_arch = "x86_64")]
pub(crate) use simd::{exp8, silu_op8, silu8};
pub(crate) use simd_log_tanh::ln_scalar;
#[cfg(target_arch = "x86_64")]
pub(crate) use simd_log_tanh::{gelu8, ln8};
pub(crate) use transpose::{
    copy_strided_f32, copy_strided_f32_into, copy_strided_f32_into_slice, transpose_f32_2d,
    transpose_f32_2d_serial,
};
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(crate) use wasm_simd::{exp4 as exp4_wasm, ln4 as ln4_wasm, silu4 as silu4_wasm};
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) use where_cond::where3;
pub(crate) use where_cond::{where3_f32, where3_u8};

/// A raw pointer that may be shared across rayon tasks writing disjoint regions.
#[derive(Clone, Copy)]
pub(crate) struct SendPtr<T>(pub *mut T);
impl<T> SendPtr<T> {
    /// Extract the raw pointer without triggering disjoint field capture of `*mut T` inside `Sync` closures.
    #[inline(always)]
    pub(crate) fn ptr(self) -> *mut T {
        self.0
    }
}
// SAFETY: users guarantee disjoint access.
unsafe impl<T> Send for SendPtr<T> {}
// SAFETY: users guarantee disjoint access.
unsafe impl<T> Sync for SendPtr<T> {}

/// Run `f(chunk_index, chunk)` across `out` in parallel `CHUNK` pieces when large, or once serially.
#[inline]
pub(super) fn par_or_serial<T: Send>(out: &mut [T], f: impl Fn(usize, &mut [T]) + Sync) {
    if out.len() >= PAR_MIN {
        par_chunks(out, CHUNK, &f);
    } else {
        f(0, out);
    }
}

/// Fill `out` (contiguous, `plan.rows * plan.len` long) row by row, in parallel when large.
#[inline]
pub(crate) fn fill_rows<T: Send, const K: usize>(
    out: &mut [T],
    plan: &RowPlan<K>,
    f: impl Fn(&mut [T], [usize; K]) + Sync,
) {
    let len = plan.len;
    if len == 0 || plan.rows == 0 {
        return;
    }
    let run = |start: usize, rows_out: &mut [T]| {
        let end = start + rows_out.len() / len;
        let mut rows = rows_out.chunks_mut(len);
        plan.for_rows(start..end, |_, offs| f(rows.next().unwrap(), offs));
    };
    if out.len() < PAR_MIN {
        return run(0, out);
    }
    if plan.rows == 1 {
        let (base, inner) = (plan.base, plan.inner);
        return par_chunks(out, CHUNK, &|c, chunk| {
            f(chunk, std::array::from_fn(|k| base[k] + c * CHUNK * inner[k]));
        });
    }
    let rows_per_task = (CHUNK / len).max(1);
    par_chunks(out, rows_per_task * len, &|t, chunk| run(t * rows_per_task, chunk));
}

/// Dispatch a two-operand row kernel over `plan` serially or via rayon, guaranteeing `from < to` on every call.
#[inline]
pub(super) fn run_strided_rows(plan: &RowPlan<2>, row: impl Fn([usize; 2], usize, usize) + Sync) {
    let len = plan.len;
    if plan.rows == 0 || len == 0 {
        return;
    }
    let run = |start: usize, end: usize| plan.for_rows(start..end, |_, o| row(o, 0, len));
    if plan.rows * len < PAR_MIN {
        run(0, plan.rows);
    } else if plan.rows == 1 {
        let o = plan.base;
        par_for(len.div_ceil(CHUNK), &|t| row(o, t * CHUNK, ((t + 1) * CHUNK).min(len)));
    } else {
        let rows_per_task = (CHUNK / len).max(1);
        par_for(plan.rows.div_ceil(rows_per_task), &|t| {
            let start = t * rows_per_task;
            run(start, (start + rows_per_task).min(plan.rows));
        });
    }
}

/// Copy `src` through `plan` into a pre-sized contiguous slice `out`.
pub(super) fn copy_strided_with_plan<T: Copy + Send + Sync>(src: &[T], plan: &RowPlan<1>, out: &mut [T]) {
    let s = plan.inner[0];
    fill_rows(out, plan, |row, [o]| {
        if s == 1 {
            row.copy_from_slice(&src[o..o + row.len()]);
        } else if s == 0 {
            row.fill(src[o]);
        } else {
            for (i, v) in row.iter_mut().enumerate() {
                *v = src[o + i * s];
            }
        }
    });
}

/// Copy `src` through `layout` into a pre-sized contiguous slice `out`.
pub(super) fn copy_strided_into_slice<T: Copy + Send + Sync>(src: &[T], layout: &Layout, out: &mut [T]) {
    assert_eq!(out.len(), layout.numel(), "copy_strided_into: length mismatch");
    if out.is_empty() {
        return;
    }
    if let Some(r) = layout.contiguous_range() {
        let s = &src[r];
        par_or_serial(out, |c, chunk| chunk.copy_from_slice(&s[c * CHUNK..c * CHUNK + chunk.len()]));
        return;
    }
    let plan = RowPlan::<1>::new(layout.dims(), [layout.strides()], [layout.offset()]);
    copy_strided_with_plan(src, &plan, out);
}

/// A contiguous copy of the elements of `src` selected by `layout`.
pub(crate) fn copy_strided<T: Copy + Send + Sync + Default>(src: &[T], layout: &Layout) -> Vec<T> {
    if layout.numel() == 0 {
        return Vec::new();
    }
    if let Some(r) = layout.contiguous_range() {
        return src[r].to_vec();
    }
    copy_strided_into(src, layout, vec![T::default(); layout.numel()])
}

/// [`copy_strided`] into a caller-provided buffer of `layout.numel()` elements.
pub(crate) fn copy_strided_into<T: Copy + Send + Sync>(
    src: &[T],
    layout: &Layout,
    mut out: Vec<T>,
) -> Vec<T> {
    copy_strided_into_slice(src, layout, &mut out);
    out
}

/// Generic strided write/update `dst[i] = op(dst[i], src[i])` through two layouts of the same shape.
///
/// # Panics
/// If the shapes differ, if either layout reaches outside its buffer, or if `dst_layout` overlaps itself.
#[inline]
pub(super) fn strided_write_with<T: Copy + Send + Sync>(
    dst: &mut [T],
    dst_layout: &Layout,
    src: &[T],
    src_layout: &Layout,
    slice_vv: impl Fn(&mut [T], &[T]) + Sync,
    slice_vs: impl Fn(&mut [T], T) + Sync,
    scalar: impl Fn(T, T) -> T + Sync,
) {
    assert_eq!(dst_layout.shape(), src_layout.shape(), "strided write: shape mismatch");
    assert!(dst_layout.fits(dst.len()), "strided write: destination layout out of bounds");
    assert!(src_layout.fits(src.len()), "strided write: source layout out of bounds");
    assert!(dst_layout.is_non_overlapping(), "strided write: destination layout overlaps itself");
    if dst_layout.numel() == 0 {
        return;
    }
    if let (Some(rd), Some(rs)) = (dst_layout.contiguous_range(), src_layout.contiguous_range()) {
        let s = &src[rs];
        par_or_serial(&mut dst[rd], |c, chunk| slice_vv(chunk, &s[c * CHUNK..c * CHUNK + chunk.len()]));
        return;
    }
    let plan = RowPlan::<2>::new(
        dst_layout.dims(),
        [dst_layout.strides(), src_layout.strides()],
        [dst_layout.offset(), src_layout.offset()],
    );
    let [ds, ss] = plan.inner;
    let base = SendPtr(dst.as_mut_ptr());
    run_strided_rows(&plan, |o, from, to| {
        let p = &base;
        match (ds, ss) {
            (1, 1) => {
                // SAFETY: `dst_layout` fits inside `dst` and is injective; every task owns disjoint `(row, from..to)`.
                let d = unsafe { std::slice::from_raw_parts_mut(p.0.add(o[0] + from), to - from) };
                slice_vv(d, &src[o[1] + from..o[1] + to]);
            }
            (1, 0) => {
                // SAFETY: same disjointness and bounds guarantee as `(1, 1)`.
                let d = unsafe { std::slice::from_raw_parts_mut(p.0.add(o[0] + from), to - from) };
                slice_vs(d, src[o[1]]);
            }
            (_, 0) => {
                let sv = src[o[1]];
                for i in from..to {
                    // SAFETY: `dst_layout` fits inside `dst` and is injective; each `(row, i)` is unique.
                    unsafe {
                        let d = p.0.add(o[0] + i * ds);
                        *d = scalar(*d, sv);
                    }
                }
            }
            _ => {
                for i in from..to {
                    let sv = src[o[1] + i * ss];
                    // SAFETY: `dst_layout` fits inside `dst` and is injective; each `(row, i)` is unique.
                    unsafe {
                        let d = p.0.add(o[0] + i * ds);
                        *d = scalar(*d, sv);
                    }
                }
            }
        }
    });
}

/// Write `src` (read through `src_layout`) into `dst` through `dst_layout`.
pub(crate) fn copy_into<T: Copy + Send + Sync>(dst: &mut [T], dl: &Layout, src: &[T], sl: &Layout) {
    strided_write_with(dst, dl, src, sl, |d, s| d.copy_from_slice(s), |d, s| d.fill(s), |_, s| s);
}

/// `dst[i] = f(dst[i], src[i])` through two layouts of the same shape. Same panics as [`copy_into`].
#[cfg(test)]
pub(crate) fn fill_rows_inplace(
    dst: &mut [f32],
    dl: &Layout,
    src: &[f32],
    sl: &Layout,
    f: impl Fn(f32, f32) -> f32 + Sync,
) {
    strided_write_with(
        dst,
        dl,
        src,
        sl,
        |d, s| d.iter_mut().zip(s).for_each(|(dv, &sv)| *dv = f(*dv, sv)),
        |d, sv| d.iter_mut().for_each(|dv| *dv = f(*dv, sv)),
        &f,
    );
}

/// Map one strided `f32` operand to a contiguous output using a slice kernel for unit-stride rows.
#[inline]
pub(super) fn map1_with(
    x: &[f32],
    lx: &Layout,
    slice_fn: impl Fn(&[f32], &mut [f32]) + Sync,
    scalar_fn: impl Fn(f32) -> f32 + Sync,
) -> Vec<f32> {
    let n = lx.numel();
    let mut out = alloc_uninit(n);
    if n == 0 {
        return out;
    }
    if let Some(r) = lx.contiguous_range() {
        let x = &x[r];
        par_or_serial(&mut out, |c, o| slice_fn(&x[c * CHUNK..c * CHUNK + o.len()], o));
        return out;
    }
    let plan = RowPlan::<1>::new(lx.dims(), [lx.strides()], [lx.offset()]);
    let s = plan.inner[0];
    fill_rows(&mut out, &plan, |row, [o]| {
        if s == 1 {
            slice_fn(&x[o..o + row.len()], row);
        } else if s == 0 {
            row.fill(scalar_fn(x[o]));
        } else {
            for (i, r) in row.iter_mut().enumerate() {
                *r = scalar_fn(x[o + i * s]);
            }
        }
    });
    out
}

/// Map one strided `f32` operand to a contiguous output.
#[inline]
pub(crate) fn map1(x: &[f32], lx: &Layout, f: impl Fn(f32) -> f32 + Sync) -> Vec<f32> {
    map1_with(x, lx, |src, dst| dst.iter_mut().zip(src).for_each(|(o, &v)| *o = f(v)), &f)
}

/// Map two strided `f32` operands of the same logical shape using specialised `(1, 1)`, `(1, 0)`, `(0, 1)`
/// slice kernels and a scalar fallback for `(0, 0)` and general strides.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn map2_with(
    a: &[f32],
    la: &Layout,
    b: &[f32],
    lb: &Layout,
    vv: impl Fn(&[f32], &[f32], &mut [f32]) + Sync,
    vs: impl Fn(&[f32], f32, &mut [f32]) + Sync,
    sv: impl Fn(f32, &[f32], &mut [f32]) + Sync,
    scalar: impl Fn(f32, f32) -> f32 + Sync,
) -> Vec<f32> {
    let n = la.numel();
    let mut out = alloc_uninit(n);
    if n == 0 {
        return out;
    }
    if let (Some(ra), Some(rb)) = (la.contiguous_range(), lb.contiguous_range()) {
        let (a, b) = (&a[ra], &b[rb]);
        par_or_serial(&mut out, |c, o| {
            let r = c * CHUNK..c * CHUNK + o.len();
            vv(&a[r.clone()], &b[r], o);
        });
        return out;
    }
    let plan = RowPlan::<2>::new(la.dims(), [la.strides(), lb.strides()], [la.offset(), lb.offset()]);
    let [sa, sb] = plan.inner;
    fill_rows(&mut out, &plan, |row, [oa, ob]| {
        let len = row.len();
        match (sa, sb) {
            (1, 1) => vv(&a[oa..oa + len], &b[ob..ob + len], row),
            (1, 0) => vs(&a[oa..oa + len], b[ob], row),
            (0, 1) => sv(a[oa], &b[ob..ob + len], row),
            (0, 0) => row.fill(scalar(a[oa], b[ob])),
            _ => {
                for (i, r) in row.iter_mut().enumerate() {
                    *r = scalar(a[oa + i * sa], b[ob + i * sb]);
                }
            }
        }
    });
    out
}

/// Map two strided `f32` operands of the same logical shape to a contiguous output.
#[inline]
pub(crate) fn map2(
    a: &[f32],
    la: &Layout,
    b: &[f32],
    lb: &Layout,
    f: impl Fn(f32, f32) -> f32 + Sync,
) -> Vec<f32> {
    map2_with(
        a,
        la,
        b,
        lb,
        |a, b, o| o.iter_mut().zip(a).zip(b).for_each(|((r, &av), &bv)| *r = f(av, bv)),
        |a, bv, o| o.iter_mut().zip(a).for_each(|(r, &av)| *r = f(av, bv)),
        |av, b, o| o.iter_mut().zip(b).for_each(|(r, &bv)| *r = f(av, bv)),
        &f,
    )
}

/// `maxNum` with explicit tie-to-right-operand semantics (`if a > b || b.is_nan() { a } else { b }`).
#[inline(always)]
pub(super) fn max_num(a: f32, b: f32) -> f32 {
    if a > b || b.is_nan() { a } else { b }
}

/// `minNum` with explicit tie-to-right-operand semantics (`if a < b || b.is_nan() { a } else { b }`).
#[inline(always)]
pub(super) fn min_num(a: f32, b: f32) -> f32 {
    if a < b || b.is_nan() { a } else { b }
}

#[inline(always)]
pub(super) fn mask(b: bool) -> f32 {
    if b { 1.0 } else { 0.0 }
}

#[inline(always)]
pub(super) fn sign(x: f32) -> f32 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

#[inline(always)]
pub(super) fn hardswish_scalar(v: f32) -> f32 {
    v * (v + 3.0).clamp(0.0, 6.0) * (1.0 / 6.0)
}

#[inline(always)]
pub(super) fn hardswish_bwd_scalar(x: f32, g: f32) -> f32 {
    if x < -3.0 {
        0.0
    } else if x > 3.0 {
        g
    } else {
        g * (2.0 * x + 3.0) * (1.0 / 6.0)
    }
}

/// `e^x` to about 1 ulp over the whole finite range (including subnormal results), branch-free for auto-vectorisation.
#[inline(always)]
pub fn fast_exp(x: f32) -> f32 {
    let xc = x.clamp(-104.0, 89.0);
    let magic = 12_582_912.0f32;
    let n = (xc * std::f32::consts::LOG2_E + magic) - magic;
    let r = xc - n * 0.693_359_4 - n * -2.121_944_4e-4;
    let mut p = 1.987_569_1e-4f32;
    p = p * r + 1.398_199_9e-3;
    p = p * r + 8.333_452e-3;
    p = p * r + 4.166_579_6e-2;
    p = p * r + 1.666_666_5e-1;
    p = p * r + 0.5;
    let y = p * r * r + r + 1.0;
    let ni = n as i32;
    let n1 = ni >> 1;
    let n2 = ni - n1;
    let s1 = f32::from_bits(((n1 + 127) as u32) << 23);
    let s2 = f32::from_bits(((n2 + 127) as u32) << 23);
    let v = y * s1 * s2;
    if x.is_nan() { x } else { v }
}

/// `x · sigmoid(x)`: bitwise identical to `Tensor::silu` on the CPU for all non-NaN inputs (NaN stays NaN).
#[inline(always)]
pub fn silu(x: f32) -> f32 {
    simd::silu_scalar(x)
}

/// `g · silu'(x)`: bitwise identical to the CPU backward of `Tensor::silu` for all non-NaN inputs.
#[inline(always)]
pub fn silu_backward(x: f32, g: f32) -> f32 {
    simd::silu_bwd_scalar(x, g)
}

/// `v[i] = op(v[i] + bias)` in place (`op = None`: just the bias), for fused epilogues.
pub(crate) fn bias_act_inplace(op: Option<UnaryOp>, bias: f32, v: &mut [f32]) {
    #[inline(always)]
    fn go(v: &mut [f32], bias: f32, f: impl Fn(f32) -> f32) {
        v.iter_mut().for_each(|x| *x = f(*x + bias));
    }
    if op.is_none() && bias == 0.0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if avx512_ops::try_bias_act_inplace_avx512(op, bias, v) {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if simd_ops::try_bias_act_inplace_avx2(op, bias, v) {
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if wasm_ops::try_bias_act_inplace_wasm(op, bias, v) {
        return;
    }
    match op {
        None => go(v, bias, |x| x),
        Some(UnaryOp::Silu) => simd::silu_bias_inplace(v, bias),
        Some(UnaryOp::Relu) => go(v, bias, |x| max_num(x, 0.0)),
        Some(UnaryOp::Sigmoid) => simd::sigmoid_bias_inplace(v, bias),
        Some(UnaryOp::Tanh) => simd_log_tanh::tanh_bias_inplace(v, bias),
        Some(UnaryOp::Gelu) => simd_log_tanh::gelu_bias_inplace(v, bias),
        Some(UnaryOp::LeakyRelu(a)) => go(v, bias, |x| if x > 0.0 { x } else { a * x }),
        Some(UnaryOp::Hardswish) => go(v, bias, hardswish_scalar),
        Some(op) => {
            go(v, bias, |x| x);
            let y = unary(op, v, &Layout::contiguous(crate::Shape::new(&[v.len()])));
            v.copy_from_slice(&y);
            super::recycle(y);
        }
    }
}

/// The error function, to about 1 ulp in `f32`: Taylor series near 0, Numerical Recipes Chebyshev `erfc` beyond.
#[inline]
pub(crate) fn erf(x: f32) -> f32 {
    let z = (x as f64).abs();
    let r = if z < 0.5 {
        let (z2, mut term, mut sum) = (z * z, z, z);
        for n in 1..9 {
            term *= -z2 / n as f64;
            sum += term / (2 * n + 1) as f64;
        }
        sum * std::f64::consts::FRAC_2_SQRT_PI
    } else {
        let t = 1.0 / (1.0 + 0.5 * z);
        let p = -1.265_512_23
            + t * (1.000_023_68
                + t * (0.374_091_96
                    + t * (0.096_784_18
                        + t * (-0.186_288_06
                            + t * (0.278_868_07
                                + t * (-1.135_203_98
                                    + t * (1.488_515_87 + t * (-0.822_152_23 + t * 0.170_872_77))))))));
        1.0 - t * (-z * z + p).exp()
    };
    if x.is_nan() { x } else { (r as f32).copysign(x) }
}

/// Apply a unary op.
pub(crate) fn unary(op: UnaryOp, x: &[f32], lx: &Layout) -> Vec<f32> {
    #[cfg(target_arch = "x86_64")]
    if let Some(out) = avx512_ops::try_unary_avx512(op, x, lx) {
        return out;
    }
    #[cfg(target_arch = "x86_64")]
    if let Some(out) = simd_ops::try_unary_avx2(op, x, lx) {
        return out;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(out) = wasm_ops::try_unary_wasm(op, x, lx) {
        return out;
    }
    use UnaryOp::*;
    match op {
        Neg => map1(x, lx, |v| -v),
        Abs => map1(x, lx, f32::abs),
        Exp => map1_with(x, lx, simd::exp_slice, simd::exp_scalar),
        Log => map1_with(x, lx, simd_log_tanh::ln_slice, simd_log_tanh::ln_scalar),
        Sqrt | PowScalar(0.5) => map1(x, lx, f32::sqrt),
        Rsqrt => map1(x, lx, |v| 1.0 / v.sqrt()),
        Recip => map1(x, lx, |v| 1.0 / v),
        Square | PowScalar(2.0) => map1(x, lx, |v| v * v),
        Sin => map1(x, lx, f32::sin),
        Cos => map1(x, lx, f32::cos),
        Tanh => map1_with(x, lx, simd_log_tanh::tanh_slice, simd_log_tanh::tanh_scalar),
        Atan => map1(x, lx, f32::atan),
        Asin => map1(x, lx, f32::asin),
        Acos => map1(x, lx, f32::acos),
        Erf => map1(x, lx, erf),
        Sigmoid => map1_with(x, lx, simd::sigmoid_slice, simd::sigmoid_scalar),
        Silu => map1_with(x, lx, simd::silu_slice, simd::silu_scalar),
        Gelu => map1_with(x, lx, simd_log_tanh::gelu_slice, simd_log_tanh::gelu_scalar),
        Relu => map1(x, lx, |v| max_num(v, 0.0)),
        LeakyRelu(a) => map1(x, lx, move |v| if v > 0.0 { v } else { a * v }),
        Hardswish => map1(x, lx, hardswish_scalar),
        Softplus => map1_with(x, lx, simd_log_tanh::softplus_slice, simd_log_tanh::softplus_scalar),
        Clamp(lo, hi) => map1(x, lx, move |v| min_num(max_num(v, lo), hi)),
        PowScalar(p) => map1(x, lx, move |v| v.powf(p)),
        AddScalar(c) => map1(x, lx, move |v| v + c),
        MulScalar(c) => map1(x, lx, move |v| v * c),
        RSubScalar(c) => map1(x, lx, move |v| c - v),
        RDivScalar(c) => map1(x, lx, move |v| c / v),
        DivScalar(c) => map1(x, lx, move |v| v / c),
        MaxScalar(c) => map1(x, lx, move |v| max_num(v, c)),
        MinScalar(c) => map1(x, lx, move |v| min_num(v, c)),
        Floor => map1(x, lx, f32::floor),
        Ceil => map1(x, lx, f32::ceil),
        Round => map1(x, lx, f32::round),
        Sign => map1(x, lx, sign),
    }
}

/// `grad * op'(x)`.
pub(crate) fn unary_backward(op: UnaryOp, x: &[f32], lx: &Layout, g: &[f32], lg: &Layout) -> Vec<f32> {
    #[cfg(target_arch = "x86_64")]
    if let Some(out) = simd_ops::try_unary_backward_avx2(op, x, lx, g, lg) {
        return out;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(out) = wasm_ops::try_unary_backward_wasm(op, x, lx, g, lg) {
        return out;
    }
    macro_rules! bwd_s {
        ($sl:path, $bc:path, $d:path) => {
            map2_with(
                x,
                lx,
                g,
                lg,
                $sl,
                $bc,
                |av, b, o| {
                    let d = $d(av);
                    o.iter_mut().zip(b).for_each(|(r, &bv)| *r = bv * d);
                },
                |av, bv| bv * $d(av),
            )
        };
    }
    use UnaryOp::*;
    match op {
        Neg | RSubScalar(_) => map2(x, lx, g, lg, |_, g| -g),
        Abs => map2(x, lx, g, lg, |x, g| g * sign(x)),
        Exp => bwd_s!(simd::exp_bwd_slice, simd::exp_bwd_broadcast_g, simd::exp_scalar),
        Log => map2_with(
            x,
            lx,
            g,
            lg,
            simd_log_tanh::log_bwd_slice,
            simd_log_tanh::log_bwd_broadcast_g,
            |av, b, o| o.iter_mut().zip(b).for_each(|(r, &bv)| *r = bv / av),
            simd_log_tanh::log_bwd_scalar,
        ),
        Sqrt => map2(x, lx, g, lg, |x, g| g * 0.5 / x.sqrt()),
        Rsqrt => map2(x, lx, g, lg, |x, g| -0.5 * g / x.sqrt() / x),
        Recip => map2(x, lx, g, lg, |x, g| -(g / x) / x),
        Square => map2(x, lx, g, lg, |x, g| 2.0 * x * g),
        Sin => map2(x, lx, g, lg, |x, g| g * x.cos()),
        Cos => map2(x, lx, g, lg, |x, g| -g * x.sin()),
        Tanh => bwd_s!(
            simd_log_tanh::tanh_bwd_slice,
            simd_log_tanh::tanh_bwd_broadcast_g,
            simd_log_tanh::tanh_deriv_scalar
        ),
        Atan => {
            map2(x, lx, g, lg, |x, g| if x.abs() > 1.0 { (g / x) / (x + 1.0 / x) } else { g / (1.0 + x * x) })
        }
        Asin => map2(x, lx, g, lg, |x, g| g / ((1.0 - x) * (1.0 + x)).sqrt()),
        Acos => map2(x, lx, g, lg, |x, g| -g / ((1.0 - x) * (1.0 + x)).sqrt()),
        Erf => map2(x, lx, g, lg, |x, g| {
            (g as f64 * std::f64::consts::FRAC_2_SQRT_PI * (-(x as f64) * (x as f64)).exp()) as f32
        }),
        Sigmoid => bwd_s!(simd::sigmoid_bwd_slice, simd::sigmoid_bwd_broadcast_g, simd::sigmoid_deriv_scalar),
        Silu => bwd_s!(simd::silu_bwd_slice, simd::silu_bwd_broadcast_g, simd::silu_deriv_scalar),
        Gelu => bwd_s!(
            simd_log_tanh::gelu_bwd_slice,
            simd_log_tanh::gelu_bwd_broadcast_g,
            simd_log_tanh::gelu_deriv_scalar
        ),
        Relu => map2(x, lx, g, lg, |x, g| if x > 0.0 { g } else { 0.0 }),
        LeakyRelu(a) => map2(x, lx, g, lg, move |x, g| if x > 0.0 { g } else { a * g }),
        Hardswish => map2(x, lx, g, lg, hardswish_bwd_scalar),
        Softplus => bwd_s!(simd::softplus_bwd_slice, simd::softplus_bwd_broadcast_g, simd::sigmoid_scalar),
        Clamp(lo, hi) => map2(x, lx, g, lg, move |x, g| if x >= lo && x <= hi { g } else { 0.0 }),
        PowScalar(p) => map2(x, lx, g, lg, move |x, g| if p == 0.0 { 0.0 } else { g * p * x.powf(p - 1.0) }),
        AddScalar(_) => map2(x, lx, g, lg, |_, g| g),
        MulScalar(c) => map2(x, lx, g, lg, move |_, g| g * c),
        RDivScalar(c) => map2(x, lx, g, lg, move |x, g| -(g * (c / x)) / x),
        DivScalar(c) => map2(x, lx, g, lg, move |_, g| g / c),
        MaxScalar(c) => map2(x, lx, g, lg, move |x, g| if x >= c { g } else { 0.0 }),
        MinScalar(c) => map2(x, lx, g, lg, move |x, g| if x <= c { g } else { 0.0 }),
        Floor | Ceil | Round | Sign => map2(x, lx, g, lg, |_, _| 0.0),
    }
}

/// Apply a binary op to two operands already broadcast to the output shape.
pub(crate) fn binary(op: BinaryOp, a: &[f32], la: &Layout, b: &[f32], lb: &Layout) -> Vec<f32> {
    #[cfg(target_arch = "x86_64")]
    if let Some(out) = avx512_ops::try_binary_avx512(op, a, la, b, lb) {
        return out;
    }
    #[cfg(target_arch = "x86_64")]
    if let Some(out) = simd_binary::try_binary_avx2(op, a, la, b, lb) {
        return out;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(out) = wasm_simd::try_binary_wasm(op, a, la, b, lb) {
        return out;
    }
    use BinaryOp::*;
    match op {
        Add => map2(a, la, b, lb, |a, b| a + b),
        Sub => map2(a, la, b, lb, |a, b| a - b),
        Mul => map2(a, la, b, lb, |a, b| a * b),
        Div => map2(a, la, b, lb, |a, b| a / b),
        Pow => map2(a, la, b, lb, f32::powf),
        Maximum => map2(a, la, b, lb, max_num),
        Minimum => map2(a, la, b, lb, min_num),
        Atan2 => map2(a, la, b, lb, f32::atan2),
        Eq => map2(a, la, b, lb, |a, b| mask(a == b)),
        Ne => map2(a, la, b, lb, |a, b| mask(a != b)),
        Gt => map2(a, la, b, lb, |a, b| mask(a > b)),
        Ge => map2(a, la, b, lb, |a, b| mask(a >= b)),
        Lt => map2(a, la, b, lb, |a, b| mask(a < b)),
        Le => map2(a, la, b, lb, |a, b| mask(a <= b)),
    }
}
