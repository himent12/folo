//! SIMD-accelerated in-place broadcast and contiguous elementwise updates (`dst op= src`, `dst += alpha * src`,
//! `dst *= c`) for x86_64 AVX2 and WebAssembly SIMD128, bitwise identical to scalar IEEE-754 arithmetic.

use super::{par_or_serial, strided_write_with};
use crate::Layout;

/// In-place binary update applied by [`binary_inplace`].
#[derive(Clone, Copy, Debug)]
pub(crate) enum InplaceOp {
    Add,
    Sub,
    Mul,
    Div,
    /// `dst[i] += alpha * src[i]` (non-FMA, bitwise identical across AVX2, Wasm SIMD128, and scalar).
    AddScaled(f32),
}

#[inline(always)]
fn apply_scalar(op: InplaceOp, a: f32, b: f32) -> f32 {
    match op {
        InplaceOp::Add => a + b,
        InplaceOp::Sub => a - b,
        InplaceOp::Mul => a * b,
        InplaceOp::Div => a / b,
        InplaceOp::AddScaled(alpha) => a + alpha * b,
    }
}

#[inline]
fn update_slice_vv_scalar(op: InplaceOp, dst: &mut [f32], src: &[f32]) {
    macro_rules! go {
        ($f:expr) => {
            dst.iter_mut().zip(src).for_each(|(d, &s)| *d = ($f)(*d, s))
        };
    }
    match op {
        InplaceOp::Add => go!(|d, s| d + s),
        InplaceOp::Sub => go!(|d, s| d - s),
        InplaceOp::Mul => go!(|d, s| d * s),
        InplaceOp::Div => go!(|d, s| d / s),
        InplaceOp::AddScaled(a) => go!(|d, s| d + a * s),
    }
}

#[inline]
fn update_slice_vs_scalar(op: InplaceOp, dst: &mut [f32], s: f32) {
    macro_rules! go {
        ($f:expr) => {
            dst.iter_mut().for_each(|d| *d = ($f)(*d))
        };
    }
    match op {
        InplaceOp::Add => go!(|d| d + s),
        InplaceOp::Sub => go!(|d| d - s),
        InplaceOp::Mul => go!(|d| d * s),
        InplaceOp::Div => go!(|d| d / s),
        InplaceOp::AddScaled(a) => {
            let delta = a * s;
            go!(|d| d + delta);
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use std::arch::x86_64::*;

    use super::super::simd::x86_loop;
    use super::{InplaceOp, update_slice_vs_scalar, update_slice_vv_scalar};

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn update_vv_avx512(op: InplaceOp, dst: &mut [f32], src: &[f32]) {
        debug_assert_eq!(dst.len(), src.len());
        let (dt, st) = match op {
            InplaceOp::Add => x86_loop!(avx512, inplace_binary; dst, src, vd, vs => _mm512_add_ps(vd, vs)),
            InplaceOp::Sub => x86_loop!(avx512, inplace_binary; dst, src, vd, vs => _mm512_sub_ps(vd, vs)),
            InplaceOp::Mul => x86_loop!(avx512, inplace_binary; dst, src, vd, vs => _mm512_mul_ps(vd, vs)),
            InplaceOp::Div => x86_loop!(avx512, inplace_binary; dst, src, vd, vs => _mm512_div_ps(vd, vs)),
            InplaceOp::AddScaled(alpha) => {
                let va = _mm512_set1_ps(alpha);
                x86_loop!(
                    avx512, inplace_binary; dst, src, vd, vs => _mm512_add_ps(vd, _mm512_mul_ps(va, vs))
                )
            }
        };
        if !dt.is_empty() {
            update_slice_vv_scalar(op, dt, st);
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn update_vs_avx512(op: InplaceOp, dst: &mut [f32], s: f32) {
        let vs = _mm512_set1_ps(match op {
            InplaceOp::AddScaled(alpha) => alpha * s,
            _ => s,
        });
        let dt = match op {
            InplaceOp::Add | InplaceOp::AddScaled(_) => {
                x86_loop!(avx512, inplace; dst, vd => _mm512_add_ps(vd, vs))
            }
            InplaceOp::Sub => x86_loop!(avx512, inplace; dst, vd => _mm512_sub_ps(vd, vs)),
            InplaceOp::Mul => x86_loop!(avx512, inplace; dst, vd => _mm512_mul_ps(vd, vs)),
            InplaceOp::Div => x86_loop!(avx512, inplace; dst, vd => _mm512_div_ps(vd, vs)),
        };
        if !dt.is_empty() {
            update_slice_vs_scalar(op, dt, s);
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    use super::super::simd::x86_loop;
    use super::{InplaceOp, update_slice_vs_scalar, update_slice_vv_scalar};

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn update_vv_avx2(op: InplaceOp, dst: &mut [f32], src: &[f32]) {
        debug_assert_eq!(dst.len(), src.len());
        let (dt, st) = match op {
            InplaceOp::Add => x86_loop!(avx2, inplace_binary; dst, src, vd, vs => _mm256_add_ps(vd, vs)),
            InplaceOp::Sub => x86_loop!(avx2, inplace_binary; dst, src, vd, vs => _mm256_sub_ps(vd, vs)),
            InplaceOp::Mul => x86_loop!(avx2, inplace_binary; dst, src, vd, vs => _mm256_mul_ps(vd, vs)),
            InplaceOp::Div => x86_loop!(avx2, inplace_binary; dst, src, vd, vs => _mm256_div_ps(vd, vs)),
            InplaceOp::AddScaled(alpha) => {
                let va = _mm256_set1_ps(alpha);
                x86_loop!(avx2, inplace_binary; dst, src, vd, vs => _mm256_add_ps(vd, _mm256_mul_ps(va, vs)))
            }
        };
        if !dt.is_empty() {
            update_slice_vv_scalar(op, dt, st);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn update_vs_avx2(op: InplaceOp, dst: &mut [f32], s: f32) {
        let vs = _mm256_set1_ps(match op {
            InplaceOp::AddScaled(alpha) => alpha * s,
            _ => s,
        });
        let dt = match op {
            InplaceOp::Add | InplaceOp::AddScaled(_) => {
                x86_loop!(avx2, inplace; dst, vd => _mm256_add_ps(vd, vs))
            }
            InplaceOp::Sub => x86_loop!(avx2, inplace; dst, vd => _mm256_sub_ps(vd, vs)),
            InplaceOp::Mul => x86_loop!(avx2, inplace; dst, vd => _mm256_mul_ps(vd, vs)),
            InplaceOp::Div => x86_loop!(avx2, inplace; dst, vd => _mm256_div_ps(vd, vs)),
        };
        if !dt.is_empty() {
            update_slice_vs_scalar(op, dt, s);
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm {
    use std::arch::wasm32::*;

    use super::super::wasm_simd::{run_inplace_2_chunks, run_inplace_chunks};
    use super::{InplaceOp, update_slice_vs_scalar, update_slice_vv_scalar};

    pub(super) fn update_vv_wasm(op: InplaceOp, dst: &mut [f32], src: &[f32]) {
        debug_assert_eq!(dst.len(), src.len());
        let (dt, st) = match op {
            InplaceOp::Add => run_inplace_2_chunks(dst, src, |d, s| f32x4_add(d, s)),
            InplaceOp::Sub => run_inplace_2_chunks(dst, src, |d, s| f32x4_sub(d, s)),
            InplaceOp::Mul => run_inplace_2_chunks(dst, src, |d, s| f32x4_mul(d, s)),
            InplaceOp::Div => run_inplace_2_chunks(dst, src, |d, s| f32x4_div(d, s)),
            InplaceOp::AddScaled(alpha) => {
                let va = f32x4_splat(alpha);
                run_inplace_2_chunks(dst, src, |d, s| f32x4_add(d, f32x4_mul(va, s)))
            }
        };
        if !dt.is_empty() {
            update_slice_vv_scalar(op, dt, st);
        }
    }

    pub(super) fn update_vs_wasm(op: InplaceOp, dst: &mut [f32], s: f32) {
        let vs = f32x4_splat(match op {
            InplaceOp::AddScaled(alpha) => alpha * s,
            _ => s,
        });
        let dt = match op {
            InplaceOp::Add | InplaceOp::AddScaled(_) => run_inplace_chunks(dst, |d| f32x4_add(d, vs)),
            InplaceOp::Sub => run_inplace_chunks(dst, |d| f32x4_sub(d, vs)),
            InplaceOp::Mul => run_inplace_chunks(dst, |d| f32x4_mul(d, vs)),
            InplaceOp::Div => run_inplace_chunks(dst, |d| f32x4_div(d, vs)),
        };
        if !dt.is_empty() {
            update_slice_vs_scalar(op, dt, s);
        }
    }
}

#[inline]
fn update_slice_vv(op: InplaceOp, dst: &mut [f32], src: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if dst.len() >= 16 && super::avx512_ops::has_avx512f() {
        // SAFETY: AVX-512F was detected above and `dst.len() == src.len()`.
        return unsafe { avx512::update_vv_avx512(op, dst, src) };
    }
    #[cfg(target_arch = "x86_64")]
    if dst.len() >= 8 && super::simd::has_avx2() {
        // SAFETY: AVX2 was detected above and `dst.len() == src.len()`.
        return unsafe { avx2::update_vv_avx2(op, dst, src) };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if dst.len() >= 4 {
        return wasm::update_vv_wasm(op, dst, src);
    }
    update_slice_vv_scalar(op, dst, src);
}

#[inline]
fn update_slice_vs(op: InplaceOp, dst: &mut [f32], s: f32) {
    #[cfg(target_arch = "x86_64")]
    if dst.len() >= 16 && super::avx512_ops::has_avx512f() {
        // SAFETY: AVX-512F was detected above.
        return unsafe { avx512::update_vs_avx512(op, dst, s) };
    }
    #[cfg(target_arch = "x86_64")]
    if dst.len() >= 8 && super::simd::has_avx2() {
        // SAFETY: AVX2 was detected above.
        return unsafe { avx2::update_vs_avx2(op, dst, s) };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if dst.len() >= 4 {
        return wasm::update_vs_wasm(op, dst, s);
    }
    update_slice_vs_scalar(op, dst, s);
}

/// Serial SIMD-accelerated `dst[i] += src[i]` over equal-length contiguous slices.
///
/// Runs without Rayon joins so callers may invoke it while holding a read guard on `src` without
/// risking work-stealing deadlocks against queued writers.
#[inline]
pub(crate) fn add_slices_inplace(dst: &mut [f32], src: &[f32]) {
    assert_eq!(dst.len(), src.len(), "add_slices_inplace: length mismatch");
    if dst.is_empty() {
        return;
    }
    update_slice_vv(InplaceOp::Add, dst, src);
}

/// SIMD-accelerated `dst[i] = op(dst[i], src[i])` through two layouts of the same shape.
pub(crate) fn binary_inplace(op: InplaceOp, dst: &mut [f32], dl: &Layout, src: &[f32], sl: &Layout) {
    strided_write_with(
        dst,
        dl,
        src,
        sl,
        |d, s| update_slice_vv(op, d, s),
        |d, s| update_slice_vs(op, d, s),
        |d, s| apply_scalar(op, d, s),
    );
}

/// SIMD-accelerated `dst[i] *= c` in place without allocating a temporary scalar tensor.
pub(crate) fn mul_scalar_inplace(dst: &mut [f32], dst_layout: &Layout, c: f32) {
    assert!(dst_layout.fits(dst.len()), "strided write: destination layout out of bounds");
    assert!(dst_layout.is_non_overlapping(), "strided write: destination layout overlaps itself");
    if dst_layout.numel() == 0 {
        return;
    }
    if let Some(rd) = dst_layout.contiguous_range() {
        par_or_serial(&mut dst[rd], |_, chunk| update_slice_vs(InplaceOp::Mul, chunk, c));
        return;
    }
    let scalar_layout =
        Layout::new(dst_layout.shape().clone(), crate::shape::DimVec::from_elem(0, dst_layout.rank()), 0);
    binary_inplace(InplaceOp::Mul, dst, dst_layout, &[c], &scalar_layout);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::PAR_MIN;
    use crate::cpu::test_support::{assert_same_slice, contig, rand_f32, to_f32};
    use crate::rng::Rng;
    use crate::{Shape, Tensor, no_grad};

    #[test]
    fn binary_inplace_matches_scalar_across_lengths_and_layouts() {
        let mut rng = Rng::seed(2026);
        let ops = [
            InplaceOp::Add,
            InplaceOp::Sub,
            InplaceOp::Mul,
            InplaceOp::Div,
            InplaceOp::AddScaled(-0.075),
            InplaceOp::AddScaled(0.0),
        ];
        for n in [0usize, 1, 3, 7, 8, 9, 15, 16, 17, 31, 33, PAR_MIN + 19] {
            let (mut a, mut b) = (rand_f32(&mut rng, n, -5.0, 5.0), rand_f32(&mut rng, n, -5.0, 5.0));
            if n >= 8 {
                (a[0], b[0], a[1], b[1], a[2], b[3], a[4], b[4]) =
                    (-0.0, -0.0, f32::INFINITY, 2.0, f32::NAN, f32::NEG_INFINITY, 1e-38, 1e-38);
            }
            let l = contig(&[n]);
            for op in ops {
                let (mut got, mut want) = (a.clone(), a.clone());
                binary_inplace(op, &mut got, &l, &b, &l);
                update_slice_vv_scalar(op, &mut want, &b);
                assert_same_slice(&got, &want, &format!("contig n={n} {op:?}"));
            }
        }

        let (base_a, row_b, col_b) = (
            rand_f32(&mut rng, 12 * 37, -3.0, 3.0),
            rand_f32(&mut rng, 37, -2.0, 2.0),
            rand_f32(&mut rng, 12, -2.0, 2.0),
        );
        let l_full = contig(&[12, 37]);
        let l_t = l_full.transpose(0, 1);
        let bc = |s: &[usize], to: &[usize]| contig(s).broadcast_to(&Shape::new(to), "t").unwrap();
        let cases: &[(&str, &Layout, &[f32], Layout)] = &[
            ("bc_row", &l_full, &row_b, bc(&[1, 37], &[12, 37])),
            ("bc_col", &l_full, &col_b, bc(&[12, 1], &[12, 37])),
            ("strided_ds0", &l_t, &row_b, bc(&[37, 1], &[37, 12])),
            ("strided_ds1", &l_t, &col_b, bc(&[1, 12], &[37, 12])),
        ];
        for op in ops {
            for (name, dl, src, sl) in cases {
                let (mut got, mut want) = (base_a.clone(), base_a.clone());
                binary_inplace(op, &mut got, dl, src, sl);
                for flat in 0..dl.numel() {
                    let (mut rem, mut di, mut si) = (flat, dl.offset(), sl.offset());
                    for (&d, (&ds, &ss)) in dl.dims().iter().zip(dl.strides().iter().zip(sl.strides())).rev()
                    {
                        let idx = rem % d;
                        rem /= d;
                        di += idx * ds;
                        si += idx * ss;
                    }
                    want[di] = apply_scalar(op, want[di], src[si]);
                }
                assert_same_slice(&got, &want, &format!("{name} {op:?}"));
            }
        }

        for (transpose, c, label) in [(false, -0.375f32, "mul_scalar"), (true, 1.25, "mul_scalar t")] {
            let t = Tensor::from_slice(&base_a, [12, 37]).unwrap();
            let mut want = base_a.clone();
            update_slice_vs_scalar(InplaceOp::Mul, &mut want, c);
            {
                let _ng = no_grad();
                if transpose {
                    t.t().unwrap().mul_scalar_assign(c).unwrap();
                } else {
                    t.mul_scalar_assign(c).unwrap();
                }
            }
            assert_same_slice(&to_f32(&t), &want, label);
        }
    }
}
