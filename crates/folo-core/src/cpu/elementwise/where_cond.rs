//! Conditional selection (`where_cond`) for `F32` and `U8` masks, with AVX2 (`x86_64`) and Wasm SIMD128
//! (`wasm32 +simd128`) fast paths.

use super::{fill_rows, par_or_serial};
use crate::Layout;
use crate::cpu::CHUNK;
use crate::cpu::pool_alloc::alloc_uninit;
use crate::layout::RowPlan;

/// Generic strided `cond ? a : b` dispatcher shared by scalar, AVX2, and Wasm SIMD128 paths.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn where3_with<C: Copy + Send + Sync>(
    c: &[C],
    lc: &Layout,
    a: &[f32],
    la: &Layout,
    b: &[f32],
    lb: &Layout,
    k111: impl Fn(&[C], &[f32], &[f32], &mut [f32]) + Sync,
    k110: impl Fn(&[C], &[f32], f32, &mut [f32]) + Sync,
    k101: impl Fn(&[C], f32, &[f32], &mut [f32]) + Sync,
    k100: impl Fn(&[C], f32, f32, &mut [f32]) + Sync,
    truthy: impl Fn(C) -> bool + Sync,
) -> Vec<f32> {
    let n = la.numel();
    if n == 0 {
        return Vec::new();
    }
    let mut out = alloc_uninit(n);
    if let (Some(rc), Some(ra), Some(rb)) =
        (lc.contiguous_range(), la.contiguous_range(), lb.contiguous_range())
    {
        let (c, a, b) = (&c[rc], &a[ra], &b[rb]);
        par_or_serial(&mut out, |k, o| {
            let r = k * CHUNK..k * CHUNK + o.len();
            k111(&c[r.clone()], &a[r.clone()], &b[r], o);
        });
        return out;
    }
    let plan = RowPlan::<3>::new(
        la.dims(),
        [lc.strides(), la.strides(), lb.strides()],
        [lc.offset(), la.offset(), lb.offset()],
    );
    let [sc, sa, sb] = plan.inner;
    fill_rows(&mut out, &plan, |row, [oc, oa, ob]| {
        let len = row.len();
        match (sc, sa, sb) {
            (1, 1, 1) => k111(&c[oc..oc + len], &a[oa..oa + len], &b[ob..ob + len], row),
            (1, 1, 0) => k110(&c[oc..oc + len], &a[oa..oa + len], b[ob], row),
            (1, 0, 1) => k101(&c[oc..oc + len], a[oa], &b[ob..ob + len], row),
            (1, 0, 0) => k100(&c[oc..oc + len], a[oa], b[ob], row),
            (0, 1, 1) => row.copy_from_slice(if truthy(c[oc]) { &a[oa..oa + len] } else { &b[ob..ob + len] }),
            (0, 1, 0) => {
                if truthy(c[oc]) {
                    row.copy_from_slice(&a[oa..oa + len]);
                } else {
                    row.fill(b[ob]);
                }
            }
            (0, 0, 1) => {
                if truthy(c[oc]) {
                    row.fill(a[oa]);
                } else {
                    row.copy_from_slice(&b[ob..ob + len]);
                }
            }
            (0, 0, 0) => row.fill(if truthy(c[oc]) { a[oa] } else { b[ob] }),
            _ => {
                for (i, r) in row.iter_mut().enumerate() {
                    *r = if truthy(c[oc + i * sc]) { a[oa + i * sa] } else { b[ob + i * sb] };
                }
            }
        }
    });
    out
}

/// `cond != 0 ? a : b` with three strided operands of the output shape.
#[cfg(any(not(all(target_arch = "wasm32", target_feature = "simd128")), test))]
pub(crate) fn where3<C: Copy + Send + Sync>(
    c: &[C],
    lc: &Layout,
    a: &[f32],
    la: &Layout,
    b: &[f32],
    lb: &Layout,
    truthy: impl Fn(C) -> bool + Sync,
) -> Vec<f32> {
    where3_with(
        c,
        lc,
        a,
        la,
        b,
        lb,
        |c, a, b, o| {
            o.iter_mut()
                .zip(c)
                .zip(a)
                .zip(b)
                .for_each(|(((r, &cv), &av), &bv)| *r = if truthy(cv) { av } else { bv })
        },
        |c, a, bv, o| {
            o.iter_mut().zip(c).zip(a).for_each(|((r, &cv), &av)| *r = if truthy(cv) { av } else { bv })
        },
        |c, av, b, o| {
            o.iter_mut().zip(c).zip(b).for_each(|((r, &cv), &bv)| *r = if truthy(cv) { av } else { bv })
        },
        |c, av, bv, o| o.iter_mut().zip(c).for_each(|(r, &cv)| *r = if truthy(cv) { av } else { bv }),
        &truthy,
    )
}

macro_rules! dispatch_where3 {
    ($fn_name:ident, $c_ty:ty, $avx2:ident, $wasm:ident, $truthy:expr, $doc:literal) => {
        #[doc = $doc]
        pub(crate) fn $fn_name(
            c: &[$c_ty],
            lc: &Layout,
            a: &[f32],
            la: &Layout,
            b: &[f32],
            lb: &Layout,
        ) -> Vec<f32> {
            #[cfg(target_arch = "x86_64")]
            {
                super::simd_binary::$avx2(c, lc, a, la, b, lb)
            }
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
                super::wasm_ops::$wasm(c, lc, a, la, b, lb)
            }
            #[cfg(not(any(
                target_arch = "x86_64",
                all(target_arch = "wasm32", target_feature = "simd128")
            )))]
            {
                where3(c, lc, a, la, b, lb, $truthy)
            }
        }
    };
}

dispatch_where3!(
    where3_f32,
    f32,
    where3_f32_avx2,
    where3_f32_wasm,
    |v| v != 0.0,
    "`cond != 0.0 ? a : b` for `F32` conditions, using AVX2 on `x86_64` or Wasm SIMD128 on `wasm32`."
);
dispatch_where3!(
    where3_u8,
    u8,
    where3_u8_avx2,
    where3_u8_wasm,
    |v| v != 0,
    "`cond != 0 ? a : b` for `U8` conditions, using AVX2 on `x86_64` or Wasm SIMD128 on `wasm32`."
);
