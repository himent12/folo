//! GEMM with a B read in place through row pointers ([`gemm_rows`], the shifted-rows convolution's B, never
//! packed): the 6x16 micro-kernels reading B rows through pointers, and the tiled driver.

use super::arows::arows_kernel;
use super::blocked::{lhs_superblock_k, run_lhs_superblocks, with_aligned_scratch, zero_and_epi};
#[cfg(target_arch = "x86_64")]
use super::kernel::avx2_microkernel_body;
use super::kernel::{define_microkernel, kernel, rank1_update, run_generic_kernel};
use super::{BiasAct, KC, MR, NR, Operand, PAR_FLOPS, RegEpi};
use crate::cpu::elementwise::SendPtr;

/// Micro-kernel over a B read in place: `C[0..mr, 0..NR] (+)= A_panel * B` where row `p` of B is `rows[p] + j`.
type RowsKernel =
    unsafe fn(usize, *const f32, *const *const f32, usize, *mut f32, usize, usize, bool, Option<&RegEpi>);

/// [`RowsKernel`] with A read in place too: row `i` of A is the `kc` floats at `a[i]`.
pub(super) type RowsAKernel = unsafe fn(
    usize,
    &[*const f32; MR],
    *const *const f32,
    usize,
    *mut f32,
    usize,
    usize,
    bool,
    Option<&RegEpi>,
);

define_microkernel!(
    fn rows_kernel() -> RowsKernel;
    entry: rows_kernel_avx2_entry, avx2: rows_kernel_avx2, generic: rows_kernel_generic;
    args: (kc: usize, a: *const f32, rows: *const *const f32, j: usize, c: *mut f32, ldc: usize, mr: usize, acc: bool, epi: Option<&RegEpi>);
    generic_body: {
        // SAFETY: caller guarantees `kc * MR` at `a`, `kc` row ptrs readable for `j + NR`, and owns `mr x NR` at `c`.
        unsafe {
            run_generic_kernel::<false>(kc, c, ldc, mr, NR, acc, epi, |p, tile| {
                rank1_update(
                    tile,
                    std::slice::from_raw_parts(a.add(p * MR), MR).try_into().unwrap(),
                    std::slice::from_raw_parts((*rows.add(p)).add(j), NR).try_into().unwrap(),
                );
            });
        }
    }
    avx2_body: {
        use std::arch::x86_64::*;
        let mut ap = a;
        // SAFETY: caller guarantees `kc * MR` at `a`, `kc` row ptrs readable for `j + NR`, and owns `mr x NR` at `c`.
        unsafe {
            avx2_microkernel_body!(
                kc, c, ldc, mr, NR, acc, epi,
                load_b: |p, _k| { let bp = (*rows.add(p)).add(j); (_mm256_loadu_ps(bp), _mm256_loadu_ps(bp.add(8))) },
                load_a: |_p, k, r| _mm256_broadcast_ss(&*ap.add(k * MR + r)),
                adv4: { ap = ap.add(4 * MR); },
                adv1: { ap = ap.add(MR); }
            );
        }
    }
);

define_microkernel!(
    pub(super) fn rows_a_kernel() -> RowsAKernel;
    entry: rows_a_kernel_avx2_entry, avx2: rows_a_kernel_avx2, generic: pub(super) rows_a_kernel_generic;
    args: (kc: usize, a: &[*const f32; MR], rows: *const *const f32, j: usize, c: *mut f32, ldc: usize, mr: usize, acc: bool, epi: Option<&RegEpi>);
    generic_body: {
        // SAFETY: caller guarantees `kc` floats at every `a[i]`, `kc` row ptrs readable for `j + NR`, and `c`.
        unsafe {
            run_generic_kernel::<false>(kc, c, ldc, mr, NR, acc, epi, |p, tile| {
                let av = std::array::from_fn(|i| *a[i].add(p));
                rank1_update(tile, &av, std::slice::from_raw_parts((*rows.add(p)).add(j), NR).try_into().unwrap());
            });
        }
    }
    avx2_body: {
        use std::arch::x86_64::*;
        let ap = *a;
        // SAFETY: caller guarantees `kc` floats at every `a[i]`, `kc` row ptrs readable for `j + NR`, and `c`.
        unsafe {
            avx2_microkernel_body!(
                kc, c, ldc, mr, NR, acc, epi,
                load_b: |p, _k| { let bp = (*rows.add(p)).add(j); (_mm256_loadu_ps(bp), _mm256_loadu_ps(bp.add(8))) },
                load_a: |p, _k, r| _mm256_broadcast_ss(&*ap[r].add(p)),
                adv4: {},
                adv1: {}
            );
        }
    }
);

/// The B operand of [`gemm_rows`]: `B[kk, j] = *rows[kk].add(j)` for `j < n`, each row readable for `n` floats.
pub(crate) struct RowPtrs<'a> {
    pub rows: &'a [*const f32],
    pub n: usize,
}

// SAFETY: the pointers are only read, and the caller of `gemm_rows` keeps the data alive and unmodified.
unsafe impl Sync for RowPtrs<'_> {}

/// How the columns of [`gemm_rows`]' C land in the output: column `j = y * wp + x` is output column
/// `y * ow + x` when `x < ow`, and dropped otherwise.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ColumnMap {
    pub wp: usize,
    pub ow: usize,
}

/// `out = A * B` for an `m x k` A and a `k x n` B given by row pointers (read in place, never packed), with
/// C's columns mapped into `out` (row stride `map.ow * (n / map.wp)`) by `map`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_rows<A: Operand>(
    m: usize,
    k: usize,
    a: &A,
    b: &RowPtrs<'_>,
    out: &mut [f32],
    map: ColumnMap,
    threads: usize,
    epi: Option<BiasAct<'_>>,
) {
    let n = b.n;
    assert!(b.rows.len() == k && map.ow <= map.wp && n.is_multiple_of(map.wp), "gemm_rows: bad geometry");
    let ldo = map.ow * (n / map.wp);
    assert!(m == 0 || (m - 1) * ldo + ldo <= out.len(), "gemm_rows: output too small");
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        zero_and_epi(m, ldo, out, ldo, false, epi);
        return;
    }
    let threads = if super::gemm_flops(m, n, k) < PAR_FLOPS { 1 } else { threads };
    let (kern, rkern, akern, rakern) = (kernel(), rows_kernel(), arows_kernel(), rows_a_kernel());
    let reg = epi.filter(BiasAct::in_kernel);
    let optr = SendPtr(out.as_mut_ptr());
    let (_, ks) = lhs_superblock_k(a, m, k, k);
    let mut cbuf = if k > ks { crate::cpu::alloc_uninit(m * n) } else { Vec::new() };
    let cbase = SendPtr(cbuf.as_mut_ptr());
    run_lhs_superblocks(m, n, 0..k, a, threads, |sb, i0, i1, j0, j1| {
        let (th, tw) = (i1 - i0, j1 - j0);
        let (b, optr, cbase) = (b, &optr, &cbase);
        let edge_len = if tw.is_multiple_of(NR) { 0 } else { KC.min(sb.ksz) * NR };
        let run = |ct: *mut f32, ldc: usize| {
            with_aligned_scratch(edge_len, |edge| {
                let mut kb = 0;
                while kb < sb.ksz {
                    let kc = KC.min(sb.ksz - kb);
                    let acc = !sb.first || kb != 0;
                    let finished = sb.last && kb + kc == sb.ksz;
                    let rows = &b.rows[sb.s0 + kb..sb.s0 + kb + kc];
                    let mut j = j0;
                    while j < j1 {
                        let nr = NR.min(j1 - j);
                        if nr < NR {
                            debug_assert!(edge.len() >= kc * NR);
                            for (p, r) in rows.iter().enumerate() {
                                // SAFETY: row `r` is readable for `n` floats and `j + nr <= n`.
                                let src = unsafe { std::slice::from_raw_parts(r.add(j), nr) };
                                edge[p * NR..p * NR + nr].copy_from_slice(src);
                                edge[p * NR + nr..(p + 1) * NR].fill(0.0);
                            }
                        }
                        let mut i = i0;
                        while i < i1 {
                            let mr = MR.min(i1 - i);
                            let re = reg.filter(|_| finished).map(|e| e.kernel_rows(i, mr));
                            let re = re.as_ref();
                            // SAFETY: full panels read `rows[p] + j..j + NR`; ragged reads `edge`; tile owned.
                            unsafe {
                                let cp = ct.add((i - i0) * ldc + (j - j0));
                                if let Some(ar) = sb.ain {
                                    let ap = ar.panel(i, mr, sb.s0 + kb);
                                    if nr == NR {
                                        rakern(kc, &ap, rows.as_ptr(), j, cp, ldc, mr, acc, re);
                                    } else {
                                        akern(kc, &ap, edge.as_ptr(), cp, ldc, mr, nr, acc, re);
                                    }
                                } else {
                                    let ap = &sb.pa[(i / MR) * MR * sb.ksz + kb * MR..];
                                    debug_assert!(ap.len() >= kc * MR);
                                    if nr == NR {
                                        rkern(kc, ap.as_ptr(), rows.as_ptr(), j, cp, ldc, mr, acc, re);
                                    } else {
                                        kern(kc, ap.as_ptr(), edge.as_ptr(), cp, ldc, mr, nr, acc, re);
                                    }
                                }
                            }
                            i += MR;
                        }
                        j += NR;
                    }
                    kb += KC;
                }
            });
        };
        let emit = |ct: *const f32, ldc: usize| {
            for i in i0..i1 {
                // SAFETY: row `i`, columns `j0..j1` of the tile, written by `run` above.
                let crow = unsafe { std::slice::from_raw_parts(ct.add((i - i0) * ldc), tw) };
                let mut y = j0 / map.wp;
                while y * map.wp < j1 {
                    let (s, e) = ((y * map.wp).max(j0), (y * map.wp + map.ow).min(j1));
                    if s < e {
                        let o0 = y * map.ow + (s - y * map.wp);
                        // SAFETY: injective column map inside `out`, owned exclusively by this tile.
                        let dst = unsafe { std::slice::from_raw_parts_mut(optr.0.add(i * ldo + o0), e - s) };
                        dst.copy_from_slice(&crow[s - j0..e - j0]);
                        if let (Some(e), None) = (epi, reg) {
                            e.apply(i, dst);
                        }
                    }
                    y += 1;
                }
            }
        };
        if sb.multi {
            // SAFETY: `i0 * n + j0` is inside `cbuf` (`m x n`).
            let ct = unsafe { cbase.0.add(i0 * n + j0) };
            run(ct, n);
            if sb.last {
                emit(ct, n);
            }
        } else {
            with_aligned_scratch(th * tw, |buf| {
                let ct = buf.as_mut_ptr();
                run(ct, tw);
                emit(ct, tw);
            });
        }
    });
    crate::cpu::recycle(cbuf);
}
