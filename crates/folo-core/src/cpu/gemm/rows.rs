//! GEMM over shifted convolution rows. Read B through row pointers, or gather one KC × NR panel for reuse
//! across the output channels of a tile.

use super::arows::arows_kernel;
use super::blocked::{lhs_superblock_k, run_lhs_superblocks, with_aligned_scratch, zero_and_epi};
#[cfg(target_arch = "x86_64")]
use super::kernel::avx2_microkernel_body;
use super::kernel::{define_microkernel, kernel, rank1_update, run_generic_kernel};
use super::{BiasAct, KC, MR, NR, Operand, PAR_FLOPS, RegEpi, b_panel_stride};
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
        // SAFETY: the ordinary row contract supplies NR contiguous floats.
        unsafe { rows_a_panel::<8>(kc, a, rows, j, c, ldc, mr, acc, epi) }
    }
);

/// Same AVX2 row product for adjacent halves and for two eight-pixel rows separated by padding.
///
/// # Safety
/// As for `RowsAKernel`. Each B pointer must cover both eight-float loads at
/// offsets `j` and `j + SECOND`. Requires AVX2 and FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn rows_a_panel<const SECOND: usize>(
    kc: usize,
    a: &[*const f32; MR],
    rows: *const *const f32,
    j: usize,
    c: *mut f32,
    ldc: usize,
    mr: usize,
    acc: bool,
    epi: Option<&RegEpi>,
) {
    use std::arch::x86_64::*;
    let ap = *a;
    // SAFETY: the caller provides both spans of every B row and the A and C extents above.
    unsafe {
        avx2_microkernel_body!(
            kc, c, ldc, mr, NR, acc, epi,
            load_b: |p, _k| { let bp = (*rows.add(p)).add(j); (_mm256_loadu_ps(bp), _mm256_loadu_ps(bp.add(SECOND))) },
            load_a: |p, _k, r| _mm256_broadcast_ss(&*ap[r].add(p)),
            adv4: {},
            adv1: {}
        );
    }
}

/// The B operand of [`gemm_rows`]: `B[kk, j] = *rows[kk].add(j)` for `j < n`, each row readable for `n` floats.
pub(crate) struct RowPtrs<'a> {
    pub rows: &'a [*const f32],
    pub n: usize,
    /// Gather stride-two panels when profitable, or skip the two padding columns of narrow rows.
    pub pack: bool,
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

/// The caller must supply one pointer per panel row, readable through column `j + nr - 1`
/// without overlapping the destination. Keep the common copy at a constant width.
#[inline]
unsafe fn gather(rows: &[*const f32], j: usize, nr: usize, panel: &mut [f32]) {
    debug_assert_eq!(panel.len(), rows.len() * NR);
    let pairs = panel.as_chunks_mut::<NR>().0.iter_mut().zip(rows);
    if nr == NR {
        for (dst, &r) in pairs {
            // SAFETY: each row has NR readable floats at j.
            dst.copy_from_slice(unsafe { std::slice::from_raw_parts(r.add(j), NR) });
        }
    } else {
        for (dst, &r) in pairs {
            // SAFETY: the last row segment has nr readable floats at j.
            dst[..nr].copy_from_slice(unsafe { std::slice::from_raw_parts(r.add(j), nr) });
            dst[nr..].fill(0.0);
        }
    }
}

/// `out = A * B` for an `m x k` A and a `k x n` B given by row pointers, with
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
    // With stride one and padding one the shifted row has two extra columns.
    // Tile over the useful columns only. Each full NR panel spans one or
    // two complete output rows, including the last panel in each task.
    const { assert!(NR == 16) };
    let lhs = lhs_superblock_k(a, m, k, k);
    #[cfg(target_arch = "x86_64")]
    let compact = b.pack
        && matches!((map.ow, map.wp), (8, 10) | (16, 18))
        && ldo.is_multiple_of(NR)
        && crate::cpu::has_avx2_fma()
        && lhs.0.is_some();
    #[cfg(not(target_arch = "x86_64"))]
    let compact = false;
    let panel_step = if compact { NR / map.ow * map.wp } else { NR };
    let n = if compact { ldo } else { n };
    let threads = if super::gemm_flops(m, n, k) < PAR_FLOPS { 1 } else { threads };
    let (kern, rkern, akern, rakern) = (kernel(), rows_kernel(), arows_kernel(), rows_a_kernel());
    #[cfg(target_arch = "x86_64")]
    let rakern: RowsAKernel = if compact && map.ow == 8 { rows_a_panel::<10> } else { rakern };
    let reg = epi.filter(BiasAct::in_kernel);
    let optr = SendPtr(out.as_mut_ptr());
    let direct_out = compact || map.ow == map.wp;
    let (_, ks) = lhs;
    let mut cbuf = if k > ks && !direct_out { crate::cpu::alloc_uninit(m * n) } else { Vec::new() };
    let cbase = SendPtr(cbuf.as_mut_ptr());
    run_lhs_superblocks(m, n, 0..k, a, threads, |sb, i0, i1, j0, j1| {
        let (th, tw) = (i1 - i0, j1 - j0);
        let (b, optr, cbase) = (b, &optr, &cbase);
        let pack = b.pack && !compact && th >= 5 * MR;
        #[cfg(target_arch = "x86_64")]
        let pair_pack = pack && super::pair::enabled(th, tw, KC.min(sb.ksz));
        #[cfg(not(target_arch = "x86_64"))]
        let pair_pack = false;
        let panel_len = if pair_pack {
            2 * b_panel_stride(KC.min(sb.ksz))
        } else if pack || !tw.is_multiple_of(NR) {
            KC.min(sb.ksz) * NR
        } else {
            0
        };
        let run = |ct: *mut f32, ldc: usize| {
            with_aligned_scratch(panel_len, |panel| {
                let mut kb = 0;
                while kb < sb.ksz {
                    let kc = KC.min(sb.ksz - kb);
                    let acc = !sb.first || kb != 0;
                    let finished = sb.last && kb + kc == sb.ksz;
                    let rows = &b.rows[sb.s0 + kb..sb.s0 + kb + kc];
                    let mut j = j0;
                    #[cfg(target_arch = "x86_64")]
                    if !compact && super::pair::enabled(th, tw, kc) {
                        let epi = reg.filter(|_| finished);
                        while j1 - j >= 2 * NR {
                            // SAFETY: each input row (or gathered panel pair) covers `2 * NR`
                            // floats for all `kc` steps, A covers the super-block, and this
                            // task owns both complete panels starting at `j - j0` in the tile.
                            unsafe {
                                let c_pair = ct.add(j - j0);
                                macro_rules! run_pair {
                                    ($b_pair:expr) => {
                                        if let Some(ar) = sb.ain {
                                            super::pair::run::<1, false>(
                                                kc,
                                                |i, mr| ar.panel(i, mr, sb.s0 + kb),
                                                i0..i1,
                                                $b_pair,
                                                c_pair,
                                                ldc,
                                                acc,
                                                epi,
                                            );
                                        } else {
                                            debug_assert!(i0.is_multiple_of(MR));
                                            let pa_base = sb.pa.as_ptr();
                                            super::pair::run::<MR, false>(
                                                kc,
                                                |i, _| {
                                                    let start = pa_base.add((i / MR) * MR * sb.ksz + kb * MR);
                                                    std::array::from_fn(|r| start.add(r))
                                                },
                                                i0..i1,
                                                $b_pair,
                                                c_pair,
                                                ldc,
                                                acc,
                                                epi,
                                            );
                                        }
                                    };
                                }
                                if pack {
                                    let ps = b_panel_stride(kc);
                                    debug_assert!(panel.len() >= 2 * ps);
                                    gather(rows, j, NR, &mut panel[..kc * NR]);
                                    gather(rows, j + NR, NR, &mut panel[ps..ps + kc * NR]);
                                    let (first, second) = (panel.as_ptr(), panel.as_ptr().add(ps));
                                    run_pair!(|p| (first.add(p * NR), second.add(p * NR)));
                                } else {
                                    let rptr = rows.as_ptr();
                                    run_pair!(|p| {
                                        let bp = (*rptr.add(p)).add(j);
                                        (bp, bp.add(NR))
                                    });
                                }
                            }
                            j += 2 * NR;
                        }
                    }
                    while j < j1 {
                        let nr = NR.min(j1 - j);
                        let in_place = nr == NR && !pack;
                        if !in_place {
                            // SAFETY: each row covers n floats, j + nr <= n and panel is separate scratch.
                            unsafe { gather(rows, j, nr, &mut panel[..kc * NR]) };
                        }
                        let mut i = i0;
                        while i < i1 {
                            let mr = MR.min(i1 - i);
                            let re = reg.filter(|_| finished).map(|e| e.kernel_rows(i, mr));
                            let re = re.as_ref();
                            // SAFETY: j is NR-aligned. A compact panel spans one or two full
                            // output rows, so its last load ends at src+16 or src+18 <= b.n.
                            // Ordinary in-place reads cover NR columns. Gathered panels have kc × NR
                            // initialized floats, including padding in the last column tile. Tile owned.
                            unsafe {
                                let cp = ct.add((i - i0) * ldc + (j - j0));
                                if let Some(ar) = sb.ain {
                                    let ap = ar.panel(i, mr, sb.s0 + kb);
                                    if in_place {
                                        let src = j / NR * panel_step;
                                        rakern(kc, &ap, rows.as_ptr(), src, cp, ldc, mr, acc, re);
                                    } else {
                                        akern(kc, &ap, panel.as_ptr(), cp, ldc, mr, nr, acc, re);
                                    }
                                } else {
                                    let ap = &sb.pa[(i / MR) * MR * sb.ksz + kb * MR..];
                                    debug_assert!(ap.len() >= kc * MR);
                                    if in_place {
                                        rkern(kc, ap.as_ptr(), rows.as_ptr(), j, cp, ldc, mr, acc, re);
                                    } else {
                                        kern(kc, ap.as_ptr(), panel.as_ptr(), cp, ldc, mr, nr, acc, re);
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
        if direct_out {
            // The computed columns are already dense (`ldo == n`).
            // SAFETY: `(i0..i1, j0..j1)` is inside `out` (`m x ldo`) and owned exclusively by this tile.
            let ct = unsafe { optr.0.add(i0 * ldo + j0) };
            run(ct, ldo);
            if let (true, Some(e), None) = (sb.last, epi, reg) {
                for i in i0..i1 {
                    // SAFETY: row `i`, columns `j0..j1` of `out` belong exclusively to this tile.
                    let dst = unsafe { std::slice::from_raw_parts_mut(optr.0.add(i * ldo + j0), tw) };
                    e.apply(i, dst);
                }
            }
        } else if sb.multi {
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
