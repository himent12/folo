//! The blocked driver: tile planning, per-thread packing scratch, the K split ([`gemm_ex`]),
//! shared LHS super-block execution ([`run_lhs_superblocks`]), and [`gemm_blocked`].

use std::cell::RefCell;

use super::arows::{ARowsKernel, arows_kernel, continuation_kernel};
use super::kernel::{Kernel, kernel};
use super::{ARows, BiasAct, KC, MR, NR, Operand, PACK_BUDGET, PAR_FLOPS, b_panel_stride};
use crate::cpu::elementwise::SendPtr;
use crate::cpu::{run_par, run_par_chunks};

thread_local! {
    static PACK_BUFS: RefCell<Vec<Vec<f32>>> = const { RefCell::new(Vec::new()) };
}

/// Scratch buffers kept per thread (handles re-entrant rayon tasks without allocating).
const PACK_BUFS_KEPT: usize = 4;

/// Run `f` with a scratch buffer of at least `len` floats, reused across calls on the same thread.
pub(crate) fn with_scratch<R>(len: usize, f: impl FnOnce(&mut [f32]) -> R) -> R {
    let mut buf = PACK_BUFS
        .with(|b| {
            let mut b = b.borrow_mut();
            let fit = (0..b.len()).filter(|&i| b[i].len() >= len).min_by_key(|&i| b[i].len());
            let pick = fit.or_else(|| (0..b.len()).max_by_key(|&i| b[i].len()));
            pick.map(|i| b.swap_remove(i))
        })
        .unwrap_or_default();
    if buf.len() < len {
        buf.resize(len, 0.0);
    }
    let r = f(&mut buf[..len]);
    PACK_BUFS.with(|b| {
        let mut b = b.borrow_mut();
        b.push(buf);
        if b.len() > PACK_BUFS_KEPT {
            let i = (0..b.len()).min_by_key(|&i| b[i].len()).unwrap_or(0);
            b.swap_remove(i);
        }
    });
    r
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Geometry {
    m: usize,
    n: usize,
    pub(super) mc: usize,
    pub(super) nc: usize,
}

impl Geometry {
    pub(super) fn tiles(self) -> (usize, usize) {
        (self.m.div_ceil(self.mc), self.n.div_ceil(self.nc))
    }
}

/// Apply a post-GEMM epilogue to tile `(i0..i1, j0..j1)` when it was not fused into the micro-kernel.
///
/// # Safety
/// Every row segment `[i, j0..j1]` for `i in i0..i1` must lie within `c` and be owned exclusively by the caller.
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn apply_tile_epi(
    epi: Option<BiasAct<'_>>,
    reg: Option<BiasAct<'_>>,
    cp: *mut f32,
    ldc: usize,
    i0: usize,
    i1: usize,
    j0: usize,
    j1: usize,
) {
    if let (Some(e), None) = (epi, reg) {
        for i in i0..i1 {
            // SAFETY: caller guarantees exclusive ownership of `[i, j0..j1]`.
            let row = unsafe { std::slice::from_raw_parts_mut(cp.add(i * ldc + j0), j1 - j0) };
            e.apply(i, row);
        }
    }
}

#[inline]
fn tile_bounds(g: Geometry, m: usize, n: usize, tn: usize, t: usize) -> (usize, usize, usize, usize) {
    let (ti, tj) = (t / tn, t % tn);
    (ti * g.mc, ((ti + 1) * g.mc).min(m), tj * g.nc, ((tj + 1) * g.nc).min(n))
}

/// Handle `k == 0`: zero each row unless `accumulate`, then apply `epi`.
pub(super) fn zero_and_epi(
    m: usize,
    n: usize,
    c: &mut [f32],
    ldc: usize,
    accumulate: bool,
    epi: Option<BiasAct<'_>>,
) {
    for i in 0..m {
        let row = &mut c[i * ldc..i * ldc + n];
        if !accumulate {
            row.fill(0.0);
        }
        if let Some(e) = epi {
            e.apply(i, row);
        }
    }
}

/// Widest column tile (its `KC x NC` B block is 512 KiB and stays in L2).
const NC_MAX: usize = 32 * NR;
/// Smallest amount of work (flops) worth a task of its own.
const TASK_FLOPS: usize = 1 << 20;

/// Tile sizes for [`gemm_blocked`] and [`super::gemm_rows`]: column tiles first, rows only when needed.
pub(super) fn plan_tiles(m: usize, n: usize, k: usize, threads: usize) -> Geometry {
    let flops = super::gemm_flops(m, n, k);
    let want = if threads > 1 { (3 * threads).min(flops / TASK_FLOPS).max(1) } else { 1 };
    tile_geometry(m, n, want, NR)
}

/// Divide output columns first, in multiples of `step` (one or two panels), then split rows on
/// MR boundaries if more tasks are needed.
pub(super) fn tile_geometry(m: usize, n: usize, want: usize, step: usize) -> Geometry {
    let nc = (n.div_ceil(step).div_ceil(want) * step).min(NC_MAX);
    let tn = n.div_ceil(nc);
    let mc = if tn >= want { m } else { (m.div_ceil(want.div_ceil(tn))).div_ceil(MR) * MR };
    Geometry { m, n, mc: mc.clamp(MR, m.max(MR)), nc }
}

const PACK_A_PAR_MIN: usize = 1 << 17;
const PACK_A_TASK: usize = 1 << 15;

/// Pack the A panels (`panel` floats each) of `pa` in parallel when large enough.
fn pack_lhs_panels(pa: &mut [f32], panel: usize, parallel: bool, pack: impl Fn((usize, &mut [f32])) + Sync) {
    let per_task = PACK_A_TASK.div_ceil(panel);
    let par = parallel && pa.len() >= PACK_A_PAR_MIN;
    run_par_chunks(pa, per_task * panel, par, |t, chunk| {
        chunk.chunks_mut(panel).enumerate().for_each(|(p, dst)| pack((t * per_task + p, dst)))
    });
}

/// Parameters for one K super-block passed to a tile callback by [`run_lhs_superblocks`].
#[derive(Clone, Copy)]
pub(super) struct SuperBlock<'a> {
    pub(super) s0: usize,
    pub(super) ksz: usize,
    pub(super) first: bool,
    pub(super) last: bool,
    pub(super) multi: bool,
    pub(super) ain: Option<ARows<'a>>,
    pub(super) pa: &'a [f32],
    /// K-stride per MR-panel in `pa` (`ksz` when packed per super-block, or full `k` when pre-packed).
    pub(super) pa_k: usize,
    /// K-offset into `pa` for the start of this super-block (`0` when packed per super-block, `s0` when pre-packed).
    pub(super) pa_k0: usize,
}

/// LHS input to [`gemm_ex_lhs`] / [`gemm_blocked`]: either a generic [`Operand`] or pre-packed
/// `[m.div_ceil(MR)][full_k][MR]` panels.
#[derive(Clone, Copy)]
enum Lhs<'a> {
    Operand(&'a dyn Operand),
    Packed { data: &'a [f32], full_k: usize },
}

/// Compute `(ARows::of(a, m, k_end), ks)` — the K super-block size for LHS `a`.
pub(super) fn lhs_superblock_k<T: Operand + ?Sized>(
    a: &T,
    m: usize,
    k: usize,
    k_end: usize,
) -> (Option<ARows<'_>>, usize) {
    let ain = ARows::of(a, m, k_end);
    let ks = if ain.is_some() {
        k
    } else {
        ((PACK_BUDGET / (m.div_ceil(MR) * MR * KC)).max(1) * KC).min(k.div_ceil(KC) * KC)
    };
    (ain, ks)
}

/// Drive the LHS K super-block loop (packing `a` unless [`ARows::of`] succeeds) and dispatch `(i0..i1, j0..j1)`
/// tiles in parallel or serially. Shared by [`gemm_blocked`] and [`super::gemm_rows`].
#[allow(clippy::too_many_arguments)]
pub(super) fn run_lhs_superblocks<T: Operand + ?Sized>(
    m: usize,
    n: usize,
    krange: std::ops::Range<usize>,
    a: &T,
    threads: usize,
    on_tile: impl Fn(SuperBlock<'_>, usize, usize, usize, usize) + Sync,
) {
    let k = krange.len();
    let (ain, ks) = lhs_superblock_k(a, m, k, krange.end);
    let (pm, multi) = (m.div_ceil(MR), k > ks);
    let g = plan_tiles(m, n, k, threads);
    let (tm, tn) = g.tiles();
    let parallel = threads > 1 && tm * tn > 1;
    let a_len = if ain.is_some() { 0 } else { pm * MR * ks };
    with_aligned_scratch(a_len, |pa_all| {
        let mut s0 = krange.start;
        while s0 < krange.end {
            let ksz = ks.min(krange.end - s0);
            let (first, last) = (s0 == krange.start, s0 + ksz == krange.end);
            let pa = &mut pa_all[..a_len.min(pm * MR * ksz)];
            if ain.is_none() {
                pack_lhs_panels(pa, MR * ksz, parallel, |(p, dst)| {
                    a.pack(p * MR, MR.min(m - p * MR), s0, ksz, MR, dst);
                });
            }
            let sb = SuperBlock { s0, ksz, first, last, multi, ain, pa, pa_k: ksz, pa_k0: 0 };
            run_par(tm * tn, parallel, |t| {
                let (ti, tj) = (t / tn, t % tn);
                let (i0, i1) = (ti * g.mc, ((ti + 1) * g.mc).min(m));
                let (j0, j1) = (tj * g.nc, ((tj + 1) * g.nc).min(n));
                on_tile(sb, i0, i1, j0, j1);
            });
            s0 += ksz;
        }
    });
}

/// [`gemm`] with a thread budget and an optional [`BiasAct`] epilogue. Results are bitwise independent of
/// `threads`.
///
/// [`gemm`]: super::gemm
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_ex(
    m: usize,
    n: usize,
    k: usize,
    a: &dyn Operand,
    b: &dyn Operand,
    c: &mut [f32],
    ldc: usize,
    accumulate: bool,
    threads: usize,
    epi: Option<BiasAct<'_>>,
) {
    gemm_ex_lhs(m, n, k, Lhs::Operand(a), b, c, ldc, accumulate, threads, epi);
}

/// [`gemm_ex`] using pre-packed `[m.div_ceil(MR)][k][MR]` A panels (bitwise identical to [`gemm_ex`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_ex_packed_a(
    m: usize,
    n: usize,
    k: usize,
    a_packed: &[f32],
    b: &dyn Operand,
    c: &mut [f32],
    ldc: usize,
    accumulate: bool,
    threads: usize,
    epi: Option<BiasAct<'_>>,
) {
    let a_req = m.div_ceil(MR).checked_mul(k).and_then(|v| v.checked_mul(MR));
    assert!(a_req.is_some_and(|e| e <= a_packed.len()), "gemm: packed A buffer too small");
    gemm_ex_lhs(m, n, k, Lhs::Packed { data: a_packed, full_k: k }, b, c, ldc, accumulate, threads, epi);
}

#[allow(clippy::too_many_arguments)]
fn gemm_ex_lhs(
    m: usize,
    n: usize,
    k: usize,
    a: Lhs<'_>,
    b: &dyn Operand,
    c: &mut [f32],
    ldc: usize,
    accumulate: bool,
    threads: usize,
    epi: Option<BiasAct<'_>>,
) {
    if m == 0 || n == 0 {
        return;
    }
    let needed = (m - 1).checked_mul(ldc).and_then(|v| v.checked_add(n));
    assert!(ldc >= n && needed.is_some_and(|e| e <= c.len()), "gemm: C buffer too small");
    if k == 0 {
        zero_and_epi(m, n, c, ldc, accumulate, epi);
        return;
    }
    let parts = k_split_parts(m, n, k);
    if parts > 1 {
        let step = k.div_ceil(parts).div_ceil(KC) * KC;
        let parts = k.div_ceil(step);
        let mn = m * n;
        let mut partials = crate::cpu::alloc_uninit(parts * mn);
        run_par_chunks(&mut partials, mn, threads > 1, |p, buf| {
            let k0 = p * step;
            gemm_blocked(m, n, k0..(k0 + step).min(k), a, b, buf, n, Destination::Overwrite, 1, None);
        });
        let partials_ref = &partials;
        run_par_chunks(
            &mut c[..(m - 1) * ldc + n],
            ldc,
            threads > 1 && m > 1 && parts * mn >= crate::cpu::PAR_MIN,
            |i, row| {
                let row = &mut row[..n];
                if !accumulate {
                    row.fill(0.0);
                }
                for p in 0..parts {
                    for (r, &v) in row.iter_mut().zip(&partials_ref[p * mn + i * n..][..n]) {
                        *r += v;
                    }
                }
                if let Some(e) = epi {
                    e.apply(i, row);
                }
            },
        );
        crate::cpu::recycle(partials);
        return;
    }
    let threads = if super::gemm_flops(m, n, k) < PAR_FLOPS { 1 } else { threads };
    let dst = if accumulate { Destination::Add } else { Destination::Overwrite };
    gemm_blocked(m, n, 0..k, a, b, c, ldc, dst, threads, epi);
}

/// Continue a dot product that stopped inside the first K block. Unlike post-accumulation,
/// the initial destination values enter the first multiply-add. Full column tiles only.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_continue(
    m: usize,
    n: usize,
    k: usize,
    a: &super::Strided<'_>,
    b: &dyn Operand,
    c: &mut [f32],
    threads: usize,
    epi: BiasAct<'_>,
) {
    assert!(m > 0 && n > 0 && n.is_multiple_of(NR) && (1..=KC).contains(&k));
    assert_eq!(m.checked_mul(n), Some(c.len()));
    assert!(ARows::of(a, m, k).is_some());
    let threads = if super::gemm_flops(m, n, k) < PAR_FLOPS { 1 } else { threads };
    gemm_blocked(m, n, 0..k, Lhs::Operand(a), b, c, n, Destination::Continue, threads, Some(epi));
}

/// Number of K parts for a GEMM whose C is too small to keep every thread busy with tiles but whose K is long,
/// or 1. A function of the shape only, for reproducibility.
pub(super) fn k_split_parts(m: usize, n: usize, k: usize) -> usize {
    if k < super::MIN_SPLIT_K || super::gemm_flops(m, n, k) < PAR_FLOPS {
        return 1;
    }
    let (mut mc, mut nc) = (144usize, 512usize);
    while m.div_ceil(mc) * n.div_ceil(nc) < 3 * K_SPLIT_THREADS {
        let (can_n, can_m) = (nc > 64 && n > nc / 2, mc > 18 && m > mc / 2);
        if can_n && (nc >= 2 * mc || !can_m) {
            nc /= 2;
        } else if can_m {
            mc /= 2;
        } else {
            break;
        }
    }
    if m.div_ceil(mc) * n.div_ceil(nc) >= K_SPLIT_THREADS {
        1
    } else {
        (k / (2 * KC)).clamp(2, K_SPLIT_THREADS)
    }
}

const K_SPLIT_THREADS: usize = 32;

/// Like [`with_scratch`], yielding a 64-byte-aligned `len`-float slice and skipping TLS lookup when `len == 0`.
pub(crate) fn with_aligned_scratch<R>(len: usize, f: impl FnOnce(&mut [f32]) -> R) -> R {
    if len == 0 {
        return f(&mut []);
    }
    with_scratch(len + 16, |buf| {
        let off = buf.as_ptr().align_offset(64).min(16);
        f(&mut buf[off..off + len])
    })
}

/// When the initial contents of C enter the dot product. Only the latter two
/// modes may read from C on the first K block, and both require it initialized.
#[derive(Clone, Copy)]
enum Destination {
    /// Start from zero and overwrite C.
    Overwrite,
    /// Complete a K block, then add C as a separately rounded partial sum.
    Add,
    /// Use C as the initial accumulator for a single block of full-width tiles.
    Continue,
}

/// Rows of a tall tile that share one sweep over its packed B. Their `KC` columns of A (48 KiB) stay in L2 from panel to
/// panel, and rows read in place, each on a page of its own, stay in the first-level TLB.
const MC: usize = 8 * MR;
/// Most floats of A under a depth block that stay in L2 as they are (512 KiB). Smaller blocks would only read B again.
const MC_MIN_FLOATS: usize = 1 << 17;

/// Run one `kb` depth block (`kc` deep) on tile `(i0..i1, j0..j1)` from packed B panels `pb` (stride `pstride`), about
/// [`MC`] rows at a time if it is tall. The blocks only change which rows come first, so no bit of the result depends on
/// them.
#[allow(clippy::too_many_arguments)]
#[inline]
fn run_tile_kb(
    sb: SuperBlock<'_>,
    i0: usize,
    i1: usize,
    j0: usize,
    j1: usize,
    kb: usize,
    kc: usize,
    pstride: usize,
    pb: &[f32],
    cp: *mut f32,
    ldc: usize,
    dst: Destination,
    kern: Kernel,
    akern: ARowsKernel,
    reg: Option<BiasAct<'_>>,
) {
    let rows = i1 - i0;
    if rows.saturating_mul(kc) <= MC_MIN_FLOATS || j1 - j0 <= NR {
        return run_rows_kb(sb, i0, i1, j0, j1, kb, kc, pstride, pb, cp, ldc, dst, kern, akern, reg);
    }
    for block in row_blocks(rows) {
        let (i0, i1) = (i0 + block.start, i0 + block.end);
        run_rows_kb(sb, i0, i1, j0, j1, kb, kc, pstride, pb, cp, ldc, dst, kern, akern, reg);
    }
}

/// Cut `rows > 0` rows into blocks of at most [`MC`]. Each starts on a panel of [`MR`] rows, and their sizes differ by one
/// panel at most (the tile's last panel may be short), so none is a short rest that no paired kernel takes.
pub(super) fn row_blocks(rows: usize) -> impl Iterator<Item = std::ops::Range<usize>> {
    let (panels, blocks) = (rows.div_ceil(MR), rows.div_ceil(MC));
    let (each, longer) = (panels / blocks, panels % blocks);
    let start = move |block: usize| (block * each + block.min(longer)) * MR;
    (0..blocks).map(move |block| start(block)..start(block + 1).min(rows))
}

/// [`run_tile_kb`] for one block of rows.
#[allow(clippy::too_many_arguments)]
#[inline]
fn run_rows_kb(
    sb: SuperBlock<'_>,
    i0: usize,
    i1: usize,
    j0: usize,
    j1: usize,
    kb: usize,
    kc: usize,
    pstride: usize,
    pb: &[f32],
    cp: *mut f32,
    ldc: usize,
    dst: Destination,
    kern: Kernel,
    akern: ARowsKernel,
    reg: Option<BiasAct<'_>>,
) {
    let panels = (j1 - j0).div_ceil(NR);
    let acc = matches!(dst, Destination::Add) || !sb.first || kb != 0;
    let finished = sb.last && kb + kc == sb.ksz;
    let mut q = 0;
    #[cfg(target_arch = "x86_64")]
    if super::pair::enabled(i1 - i0, j1 - j0, kc) {
        // Consume only complete pairs. The ordinary loop handles the last panel
        // and any partial columns, including a full panel next to a short one.
        let full_panels = (j1 - j0) / NR;
        let seed = matches!(dst, Destination::Continue);
        while q + 2 <= full_panels {
            let j = j0 + q * NR;
            let first = pb[q * pstride..].as_ptr();
            let second = pb[(q + 1) * pstride..].as_ptr();
            let epi = reg.filter(|_| finished);
            // SAFETY: both packed panels contain kc rows of NR elements. A covers
            // the super-block, this task owns both panels of C, and Continue only
            // runs with initialized C and `sb.ain.is_some()`.
            unsafe {
                let b_pair = |p| (first.add(p * NR), second.add(p * NR));
                let c_pair = cp.add(i0 * ldc + j);
                if let Some(ar) = sb.ain {
                    let ap = |i, mr| ar.panel(i, mr, sb.s0 + kb);
                    if seed {
                        super::pair::run::<1, true>(kc, ap, i0..i1, b_pair, c_pair, ldc, acc, epi);
                    } else {
                        super::pair::run::<1, false>(kc, ap, i0..i1, b_pair, c_pair, ldc, acc, epi);
                    }
                } else {
                    debug_assert!(!seed && i0.is_multiple_of(MR));
                    let pa_base = sb.pa.as_ptr();
                    let ap = |i, _| {
                        let start = pa_base.add((i / MR) * MR * sb.pa_k + (sb.pa_k0 + kb) * MR);
                        std::array::from_fn(|r| start.add(r))
                    };
                    super::pair::run::<MR, false>(kc, ap, i0..i1, b_pair, c_pair, ldc, acc, epi);
                }
            }
            q += 2;
        }
    }
    while q < panels {
        let j = j0 + q * NR;
        let nr = NR.min(j1 - j);
        debug_assert!(!matches!(dst, Destination::Continue) || (sb.ain.is_some() && !acc && nr == NR));
        let bpanel = &pb[q * pstride..q * pstride + kc * NR];
        let mut i = i0;
        while i < i1 {
            let mr = MR.min(i1 - i);
            let re = reg.filter(|_| finished).map(|e| e.kernel_rows(i, mr));
            let cblock = cp.wrapping_add(i * ldc + j);
            // SAFETY: panels/A rows hold `kc` elements and the tile is disjointly owned.
            // Overwrite reads only after a previous K block. Add and Continue take
            // initialized C, and gemm_continue requires full NR-wide column tiles.
            unsafe {
                if let Some(ar) = sb.ain {
                    let ap = ar.panel(i, mr, sb.s0 + kb);
                    akern(kc, &ap, bpanel.as_ptr(), cblock, ldc, mr, nr, acc, re.as_ref());
                } else {
                    let ap = &sb.pa[(i / MR) * MR * sb.pa_k + (sb.pa_k0 + kb) * MR..];
                    debug_assert!(ap.len() >= kc * MR);
                    kern(kc, ap.as_ptr(), bpanel.as_ptr(), cblock, ldc, mr, nr, acc, re.as_ref());
                }
            }
            i += MR;
        }
        q += 1;
    }
}

/// Minimum `total_panels * kc` threshold for sharing packed B across `tm >= 3` row tiles.
const SHARED_B_MIN_PANEL_K: usize = 8192;
/// Maximum shared packed-B buffer size in floats (2 MiB, stays cache-resident across cores).
const SHARED_B_MAX_FLOATS: usize = 1 << 19;

/// The blocked GEMM over `krange`.
#[allow(clippy::too_many_arguments)]
fn gemm_blocked(
    m: usize,
    n: usize,
    krange: std::ops::Range<usize>,
    a: Lhs<'_>,
    b: &dyn Operand,
    c: &mut [f32],
    ldc: usize,
    dst: Destination,
    threads: usize,
    epi: Option<BiasAct<'_>>,
) {
    let kern = kernel();
    let akern = match dst {
        Destination::Continue => continuation_kernel(),
        Destination::Overwrite | Destination::Add => arows_kernel(),
    };
    let reg = epi.filter(BiasAct::in_kernel);
    let cptr = SendPtr(c.as_mut_ptr());
    let k = krange.len();
    let pm = m.div_ceil(MR);
    let (ain, ks, a_len) = match a {
        Lhs::Operand(op) => {
            let (ain, ks) = lhs_superblock_k(op, m, k, krange.end);
            let a_len = if ain.is_some() { 0 } else { pm * MR * ks };
            (ain, ks, a_len)
        }
        Lhs::Packed { .. } => (None, k, 0),
    };
    let multi = k > ks;
    let g = plan_tiles(m, n, k, threads);
    let (tm, tn) = g.tiles();
    let parallel = threads > 1 && tm * tn > 1;
    let total_panels = n.div_ceil(NR);
    let max_kc = KC.min(ks);
    let max_pstride = b_panel_stride(max_kc);
    let shared_b = tm >= 3
        && parallel
        && total_panels.saturating_mul(max_kc) >= SHARED_B_MIN_PANEL_K
        && total_panels.checked_mul(max_pstride).is_some_and(|v| v <= SHARED_B_MAX_FLOATS);
    let mut pb_shared =
        if shared_b { crate::cpu::take_buffer(total_panels * max_pstride + 16) } else { Vec::new() };
    let pb_off = if shared_b { pb_shared.as_ptr().align_offset(64).min(16) } else { 0 };
    with_aligned_scratch(a_len, |pa_all| {
        let mut s0 = krange.start;
        while s0 < krange.end {
            let ksz = ks.min(krange.end - s0);
            let (first, last) = (s0 == krange.start, s0 + ksz == krange.end);
            let sb = match a {
                Lhs::Operand(op) => {
                    let pa = &mut pa_all[..a_len.min(pm * MR * ksz)];
                    if ain.is_none() {
                        pack_lhs_panels(pa, MR * ksz, parallel, |(p, dst)| {
                            op.pack(p * MR, MR.min(m - p * MR), s0, ksz, MR, dst);
                        });
                    }
                    SuperBlock { s0, ksz, first, last, multi, ain, pa, pa_k: ksz, pa_k0: 0 }
                }
                Lhs::Packed { data, full_k } => {
                    SuperBlock { s0, ksz, first, last, multi, ain: None, pa: data, pa_k: full_k, pa_k0: s0 }
                }
            };
            if shared_b {
                let mut kb = 0;
                while kb < sb.ksz {
                    let kc = KC.min(sb.ksz - kb);
                    let pstride = b_panel_stride(kc);
                    let finished = sb.last && kb + kc == sb.ksz;
                    let pb = &mut pb_shared[pb_off..pb_off + total_panels * pstride];
                    let pb_ptr = SendPtr(pb.as_mut_ptr());
                    let pb_ptr_ref = &pb_ptr;
                    run_par(tn, true, |tj| {
                        let j0 = tj * g.nc;
                        let j1 = (j0 + g.nc).min(n);
                        let p0 = j0 / NR;
                        let panels = (j1 - j0).div_ceil(NR);
                        // SAFETY: tile `tj` owns disjoint panels `p0..p0 + panels` in `pb`.
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(pb_ptr_ref.0.add(p0 * pstride), panels * pstride)
                        };
                        b.pack_panels_strided(j0, j1 - j0, sb.s0 + kb, kc, pstride, dst);
                    });
                    let pb_ref: &[f32] = pb;
                    let cp = &cptr;
                    run_par(tm * tn, true, |t| {
                        let (i0, i1, j0, j1) = tile_bounds(g, m, n, tn, t);
                        let (p0, panels) = (j0 / NR, (j1 - j0).div_ceil(NR));
                        let pb_tile = &pb_ref[p0 * pstride..(p0 + panels) * pstride];
                        run_tile_kb(
                            sb, i0, i1, j0, j1, kb, kc, pstride, pb_tile, cp.0, ldc, dst, kern, akern, reg,
                        );
                        if finished {
                            // SAFETY: tile `(i0..i1, j0..j1)` is inside `c` and exclusively owned.
                            unsafe { apply_tile_epi(epi, reg, cp.0, ldc, i0, i1, j0, j1) };
                        }
                    });
                    kb += KC;
                }
            } else {
                let cp = &cptr;
                run_par(tm * tn, parallel, |t| {
                    let (i0, i1, j0, j1) = tile_bounds(g, m, n, tn, t);
                    let panels = (j1 - j0).div_ceil(NR);
                    with_aligned_scratch(panels * b_panel_stride(KC.min(sb.ksz)), |pb| {
                        let mut kb = 0;
                        while kb < sb.ksz {
                            let kc = KC.min(sb.ksz - kb);
                            let pstride = b_panel_stride(kc);
                            b.pack_panels_strided(j0, j1 - j0, sb.s0 + kb, kc, pstride, pb);
                            run_tile_kb(
                                sb, i0, i1, j0, j1, kb, kc, pstride, pb, cp.0, ldc, dst, kern, akern, reg,
                            );
                            kb += KC;
                        }
                    });
                    if sb.last {
                        // SAFETY: tile `(i0..i1, j0..j1)` is inside `c` and exclusively owned.
                        unsafe { apply_tile_epi(epi, reg, cp.0, ldc, i0, i1, j0, j1) };
                    }
                });
            }
            s0 += ksz;
        }
    });
    crate::cpu::recycle(pb_shared);
}
