//! Winograd F(2x2, 3x3) forward for dense 3x3 stride-1 inference convs (`Y = Aᵀ [Σ_c U_c ⊙ V_c] A`),
//! plus shared Winograd weight transform, tiling, row-segment loading, GEMM runner, and block-parallel driver
//! reused by [`super::winograd4`].

use super::winograd_blocks::{block_tiles, two_passes};
use super::{ChannelEpilogue, ConvGeom, ConvInput, for_each_image};
use crate::cpu::elementwise::SendPtr;
#[cfg(target_arch = "x86_64")]
use crate::cpu::gemm::apply_bias_act_avx2;
use crate::cpu::gemm::{
    MR, NR, gemm_packed_a_strided_b_serial, pairs_panels, uses_avx512, with_aligned_scratch,
};
#[cfg(target_arch = "x86_64")]
pub(super) use crate::cpu::has_avx2_fma;
use crate::cpu::{par_for, run_par};

/// Tiles a segment of one tile row is processed in at most (stack buffers).
pub(super) const SEG: usize = 64;
const MAX_CHANNELS: usize = 4096;
const TIMED_THREADS: usize = 8;

/// Floats between two transformed planes of `channels` rows of `tb` tiles, an odd number of cache lines. The transforms
/// touch the same place of every plane in turn, for more planes than an L1 set has ways. The odd number puts these
/// places in different sets for up to 64 planes. `channels * tb` floats alone are often a multiple of the 4 KiB at which
/// sets repeat.
pub(super) fn odd_lines(channels: usize, tb: usize) -> usize {
    ((channels * tb).div_ceil(16) | 1) * 16
}

/// MEASURING ONLY, not for a merge. Bit 1: blocks of two panels. Bit 2: [`odd_lines`] in the stride-1 kernels. 0 is main.
pub static BLOCKS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(3);

pub(super) fn arm(bit: u8) -> bool {
    BLOCKS.load(std::sync::atomic::Ordering::Relaxed) & bit != 0
}

/// Floats between two transformed planes of the stride-1 kernels: [`odd_lines`] on CPUs with the AVX-512 GEMM kernel.
/// On the others the gain was too small to keep (under 1% of folo-n on one thread with AVX2, none measured on more).
pub(super) fn plane_stride(channels: usize, tb: usize) -> usize {
    if arm(2) && uses_avx512() { odd_lines(channels, tb) } else { channels * tb }
}

/// Whether `g` has the 3x3 stride-1 dilation-1 single-group shape Winograd handles.
pub(crate) fn winograd_shape(g: &ConvGeom) -> bool {
    g.kh == 3
        && g.kw == 3
        && g.p.stride == [1, 1]
        && g.p.dilation == [1, 1]
        && g.p.groups == 1
        && g.oh > 0
        && g.ow > 0
        && g.c > 0
}

/// Whether the inference forward of `g` runs as Winograd F(2x2, 3x3) rather than direct shifted-rows GEMM.
pub(crate) fn uses_winograd(g: &ConvGeom) -> bool {
    let tiles = g.oh.div_ceil(2) * g.ow.div_ceil(2);
    winograd_shape(g)
        && g.c >= 16
        && g.o >= 8
        && g.c + g.o <= MAX_CHANNELS
        && (tiles >= 256 || g.c * g.o >= 4096)
}

#[cfg(test)]
thread_local! {
    static CALLS: std::cell::Cell<[usize; 2]> = const { std::cell::Cell::new([0; 2]) };
}
#[cfg(test)]
pub(crate) fn calls() -> [usize; 2] {
    CALLS.get()
}
#[cfg(test)]
pub(super) fn count(i: usize) {
    CALLS.with(|c| {
        let mut v = c.get();
        v[i] += 1;
        c.set(v);
    });
}

/// Fill `seg` with input row `y` from `x0`, zero-padded outside `[0, h) x [0, w)`.
#[inline(always)]
pub(super) fn load_row_seg(
    plane: &[f32],
    y: isize,
    (h, w): (isize, isize),
    x0: isize,
    (lo, hi): (isize, isize),
    seg: &mut [f32],
) {
    if (0..h).contains(&y) && lo < hi {
        let row = &plane[(y * w) as usize..((y + 1) * w) as usize];
        let (a, b) = ((lo - x0) as usize, (hi - x0) as usize);
        seg[..a].fill(0.0);
        seg[a..b].copy_from_slice(&row[lo as usize..hi as usize]);
        seg[b..].fill(0.0);
    } else {
        seg.fill(0.0);
    }
}

/// Generic `U = G g Gᵀ` weight transform via 1D transform `apply_g` (`ALPHA x 3`, `XI = ALPHA * ALPHA`),
/// pre-packed into `[XI][o.div_ceil(MR)][c][MR]` in `f64` and rounded once. When `check_finite`, returns `None`
/// on non-finite.
pub(super) fn try_transform_weights_g<const ALPHA: usize, const XI: usize>(
    wt: &[f32],
    o: usize,
    c: usize,
    check_finite: bool,
    apply_g: impl Fn([f64; 3]) -> [f64; ALPHA],
) -> Option<Vec<f32>> {
    let wt_len = o.checked_mul(c).and_then(|v| v.checked_mul(9)).expect("winograd: weight length overflow");
    let pm = o.div_ceil(MR);
    let u_len = pm
        .checked_mul(c)
        .and_then(|v| v.checked_mul(MR))
        .and_then(|v| v.checked_mul(XI))
        .expect("winograd: U length overflow");
    assert_eq!(wt.len(), wt_len, "winograd: weights are not O x C x 3 x 3");
    let mut u = vec![0f32; u_len];
    for (k, g) in wt.as_chunks::<9>().0.iter().enumerate() {
        let ((oc_i, ci), g) = ((k / c, k % c), std::array::from_fn::<f64, 9, _>(|i| g[i] as f64));
        let (p, r_off) = (oc_i / MR, oc_i % MR);
        let mut t = [[0f64; 3]; ALPHA];
        for j in 0..3 {
            let col = apply_g([g[j], g[3 + j], g[6 + j]]);
            for i in 0..ALPHA {
                t[i][j] = col[i];
            }
        }
        for (i, r) in t.iter().enumerate() {
            for (j, v) in apply_g(*r).into_iter().enumerate() {
                let val = v as f32;
                if check_finite && !val.is_finite() {
                    return None;
                }
                u[(((i * ALPHA + j) * pm + p) * c + ci) * MR + r_off] = val;
            }
        }
    }
    Some(u)
}

/// `U = G g Gᵀ` of every `(o, c)` 3x3 kernel, pre-packed into `[16][o.div_ceil(MR)][c][MR]`.
pub(crate) fn transform_weights(wt: &[f32], o: usize, c: usize) -> Vec<f32> {
    #[cfg(test)]
    count(0);
    // Avoid explicit `0.0 * g_i` products so non-finite weights at untouched positions do not produce NaN.
    try_transform_weights_g::<4, 16>(wt, o, c, false, |[g0, g1, g2]| {
        [g0, 0.5 * (g0 + g1 + g2), 0.5 * (g0 - g1 + g2), g2]
    })
    .unwrap()
}

/// Output tiles a Winograd pass computes in one image: all (`0..n`) or a sorted list of tile indices.
#[derive(Clone, Copy)]
pub(super) enum Tiles<'a> {
    All(usize),
    List(&'a [u32]),
}

/// One block of tiles `t0..t1` inside `ts`, padded to `tb` columns (multiple of `NR`). The GEMMs multiply the first
/// `cols` of them.
#[derive(Clone, Copy)]
pub(super) struct TileBlock<'a> {
    pub ts: Tiles<'a>,
    pub t0: usize,
    pub t1: usize,
    pub tb: usize,
    pub cols: usize,
}

impl TileBlock<'_> {
    #[inline(always)]
    pub(super) fn n(self) -> usize {
        self.t1 - self.t0
    }

    /// Runs of consecutive tiles in one tile row within `t0..t1`, at most [`SEG`] long: `(ty, tx0, len, pos)`.
    pub(super) fn segments(self, tw: usize) -> impl Iterator<Item = (usize, usize, usize, usize)> {
        let (ts, t0, t1) = (self.ts, self.t0, self.t1);
        let mut t = t0;
        std::iter::from_fn(move || {
            if t >= t1 {
                return None;
            }
            let (tile, len) = match ts {
                Tiles::All(_) => (t, (tw - t % tw).min(t1 - t).min(SEG)),
                Tiles::List(l) => {
                    let first = l[t] as usize;
                    let room = (tw - first % tw).min(t1 - t).min(SEG);
                    let len = (1..room).find(|&k| l[t + k] as usize != first + k).unwrap_or(room);
                    (first, len)
                }
            };
            let seg = (tile / tw, tile % tw, len, t - t0);
            t += len;
            Some(seg)
        })
    }
}

#[inline]
fn run_winograd_gemms<const XI: usize>(
    u: &[f32],
    v: &[f32],
    os: std::ops::Range<usize>,
    pm: usize,
    c: usize,
    blk: TileBlock<'_>,
    m: &mut [f32],
) {
    let (mo, tb) = (os.len(), blk.tb);
    debug_assert!(os.start.is_multiple_of(MR));
    let (p0, p1) = (os.start / MR, os.end.div_ceil(MR));
    let (vs, ms) = (plane_stride(c, tb), plane_stride(mo, tb));
    for xi in 0..XI {
        let a = &u[(xi * pm + p0) * c * MR..(xi * pm + p1) * c * MR];
        let (b, m) = (&v[xi * vs..][..c * tb], &mut m[xi * ms..][..mo * tb]);
        gemm_packed_a_strided_b_serial(mo, blk.cols, c, a, b, tb, m, tb);
    }
}

#[inline(always)]
fn part_range(total: usize, parts: usize, idx: usize) -> std::ops::Range<usize> {
    let (base, rem) = (total / parts, total % parts);
    let s = idx * base + idx.min(rem);
    s..s + base + usize::from(idx < rem)
}

/// Shared single-pass / two-pass block-parallel Winograd driver for F(2x2) and F(4x4).
#[allow(clippy::too_many_arguments)]
pub(super) fn winograd_drive<const TILE: usize, const XI: usize, const MAX_MULT: usize>(
    x: ConvInput<'_>,
    u: &[f32],
    out: &mut [f32],
    g: &ConvGeom,
    lists: Option<&[Vec<u32>]>,
    in_tx: impl Fn(&[&[f32]], usize, TileBlock<'_>, *mut f32) + Sync,
    out_tx: impl Fn(&[f32], std::ops::Range<usize>, TileBlock<'_>, &[&[f32]], *mut f32) + Sync,
) {
    let (c, o) = (g.c, g.o);
    let (pm, all, hw) = (o.div_ceil(MR), g.oh.div_ceil(TILE) * g.ow.div_ceil(TILE), g.h * g.w);
    if let Some(tiles) = lists {
        assert_eq!(tiles.len(), g.n, "winograd: one tile list per image");
        assert!(
            tiles
                .iter()
                .all(|l| l.windows(2).all(|w| w[0] < w[1]) && l.last().is_none_or(|&t| (t as usize) < all)),
            "winograd: tile list not strictly ascending and within bounds"
        );
    }
    for_each_image(out, o * g.ohw(), g.n, 0, |img, out_img, threads| {
        let ts = lists.map_or(Tiles::All(all), |l| Tiles::List(&l[img]));
        let tiles = match ts {
            Tiles::All(n) => n,
            Tiles::List(l) => l.len(),
        };
        if tiles == 0 {
            return;
        }
        let planes = x.planes(img, hw);
        let planes_ref = &planes;
        let pair = arm(1) && pairs_panels(o, 2 * NR, c);
        // For AVX-512 both narrower widths are timed with up to 8 threads. With more, blocks keep their L2-sized one.
        let timed = threads <= TIMED_THREADS || !uses_avx512();
        #[cfg(target_arch = "x86_64")]
        let narrow = !pair
            && timed
            && (threads > 1 || !g.w.is_multiple_of(16))
            && matches!(ts, Tiles::All(_))
            && g.p.padding == [1, 1]
            && g.h.is_multiple_of(TILE)
            && g.w.is_multiple_of(TILE)
            && has_avx2_fma()
            && (arm(1) || !crate::cpu::gemm::uses_avx512());
        #[cfg(not(target_arch = "x86_64"))]
        let narrow = false;
        let tb = block_tiles((tiles, threads), (c, o), (XI, MAX_MULT), (pair && timed, narrow));
        let blocks = tiles.div_ceil(tb);
        let blk = |b: usize| {
            let (t0, t1) = (b * tb, ((b + 1) * tb).min(tiles));
            TileBlock { ts, t0, t1, tb, cols: if pair { (t1 - t0).next_multiple_of(NR) } else { tb } }
        };
        let optr = SendPtr(out_img.as_mut_ptr());
        let optr = &optr;
        if two_passes(blocks, threads, (c, o)) {
            let (cparts, vlen) =
                (threads.div_ceil(blocks).min(c.div_ceil(8)).max(1), XI * plane_stride(c, tb));
            let mut vall = crate::cpu::alloc_uninit(blocks * vlen + 16);
            let off = vall.as_ptr().align_offset(64).min(16);
            let vptr = &SendPtr(vall[off..].as_mut_ptr());
            par_for(blocks * cparts, &|q| {
                let (b, ci) = (q / cparts, part_range(c, cparts, q % cparts));
                // SAFETY: block `b`'s V is at `b * vlen`; this task owns rows `(xi, ci)`.
                in_tx(&planes_ref[ci.clone()], ci.start, blk(b), unsafe { vptr.0.add(b * vlen) });
            });
            let vall_ref = &vall[off..];
            // Every panel of every block has its own `XI` planes, all with room for `MR` rows.
            let panel_len = XI * plane_stride(MR, tb);
            let m_base = |b: usize, part: usize| {
                if arm(2) { (b * pm + part) * panel_len } else { (b * o + part * MR) * XI * tb }
            };
            let m_total = blocks.checked_mul(if arm(2) { pm * panel_len } else { XI * o * tb });
            if blocks * pm < threads && c.saturating_mul(o) >= 8192 && m_total.is_some_and(|v| v <= (1 << 24))
            {
                // Parallelize across the `XI` independent GEMM planes into `mall` before parallel `out_tx` over `o`.
                let xi_parts = threads.div_ceil(blocks * pm).clamp(1, XI);
                let mut mall = crate::cpu::alloc_uninit(m_total.unwrap());
                let mptr = &SendPtr(mall.as_mut_ptr());
                par_for(blocks * pm * xi_parts, &|q| {
                    let (bp, xp) = (q / xi_parts, q % xi_parts);
                    let (b, part) = (bp / pm, bp % pm);
                    let (o0, o1) = (part * MR, ((part + 1) * MR).min(o));
                    let (mo, v) = (o1 - o0, &vall_ref[b * vlen..(b + 1) * vlen]);
                    let (base, vs, ms) = (m_base(b, part), plane_stride(c, tb), plane_stride(mo, tb));
                    for xi in part_range(XI, xi_parts, xp) {
                        let a = &u[(xi * pm + part) * c * MR..(xi * pm + part + 1) * c * MR];
                        let bv = &v[xi * vs..][..c * tb];
                        // SAFETY: `(b, part, xi)` owns disjoint `[base + xi * ms .. + mo * tb]` in `mall`.
                        let m_dst =
                            unsafe { std::slice::from_raw_parts_mut(mptr.0.add(base + xi * ms), mo * tb) };
                        gemm_packed_a_strided_b_serial(mo, blk(b).cols, c, a, bv, tb, m_dst, tb);
                    }
                });
                let mall_ref = &mall;
                par_for(blocks * pm, &|q| {
                    let (b, part) = (q / pm, q % pm);
                    let (o0, o1) = (part * MR, ((part + 1) * MR).min(o));
                    out_tx(
                        &mall_ref[m_base(b, part)..][..XI * plane_stride(o1 - o0, tb)],
                        o0..o1,
                        blk(b),
                        planes_ref,
                        optr.0,
                    );
                });
                crate::cpu::recycle(mall);
            } else {
                let target_o = if c.saturating_mul(o) >= 16_384 { threads + threads / 2 } else { threads };
                let oparts = target_o.div_ceil(blocks).min(pm).max(1);
                par_for(blocks * oparts, &|q| {
                    let (b, s) = (q / oparts, part_range(pm, oparts, q % oparts));
                    let (o0, o1) = (s.start * MR, (s.end * MR).min(o));
                    let v = &vall_ref[b * vlen..(b + 1) * vlen];
                    with_aligned_scratch(XI * plane_stride(o1 - o0, tb), |m| {
                        run_winograd_gemms::<XI>(u, v, o0..o1, pm, c, blk(b), m);
                        out_tx(m, o0..o1, blk(b), planes_ref, optr.0);
                    });
                });
            }
            crate::cpu::recycle(vall);
            return;
        }
        run_par(blocks, threads > 1, |b| {
            with_aligned_scratch(XI * (plane_stride(c, tb) + plane_stride(o, tb)), |buf| {
                let (v, m) = buf.split_at_mut(XI * plane_stride(c, tb));
                in_tx(planes_ref, 0, blk(b), v.as_mut_ptr());
                run_winograd_gemms::<XI>(u, v, 0..o, pm, c, blk(b), m);
                out_tx(m, 0..o, blk(b), planes_ref, optr.0);
            });
        });
    });
}

/// Forward conv2d of a [`winograd_shape`] conv into `out` (`[N, O, OH, OW]`, overwritten) with transformed `u`.
pub(crate) fn winograd_forward(
    x: ConvInput<'_>,
    u: &[f32],
    out: &mut [f32],
    g: &ConvGeom,
    epi: Option<ChannelEpilogue<'_>>,
) {
    winograd_run(x, u, out, g, epi, None, true);
}

/// Scalar-transform version of [`winograd_forward`] for SIMD vs scalar bitwise parity tests.
#[cfg(test)]
pub(super) fn winograd_forward_scalar(
    x: ConvInput<'_>,
    u: &[f32],
    out: &mut [f32],
    g: &ConvGeom,
    epi: Option<ChannelEpilogue<'_>>,
) {
    winograd_run(x, u, out, g, epi, None, false);
}

/// [`winograd_forward`] of only the 2x2 output tiles `tiles[img]`, bit for bit identical on those tiles.
pub(crate) fn winograd_forward_at(
    x: ConvInput<'_>,
    u: &[f32],
    out: &mut [f32],
    g: &ConvGeom,
    epi: Option<ChannelEpilogue<'_>>,
    tiles: &[Vec<u32>],
) {
    winograd_run(x, u, out, g, epi, Some(tiles), true);
}

fn winograd_run(
    x: ConvInput<'_>,
    u: &[f32],
    out: &mut [f32],
    g: &ConvGeom,
    epi: Option<ChannelEpilogue<'_>>,
    lists: Option<&[Vec<u32>]>,
    allow_simd: bool,
) {
    debug_assert!(winograd_shape(g));
    #[cfg(test)]
    count(1);
    assert_eq!(u.len(), 16 * g.o.div_ceil(MR) * g.c * MR, "winograd: bad U length");
    winograd_drive::<2, 16, 8>(
        x,
        u,
        out,
        g,
        lists,
        |planes, ci0, blk, v| {
            // SAFETY: `winograd_drive` guarantees exclusive ownership of rows `(xi, ci0..ci0 + planes.len())`.
            unsafe { input_transform(planes, ci0, g, blk, v, allow_simd) }
        },
        |m, os, blk, _planes, out_ptr| {
            // SAFETY: `winograd_drive` guarantees exclusive ownership of channels `os` in `blk`.
            unsafe { output_transform(m, os.len(), os.start, g, epi, blk, out_ptr, allow_simd) }
        },
    );
}

/// Shared F(2x2) input transform body (`Bᵀ d B`) across scalar, AVX2 (`lanes: 8`), and Wasm SIMD128 (`lanes: 4`).
macro_rules! winograd2_input_body {
    (
        planes: $planes:expr, ci0: $ci0:expr, g: $g:expr, blk: $blk:expr, v: $v:expr
        $(, simd: { lanes: $lanes:expr, deint: $deint:expr, load: $load:expr, store: $store:expr, add: $add:expr, sub: $sub:expr })?
    ) => {{
        use $crate::cpu::conv::winograd::{SEG, load_row_seg, plane_stride};
        let (c, h, w) = ($g.c, $g.h as isize, $g.w as isize);
        let [ph, pw] = $g.p.padding.map(|p| p as isize);
        let (tw, n, tb) = ($g.ow.div_ceil(2), $blk.n(), $blk.tb);
        let vs = plane_stride(c, tb);
        let (mut tr, mut seg) = ([[[0f32; SEG]; 4]; 4], [0f32; 2 * SEG + 2]);
        for (cl, plane) in $planes.iter().enumerate() {
            let ci = $ci0 + cl;
            for (ty, tx0, len, pos) in $blk.segments(tw) {
                assert!(len <= SEG && pos + len <= tb);
                let x0 = 2 * tx0 as isize - pw;
                let (lo, hi) = (x0.max(0), (x0 + 2 * len as isize + 2).min(w));
                let s = &mut seg[..2 * len + 2];
                for (r, tr_r) in tr.iter_mut().enumerate() {
                    load_row_seg(plane, 2 * ty as isize + r as isize - ph, (h, w), x0, (lo, hi), s);
                    #[allow(unused_mut)]
                    let mut k = 0usize;
                    $(
                        while k + $lanes <= len {
                            // SAFETY: `2 * (k + $lanes) + 2 <= s.len()` and `k + $lanes <= SEG`.
                            unsafe {
                                let (e0, o0) = ($deint)(s.as_ptr().add(2 * k));
                                let (e1, o1) = ($deint)(s.as_ptr().add(2 * k + 2));
                                let ys = [($sub)(e0, e1), ($add)(o0, e1), ($sub)(e1, o0), ($sub)(o0, o1)];
                                tr_r.iter_mut().zip(&ys).for_each(|(dst_j, &yv)| ($store)(dst_j.as_mut_ptr().add(k), yv));
                            }
                            k += $lanes;
                        }
                    )?
                    for kk in k..len {
                        let [p0, p1, q0, q1] = [s[2 * kk], s[2 * kk + 1], s[2 * kk + 2], s[2 * kk + 3]];
                        (tr_r[0][kk], tr_r[1][kk], tr_r[2][kk], tr_r[3][kk]) = (p0 - q0, p1 + q0, q0 - p1, p1 - q1);
                    }
                }
                for j in 0..4 {
                    // SAFETY: distinct `xi` rows `j, 4+j, 8+j, 12+j` for channel `ci`, exclusively owned.
                    let dsts: [*mut f32; 4] = std::array::from_fn(|i| unsafe { $v.add((4 * i + j) * vs + ci * tb + pos) });
                    #[allow(unused_mut)]
                    let mut k = 0usize;
                    $(
                        while k + $lanes <= len {
                            // SAFETY: `k + $lanes <= len` for all eight buffers.
                            unsafe {
                                let [v0, v1, v2, v3] = std::array::from_fn(|i| ($load)(tr[i][j].as_ptr().add(k)));
                                let ys = [($sub)(v0, v2), ($add)(v1, v2), ($sub)(v2, v1), ($sub)(v1, v3)];
                                dsts.iter().zip(&ys).for_each(|(&dp, &yv)| ($store)(dp.add(k), yv));
                            }
                            k += $lanes;
                        }
                    )?
                    for kk in k..len {
                        let [a0, a1, a2, a3] = [tr[0][j][kk], tr[1][j][kk], tr[2][j][kk], tr[3][j][kk]];
                        let ys = [a0 - a2, a1 + a2, a2 - a1, a1 - a3];
                        // SAFETY: `pos + kk < tb` in this task's owned row.
                        dsts.iter().zip(&ys).for_each(|(&dp, &yv)| unsafe { *dp.add(kk) = yv });
                    }
                }
            }
            if n < tb {
                for xi in 0..16 {
                    // SAFETY: row `(xi, ci)` of `V` is `tb` floats inside `$v`, exclusively owned.
                    unsafe { std::slice::from_raw_parts_mut($v.add(xi * vs + ci * tb + n), tb - n) }.fill(0.0);
                }
            }
        }
    }};
}
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(super) use winograd2_input_body;

/// Shared F(2x2) output transform body (`Aᵀ M A`) across scalar, AVX2 (`lanes: 8`), and Wasm SIMD128 (`lanes: 4`).
macro_rules! winograd2_output_body {
    (
        m: $m:expr, mo: $mo:expr, o0: $o0:expr, g: $g:expr, epi: $epi:expr, blk: $blk:expr, out: $out:expr
        $(, simd: { lanes: $lanes:expr, splat: $splat:expr, load: $load:expr, store: $store:expr, add: $add:expr, sub: $sub:expr, interleave: $interleave:expr, apply_epi: $apply_epi:expr })?
    ) => {{
        use $crate::cpu::conv::winograd::{SEG, plane_stride};
        let (oh, ow, tb) = ($g.oh, $g.ow, $blk.tb);
        let ms = plane_stride($mo, tb);
        let tw = ow.div_ceil(2);
        let (mut sm, mut y_tail) = ([[[0f32; SEG]; 4]; 2], [0f32; 2 * SEG]);
        #[allow(unused_variables)]
        let can_fuse = false;
        $(
            let can_fuse = $epi.is_some_and(|e| e.in_kernel());
            let mut y_simd = [0f32; 2 * $lanes];
        )?
        for ol in 0..$mo {
            let oc = $o0 + ol;
            let mrow = |xi: usize| &$m[xi * ms + ol * tb..][..tb];
            for (ty, tx0, len, pos) in $blk.segments(tw) {
                assert!(len <= SEG && pos + len <= tb);
                for j in 0..4 {
                    let ps: [*const f32; 4] = std::array::from_fn(|i| mrow(4 * i + j)[pos..].as_ptr());
                    #[allow(unused_mut)]
                    let mut k = 0usize;
                    $(
                        while k + $lanes <= len {
                            // SAFETY: `k + $lanes <= len <= SEG`.
                            unsafe {
                                let [v0, v1, v2, v3] = std::array::from_fn(|i| ($load)(ps[i].add(k)));
                                ($store)(sm[0][j].as_mut_ptr().add(k), ($add)(($add)(v0, v1), v2));
                                ($store)(sm[1][j].as_mut_ptr().add(k), ($sub)(($sub)(v1, v2), v3));
                            }
                            k += $lanes;
                        }
                    )?
                    for kk in k..len {
                        // SAFETY: `pos + kk < tb`.
                        let [m0, m1, m2, m3] = std::array::from_fn(|i| unsafe { *ps[i].add(kk) });
                        (sm[0][j][kk], sm[1][j][kk]) = (m0 + m1 + m2, m1 - m2 - m3);
                    }
                }
                let ox0 = 2 * tx0;
                let dst_len = (ox0 + 2 * len).min(ow) - ox0;
                for (r, sm_r) in sm.iter().enumerate() {
                    let oy = 2 * ty + r;
                    if oy >= oh {
                        break;
                    }
                    // SAFETY: row `oy`, columns `ox0..ox0 + dst_len` of channel `oc` belong to this task.
                    let dst = unsafe { std::slice::from_raw_parts_mut($out.add((oc * oh + oy) * ow + ox0), dst_len) };
                    #[allow(unused_mut)]
                    let mut k = 0usize;
                    $(
                        let (fused_act, bv) = if let (true, Some(e)) = (can_fuse, $epi) {
                            let b = e.bias.map_or(0.0, |b| b[oc]);
                            (Some(e.act), ($splat)(if e.act.is_none() && b == 0.0 { -0.0 } else { b }))
                        } else {
                            (None, ($splat)(0.0))
                        };
                        while k + $lanes <= len {
                            // SAFETY: `k + $lanes <= len <= SEG` and `y_simd` holds `2 * $lanes` floats.
                            unsafe {
                                let [v0, v1, v2, v3] = std::array::from_fn(|i| ($load)(sm_r[i].as_ptr().add(k)));
                                let (ye, yo) = (($add)(($add)(v0, v1), v2), ($sub)(($sub)(v1, v2), v3));
                                let (mut o0v, mut o1v) = ($interleave)(ye, yo);
                                if let Some(act) = fused_act {
                                    (o0v, o1v) = (($apply_epi)(o0v, act, bv), ($apply_epi)(o1v, act, bv));
                                }
                                let off = 2 * k;
                                if off + 2 * $lanes <= dst_len {
                                    ($store)(dst.as_mut_ptr().add(off), o0v);
                                    ($store)(dst.as_mut_ptr().add(off + $lanes), o1v);
                                } else {
                                    ($store)(y_simd.as_mut_ptr(), o0v);
                                    ($store)(y_simd.as_mut_ptr().add($lanes), o1v);
                                    dst[off..].copy_from_slice(&y_simd[..dst_len - off]);
                                }
                            }
                            k += $lanes;
                        }
                    )?
                    let tail_off = 2 * k;
                    if tail_off < dst_len {
                        for (t, yy) in y_tail.as_chunks_mut::<2>().0[..len - k].iter_mut().enumerate() {
                            let idx = k + t;
                            let [s0, s1, s2, s3] = [sm_r[0][idx], sm_r[1][idx], sm_r[2][idx], sm_r[3][idx]];
                            *yy = [s0 + s1 + s2, s1 - s2 - s3];
                        }
                        let tail_dst = &mut dst[tail_off..];
                        tail_dst.copy_from_slice(&y_tail[..tail_dst.len()]);
                        if let (true, Some(e)) = (can_fuse, $epi) {
                            e.apply(oc, tail_dst);
                        }
                    }
                    if let (false, Some(e)) = (can_fuse, $epi) {
                        e.apply(oc, dst);
                    }
                }
            }
        }
    }};
}
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(super) use winograd2_output_body;

unsafe fn input_transform(
    planes: &[&[f32]],
    ci0: usize,
    g: &ConvGeom,
    blk: TileBlock<'_>,
    v: *mut f32,
    allow_simd: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if allow_simd && has_avx2_fma() {
        if let Some(plan) = DenseRows::<2, true>::new(g, blk) {
            // SAFETY: the plan describes this block and AVX2+FMA are available.
            return unsafe { dense_input(planes, ci0, g, blk, v, &plan) };
        }
        // SAFETY: AVX2+FMA detected; contract forwarded.
        return unsafe { input_transform_avx2(planes, ci0, g, blk, v) };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if allow_simd {
        // SAFETY: contract forwarded.
        return unsafe { super::winograd_wasm::input_transform_wasm(planes, ci0, g, blk, v) };
    }
    let _ = allow_simd;
    winograd2_input_body!(planes: planes, ci0: ci0, g: g, blk: blk, v: v);
}

/// # Safety
/// The input plan must cover `blk`. The caller owns the rows for these input channels
/// in `v` (16 planes, `plane_stride` apart), and AVX2 and FMA must be available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dense_input(
    planes: &[&[f32]],
    ci0: usize,
    g: &ConvGeom,
    blk: TileBlock<'_>,
    v: *mut f32,
    plan: &DenseRows<2, true>,
) {
    use std::arch::x86_64::*;
    let (mut rows, vs) = ([[0f32; 2 * SEG + 2]; 4], plane_stride(g.c, blk.tb));
    for (cl, plane) in planes.iter().enumerate() {
        plan.load(plane, g.w, &mut rows);
        let ci = ci0 + cl;
        for k in (0..blk.tb).step_by(8) {
            let [left, right] = plan.edges(k);
            // SAFETY: each row has 2*tb + 2 pixels, and this task owns V's (xi, ci) rows.
            unsafe {
                let tr: [[_; 4]; 4] = std::array::from_fn(|r| {
                    let sp = rows[r].as_ptr().add(2 * k);
                    let (a, b) = super::shifted::deint8_even_odd(sp);
                    let (c, d) = super::shifted::deint8_even_odd(sp.add(2));
                    [
                        _mm256_sub_ps(_mm256_and_ps(a, left), c),
                        _mm256_add_ps(b, c),
                        _mm256_sub_ps(c, b),
                        _mm256_sub_ps(b, _mm256_and_ps(d, right)),
                    ]
                });
                for j in 0..4 {
                    let [a, b, c, d] = tr.each_ref().map(|row| row[j]);
                    let ys =
                        [_mm256_sub_ps(a, c), _mm256_add_ps(b, c), _mm256_sub_ps(c, b), _mm256_sub_ps(b, d)];
                    for (i, y) in ys.into_iter().enumerate() {
                        _mm256_storeu_ps(v.add((i * 4 + j) * vs + ci * blk.tb + k), y);
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn input_transform_avx2(planes: &[&[f32]], ci0: usize, g: &ConvGeom, blk: TileBlock<'_>, v: *mut f32) {
    use std::arch::x86_64::*;
    winograd2_input_body!(
        planes: planes, ci0: ci0, g: g, blk: blk, v: v,
        simd: { lanes: 8, deint: super::shifted::deint8_even_odd, load: _mm256_loadu_ps, store: _mm256_storeu_ps, add: _mm256_add_ps, sub: _mm256_sub_ps }
    );
}

#[allow(clippy::too_many_arguments)]
unsafe fn output_transform(
    m: &[f32],
    mo: usize,
    o0: usize,
    g: &ConvGeom,
    epi: Option<ChannelEpilogue<'_>>,
    blk: TileBlock<'_>,
    out: *mut f32,
    allow_simd: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if allow_simd && has_avx2_fma() {
        if epi.is_none_or(|e| e.in_kernel())
            && let Some(plan) = DenseRows::<2, false>::new(g, blk)
        {
            // SAFETY: the plan describes this block and AVX2+FMA are available.
            return unsafe { dense_output(m, mo, o0, g, epi, blk, out, &plan) };
        }
        // SAFETY: AVX2+FMA detected; contract forwarded.
        return unsafe { output_transform_avx2(m, mo, o0, g, epi, blk, out) };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if allow_simd {
        // SAFETY: contract forwarded.
        return unsafe { super::winograd_wasm::output_transform_wasm(m, mo, o0, g, epi, blk, out) };
    }
    let _ = allow_simd;
    winograd2_output_body!(m: m, mo: mo, o0: o0, g: g, epi: epi, blk: blk, out: out);
}

/// # Safety
/// The output plan must cover `blk`. The caller owns that block in channels o0..o0+mo
/// of `out`, `m` contains 16 planes of mo × tb floats, `plane_stride` apart, and AVX2 and FMA must be available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn dense_output(
    m: &[f32],
    mo: usize,
    o0: usize,
    g: &ConvGeom,
    epi: Option<ChannelEpilogue<'_>>,
    blk: TileBlock<'_>,
    out: *mut f32,
    plan: &DenseRows<2, false>,
) {
    use std::arch::x86_64::*;
    let (mut rows, ms) = ([[0.0f32; 2 * SEG]; 2], plane_stride(mo, blk.tb));
    for ol in 0..mo {
        let oc = o0 + ol;
        let (act, bv) = dense_epi(epi, oc);
        for k in (0..blk.n()).step_by(8) {
            // SAFETY: tb is a multiple of 8 <= SEG and m contains all 16 planes.
            unsafe {
                let sm: [[_; 2]; 4] = std::array::from_fn(|j| {
                    let [a, b, c, d] = std::array::from_fn(|i| {
                        let off = (i * 4 + j) * ms + ol * blk.tb + k;
                        _mm256_loadu_ps(m.as_ptr().add(off))
                    });
                    [_mm256_add_ps(_mm256_add_ps(a, b), c), _mm256_sub_ps(_mm256_sub_ps(b, c), d)]
                });
                for (r, row) in rows.iter_mut().enumerate() {
                    let [a, b, c, d] = std::array::from_fn(|j| sm[j][r]);
                    let (ye, yo) =
                        (_mm256_add_ps(_mm256_add_ps(a, b), c), _mm256_sub_ps(_mm256_sub_ps(b, c), d));
                    let (lo, hi) = (_mm256_unpacklo_ps(ye, yo), _mm256_unpackhi_ps(ye, yo));
                    let interleaved =
                        [_mm256_permute2f128_ps::<0x20>(lo, hi), _mm256_permute2f128_ps::<0x31>(lo, hi)];
                    for (j, x) in interleaved.into_iter().enumerate() {
                        let y = apply_bias_act_avx2(x, act, bv);
                        _mm256_storeu_ps(row.as_mut_ptr().add(2 * k + 8 * j), y);
                    }
                }
            }
        }
        // SAFETY: this task owns the output block in channel oc.
        unsafe { plan.store(out.add(oc * g.ohw()), g.ow, &rows) };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn output_transform_avx2(
    m: &[f32],
    mo: usize,
    o0: usize,
    g: &ConvGeom,
    epi: Option<ChannelEpilogue<'_>>,
    blk: TileBlock<'_>,
    out: *mut f32,
) {
    use std::arch::x86_64::*;
    winograd2_output_body!(
        m: m, mo: mo, o0: o0, g: g, epi: epi, blk: blk, out: out,
        simd: {
            lanes: 8, splat: _mm256_set1_ps, load: _mm256_loadu_ps, store: _mm256_storeu_ps,
            add: _mm256_add_ps, sub: _mm256_sub_ps,
            interleave: |ye, yo| {
                let (lo, hi) = (_mm256_unpacklo_ps(ye, yo), _mm256_unpackhi_ps(ye, yo));
                (_mm256_permute2f128_ps::<0x20>(lo, hi), _mm256_permute2f128_ps::<0x31>(lo, hi))
            },
            apply_epi: apply_bias_act_avx2
        }
    );
}

/// Pack a dense block as a single strip, so 8-tile butterflies can cross row boundaries.
/// The input includes one extra pixel at each end. At internal wraps, AND out the pixel
/// borrowed from the adjacent row before it enters the butterfly.
#[cfg(target_arch = "x86_64")]
pub(super) struct DenseRows<const T: usize, const INPUT: bool> {
    // (offset in one image plane, offset in the strip, pixels)
    runs: [(usize, usize, usize); SEG / 4 + 1],
    count: usize,
    left: [i32; SEG],
    right: [i32; SEG],
}

#[cfg(target_arch = "x86_64")]
impl<const T: usize, const INPUT: bool> DenseRows<T, INPUT> {
    /// A run spans at least four tiles except possibly at the two ends. Thus
    /// `SEG / 4 + 1` entries suffice, even when a block starts mid-row.
    #[inline]
    pub(super) fn new(g: &ConvGeom, blk: TileBlock<'_>) -> Option<Self> {
        if !matches!(blk.ts, Tiles::All(_))
            || g.p.padding != [1, 1]
            || !g.h.is_multiple_of(T)
            || !g.w.is_multiple_of(T)
            || g.w < 4 * T
            // On aligned rows F(2x2) already fills every SIMD lane, and wide
            // F(4x4) blocks amortize the original row transform's setup cost.
            || (g.w.is_multiple_of(16) && (T == 2 || blk.tb > 32))
            || blk.tb > SEG
            || !blk.tb.is_multiple_of(8)
        {
            return None;
        }
        let tw = g.w / T;
        let mut rows = Self { runs: [(0, 0, 0); SEG / 4 + 1], count: 0, left: [-1; SEG], right: [-1; SEG] };
        for (ty, tx0, len, pos) in blk.segments(tw) {
            // Only the outer ends of the strip need real halo pixels. At every
            // internal wrap both adjacent tiles see zero horizontal padding.
            let left = usize::from(INPUT && tx0 > 0);
            let right = usize::from(INPUT && tx0 + len < tw);
            rows.runs[rows.count] =
                (T * (ty * g.w + tx0) - left, T * pos + usize::from(INPUT) - left, T * len + left + right);
            rows.count += 1;
            if INPUT && tx0 == 0 {
                rows.left[pos] = 0;
            }
            if INPUT && tx0 + len == tw {
                rows.right[pos + len - 1] = 0;
            }
        }
        // The first padded tile would otherwise borrow the last real pixel.
        if INPUT && blk.n() < SEG {
            rows.left[blk.n()] = 0;
        }
        Some(rows)
    }
}

#[cfg(target_arch = "x86_64")]
impl<const T: usize> DenseRows<T, true> {
    /// Staging rows are initially zero. The same layout is used for every plane, so
    /// top and bottom padding and unused lanes never need to be cleared again.
    #[inline]
    pub(super) fn load<const R: usize, const S: usize>(
        &self,
        plane: &[f32],
        w: usize,
        rows: &mut [[f32; S]; R],
    ) {
        for &(start, off, n) in &self.runs[..self.count] {
            for (r, row) in rows.iter_mut().enumerate() {
                let index = (start + r * w).wrapping_sub(w);
                if index < plane.len() {
                    row[off..off + n].copy_from_slice(&plane[index..index + n]);
                }
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn edges(&self, k: usize) -> [std::arch::x86_64::__m256; 2] {
        use std::arch::x86_64::*;
        assert!(k <= SEG - 8);
        // SAFETY: both masks have SEG lanes.
        unsafe {
            [
                _mm256_castsi256_ps(_mm256_loadu_si256(self.left.as_ptr().add(k).cast())),
                _mm256_castsi256_ps(_mm256_loadu_si256(self.right.as_ptr().add(k).cast())),
            ]
        }
    }
}

#[cfg(target_arch = "x86_64")]
impl DenseRows<4, false> {
    /// Direct AVX stores need adjacent pairs of tiles in every output run and no
    /// padded lanes in the final vector. Otherwise scatter the staged rows.
    #[inline]
    pub(super) fn vector_offsets(&self, n: usize) -> Option<[usize; SEG / 2]> {
        if !n.is_multiple_of(8) {
            return None;
        }
        let mut offsets = [0; SEG / 2];
        for &(pixel, pos, len) in &self.runs[..self.count] {
            if !len.is_multiple_of(8) {
                return None;
            }
            for i in (0..len).step_by(8) {
                offsets[(pos + i) / 8] = pixel + i;
            }
        }
        Some(offsets)
    }
}

#[cfg(target_arch = "x86_64")]
impl<const T: usize> DenseRows<T, false> {
    /// # Safety
    /// The caller owns this block in the output plane at `out`, with row stride `w`.
    #[inline]
    pub(super) unsafe fn store<const S: usize>(&self, out: *mut f32, w: usize, rows: &[[f32; S]; T]) {
        for &(pixel, pos, len) in &self.runs[..self.count] {
            for (r, row) in rows.iter().enumerate() {
                // SAFETY: a full tile row in the caller's block, distinct from the stack source.
                unsafe {
                    std::ptr::copy_nonoverlapping(row[pos..pos + len].as_ptr(), out.add(pixel + r * w), len)
                };
            }
        }
    }
}

/// Bias and activation in the same form as the GEMM epilogue. Adding -0.0 preserves the
/// sign of zero when no activation is present and scalar bias_act_inplace skips the add.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) fn dense_epi(
    epi: Option<ChannelEpilogue<'_>>,
    oc: usize,
) -> (Option<crate::backend::UnaryOp>, std::arch::x86_64::__m256) {
    let bias = epi.and_then(|e| e.bias).map_or(0.0, |b| b[oc]);
    let act = epi.and_then(|e| e.act);
    let bv = std::arch::x86_64::_mm256_set1_ps(if act.is_none() && bias == 0.0 { -0.0 } else { bias });
    (act, bv)
}
