//! The weight gradient: `dWᵀ = X_unfolded · gyᵀ`. A is the input's shifted rows, read in place ([`gemm_arows`]); B,
//! the output gradient, is packed one L1-sized depth block at a time by the task that multiplies it. Batches of small
//! maps copy both, to multiply several images at once ([`SmallMaps`]). Extreme paddings and inputs that are not finite
//! take [`direct_group`], which visits only taps inside the input.

use std::ops::Range;

use rayon::prelude::*;
use smallvec::SmallVec;

use super::depthwise::{PlaneWgrad, depthwise_backward_weight};
use super::shifted::{ShiftedRows, checked_len, shifted_fits, shifted_scratch};
use super::{ConvGeom, image_lanes};
use crate::cpu::elementwise::{SendPtr, transpose_f32_2d, transpose_f32_2d_serial};
use crate::cpu::gemm::{ColumnMap, KC, MR, NR, b_panel_stride, gemm_arows, uses_avx512, with_scratch};
use crate::cpu::{run_par, run_par_chunks};

/// Pack K steps `t0..t0 + kc` of channels `0..w` of one image's output gradient (`gy[c * ohw..]`) as B panels
/// `stride` floats apart, from row `at` of the panels on. Step `t` is output pixel `(t / wp, t % wp)`, zero in the
/// dropped columns.
#[allow(clippy::too_many_arguments)]
fn pack_grad(
    gy: &[f32],
    ohw: usize,
    map: ColumnMap,
    at: usize,
    w: usize,
    t0: usize,
    kc: usize,
    stride: usize,
    dst: &mut [f32],
) {
    for (o0, panel) in (0..w).step_by(NR).zip(dst.chunks_mut(stride)) {
        let (pw, panel) = (NR.min(w - o0), &mut panel[at * NR..(at + kc) * NR]);
        if pw < NR {
            panel.fill(0.0);
        }
        let mut kk = 0;
        while kk < kc {
            let (oy, ox) = ((t0 + kk) / map.wp, (t0 + kk) % map.wp);
            let run = (map.wp - ox).min(kc - kk);
            let kept = map.ow.saturating_sub(ox).min(run);
            if kept > 0 {
                let src = &gy[o0 * ohw + oy * map.ow + ox..];
                transpose_f32_2d_serial(src, ohw, &mut panel[kk * NR..], NR, pw, kept);
            }
            panel[(kk + kept) * NR..(kk + run) * NR].fill(0.0);
            kk += run;
        }
    }
}

/// One image's A operand: a pointer to each `(channel, ky, kx)` row and the copy they point into, if any.
struct ImageRows {
    rows: Vec<*const f32>,
    buf: Vec<f32>,
}

// SAFETY: pointers are only read, into `buf` or the caller's input, both alive and unmodified while used.
unsafe impl Send for ImageRows {}
// SAFETY: as above.
unsafe impl Sync for ImageRows {}

const WGRAD_PARTS_MAX: usize = 128;
const WGRAD_PARTIAL_MAX: usize = 1 << 22;
/// Smallest amount of work (flops) worth a task of its own.
const WGRAD_TASK_FLOPS: usize = 1 << 19;

fn flops(m: usize, n: usize, k: usize) -> usize {
    2usize.saturating_mul(m).saturating_mul(n).saturating_mul(k)
}

/// How many parts K is cut into, each summed on its own: a function of the shape only, for reproducibility.
pub(super) fn k_parts(m: usize, n: usize, k: usize) -> usize {
    let mut parts = (k / (2 * KC)).clamp(1, (flops(m, n, k) / WGRAD_TASK_FLOPS).clamp(1, WGRAD_PARTS_MAX));
    while parts > 1 && parts.saturating_mul(m).saturating_mul(n) > WGRAD_PARTIAL_MAX {
        parts = parts.div_ceil(2);
    }
    parts
}

/// Rows of C that repay a task for packing its columns of the output gradient.
const WGRAD_MIN_ROWS: usize = 288;

/// Columns and rows of C per task when `parts` parts run at once. Rows are cut first, so that a task streams less of
/// the input, but every row tile packs its panels again: at `min_rows`, columns are cut. Any cut gives the same bits.
fn tile_c([m, n, k]: [usize; 3], min_rows: usize, parts: usize, threads: usize) -> (usize, usize) {
    let want = (4 * threads).min(flops(m, n, k) / WGRAD_TASK_FLOPS).div_ceil(parts).max(1);
    let tm = (m / min_rows).clamp(1, want);
    let nc = n.div_ceil(NR).div_ceil(want.div_ceil(tm)) * NR;
    let mc = m.div_ceil(want.div_ceil(n.div_ceil(nc))).next_multiple_of(MR);
    (nc.min(n), mc.min(m))
}

/// Up to this many output pixels per image, depth blocks span several images ([`SmallMaps`]): blocks as short as such
/// an image would load and store C far more often than they need to. Measured on AVX2 cores: at 6x6 outputs the
/// copies and the shorter blocks cost about the same.
const SMALL_MAP_MAX: usize = 36;
/// Rows of A a [`SmallMaps`] task copies at a time (48 KiB), and the fewest worth a task that packs its own B.
const SMALL_MAP_ROWS: usize = 8 * MR;

/// The operands of one group whose images have few output pixels: A and B of a depth block of whole images, copied by
/// the task that multiplies them.
struct SmallMaps<'a> {
    x: &'a [f32],
    gy: &'a [f32],
    g: &'a ConvGeom,
    grp: usize,
    /// Rows and columns of a zero-padded input plane.
    padded: [usize; 2],
    /// Where each `(ky, kx)` tap of output pixel 0 is in the padded plane, and how far from there each pixel's is.
    taps: Vec<usize>,
    pixels: Vec<usize>,
}

impl<'a> SmallMaps<'a> {
    fn new(x: &'a [f32], gy: &'a [f32], g: &'a ConvGeom, grp: usize) -> Self {
        let padded = [g.h + 2 * g.p.padding[0], g.w + 2 * g.p.padding[1]];
        let grid = |[h, w]: [usize; 2], [dy, dx]: [usize; 2]| -> Vec<usize> {
            (0..h).flat_map(|y| (0..w).map(move |x| y * dy * padded[1] + x * dx)).collect()
        };
        let (taps, pixels) = (grid([g.kh, g.kw], g.p.dilation), grid([g.oh, g.ow], g.p.stride));
        SmallMaps { x, gy, g, grp, padded, taps, pixels }
    }

    /// Copy the rows `rows` of A for the images `imgs`, one row after another. `pad` holds a padded plane whose border
    /// is zero.
    fn copy_rows(&self, rows: Range<usize>, imgs: Range<usize>, pad: &mut [f32], dst: &mut [f32]) {
        let (g, taps, ohw, hw) = (self.g, self.taps.len(), self.pixels.len(), self.g.h * self.g.w);
        let ([ph, pw], wp, kc) = (g.p.padding, self.padded[1], imgs.len() * ohw);
        for (i, img) in imgs.enumerate() {
            for ci in rows.start / taps..rows.end.div_ceil(taps) {
                let mut plane = &self.x[(img * g.c + self.grp * g.cg() + ci) * hw..][..hw];
                if (ph, pw) != (0, 0) {
                    for (dst, src) in pad[ph * wp..].chunks_exact_mut(wp).zip(plane.chunks_exact(g.w)) {
                        dst[pw..pw + g.w].copy_from_slice(src);
                    }
                    plane = pad;
                }
                for k in rows.start.max(ci * taps)..rows.end.min((ci + 1) * taps) {
                    let src = &plane[self.taps[k - ci * taps]..];
                    let row = &mut dst[(k - rows.start) * kc + i * ohw..][..ohw];
                    row.iter_mut().zip(&self.pixels).for_each(|(d, &at)| *d = src[at]);
                }
            }
        }
    }

    /// `c (+)= A[rows] · B[.., cols]` over the images `imgs`, `per` of them at a time.
    fn multiply(
        &self,
        rows: Range<usize>,
        cols: Range<usize>,
        imgs: Range<usize>,
        per: usize,
        c: &mut [f32],
    ) {
        let (g, ohw, jw) = (self.g, self.g.ohw(), cols.len());
        let (map, b_len) = (ColumnMap { wp: ohw, ow: ohw }, jw.div_ceil(NR) * b_panel_stride(per * ohw));
        let pad_len = self.padded[0] * self.padded[1];
        with_scratch(b_len + pad_len + SMALL_MAP_ROWS * per * ohw + NR, |buf| {
            let off = buf.as_ptr().align_offset(64).min(NR);
            let (b, rest) = buf[off..].split_at_mut(b_len);
            let (pad, a) = rest.split_at_mut(pad_len);
            pad.fill(0.0);
            for i0 in imgs.clone().step_by(per) {
                let block = i0..(i0 + per).min(imgs.end);
                let kc = block.len() * ohw;
                let stride = b_panel_stride(kc);
                for (i, img) in block.clone().enumerate() {
                    let gimg = &self.gy[(img * g.o + self.grp * g.og() + cols.start) * ohw..];
                    pack_grad(gimg, ohw, map, i * ohw, jw, 0, ohw, stride, b);
                }
                for (r, c) in rows.clone().step_by(SMALL_MAP_ROWS).zip(c.chunks_mut(SMALL_MAP_ROWS * jw)) {
                    let m = c.len() / jw;
                    let a = &mut a[..m * kc];
                    self.copy_rows(r..r + m, block.clone(), pad, a);
                    let ptrs: SmallVec<[*const f32; SMALL_MAP_ROWS]> =
                        a.chunks_exact(kc).map(<[f32]>::as_ptr).collect();
                    gemm_arows(m, jw, kc, &ptrs, 0, b, stride, c, jw, i0 != imgs.start);
                }
            }
        });
    }
}

/// Gradient with respect to the weight, written into `gw` (`[O, C/groups, KH, KW]`, overwritten).
pub(crate) fn conv2d_backward_weight(x: &[f32], gy: &[f32], gw: &mut [f32], g: &ConvGeom) {
    if g.is_depthwise() {
        return depthwise_backward_weight(x, gy, gw, g);
    }
    if x.is_empty() || gy.is_empty() || gw.is_empty() {
        return gw.fill(0.0);
    }
    let fits = g.is_pointwise() || shifted_fits(g);
    for (grp, gw) in gw.chunks_mut(g.og() * g.kdim()).enumerate() {
        if fits {
            backward_weight_group(x, gy, gw, g, grp);
        }
        // The GEMM multiplies padding by the gradient and dropped columns by zero, which makes NaN of an infinity. No
        // sum with an infinity or a NaN in it is finite, so a finite result has met none.
        let finite = |v: &[f32]| v.iter().all(|v| v.is_finite());
        if !fits || !(g.is_pointwise() || finite(gw) || (finite(x) && finite(gy))) {
            direct_group(x, gy, gw, g, grp);
        }
    }
}

/// [`backward_weight_group`] one pair of channels at a time, visiting only taps inside the input: slower, but without
/// scratch, and infinities reach only the weights that see them.
fn direct_group(x: &[f32], gy: &[f32], gw: &mut [f32], g: &ConvGeom, grp: usize) {
    let (cg, og, hw, ohw) = (g.cg(), g.og(), g.h * g.w, g.ohw());
    let plane = PlaneWgrad::new(g);
    let par = flops(g.kdim(), og, g.n.saturating_mul(ohw)) >= crate::cpu::gemm::PAR_FLOPS;
    run_par_chunks(gw, g.kh * g.kw, par, |i, gk| {
        gk.fill(0.0);
        for img in 0..g.n {
            let xp = &x[(img * g.c + grp * cg + i % cg) * hw..][..hw];
            plane.add(xp, &gy[(img * g.o + grp * og + i / cg) * ohw..][..ohw], gk);
        }
    });
}

fn backward_weight_group(x: &[f32], gy: &[f32], gw: &mut [f32], g: &ConvGeom, grp: usize) {
    let (cg, og, kdim, ohw, hw) = (g.cg(), g.og(), g.kdim(), g.ohw(), g.h * g.w);
    // Images per depth block: more than one if they are small.
    let per = if ohw <= SMALL_MAP_MAX { (KC / ohw).min(g.n) } else { 1 };
    let wq =
        if g.is_pointwise() || per > 1 { g.ow } else { (g.w + 2 * g.p.padding[1]).div_ceil(g.p.stride[1]) };
    let cols = g.oh * wq;
    // Without dropped columns the whole plane is one run.
    let map = if wq == g.ow { ColumnMap { wp: ohw, ow: ohw } } else { ColumnMap { wp: wq, ow: g.ow } };
    let wave = if g.is_pointwise() || per > 1 { g.n } else { image_lanes(g.n, shifted_scratch(g)) };
    let image = |img: usize| -> ImageRows {
        let planes: Vec<&[f32]> = (0..cg).map(|ci| &x[(img * g.c + grp * cg + ci) * hw..][..hw]).collect();
        if g.is_pointwise() {
            return ImageRows { rows: planes.iter().map(|p| p.as_ptr()).collect(), buf: Vec::new() };
        }
        let ShiftedRows { buf, rows, n, map } = ShiftedRows::new(&planes, g, wave == 1);
        debug_assert_eq!((n, map.wp), (cols, wq));
        ImageRows { rows, buf }
    };

    let (m, n, k) = (kdim, og, checked_len(&[g.n, cols]));
    let step = k.div_ceil(k_parts(m, n, k)).next_multiple_of(if per > 1 { per * ohw } else { KC });
    let parts = k.div_ceil(step);
    let threads =
        if flops(m, n, k) >= crate::cpu::gemm::PAR_FLOPS { rayon::current_num_threads() } else { 1 };
    let min_rows = if per > 1 { SMALL_MAP_ROWS } else { WGRAD_MIN_ROWS };
    let (nc, mc) = tile_c([m, n, k], min_rows, (parts * wave / g.n).max(1), threads);
    let (tn, tm) = (n.div_ceil(nc), m.div_ceil(mc));
    // Part `p` of C, `m x n`, as column tiles one after another: rows of tile `tj` start at `p * m * n + tj * nc * m`.
    let mut partial = crate::cpu::alloc_uninit(checked_len(&[parts, m, n]));
    let pptr = SendPtr(partial.as_mut_ptr());
    // The part, columns and rows of C of task `t`, and the values.
    let tile = |t: usize| {
        let pptr = &pptr;
        let (p, tj, ti) = (t / (tn * tm), t / tm % tn, t % tm);
        let (cols, rows) = (tj * nc..((tj + 1) * nc).min(n), ti * mc..((ti + 1) * mc).min(m));
        let at = p * m * n + cols.start * m + rows.start * cols.len();
        // SAFETY: inside `partial`, whose length was checked above. No two tasks that run at once have the same `t`.
        let c = unsafe { std::slice::from_raw_parts_mut(pptr.0.add(at), rows.len() * cols.len()) };
        (p, cols, rows, c)
    };
    if per > 1 {
        let maps = SmallMaps::new(x, gy, g, grp);
        run_par(parts * tn * tm, threads > 1, |t| {
            let (p, cols, rows, c) = tile(t);
            let imgs = p * step / ohw..((p + 1) * step / ohw).min(g.n);
            maps.multiply(rows, cols, imgs, per, c);
        });
    }
    // The AVX-512 kernel multiplies panels in pairs.
    let panels = if uses_avx512() { 2 } else { 1 };
    for w0 in (0..g.n).step_by(wave).filter(|_| per == 1) {
        let w1 = (w0 + wave).min(g.n);
        let images: Vec<ImageRows> = if w1 - w0 > 1 && threads > 1 && !g.is_pointwise() {
            (w0..w1).into_par_iter().map(image).collect()
        } else {
            (w0..w1).map(image).collect()
        };
        let (p0, p1) = (w0 * cols / step, (w1 * cols).div_ceil(step));
        run_par((p1 - p0) * tn * tm, threads > 1, |t| {
            let (p, js, is, c) = tile(p0 * tn * tm + t);
            let (jw, iw) = (js.len(), is.len());
            let (k0, k1) = (p * step, ((p + 1) * step).min(k));
            let (mut kk, hi) = (k0.max(w0 * cols), k1.min(w1 * cols));
            with_scratch(panels * b_panel_stride(KC) + NR, |buf| {
                let off = buf.as_ptr().align_offset(64).min(NR);
                let buf = &mut buf[off..];
                while kk < hi {
                    // Depth blocks restart at every image, as its rows are only contiguous within it.
                    let (img, t0) = (kk / cols, kk % cols);
                    let kc = KC.min(cols - t0).min(hi - kk);
                    let (gimg, stride) = (&gy[(img * g.o + grp * og + js.start) * ohw..], b_panel_stride(kc));
                    for j in (0..jw).step_by(panels * NR) {
                        let w = (panels * NR).min(jw - j);
                        pack_grad(&gimg[j * ohw..], ohw, map, 0, w, t0, kc, stride, buf);
                        let rows = &images[img - w0].rows[is.clone()];
                        gemm_arows(iw, w, kc, rows, t0, buf, stride, &mut c[j..], jw, kk != k0);
                    }
                    kk += kc;
                }
            });
        });
        images.into_iter().for_each(|im| crate::cpu::recycle(im.buf));
    }

    let (sum, rest) = partial.split_at_mut(m * n);
    let par = threads > 1 && parts * m * n >= crate::cpu::PAR_MIN;
    if parts > 1 {
        let len = (m * n).div_ceil(4 * threads).max(crate::cpu::CHUNK / parts).max(1);
        run_par_chunks(sum, len, par, |i, acc| {
            for part in rest.chunks_exact(m * n) {
                acc.iter_mut().zip(&part[i * len..]).for_each(|(v, &w)| *v += w);
            }
        });
    }
    if tn == 1 {
        transpose_f32_2d(sum, n, gw, m, m, n);
    } else {
        let sum = &*sum;
        run_par_chunks(gw, nc * m, par, |tj, dst| {
            let jw = dst.len() / m;
            transpose_f32_2d_serial(&sum[tj * nc * m..], jw, dst, m, m, jw);
        });
    }
    crate::cpu::recycle(partial);
}
