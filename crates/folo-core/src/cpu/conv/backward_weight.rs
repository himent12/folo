//! The weight gradient: `dWᵀ = X_unfolded · gyᵀ`. A is the input's shifted rows, read in place ([`gemm_arows`]); B,
//! the output gradient, is packed one L1-sized depth block at a time by the task that multiplies it.

use rayon::prelude::*;

use super::depthwise::depthwise_backward_weight;
use super::shifted::{ShiftedRows, shifted_scratch};
use super::{ConvGeom, image_lanes};
use crate::cpu::elementwise::{SendPtr, transpose_f32_2d, transpose_f32_2d_serial};
use crate::cpu::gemm::{ColumnMap, KC, MR, NR, b_panel_stride, gemm_arows, uses_avx512, with_scratch};
use crate::cpu::{run_par, run_par_chunks};

/// Pack K steps `t0..t0 + kc` of channels `0..w` of one image's output gradient (`gy[c * ohw..]`) as B panels
/// `stride` floats apart. Step `t` is output pixel `(t / wp, t % wp)`, zero in the dropped columns.
#[allow(clippy::too_many_arguments)]
fn pack_grad(
    gy: &[f32],
    ohw: usize,
    map: ColumnMap,
    w: usize,
    t0: usize,
    kc: usize,
    stride: usize,
    dst: &mut [f32],
) {
    for (o0, panel) in (0..w).step_by(NR).zip(dst.chunks_mut(stride)) {
        let (pw, panel) = (NR.min(w - o0), &mut panel[..kc * NR]);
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
fn k_parts(m: usize, n: usize, k: usize) -> usize {
    let mut parts = (k / (2 * KC)).clamp(1, (flops(m, n, k) / WGRAD_TASK_FLOPS).clamp(1, WGRAD_PARTS_MAX));
    while parts > 1 && parts * m * n > WGRAD_PARTIAL_MAX {
        parts = parts.div_ceil(2);
    }
    parts
}

/// Rows of C that repay a task for packing its columns of the output gradient.
const WGRAD_MIN_ROWS: usize = 288;

/// Columns and rows of C per task when `parts` parts run at once. Rows are cut first, so that a task streams less of
/// the input, but every row tile packs its panels again: past `WGRAD_MIN_ROWS`, columns are cut. Any cut gives the
/// same bits.
fn tile_c(m: usize, n: usize, k: usize, parts: usize, threads: usize) -> (usize, usize) {
    let want = (4 * threads).min(flops(m, n, k) / WGRAD_TASK_FLOPS).div_ceil(parts).max(1);
    let tm = (m / WGRAD_MIN_ROWS).clamp(1, want);
    let nc = n.div_ceil(NR).div_ceil(want.div_ceil(tm)) * NR;
    let mc = m.div_ceil(want.div_ceil(n.div_ceil(nc))).next_multiple_of(MR);
    (nc.min(n), mc.min(m))
}

/// Gradient with respect to the weight, written into `gw` (`[O, C/groups, KH, KW]`, overwritten).
pub(crate) fn conv2d_backward_weight(x: &[f32], gy: &[f32], gw: &mut [f32], g: &ConvGeom) {
    if g.is_depthwise() {
        return depthwise_backward_weight(x, gy, gw, g);
    }
    for (grp, gw) in gw.chunks_mut(g.og() * g.kdim()).enumerate() {
        backward_weight_group(x, gy, gw, g, grp);
    }
}

fn backward_weight_group(x: &[f32], gy: &[f32], gw: &mut [f32], g: &ConvGeom, grp: usize) {
    let (cg, og, kdim, ohw, hw) = (g.cg(), g.og(), g.kdim(), g.ohw(), g.h * g.w);
    let wq = if g.is_pointwise() { g.w } else { (g.w + 2 * g.p.padding[1]).div_ceil(g.p.stride[1]) };
    let cols = g.oh * wq;
    // Without dropped columns the whole plane is one run.
    let map = if wq == g.ow { ColumnMap { wp: ohw, ow: ohw } } else { ColumnMap { wp: wq, ow: g.ow } };
    let wave = if g.is_pointwise() { g.n } else { image_lanes(g.n, shifted_scratch(g)) };
    let image = |img: usize| -> ImageRows {
        let planes: Vec<&[f32]> = (0..cg).map(|ci| &x[(img * g.c + grp * cg + ci) * hw..][..hw]).collect();
        if g.is_pointwise() {
            return ImageRows { rows: planes.iter().map(|p| p.as_ptr()).collect(), buf: Vec::new() };
        }
        let ShiftedRows { buf, rows, n, map } = ShiftedRows::new(&planes, g, wave == 1);
        debug_assert_eq!((n, map.wp), (cols, wq));
        ImageRows { rows, buf }
    };

    let (m, n, k) = (kdim, og, g.n * cols);
    let step = k.div_ceil(k_parts(m, n, k)).next_multiple_of(KC);
    let parts = k.div_ceil(step);
    let threads =
        if flops(m, n, k) >= crate::cpu::gemm::PAR_FLOPS { rayon::current_num_threads() } else { 1 };
    let (nc, mc) = tile_c(m, n, k, (parts * wave / g.n).max(1), threads);
    let (tn, tm) = (n.div_ceil(nc), m.div_ceil(mc));
    // Part `p` of C, `m x n`, as column tiles one after another: rows of tile `tj` start at `p * m * n + tj * nc * m`.
    let mut partial = crate::cpu::alloc_uninit(parts * m * n);
    let pptr = SendPtr(partial.as_mut_ptr());
    // The AVX-512 kernel multiplies panels in pairs.
    let panels = if uses_avx512() { 2 } else { 1 };
    for w0 in (0..g.n).step_by(wave) {
        let w1 = (w0 + wave).min(g.n);
        let images: Vec<ImageRows> = if w1 - w0 > 1 && threads > 1 && !g.is_pointwise() {
            (w0..w1).into_par_iter().map(image).collect()
        } else {
            (w0..w1).map(image).collect()
        };
        let (p0, p1) = (w0 * cols / step, (w1 * cols).div_ceil(step));
        run_par((p1 - p0) * tn * tm, threads > 1, |t| {
            let pptr = &pptr;
            let (p, tj, ti) = (p0 + t / (tn * tm), t / tm % tn, t % tm);
            let (j0, i0) = (tj * nc, ti * mc);
            let (jw, iw) = (nc.min(n - j0), mc.min(m - i0));
            let (k0, k1) = (p * step, ((p + 1) * step).min(k));
            let (mut kk, hi) = (k0.max(w0 * cols), k1.min(w1 * cols));
            // SAFETY: rows `i0..i0 + iw` of column tile `tj` of part `p` belong to this task alone in this wave.
            let c =
                unsafe { std::slice::from_raw_parts_mut(pptr.0.add(p * m * n + j0 * m + i0 * jw), iw * jw) };
            with_scratch(panels * b_panel_stride(KC) + NR, |buf| {
                let off = buf.as_ptr().align_offset(64).min(NR);
                let buf = &mut buf[off..];
                while kk < hi {
                    // Depth blocks restart at every image, as its rows are only contiguous within it.
                    let (img, t0) = (kk / cols, kk % cols);
                    let kc = KC.min(cols - t0).min(hi - kk);
                    let (gimg, stride) = (&gy[(img * g.o + grp * og + j0) * ohw..], b_panel_stride(kc));
                    for j in (0..jw).step_by(panels * NR) {
                        let w = (panels * NR).min(jw - j);
                        pack_grad(&gimg[j * ohw..], ohw, map, w, t0, kc, stride, buf);
                        let rows = &images[img - w0].rows[i0..i0 + iw];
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
