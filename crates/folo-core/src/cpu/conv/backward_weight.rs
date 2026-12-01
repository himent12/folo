//! The weight gradient: `dWᵀ = X_unfolded · gyᵀ` over shifted rows read in place ([`gemm_arows`]),
//! or `dW = gy · X_unfoldedᵀ` via [`gemm`] over [`Im2ColT`] for strided and narrow pointwise convs.

use rayon::prelude::*;

use super::depthwise::depthwise_backward_weight;
use super::im2col::im2col_segment;
use super::shifted::{ShiftedRows, shifted_scratch};
use super::{ConvGeom, image_lanes};
use crate::cpu::elementwise::{SendPtr, transpose_f32_2d, transpose_f32_2d_serial};
use crate::cpu::gemm::{ColumnMap, KC, MR, NR, Operand, gemm, gemm_arows};
use crate::cpu::{par_chunks, par_for};

struct Im2ColT<'a> {
    x: &'a [f32],
    grp: usize,
    g: ConvGeom,
}

impl Operand for Im2ColT<'_> {
    fn pack(&self, o0: usize, w: usize, k0: usize, kc: usize, width: usize, dst: &mut [f32]) {
        let (g, khw, ohw) = (&self.g, self.g.kh * self.g.kw, self.g.ohw());
        let (sh, ph, pw) = (g.p.stride[0] as isize, g.p.padding[0] as isize, g.p.padding[1] as isize);
        let (dh, dw) = (g.p.dilation[0] as isize, g.p.dilation[1] as isize);
        let dst = &mut dst[..kc * width];
        if w < width {
            dst.fill(0.0);
        }
        for ii in 0..w {
            let kidx = o0 + ii;
            let (ci, r) = (kidx / khw, kidx % khw);
            let (ky, kx) = ((r / g.kw) as isize, (r % g.kw) as isize);
            let (mut t, mut kk) = (k0, 0);
            while kk < kc {
                let (img, s) = (t / ohw, t % ohw);
                let (oy, ox) = (s / g.ow, s % g.ow);
                let len = (g.ow - ox).min(kc - kk);
                let plane = (img * g.c + self.grp * g.cg() + ci) * g.h * g.w;
                let iy = oy as isize * sh - ph + ky * dh;
                im2col_segment(
                    &self.x[plane..plane + g.h * g.w],
                    g,
                    iy,
                    kx * dw - pw,
                    ox,
                    len,
                    &mut dst[kk * width + ii..],
                    width,
                );
                kk += len;
                t += len;
            }
        }
    }
}

struct GradRows<'a> {
    gy: &'a [f32],
    grp: usize,
    g: ConvGeom,
}

impl Operand for GradRows<'_> {
    fn pack(&self, o0: usize, w: usize, k0: usize, kc: usize, width: usize, dst: &mut [f32]) {
        let (g, ohw) = (&self.g, self.g.ohw());
        let dst = &mut dst[..kc * width];
        if w < width {
            dst.fill(0.0);
        }
        let (mut t, mut kk) = (k0, 0);
        while kk < kc {
            let (img, s) = (t / ohw, t % ohw);
            let len = (ohw - s).min(kc - kk);
            for ii in 0..w {
                let row = (img * g.o + self.grp * g.og() + o0 + ii) * ohw + s;
                for (q, &v) in self.gy[row..row + len].iter().enumerate() {
                    dst[(kk + q) * width + ii] = v;
                }
            }
            kk += len;
            t += len;
        }
    }
}

/// One image's output gradient as packed B panels (`dst[q * cols * NR + (oy * wq + ox) * NR + jj]`),
/// zeroed in dropped columns (`ox >= ow`) and channels past `og`.
fn pack_grad_cols(gy: &[f32], og: usize, ohw: usize, map: ColumnMap, cols: usize, dst: &mut [f32]) {
    let (wq, ow) = (map.wp, map.ow);
    for (q, panel) in dst.chunks_mut(cols * NR).enumerate() {
        let o0 = q * NR;
        let w = NR.min(og - o0);
        for (oy, prow) in panel.chunks_mut(wq * NR).enumerate() {
            if w < NR {
                prow.fill(0.0);
            } else {
                prow[ow * NR..].fill(0.0);
            }
            if ow > 0 {
                transpose_f32_2d_serial(&gy[o0 * ohw + oy * ow..], ohw, prow, NR, w, ow);
            }
        }
    }
}

struct ImageRows {
    sr: Option<ShiftedRows>,
    rows: Vec<*const f32>,
    grad: Vec<f32>,
}

// SAFETY: pointers are only read, into `sr` or the caller's input, both alive and unmodified while used.
unsafe impl Send for ImageRows {}
unsafe impl Sync for ImageRows {}

const WGRAD_TASKS: usize = 128;
const WGRAD_PARTIAL_MAX: usize = 1 << 22;

fn wgrad_split(m: usize, n: usize, k: usize) -> (usize, usize) {
    let target = ((2 * m * n * k) >> 19).clamp(1, WGRAD_TASKS);
    let mut parts = (k / (2 * KC)).clamp(1, target);
    while parts > 1 && parts * m * n > WGRAD_PARTIAL_MAX {
        parts = parts.div_ceil(2);
    }
    let tiles = target.div_ceil(parts).min(m.div_ceil(2 * MR)).max(1);
    (parts, tiles)
}

/// Gradient with respect to the weight, written into `gw` (`[O, C/groups, KH, KW]`, overwritten).
pub(crate) fn conv2d_backward_weight(x: &[f32], gy: &[f32], gw: &mut [f32], g: &ConvGeom) {
    if g.is_depthwise() {
        return depthwise_backward_weight(x, gy, gw, g);
    }
    let (og, kdim) = (g.og(), g.kdim());
    let in_place = if g.is_pointwise() { g.cg() >= 64 } else { g.p.stride == [1, 1] };
    if !in_place {
        let k = g.n * g.ohw();
        for grp in 0..g.p.groups {
            let a = GradRows { gy, grp, g: *g };
            let b = Im2ColT { x, grp, g: *g };
            gemm(og, kdim, k, &a, &b, &mut gw[grp * og * kdim..(grp + 1) * og * kdim], kdim, false, true);
        }
        return;
    }
    for grp in 0..g.p.groups {
        backward_weight_group(x, gy, &mut gw[grp * og * kdim..(grp + 1) * og * kdim], g, grp);
    }
}

fn backward_weight_group(x: &[f32], gy: &[f32], gw: &mut [f32], g: &ConvGeom, grp: usize) {
    let (cg, og, kdim, ohw, hw) = (g.cg(), g.og(), g.kdim(), g.ohw(), g.h * g.w);
    let planes = |img: usize| -> Vec<&[f32]> {
        (0..cg).map(|ci| &x[(img * g.c + grp * cg + ci) * hw..][..hw]).collect()
    };
    let (cols, map) = if g.is_pointwise() {
        (hw, ColumnMap { wp: g.w, ow: g.w })
    } else {
        let wq = (g.w + 2 * g.p.padding[1]).div_ceil(g.p.stride[1]);
        (g.oh * wq, ColumnMap { wp: wq, ow: g.ow })
    };
    let b_stride = cols * NR;
    let per_image = og.div_ceil(NR) * b_stride + if g.is_pointwise() { 0 } else { shifted_scratch(g) };
    let wave = image_lanes(g.n, per_image);
    let image = |img: usize| -> ImageRows {
        let mut grad = crate::cpu::alloc_uninit(og.div_ceil(NR) * b_stride);
        pack_grad_cols(&gy[(img * g.o + grp * og) * ohw..], og, ohw, map, cols, &mut grad);
        if g.is_pointwise() {
            ImageRows { sr: None, rows: planes(img).iter().map(|p| p.as_ptr()).collect(), grad }
        } else {
            let mut sr = ShiftedRows::new(&planes(img), g, wave == 1);
            let rows = std::mem::take(&mut sr.rows);
            ImageRows { sr: Some(sr), rows, grad }
        }
    };
    let (m, n, k) = (kdim, og, g.n * cols);
    let (parts, tiles) = wgrad_split(m, n, k);
    let step = k.div_ceil(parts).div_ceil(KC) * KC;
    let parts = k.div_ceil(step);
    let rpt = m.div_ceil(tiles).div_ceil(MR) * MR;
    let tiles = m.div_ceil(rpt);
    let mut partial = crate::cpu::alloc_uninit(parts * m * n);
    let pptr = SendPtr(partial.as_mut_ptr());
    for w0 in (0..g.n).step_by(wave) {
        let w1 = (w0 + wave).min(g.n);
        let images: Vec<ImageRows> =
            if w1 - w0 > 1 { (w0..w1).into_par_iter().map(image).collect() } else { vec![image(w0)] };
        debug_assert!(
            images.iter().all(|im| im.sr.as_ref().is_none_or(|s| s.n == cols && s.map.wp == map.wp))
        );
        let (p0, p1) = (w0 * cols / step, (w1 * cols).div_ceil(step).min(parts));
        let active = p1 - p0;
        let (rpt, tiles) = if wave >= g.n {
            (rpt, tiles)
        } else {
            let r = m.div_ceil(m.div_ceil(2 * MR).min(WGRAD_TASKS.div_ceil(active)).max(1)).div_ceil(MR) * MR;
            (r, m.div_ceil(r))
        };
        let task = |t: usize| {
            let pptr = &pptr;
            let (ti, p) = (t / active, p0 + t % active);
            let (i0, i1) = (ti * rpt, ((ti + 1) * rpt).min(m));
            let (k0, k1) = (p * step, ((p + 1) * step).min(k));
            let (lo, hi) = (k0.max(w0 * cols), k1.min(w1 * cols));
            if lo >= hi {
                return;
            }
            // SAFETY: rows `i0..i1` of partial `p` belong exclusively to this task.
            let c = unsafe { std::slice::from_raw_parts_mut(pptr.0.add(p * m * n + i0 * n), (i1 - i0) * n) };
            let mut kk = lo;
            while kk < hi {
                let (img, t0) = (kk / cols, kk % cols);
                let len = (cols - t0).min(hi - kk);
                let im = &images[img - w0];
                gemm_arows(
                    i1 - i0,
                    n,
                    len,
                    &im.rows[i0..i1],
                    t0,
                    &im.grad[t0 * NR..],
                    b_stride,
                    c,
                    n,
                    kk != k0,
                );
                kk += len;
            }
        };
        if 2 * m * n * k >= crate::cpu::gemm::PAR_FLOPS && tiles * active > 1 {
            par_for(tiles * active, &task);
        } else {
            (0..tiles * active).for_each(task);
        }
        for im in images {
            crate::cpu::recycle(im.grad);
            if let Some(sr) = im.sr {
                crate::cpu::recycle(sr.buf);
            }
        }
    }
    let (sum, rest) = partial.split_at_mut(m * n);
    let add = |(i, row): (usize, &mut [f32])| {
        for p in 0..parts - 1 {
            row.iter_mut().zip(&rest[p * m * n + i * n..][..n]).for_each(|(v, &w)| *v += w);
        }
    };
    if parts * m * n >= crate::cpu::PAR_MIN {
        par_chunks(sum, n, &|i, c| add((i, c)));
    } else {
        sum.chunks_mut(n).enumerate().for_each(add);
    }
    transpose_f32_2d(sum, n, gw, m, m, n);
    crate::cpu::recycle(partial);
}
