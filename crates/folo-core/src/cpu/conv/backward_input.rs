//! The input gradient: at stride 1 the forward conv of the output gradient with the flipped, channel-swapped
//! kernel (no col2im); pointwise convs as `Wᵀ · gy`; strided convs through an unfolded gradient and col2im.

#[cfg(target_arch = "x86_64")]
use super::depthwise::avx2::{add_row_avx2, add_stride2_avx2};
use super::depthwise::{depthwise_backward_input, dw_iy, precompute_kx_cols};
use super::{ConvGeom, conv2d_forward, for_each_image};
use crate::backend::Conv2dParams;
use crate::cpu::gemm::{Strided, gemm_ex};
use crate::cpu::par_chunks;

fn transposed_dx(g: &ConvGeom) -> bool {
    !g.is_depthwise()
        && g.p.stride == [1, 1]
        && g.p.dilation[0] * (g.kh - 1) >= g.p.padding[0]
        && g.p.dilation[1] * (g.kw - 1) >= g.p.padding[1]
}

/// True if [`conv2d_backward_input`] writes every element of `gx`, so it need not be zeroed first.
pub(crate) fn backward_input_overwrites(g: &ConvGeom) -> bool {
    transposed_dx(g)
}

/// Gradient with respect to the input, written into `gx` (`[N, C, H, W]`, zeroed unless
/// [`backward_input_overwrites`]).
pub(crate) fn conv2d_backward_input(gy: &[f32], wt: &[f32], gx: &mut [f32], g: &ConvGeom) {
    if g.is_depthwise() {
        return depthwise_backward_input(gy, wt, gx, g);
    }
    let (cg, og, groups, hw) = (g.cg(), g.og(), g.p.groups, g.h * g.w);
    if g.is_pointwise() {
        for_each_image(gx, g.c * hw, g.n, 0, |img, gx_img, threads| {
            for grp in 0..groups {
                let a = Strided::lhs(wt, grp * og * cg, 1, cg);
                let b = Strided::rhs(gy, (img * g.o + grp * og) * hw, hw, 1);
                gemm_ex(
                    cg,
                    hw,
                    og,
                    &a,
                    &b,
                    &mut gx_img[grp * cg * hw..(grp + 1) * cg * hw],
                    hw,
                    false,
                    threads,
                    None,
                );
            }
        });
        return;
    }
    if !transposed_dx(g) {
        return backward_input_col2im(gy, wt, gx, g);
    }
    let khw = g.kh * g.kw;
    let mut flipped = crate::cpu::alloc_uninit(g.c * og * khw);
    let block = |(b, dst): (usize, &mut [f32])| {
        let rows = dst.len() / (og * khw);
        for oi in 0..og {
            for r in 0..rows {
                let (grp, ci) = ((b * 8 + r) / cg, (b * 8 + r) % cg);
                let src = &wt[((grp * og + oi) * cg + ci) * khw..][..khw];
                dst[(r * og + oi) * khw..][..khw]
                    .iter_mut()
                    .enumerate()
                    .for_each(|(t, v)| *v = src[khw - 1 - t]);
            }
        }
    };
    if flipped.len() >= crate::cpu::PAR_MIN {
        par_chunks(&mut flipped, 8 * og * khw, &|i, c| block((i, c)));
    } else {
        flipped.chunks_mut(8 * og * khw).enumerate().for_each(block);
    }
    let [dh, dw] = g.p.dilation;
    let tg = ConvGeom {
        n: g.n,
        c: g.o,
        h: g.oh,
        w: g.ow,
        o: g.c,
        kh: g.kh,
        kw: g.kw,
        oh: g.h,
        ow: g.w,
        p: Conv2dParams {
            stride: [1, 1],
            padding: [dh * (g.kh - 1) - g.p.padding[0], dw * (g.kw - 1) - g.p.padding[1]],
            dilation: [dh, dw],
            groups,
        },
    };
    conv2d_forward(gy, &flipped, gx, &tg, false, None);
    crate::cpu::recycle(flipped);
}

fn backward_input_col2im(gy: &[f32], wt: &[f32], gx: &mut [f32], g: &ConvGeom) {
    let (cg, og, kdim, ohw, hw) = (g.cg(), g.og(), g.kdim(), g.ohw(), g.h * g.w);
    for_each_image(gx, g.c * hw, g.n, kdim * ohw, |img, gx_img, threads| {
        let mut col = crate::cpu::alloc_uninit(kdim * ohw);
        for grp in 0..g.p.groups {
            let a = Strided::lhs(wt, grp * og * kdim, 1, kdim);
            let b = Strided::rhs(gy, (img * g.o + grp * og) * ohw, ohw, 1);
            gemm_ex(kdim, ohw, og, &a, &b, &mut col, ohw, false, threads, None);
            col2im(&col, &mut gx_img[grp * cg * hw..(grp + 1) * cg * hw], g, threads > 1);
        }
        crate::cpu::recycle(col);
    });
}

fn col2im(col: &[f32], gx: &mut [f32], g: &ConvGeom, parallel: bool) {
    let (khw, ohw, hw) = (g.kh * g.kw, g.ohw(), g.h * g.w);
    if hw == 0 || ohw == 0 || g.cg() == 0 {
        return;
    }
    let ([sh, sw], [ph, _], [dh, _]) = (g.p.stride, g.p.padding, g.p.dilation);
    let kx_cols = precompute_kx_cols(g);
    #[cfg(target_arch = "x86_64")]
    let avx2 = std::is_x86_feature_detected!("avx2");
    let plane = |(ci, gxp): (usize, &mut [f32])| {
        for r in 0..khw {
            let (ky, (d, cols)) = (r / g.kw, &kx_cols[r % g.kw]);
            if cols.is_empty() {
                continue;
            }
            let crow = &col[(ci * khw + r) * ohw..(ci * khw + r + 1) * ohw];
            for oy in 0..g.oh {
                let Some(iy) = dw_iy(oy, sh, ky, dh, ph, g.h) else { continue };
                let dst = &mut gxp[iy * g.w..(iy + 1) * g.w];
                let sslice = &crow[oy * g.ow..(oy + 1) * g.ow][cols.clone()];
                let base = (cols.start as isize * sw as isize + *d) as usize;
                if sw == 1 {
                    let dslice = &mut dst[base..base + cols.len()];
                    #[cfg(target_arch = "x86_64")]
                    if avx2 && dslice.len() >= 8 {
                        // SAFETY: AVX2 detected above.
                        unsafe { add_row_avx2(dslice, sslice) };
                        continue;
                    }
                    dslice.iter_mut().zip(sslice).for_each(|(dv, &sv)| *dv += sv);
                } else if sw == 2 {
                    #[cfg(target_arch = "x86_64")]
                    if avx2 && sslice.len() >= 8 {
                        // SAFETY: AVX2 detected above.
                        unsafe { add_stride2_avx2(&mut dst[base..], sslice) };
                        continue;
                    }
                    sslice.iter().enumerate().for_each(|(k, &v)| dst[base + k * 2] += v);
                } else {
                    sslice.iter().enumerate().for_each(|(k, &v)| dst[base + k * sw] += v);
                }
            }
        }
    };
    if parallel {
        par_chunks(gx, hw, &|i, c| plane((i, c)));
    } else {
        gx.chunks_mut(hw).enumerate().for_each(plane);
    }
}
