//! FOLO v2-Iso int8 executor operations: direct `u8` `SPD(2×2)` stem packing, fused `WsQARepConv3x3`
//! dispatch, zero-copy C4 `space_to_depth_2x2` (`P2 → P3`), and `features_v2` / `features_v2_rgb0_u8`.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use folo_core::Tensor;
use folo_core::cpu::q8::{self, C4, Grid, QOut};
use folo_nn::{Error, Forward, Result};
use rayon::prelude::*;

use super::{GridOwner, Int8, Int8Plan, QAct, QActRepr, QActU8, run_walk_with};
#[cfg(target_arch = "x86_64")]
use crate::model::attn_simd;
use crate::model::attn_simd::with_stack_or_heap;
use crate::model::quant::cache::BoundaryGrids;
use crate::model::quant::walk::{self, Exec};
use crate::model::quant::{ConvView, int8_able_view, spd_stem_int8_able};
use crate::model::v2::mhc::{scale_f32_plane, sum_f32_slice};
use crate::model::v2::{BirkhoffNeckMix, FoloV2Model, FullPadGate, StemV2, WsQARepConv3x3};

type Spd3Row<'a> = (usize, ((&'a mut [u32], &'a mut [u32]), &'a mut [u32]));
type Spd4Group<'a> = (usize, (((&'a mut [u32], &'a mut [u32]), &'a mut [u32]), &'a mut [u32]));

/// Dispatch per-image / per-row 3-group `SPD(2×2)` packing in parallel when large enough.
fn par_spd12_rows(
    n: usize,
    oh: usize,
    ow: usize,
    out: &mut [u32],
    run_row: impl Fn(usize, Spd3Row<'_>) + Sync,
) {
    let ohw = oh * ow;
    let total = n * 3 * ohw;
    let run_img = |(img, dst): (usize, &mut [u32])| {
        let (g0, rest) = dst.split_at_mut(ohw);
        let (g1, g2) = rest.split_at_mut(ohw);
        if ohw >= 16_384 {
            g0.par_chunks_exact_mut(ow)
                .zip(g1.par_chunks_exact_mut(ow))
                .zip(g2.par_chunks_exact_mut(ow))
                .enumerate()
                .for_each(|row| run_row(img, row));
        } else {
            g0.chunks_exact_mut(ow)
                .zip(g1.chunks_exact_mut(ow))
                .zip(g2.chunks_exact_mut(ow))
                .enumerate()
                .for_each(|row| run_row(img, row));
        }
    };
    if n > 1 && total >= 32_768 {
        out[..total].par_chunks_exact_mut(3 * ohw).enumerate().for_each(run_img);
    } else {
        out[..total].chunks_exact_mut(3 * ohw).enumerate().for_each(run_img);
    }
}

/// Convert a single `f32` pixel in `[0, 1]` to `u8`, bit-exact with `folo_core::cpu::q8::pack_f32_to_rgb0_u8`.
#[allow(clippy::manual_clamp)]
#[inline(always)]
fn f32_to_pixel_u8(x: f32) -> u8 {
    let v = (x * 255.0).max(0.0).min(255.0);
    v.round_ties_even() as i32 as u8
}

/// Pack planar `[n, 3, h, w]` `f32` pixels in `[0, 1]` directly into `[n, 3, h/2, w/2]` C4 words for
/// `SPD(2×2)` (`12` channels = 3 C4 groups), avoiding an intermediate `[n, h, w]` `rgb0` buffer.
fn pack_f32_to_spd12_c4(x: &[f32], n: usize, h: usize, w: usize, out: &mut [u32]) {
    let (oh, ow, hw) = (h / 2, w / 2, h * w);
    par_spd12_rows(n, oh, ow, out, |img, (oy, ((o0, o1), o2))| {
        let base = img * 3 * hw;
        let (e, o) = ((2 * oy) * w, (2 * oy + 1) * w);
        let (re, ro) = (&x[base + e..base + e + w], &x[base + o..base + o + w]);
        let (ge, go) = (&x[base + hw + e..base + hw + e + w], &x[base + hw + o..base + hw + o + w]);
        let (be, bo) =
            (&x[base + 2 * hw + e..base + 2 * hw + e + w], &x[base + 2 * hw + o..base + 2 * hw + o + w]);
        for ox in 0..ow {
            let (x0, x1) = (2 * ox, 2 * ox + 1);
            o0[ox] = u32::from_le_bytes([
                f32_to_pixel_u8(re[x0]),
                f32_to_pixel_u8(ge[x0]),
                f32_to_pixel_u8(be[x0]),
                f32_to_pixel_u8(re[x1]),
            ]);
            o1[ox] = u32::from_le_bytes([
                f32_to_pixel_u8(ge[x1]),
                f32_to_pixel_u8(be[x1]),
                f32_to_pixel_u8(ro[x0]),
                f32_to_pixel_u8(go[x0]),
            ]);
            o2[ox] = u32::from_le_bytes([
                f32_to_pixel_u8(bo[x0]),
                f32_to_pixel_u8(ro[x1]),
                f32_to_pixel_u8(go[x1]),
                f32_to_pixel_u8(bo[x1]),
            ]);
        }
    });
}

/// Deinterleave 16 adjacent `u32` words `[a0,b0,a1,b1,...,a7,b7]` into `([a0..a7], [b0..b7])` in 4 AVX2 ops.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn deinterleave_u32x16_avx2(lo: __m256i, hi: __m256i) -> (__m256i, __m256i) {
    let lo_f = _mm256_castsi256_ps(lo);
    let hi_f = _mm256_castsi256_ps(hi);
    let even_shuf = _mm256_castps_si256(_mm256_shuffle_ps::<0x88>(lo_f, hi_f));
    let odd_shuf = _mm256_castps_si256(_mm256_shuffle_ps::<0xDD>(lo_f, hi_f));
    (_mm256_permute4x64_epi64::<0xD8>(even_shuf), _mm256_permute4x64_epi64::<0xD8>(odd_shuf))
}

#[inline(always)]
fn pack_rgb0_to_spd12_tail(
    r_even: &[u32],
    r_odd: &[u32],
    o0: &mut [u32],
    o1: &mut [u32],
    o2: &mut [u32],
    start: usize,
    ow: usize,
) {
    for ox in start..ow {
        let (p_tl, p_tr, p_bl, p_br) = (r_even[2 * ox], r_even[2 * ox + 1], r_odd[2 * ox], r_odd[2 * ox + 1]);
        o0[ox] = (p_tl & 0x00FF_FFFF) | (p_tr << 24);
        o1[ox] = ((p_tr >> 8) & 0x0000_FFFF) | (p_bl << 16);
        o2[ox] = ((p_bl >> 16) & 0x0000_00FF) | (p_br << 8);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn space_to_depth2_tail(
    r_even: &[u32],
    r_odd: &[u32],
    t0: &mut [u32],
    t1: &mut [u32],
    t2: &mut [u32],
    t3: &mut [u32],
    start: usize,
    ow: usize,
) {
    for ox in start..ow {
        (t0[ox], t1[ox], t2[ox], t3[ox]) =
            (r_even[2 * ox], r_even[2 * ox + 1], r_odd[2 * ox], r_odd[2 * ox + 1]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_rgb0_to_spd12_row_avx2(
    r_even: &[u32],
    r_odd: &[u32],
    o0: &mut [u32],
    o1: &mut [u32],
    o2: &mut [u32],
    ow: usize,
) {
    let m24 = _mm256_set1_epi32(0x00FF_FFFFu32 as i32);
    let m16 = _mm256_set1_epi32(0x0000_FFFFu32 as i32);
    let m08 = _mm256_set1_epi32(0x0000_00FFu32 as i32);
    let mut ox = 0usize;
    // SAFETY: `2 * (ox + 8) <= 2 * ow <= r_even.len(), r_odd.len()` and `ox + 8 <= ow <= o{0,1,2}.len()`.
    unsafe {
        while ox + 8 <= ow {
            let e_ptr = r_even.as_ptr().add(2 * ox) as *const __m256i;
            let o_ptr = r_odd.as_ptr().add(2 * ox) as *const __m256i;
            let (p_tl, p_tr) =
                deinterleave_u32x16_avx2(_mm256_loadu_si256(e_ptr), _mm256_loadu_si256(e_ptr.add(1)));
            let (p_bl, p_br) =
                deinterleave_u32x16_avx2(_mm256_loadu_si256(o_ptr), _mm256_loadu_si256(o_ptr.add(1)));
            let v0 = _mm256_or_si256(_mm256_and_si256(p_tl, m24), _mm256_slli_epi32::<24>(p_tr));
            let v1 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi32::<8>(p_tr), m16),
                _mm256_slli_epi32::<16>(p_bl),
            );
            let v2 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi32::<16>(p_bl), m08),
                _mm256_slli_epi32::<8>(p_br),
            );
            _mm256_storeu_si256(o0.as_mut_ptr().add(ox) as *mut __m256i, v0);
            _mm256_storeu_si256(o1.as_mut_ptr().add(ox) as *mut __m256i, v1);
            _mm256_storeu_si256(o2.as_mut_ptr().add(ox) as *mut __m256i, v2);
            ox += 8;
        }
    }
    pack_rgb0_to_spd12_tail(r_even, r_odd, o0, o1, o2, ox, ow);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn space_to_depth2_row_avx2(
    r_even: &[u32],
    r_odd: &[u32],
    t0: &mut [u32],
    t1: &mut [u32],
    t2: &mut [u32],
    t3: &mut [u32],
    ow: usize,
) {
    let mut ox = 0usize;
    // SAFETY: `2 * (ox + 8) <= 2 * ow <= r_even.len(), r_odd.len()` and `ox + 8 <= ow <= t{0,1,2,3}.len()`.
    unsafe {
        while ox + 8 <= ow {
            let e_ptr = r_even.as_ptr().add(2 * ox) as *const __m256i;
            let o_ptr = r_odd.as_ptr().add(2 * ox) as *const __m256i;
            let (e_tl, e_tr) =
                deinterleave_u32x16_avx2(_mm256_loadu_si256(e_ptr), _mm256_loadu_si256(e_ptr.add(1)));
            let (o_bl, o_br) =
                deinterleave_u32x16_avx2(_mm256_loadu_si256(o_ptr), _mm256_loadu_si256(o_ptr.add(1)));
            _mm256_storeu_si256(t0.as_mut_ptr().add(ox) as *mut __m256i, e_tl);
            _mm256_storeu_si256(t1.as_mut_ptr().add(ox) as *mut __m256i, e_tr);
            _mm256_storeu_si256(t2.as_mut_ptr().add(ox) as *mut __m256i, o_bl);
            _mm256_storeu_si256(t3.as_mut_ptr().add(ox) as *mut __m256i, o_br);
            ox += 8;
        }
    }
    space_to_depth2_tail(r_even, r_odd, t0, t1, t2, t3, ox, ow);
}

/// Pack `[n, h, w]` `u32` `[R, G, B, 0]` pixels directly into `[n, 3, h/2, w/2]` C4 words representing
/// `space_to_depth_2x2` of the 3-channel RGB image (`12` channels = 3 C4 groups:
/// `[R_tl, G_tl, B_tl, R_tr]`, `[G_tr, B_tr, R_bl, G_bl]`, `[B_bl, R_br, G_br, B_br]`).
fn pack_rgb0_to_spd12_c4(rgb0: &[u32], n: usize, h: usize, w: usize, out: &mut [u32]) {
    let (oh, ow, hw) = (h / 2, w / 2, h * w);
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = attn_simd::has_avx2_fma();
    par_spd12_rows(n, oh, ow, out, |img, (oy, ((o0, o1), o2))| {
        let src = &rgb0[img * hw..(img + 1) * hw];
        let (r_even, r_odd) =
            (&src[(2 * oy) * w..(2 * oy + 1) * w], &src[(2 * oy + 1) * w..(2 * oy + 2) * w]);
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: AVX2 detected above; row slices cover `2 * ow` and `ow` elements.
            unsafe { pack_rgb0_to_spd12_row_avx2(r_even, r_odd, o0, o1, o2, ow) };
            return;
        }
        pack_rgb0_to_spd12_tail(r_even, r_odd, o0, o1, o2, 0, ow);
    });
}

/// Lossless `2×2` space-to-depth on C4 `u8` codes: maps `[n, c, h, w]` into 4 contiguous channel slices
/// `[tl, tr, bl, br]` (`[n, c, h/2, w/2]` each) packed in one `ScratchPool` buffer `[n, 4*c, h/2, w/2]`.
fn space_to_depth2_c4(u: &QActU8<'_>, src_data: &[u32], out: &mut [u32]) {
    let [n, c, h, w] = u.m.dims;
    let (oh, ow, hw) = (h / 2, w / 2, h * w);
    let (ohw, groups) = (oh * ow, c / 4);
    let part_words = groups * ohw;
    let (u_offset, u_img_stride) = (u.offset, u.img_stride);
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = attn_simd::has_avx2_fma();

    for img in 0..n {
        let dst_img = &mut out[img * 4 * part_words..(img + 1) * 4 * part_words];
        let (d0, rest) = dst_img.split_at_mut(part_words);
        let (d1, rest) = rest.split_at_mut(part_words);
        let (d2, d3) = rest.split_at_mut(part_words);
        let run_group = |(g, (((o0, o1), o2), o3)): Spd4Group<'_>| {
            let src = &src_data[u_offset + img * u_img_stride + g * hw..][..hw];
            for oy in 0..oh {
                let (r_even, r_odd) =
                    (&src[(2 * oy) * w..(2 * oy + 1) * w], &src[(2 * oy + 1) * w..(2 * oy + 2) * w]);
                let (t0, t1, t2, t3) = (
                    &mut o0[oy * ow..(oy + 1) * ow],
                    &mut o1[oy * ow..(oy + 1) * ow],
                    &mut o2[oy * ow..(oy + 1) * ow],
                    &mut o3[oy * ow..(oy + 1) * ow],
                );
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    // SAFETY: AVX2 detected above; row slices cover `2 * ow` and `ow` elements.
                    unsafe { space_to_depth2_row_avx2(r_even, r_odd, t0, t1, t2, t3, ow) };
                    continue;
                }
                space_to_depth2_tail(r_even, r_odd, t0, t1, t2, t3, 0, ow);
            }
        };
        if part_words >= 16_384 {
            d0.par_chunks_exact_mut(ohw)
                .zip(d1.par_chunks_exact_mut(ohw))
                .zip(d2.par_chunks_exact_mut(ohw))
                .zip(d3.par_chunks_exact_mut(ohw))
                .enumerate()
                .for_each(run_group);
        } else {
            d0.chunks_exact_mut(ohw)
                .zip(d1.chunks_exact_mut(ohw))
                .zip(d2.chunks_exact_mut(ohw))
                .zip(d3.chunks_exact_mut(ohw))
                .enumerate()
                .for_each(run_group);
        }
    }
}

fn check_even_hw(h: usize, w: usize) -> Result<()> {
    if h == 0 || w == 0 || !h.is_multiple_of(2) || !w.is_multiple_of(2) {
        return Err(Error::Invalid(format!(
            "int8 space_to_depth2: spatial dims ({h}, {w}) must be positive and even"
        )));
    }
    Ok(())
}

impl<'a> Int8<'a> {
    pub(super) fn stem_v2_impl(&mut self, name: &str, stem: &StemV2, x: &Tensor) -> Result<QAct<'a>> {
        if !stem.spd {
            return self.stem(name, &stem.conv, x);
        }
        let conv = &stem.conv;
        let o = conv.conv.config().out_channels;
        let (bg, is_f32) = self.boundary_for(name, o)?;
        let (n, c, h, w) = self.input_dims(x)?;
        if self.plan.cal.u8_stem
            && !is_f32
            && let Some((oh, ow)) = spd_stem_int8_able(conv, [n, c, h, w])
        {
            let mut spd_buf = self.pool.borrow_mut().take_buf(n, 12, (h / 2) * (w / 2));
            if let Some((rgb0, _)) = self.rgb0_input {
                pack_rgb0_to_spd12_c4(rgb0, n, h, w, &mut spd_buf);
            } else if let Err(e) = x.with_f32_slice(|v| pack_f32_to_spd12_c4(v, n, h, w, &mut spd_buf)) {
                self.pool.borrow_mut().return_buf(spd_buf);
                return Err(e.into());
            }
            let spd_act = QActU8::new(
                &self.pool,
                spd_buf,
                [n, 12, h / 2, w / 2],
                GridOwner::Borrowed(BoundaryGrids::pixel_12()),
            );
            let res = self.run_pooled_u8(n, o, oh * ow, bg, |data, grids| {
                self.run_view(
                    name,
                    ConvView::from_cba(conv),
                    &[&spd_act],
                    None,
                    QOut::U8PerChannel { data, grids },
                )
            });
            drop(spd_act);
            return res;
        }
        self.f32_stem_fallback(x, bg, |inp| stem.forward(inp))
    }

    pub(super) fn rep_conv_impl(
        &mut self,
        name: &str,
        rep: &WsQARepConv3x3,
        x: &QAct<'a>,
        out_f32: bool,
    ) -> Result<QAct<'a>> {
        let xd = x.dims();
        let o = rep.out_channels;
        let (bg, is_f32) = self.boundary_for(name, o)?;
        let able = (!is_f32 && xd[1].is_multiple_of(4))
            .then(|| ConvView::from_rep(rep).and_then(|v| int8_able_view(v, xd, None).map(|hw| (v, hw))))
            .flatten();
        let Some((view, (oh, ow))) = able else {
            return QAct::from_f32_lazy(rep.forward(&x.to_f32()?)?, bg);
        };
        self.run_qconv_act(name, view, &[x], None, xd[0], o, oh, ow, bg, out_f32)
    }

    fn space_to_depth2_u8(&mut self, u: &QActU8<'a>) -> Result<[QAct<'a>; 4]> {
        let [n, c, h, w] = u.m.dims;
        check_even_hw(h, w)?;
        let (oh, ow) = (h / 2, w / 2);
        let ohw = oh * ow;
        let part_words = (c / 4) * ohw;
        let img_stride = 4 * part_words;
        let mut out = self.pool.borrow_mut().take_buf(n, 4 * c, ohw);
        {
            let pool = self.pool.borrow();
            space_to_depth2_c4(u, pool.slice(u.buf.slot()), &mut out);
        }
        let handle = super::SlotHandle::new(&self.pool, out);
        let dims = [n, c, oh, ow];
        Ok(std::array::from_fn(|p| u.with_handle(handle.clone(), p * part_words, img_stride, dims)))
    }

    pub(super) fn space_to_depth2_parts_impl(
        &mut self,
        x: &QAct<'a>,
        consumer_is_f32: bool,
    ) -> Result<[QAct<'a>; 4]> {
        match &x.repr {
            QActRepr::U8(u) => self.space_to_depth2_u8(&u.clone()),
            QActRepr::F32(f) => {
                if !consumer_is_f32 && f.m.dims[1].is_multiple_of(4) {
                    let u = x.as_u8(&self.pool)?.clone();
                    return self.space_to_depth2_u8(&u);
                }
                let [n, c, h, w] = f.m.dims;
                check_even_hw(h, w)?;
                let dims = [n, c, h / 2, w / 2];
                let spd = crate::model::v2::space_to_depth_2x2(&f.tensor)?;
                let mk = |phase: usize| -> Result<QAct<'a>> {
                    Ok(f.with_tensor(spd.narrow(1, phase * c, c)?, dims))
                };
                Ok([mk(0)?, mk(1)?, mk(2)?, mk(3)?])
            }
        }
    }

    /// Compute spatial means `[n * c]` directly from a `QAct` (`u8` C4 or `f32`), multiplied by optional
    /// per-channel `pad_gates` (`[n * c]`), without allocating any full-resolution intermediate `f32` tensor.
    fn qact_spatial_means(&self, x: &QAct<'a>, pad_gates: Option<&[f32]>) -> Result<Vec<f32>> {
        let [n, c, h, w] = x.dims();
        let hw = h * w;
        let inv_hw = 1.0 / hw as f32;
        let mut means = vec![0.0f32; n * c];
        match &x.repr {
            QActRepr::U8(u) => {
                let pool = self.pool.borrow();
                let view = u.view(&pool);
                let grids = u.m.grids();
                let groups = c / 4;
                for img in 0..n {
                    for g in 0..groups {
                        let base = view.offset + img * view.img_stride + g * hw;
                        let words = &view.data[base..base + hw];
                        let mut sums = [0u64; 4];
                        for &word in words {
                            let [b0, b1, b2, b3] = word.to_le_bytes();
                            sums[0] += u64::from(b0);
                            sums[1] += u64::from(b1);
                            sums[2] += u64::from(b2);
                            sums[3] += u64::from(b3);
                        }
                        for (lane, &sum_l) in sums.iter().enumerate() {
                            let ch = 4 * g + lane;
                            let gr = grids[ch];
                            let mean_q = (sum_l as f64 / hw as f64) as f32;
                            means[img * c + ch] = (mean_q - f32::from(gr.zero)) * gr.scale;
                        }
                    }
                }
            }
            QActRepr::F32(f) => {
                f.tensor.with_f32_slice(|fs| {
                    for (idx, dst) in means.iter_mut().enumerate() {
                        *dst = sum_f32_slice(&fs[idx * hw..(idx + 1) * hw]) * inv_hw;
                    }
                })?;
            }
        }
        if let Some(gp) = pad_gates {
            for (mv, &gv) in means.iter_mut().zip(gp) {
                *mv *= gv;
            }
        }
        Ok(means)
    }

    /// Dequantise `x` (`QAct`) while folding per-`(img, ch)` `scales` (`[n * c]`) directly into the C4
    /// dequantisation grids (or single-pass AVX2 scale if `x` is already `F32`).
    fn dequantize_with_scales(&self, x: &QAct<'a>, scales: &[f32]) -> Result<Option<Tensor>> {
        match &x.repr {
            QActRepr::U8(u) => {
                let [n, c, h, w] = u.m.dims;
                let base_grids = u.m.grids();
                let can_fold = base_grids.iter().all(|g| g.scale.is_finite() && g.scale.abs() <= 1e35)
                    && scales.iter().all(|g| g.is_finite());
                if !can_fold {
                    return Ok(None);
                }
                let hw = h * w;
                let mut out = folo_core::cpu::take_buffer(n * c * hw);
                let pool = self.pool.borrow();
                let view = u.view(&pool);
                with_stack_or_heap::<Grid, 512, _>(c, Grid { scale: 0.0, zero: 0 }, |scaled| {
                    for img in 0..n {
                        let g_row = &scales[img * c..(img + 1) * c];
                        for ch in 0..c {
                            scaled[ch] =
                                Grid { scale: base_grids[ch].scale * g_row[ch], zero: base_grids[ch].zero };
                        }
                        let img_view = C4 {
                            data: view.data,
                            offset: view.offset + img * view.img_stride,
                            img_stride: view.img_stride,
                            c,
                            zero: view.zero,
                        };
                        q8::dequantize_per_channel(
                            img_view,
                            1,
                            hw,
                            scaled,
                            &mut out[img * c * hw..(img + 1) * c * hw],
                        );
                    }
                });
                drop(pool);
                Ok(Some(Tensor::from_vec(out, [n, c, h, w])?))
            }
            QActRepr::F32(f) => {
                let [n, c, h, w] = f.m.dims;
                let hw = h * w;
                let mut out = folo_core::cpu::take_buffer(n * c * hw);
                f.tensor.with_f32_slice(|fs| {
                    for (idx, dst) in out.chunks_exact_mut(hw).enumerate() {
                        scale_f32_plane(&fs[idx * hw..(idx + 1) * hw], scales[idx], dst);
                    }
                })?;
                Ok(Some(Tensor::from_vec(out, [n, c, h, w])?))
            }
        }
    }

    /// Fused `dequantize` + relocated `FullPadGate`: folds each channel's `1 + tanh(proj(g_scene))` multiplier
    /// directly into the per-channel dequantisation scale (`scale * gate_val`), writing the modulated `f32` head
    /// input in a single pass with zero intermediate un-modulated `f32` tensor allocation.
    pub(super) fn dequantize_fullpad_gate_impl(
        &mut self,
        x: &QAct<'a>,
        gate: &FullPadGate,
        g_scene: &Tensor,
    ) -> Result<Tensor> {
        if let QActRepr::U8(u) = &x.repr {
            let [n, c, _, _] = u.m.dims;
            let fused = with_stack_or_heap::<f32, 512, Result<Option<Tensor>>>(n * c, 0.0, |gates| {
                if !gate.gate_values_cpu(g_scene, n, c, gates)? {
                    return Ok(None);
                }
                self.dequantize_with_scales(x, gates)
            })?;
            if let Some(t) = fused {
                return Ok(t);
            }
        }
        let raw = x.to_f32()?;
        gate.forward(&raw, g_scene)
    }

    /// Fused `dequantize + FullPadGate × BirkhoffNeckMix` for `FoloV2Model` int8 inference: computes spatial
    /// means straight from C4 `u8`, solves `g_mhc`, and folds `g_pad * g_mhc` into per-channel dequantisation
    /// scales in one pass (zero extra full-resolution pass).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn finalize_v2_head_inputs_impl(
        &mut self,
        out3_raw: &QAct<'a>,
        out4_raw: &QAct<'a>,
        out5: Tensor,
        pad_p3: Option<&FullPadGate>,
        pad_p4: Option<&FullPadGate>,
        mhc_mix: &BirkhoffNeckMix,
        g_scene: &Tensor,
    ) -> Result<[Tensor; 3]> {
        let [n, c3, h3, w3] = out3_raw.dims();
        let [n4, c4, h4, w4] = out4_raw.dims();
        let (n5, c5, h5, w5) = out5.dims4()?;
        if n > 0
            && n == n4
            && n == n5
            && h3 * w3 > 0
            && h4 * w4 > 0
            && h5 * w5 > 0
            && [c3, c4, c5] == mhc_mix.channels
            && out5.device().is_cpu()
            && out5.dtype() == folo_core::DType::F32
        {
            let mut pad3_vals = None;
            let mut pad4_vals = None;
            let mut pad_ok = true;
            if let Some(p3) = pad_p3 {
                let mut v = vec![0.0f32; n * c3];
                if p3.gate_values_cpu(g_scene, n, c3, &mut v)? {
                    pad3_vals = Some(v);
                } else {
                    pad_ok = false;
                }
            }
            if pad_ok && let Some(p4) = pad_p4 {
                let mut v = vec![0.0f32; n * c4];
                if p4.gate_values_cpu(g_scene, n, c4, &mut v)? {
                    pad4_vals = Some(v);
                } else {
                    pad_ok = false;
                }
            }
            if pad_ok {
                let m3 = self.qact_spatial_means(out3_raw, pad3_vals.as_deref())?;
                let m4 = self.qact_spatial_means(out4_raw, pad4_vals.as_deref())?;
                let hw5 = h5 * w5;
                let inv_hw5 = 1.0 / hw5 as f32;
                let mut m5 = vec![0.0f32; n * c5];
                out5.with_f32_slice(|fs| {
                    for (idx, dst) in m5.iter_mut().enumerate() {
                        *dst = sum_f32_slice(&fs[idx * hw5..(idx + 1) * hw5]) * inv_hw5;
                    }
                })?;
                if let Some(mut g_mhc) = mhc_mix.compute_mhc_gates_from_means_cpu([&m3, &m4, &m5], n)? {
                    if let Some(gp3) = &pad3_vals {
                        for (a, &b) in g_mhc[0].iter_mut().zip(gp3) {
                            *a *= b;
                        }
                    }
                    if let Some(gp4) = &pad4_vals {
                        for (a, &b) in g_mhc[1].iter_mut().zip(gp4) {
                            *a *= b;
                        }
                    }
                    if let (Some(p3_t), Some(p4_t)) = (
                        self.dequantize_with_scales(out3_raw, &g_mhc[0])?,
                        self.dequantize_with_scales(out4_raw, &g_mhc[1])?,
                    ) {
                        let mut p5_buf = folo_core::cpu::take_buffer(n * c5 * hw5);
                        out5.with_f32_slice(|fs| {
                            for (idx, dst) in p5_buf.chunks_exact_mut(hw5).enumerate() {
                                scale_f32_plane(&fs[idx * hw5..(idx + 1) * hw5], g_mhc[2][idx], dst);
                            }
                        })?;
                        return Ok([p3_t, p4_t, Tensor::from_vec(p5_buf, [n, c5, h5, w5])?]);
                    }
                }
            }
        }
        let p3 = match pad_p3 {
            Some(gate) => self.dequantize_fullpad_gate_impl(out3_raw, gate, g_scene)?,
            None => out3_raw.to_f32()?,
        };
        let p4 = match pad_p4 {
            Some(gate) => self.dequantize_fullpad_gate_impl(out4_raw, gate, g_scene)?,
            None => out4_raw.to_f32()?,
        };
        mhc_mix.forward([p3, p4, out5])
    }
}

/// Backbone and SPD-PAN neck of a [`FoloV2Model`] on `x` with the int8 plan: the head's three inputs (`f32`).
/// Call it on the CPU, inside folo-core's pool, under `no_grad`, on a fused eval-mode `f32` model.
pub fn features_v2(model: &FoloV2Model, plan: &Int8Plan, x: &Tensor) -> Result<[Tensor; 3]> {
    run_walk_with(plan, None, |exec| walk::features_v2(model, exec, x))
}

/// [`features_v2`] reading a pre-packed `[n, h, w]` `u32` `[R, G, B, 0]` canvas (from `Letterbox::apply_rgb0_u8`)
/// straight into the direct `u8` stem (`SPD(2×2) + 1×1` or `3×3 s=2`) with zero `f32` image materialisation.
pub fn features_v2_rgb0_u8(
    model: &FoloV2Model,
    plan: &Int8Plan,
    rgb0: &[u32],
    n: usize,
    h: usize,
    w: usize,
) -> Result<[Tensor; 3]> {
    let dummy = Tensor::zeros([0]);
    run_walk_with(plan, Some((rgb0, [n, h, w])), |exec| walk::features_v2(model, exec, &dummy))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::quant::pool::ScratchPool;
    use std::cell::RefCell;
    use std::rc::Rc;

    /// AVX2 `pack_rgb0_to_spd12_c4` and `space_to_depth2_c4` match scalar bit-for-bit across small, odd,
    /// SIMD-aligned, and SIMD+tail widths.
    #[test]
    fn spd12_and_space_to_depth2_c4_match_scalar_bit_for_bit() {
        for &(n, h, w) in &[(1, 2, 2), (1, 4, 6), (1, 4, 14), (1, 6, 16), (2, 4, 18), (1, 10, 34), (2, 8, 64)]
        {
            let rgb0: Vec<u32> = (0..n * h * w)
                .map(|i: usize| {
                    let r = (i.wrapping_mul(37) % 251) as u32;
                    let g = (i.wrapping_mul(73) % 251) as u32;
                    let b = (i.wrapping_mul(113) % 251) as u32;
                    r | (g << 8) | (b << 16)
                })
                .collect();
            let (oh, ow) = (h / 2, w / 2);
            let ohw = oh * ow;
            let mut got = vec![0u32; n * 3 * ohw];
            pack_rgb0_to_spd12_c4(&rgb0, n, h, w, &mut got);

            let mut want = vec![0u32; n * 3 * ohw];
            for img in 0..n {
                let src = &rgb0[img * h * w..(img + 1) * h * w];
                let dst = &mut want[img * 3 * ohw..(img + 1) * 3 * ohw];
                let (g0, rest) = dst.split_at_mut(ohw);
                let (g1, g2) = rest.split_at_mut(ohw);
                for oy in 0..oh {
                    for ox in 0..ow {
                        let p_tl = src[(2 * oy) * w + 2 * ox];
                        let p_tr = src[(2 * oy) * w + 2 * ox + 1];
                        let p_bl = src[(2 * oy + 1) * w + 2 * ox];
                        let p_br = src[(2 * oy + 1) * w + 2 * ox + 1];
                        let idx = oy * ow + ox;
                        g0[idx] = (p_tl & 0x00FF_FFFF) | (p_tr << 24);
                        g1[idx] = ((p_tr >> 8) & 0x0000_FFFF) | (p_bl << 16);
                        g2[idx] = ((p_bl >> 16) & 0x0000_00FF) | (p_br << 8);
                    }
                }
            }
            assert_eq!(got, want, "pack_rgb0_to_spd12_c4 mismatch for ({n}, {h}, {w})");

            // Also test `space_to_depth2_c4` for c = 12 (3 C4 groups).
            let c = 12usize;
            let groups = c / 4;
            let hw = h * w;
            let src_c4: Vec<u32> =
                (0..n * groups * hw).map(|i| (i as u32).wrapping_mul(2654435761) ^ 0xA55A_3C17).collect();
            let pool = Rc::new(RefCell::new(ScratchPool::default()));
            let u = QActU8::new(
                &pool,
                src_c4.clone(),
                [n, c, h, w],
                GridOwner::Borrowed(BoundaryGrids::pixel_12()),
            );
            let mut got_s2d = vec![0u32; n * 4 * groups * ohw];
            {
                let p = pool.borrow();
                space_to_depth2_c4(&u, p.slice(u.buf.slot()), &mut got_s2d);
            }
            let mut want_s2d = vec![0u32; n * 4 * groups * ohw];
            let part_words = groups * ohw;
            for img in 0..n {
                let dst_img = &mut want_s2d[img * 4 * part_words..(img + 1) * 4 * part_words];
                for g in 0..groups {
                    let sp = &src_c4[img * groups * hw + g * hw..][..hw];
                    for oy in 0..oh {
                        for ox in 0..ow {
                            let idx = g * ohw + oy * ow + ox;
                            dst_img[idx] = sp[(2 * oy) * w + 2 * ox];
                            dst_img[part_words + idx] = sp[(2 * oy) * w + 2 * ox + 1];
                            dst_img[2 * part_words + idx] = sp[(2 * oy + 1) * w + 2 * ox];
                            dst_img[3 * part_words + idx] = sp[(2 * oy + 1) * w + 2 * ox + 1];
                        }
                    }
                }
            }
            assert_eq!(got_s2d, want_s2d, "space_to_depth2_c4 mismatch for ({n}, {c}, {h}, {w})");
        }
    }
}
