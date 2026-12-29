//! Direct `u8` RGB0-to-C4 AVX-VNNI stem (`QStem` + [`stem_u8`]): input pixels are already exact `u8` codes
//! (`scale = 1/255`, `zero = 0`), so a 3-channel stem runs directly on packed `[R, G, B, 0]` `u32` words in
//! L1-resident row strips (`9 × ow × 4` bytes ≈ 12 KiB for 640² s2), avoiding the `f32` stem write + scalar
//! requantize pass.

use super::conv::{
    GroupGrid, MAX_PAD, MAX_STRIDE, OutPtr, QConv, QOut, out_size, prepare_qout, quantize_weights,
};
#[cfg(target_arch = "x86_64")]
use super::deinterleave_u32x16_avx2;
use super::kernel::{Epi, MR, NR, Out, QKernel, Tile, kernel};

/// Scale of `u8` image pixels normalised to `[0, 1]`.
pub const PIXEL_SCALE: f32 = 1.0 / 255.0;

/// Packed weights of a 3-channel `u8` stem (`[o, 3, k, k]`, `o` a multiple of 4): channel 3 of every packed
/// `i32` word is 0 (matching the `0` pad byte of `[R, G, B, 0]` pixels), and `1 / 255` is folded into `scale`.
#[derive(Debug, Clone)]
pub struct QStem {
    pub(super) o: usize,
    pub(super) k: usize,
    pub(super) stride: usize,
    pub(super) pad: usize,
    pub(super) silu: bool,
    ks: usize,
    pub(super) a: Vec<i32>,
    pub(super) scale: Vec<f32>,
    pub(super) bias: Vec<f32>,
}

impl QStem {
    /// Whether [`QStem::new`] takes this 3-channel geometry.
    pub fn supports((o, c, k): (usize, usize, usize), stride: usize, pad: usize) -> bool {
        c == 3
            && o > 0
            && o.is_multiple_of(4)
            && (1..=15).contains(&k)
            && (1..=MAX_STRIDE).contains(&stride)
            && pad <= MAX_PAD
    }

    /// Quantise and pack `[o, 3, k, k]` weights `w` with `bias` for `u8` `[R, G, B, 0]` inputs (`scale = 1/255`, `zero = 0`).
    pub fn new(
        w: &[f32],
        bias: &[f32],
        (o, k): (usize, usize),
        stride: usize,
        pad: usize,
        silu: bool,
    ) -> Self {
        assert!(
            QStem::supports((o, 3, k), stride, pad),
            "QStem: unsupported geometry ({o}, 3, {k}) s{stride} p{pad}"
        );
        let taps = k * k;
        assert_eq!(w.len(), o * 3 * taps, "QStem: weight length");
        assert_eq!(bias.len(), o, "QStem: bias length");
        let folded: Vec<f32> = w.iter().map(|&v| v * PIXEL_SCALE).collect();
        let (q, scale) = quantize_weights(&folded, o);
        let mut a = vec![0i32; o * taps];
        for oc in 0..o {
            let row = &q[oc * 3 * taps..(oc + 1) * 3 * taps];
            for t in 0..taps {
                a[(oc / 4 * taps + t) * MR + oc % 4] =
                    i32::from_le_bytes([row[t] as u8, row[taps + t] as u8, row[2 * taps + t] as u8, 0]);
            }
        }
        QStem { o, k, stride, pad, silu, ks: taps, a, scale, bias: bias.to_vec() }
    }

    /// Output channels.
    pub fn out_channels(&self) -> usize {
        self.o
    }

    /// Output size of an `h × w` input.
    pub fn out_hw(&self, h: usize, w: usize) -> (usize, usize) {
        out_size(h, w, self.k, self.stride, self.pad)
            .unwrap_or_else(|| panic!("QStem: {h}×{w} input under a {0}×{0} kernel", self.k))
    }
}

#[inline(always)]
fn f32_to_pixel_u8(x: f32) -> u8 {
    // As in the vector path, send NaN to zero before rounding. From 2^23 the f32
    // spacing is one, so adding this bias rounds ties to even in the low byte.
    let scaled = super::silu::minps(super::silu::maxps(x * 255.0, 0.0), 255.0);
    (8_388_608.0 + scaled).to_bits() as u8
}

/// Pack `[n, 3, h, w]` `f32` inputs in `[0, 1]` into `[n, h, w]` `u32` words `[R, G, B, 0]`, bit-exact between
/// scalar and AVX2.
pub fn pack_f32_to_rgb0_u8(x: &[f32], n: usize, h: usize, w: usize, out: &mut [u32]) {
    let hw = h.checked_mul(w).expect("pack_f32_to_rgb0_u8: h * w overflow");
    let n_hw = n.checked_mul(hw).expect("pack_f32_to_rgb0_u8: n * h * w overflow");
    let x_need = n_hw.checked_mul(3).expect("pack_f32_to_rgb0_u8: n * 3 * h * w overflow");
    assert!(x.len() >= x_need && out.len() >= n_hw, "pack_f32_to_rgb0_u8: buffer too short");
    if n_hw == 0 {
        return;
    }
    let slice3 = |base: usize, len: usize| {
        [&x[base..base + len], &x[base + hw..base + hw + len], &x[base + 2 * hw..base + 2 * hw + len]]
    };
    if n_hw < crate::cpu::PAR_MIN {
        for img in 0..n {
            let [r, g, b] = slice3(img * 3 * hw, hw);
            pack_rgb0_slice(r, g, b, &mut out[img * hw..(img + 1) * hw]);
        }
        return;
    }
    let block = (hw / (2 * rayon::current_num_threads()).max(1)).clamp(4096, 16_384);
    let blocks = hw.div_ceil(block);
    let optr = OutPtr(out.as_mut_ptr());
    let optr = &optr;
    crate::cpu::par_for(n * blocks, &|t| {
        let (img, b) = (t / blocks, t % blocks);
        let (p0, len) = (b * block, block.min(hw - b * block));
        // SAFETY: each `(img, b)` owns disjoint words `img * hw + p0..+len` inside `out`.
        let o = unsafe { std::slice::from_raw_parts_mut(optr.at(img * hw + p0), len) };
        let [r, g, bl] = slice3(img * 3 * hw + p0, len);
        pack_rgb0_slice(r, g, bl, o);
    });
}

fn pack_rgb0_slice(r: &[f32], g: &[f32], b: &[f32], out: &mut [u32]) {
    let len = out.len();
    assert!(r.len() >= len && g.len() >= len && b.len() >= len, "pack_rgb0_slice: input too short");
    #[cfg(target_arch = "x86_64")]
    if super::kernel::uses_avx2() {
        // SAFETY: AVX2 and FMA were detected; slice lengths asserted above.
        return unsafe { pack_rgb0_slice_avx2(r, g, b, out) };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if super::kernel::uses_wasm_simd() {
        return super::wasm_simd::pack_rgb0_slice_wasm(r, g, b, out);
    }
    pack_rgb0_tail(r, g, b, out, 0);
}

/// Pack the remaining scalar pixels after any SIMD prefix.
#[inline(always)]
pub(super) fn pack_rgb0_tail(r: &[f32], g: &[f32], b: &[f32], out: &mut [u32], start: usize) {
    for i in start..out.len() {
        out[i] = u32::from_le_bytes([f32_to_pixel_u8(r[i]), f32_to_pixel_u8(g[i]), f32_to_pixel_u8(b[i]), 0]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn pack_rgb0_8_avx2(
    r: *const f32,
    g: *const f32,
    b: *const f32,
    off: usize,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let (scale, zero, z_i) = (_mm256_set1_ps(255.0), _mm256_setzero_ps(), _mm256_setzero_si256());
    let transpose = _mm256_setr_epi8(
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7,
        11, 15,
    );
    // SAFETY: caller guarantees `off + 8` fits in `r`, `g`, `b`.
    unsafe {
        let cvt = |p: *const f32| {
            _mm256_cvtps_epi32(_mm256_min_ps(
                _mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(p.add(off)), scale), zero),
                scale,
            ))
        };
        let (vr, vg, vb) = (cvt(r), cvt(g), cvt(b));
        _mm256_shuffle_epi8(
            _mm256_packus_epi16(_mm256_packs_epi32(vr, vg), _mm256_packs_epi32(vb, z_i)),
            transpose,
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn pack_rgb0_slice_avx2(r: &[f32], g: &[f32], b: &[f32], out: &mut [u32]) {
    use std::arch::x86_64::*;
    let (len, rp, gp, bp, mut i) = (out.len(), r.as_ptr(), g.as_ptr(), b.as_ptr(), 0usize);
    // SAFETY: `i + 16 <= len` (and `i + 8 <= len`) and all four slices have length `>= len`.
    unsafe {
        while i + 16 <= len {
            let (a, b) = (pack_rgb0_8_avx2(rp, gp, bp, i), pack_rgb0_8_avx2(rp, gp, bp, i + 8));
            _mm256_storeu_si256(out.as_mut_ptr().add(i) as *mut __m256i, a);
            _mm256_storeu_si256(out.as_mut_ptr().add(i + 8) as *mut __m256i, b);
            i += 16;
        }
        while i + 8 <= len {
            let v = pack_rgb0_8_avx2(rp, gp, bp, i);
            _mm256_storeu_si256(out.as_mut_ptr().add(i) as *mut __m256i, v);
            i += 8;
        }
    }
    pack_rgb0_tail(r, g, b, out, i);
}

/// Split each image into disjoint row bands across the three output planes.
fn spd12_rows(
    n: usize,
    ohw: usize,
    ow: usize,
    out: &mut [u32],
    run: impl Fn(usize, usize, (&mut [u32], &mut [u32], &mut [u32])) + Sync,
) {
    let total = n * 3 * ohw;
    let threads = if total >= crate::cpu::PAR_MIN { rayon::current_num_threads() } else { 1 };
    let rows = ohw / ow;
    // Leave enough bands to balance a batch even when the worker count doesn't divide n.
    let band = if n == 1 { rows / (2 * threads) } else { rows.div_ceil(threads) }.max(4);
    crate::cpu::run_par_chunks(&mut out[..total], 3 * ohw, threads > 1, |img, output| {
        let (g0, rest) = output.split_at_mut(ohw);
        let (g1, g2) = rest.split_at_mut(ohw);
        let pack = |i: usize, [a, b, c]: [&mut [u32]; 3]| {
            let planes = a.chunks_exact_mut(ow).zip(b.chunks_exact_mut(ow)).zip(c.chunks_exact_mut(ow));
            for (dy, ((x, y), z)) in planes.enumerate() {
                run(img, i * band + dy, (x, y, z));
            }
        };
        if threads > 1 && rows > band {
            crate::cpu::par_chunks3([g0, g1, g2], band * ow, &pack);
        } else {
            pack(0, [g0, g1, g2]);
        }
    });
}

/// Pack `[n, h, w]` `u32` `[R, G, B, 0]` pixels directly into `[n, 3, h/2, w/2]` C4 words representing
/// `space_to_depth_2x2` of the 3-channel RGB image (`12` channels = 3 C4 groups:
/// `[R_tl, G_tl, B_tl, R_tr]`, `[G_tr, B_tr, R_bl, G_bl]`, `[B_bl, R_br, G_br, B_br]`).
/// Both spatial dimensions must be even. The input and output may be padded at the end.
pub fn pack_rgb0_to_spd12_c4(rgb0: &[u32], n: usize, h: usize, w: usize, out: &mut [u32]) {
    assert!(h.is_multiple_of(2) && w.is_multiple_of(2), "SPD12 requires even spatial dimensions");
    let hw = h.checked_mul(w).expect("SPD12 image size overflow");
    let pixels = n.checked_mul(hw).expect("SPD12 input size overflow");
    assert!(rgb0.len() >= pixels, "SPD12 input too short");
    if pixels == 0 {
        return;
    }
    let ow = w / 2;
    // Preserve the detector's byte-shuffle dispatch, independent of the Q8 convolution override.
    #[cfg(target_arch = "x86_64")]
    let avx2 = crate::cpu::has_avx2_fma();
    spd12_rows(n, hw / 4, ow, out, |img, y, (o0, o1, o2)| {
        let src = &rgb0[img * hw..(img + 1) * hw];
        let (even, odd) = src[y * 2 * w..(y + 1) * 2 * w].split_at(w);
        #[cfg(target_arch = "x86_64")]
        if avx2 {
            // SAFETY: AVX2 is available, both inputs have 2*ow words and all outputs have ow.
            return unsafe { pack_rgb0_to_spd12_row_avx2(even, odd, o0, o1, o2, ow) };
        }
        pack_rgb0_to_spd12_tail(even, odd, o0, o1, o2, 0, ow);
    });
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn store_spd12_quads_avx2<const MASK_TL: bool>(
    (p_tl, p_tr, p_bl, p_br): (
        std::arch::x86_64::__m256i,
        std::arch::x86_64::__m256i,
        std::arch::x86_64::__m256i,
        std::arch::x86_64::__m256i,
    ),
    (o0, o1, o2): (&mut [u32], &mut [u32], &mut [u32]),
    ox: usize,
) {
    use std::arch::x86_64::*;
    let (m24, m16, m08) = (
        _mm256_set1_epi32(0x00FF_FFFFu32 as i32),
        _mm256_set1_epi32(0x0000_FFFFu32 as i32),
        _mm256_set1_epi32(0x0000_00FFu32 as i32),
    );
    let tl = if MASK_TL { _mm256_and_si256(p_tl, m24) } else { p_tl };
    let v0 = _mm256_or_si256(tl, _mm256_slli_epi32::<24>(p_tr));
    let v1 =
        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32::<8>(p_tr), m16), _mm256_slli_epi32::<16>(p_bl));
    let v2 =
        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32::<16>(p_bl), m08), _mm256_slli_epi32::<8>(p_br));
    // SAFETY: caller guarantees `ox + 8 <= o{0,1,2}.len()`.
    unsafe {
        _mm256_storeu_si256(o0.as_mut_ptr().add(ox) as *mut __m256i, v0);
        _mm256_storeu_si256(o1.as_mut_ptr().add(ox) as *mut __m256i, v1);
        _mm256_storeu_si256(o2.as_mut_ptr().add(ox) as *mut __m256i, v2);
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
    use std::arch::x86_64::*;
    let mut ox = 0usize;
    // SAFETY: `2 * (ox + 8) <= 2 * ow <= r_even.len(), r_odd.len()` and `ox + 8 <= ow <= o{0,1,2}.len()`.
    unsafe {
        while ox + 8 <= ow {
            let (ep, op) =
                (r_even.as_ptr().add(2 * ox) as *const __m256i, r_odd.as_ptr().add(2 * ox) as *const __m256i);
            let (p_tl, p_tr) =
                deinterleave_u32x16_avx2(_mm256_loadu_si256(ep), _mm256_loadu_si256(ep.add(1)));
            let (p_bl, p_br) =
                deinterleave_u32x16_avx2(_mm256_loadu_si256(op), _mm256_loadu_si256(op.add(1)));
            store_spd12_quads_avx2::<true>((p_tl, p_tr, p_bl, p_br), (o0, o1, o2), ox);
            ox += 8;
        }
    }
    pack_rgb0_to_spd12_tail(r_even, r_odd, o0, o1, o2, ox, ow);
}

#[inline]
fn pack_rgb0_to_spd12_row(
    r_even: &[u32],
    r_odd: &[u32],
    o0: &mut [u32],
    o1: &mut [u32],
    o2: &mut [u32],
    ow: usize,
) {
    debug_assert!(r_even.len() >= 2 * ow && r_odd.len() >= 2 * ow);
    debug_assert!(o0.len() >= ow && o1.len() >= ow && o2.len() >= ow);
    #[cfg(target_arch = "x86_64")]
    if super::kernel::uses_avx2() {
        // SAFETY: AVX2 was detected; slice lengths checked above.
        return unsafe { pack_rgb0_to_spd12_row_avx2(r_even, r_odd, o0, o1, o2, ow) };
    }
    pack_rgb0_to_spd12_tail(r_even, r_odd, o0, o1, o2, 0, ow);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn pack_f32_to_spd12_row_avx2(
    (re, ge, be): (&[f32], &[f32], &[f32]),
    (ro, go, bo): (&[f32], &[f32], &[f32]),
    (o0, o1, o2): (&mut [u32], &mut [u32], &mut [u32]),
    ow: usize,
) {
    let mut ox = 0usize;
    // SAFETY: `2 * (ox + 8) <= 2 * ow <= input row lengths` and `ox + 8 <= ow <= output row lengths`.
    unsafe {
        while ox + 8 <= ow {
            let x0 = 2 * ox;
            let (p_tl, p_tr) = deinterleave_u32x16_avx2(
                pack_rgb0_8_avx2(re.as_ptr(), ge.as_ptr(), be.as_ptr(), x0),
                pack_rgb0_8_avx2(re.as_ptr(), ge.as_ptr(), be.as_ptr(), x0 + 8),
            );
            let (p_bl, p_br) = deinterleave_u32x16_avx2(
                pack_rgb0_8_avx2(ro.as_ptr(), go.as_ptr(), bo.as_ptr(), x0),
                pack_rgb0_8_avx2(ro.as_ptr(), go.as_ptr(), bo.as_ptr(), x0 + 8),
            );
            // Byte 3 of `p_tl`/`p_tr`/`p_bl`/`p_br` is guaranteed 0 by `pack_rgb0_8_avx2`.
            store_spd12_quads_avx2::<false>((p_tl, p_tr, p_bl, p_br), (o0, o1, o2), ox);
            ox += 8;
        }
    }
    pack_f32_to_spd12_tail((re, ge, be), (ro, go, bo), (o0, o1, o2), ox, ow);
}

#[inline(always)]
fn pack_f32_to_spd12_tail(
    (re, ge, be): (&[f32], &[f32], &[f32]),
    (ro, go, bo): (&[f32], &[f32], &[f32]),
    (o0, o1, o2): (&mut [u32], &mut [u32], &mut [u32]),
    start: usize,
    ow: usize,
) {
    let pack = |pixels: [f32; 4]| u32::from_le_bytes(pixels.map(f32_to_pixel_u8));
    for j in start..ow {
        let (x0, x1) = (2 * j, 2 * j + 1);
        o0[j] = pack([re[x0], ge[x0], be[x0], re[x1]]);
        o1[j] = pack([ge[x1], be[x1], ro[x0], go[x0]]);
        o2[j] = pack([bo[x0], ro[x1], go[x1], bo[x1]]);
    }
}

fn pack_f32_to_spd12_row(
    x: &[f32],
    img: usize,
    hw: usize,
    w: usize,
    oy: usize,
    (o0, o1, o2): (&mut [u32], &mut [u32], &mut [u32]),
    ow: usize,
) {
    let base = img * 3 * hw;
    let (e, o) = ((2 * oy) * w, (2 * oy + 1) * w);
    let (re, ro) = (&x[base + e..base + e + w], &x[base + o..base + o + w]);
    let (ge, go) = (&x[base + hw + e..base + hw + e + w], &x[base + hw + o..base + hw + o + w]);
    let (be, bo) =
        (&x[base + 2 * hw + e..base + 2 * hw + e + w], &x[base + 2 * hw + o..base + 2 * hw + o + w]);
    #[cfg(target_arch = "x86_64")]
    if super::kernel::uses_avx2() {
        // SAFETY: AVX2+FMA detected; row slices cover `w = 2 * ow` and `ow` elements.
        unsafe { pack_f32_to_spd12_row_avx2((re, ge, be), (ro, go, bo), (o0, o1, o2), ow) };
        return;
    }
    pack_f32_to_spd12_tail((re, ge, be), (ro, go, bo), (o0, o1, o2), 0, ow);
}

/// Pack planar `[n, 3, h, w]` `f32` pixels in `[0, 1]` (even `h, w`) directly into `[n, 3, h/2, w/2]` C4 words
/// for `SPD(2×2)` (`12` channels = 3 C4 groups: `[R_tl, G_tl, B_tl, R_tr]`, `[G_tr, B_tr, R_bl, G_bl]`,
/// `[B_bl, R_br, G_br, B_br]`), bit-exact between scalar and AVX2.
pub fn pack_f32_to_spd12_c4(x: &[f32], n: usize, h: usize, w: usize, out: &mut [u32]) {
    assert!(
        h.is_multiple_of(2) && w.is_multiple_of(2),
        "pack_f32_to_spd12_c4: spatial dims ({h}, {w}) must be even"
    );
    let hw = h.checked_mul(w).expect("pack_f32_to_spd12_c4: h * w overflow");
    let n_hw = n.checked_mul(hw).expect("pack_f32_to_spd12_c4: n * h * w overflow");
    let x_need = n_hw.checked_mul(3).expect("pack_f32_to_spd12_c4: input size overflow");
    let (oh, ow) = (h / 2, w / 2);
    let ohw = oh * ow;
    let out_need =
        n.checked_mul(3).and_then(|v| v.checked_mul(ohw)).expect("pack_f32_to_spd12_c4: out overflow");
    assert!(x.len() >= x_need && out.len() >= out_need, "pack_f32_to_spd12_c4: buffer too short");
    if out_need == 0 {
        return;
    }
    spd12_rows(n, ohw, ow, out, |img, oy, outs| {
        pack_f32_to_spd12_row(x, img, hw, w, oy, outs, ow);
    });
}

#[allow(clippy::too_many_arguments)]
type StemWeights<'a> = (&'a [i32], Option<&'a [i32]>, &'a [f32], &'a [f32], usize, bool);

fn stem_run_bands(
    x_len: usize,
    in_mul: usize,
    (n, h, w): (usize, usize, usize),
    (oh, ow, o): (usize, usize, usize),
    out: QOut<'_>,
    label: &str,
    body: impl Fn(
        usize,
        usize,
        usize,
        usize,
        &dyn Fn(
            bool,
            &[*const u32],
            usize,
            usize,
            StemWeights<'_>,
            (&mut Tile, &mut [u32; NR], &mut [[f32; NR]; MR]),
        ),
    ) + Sync,
) {
    let hw = h.checked_mul(w).unwrap_or_else(|| panic!("{label}: h * w overflow"));
    let n_hw = n.checked_mul(hw).unwrap_or_else(|| panic!("{label}: n * h * w overflow"));
    let x_need = n_hw.checked_mul(in_mul).unwrap_or_else(|| panic!("{label}: input size overflow"));
    assert!(x_len >= x_need, "{label}: input too short");
    let ohw = oh.checked_mul(ow).unwrap_or_else(|| panic!("{label}: oh * ow overflow"));
    let og = o / 4;
    let n_ohw = n.checked_mul(ohw).unwrap_or_else(|| panic!("{label}: n * oh * ow overflow"));
    let u8_need = n_ohw.checked_mul(og).unwrap_or_else(|| panic!("{label}: u8 output size overflow"));
    let f32_need = n_ohw.checked_mul(o).unwrap_or_else(|| panic!("{label}: f32 output size overflow"));
    let (qptr, fptr, is_u8, group_out_buf) = prepare_qout(out, o, u8_need, f32_need, label);
    let group_out = group_out_buf.as_slice();
    if n_ohw == 0 {
        return;
    }
    let (kern, strip_w) =
        (kernel(), ow.checked_next_multiple_of(NR).unwrap_or_else(|| panic!("{label}: strip_w overflow")));
    let threads = rayon::current_num_threads();
    let total_rows = n.checked_mul(oh).unwrap_or_else(|| panic!("{label}: n * oh overflow"));
    let band = (total_rows / (2 * threads).max(1)).max(4);
    let dispatch = |allow_fused: bool,
                    row_ptrs: &[*const u32],
                    img: usize,
                    oy: usize,
                    w: StemWeights<'_>,
                    scratch: (&mut Tile, &mut [u32; NR], &mut [[f32; NR]; MR])| {
        #[cfg(target_arch = "x86_64")]
        if allow_fused && let Some(isa) = super::fused::active_isa() {
            let (a, corr, scale, bias, _, silu) = w;
            let args = super::fused::StemRowArgs {
                a,
                corr,
                scale,
                bias,
                og,
                ow,
                ohw,
                img,
                oy,
                silu,
                is_u8,
                row_ptrs,
                group_out,
                qptr: qptr.0,
                fptr: fptr.0,
            };
            // SAFETY: `isa` matches `active_isa()`; row `oy` of `img` is disjointly owned by this band.
            unsafe { super::fused::run_stem_row(isa, &args) };
            return;
        }
        let _ = allow_fused;
        run_stem_row_portable(
            kern,
            w,
            o,
            row_ptrs,
            (img, oy, ow, ohw),
            is_u8,
            group_out,
            (qptr, fptr),
            scratch,
        );
    };
    crate::cpu::run_par(total_rows.div_ceil(band), threads > 1, |bi| {
        body(bi * band, ((bi + 1) * band).min(total_rows), hw, strip_w, &dispatch);
    });
}

fn stem_spd12_with(
    x_len: usize,
    in_mul: usize,
    (n, h, w): (usize, usize, usize),
    cv: &QConv,
    out: QOut<'_>,
    label: &str,
    pack_row: impl Fn(usize, usize, usize, (&mut [u32], &mut [u32], &mut [u32])) + Sync,
) {
    assert!(h.is_multiple_of(2) && w.is_multiple_of(2), "{label}: spatial dims ({h}, {w}) must be even");
    assert!(
        cv.c == 12 && cv.pointwise() && cv.parts.len() == 1,
        "{label}: expected single-part 1×1 conv with 12 input channels"
    );
    let ((oh, ow), p0) = ((h / 2, w / 2), &cv.parts[0]);
    let winfo = (&p0.a[..], Some(&p0.corr[..]), &p0.scale[..], &cv.bias[..], 3usize, cv.silu);
    stem_run_bands(x_len, in_mul, (n, h, w), (oh, ow, cv.o), out, label, |r0, r1, hw, strip_w, dispatch| {
        let mut strip: smallvec::SmallVec<[u32; 3 * 512]> = smallvec::smallvec![0u32; 3 * strip_w];
        let (mut acc, mut qw, mut fv) = ([[0; NR]; MR], [0u32; NR], [[0f32; NR]; MR]);
        let (s0, rest) = strip.split_at_mut(strip_w);
        let (s1, s2) = rest.split_at_mut(strip_w);
        for row_idx in r0..r1 {
            let (img, oy) = (row_idx / oh, row_idx % oh);
            pack_row(img, hw, oy, (&mut s0[..ow], &mut s1[..ow], &mut s2[..ow]));
            dispatch(
                true,
                &[s0.as_ptr(), s1.as_ptr(), s2.as_ptr()],
                img,
                oy,
                winfo,
                (&mut acc, &mut qw, &mut fv),
            );
        }
    });
}

/// Fused `SPD(2×2)` + `1×1` int8 stem over pre-packed `[n, h, w]` `u32` `[R, G, B, 0]` pixels (`h, w` even):
/// packs each output row into a 4 KiB L1-resident 3-group strip and immediately runs `cv` (`c = 12, k = 1,
/// stride = 1, pad = 0`, single-part), eliminating the `1.2 MB` `spd_buf` intermediate allocation and RAM round-trip
/// while staying bit-for-bit identical to `pack_rgb0_to_spd12_c4` + [`super::conv`].
pub fn stem_spd12_u8(x_rgb0: &[u32], n: usize, h: usize, w: usize, cv: &QConv, out: QOut<'_>) {
    let ow = w / 2;
    stem_spd12_with(x_rgb0.len(), 1, (n, h, w), cv, out, "q8::stem_spd12_u8", |img, hw, oy, (s0, s1, s2)| {
        let src = &x_rgb0[img * hw..(img + 1) * hw];
        pack_rgb0_to_spd12_row(
            &src[(2 * oy) * w..(2 * oy + 1) * w],
            &src[(2 * oy + 1) * w..(2 * oy + 2) * w],
            s0,
            s1,
            s2,
            ow,
        );
    });
}

/// Fused `SPD(2×2)` + `1×1` int8 stem over planar `[n, 3, h, w]` `f32` pixels in `[0, 1]` (`h, w` even):
/// packs each output row into a 4 KiB L1-resident 3-group strip and immediately runs `cv` (`c = 12, k = 1,
/// stride = 1, pad = 0`, single-part), eliminating the `1.2 MB` `spd_buf` intermediate allocation and RAM round-trip
/// while staying bit-for-bit identical to [`pack_f32_to_spd12_c4`] + [`super::conv`].
pub fn stem_spd12_f32(x: &[f32], n: usize, h: usize, w: usize, cv: &QConv, out: QOut<'_>) {
    let ow = w / 2;
    stem_spd12_with(x.len(), 3, (n, h, w), cv, out, "q8::stem_spd12_f32", |img, hw, oy, outs| {
        pack_f32_to_spd12_row(x, img, hw, w, oy, outs, ow);
    });
}

#[allow(clippy::too_many_arguments)]
fn run_stem_row_portable(
    kern: QKernel,
    (a, corr, scale, bias, ks, silu): StemWeights<'_>,
    o: usize,
    row_ptrs: &[*const u32],
    (img, oy, ow, ohw): (usize, usize, usize, usize),
    is_u8: bool,
    group_out: &[GroupGrid],
    (qptr, fptr): (OutPtr<u32>, OutPtr<f32>),
    (acc, qw, fv): (&mut Tile, &mut [u32; NR], &mut [[f32; NR]; MR]),
) {
    let (og, chunks) = (o / 4, ow.div_ceil(NR));
    let (zero_corr, resw) = ([0i32; MR], [0u32; NR]);
    for chunk in 0..chunks {
        let (col, cols) = (chunk * NR, NR.min(ow - chunk * NR));
        for g in 0..og {
            let e = Epi {
                corr: corr.map_or(&zero_corr, |c| c[4 * g..4 * g + 4].try_into().unwrap()),
                scale: scale[4 * g..4 * g + 4].try_into().unwrap(),
                bias: bias[4 * g..4 * g + 4].try_into().unwrap(),
                silu,
                res: None,
                out: if is_u8 { Out::U8 { inv: &group_out[g].0, zero: &group_out[g].1 } } else { Out::F32 },
            };
            // SAFETY: `panel` has `ks * MR` words; each strip has `strip_w >= col + NR` words.
            unsafe { kern(ks, a[g * ks * MR..].as_ptr(), row_ptrs.as_ptr(), col, acc) };
            if is_u8 {
                let at = (img * og + g) * ohw + oy * ow + col;
                if cols == NR {
                    // SAFETY: disjoint `NR`-word output slice owned by this task.
                    unsafe { e.apply_full_u8_direct(acc, std::ptr::null(), qptr.at(at)) };
                } else {
                    e.apply(acc, cols, &resw, qw, fv);
                    // SAFETY: disjoint `cols`-word output slice owned by this task.
                    unsafe { std::ptr::copy_nonoverlapping(qw.as_ptr(), qptr.at(at), cols) };
                }
            } else {
                if cols == NR {
                    e.apply_full(acc, &resw, qw, fv)
                } else {
                    e.apply(acc, cols, &resw, qw, fv)
                };
                for (rr, row) in fv.iter().enumerate() {
                    let at = (img * o + 4 * g + rr) * ohw + oy * ow + col;
                    // SAFETY: disjoint output row owned by this task.
                    unsafe { std::ptr::copy_nonoverlapping(row.as_ptr(), fptr.at(at), cols) };
                }
            }
        }
    }
}

/// Direct `u8` stem convolution: `x_rgb0` is `[n, h, w]` packed `u32` words `[R, G, B, 0]`, `stem` is the
/// packed 3-channel kernel, and `out` is C4 u8 (single-grid or per-channel) or `f32`. Runs row bands in
/// parallel with L1-resident tap strips; bit-identical across thread counts and scalar/AVX2/VNNI.
pub fn stem_u8(x_rgb0: &[u32], n: usize, h: usize, w: usize, stem: &QStem, out: QOut<'_>) {
    let ((oh, ow), (k, s, p, ks)) = (stem.out_hw(h, w), (stem.k, stem.stride, stem.pad, stem.ks));
    let winfo = (&stem.a[..], None, &stem.scale[..], &stem.bias[..], ks, stem.silu);
    let fast_k3s2p1 = k == 3 && s == 2 && p == 1;
    stem_run_bands(
        x_rgb0.len(),
        1,
        (n, h, w),
        (oh, ow, stem.o),
        out,
        "q8::stem_u8",
        |r0, r1, hw, strip_w, dispatch| {
            let (mut acc, mut qw, mut fv) = ([[0; NR]; MR], [0u32; NR], [[0f32; NR]; MR]);
            if fast_k3s2p1 {
                let mut ev_buf: smallvec::SmallVec<[u32; 3 * 512]> = smallvec::smallvec![0u32; 3 * strip_w];
                let mut od_buf: smallvec::SmallVec<[u32; 3 * 513]> =
                    smallvec::smallvec![0u32; 3 * (strip_w + 1)];
                let (e0, rest) = ev_buf.split_at_mut(strip_w);
                let (e1, e2) = rest.split_at_mut(strip_w);
                let (o0, rest) = od_buf.split_at_mut(strip_w + 1);
                let (o1, o2) = rest.split_at_mut(strip_w + 1);
                let (evens, odds) = ([e0, e1, e2], [o0, o1, o2]);
                let fill_slot = |ev: &mut [u32], od: &mut [u32], img: usize, iy: isize| {
                    od[0] = 0;
                    if iy < 0 || iy >= h as isize {
                        ev[..ow].fill(0);
                        od[1..ow + 1].fill(0);
                    } else {
                        super::deinterleave_even_odd(
                            &x_rgb0[img * hw + iy as usize * w..][..w],
                            &mut ev[..ow],
                            &mut od[1..ow + 1],
                            0,
                        );
                    }
                };
                let (mut row_ptrs, mut prev_img, mut prev_oy, mut ord) =
                    ([std::ptr::null::<u32>(); 9], usize::MAX, usize::MAX, [0usize, 1, 2]);
                for row_idx in r0..r1 {
                    let (img, oy) = (row_idx / oh, row_idx % oh);
                    if img == prev_img && oy == prev_oy + 1 {
                        ord.rotate_left(2);
                        fill_slot(evens[ord[1]], odds[ord[1]], img, (2 * oy) as isize);
                        fill_slot(evens[ord[2]], odds[ord[2]], img, (2 * oy + 1) as isize);
                    } else {
                        ord = [0, 1, 2];
                        (0..3).for_each(|ky| fill_slot(evens[ky], odds[ky], img, (2 * oy + ky) as isize - 1));
                    }
                    (prev_img, prev_oy) = (img, oy);
                    for (ky, &sl) in ord.iter().enumerate() {
                        let (od_ptr, ev_ptr) = (odds[sl].as_ptr(), evens[sl].as_ptr());
                        // SAFETY: `odds[sl]` has `strip_w + 1` words (`od_ptr.add(1)` has `strip_w`).
                        (row_ptrs[3 * ky], row_ptrs[3 * ky + 1], row_ptrs[3 * ky + 2]) =
                            (od_ptr, ev_ptr, unsafe { od_ptr.add(1) });
                    }
                    dispatch(true, &row_ptrs, img, oy, winfo, (&mut acc, &mut qw, &mut fv));
                }
                return;
            }
            let strip_len = ks.checked_mul(strip_w).expect("q8::stem_u8: strip buffer overflow");
            let (mut strips, mut row_ptrs) = (vec![0u32; strip_len], vec![std::ptr::null::<u32>(); ks]);
            for row_idx in r0..r1 {
                let (img, oy) = (row_idx / oh, row_idx % oh);
                let src = &x_rgb0[img * hw..(img + 1) * hw];
                for ky in 0..k {
                    let iy = (oy * s + ky) as isize - p as isize;
                    for kx in 0..k {
                        let dst = &mut strips[(ky * k + kx) * strip_w..][..ow];
                        if iy < 0 || iy >= h as isize {
                            dst.fill(0);
                        } else {
                            let srow = &src[iy as usize * w..][..w];
                            for (ox, d) in dst.iter_mut().enumerate() {
                                let ix = (ox * s + kx) as isize - p as isize;
                                *d = if ix < 0 || ix >= w as isize { 0 } else { srow[ix as usize] };
                            }
                        }
                    }
                }
                let base = strips.as_ptr();
                for (t, ptr) in row_ptrs.iter_mut().enumerate().take(ks) {
                    // SAFETY: `t * strip_w` is inside `strips` and every strip has `strip_w >= chunks * NR` words.
                    *ptr = unsafe { base.add(t * strip_w) };
                }
                dispatch(false, &row_ptrs, img, oy, winfo, (&mut acc, &mut qw, &mut fv));
            }
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::q8::tests::{c4, pixel_u8_ref, rand_rgb0};
    use crate::cpu::q8::{Grid, SLACK, alloc, conv, recycle};
    use crate::cpu::test_support::{assert_bits_eq, rand_f32};
    use crate::rng::Rng;

    #[test]
    fn pixel_rounding_matches_both_sides_of_every_half_step() {
        for byte in 0..255 {
            let half = (byte as f32 + 0.5) / 255.0;
            for v in [half.next_down(), half, half.next_up()] {
                assert_eq!(f32_to_pixel_u8(v), pixel_u8_ref(v), "{v:?}");
            }
        }
    }

    #[test]
    fn pack_f32_to_spd12_c4_matches_scalar_bit_exact() {
        let mut rng = Rng::seed(0x5BD1_2001);
        #[rustfmt::skip]
        let shapes = [(1usize, 2usize, 2usize), (1, 4, 6), (1, 4, 14), (1, 6, 16), (2, 4, 18), (1, 10, 34), (2, 8, 64), (1, 6, 320),
                      (1, 256, 256), (3, 128, 128)];
        for (n, h, w) in shapes {
            let ((oh, ow, hw), ohw) = ((h / 2, w / 2, h * w), (h / 2) * (w / 2));
            let mut x = rand_f32(&mut rng, n * 3 * hw, -0.15, 1.15);
            x[..6].copy_from_slice(&[
                f32::NAN,
                0.5 / 255.0,
                1.5 / 255.0,
                254.5 / 255.0,
                f32::NEG_INFINITY,
                f32::INFINITY,
            ]);
            let (mut got, mut want) = (vec![0u32; n * 3 * ohw], vec![0u32; n * 3 * ohw]);
            pack_f32_to_spd12_c4(&x, n, h, w, &mut got);
            for img in 0..n {
                let dst = &mut want[img * 3 * ohw..(img + 1) * 3 * ohw];
                for oy in 0..oh {
                    for ox in 0..ow {
                        let p: [u8; 12] = std::array::from_fn(|k| {
                            let (c, q) = (k % 3, k / 3);
                            let v = x[(img * 3 + c) * hw + (2 * oy + q / 2) * w + 2 * ox + q % 2];
                            pixel_u8_ref(v)
                        });
                        for g in 0..3 {
                            dst[g * ohw + oy * ow + ox] =
                                u32::from_le_bytes(p[4 * g..4 * g + 4].try_into().unwrap());
                        }
                    }
                }
            }
            assert_eq!(got, want, "pack_f32_to_spd12_c4 mismatch for ({n}, {h}, {w})");
        }
    }

    #[test]
    fn stem_spd12_u8_matches_pack_plus_conv_bit_exact() {
        let mut rng = Rng::seed(0x5BD1_2002);
        let (pixel_grids, out_grid) =
            ([Grid { scale: PIXEL_SCALE, zero: 0 }; 12], Grid::from_range(-1.5, 4.5));
        #[rustfmt::skip]
        let cases = [
            (1usize, 3usize, 1usize, 8usize, true), (1, 3, 7, 8, false), (1, 3, 8, 12, true),
            (1, 3, 9, 12, false), (1, 3, 15, 16, true), (1, 3, 16, 16, true), (1, 3, 23, 20, true),
            (1, 3, 24, 16, false), (1, 3, 25, 16, true), (2, 4, 49, 16, true), (1, 6, 160, 16, true),
            (1, 4, 320, 12, true),
        ];
        for (n, oh, ow, o, silu) in cases {
            let ((h, w), ohw) = ((2 * oh, 2 * ow), oh * ow);
            let hw = h * w;
            let (x_rgb0, wt, bias) = (
                rand_rgb0(&mut rng, n * hw),
                rand_f32(&mut rng, o * 12, -0.6, 0.6),
                rand_f32(&mut rng, o, -0.4, 0.4),
            );
            let cv = QConv::new(&wt, &bias, (o, 12, 1), 1, 0, silu, &pixel_grids);

            // Reference: pack `x_rgb0` into `[n, 3, oh, ow]` C4 words, then run `q8::conv`.
            let mut spd = vec![0u32; n * 3 * ohw + SLACK];
            for img in 0..n {
                let src = &x_rgb0[img * hw..(img + 1) * hw];
                let (g0, rest) = spd[img * 3 * ohw..(img + 1) * 3 * ohw].split_at_mut(ohw);
                let (g1, g2) = rest.split_at_mut(ohw);
                for oy in 0..oh {
                    pack_rgb0_to_spd12_tail(
                        &src[(2 * oy) * w..(2 * oy + 1) * w],
                        &src[(2 * oy + 1) * w..(2 * oy + 2) * w],
                        &mut g0[oy * ow..(oy + 1) * ow],
                        &mut g1[oy * ow..(oy + 1) * ow],
                        &mut g2[oy * ow..(oy + 1) * ow],
                        0,
                        ow,
                    );
                }
            }
            let spd_view = c4(&spd, 0, 3 * ohw, 12, 0);
            let pc_grids: Vec<Grid> =
                (0..o).map(|i| Grid::from_range(-1.2 - 0.05 * i as f32, 3.0 + 0.1 * i as f32)).collect();
            fn mk_out<'a>(pc: bool, data: &'a mut [u32], grids: &'a [Grid], grid: Grid) -> QOut<'a> {
                if pc { QOut::U8PerChannel { data, grids } } else { QOut::U8 { data, grid } }
            }
            for pc in [false, true] {
                let (mut got, mut want) = (alloc(n, o, ohw), alloc(n, o, ohw));
                stem_spd12_u8(&x_rgb0, n, h, w, &cv, mk_out(pc, &mut got, &pc_grids, out_grid));
                conv(&[spd_view], n, oh, ow, &cv, None, mk_out(pc, &mut want, &pc_grids, out_grid));
                assert_eq!(
                    &got[..n * (o / 4) * ohw],
                    &want[..n * (o / 4) * ohw],
                    "stem_spd12_u8 pc={pc} n={n} {oh}x{ow} o={o} silu={silu}"
                );
                recycle(got);
                recycle(want);
            }
            let (mut got_f, mut want_f) = (vec![0.0f32; n * o * ohw], vec![0.0f32; n * o * ohw]);
            stem_spd12_u8(&x_rgb0, n, h, w, &cv, QOut::F32 { data: &mut got_f });
            conv(&[spd_view], n, oh, ow, &cv, None, QOut::F32 { data: &mut want_f });
            assert_bits_eq(&got_f, &want_f, "stem_spd12_u8 F32");
        }
    }

    #[test]
    fn stem_spd12_f32_matches_pack_plus_conv_bit_exact() {
        use crate::cpu::test_support::{with_poison_uninit, with_threads};

        let mut rng = Rng::seed(0x5BD1_2003);
        let (pixel_grids, out_grid) =
            ([Grid { scale: PIXEL_SCALE, zero: 0 }; 12], Grid::from_range(-1.5, 4.5));
        #[rustfmt::skip]
        let cases = [
            (1usize, 3usize, 1usize, 8usize, true), (1, 3, 7, 8, false), (1, 3, 8, 12, true),
            (1, 3, 9, 12, false), (1, 3, 15, 16, true), (1, 3, 16, 16, false), (1, 3, 24, 16, true),
            (1, 3, 25, 16, true), (2, 4, 49, 16, true), (1, 4, 320, 12, true),
        ];
        with_poison_uninit(|| {
            for (n, oh, ow, o, silu) in cases {
                let ((h, w), ohw) = ((2 * oh, 2 * ow), oh * ow);
                let hw = h * w;
                let (mut x_f32, wt, bias) = (
                    rand_f32(&mut rng, n * 3 * hw, -0.15, 1.15),
                    rand_f32(&mut rng, o * 12, -0.6, 0.6),
                    rand_f32(&mut rng, o, -0.4, 0.4),
                );
                let special = [
                    f32::NAN,
                    f32::NEG_INFINITY,
                    f32::INFINITY,
                    0.5 / 255.0,
                    1.5 / 255.0,
                    254.5 / 255.0,
                    -0.0,
                    0.0,
                ];
                let k = special.len().min(x_f32.len());
                x_f32[..k].copy_from_slice(&special[..k]);
                let cv = QConv::new(&wt, &bias, (o, 12, 1), 1, 0, silu, &pixel_grids);

                let mut spd = vec![0u32; n * 3 * ohw + SLACK];
                pack_f32_to_spd12_c4(&x_f32, n, h, w, &mut spd[..n * 3 * ohw]);
                let spd_view = c4(&spd, 0, 3 * ohw, 12, 0);
                let pc_grids: Vec<Grid> =
                    (0..o).map(|i| Grid::from_range(-1.2 - 0.05 * i as f32, 3.0 + 0.1 * i as f32)).collect();
                fn mk_out<'a>(pc: bool, data: &'a mut [u32], grids: &'a [Grid], grid: Grid) -> QOut<'a> {
                    if pc { QOut::U8PerChannel { data, grids } } else { QOut::U8 { data, grid } }
                }
                for pc in [false, true] {
                    let (mut got, mut want) = (alloc(n, o, ohw), alloc(n, o, ohw));
                    stem_spd12_f32(&x_f32, n, h, w, &cv, mk_out(pc, &mut got, &pc_grids, out_grid));
                    conv(&[spd_view], n, oh, ow, &cv, None, mk_out(pc, &mut want, &pc_grids, out_grid));
                    assert_eq!(
                        &got[..n * (o / 4) * ohw],
                        &want[..n * (o / 4) * ohw],
                        "stem_spd12_f32 pc={pc} n={n} {oh}x{ow} o={o} silu={silu}"
                    );
                    if ow == 49 && !pc {
                        let mut mt = alloc(n, o, ohw);
                        with_threads(4, || {
                            stem_spd12_f32(&x_f32, n, h, w, &cv, QOut::U8 { data: &mut mt, grid: out_grid })
                        });
                        assert_eq!(&mt[..n * (o / 4) * ohw], &want[..n * (o / 4) * ohw], "stem_spd12_f32 4t");
                        recycle(mt);
                    }
                    recycle(got);
                    recycle(want);
                }
                let (mut got_f, mut want_f) = (vec![0.0f32; n * o * ohw], vec![0.0f32; n * o * ohw]);
                stem_spd12_f32(&x_f32, n, h, w, &cv, QOut::F32 { data: &mut got_f });
                conv(&[spd_view], n, oh, ow, &cv, None, QOut::F32 { data: &mut want_f });
                assert_bits_eq(&got_f, &want_f, "stem_spd12_f32 F32");
            }
        });
    }
}
