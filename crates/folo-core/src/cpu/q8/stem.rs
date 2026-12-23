//! Direct `u8` RGB0-to-C4 AVX-VNNI stem (`QStem` + [`stem_u8`]): input pixels are already exact `u8` codes
//! (`scale = 1/255`, `zero = 0`), so a 3-channel stem runs directly on packed `[R, G, B, 0]` `u32` words in
//! L1-resident row strips (`9 × ow × 4` bytes ≈ 12 KiB for 640² s2), avoiding the `f32` stem write + scalar
//! requantize pass.

use super::conv::{
    GroupGrid, MAX_PAD, MAX_STRIDE, OutPtr, QConv, QOut, out_size, prepare_qout, quantize_weights,
};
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
    super::silu::minps(super::silu::maxps(x * 255.0, 0.0), 255.0).round_ties_even() as i32 as u8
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
    for i in 0..len {
        out[i] = u32::from_le_bytes([f32_to_pixel_u8(r[i]), f32_to_pixel_u8(g[i]), f32_to_pixel_u8(b[i]), 0]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn pack_rgb0_slice_avx2(r: &[f32], g: &[f32], b: &[f32], out: &mut [u32]) {
    use std::arch::x86_64::*;
    let len = out.len();
    let (scale, zero, z_i) = (_mm256_set1_ps(255.0), _mm256_setzero_ps(), _mm256_setzero_si256());
    let transpose = _mm256_setr_epi8(
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7,
        11, 15,
    );
    macro_rules! pack8 {
        ($off:expr) => {{
            let cvt = |p: *const f32| {
                _mm256_cvtps_epi32(_mm256_min_ps(
                    _mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(p.add($off)), scale), zero),
                    scale,
                ))
            };
            let (vr, vg, vb) = (cvt(r.as_ptr()), cvt(g.as_ptr()), cvt(b.as_ptr()));
            _mm256_shuffle_epi8(
                _mm256_packus_epi16(_mm256_packs_epi32(vr, vg), _mm256_packs_epi32(vb, z_i)),
                transpose,
            )
        }};
    }
    let mut i = 0;
    // SAFETY: `i + 16 <= len` (and `i + 8 <= len`) and all four slices have length `>= len`.
    unsafe {
        while i + 16 <= len {
            let (a, b) = (pack8!(i), pack8!(i + 8));
            _mm256_storeu_si256(out.as_mut_ptr().add(i) as *mut __m256i, a);
            _mm256_storeu_si256(out.as_mut_ptr().add(i + 8) as *mut __m256i, b);
            i += 16;
        }
        while i + 8 <= len {
            let v = pack8!(i);
            _mm256_storeu_si256(out.as_mut_ptr().add(i) as *mut __m256i, v);
            i += 8;
        }
    }
    for j in i..len {
        out[j] = u32::from_le_bytes([f32_to_pixel_u8(r[j]), f32_to_pixel_u8(g[j]), f32_to_pixel_u8(b[j]), 0]);
    }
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
unsafe fn deinterleave_u32x16_avx2(
    lo: std::arch::x86_64::__m256i,
    hi: std::arch::x86_64::__m256i,
) -> (std::arch::x86_64::__m256i, std::arch::x86_64::__m256i) {
    use std::arch::x86_64::*;
    let (lo_f, hi_f) = (_mm256_castsi256_ps(lo), _mm256_castsi256_ps(hi));
    let ev = _mm256_castps_si256(_mm256_shuffle_ps::<0x88>(lo_f, hi_f));
    let od = _mm256_castps_si256(_mm256_shuffle_ps::<0xDD>(lo_f, hi_f));
    (_mm256_permute4x64_epi64::<0xD8>(ev), _mm256_permute4x64_epi64::<0xD8>(od))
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
    let (m24, m16, m08) = (
        _mm256_set1_epi32(0x00FF_FFFFu32 as i32),
        _mm256_set1_epi32(0x0000_FFFFu32 as i32),
        _mm256_set1_epi32(0x0000_00FFu32 as i32),
    );
    let mut ox = 0usize;
    // SAFETY: `2 * (ox + 8) <= 2 * ow <= r_even.len(), r_odd.len()` and `ox + 8 <= ow <= o{0,1,2}.len()`.
    unsafe {
        while ox + 8 <= ow {
            let ep = r_even.as_ptr().add(2 * ox) as *const __m256i;
            let op = r_odd.as_ptr().add(2 * ox) as *const __m256i;
            let (p_tl, p_tr) =
                deinterleave_u32x16_avx2(_mm256_loadu_si256(ep), _mm256_loadu_si256(ep.add(1)));
            let (p_bl, p_br) =
                deinterleave_u32x16_avx2(_mm256_loadu_si256(op), _mm256_loadu_si256(op.add(1)));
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
    use std::arch::x86_64::*;
    let (scale, zero, z_i) = (_mm256_set1_ps(255.0), _mm256_setzero_ps(), _mm256_setzero_si256());
    let transpose = _mm256_setr_epi8(
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7,
        11, 15,
    );
    let (m16, m08) = (_mm256_set1_epi32(0x0000_FFFFu32 as i32), _mm256_set1_epi32(0x0000_00FFu32 as i32));
    macro_rules! pack8 {
        ($rp:expr, $gp:expr, $bp:expr, $off:expr) => {{
            let cvt = |p: *const f32| {
                _mm256_cvtps_epi32(_mm256_min_ps(
                    _mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(p.add($off)), scale), zero),
                    scale,
                ))
            };
            let (vr, vg, vb) = (cvt($rp), cvt($gp), cvt($bp));
            _mm256_shuffle_epi8(
                _mm256_packus_epi16(_mm256_packs_epi32(vr, vg), _mm256_packs_epi32(vb, z_i)),
                transpose,
            )
        }};
    }
    let mut ox = 0usize;
    // SAFETY: `2 * (ox + 8) <= 2 * ow <= input row lengths` and `ox + 8 <= ow <= output row lengths`.
    unsafe {
        while ox + 8 <= ow {
            let x0 = 2 * ox;
            let e_lo = pack8!(re.as_ptr(), ge.as_ptr(), be.as_ptr(), x0);
            let e_hi = pack8!(re.as_ptr(), ge.as_ptr(), be.as_ptr(), x0 + 8);
            let o_lo = pack8!(ro.as_ptr(), go.as_ptr(), bo.as_ptr(), x0);
            let o_hi = pack8!(ro.as_ptr(), go.as_ptr(), bo.as_ptr(), x0 + 8);
            let (p_tl, p_tr) = deinterleave_u32x16_avx2(e_lo, e_hi);
            let (p_bl, p_br) = deinterleave_u32x16_avx2(o_lo, o_hi);
            // Byte 3 of `p_tl`/`p_tr`/`p_bl`/`p_br` is guaranteed 0 by `pack8!`.
            let v0 = _mm256_or_si256(p_tl, _mm256_slli_epi32::<24>(p_tr));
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
    for j in ox..ow {
        let (x0, x1) = (2 * j, 2 * j + 1);
        o0[j] = u32::from_le_bytes([
            f32_to_pixel_u8(re[x0]),
            f32_to_pixel_u8(ge[x0]),
            f32_to_pixel_u8(be[x0]),
            f32_to_pixel_u8(re[x1]),
        ]);
        o1[j] = u32::from_le_bytes([
            f32_to_pixel_u8(ge[x1]),
            f32_to_pixel_u8(be[x1]),
            f32_to_pixel_u8(ro[x0]),
            f32_to_pixel_u8(go[x0]),
        ]);
        o2[j] = u32::from_le_bytes([
            f32_to_pixel_u8(bo[x0]),
            f32_to_pixel_u8(ro[x1]),
            f32_to_pixel_u8(go[x1]),
            f32_to_pixel_u8(bo[x1]),
        ]);
    }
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
    let total_rows = n * oh;
    let optr = OutPtr(out.as_mut_ptr());
    let optr = &optr;
    let run_row = |row_idx: usize| {
        let (img, oy) = (row_idx / oh, row_idx % oh);
        let base = img * 3 * hw;
        let (e, o) = ((2 * oy) * w, (2 * oy + 1) * w);
        let (re, ro) = (&x[base + e..base + e + w], &x[base + o..base + o + w]);
        let (ge, go) = (&x[base + hw + e..base + hw + e + w], &x[base + hw + o..base + hw + o + w]);
        let (be, bo) =
            (&x[base + 2 * hw + e..base + 2 * hw + e + w], &x[base + 2 * hw + o..base + 2 * hw + o + w]);
        let img_base = img * 3 * ohw + oy * ow;
        // SAFETY: each `row_idx = (img, oy)` owns disjoint `ow`-word rows in groups 0, 1, 2 inside `out[..out_need]`.
        let (o0, o1, o2) = unsafe {
            (
                std::slice::from_raw_parts_mut(optr.at(img_base), ow),
                std::slice::from_raw_parts_mut(optr.at(img_base + ohw), ow),
                std::slice::from_raw_parts_mut(optr.at(img_base + 2 * ohw), ow),
            )
        };
        #[cfg(target_arch = "x86_64")]
        if super::kernel::uses_avx2() {
            // SAFETY: AVX2+FMA detected; row slices cover `w = 2 * ow` and `ow` elements.
            unsafe { pack_f32_to_spd12_row_avx2((re, ge, be), (ro, go, bo), (o0, o1, o2), ow) };
            return;
        }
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
    };
    let threads = rayon::current_num_threads();
    if out_need < crate::cpu::PAR_MIN || threads <= 1 || total_rows <= 1 {
        (0..total_rows).for_each(run_row);
    } else {
        let band = (total_rows / (2 * threads).max(1)).max(4);
        let bands = total_rows.div_ceil(band);
        crate::cpu::par_for(bands, &|bi| {
            let (r0, r1) = (bi * band, ((bi + 1) * band).min(total_rows));
            (r0..r1).for_each(run_row);
        });
    }
}

/// Fused `SPD(2×2)` + `1×1` int8 stem over pre-packed `[n, h, w]` `u32` `[R, G, B, 0]` pixels (`h, w` even):
/// packs each output row into a 4 KiB L1-resident 3-group strip and immediately runs `cv` (`c = 12, k = 1,
/// stride = 1, pad = 0`, single-part), eliminating the `1.2 MB` `spd_buf` intermediate allocation and RAM round-trip
/// while staying bit-for-bit identical to `pack_rgb0_to_spd12` + [`super::conv`].
pub fn stem_spd12_u8(x_rgb0: &[u32], n: usize, h: usize, w: usize, cv: &QConv, out: QOut<'_>) {
    assert!(
        h.is_multiple_of(2) && w.is_multiple_of(2),
        "q8::stem_spd12_u8: spatial dims ({h}, {w}) must be even"
    );
    assert!(
        cv.c == 12 && cv.pointwise() && cv.parts.len() == 1,
        "q8::stem_spd12_u8: expected single-part 1×1 conv with 12 input channels"
    );
    let hw = h.checked_mul(w).expect("q8::stem_spd12_u8: h * w overflow");
    let n_hw = n.checked_mul(hw).expect("q8::stem_spd12_u8: n * h * w overflow");
    assert!(x_rgb0.len() >= n_hw, "q8::stem_spd12_u8: input too short");
    let (oh, ow) = (h / 2, w / 2);
    let ohw = oh.checked_mul(ow).expect("q8::stem_spd12_u8: oh * ow overflow");
    let og = cv.o / 4;
    let n_ohw = n.checked_mul(ohw).expect("q8::stem_spd12_u8: n * oh * ow overflow");
    let u8_need = n_ohw.checked_mul(og).expect("q8::stem_spd12_u8: u8 output size overflow");
    let f32_need = n_ohw.checked_mul(cv.o).expect("q8::stem_spd12_u8: f32 output size overflow");
    let (qptr, fptr, is_u8, group_out_buf) = prepare_qout(out, cv.o, u8_need, f32_need, "q8::stem_spd12_u8");
    let group_out = group_out_buf.as_slice();
    if n_ohw == 0 {
        return;
    }
    let p0 = &cv.parts[0];
    let kern = kernel();
    #[cfg(target_arch = "x86_64")]
    let fused_isa = super::fused::active_isa();
    let strip_w = ow.checked_next_multiple_of(NR).expect("q8::stem_spd12_u8: strip_w overflow");
    let threads = rayon::current_num_threads();
    let total_rows = n.checked_mul(oh).expect("q8::stem_spd12_u8: n * oh overflow");
    let band = (total_rows / (2 * threads).max(1)).max(4);
    let bands = total_rows.div_ceil(band);
    let run_band = |bi: usize| {
        let (r0, r1) = (bi * band, ((bi + 1) * band).min(total_rows));
        let mut strip: smallvec::SmallVec<[u32; 3 * 512]> = smallvec::smallvec![0u32; 3 * strip_w];
        let (mut acc, mut qw, mut fv) = ([[0; NR]; MR], [0u32; NR], [[0f32; NR]; MR]);
        let (s0, rest) = strip.split_at_mut(strip_w);
        let (s1, s2) = rest.split_at_mut(strip_w);
        for row_idx in r0..r1 {
            let (img, oy) = (row_idx / oh, row_idx % oh);
            let src = &x_rgb0[img * hw..(img + 1) * hw];
            let (r_even, r_odd) =
                (&src[(2 * oy) * w..(2 * oy + 1) * w], &src[(2 * oy + 1) * w..(2 * oy + 2) * w]);
            pack_rgb0_to_spd12_row(r_even, r_odd, &mut s0[..ow], &mut s1[..ow], &mut s2[..ow], ow);
            let row_ptrs = [s0.as_ptr(), s1.as_ptr(), s2.as_ptr()];
            #[cfg(target_arch = "x86_64")]
            if let Some(isa) = fused_isa {
                let args = super::fused::StemRowArgs {
                    a: &p0.a,
                    corr: Some(&p0.corr),
                    scale: &p0.scale,
                    bias: &cv.bias,
                    og,
                    ow,
                    ohw,
                    img,
                    oy,
                    silu: cv.silu,
                    is_u8,
                    row_ptrs: &row_ptrs,
                    group_out,
                    qptr: qptr.0,
                    fptr: fptr.0,
                };
                // SAFETY: `isa` matches `active_isa()`; row `oy` of `img` is disjointly owned by this band.
                unsafe { super::fused::run_stem_row(isa, &args) };
                continue;
            }
            let (chunks, resw) = (ow.div_ceil(NR), [0u32; NR]);
            for chunk in 0..chunks {
                let (col, cols) = (chunk * NR, NR.min(ow - chunk * NR));
                for g in 0..og {
                    let e = Epi {
                        corr: p0.corr[4 * g..4 * g + 4].try_into().unwrap(),
                        scale: p0.scale[4 * g..4 * g + 4].try_into().unwrap(),
                        bias: cv.bias[4 * g..4 * g + 4].try_into().unwrap(),
                        silu: cv.silu,
                        res: None,
                        out: if is_u8 {
                            Out::U8 { inv: &group_out[g].0, zero: &group_out[g].1 }
                        } else {
                            Out::F32
                        },
                    };
                    // SAFETY: `panel` has `3 * MR` words; each strip has `strip_w >= col + NR` words.
                    unsafe { kern(3, p0.a[g * 3 * MR..].as_ptr(), row_ptrs.as_ptr(), col, &mut acc) };
                    if is_u8 {
                        let at = (img * og + g) * ohw + oy * ow + col;
                        if cols == NR {
                            // SAFETY: disjoint `NR`-word output slice owned by this task.
                            unsafe { e.apply_full_u8_direct(&acc, std::ptr::null(), qptr.at(at)) };
                        } else {
                            e.apply(&acc, cols, &resw, &mut qw, &mut fv);
                            // SAFETY: disjoint `cols`-word output slice owned by this task.
                            unsafe { std::ptr::copy_nonoverlapping(qw.as_ptr(), qptr.at(at), cols) };
                        }
                    } else {
                        if cols == NR {
                            e.apply_full(&acc, &resw, &mut qw, &mut fv);
                        } else {
                            e.apply(&acc, cols, &resw, &mut qw, &mut fv);
                        }
                        for (rr, row) in fv.iter().enumerate() {
                            let at = (img * cv.o + 4 * g + rr) * ohw + oy * ow + col;
                            // SAFETY: disjoint output row owned by this task.
                            unsafe { std::ptr::copy_nonoverlapping(row.as_ptr(), fptr.at(at), cols) };
                        }
                    }
                }
            }
        }
    };
    if bands <= 1 || threads <= 1 {
        (0..bands).for_each(run_band)
    } else {
        crate::cpu::par_for(bands, &run_band)
    };
}

#[allow(clippy::too_many_arguments)]
fn run_stem_row_portable(
    kern: QKernel,
    stem: &QStem,
    row_ptrs: &[*const u32],
    (img, oy, ow, ohw): (usize, usize, usize, usize),
    is_u8: bool,
    group_out: &[GroupGrid],
    (qptr, fptr): (OutPtr<u32>, OutPtr<f32>),
    (acc, qw, fv): (&mut Tile, &mut [u32; NR], &mut [[f32; NR]; MR]),
) {
    let (og, ks, chunks) = (stem.o / 4, stem.ks, ow.div_ceil(NR));
    let (zero_corr, resw) = ([0i32; MR], [0u32; NR]);
    for chunk in 0..chunks {
        let (col, cols) = (chunk * NR, NR.min(ow - chunk * NR));
        for g in 0..og {
            let e = Epi {
                corr: &zero_corr,
                scale: stem.scale[4 * g..4 * g + 4].try_into().unwrap(),
                bias: stem.bias[4 * g..4 * g + 4].try_into().unwrap(),
                silu: stem.silu,
                res: None,
                out: if is_u8 { Out::U8 { inv: &group_out[g].0, zero: &group_out[g].1 } } else { Out::F32 },
            };
            // SAFETY: `panel` has `ks * MR` words; each strip has `strip_w >= col + NR` words.
            unsafe { kern(ks, stem.a[g * ks * MR..].as_ptr(), row_ptrs.as_ptr(), col, acc) };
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
                    let at = (img * stem.o + 4 * g + rr) * ohw + oy * ow + col;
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
    let hw = h.checked_mul(w).expect("q8::stem_u8: h * w overflow");
    let n_hw = n.checked_mul(hw).expect("q8::stem_u8: n * h * w overflow");
    assert!(x_rgb0.len() >= n_hw, "q8::stem_u8: input too short");
    let (oh, ow) = stem.out_hw(h, w);
    let ohw = oh.checked_mul(ow).expect("q8::stem_u8: oh * ow overflow");
    let og = stem.o / 4;
    let n_ohw = n.checked_mul(ohw).expect("q8::stem_u8: n * oh * ow overflow");
    let u8_need = n_ohw.checked_mul(og).expect("q8::stem_u8: u8 output size overflow");
    let f32_need = n_ohw.checked_mul(stem.o).expect("q8::stem_u8: f32 output size overflow");
    let (qptr, fptr, is_u8, group_out_buf) = prepare_qout(out, stem.o, u8_need, f32_need, "q8::stem_u8");
    let group_out = group_out_buf.as_slice();
    if n_ohw == 0 {
        return;
    }
    let kern = kernel();
    #[cfg(target_arch = "x86_64")]
    let fused_isa = super::fused::active_isa();
    let (k, s, p, ks) = (stem.k, stem.stride, stem.pad, stem.ks);
    let strip_w = ow.checked_next_multiple_of(NR).expect("q8::stem_u8: strip_w overflow");
    let strip_len = ks.checked_mul(strip_w).expect("q8::stem_u8: strip buffer overflow");
    let threads = rayon::current_num_threads();
    let total_rows = n.checked_mul(oh).expect("q8::stem_u8: n * oh overflow");
    let band = (total_rows / (2 * threads).max(1)).max(4);
    let bands = total_rows.div_ceil(band);
    let fast_k3s2p1 = k == 3 && s == 2 && p == 1;
    let run_band = |bi: usize| {
        let (r0, r1) = (bi * band, ((bi + 1) * band).min(total_rows));
        let (mut acc, mut qw, mut fv) = ([[0; NR]; MR], [0u32; NR], [[0f32; NR]; MR]);
        let mut run_portable = |row_ptrs: &[*const u32], img: usize, oy: usize| {
            run_stem_row_portable(
                kern,
                stem,
                row_ptrs,
                (img, oy, ow, ohw),
                is_u8,
                group_out,
                (qptr, fptr),
                (&mut acc, &mut qw, &mut fv),
            );
        };
        if fast_k3s2p1 {
            let mut ev_buf: smallvec::SmallVec<[u32; 3 * 512]> = smallvec::smallvec![0u32; 3 * strip_w];
            let mut od_buf: smallvec::SmallVec<[u32; 3 * 513]> = smallvec::smallvec![0u32; 3 * (strip_w + 1)];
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
                    for ky in 0..3 {
                        fill_slot(evens[ky], odds[ky], img, (2 * oy + ky) as isize - 1);
                    }
                }
                (prev_img, prev_oy) = (img, oy);
                for (ky, &sl) in ord.iter().enumerate() {
                    let (od_ptr, ev_ptr) = (odds[sl].as_ptr(), evens[sl].as_ptr());
                    // SAFETY: `odds[sl]` has `strip_w + 1` words (`od_ptr.add(1)` has `strip_w`).
                    (row_ptrs[3 * ky], row_ptrs[3 * ky + 1], row_ptrs[3 * ky + 2]) =
                        (od_ptr, ev_ptr, unsafe { od_ptr.add(1) });
                }
                #[cfg(target_arch = "x86_64")]
                if let Some(isa) = fused_isa {
                    let args = super::fused::StemRowArgs {
                        a: &stem.a,
                        corr: None,
                        scale: &stem.scale,
                        bias: &stem.bias,
                        og,
                        ow,
                        ohw,
                        img,
                        oy,
                        silu: stem.silu,
                        is_u8,
                        row_ptrs: &row_ptrs,
                        group_out,
                        qptr: qptr.0,
                        fptr: fptr.0,
                    };
                    // SAFETY: `isa` matches `active_isa()`; row `oy` of `img` is disjointly owned by this band.
                    unsafe { super::fused::run_stem_row(isa, &args) };
                    continue;
                }
                run_portable(&row_ptrs, img, oy);
            }
            return;
        }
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
            run_portable(&row_ptrs, img, oy);
        }
    };
    if bands <= 1 || threads <= 1 {
        (0..bands).for_each(run_band)
    } else {
        crate::cpu::par_for(bands, &run_band)
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::q8::{C4, Grid, SLACK, alloc, conv, recycle};
    use crate::rng::Rng;

    #[test]
    fn pack_f32_to_spd12_c4_matches_scalar_bit_exact() {
        let mut rng = Rng::seed(0x5BD1_2001);
        for &(n, h, w) in &[
            (1usize, 2usize, 2usize),
            (1, 4, 6),
            (1, 4, 14),
            (1, 6, 16),
            (2, 4, 18),
            (1, 10, 34),
            (2, 8, 64),
            (1, 6, 320),
        ] {
            let (oh, ow, hw) = (h / 2, w / 2, h * w);
            let ohw = oh * ow;
            let mut x: Vec<f32> = (0..n * 3 * hw).map(|_| rng.uniform(-0.15, 1.15)).collect();
            if x.len() >= 12 {
                (x[0], x[1], x[2], x[3]) = (f32::NAN, 0.5 / 255.0, 1.5 / 255.0, 254.5 / 255.0);
            }
            let mut got = vec![0u32; n * 3 * ohw];
            pack_f32_to_spd12_c4(&x, n, h, w, &mut got);
            let mut want = vec![0u32; n * 3 * ohw];
            for img in 0..n {
                let base = img * 3 * hw;
                let dst = &mut want[img * 3 * ohw..(img + 1) * 3 * ohw];
                let (g0, rest) = dst.split_at_mut(ohw);
                let (g1, g2) = rest.split_at_mut(ohw);
                for oy in 0..oh {
                    let (e, o) = ((2 * oy) * w, (2 * oy + 1) * w);
                    for ox in 0..ow {
                        let (x0, x1, idx) = (2 * ox, 2 * ox + 1, oy * ow + ox);
                        g0[idx] = u32::from_le_bytes([
                            f32_to_pixel_u8(x[base + e + x0]),
                            f32_to_pixel_u8(x[base + hw + e + x0]),
                            f32_to_pixel_u8(x[base + 2 * hw + e + x0]),
                            f32_to_pixel_u8(x[base + e + x1]),
                        ]);
                        g1[idx] = u32::from_le_bytes([
                            f32_to_pixel_u8(x[base + hw + e + x1]),
                            f32_to_pixel_u8(x[base + 2 * hw + e + x1]),
                            f32_to_pixel_u8(x[base + o + x0]),
                            f32_to_pixel_u8(x[base + hw + o + x0]),
                        ]);
                        g2[idx] = u32::from_le_bytes([
                            f32_to_pixel_u8(x[base + 2 * hw + o + x0]),
                            f32_to_pixel_u8(x[base + o + x1]),
                            f32_to_pixel_u8(x[base + hw + o + x1]),
                            f32_to_pixel_u8(x[base + 2 * hw + o + x1]),
                        ]);
                    }
                }
            }
            assert_eq!(got, want, "pack_f32_to_spd12_c4 mismatch for ({n}, {h}, {w})");
        }
    }

    #[test]
    fn stem_spd12_u8_matches_pack_plus_conv_bit_exact() {
        let mut rng = Rng::seed(0x5BD1_2002);
        let pixel_grids = [Grid { scale: PIXEL_SCALE, zero: 0 }; 12];
        let out_grid = Grid::from_range(-1.5, 4.5);
        for &(n, oh, ow, o, silu) in &[
            (1usize, 3usize, 1usize, 8usize, true),
            (1, 3, 7, 8, false),
            (1, 3, 8, 12, true),
            (1, 3, 9, 12, false),
            (1, 3, 15, 16, true),
            (1, 3, 16, 16, true),
            (1, 3, 23, 20, true),
            (1, 3, 24, 16, false),
            (1, 3, 25, 16, true),
            (2, 4, 49, 16, true),
            (1, 6, 160, 16, true),
            (1, 4, 320, 12, true),
        ] {
            let (h, w) = (2 * oh, 2 * ow);
            let (hw, ohw) = (h * w, oh * ow);
            let x_rgb0: Vec<u32> = (0..n * hw)
                .map(|_| {
                    let r = rng.next_u64();
                    u32::from_le_bytes([(r >> 8) as u8, (r >> 16) as u8, (r >> 24) as u8, 0])
                })
                .collect();
            let wt: Vec<f32> = (0..o * 12).map(|_| rng.uniform(-0.6, 0.6)).collect();
            let bias: Vec<f32> = (0..o).map(|_| rng.uniform(-0.4, 0.4)).collect();
            let cv = QConv::new(&wt, &bias, (o, 12, 1), 1, 0, silu, &pixel_grids);

            // Reference: pack `x_rgb0` into `[n, 3, oh, ow]` C4 words, then run `q8::conv`.
            let mut spd = vec![0u32; n * 3 * ohw + SLACK];
            for img in 0..n {
                let src = &x_rgb0[img * hw..(img + 1) * hw];
                let dst = &mut spd[img * 3 * ohw..(img + 1) * 3 * ohw];
                let (g0, rest) = dst.split_at_mut(ohw);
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
            let spd_view = C4 { data: &spd, offset: 0, img_stride: 3 * ohw, c: 12, zero: 0 };

            // Check `QOut::U8`.
            let (mut got_u8, mut want_u8) = (alloc(n, o, ohw), alloc(n, o, ohw));
            stem_spd12_u8(&x_rgb0, n, h, w, &cv, QOut::U8 { data: &mut got_u8, grid: out_grid });
            conv(&[spd_view], n, oh, ow, &cv, None, QOut::U8 { data: &mut want_u8, grid: out_grid });
            assert_eq!(
                &got_u8[..n * (o / 4) * ohw],
                &want_u8[..n * (o / 4) * ohw],
                "stem_spd12_u8 U8 mismatch n={n} {oh}x{ow} o={o} silu={silu}"
            );
            recycle(got_u8);
            recycle(want_u8);

            // Check `QOut::U8PerChannel`.
            let pc_grids: Vec<Grid> =
                (0..o).map(|i| Grid::from_range(-1.2 - 0.05 * i as f32, 3.0 + 0.1 * i as f32)).collect();
            let (mut got_pc, mut want_pc) = (alloc(n, o, ohw), alloc(n, o, ohw));
            stem_spd12_u8(&x_rgb0, n, h, w, &cv, QOut::U8PerChannel { data: &mut got_pc, grids: &pc_grids });
            conv(
                &[spd_view],
                n,
                oh,
                ow,
                &cv,
                None,
                QOut::U8PerChannel { data: &mut want_pc, grids: &pc_grids },
            );
            assert_eq!(
                &got_pc[..n * (o / 4) * ohw],
                &want_pc[..n * (o / 4) * ohw],
                "stem_spd12_u8 U8PerChannel mismatch n={n} {oh}x{ow} o={o} silu={silu}"
            );
            recycle(got_pc);
            recycle(want_pc);

            // Check `QOut::F32`.
            let (mut got_f, mut want_f) = (vec![0.0f32; n * o * ohw], vec![0.0f32; n * o * ohw]);
            stem_spd12_u8(&x_rgb0, n, h, w, &cv, QOut::F32 { data: &mut got_f });
            conv(&[spd_view], n, oh, ow, &cv, None, QOut::F32 { data: &mut want_f });
            for (i, (&g, &w_v)) in got_f.iter().zip(&want_f).enumerate() {
                assert_eq!(g.to_bits(), w_v.to_bits(), "stem_spd12_u8 F32 bit mismatch at {i}");
            }
        }
    }
}
