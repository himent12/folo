//! Bit-exact AVX2 SIMD kernels and scalar fallbacks for `folo-data`.
//!
//! Every kernel here matches the scalar reference bit for bit (all `u8` bytes and all IEEE-754 `f32` bits), verified
//! by unit tests and `tests/golden.rs`. On x86_64 CPUs with AVX2, runtime feature detection (`OnceLock`) dispatches to
//! the AVX2 path; everywhere else (ARM, WASM, older x86) the scalar fallback runs.

pub(crate) mod bilinear;
pub(crate) mod box_filter;
#[cfg(target_arch = "x86_64")]
pub(crate) mod box_inference;
pub(crate) mod hsv;
pub(crate) mod planar;
#[cfg(test)]
mod tests;

/// A single image's planar `[3, H, W]` destination buffer, either `u8` or `f32` (`v as f32 / 255.0`).
pub(crate) enum PlanarDst<'a> {
    U8 { r: &'a mut [u8], g: &'a mut [u8], b: &'a mut [u8] },
    F32Div255 { r: &'a mut [f32], g: &'a mut [f32], b: &'a mut [f32] },
}

#[inline]
pub(crate) fn split_planes<T>(buf: &mut [T], plane: usize) -> (&mut [T], &mut [T], &mut [T]) {
    assert_eq!(buf.len(), plane.checked_mul(3).expect("plane size overflow"));
    let (r, rest) = buf.split_at_mut(plane);
    let (g, b) = rest.split_at_mut(plane);
    (r, g, b)
}

impl<'a> PlanarDst<'a> {
    #[inline]
    pub(crate) fn from_u8(buf: &'a mut [u8], plane: usize) -> Self {
        let (r, g, b) = split_planes(buf, plane);
        PlanarDst::U8 { r, g, b }
    }

    #[inline]
    pub(crate) fn from_f32_div255(buf: &'a mut [f32], plane: usize) -> Self {
        let (r, g, b) = split_planes(buf, plane);
        PlanarDst::F32Div255 { r, g, b }
    }

    /// The same planes, borrowed again.
    pub(crate) fn reborrow(&mut self) -> PlanarDst<'_> {
        match self {
            PlanarDst::U8 { r, g, b } => PlanarDst::U8 { r, g, b },
            PlanarDst::F32Div255 { r, g, b } => PlanarDst::F32Div255 { r, g, b },
        }
    }

    /// The same planes with red and blue exchanged.
    pub(crate) fn swapped(&mut self) -> PlanarDst<'_> {
        match self {
            PlanarDst::U8 { r, g, b } => PlanarDst::U8 { r: b, g, b: r },
            PlanarDst::F32Div255 { r, g, b } => PlanarDst::F32Div255 { r: b, g, b: r },
        }
    }

    #[inline]
    pub(crate) fn row_slices(&mut self, y: usize, width: usize) -> PlanarRow<'_> {
        let rng = y * width..(y + 1) * width;
        match self {
            PlanarDst::U8 { r, g, b } => {
                PlanarRow::U8 { r: &mut r[rng.clone()], g: &mut g[rng.clone()], b: &mut b[rng] }
            }
            PlanarDst::F32Div255 { r, g, b } => {
                PlanarRow::F32Div255 { r: &mut r[rng.clone()], g: &mut g[rng.clone()], b: &mut b[rng] }
            }
        }
    }

    #[inline]
    pub(crate) fn rows(&self, width: usize) -> usize {
        match self {
            PlanarDst::U8 { r, .. } => r.len() / width,
            PlanarDst::F32Div255 { r, .. } => r.len() / width,
        }
    }
}

/// One destination row (`width` pixels) across the three planar channels.
pub(crate) enum PlanarRow<'a> {
    U8 { r: &'a mut [u8], g: &'a mut [u8], b: &'a mut [u8] },
    F32Div255 { r: &'a mut [f32], g: &'a mut [f32], b: &'a mut [f32] },
}

impl PlanarRow<'_> {
    #[inline]
    pub(crate) fn assert_len(&self, w: usize) {
        match self {
            PlanarRow::U8 { r, g, b } => assert!(r.len() == w && g.len() == w && b.len() == w),
            PlanarRow::F32Div255 { r, g, b } => assert!(r.len() == w && g.len() == w && b.len() == w),
        }
    }

    #[inline]
    pub(crate) fn slice_mut(&mut self, rng: std::ops::Range<usize>) -> PlanarRow<'_> {
        match self {
            PlanarRow::U8 { r, g, b } => {
                PlanarRow::U8 { r: &mut r[rng.clone()], g: &mut g[rng.clone()], b: &mut b[rng] }
            }
            PlanarRow::F32Div255 { r, g, b } => {
                PlanarRow::F32Div255 { r: &mut r[rng.clone()], g: &mut g[rng.clone()], b: &mut b[rng] }
            }
        }
    }

    /// Fills columns `[lo .. hi)` with one RGB colour (`u8` or `v as f32 / 255.0`).
    #[inline]
    pub(crate) fn fill_range(&mut self, lo: usize, hi: usize, rgb: [u8; 3]) {
        if lo >= hi {
            return;
        }
        match self {
            PlanarRow::U8 { r, g, b } => {
                r[lo..hi].fill(rgb[0]);
                g[lo..hi].fill(rgb[1]);
                b[lo..hi].fill(rgb[2]);
            }
            PlanarRow::F32Div255 { r, g, b } => {
                r[lo..hi].fill(DIV255_LUT[rgb[0] as usize]);
                g[lo..hi].fill(DIV255_LUT[rgb[1] as usize]);
                b[lo..hi].fill(DIV255_LUT[rgb[2] as usize]);
            }
        }
    }
}

/// Bytes of a `width x height` RGB image.
///
/// # Panics
/// If they overflow the address space.
#[inline]
pub(crate) fn rgb_len(width: usize, height: usize) -> usize {
    width.checked_mul(height).and_then(|n| n.checked_mul(3)).expect("image dimensions overflow")
}

/// Verifies `img.data` holds at least `img.width * img.height * 3` bytes.
#[inline]
pub(crate) fn assert_image_data(img: &crate::image::Image) {
    let need = rgb_len(img.width as usize, img.height as usize);
    assert!(
        img.data.len() >= need,
        "image buffer has {} bytes, expected at least {}x{}x3 ({need})",
        img.data.len(),
        img.width,
        img.height
    );
}

fn par_band_chunks<T: Send>(
    r: &mut [T],
    g: &mut [T],
    b: &mut [T],
    width: usize,
    bytes_per_px: usize,
    f: impl Fn(usize, &mut [T], &mut [T], &mut [T]) + Sync,
) {
    use rayon::prelude::*;
    let rows_per_band = (64 * 1024 / (bytes_per_px * width)).max(1);
    let n = rows_per_band * width;
    r.par_chunks_mut(n)
        .zip(g.par_chunks_mut(n))
        .zip(b.par_chunks_mut(n))
        .enumerate()
        .for_each(|(t, ((r, g), b))| f(t * rows_per_band, r, g, b));
}

/// Splits a [`PlanarDst`] into row bands (parallel with rayon when worthwhile and not in `par::serial`).
pub(crate) fn for_planar_bands<F>(dst: &mut PlanarDst<'_>, width: usize, height: usize, f: F)
where
    F: Fn(usize, &mut PlanarDst<'_>) + Sync,
{
    if width == 0 || height == 0 {
        return;
    }
    if crate::par::is_serial() || width * height * 3 < 64 * 1024 {
        f(0, dst);
        return;
    }
    match dst {
        PlanarDst::U8 { r, g, b } => {
            par_band_chunks(r, g, b, width, 3, |y0, r, g, b| f(y0, &mut PlanarDst::U8 { r, g, b }));
        }
        PlanarDst::F32Div255 { r, g, b } => {
            par_band_chunks(r, g, b, width, 12, |y0, r, g, b| f(y0, &mut PlanarDst::F32Div255 { r, g, b }));
        }
    }
}

/// Exact IEEE-754 `i as f32 / 255.0` lookup table for division-free scalar planar `f32` conversion.
pub(crate) const DIV255_LUT: [f32; 256] = {
    let mut t = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        t[i] = i as f32 / 255.0;
        i += 1;
    }
    t
};

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;
    use std::sync::OnceLock;

    /// Exact two-term FMA reciprocal of `255.0` (`INV255_HI + INV255_LO ≈ 1/255` to ~48 bits, bit-exact for `0..=255`).
    pub(crate) const INV255_HI: f32 = f32::from_bits(0x3b80_8080);
    pub(crate) const INV255_LO: f32 = (1.0f64 / (255.0f64 * 16_777_216.0f64)) as f32;

    #[inline]
    pub(crate) fn has_avx2() -> bool {
        static AVX2: OnceLock<bool> = OnceLock::new();
        *AVX2.get_or_init(|| std::is_x86_feature_detected!("avx2"))
    }

    #[inline]
    pub(crate) fn has_avx2_fma() -> bool {
        static AVX2_FMA: OnceLock<bool> = OnceLock::new();
        *AVX2_FMA
            .get_or_init(|| std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"))
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn pack_16_i32_to_u8_avx2(lo: __m256i, hi: __m256i) -> __m128i {
        let u16s = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(lo, hi));
        _mm_packus_epi16(_mm256_castsi256_si128(u16s), _mm256_extracti128_si256::<1>(u16s))
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn mask_rgb0_to_rgb() -> __m128i {
        _mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1)
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn mask_rgb_to_rgb0() -> __m128i {
        _mm_setr_epi8(0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1)
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn mask_rev16() -> __m128i {
        _mm_setr_epi8(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0)
    }

    /// Expands 16 greyscale `u8` values in `v` into 48 interleaved `[l, l, l]` RGB bytes at `dst`.
    /// # Safety
    /// `dst` must point to at least 48 writable bytes and CPU must support AVX2.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn store_luma16_as_rgb_avx2(v: __m128i, dst: *mut u8) {
        let m0 = _mm_setr_epi8(0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5);
        let m1 = _mm_setr_epi8(5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10);
        let m2 = _mm_setr_epi8(10, 11, 11, 11, 12, 12, 12, 13, 13, 13, 14, 14, 14, 15, 15, 15);
        unsafe {
            _mm_storeu_si128(dst as *mut __m128i, _mm_shuffle_epi8(v, m0));
            _mm_storeu_si128(dst.add(16) as *mut __m128i, _mm_shuffle_epi8(v, m1));
            _mm_storeu_si128(dst.add(32) as *mut __m128i, _mm_shuffle_epi8(v, m2));
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    #[inline]
    pub(crate) unsafe fn div255_8_avx2_fma(f: __m256, vhi: __m256, vlo: __m256) -> __m256 {
        _mm256_fmadd_ps(f, vhi, _mm256_mul_ps(f, vlo))
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) use x86::*;
