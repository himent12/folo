//! Integer HSV colour jitter: lookup tables, the scalar reference and its bit-exact AVX2 + FMA counterpart.
//!
//! The kernel works on 32 planar pixels at a time in 16-bit lanes (`avx2.rs`). Interleaved rows pass through it in
//! chunks that stay in L1. CPUs without AVX2 and FMA, and other architectures, run [`HsvTables::apply_pixel`].

#[cfg(target_arch = "x86_64")]
mod avx2;

use super::PlanarRow;
use super::planar::{rgb_to_planar_f32_div255, rgb_to_planar_u8, u8_to_f32_div255};

/// Hue units per full circle (6 sectors of 256).
pub(crate) const HUE_CIRCLE: i32 = 6 * 256;

/// Compile-time rounded fixed-point reciprocals `round(2^16 / d)` for `d in 1..=255` (`RECIP[0] = 0`).
const RECIP: [u32; 256] = {
    let mut t = [0u32; 256];
    let mut d = 1usize;
    while d < 256 {
        t[d] = ((1u32 << 16) + d as u32 / 2) / d as u32;
        d += 1;
    }
    t
};

/// Precomputed integer HSV tables, built once per image.
pub(crate) struct HsvTables {
    pub shift: i32,
    pub slut: [u8; 256],
    pub vlut: [u8; 256],
    /// True when every saturation entry maps to `0`: every pixel becomes `[vlut[max(r, g, b)]; 3]`.
    pub zero_sat: bool,
    /// Saturation and value gains as single multiplies, when both fit.
    #[cfg(target_arch = "x86_64")]
    gains: Option<(avx2::Gain, avx2::Gain)>,
}

impl HsvTables {
    /// Builds HSV lookup tables, or `None` when the transform is the identity.
    pub(crate) fn new(hue_turns: f32, sat_gain: f32, val_gain: f32) -> Option<Self> {
        let shift = ((hue_turns * HUE_CIRCLE as f32).round() as i32).rem_euclid(HUE_CIRCLE);
        if shift == 0 && sat_gain == 1.0 && val_gain == 1.0 {
            return None;
        }
        let lut = |g: f32| std::array::from_fn(|i| (i as f32 * g).round().clamp(0.0, 255.0) as u8);
        let (slut, vlut) = (lut(sat_gain), lut(val_gain));
        let zero_sat = slut.iter().all(|&v| v == 0);
        #[cfg(target_arch = "x86_64")]
        let gains = avx2::Gain::fit(sat_gain, &slut).zip(avx2::Gain::fit(val_gain, &vlut));
        Some(HsvTables {
            shift,
            slut,
            vlut,
            zero_sat,
            #[cfg(target_arch = "x86_64")]
            gains,
        })
    }

    /// Whether both gains are single multiplies, so that the kernel looks nothing up.
    #[cfg(all(test, target_arch = "x86_64"))]
    pub(crate) fn is_fitted(&self) -> bool {
        self.gains.is_some()
    }

    /// Applies this HSV transform to one pixel (division-free scalar kernel, bit-exact over all 2^24 RGB triples).
    #[inline]
    pub(crate) fn apply_pixel(&self, px: [u8; 3]) -> [u8; 3] {
        let (r, g, b) = (px[0] as i32, px[1] as i32, px[2] as i32);
        let max = r.max(g).max(b);
        let v = self.vlut[max as usize] as i32;
        if self.zero_sat {
            return [v as u8; 3];
        }
        let delta = max - r.min(g).min(b);
        if delta == 0 {
            return [v as u8; 3];
        }
        let rd = RECIP[delta as usize] as i32;
        let mut h = if max == r {
            ((g - b) * rd) >> 8
        } else if max == g {
            512 + (((b - r) * rd) >> 8)
        } else {
            1024 + (((r - g) * rd) >> 8)
        } + self.shift;
        if h < 0 {
            h += HUE_CIRCLE;
        } else if h >= HUE_CIRCLE {
            h -= HUE_CIRCLE;
        }
        let s = self.slut[((delta * 255 * RECIP[max as usize] as i32 + (1 << 15)) >> 16).min(255) as usize]
            as i32;
        let (sector, frac) = (h >> 8, h & 255);
        let xp = v * (255 - s) + 128;
        let p = (xp + (xp >> 8)) >> 8;
        let sf = s * frac;
        let div65280 = |y: i32| {
            let a = (y + (255 * 128 + 256)) >> 8;
            (a + (a >> 8)) >> 8
        };
        let (q, t) = (div65280(v * (255 * 256 - sf)), div65280(v * (255 * 256 - ((s << 8) - sf))));
        let (r2, g2, b2) = match sector {
            0 => (v, t, p),
            1 => (q, v, p),
            2 => (p, v, t),
            3 => (p, q, v),
            4 => (t, p, v),
            _ => (v, p, q),
        };
        [r2 as u8, g2 as u8, b2 as u8]
    }
}

/// Applies HSV in place to one row of planar pixels.
#[inline]
pub(crate) fn hsv_planar_inplace(r: &mut [u8], g: &mut [u8], b: &mut [u8], t: &HsvTables) {
    assert!(g.len() == r.len() && b.len() == r.len());
    #[cfg(target_arch = "x86_64")]
    if super::has_avx2_fma() {
        // SAFETY: AVX2 and FMA are there and the planes are equally long.
        unsafe { avx2::hsv_planar_inplace(r, g, b, t) };
        return;
    }
    for ((r, g), b) in r.iter_mut().zip(g).zip(b) {
        [*r, *g, *b] = t.apply_pixel([*r, *g, *b]);
    }
}

/// Pixels that a row passes through the stack at a time.
const CHUNK: usize = 512;

/// Deinterleaves up to [`CHUNK`] pixels of `src` (mirrored if `flip_lr`) and applies HSV to them.
#[inline]
fn hsv_chunk<'b>(
    src: &[u8],
    t: &HsvTables,
    flip_lr: bool,
    buf: &'b mut [[u8; CHUNK]; 3],
) -> [&'b mut [u8]; 3] {
    let n = src.len() / 3;
    let [r, g, b] = buf.each_mut().map(|p| &mut p[..n]);
    rgb_to_planar_u8(src, r, g, b, flip_lr);
    hsv_planar_inplace(r, g, b, t);
    [r, g, b]
}

/// Applies HSV in place on one contiguous slice of interleaved RGB pixels (`pixels * 3` bytes).
#[inline]
pub(crate) fn hsv_row_inplace(row: &mut [u8], t: &HsvTables) {
    #[cfg(target_arch = "x86_64")]
    if super::has_avx2_fma() {
        let whole = row.len() / 3 * 3;
        let mut buf = [[0u8; CHUNK]; 3];
        for px in row[..whole].chunks_mut(CHUNK * 3) {
            let [r, g, b] = hsv_chunk(px, t, false, &mut buf);
            super::planar::planar_to_rgb(r, g, b, px);
        }
        return;
    }
    hsv_row_inplace_scalar(row, t);
}

/// [`hsv_row_inplace`] pixel by pixel: its reference, and what CPUs without AVX2 and FMA run.
#[inline]
pub(crate) fn hsv_row_inplace_scalar(row: &mut [u8], t: &HsvTables) {
    for px in row.as_chunks_mut::<3>().0.iter_mut() {
        *px = t.apply_pixel(*px);
    }
}

/// One interleaved RGB row to planar `u8` or `f32 / 255`, with optional HSV and mirroring.
pub(crate) fn rgb_row_to_planar_fused(
    src: &[u8],
    hsv: Option<&HsvTables>,
    flip_lr: bool,
    dst: &mut PlanarRow<'_>,
) {
    let w = src.len() / 3;
    assert_eq!(src.len(), w * 3);
    dst.assert_len(w);
    match (dst, hsv) {
        (PlanarRow::U8 { r, g, b }, _) => {
            rgb_to_planar_u8(src, r, g, b, flip_lr);
            if let Some(t) = hsv {
                hsv_planar_inplace(r, g, b, t);
            }
        }
        (PlanarRow::F32Div255 { r, g, b }, None) => rgb_to_planar_f32_div255(src, r, g, b, flip_lr),
        (PlanarRow::F32Div255 { r, g, b }, Some(t)) => {
            let mut buf = [[0u8; CHUNK]; 3];
            for (i, px) in src.chunks(CHUNK * 3).enumerate() {
                let (x, n) = (i * CHUNK, px.len() / 3);
                let at = if flip_lr { w - x - n } else { x };
                let planes = hsv_chunk(px, t, flip_lr, &mut buf);
                for (plane, out) in planes.into_iter().zip([&mut *r, &mut *g, &mut *b]) {
                    u8_to_f32_div255(plane, &mut out[at..at + n]);
                }
            }
        }
    }
}
