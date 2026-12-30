//! RGBA preprocessing kernels for the browser: SIMD128-accelerated RGBA→RGB stripping, direct RGBA→planar-`f32`
//! letterboxing and RGBA→RGB fitting ([`fit`], bit-exact with `folo_data::Letterbox`) over an integer box prefilter
//! ([`box_filter`]), and opaque RGBA packing of RGB and planar `[-1, 1]` frames.
//!
//! When compiled for `wasm32` with `-C target-feature=+simd128` (as `scripts/build-wasm.sh` does), the hot
//! loops run on 128-bit WASM SIMD instructions (`core::arch::wasm32`). Elsewhere a portable scalar fallback
//! computes the exact same bytes and floats.

mod box_filter;
mod fit;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm_simd;

use folo_vision::TileRect;

pub(crate) use fit::{fit_rgba_to_rgb, letterbox_rgba_planar_f32_with_scratch};

/// Reusable scratch buffers for zero-allocation repeated RGBA frame preprocessing, tile cropping, and
/// horizontal flipping on [`crate::Detector`] and [`crate::OmniRuntime`].
#[derive(Default)]
pub(crate) struct RgbaScratch {
    v_row: Vec<u32>,
    box_sums: Vec<u16>,
    box_out: Vec<u8>,
    pub(crate) rgb: Vec<u8>,
    pub(crate) rgba_work: Vec<u8>,
}

/// Dispatch to `wasm_simd` on `wasm32 + simd128`, or run the portable scalar fallback elsewhere.
macro_rules! simd128_or_scalar {
    ($simd:expr, $scalar:expr) => {{
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        // SAFETY: caller validated all slice lengths and index bounds above.
        unsafe {
            $simd;
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            $scalar
        }
    }};
}
use simd128_or_scalar;

fn check_rgba_len(rgba: &[u8], width: u32, height: u32, ctx: &str) -> (usize, usize, usize) {
    let (w, h) = (width as usize, height as usize);
    let expected = w.checked_mul(h).and_then(|n| n.checked_mul(4)).expect("RGBA image size overflow");
    assert_eq!(rgba.len(), expected, "{ctx}: RGBA buffer length mismatch");
    (w, h, expected)
}

/// Crop `rect` from an RGBA image (`width * height * 4` bytes) into reusable `dst` (`rect.width * rect.height * 4`
/// bytes) using contiguous row copies.
///
/// # Panics
/// If `rgba.len() != width * height * 4` or `rect` is empty / out of bounds.
pub(crate) fn crop_rgba_tile(rgba: &[u8], width: u32, height: u32, rect: TileRect, dst: &mut Vec<u8>) {
    let (w, _, _) = check_rgba_len(rgba, width, height, "crop_rgba_tile");
    assert!(
        rect.width > 0
            && rect.height > 0
            && rect.x.checked_add(rect.width).is_some_and(|e| e <= width)
            && rect.y.checked_add(rect.height).is_some_and(|e| e <= height),
        "crop_rgba_tile: tile {rect:?} out of bounds for {width}x{height}"
    );
    let (dst_row, src_stride, x_off) = (rect.width as usize * 4, w * 4, rect.x as usize * 4);
    dst.resize(dst_row.checked_mul(rect.height as usize).expect("tile RGBA size overflow"), 0);
    for row in 0..rect.height as usize {
        let src_start = (rect.y as usize + row) * src_stride + x_off;
        let dst_start = row * dst_row;
        dst[dst_start..dst_start + dst_row].copy_from_slice(&rgba[src_start..src_start + dst_row]);
    }
}

/// Horizontally mirror an RGBA image (`width * height * 4` bytes) into reusable `dst`, matching
/// `folo_data::Image::oriented(2)` on the RGB channels.
///
/// # Panics
/// If `rgba.len() != width * height * 4`.
pub(crate) fn flip_rgba_h(rgba: &[u8], width: u32, height: u32, dst: &mut Vec<u8>) {
    let (w, h, expected) = check_rgba_len(rgba, width, height, "flip_rgba_h");
    dst.resize(expected, 0);
    if h == 0 || w == 0 {
        return;
    }
    let stride = w * 4;
    for y in 0..h {
        let src_row = &rgba[y * stride..(y + 1) * stride];
        let dst_row = &mut dst[y * stride..(y + 1) * stride];
        simd128_or_scalar!(wasm_simd::flip_rgba_row_simd128(src_row, dst_row, w), {
            for (dst_px, src_px) in
                dst_row.as_chunks_mut::<4>().0.iter_mut().zip(src_row.as_chunks::<4>().0.iter().rev())
            {
                *dst_px = *src_px;
            }
        });
    }
}

/// Strip alpha from `rgba` (`4 * n` bytes) into `out` (`3 * n` bytes).
///
/// # Panics
/// If `rgba.len()` is not a multiple of 4 or `out.len() != rgba.len() / 4 * 3`.
pub(crate) fn rgba_to_rgb(rgba: &[u8], out: &mut [u8]) {
    assert_eq!(rgba.len() % 4, 0, "rgba_to_rgb: input length must be a multiple of 4");
    let n = rgba.len() / 4;
    assert_eq!(out.len(), n * 3, "rgba_to_rgb: output length must be 3 * pixels");
    simd128_or_scalar!(wasm_simd::rgba_to_rgb_simd128(rgba, out, n), {
        for (dst, src) in out.as_chunks_mut::<3>().0.iter_mut().zip(rgba.as_chunks::<4>().0) {
            dst.copy_from_slice(&src[..3]);
        }
    });
}

/// Pack interleaved RGB (`3 * n` bytes) into opaque RGBA (`[R, G, B, 255]`).
///
/// # Panics
/// If `rgb.len()` is not a multiple of 3.
pub(crate) fn rgb_to_rgba(rgb: &[u8]) -> Vec<u8> {
    let n = rgb.len() / 3;
    assert_eq!(rgb.len(), n * 3, "rgb_to_rgba: input length must be a multiple of 3");
    let mut out = vec![0u8; n.checked_mul(4).expect("RGBA image size overflow")];
    simd128_or_scalar!(wasm_simd::rgb_to_rgba_simd128(rgb, &mut out, n), rgb_to_rgba_scalar(rgb, &mut out));
    out
}

fn rgb_to_rgba_scalar(rgb: &[u8], out: &mut [u8]) {
    for (dst, src) in out.as_chunks_mut::<4>().0.iter_mut().zip(rgb.as_chunks::<3>().0) {
        *dst = [src[0], src[1], src[2], 255];
    }
}

/// Convert planar `[3, H, W]` `f32` pixels in `[-1.0, 1.0]` to tight RGBA `[R, G, B, 255]` bytes, matching
/// `folo_world::codec::neg_one_planar_to_rgba` (and so `neg_one_tensor_to_image`) bit for bit: values are clamped
/// and non-finite ones become 0.
pub(crate) fn neg_one_planar_to_rgba(planar: &[f32], width: u32, height: u32) -> folo_world::Result<Vec<u8>> {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(plane) = (width as usize).checked_mul(height as usize)
        && plane.checked_mul(3) == Some(planar.len())
        && let Some(bytes) = plane.checked_mul(4)
    {
        let (r, rest) = planar.split_at(plane);
        let (g, b) = rest.split_at(plane);
        let mut rgba = vec![0u8; bytes];
        // SAFETY: the planes hold `plane` values each and `rgba` holds `4 * plane` bytes.
        let done = unsafe { wasm_simd::neg_one_planar_to_rgba_simd128(r, g, b, &mut rgba) };
        // The last `plane % 4` pixels go through the scalar converter as a frame of their own.
        let n = plane - done;
        if n > 0 {
            let tail: Vec<f32> = [r, g, b].iter().flat_map(|p| p[done..].iter().copied()).collect();
            rgba[done * 4..].copy_from_slice(&folo_world::codec::neg_one_planar_to_rgba(&tail, n as u32, 1)?);
        }
        return Ok(rgba);
    }
    folo_world::codec::neg_one_planar_to_rgba(planar, width, height)
}

#[cfg(test)]
mod tests {
    use super::*;
    use folo_data::resize::resize_plan;
    use folo_data::world::{ResizeMode, resize_frame};
    use folo_data::{Image, Letterbox, LetterboxOptions, PAD_VALUE};

    fn pattern_rgba(w: u32, h: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                out.push(((x.wrapping_mul(37) ^ y.wrapping_mul(73)) & 0xff) as u8);
                out.push(((x.wrapping_mul(113) + y.wrapping_mul(19)) & 0xff) as u8);
                out.push(((x.wrapping_mul(7) + y.wrapping_mul(211)) & 0xff) as u8);
                out.push(((x + y * 5) & 0xff) as u8);
            }
        }
        out
    }

    fn rgb_vec(rgba: &[u8]) -> Vec<u8> {
        let mut out = vec![0u8; rgba.len() / 4 * 3];
        rgba_to_rgb(rgba, &mut out);
        out
    }

    fn run_letterbox(rgba: &[u8], w: u32, h: u32, lb: &Letterbox, scratch: &mut RgbaScratch) -> Vec<f32> {
        let mut out = vec![0.0f32; 3 * lb.out[0] as usize * lb.out[1] as usize];
        letterbox_rgba_planar_f32_with_scratch(rgba, w, h, lb, PAD_VALUE, 1.0 / 255.0, &mut out, scratch);
        out
    }

    #[test]
    fn rgba_to_rgb_matches_scalar_across_lengths() {
        for n in [0usize, 1, 2, 3, 4, 15, 16, 17, 31, 32, 33, 67] {
            let rgba: Vec<u8> = (0..n * 4).map(|i| (i * 29 + 7) as u8).collect();
            let got = rgb_vec(&rgba);
            let want: Vec<u8> = rgba.as_chunks::<4>().0.iter().flat_map(|p| [p[0], p[1], p[2]]).collect();
            assert_eq!(got, want, "n={n}");
        }
    }

    #[test]
    fn letterbox_rgba_matches_folo_data_bit_exact() {
        let lb_for = |w, h, imgsz, rect: bool| {
            Letterbox::compute(
                w,
                h,
                imgsz,
                imgsz,
                &LetterboxOptions { stride: rect.then_some(32), ..Default::default() },
            )
        };
        let cases = [
            // Identity, upscaling, mild downscaling, heavy downscaling (box prefilter), extreme aspect, tiny 1x1,
            // exact 2x, 3x and 5x reductions (box filter alone), 4x with a partial last block
            (64u32, 64u32, 64u32, true),
            (37, 29, 128, true),
            (199, 131, 128, true),
            (321, 217, 96, true),
            (321, 217, 96, false),
            (403, 299, 96, true),
            (515, 387, 96, false),
            (192, 9, 96, true),
            (9, 192, 96, true),
            (1, 1, 32, true),
            (192, 108, 96, true),
            (288, 165, 96, false),
            (480, 270, 96, true),
            (387, 257, 96, true),
        ];
        // Verify the two single-axis cases truly exercise `[2, 1]` and `[1, 2]` box prefiltering.
        let lb_x = lb_for(192, 9, 96, true);
        assert_eq!(resize_plan(192, 9, lb_x.resized[0], lb_x.resized[1]).prefilter, [2, 1]);
        let lb_y = lb_for(9, 192, 96, true);
        assert_eq!(resize_plan(9, 192, lb_y.resized[0], lb_y.resized[1]).prefilter, [1, 2]);
        for (w, h, imgsz, rect) in cases {
            let rgba = pattern_rgba(w, h);
            let img = Image { width: w, height: h, data: rgb_vec(&rgba) };
            let lb = lb_for(w, h, imgsz, rect);
            let mut want = vec![0.0f32; 3 * lb.out[0] as usize * lb.out[1] as usize];
            lb.apply_planar_f32(&img, PAD_VALUE, 1.0 / 255.0, &mut want);
            let got = run_letterbox(&rgba, w, h, &lb, &mut RgbaScratch::default());
            assert_eq!(
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "mismatch for {w}x{h} -> imgsz={imgsz} rect={rect}"
            );
            let rgb = fit_rgba_to_rgb(&rgba, w, h, &lb, PAD_VALUE, &mut RgbaScratch::default());
            assert_eq!(rgb, lb.apply(&img, PAD_VALUE), "RGB fit of {w}x{h} -> imgsz={imgsz} rect={rect}");
        }
    }

    #[test]
    fn rgba_stretch_matches_folo_data_resize_across_reused_scratch() {
        // One scratch across growing and shrinking frames: stale bytes from a larger frame must never show.
        let mut scratch = RgbaScratch::default();
        for (w, h, tw, th) in [
            (320u32, 180u32, 64u32, 64u32),
            (33, 17, 64, 64),
            (128, 192, 64, 64),
            (64, 640, 64, 64),
            (640, 9, 64, 3),
            (65, 63, 64, 64),
            (64, 64, 64, 64),
            (301, 203, 31, 17),
            (1, 1, 5, 3),
        ] {
            let rgba = pattern_rgba(w, h);
            let img = Image { width: w, height: h, data: rgb_vec(&rgba) };
            let lb =
                Letterbox { orig: [w, h], resized: [tw, th], out: [tw, th], ..Letterbox::identity(w, h) };
            let got = fit_rgba_to_rgb(&rgba, w, h, &lb, PAD_VALUE, &mut scratch);
            assert_eq!(got, resize_frame(&img, [tw, th], ResizeMode::Stretch), "{w}x{h} -> {tw}x{th}");
        }
    }

    #[test]
    fn frame_packing_is_opaque_clamped_and_zeroes_non_finite_values() {
        for n in [0usize, 1, 5, 15, 16, 17, 33] {
            let rgb: Vec<u8> = (0..n * 3).map(|i| (i * 31 + 5) as u8).collect();
            let want: Vec<u8> = rgb.as_chunks::<3>().0.iter().flat_map(|p| [p[0], p[1], p[2], 255]).collect();
            assert_eq!(rgb_to_rgba(&rgb), want, "n={n}");
        }
        // Every quantisation boundary, one ULP either side, out-of-range values and both zeroes.
        let mut vals: Vec<f32> = (0..=256)
            .map(|k| ((k as f32 - 0.5) / 255.0) * 2.0 - 1.0)
            .flat_map(|v| [v, v.next_up(), v.next_down()])
            .collect();
        vals.extend([
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.0,
            0.0,
            1e30,
            -1e30,
            1.0,
            -1.0,
            f32::MIN_POSITIVE,
        ]);
        for (w, h) in [(vals.len() as u32, 1u32), (5, 3), (1, 1), (4, 2), (0, 0)] {
            let plane = (w * h) as usize;
            let planar: Vec<f32> =
                (0..plane * 3).map(|i| vals[(i * 7 + i / plane.max(1)) % vals.len()]).collect();
            let got = neg_one_planar_to_rgba(&planar, w, h).unwrap();
            assert_eq!(got, folo_world::codec::neg_one_planar_to_rgba(&planar, w, h).unwrap(), "{w}x{h}");
            assert!(got.as_chunks::<4>().0.iter().all(|p| p[3] == 255));
        }
        assert_eq!(neg_one_planar_to_rgba(&[f32::NAN, 1.0, -9.0], 1, 1).unwrap(), [0, 255, 0, 255]);
        // Wrong lengths, including a size that wraps a 32-bit `usize`, stay errors.
        for (w, h) in [(2u32, 1u32), (65_536, 65_536), (u32::MAX, u32::MAX)] {
            assert!(neg_one_planar_to_rgba(&[0.0; 3], w, h).is_err());
        }
    }

    #[test]
    fn letterbox_scratch_reuses_allocations_and_matches_exact_bits() {
        let (w, h) = (321u32, 217u32);
        let rgba = pattern_rgba(w, h);
        let lb =
            Letterbox::compute(w, h, 96, 96, &LetterboxOptions { stride: Some(32), ..Default::default() });
        let mut scratch = RgbaScratch::default();
        let first = run_letterbox(&rgba, w, h, &lb, &mut scratch);
        let ptrs_before = (scratch.v_row.as_ptr(), scratch.box_sums.as_ptr(), scratch.box_out.as_ptr());
        assert!(!scratch.v_row.is_empty() && !scratch.box_sums.is_empty() && !scratch.box_out.is_empty());
        let second = run_letterbox(&rgba, w, h, &lb, &mut scratch);
        assert_eq!(
            ptrs_before,
            (scratch.v_row.as_ptr(), scratch.box_sums.as_ptr(), scratch.box_out.as_ptr()),
            "repeated frames must reuse scratch buffers without reallocating"
        );
        assert_eq!(first, second);
    }

    #[test]
    fn crop_and_flip_rgba_match_folo_vision_and_data() {
        let (w, h) = (37u32, 23u32);
        let rgba = pattern_rgba(w, h);
        let img = Image { width: w, height: h, data: rgb_vec(&rgba) };

        // Tile crop parity + scratch reuse
        let rect = TileRect { x: 5, y: 3, width: 17, height: 11 };
        let mut tile_buf = Vec::new();
        crop_rgba_tile(&rgba, w, h, rect, &mut tile_buf);
        let ptr_before = tile_buf.as_ptr();
        crop_rgba_tile(&rgba, w, h, rect, &mut tile_buf);
        assert_eq!(tile_buf.as_ptr(), ptr_before, "tile scratch must not reallocate");
        assert_eq!(rgb_vec(&tile_buf), folo_vision::tile::crop_tile(&img, rect).unwrap().data);

        // Horizontal flip parity across non-multiple-of-4 widths + scratch reuse
        let mut flip_buf = Vec::new();
        for fw in [37u32, 19, 16, 5, 4, 3, 1] {
            let src = pattern_rgba(fw, 7);
            let want_flip = Image { width: fw, height: 7, data: rgb_vec(&src) }.oriented(2);
            flip_rgba_h(&src, fw, 7, &mut flip_buf);
            let ptr_before = flip_buf.as_ptr();
            flip_rgba_h(&src, fw, 7, &mut flip_buf);
            assert_eq!(flip_buf.as_ptr(), ptr_before, "flip scratch must not reallocate at width={fw}");
            assert_eq!(rgb_vec(&flip_buf), want_flip.data, "flip mismatch at width={fw}");
        }
    }
}
