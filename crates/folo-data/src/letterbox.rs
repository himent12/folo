//! Letterbox resize: keep the aspect ratio, pad to the target size, and map boxes both ways exactly.

use crate::bbox::BBox;
use crate::image::{Image, Sample};
use crate::resize::RowResizer;
use crate::simd::PlanarDst;
use rayon::prelude::*;

/// The grey FOLO (and YOLO) pads with.
pub const PAD_VALUE: u8 = 114;

#[inline]
fn fill_3<T: Copy>(r: &mut [T], g: &mut [T], b: &mut [T], val: T) {
    r.fill(val);
    g.fill(val);
    b.fill(val);
}

crate::data_structs! {
    /// How [`letterbox`] fits an image into the target.
    @default [Copy] LetterboxOptions {
        pub scale_up: bool = true => "Allow enlarging images smaller than the target (default `true`).",
        pub stride: Option<u32> => "When set, the output is the smallest multiple of this stride that holds the resized image (minimal padding, \"rect\" inference) instead of exactly the target size.",
        pub center: bool = true => "Centre the image in the padded area (default `true`); otherwise it sits in the top-left corner.",
        pub pad_value: u8 = PAD_VALUE => "Padding grey level (default 114).",
    }
    /// The geometry of one letterbox operation, enough to map boxes forward and predictions back.
    ///
    /// A pixel coordinate `x` in the original image maps to `x * ratio[0] + pad[0]` in the output (and likewise for
    /// `y`). `ratio` is per axis because the resized size is rounded to whole pixels; it is exact for that rounding.
    [Copy] Letterbox {
        pub orig: [u32; 2] => "Original `[width, height]`.",
        pub resized: [u32; 2] => "Size of the resized image inside the output, `[width, height]`.",
        pub out: [u32; 2] => "Output `[width, height]`.",
        pub ratio: [f32; 2] => "Scale `[x, y]` from original to output pixels.",
        pub pad: [f32; 2] => "Offset `[left, top]` of the resized image in the output, in pixels.",
    }
}

impl Letterbox {
    /// Computes the geometry for fitting `orig_w x orig_h` into `target_w x target_h`.
    pub fn compute(orig_w: u32, orig_h: u32, target_w: u32, target_h: u32, opts: &LetterboxOptions) -> Self {
        assert!(orig_w > 0 && orig_h > 0 && target_w > 0 && target_h > 0, "letterbox of an empty size");
        let mut r = (target_w as f64 / orig_w as f64).min(target_h as f64 / orig_h as f64);
        if !opts.scale_up {
            r = r.min(1.0);
        }
        let rw = ((orig_w as f64 * r).round() as u32).clamp(1, target_w);
        let rh = ((orig_h as f64 * r).round() as u32).clamp(1, target_h);
        let (ow, oh) = match opts.stride {
            Some(s) if s > 0 => (rw.div_ceil(s) * s, rh.div_ceil(s) * s),
            _ => (target_w, target_h),
        };
        let (px, py) = if opts.center { ((ow - rw) / 2, (oh - rh) / 2) } else { (0, 0) };
        Letterbox {
            orig: [orig_w, orig_h],
            resized: [rw, rh],
            out: [ow, oh],
            ratio: [rw as f32 / orig_w as f32, rh as f32 / orig_h as f32],
            pad: [px as f32, py as f32],
        }
    }

    /// The identity geometry for an image that is already `width x height`.
    pub fn identity(width: u32, height: u32) -> Self {
        Letterbox {
            orig: [width, height],
            resized: [width, height],
            out: [width, height],
            ratio: [1.0, 1.0],
            pad: [0.0, 0.0],
        }
    }

    /// Validates public [`Letterbox`] geometry fields and returns `(left, top, rw, rh)` inside `(ow, oh)`.
    fn checked_window_for(&self, img: &Image) -> (usize, usize, usize, usize) {
        assert_eq!([img.width, img.height], self.orig, "letterbox geometry computed for another size");
        self.checked_window()
    }

    /// `(left, top, width, height)` of the resized image. Panics when the public fields place it outside the output.
    pub(crate) fn checked_window(&self) -> (usize, usize, usize, usize) {
        let ([ow, oh], [rw, rh]) = (self.out.map(|v| v as usize), self.resized.map(|v| v as usize));
        assert!(
            self.pad[0].is_finite() && self.pad[1].is_finite() && self.pad[0] >= 0.0 && self.pad[1] >= 0.0,
            "invalid letterbox pad {:?}",
            self.pad
        );
        let [left, top] = self.pad.map(|v| v as usize);
        assert!(
            left.checked_add(rw).is_some_and(|e| e <= ow) && top.checked_add(rh).is_some_and(|e| e <= oh),
            "letterbox window ({left}+{rw}, {top}+{rh}) exceeds output {ow}x{oh}"
        );
        (left, top, rw, rh)
    }

    /// Resizes and pads `img` according to this geometry.
    pub fn apply(&self, img: &Image, pad_value: u8) -> Image {
        let (left, top, rw, rh) = self.checked_window_for(img);
        let [ow, oh] = self.out;
        let stride = (ow as usize).checked_mul(3).expect("letterbox row stride overflow");
        let total = stride.checked_mul(oh as usize).expect("letterbox output size overflow");
        let rows = RowResizer::new(img, rw as u32, rh as u32);
        let mut out = Image { width: ow, height: oh, data: crate::buffers::scratch(total) };
        let (top_off, bot_off, left_b, right_b) =
            (top * stride, (top + rh) * stride, left * 3, (left + rw) * 3);
        out.data[..top_off].fill(pad_value);
        out.data[bot_off..].fill(pad_value);
        crate::par::for_bands(&mut out.data[top_off..bot_off], stride, |y0, band| {
            let mut scratch = rows.band_scratch();
            for (i, row) in band.chunks_exact_mut(stride).enumerate() {
                row[..left_b].fill(pad_value);
                row[right_b..].fill(pad_value);
                rows.row_with_scratch(y0 + i, &mut row[left_b..right_b], &mut scratch);
            }
        });
        out
    }

    /// Resizes only the specified rows `selected_rows` (each in `0..self.resized[1]`) of `img` into a compact
    /// `selected_rows.len() * self.resized[0] * 3` interleaved RGB buffer, bit-exact to the corresponding active
    /// rows of [`Letterbox::apply`].
    ///
    /// # Panics
    /// If the geometry was computed for another image size or any row index is `>= self.resized[1]`.
    pub fn apply_selected_rows(&self, img: &Image, selected_rows: &[usize]) -> Vec<u8> {
        let (_, _, rw, rh) = self.checked_window_for(img);
        assert!(
            selected_rows.iter().all(|&y| y < rh),
            "apply_selected_rows: row index out of resized height {rh}"
        );
        if selected_rows.is_empty() || rw == 0 {
            return Vec::new();
        }
        let row_bytes = rw.checked_mul(3).expect("letterbox row stride overflow");
        let total = row_bytes.checked_mul(selected_rows.len()).expect("letterbox output size overflow");
        let rows = RowResizer::new(img, rw as u32, rh as u32);
        let mut out = crate::buffers::scratch(total);
        let band = |row_ids: &[usize], dst: &mut [u8]| {
            let mut scratch = rows.band_scratch();
            for (&y, drow) in row_ids.iter().zip(dst.chunks_exact_mut(row_bytes)) {
                rows.row_with_scratch(y, drow, &mut scratch);
            }
        };
        if crate::par::is_serial() || total < 64 * 1024 || rayon::current_num_threads() <= 1 {
            band(selected_rows, &mut out);
        } else {
            let band_rows = crate::par::band_rows(selected_rows.len(), row_bytes, 64 * 1024);
            selected_rows
                .par_chunks(band_rows)
                .zip(out.par_chunks_mut(band_rows * row_bytes))
                .for_each(|(ids, dst)| band(ids, dst));
        }
        out
    }

    #[inline(always)]
    fn apply_planar_channels<'a, T: Copy + Send + Sync>(
        &self,
        img: &'a Image,
        pad: T,
        r: &mut [T],
        g: &mut [T],
        b: &mut [T],
        row_fn: impl Fn(&RowResizer<'a>, usize, &mut [T], &mut [T], &mut [T], &mut crate::resize::RowScratch)
        + Sync,
    ) {
        let (left, top, rw, rh) = self.checked_window_for(img);
        let [ow, oh] = self.out.map(|v| v as usize);
        if ow * oh == 0 {
            return;
        }
        let rows = RowResizer::new(img, rw as u32, rh as u32);
        let (right, top_off, bot_off) = (left + rw, top * ow, (top + rh) * ow);
        fill_3(&mut r[..top_off], &mut g[..top_off], &mut b[..top_off], pad);
        fill_3(&mut r[bot_off..], &mut g[bot_off..], &mut b[bot_off..], pad);
        let (ra, ga, ba) = (&mut r[top_off..bot_off], &mut g[top_off..bot_off], &mut b[top_off..bot_off]);
        let band = |y0: usize, r: &mut [T], g: &mut [T], b: &mut [T]| {
            let mut scratch = rows.band_scratch();
            for (i, ((r, g), b)) in
                r.chunks_exact_mut(ow).zip(g.chunks_exact_mut(ow)).zip(b.chunks_exact_mut(ow)).enumerate()
            {
                fill_3(&mut r[..left], &mut g[..left], &mut b[..left], pad);
                fill_3(&mut r[right..], &mut g[right..], &mut b[right..], pad);
                row_fn(
                    &rows,
                    y0 + i,
                    &mut r[left..right],
                    &mut g[left..right],
                    &mut b[left..right],
                    &mut scratch,
                );
            }
        };
        let bpp = 3 * size_of::<T>();
        if crate::par::is_serial() || bpp * ra.len() < 64 * 1024 || rayon::current_num_threads() <= 1 {
            band(0, ra, ga, ba);
        } else {
            let band_rows = crate::par::band_rows(rh, bpp * ow, 64 * 1024);
            let n = band_rows * ow;
            ra.par_chunks_mut(n)
                .zip(ga.par_chunks_mut(n))
                .zip(ba.par_chunks_mut(n))
                .enumerate()
                .for_each(|(t, ((r, g), b))| band(t * band_rows, r, g, b));
        }
    }

    /// [`Letterbox::apply`] straight into planar `f32` (the network input of one image), with no intermediate
    /// image: `dst` is `[3, out_h, out_w]` (R, G, B planes), and every byte `v` of the letterboxed RGB canvas,
    /// padding included, is written as `v as f32 * scale`. Bit for bit the planes of `apply(img, pad_value)`
    /// scaled that way (same resize taps and rounding). Rows run in parallel unless the thread is in
    /// [`crate::par::serial`] mode.
    ///
    /// # Panics
    /// If the geometry was computed for another image size, or `dst.len() != 3 * out_w * out_h`.
    pub fn apply_planar_f32(&self, img: &Image, pad_value: u8, scale: f32, dst: &mut [f32]) {
        let [ow, oh] = self.out.map(|v| v as usize);
        let plane = ow * oh;
        assert_eq!(
            dst.len(),
            3 * plane,
            "planar letterbox: dst holds {} floats, not 3 x {ow} x {oh}",
            dst.len()
        );
        let (r, rest) = dst.split_at_mut(plane);
        let (g, b) = rest.split_at_mut(plane);
        self.apply_planar_channels(img, pad_value as f32 * scale, r, g, b, |rows, y, r, g, b, s| {
            rows.row_planar_f32_scale(y, scale, r, g, b, s);
        });
    }

    /// [`Letterbox::apply`] straight into a [`PlanarDst`] (`u8` or `f32 / 255.0`), with no intermediate HWC image.
    pub(crate) fn apply_planar_dst(&self, img: &Image, pad_value: u8, dst: &mut PlanarDst<'_>) {
        match dst {
            PlanarDst::U8 { r, g, b } => {
                self.apply_planar_channels(img, pad_value, r, g, b, RowResizer::row_planar_u8);
            }
            PlanarDst::F32Div255 { r, g, b } => {
                self.apply_planar_channels(
                    img,
                    pad_value as f32 / 255.0,
                    r,
                    g,
                    b,
                    RowResizer::row_planar_f32_div255,
                );
            }
        }
    }

    /// [`Letterbox::apply`] straight into packed `[out_h, out_w]` `u32` words `[R, G, B, 0]` (`u32::from_le_bytes([r,
    /// g, b, 0])`), with no intermediate image and 3× less write traffic than [`Letterbox::apply_planar_f32`] —
    /// feeds `folo_core::cpu::q8::stem_u8` directly. Bit for bit the bytes of `apply(img, pad_value)`.
    ///
    /// # Panics
    /// If the geometry was computed for another image size, or `dst.len() != out_w * out_h`.
    pub fn apply_rgb0_u8(&self, img: &Image, pad_value: u8, dst: &mut [u32]) {
        let (left, top, rw, rh) = self.checked_window_for(img);
        let [ow, oh] = self.out.map(|v| v as usize);
        let plane = ow * oh;
        assert_eq!(dst.len(), plane, "rgb0 letterbox: dst holds {} words, not {ow} x {oh}", dst.len());
        if plane == 0 {
            return;
        }
        let pad_word = u32::from_le_bytes([pad_value, pad_value, pad_value, 0]);
        let rows = RowResizer::new(img, rw as u32, rh as u32);
        let (right, top_off, bot_off) = (left + rw, top * ow, (top + rh) * ow);
        dst[..top_off].fill(pad_word);
        dst[bot_off..].fill(pad_word);
        let active = &mut dst[top_off..bot_off];
        let band = |y0: usize, out: &mut [u32]| {
            let mut scratch = rows.band_scratch();
            for (i, drow) in out.chunks_exact_mut(ow).enumerate() {
                drow[..left].fill(pad_word);
                drow[right..].fill(pad_word);
                rows.row_rgb0_u32(y0 + i, &mut drow[left..right], &mut scratch);
            }
        };
        if crate::par::is_serial() || 4 * active.len() < 64 * 1024 || rayon::current_num_threads() <= 1 {
            band(0, active);
        } else {
            let band_rows = crate::par::band_rows(rh, 4 * ow, 64 * 1024);
            active.par_chunks_mut(band_rows * ow).enumerate().for_each(|(t, o)| band(t * band_rows, o));
        }
    }

    /// Experiment: [`Letterbox::apply_rgb0_u8`] without padding for memory that must only be written. Every few rows are
    /// finished in a small buffer and then copied.
    pub fn apply_rgb0_in_bands(&self, img: &Image, dst: &mut [u32]) {
        const ROWS: usize = 4;
        let (_, _, rw, rh) = self.checked_window_for(img);
        assert_eq!(self.out, self.resized, "only without padding");
        assert_eq!(dst.len(), rw * rh);
        let rows = RowResizer::new(img, rw as u32, rh as u32);
        let band = |y0: usize, out: &mut [u32]| {
            let (mut scratch, mut small) = (rows.band_scratch(), vec![0; ROWS * rw]);
            for (k, part) in out.chunks_mut(ROWS * rw).enumerate() {
                let small = &mut small[..part.len()];
                for (i, row) in small.chunks_exact_mut(rw).enumerate() {
                    rows.row_rgb0_u32(y0 + k * ROWS + i, row, &mut scratch);
                }
                part.copy_from_slice(small);
            }
        };
        if crate::par::is_serial() || rayon::current_num_threads() <= 1 {
            band(0, dst);
        } else {
            let band_rows = crate::par::band_rows(rh, 4 * rw, 64 * 1024);
            dst.par_chunks_mut(band_rows * rw).enumerate().for_each(|(t, out)| band(t * band_rows, out));
        }
    }

    /// Maps original pixel corners `[x1, y1, x2, y2]` to output pixels.
    pub fn map_xyxy(&self, [x1, y1, x2, y2]: [f32; 4]) -> [f32; 4] {
        let ([rx, ry], [px, py]) = (self.ratio, self.pad);
        [x1 * rx + px, y1 * ry + py, x2 * rx + px, y2 * ry + py]
    }

    /// Maps output pixel corners (e.g. predictions) back to original pixels, clipped to the original image.
    pub fn unmap_xyxy(&self, xyxy: [f32; 4]) -> [f32; 4] {
        unmap_xyxy(self.orig, self.ratio, self.pad, xyxy)
    }

    /// Maps a normalised box of the original image to a normalised box of the output.
    pub fn map_box(&self, b: &BBox) -> BBox {
        let p = self.map_xyxy(b.pixel_xyxy(self.orig[0], self.orig[1]));
        BBox::from_pixel_xyxy(b.class, p, self.out[0], self.out[1])
    }

    /// Maps a normalised box of the output back to a normalised box of the original image (clipped).
    pub fn unmap_box(&self, b: &BBox) -> BBox {
        let p = self.unmap_xyxy(b.pixel_xyxy(self.out[0], self.out[1]));
        BBox::from_pixel_xyxy(b.class, p, self.orig[0], self.orig[1])
    }
}

/// Maps output pixel corners back to original pixels, clipped to `orig`.
#[inline]
pub(crate) fn unmap_xyxy(orig: [u32; 2], r: [f32; 2], p: [f32; 2], b: [f32; 4]) -> [f32; 4] {
    let (w, h) = (orig[0] as f32, orig[1] as f32);
    [
        ((b[0] - p[0]) / r[0]).clamp(0.0, w),
        ((b[1] - p[1]) / r[1]).clamp(0.0, h),
        ((b[2] - p[0]) / r[0]).clamp(0.0, w),
        ((b[3] - p[1]) / r[1]).clamp(0.0, h),
    ]
}

/// Letterboxes an image into `target_w x target_h`.
pub fn letterbox(img: &Image, target_w: u32, target_h: u32, opts: &LetterboxOptions) -> (Image, Letterbox) {
    let lb = Letterbox::compute(img.width, img.height, target_w, target_h, opts);
    (lb.apply(img, opts.pad_value), lb)
}

/// Letterboxes a sample, remapping its boxes.
pub fn letterbox_sample(
    s: &Sample,
    target_w: u32,
    target_h: u32,
    opts: &LetterboxOptions,
) -> (Sample, Letterbox) {
    let (image, lb) = letterbox(&s.image, target_w, target_h, opts);
    let boxes = s.boxes.iter().map(|b| lb.map_box(b)).collect();
    (Sample { image, boxes, weights: s.weights.clone() }, lb)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::assert_f32_bits_eq;

    fn pat(w: u32, h: u32) -> Image {
        crate::test_util::pattern_img(w, h, |i| (i.wrapping_mul(2654435761) >> 7) as u8)
    }

    fn planar_reference(canvas: &Image, scale: f32) -> Vec<f32> {
        let plane = canvas.data.len() / 3;
        let mut v = vec![0f32; 3 * plane];
        for (i, p) in canvas.data.as_chunks::<3>().0.iter().enumerate() {
            for c in 0..3 {
                v[c * plane + i] = p[c] as f32 * scale;
            }
        }
        v
    }

    #[test]
    fn geometry_boxes_and_border_fill() {
        let lb = Letterbox::compute(1280, 720, 640, 640, &LetterboxOptions::default());
        assert_eq!((lb.resized, lb.out, lb.pad), ([640, 360], [640, 640], [0.0, 140.0]));
        let rect = Letterbox::compute(
            1280,
            720,
            640,
            640,
            &LetterboxOptions { stride: Some(32), ..Default::default() },
        );
        assert_eq!((rect.out, rect.pad), ([640, 384], [0.0, 12.0]));
        let small = Letterbox::compute(
            100,
            50,
            640,
            640,
            &LetterboxOptions { scale_up: false, ..Default::default() },
        );
        assert_eq!((small.resized, small.pad), ([100, 50], [270.0, 295.0]));

        for &(w, h) in &[(1280u32, 720u32), (333, 999), (640, 640), (17, 3)] {
            let lb = Letterbox::compute(w, h, 640, 640, &LetterboxOptions::default());
            let b = BBox::new(2, 0.31, 0.62, 0.2, 0.33);
            let back = lb.unmap_box(&lb.map_box(&b));
            assert!(
                (back.cx - b.cx).abs() < 1e-5
                    && (back.cy - b.cy).abs() < 1e-5
                    && (back.w - b.w).abs() < 1e-5
                    && (back.h - b.h).abs() < 1e-5
            );
        }

        let mut img = Image::new(300, 200, [0; 3]);
        img.fill_rect(60, 40, 150, 120, [255, 0, 0]);
        let s = Sample {
            image: img,
            boxes: vec![BBox::from_pixel_xyxy(0, [60.0, 40.0, 150.0, 120.0], 300, 200)],
            weights: None,
        };
        let (out, _) = letterbox_sample(&s, 256, 256, &LetterboxOptions::default());
        assert_eq!(out.image.pixel(0, 0), [114; 3]);
        let [x1, y1, x2, y2] = out.boxes[0].pixel_xyxy(256, 256);
        let red = |p: [u8; 3]| p[0] > 128 && p[1] < 64;
        for y in 0..256 {
            for x in 0..256 {
                let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
                if fx > x1 + 1.0 && fx < x2 - 1.0 && fy > y1 + 1.0 && fy < y2 - 1.0 {
                    assert!(red(out.image.pixel(x, y)));
                } else if fx < x1 - 1.0 || fx > x2 + 1.0 || fy < y1 - 1.0 || fy > y2 + 1.0 {
                    assert!(!red(out.image.pixel(x, y)));
                }
            }
        }

        let opts_list = [
            LetterboxOptions::default(),
            LetterboxOptions { center: false, ..Default::default() },
            LetterboxOptions { scale_up: false, ..Default::default() },
            LetterboxOptions { stride: Some(32), pad_value: 29, ..Default::default() },
        ];
        for &(w, h, tw, th) in &[(128, 72, 64, 64), (72, 128, 64, 64), (64, 64, 64, 64), (37, 23, 64, 64)] {
            let img = pat(w, h);
            for opts in &opts_list {
                let lb = Letterbox::compute(w, h, tw, th, opts);
                let mut ref_data = vec![opts.pad_value; lb.out[0] as usize * lb.out[1] as usize * 3];
                let stride = lb.out[0] as usize * 3;
                crate::resize::resize_into(
                    &img,
                    &mut ref_data[lb.pad[1] as usize * stride..],
                    stride,
                    lb.pad[0] as usize,
                    lb.resized[0],
                    lb.resized[1],
                );
                assert_eq!(lb.apply(&img, opts.pad_value).data, ref_data);
                assert_eq!(crate::par::serial(|| lb.apply(&img, opts.pad_value)).data, ref_data);
            }
        }
    }

    #[test]
    fn planar_f32_and_rgb0_u8_are_bit_exact_with_apply() {
        let (rect, corner, no_up, def) = (
            LetterboxOptions { stride: Some(32), ..Default::default() },
            LetterboxOptions { center: false, ..Default::default() },
            LetterboxOptions { scale_up: false, ..Default::default() },
            LetterboxOptions::default(),
        );
        for (w, h, s, opts) in [
            (640, 640, 640, &rect),
            (1280, 720, 640, &rect),
            (1280, 720, 640, &def),
            (192, 108, 64, &rect),
            // Exact 3× with an overlapping last vector and enough rows for Rayon in both layouts.
            (507, 390, 169, &rect),
            (216, 384, 64, &rect),
            (333, 999, 640, &rect),
            (100, 50, 640, &no_up),
            (3000, 1700, 640, &rect),
            (2001, 4099, 320, &corner),
            (7, 3, 64, &def),
            (1, 1, 32, &rect),
        ] {
            let img = pat(w, h);
            let lb = Letterbox::compute(w, h, s, s, opts);
            let canvas = lb.apply(&img, PAD_VALUE);
            let want_f = planar_reference(&canvas, 1.0 / 255.0);
            let mut got_f = vec![f32::NAN; want_f.len()];
            lb.apply_planar_f32(&img, PAD_VALUE, 1.0 / 255.0, &mut got_f);
            assert_f32_bits_eq(&got_f, &want_f, "letterbox planar f32");
            let mut ser_f = vec![f32::NAN; want_f.len()];
            crate::par::serial(|| lb.apply_planar_f32(&img, 7, 0.5, &mut ser_f));
            assert_eq!(ser_f, planar_reference(&lb.apply(&img, 7), 0.5));

            let want_u: Vec<u32> = canvas
                .data
                .as_chunks::<3>()
                .0
                .iter()
                .map(|p| u32::from_le_bytes([p[0], p[1], p[2], 0]))
                .collect();
            let mut got_u = vec![u32::MAX; want_u.len()];
            lb.apply_rgb0_u8(&img, PAD_VALUE, &mut got_u);
            assert_eq!(got_u, want_u);
            let mut ser_u = vec![u32::MAX; want_u.len()];
            crate::par::serial(|| lb.apply_rgb0_u8(&img, PAD_VALUE, &mut ser_u));
            assert_eq!(ser_u, want_u);

            let (left, top, rw, rh) = lb.checked_window();
            let stride = lb.out[0] as usize * 3;
            // Selection order is independent of the source, including repeated active rows.
            let selected: Vec<usize> = (0..rh).rev().step_by(3).chain([0, 0, rh - 1]).collect();
            let got_sel = lb.apply_selected_rows(&img, &selected);
            let ser_sel = crate::par::serial(|| lb.apply_selected_rows(&img, &selected));
            assert_eq!(got_sel, ser_sel);
            for (ci, &ry) in selected.iter().enumerate() {
                let want_row =
                    &canvas.data[(top + ry) * stride + left * 3..(top + ry) * stride + (left + rw) * 3];
                let got_row = &got_sel[ci * rw * 3..(ci + 1) * rw * 3];
                assert_eq!(got_row, want_row);
            }
        }
    }

    #[test]
    fn inference_box_handles_tiny_widths_and_every_vector_tail() {
        let opts = LetterboxOptions { stride: Some(8), ..Default::default() };
        for f in [2, 3] {
            for w in 1..=23 {
                let img = crate::test_util::noisy_image(57, w * f, 5 * f);
                let lb = Letterbox::compute(img.width, img.height, w, 5, &opts);
                let canvas = lb.apply(&img, 211);
                let mut planar = vec![f32::NAN; canvas.data.len()];
                let mut packed = vec![u32::MAX; canvas.data.len() / 3];
                lb.apply_planar_f32(&img, 211, 1.0 / 255.0, &mut planar);
                lb.apply_rgb0_u8(&img, 211, &mut packed);
                assert_f32_bits_eq(&planar, &planar_reference(&canvas, 1.0 / 255.0), "box tail");
                for (word, &[r, g, b]) in packed.iter().zip(canvas.data.as_chunks::<3>().0) {
                    assert_eq!(word.to_le_bytes(), [r, g, b, 0]);
                }
            }
        }
    }

    #[test]
    fn inference_box_rounds_every_possible_sum() {
        for f in [2u32, 3] {
            let n = f * f;
            let width = n * 255 + 1;
            let mut img = Image::new(width * f, f, [0; 3]);
            // Box x sums to x in red and 255*n - x in green, including both sides of every rounding boundary.
            for x in 0..width {
                for i in 0..n {
                    let v = x.saturating_sub(255 * i).min(255) as u8;
                    img.set_pixel(x * f + i % f, i / f, [v, 255 - v, 255]);
                }
            }
            let lb = Letterbox::compute(img.width, f, width, 1, &LetterboxOptions::default());
            let mut packed = vec![u32::MAX; width as usize];
            let mut planar = vec![f32::NAN; 3 * width as usize];
            let scale = -0.017;
            lb.apply_rgb0_u8(&img, 0, &mut packed);
            lb.apply_planar_f32(&img, 0, scale, &mut planar);
            for x in 0..width {
                let mean = |sum| ((sum + n / 2) / n) as u8;
                let rgb = [mean(x), mean(255 * n - x), 255];
                assert_eq!(packed[x as usize].to_le_bytes(), [rgb[0], rgb[1], rgb[2], 0]);
                for (c, v) in rgb.into_iter().enumerate() {
                    assert_eq!(
                        planar[c * width as usize + x as usize].to_bits(),
                        (v as f32 * scale).to_bits()
                    );
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "apply_selected_rows: row index out of resized height")]
    fn apply_selected_rows_panics_on_out_of_bounds_row_even_with_zero_width() {
        let img = pat(16, 16);
        let lb =
            Letterbox { orig: [16, 16], resized: [0, 8], out: [16, 16], ratio: [1.0, 0.5], pad: [0.0, 0.0] };
        let _ = lb.apply_selected_rows(&img, &[8]);
    }
}
