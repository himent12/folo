//! Caller pixels to borrowed [`Frame`]s and [`ImageView`]s: every check the C ABI documents, and no copy.

use std::borrow::Cow;

use folo_data::Image;
use folo_vision::predict::ImageView;

use crate::error::{FfiError, FfiResult, ensure_ffi};
use crate::types::{FoloImageView, FoloPixelFormat};

/// Maximum single raw image buffer accepted across FFI (256 MiB, preventing pathological allocations).
const MAX_IMAGE_BYTES: usize = 256 * 1024 * 1024;

/// Checked pixels: `height` rows of `width` pixels in `format`, `stride` bytes apart.
#[derive(Clone, Copy)]
pub(crate) struct Frame<'a> {
    data: &'a [u8],
    width: u32,
    height: u32,
    format: FoloPixelFormat,
    stride: usize,
}

impl<'a> Frame<'a> {
    pub(crate) fn size(&self) -> [u32; 2] {
        [self.width, self.height]
    }

    /// The largest square around the centre, half a pixel to the top left where it cannot be exact: the part of an
    /// image that classifiers are validated on (`folo_data::dataset::classify::center_crop`).
    pub(crate) fn central_square(self) -> Self {
        let side = self.width.min(self.height);
        let [x, y] = self.size().map(|v| ((v - side) / 2) as usize);
        let start = y * self.stride + x * self.format.bytes_per_pixel();
        Frame { data: &self.data[start..], width: side, height: side, ..self }
    }

    pub(crate) fn view(self) -> FfiResult<ImageView<'a>> {
        let view = match self.format {
            FoloPixelFormat::Rgb24 => ImageView::rgb_with_stride,
            FoloPixelFormat::Rgba32 => ImageView::rgba_with_stride,
            FoloPixelFormat::Bgr24 => ImageView::bgr_with_stride,
            FoloPixelFormat::Bgra32 => ImageView::bgra_with_stride,
        };
        // This checks the layout again, so an error here would be a bug in the checks of `borrow_frame`.
        view(self.width, self.height, self.data, self.stride)
            .map_err(|e| FfiError::invalid_image(e.summary()))
    }
}

impl<'a> From<&'a Image> for Frame<'a> {
    fn from(img: &'a Image) -> Self {
        let (width, height, stride) = (img.width, img.height, img.stride());
        Frame { data: &img.data, width, height, format: FoloPixelFormat::Rgb24, stride }
    }
}

/// [`borrow_frame`] as the view that the engine reads.
///
/// # Safety
/// As [`borrow_frame`].
pub(crate) unsafe fn borrow_image<'a>(view: &'a FoloImageView) -> FfiResult<ImageView<'a>> {
    // SAFETY: Forwarded from the caller.
    unsafe { borrow_frame(view)? }.view()
}

/// Borrows the pixels of `view` after checking its pointer, dimensions, stride and length. Reads no pixels.
///
/// # Safety
/// If `view.data` is non-null, all `view.data_len` bytes there (row padding included) must be readable and
/// initialized, and must not change throughout `'a`.
pub(crate) unsafe fn borrow_frame<'a>(view: &'a FoloImageView) -> FfiResult<Frame<'a>> {
    let (vw, vh, vc, len, sb) = (view.width, view.height, view.channels, view.data_len, view.stride_bytes);
    ensure_ffi! {
        !view.data.is_null() => FfiError::null_ptr("image.data");
        vw > 0 && vh > 0 => FfiError::invalid_image(format!("image dimensions must be positive, got {vw}x{vh}"));
        len <= isize::MAX as usize => FfiError::invalid_image(format!("image buffer length {len} exceeds platform limit"));
    }

    let format = FoloPixelFormat::from_code(vc).ok_or_else(|| {
        FfiError::invalid_image(format!(
            "image channels must be 3 (RGB), 4 (RGBA) or another FOLO_PIXEL_* value, got {vc}"
        ))
    })?;
    let vc = format.bytes_per_pixel();
    let (w, h) = (vw as usize, vh as usize);
    let row_bytes =
        w.checked_mul(vc).ok_or_else(|| FfiError::invalid_image("image row byte size overflowed"))?;
    let rgb_len = w
        .checked_mul(h)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| FfiError::invalid_image("image RGB byte size overflowed"))?;
    ensure_ffi! { rgb_len <= MAX_IMAGE_BYTES => FfiError::invalid_image(format!("image {vw}x{vh} requires {rgb_len} RGB bytes, exceeding {MAX_IMAGE_BYTES}-byte limit")); }

    if sb == 0 {
        let exact =
            h.checked_mul(row_bytes).ok_or_else(|| FfiError::invalid_image("image byte size overflowed"))?;
        ensure_ffi! { len == exact => FfiError::invalid_image(format!("tightly packed {vw}x{vh}x{vc} buffer expects exactly {exact} bytes, got {len}")); }
    } else {
        ensure_ffi! { sb >= row_bytes => FfiError::invalid_image(format!("image stride_bytes ({sb}) is smaller than row width ({row_bytes} bytes for {vw}x{vh}x{vc})")); }
        let required = (h - 1)
            .checked_mul(sb)
            .and_then(|n| n.checked_add(row_bytes))
            .ok_or_else(|| FfiError::invalid_image("strided image byte size overflowed"))?;
        ensure_ffi! { len >= required => FfiError::invalid_image(format!("strided {vw}x{vh}x{vc} buffer (stride {sb}) needs at least {required} bytes, got {len}")); }
    }

    // SAFETY: Caller guarantees `view.data` is readable for `view.data_len` bytes, verified `<= isize::MAX` and `>= required`.
    let data = unsafe { std::slice::from_raw_parts(view.data, len) };
    Ok(Frame { data, width: vw, height: vh, format, stride: if sb == 0 { row_bytes } else { sb } })
}

/// The pixels of `view` as packed 3-byte pixels, after the checks of [`borrow_image`]. Packed RGB is borrowed, and so
/// is packed BGR if `any_order`. Everything else is copied into RGB.
///
/// # Safety
/// As [`borrow_image`].
pub(crate) unsafe fn packed_pixels(view: &FoloImageView, any_order: bool) -> FfiResult<Cow<'_, [u8]>> {
    // SAFETY: Forwarded from the caller.
    let image = unsafe { borrow_image(view)? };
    let row = view.width as usize * 3;
    let order = view.channels == FoloPixelFormat::Rgb24.code()
        || (any_order && view.channels == FoloPixelFormat::Bgr24.code());
    if order && (view.stride_bytes == 0 || view.stride_bytes == row) {
        // SAFETY: `borrow_image` checked that the readable buffer holds this many rows of this length.
        let pixels = unsafe { std::slice::from_raw_parts(view.data, row * view.height as usize) };
        return Ok(Cow::Borrowed(pixels));
    }
    Ok(Cow::Owned(image.to_image().data))
}

#[cfg(test)]
mod tests {
    use folo_data::dataset::classify::center_crop;

    use super::*;
    use crate::error::FoloStatus;

    /// # Safety
    /// As [`borrow_image`].
    unsafe fn image_from_view(view: &FoloImageView) -> FfiResult<Image> {
        Ok(unsafe { borrow_image(view) }?.to_image())
    }

    #[test]
    fn views_match_scalar_across_formats_vector_tails_and_row_padding() {
        use FoloPixelFormat as F;
        for (format, order) in
            [(F::Rgb24, [0, 1, 2]), (F::Rgba32, [0, 1, 2]), (F::Bgr24, [2, 1, 0]), (F::Bgra32, [2, 1, 0])]
        {
            for (h, w) in [1, 3].into_iter().flat_map(|h| (1..=33).map(move |w| (h, w))) {
                let bytes = format.bytes_per_pixel();
                let row = w * bytes;
                for (stride_bytes, extra) in [(0, 0), (row, 5), (row + 7, 0), (row + 7, 7)] {
                    let stride = stride_bytes.max(row);
                    let required = (h - 1) * stride + row;
                    // Offset the first pixel by a byte and vary all channels, including alpha.
                    let buf: Vec<u8> = (0..=required + extra).map(|i| (i * 73 + 19) as u8).collect();
                    let src = &buf[1..];
                    let mut expected = Vec::new();
                    for y in 0..h {
                        for x in 0..w {
                            expected.extend(order.map(|c| src[y * stride + x * bytes + c]));
                        }
                    }
                    let view = FoloImageView {
                        data: src.as_ptr(),
                        data_len: src.len(),
                        width: w as u32,
                        height: h as u32,
                        channels: format.code(),
                        stride_bytes,
                    };
                    // SAFETY: Both views are bounded by the live source slice.
                    let image = unsafe { image_from_view(&view) }.unwrap();
                    assert_eq!((image.width, image.height), (view.width, view.height));
                    assert_eq!(
                        image.data, expected,
                        "{format:?} width={w} height={h} stride={stride_bytes} extra={extra}"
                    );
                    // SAFETY: As above.
                    let packed = unsafe { packed_pixels(&view, false) }.unwrap();
                    assert_eq!(*packed, *expected);
                    let borrowed = matches!(packed, Cow::Borrowed(_));
                    assert_eq!(borrowed, format == F::Rgb24 && stride == row);
                    // SAFETY: As above.
                    let any = unsafe { packed_pixels(&view, true) }.unwrap();
                    if format == F::Bgr24 && stride == row {
                        assert_eq!(any.as_ptr(), view.data);
                        assert_eq!(any.len(), row * h);
                    } else {
                        assert_eq!(*any, *expected);
                    }
                    let short = FoloImageView { data_len: required - 1, ..view };
                    let err = unsafe { image_from_view(&short) }.unwrap_err();
                    assert_eq!(err.status, FoloStatus::InvalidImage);
                }
            }
        }
    }

    #[test]
    fn image_view_checks_null_zero_overflow_channels_and_stride() {
        let buf = [10u8, 20, 30, 255, 40, 50, 60, 128];
        let view = FoloImageView::packed(buf.as_ptr(), buf.len(), 2, 1, FoloPixelFormat::Rgb24);
        let missing = FoloImageView::packed(std::ptr::null(), 3, 1, 1, FoloPixelFormat::Rgb24);
        let err = unsafe { image_from_view(&missing) }.unwrap_err();
        assert_eq!(err.status, FoloStatus::NullPointer);

        for invalid in [
            FoloImageView::packed(buf.as_ptr(), 0, 0, 1, FoloPixelFormat::Rgb24),
            FoloImageView::packed(buf.as_ptr(), 0, 1, 0, FoloPixelFormat::Bgr24),
            FoloImageView { channels: 2, ..view },
            FoloImageView { channels: 0x102, ..view },
            FoloImageView { channels: 0x203, ..view },
            FoloImageView { channels: FoloPixelFormat::Bgr24.code(), stride_bytes: 5, ..view },
            FoloImageView { width: 1, channels: FoloPixelFormat::Bgra32.code(), ..view },
            FoloImageView { width: 1, channels: 4, ..view },
            FoloImageView { width: u32::MAX, height: u32::MAX, ..view },
            FoloImageView { stride_bytes: 5, ..view },
        ] {
            // SAFETY: All views point into the live buffer and declare at most its length.
            let err = unsafe { image_from_view(&invalid) }.unwrap_err();
            assert_eq!(err.status, FoloStatus::InvalidImage, "{invalid:?}");
        }

        let rgba = FoloImageView { channels: 4, ..view };
        let img = unsafe { image_from_view(&rgba) }.unwrap();
        assert_eq!((img.width, img.height), (2, 1));
        assert_eq!(img.data, vec![10, 20, 30, 40, 50, 60]);

        let strided = [1u8, 2, 3, 99, 4, 5, 6, 88];
        let img = unsafe {
            image_from_view(&FoloImageView {
                data: strided.as_ptr(),
                data_len: strided.len(),
                width: 1,
                height: 2,
                channels: 3,
                stride_bytes: 4,
            })
        }
        .unwrap();
        assert_eq!(img.data, vec![1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn the_central_square_is_the_one_of_the_engine() {
        use FoloPixelFormat as F;
        for (w, h) in [(1, 1), (1, 6), (8, 5), (5, 8), (9, 4), (4, 9), (7, 7)] {
            for (format, pad) in [F::Rgb24, F::Rgba32, F::Bgr24, F::Bgra32].into_iter().zip([0, 5, 3, 0]) {
                let stride = w * format.bytes_per_pixel() + pad;
                // The last row ends without its padding.
                let buf: Vec<u8> = (0..stride * h - pad).map(|i| (i * 73 + 19) as u8).collect();
                let view = FoloImageView {
                    stride_bytes: if pad == 0 { 0 } else { stride },
                    ..FoloImageView::packed(buf.as_ptr(), buf.len(), w as u32, h as u32, format)
                };
                // SAFETY: The view covers the live buffer.
                let frame = unsafe { borrow_frame(&view) }.unwrap();
                let square = frame.central_square();
                assert_eq!(square.size(), [w.min(h) as u32; 2]);
                assert!(buf.as_ptr_range().contains(&square.data.as_ptr()), "copied");
                let (whole, got) = (frame.view().unwrap().to_image(), square.view().unwrap().to_image());
                // At this size `center_crop` cuts and does not scale.
                assert_eq!(got, center_crop(&whole, square.width), "{format:?} {w}x{h}");
                assert_eq!(Frame::from(&whole).central_square().view().unwrap().to_image(), got);
            }
        }
    }
}
