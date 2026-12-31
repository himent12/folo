//! Caller pixels to borrowed [`ImageView`]s: every check the C ABI documents, and no copy.

use folo_vision::predict::ImageView;

use crate::error::{FfiError, FfiResult, ensure_ffi};
use crate::types::FoloImageView;

/// Maximum single raw image buffer accepted across FFI (256 MiB, preventing pathological allocations).
const MAX_IMAGE_BYTES: usize = 256 * 1024 * 1024;

/// Borrows the pixels of `view` after checking its pointer, dimensions, stride and length. Reads no pixels.
///
/// # Safety
/// If `view.data` is non-null, all `view.data_len` bytes there (row padding included) must be readable and
/// initialized, and must not change throughout `'a`.
pub(crate) unsafe fn borrow_image<'a>(view: &'a FoloImageView) -> FfiResult<ImageView<'a>> {
    let (vw, vh, vc, len, sb) = (view.width, view.height, view.channels, view.data_len, view.stride_bytes);
    ensure_ffi! {
        !view.data.is_null() => FfiError::null_ptr("image.data");
        vw > 0 && vh > 0 => FfiError::invalid_image(format!("image dimensions must be positive, got {vw}x{vh}"));
        vc == 3 || vc == 4 => FfiError::invalid_image(format!("image channels must be 3 (RGB) or 4 (RGBA), got {vc}"));
        len <= isize::MAX as usize => FfiError::invalid_image(format!("image buffer length {len} exceeds platform limit"));
    }

    let (w, h, c) = (vw as usize, vh as usize, vc as usize);
    let row_bytes =
        w.checked_mul(c).ok_or_else(|| FfiError::invalid_image("image row byte size overflowed"))?;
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
    let src = unsafe { std::slice::from_raw_parts(view.data, len) };
    // These check the same layout again, so an error here would be a bug in the checks above.
    match (c, sb) {
        (3, 0) => ImageView::rgb(vw, vh, src),
        (3, _) => ImageView::rgb_with_stride(vw, vh, src, sb),
        (_, 0) => ImageView::rgba(vw, vh, src),
        _ => ImageView::rgba_with_stride(vw, vh, src, sb),
    }
    .map_err(|e| FfiError::invalid_image(e.summary()))
}

#[cfg(test)]
mod tests {
    use folo_data::Image;

    use super::*;
    use crate::error::FoloStatus;

    /// # Safety
    /// As [`borrow_image`].
    unsafe fn image_from_view(view: &FoloImageView) -> FfiResult<Image> {
        Ok(unsafe { borrow_image(view) }?.to_image())
    }

    #[test]
    fn rgba_views_match_scalar_across_vector_tails_and_row_padding() {
        for h in [1, 3] {
            for w in 1..=33 {
                let row = w * 4;
                for (stride_bytes, extra) in [(0, 0), (row, 5), (row + 7, 0), (row + 7, 7)] {
                    let stride = stride_bytes.max(row);
                    let required = (h - 1) * stride + row;
                    // Offset the first pixel by a byte and vary all channels, including alpha.
                    let buf: Vec<u8> = (0..=required + extra).map(|i| (i * 73 + 19) as u8).collect();
                    let src = &buf[1..];
                    let mut expected = Vec::new();
                    for y in 0..h {
                        for x in 0..w {
                            let i = y * stride + x * 4;
                            expected.extend_from_slice(&src[i..i + 3]);
                        }
                    }
                    let view = FoloImageView {
                        data: src.as_ptr(),
                        data_len: src.len(),
                        width: w as u32,
                        height: h as u32,
                        channels: 4,
                        stride_bytes,
                    };
                    // SAFETY: Both views are bounded by the live source slice.
                    let image = unsafe { image_from_view(&view) }.unwrap();
                    assert_eq!((image.width, image.height), (view.width, view.height));
                    assert_eq!(
                        image.data, expected,
                        "width={w} height={h} stride={stride_bytes} extra={extra}"
                    );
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
        let view = FoloImageView::packed(buf.as_ptr(), buf.len(), 2, 1, 3);
        let missing = FoloImageView::packed(std::ptr::null(), 3, 1, 1, 3);
        let err = unsafe { image_from_view(&missing) }.unwrap_err();
        assert_eq!(err.status, FoloStatus::NullPointer);

        for invalid in [
            FoloImageView::packed(buf.as_ptr(), 0, 0, 1, 3),
            FoloImageView::packed(buf.as_ptr(), 0, 1, 0, 3),
            FoloImageView { channels: 2, ..view },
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
}
