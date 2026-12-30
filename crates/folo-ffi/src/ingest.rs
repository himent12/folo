//! Caller pixels to owned RGB [`Image`]s: checked [`FoloImageView`]s, and the buffers a detector reuses between calls.

use std::ops::Deref;
use std::sync::Mutex;

use folo_data::Image;

use crate::error::{FfiError, FfiResult, ensure_ffi, lock_unpoisoned};
use crate::types::FoloImageView;

/// Maximum single raw image buffer accepted across FFI (256 MiB, preventing pathological allocations).
const MAX_IMAGE_BYTES: usize = 256 * 1024 * 1024;
/// Fewest RGB bytes copied at a time. A call that copies no more than this stays on its own thread.
const TASK_BYTES: usize = 256 << 10;
/// Smallest buffer worth keeping: the allocator already reuses smaller ones without returning their pages.
const MIN_SPARE_BYTES: usize = 256 << 10;
/// Most RGB bytes a detector keeps between calls (ten 1080p frames). A larger batch allocates the rest.
const MAX_SPARE_BYTES: usize = 64 << 20;

/// A borrowed RGB or RGBA image whose pointer, dimensions, stride and length have been checked.
pub(crate) struct Pixels<'a> {
    src: &'a [u8],
    width: u32,
    height: u32,
    channels: usize,
    stride: usize,
}

impl<'a> Pixels<'a> {
    /// Validates `view` without reading its pixels.
    ///
    /// # Safety
    /// If `view.data` is non-null, all `view.data_len` bytes there (row padding included) must be readable and
    /// initialized, and must not change throughout `'a`.
    pub(crate) unsafe fn new(view: &FoloImageView) -> FfiResult<Self> {
        let (vw, vh, vc, len, sb) =
            (view.width, view.height, view.channels, view.data_len, view.stride_bytes);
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

        let stride = if sb == 0 {
            let exact = h
                .checked_mul(row_bytes)
                .ok_or_else(|| FfiError::invalid_image("image byte size overflowed"))?;
            ensure_ffi! { len == exact => FfiError::invalid_image(format!("tightly packed {vw}x{vh}x{vc} buffer expects exactly {exact} bytes, got {len}")); }
            row_bytes
        } else {
            ensure_ffi! { sb >= row_bytes => FfiError::invalid_image(format!("image stride_bytes ({sb}) is smaller than row width ({row_bytes} bytes for {vw}x{vh}x{vc})")); }
            let required = (h - 1)
                .checked_mul(sb)
                .and_then(|n| n.checked_add(row_bytes))
                .ok_or_else(|| FfiError::invalid_image("strided image byte size overflowed"))?;
            ensure_ffi! { len >= required => FfiError::invalid_image(format!("strided {vw}x{vh}x{vc} buffer (stride {sb}) needs at least {required} bytes, got {len}")); }
            sb
        };

        // SAFETY: Caller guarantees `view.data` is readable for `view.data_len` bytes, verified `<= isize::MAX` and `>= required`.
        let src = unsafe { std::slice::from_raw_parts(view.data, len) };
        Ok(Self { src, width: vw, height: vh, channels: c, stride })
    }

    fn rgb_len(&self) -> usize {
        self.width as usize * self.height as usize * 3
    }

    /// An image of this size with unspecified pixels, in `spare` when there is one.
    fn blank(&self, spare: Option<Vec<u8>>) -> Image {
        let mut data = spare.unwrap_or_else(|| vec![0; self.rgb_len()]);
        data.resize(self.rgb_len(), 0);
        Image { width: self.width, height: self.height, data }
    }

    /// Splits `out` (this image's RGB bytes) into parts of up to `task` bytes but at least one row, each with the
    /// source row it starts at.
    fn parts<'o>(
        &self,
        out: &'o mut [u8],
        task: usize,
    ) -> impl Iterator<Item = (usize, &'o mut [u8])> + use<'o> {
        let row = self.width as usize * 3;
        let rows = (task / row).max(1);
        out.chunks_mut(rows * row).enumerate().map(move |(i, out)| (i * rows, out))
    }

    /// Fill `out` (whole RGB rows) from source row `first` on.
    fn copy_rows(&self, first: usize, out: &mut [u8]) {
        let (row_in, row_out) = (self.width as usize * self.channels, self.width as usize * 3);
        let convert = |src: &[u8], out: &mut [u8]| match self.channels {
            3 => out.copy_from_slice(src),
            _ => folo_data::rgba_to_rgb(src, out),
        };
        let src = &self.src[first * self.stride..];
        if self.stride == row_in {
            convert(&src[..out.len() / row_out * row_in], out);
        } else {
            for (src, out) in src.chunks(self.stride).zip(out.chunks_exact_mut(row_out)) {
                convert(&src[..row_in], out);
            }
        }
    }

    pub(crate) fn to_image(&self) -> Image {
        let mut image = self.blank(None);
        copy_all(std::slice::from_ref(self), std::slice::from_mut(&mut image));
        image
    }
}

/// Fills each image of `images` with the pixels at the same index.
///
/// The calling thread copies too, and Rayon's workers join it as they wake up. Between two frames they are asleep,
/// and only waiting for them takes longer than copying a small frame.
fn copy_all(pixels: &[Pixels<'_>], images: &mut [Image]) {
    let bytes: usize = images.iter().map(|img| img.data.len()).sum();
    let workers = rayon::current_num_threads();
    // Larger parts for a large batch. With small ones eight 4K frames took 45% longer, probably because buffers
    // beyond what the pool keeps are new memory, and all workers then touch neighbouring pages first.
    let task = TASK_BYTES.max(bytes / (4 * workers));
    let parts = Mutex::new(
        pixels
            .iter()
            .zip(images)
            .flat_map(|(p, img)| p.parts(&mut img.data, task).map(move |part| (p, part))),
    );
    let copy = || {
        loop {
            // The lock covers only taking a part, not copying it.
            let part = lock_unpoisoned(&parts).next();
            let Some((p, (first, out))) = part else { break };
            p.copy_rows(first, out);
        }
    };
    // This thread is one of the `workers` that copy, so a pool of one leaves everything to it.
    let helpers = (bytes.div_ceil(TASK_BYTES).max(1) - 1).min(workers.saturating_sub(1));
    if helpers == 0 {
        return copy();
    }
    rayon::in_place_scope(|scope| {
        for _ in 0..helpers {
            scope.spawn(|_| copy());
        }
        copy();
    });
}

/// RGB buffers a detector keeps between calls, so a video loop does not pay for a fresh multi-megabyte allocation
/// per frame. Bounded by [`MAX_SPARE_BYTES`], dropping the least recently used first. The lock covers only moving
/// buffers in and out: they are allocated, resized, filled and freed outside it.
#[derive(Default)]
pub(crate) struct FramePool {
    spare: Mutex<Vec<Vec<u8>>>,
}

impl FramePool {
    /// Copies `pixels` into owned images whose buffers return here when the frames drop.
    pub(crate) fn ingest(&self, pixels: &[Pixels<'_>]) -> Frames<'_> {
        if pixels.is_empty() {
            return Frames { pool: self, images: Vec::new() };
        }
        let spares: Vec<Option<Vec<u8>>> = {
            let mut spare = lock_unpoisoned(&self.spare);
            pixels.iter().map(|p| take(&mut spare, p.rgb_len())).collect()
        };
        let mut images: Vec<_> = pixels.iter().zip(spares).map(|(p, spare)| p.blank(spare)).collect();
        copy_all(pixels, &mut images);
        Frames { pool: self, images }
    }
}

/// The smallest spare buffer with room for `len` bytes. Its length and contents are those of its last frame.
fn take(spare: &mut Vec<Vec<u8>>, len: usize) -> Option<Vec<u8>> {
    let best = (0..spare.len())
        .filter(|&i| len >= MIN_SPARE_BYTES && spare[i].capacity() >= len)
        .min_by_key(|&i| spare[i].capacity())?;
    Some(spare.remove(best))
}

/// Keep `used` for a later [`take`]. Returns the buffers to free: those of a size not worth keeping, and the least
/// recently used beyond [`MAX_SPARE_BYTES`].
fn give(spare: &mut Vec<Vec<u8>>, used: impl Iterator<Item = Vec<u8>>) -> Vec<Vec<u8>> {
    let (keep, mut free): (Vec<_>, Vec<_>) =
        used.partition(|b| (MIN_SPARE_BYTES..=MAX_SPARE_BYTES).contains(&b.capacity()));
    spare.extend(keep);
    let mut held: usize = spare.iter().map(Vec::capacity).sum();
    let mut old = 0;
    while held > MAX_SPARE_BYTES {
        held -= spare[old].capacity();
        old += 1;
    }
    free.extend(spare.drain(..old));
    free
}

/// Owned RGB images of one call. Their buffers return to the [`FramePool`] on every exit path.
pub(crate) struct Frames<'a> {
    pool: &'a FramePool,
    images: Vec<Image>,
}

impl Deref for Frames<'_> {
    type Target = [Image];

    fn deref(&self) -> &[Image] {
        &self.images
    }
}

impl Drop for Frames<'_> {
    fn drop(&mut self) {
        if self.images.is_empty() {
            return;
        }
        let used = self.images.drain(..).map(|img| img.data);
        // The guard is a temporary of this statement, so the lock is released before `free` drops.
        let free = give(&mut lock_unpoisoned(&self.pool.spare), used);
        drop(free);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::FoloStatus;

    /// # Safety
    /// As [`Pixels::new`].
    unsafe fn image_from_view(view: &FoloImageView) -> FfiResult<Image> {
        Ok(unsafe { Pixels::new(view) }?.to_image())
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

    /// `w x h` pixels whose rows are `pad` bytes apart, their view, and the RGB bytes expected from it.
    fn frame(
        w: usize,
        h: usize,
        channels: usize,
        pad: usize,
        seed: usize,
    ) -> (Vec<u8>, FoloImageView, Vec<u8>) {
        let (row, stride) = (w * channels, w * channels + pad);
        let src: Vec<u8> = (0..(h - 1) * stride + row).map(|i| ((i + seed) * 131 + i / 251) as u8).collect();
        let expected = (0..h)
            .flat_map(|y| src[y * stride..][..row].chunks(channels).flat_map(|px| &px[..3]))
            .copied()
            .collect();
        let view = FoloImageView {
            stride_bytes: if pad == 0 { 0 } else { stride },
            ..FoloImageView::packed(src.as_ptr(), src.len(), w as u32, h as u32, channels as u32)
        };
        (src, view, expected)
    }

    #[test]
    fn parallel_copies_match_scalar_at_task_boundaries_and_in_mixed_batches() {
        // As many rows as one task holds, one more, two tasks and a row, and rows longer than a task.
        let task_rows = TASK_BYTES / (257 * 3);
        let sizes =
            [(257, task_rows), (257, task_rows + 1), (257, 2 * task_rows + 1), (TASK_BYTES / 3 + 5, 3)];
        let frames: Vec<_> = sizes
            .into_iter()
            .chain([(1, 1), (31, 7)])
            .flat_map(|(w, h)| [(3, 0), (3, 5), (4, 0), (4, 9)].map(|(c, pad)| frame(w, h, c, pad, c + pad)))
            // A single row, whose stride may reach far past the end of the buffer.
            .chain(
                [(3, 0), (3, 1 << 20), (4, 1 << 20)].map(|(c, pad)| frame(TASK_BYTES / 3 + 5, 1, c, pad, c)),
            )
            .collect();
        // SAFETY: Every view points into the source kept alive beside it.
        let pixels: Vec<_> =
            frames.iter().map(|(_, view, _)| unsafe { Pixels::new(view) }.unwrap()).collect();
        let expected: Vec<_> = frames.iter().map(|(_, view, rgb)| (view.width, view.height, rgb)).collect();
        assert!(expected.iter().map(|(_, _, rgb)| rgb.len()).sum::<usize>() > 4 * 3 * TASK_BYTES);
        for threads in [1, 3] {
            rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
                let pool = FramePool::default();
                let check = |pixels: &[Pixels<'_>], expected: &[(u32, u32, &Vec<u8>)]| {
                    let images = pool.ingest(pixels);
                    assert_eq!(images.len(), expected.len());
                    for (i, (img, &(w, h, rgb))) in images.iter().zip(expected).enumerate() {
                        assert_eq!((img.width, img.height), (w, h));
                        assert!(img.data == *rgb, "frame {i}: {w}x{h} on {threads} threads");
                    }
                };
                // The second round copies into buffers the first one left behind.
                for _ in 0..2 {
                    // The whole batch is large enough for larger parts than its frames alone.
                    check(&pixels, &expected);
                    for (pixels, expected) in pixels.iter().zip(&expected) {
                        check(std::slice::from_ref(pixels), std::slice::from_ref(expected));
                    }
                }
            });
        }
    }

    #[test]
    fn frames_reuse_buffers_across_sizes_without_leaking_old_pixels() {
        let pool = FramePool::default();
        let ingest = |w, h, channels, seed| {
            let (_src, view, expected) = frame(w, h, channels, 0, seed);
            // SAFETY: The view points into `_src`, which outlives the copy.
            let images = pool.ingest(&[unsafe { Pixels::new(&view) }.unwrap()]);
            assert!(images[0].data == expected, "{w}x{h}x{channels}");
            images[0].data.as_ptr()
        };
        let first = ingest(640, 480, 3, 1);
        // Same size, smaller, back to the full size, and RGBA all land in the same allocation.
        for (w, h, c) in [(640, 480, 3), (400, 300, 3), (640, 480, 3), (640, 480, 4)] {
            assert_eq!(ingest(w, h, c, w + c), first);
        }
        // A frame that does not fit gets its own buffer, and a tiny one leaves the pool alone.
        assert_ne!(ingest(641, 480, 3, 2), first);
        ingest(8, 8, 3, 3);
        assert_eq!(pool.spare.lock().unwrap().len(), 2);
    }

    #[test]
    fn spare_buffers_stay_bounded_and_drop_the_oldest_first() {
        let buffers =
            |sizes: &[usize]| sizes.iter().map(|&n| Vec::with_capacity(n)).collect::<Vec<Vec<u8>>>();
        let mb = |held: &[Vec<u8>]| held.iter().map(|b| b.capacity() >> 20).collect::<Vec<_>>();
        let mut spare = Vec::new();
        // One batch over the limit, then another: each frees the oldest and keeps the order.
        assert_eq!(
            mb(&give(&mut spare, buffers(&[1 << 20, 20 << 20, 30 << 20, 32 << 20]).into_iter())),
            [1, 20]
        );
        assert_eq!(mb(&give(&mut spare, buffers(&[40 << 20]).into_iter())), [30, 32]);
        assert_eq!(mb(&spare), [40]);
        // Neither size is kept, and neither costs the buffer that is.
        let odd = buffers(&[MAX_SPARE_BYTES + 1, MIN_SPARE_BYTES - 1]);
        assert_eq!(give(&mut spare, odd.into_iter()).len(), 2);
        assert!(give(&mut spare, buffers(&[2 << 20]).into_iter()).is_empty());
        assert_eq!(mb(&spare), [40, 2]);
        // The best fit wins, whatever its position. Too large and too small requests leave the pool alone.
        assert_eq!(take(&mut spare, 1 << 20).map(|b| b.capacity() >> 20), Some(2));
        assert!(take(&mut spare, 41 << 20).is_none() && take(&mut spare, MIN_SPARE_BYTES - 1).is_none());
        assert_eq!(mb(&spare), [40]);
    }
}
