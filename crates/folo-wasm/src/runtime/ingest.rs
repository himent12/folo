//! Input frames on their way into a model: the pooled buffer a JS frame is copied into, and the direct RGBA fit to
//! the model's input size.

use std::cell::RefCell;
use std::rc::Rc;

use folo_data::{Image, Letterbox, LetterboxOptions};

use super::FrameFit;
use crate::detector::{FrameFitMode, keep_larger, validate_rgba};
use crate::simd::{RgbaScratch, fit_rgba_to_rgb};

/// One idle input buffer, kept between frames so a stream of equally sized frames allocates once. An overlapping
/// call finds the pool empty and allocates its own buffer; the larger of the two is kept afterwards.
#[derive(Default)]
pub(crate) struct RgbaPool(RefCell<Vec<u8>>);

impl RgbaPool {
    /// A buffer of exactly `len` bytes with unspecified contents, returned to the pool when dropped.
    pub(crate) fn take(self: &Rc<Self>, len: usize) -> Result<PooledBytes, String> {
        let buf = with_len(std::mem::take(&mut *self.0.borrow_mut()), len)?;
        Ok(PooledBytes { pool: self.clone(), buf })
    }
}

/// `buf` with length `len` and unspecified contents. A buffer that is too small is freed before its replacement is
/// allocated at exactly `len` bytes: `Vec::resize` would keep both alive and ask for twice the old capacity, which
/// wasm32 cannot address once that is 1 GiB. Running out of memory is an `Err`, not a trap.
pub(crate) fn with_len(mut buf: Vec<u8>, len: usize) -> Result<Vec<u8>, String> {
    if buf.capacity() < len {
        buf = Vec::new();
        buf.try_reserve_exact(len).map_err(|_| format!("cannot allocate {len} bytes"))?;
    }
    buf.resize(len, 0);
    Ok(buf)
}

/// An input frame owned by one call, across its `await`s.
pub(crate) struct PooledBytes {
    pool: Rc<RgbaPool>,
    pub(crate) buf: Vec<u8>,
}

impl AsMut<[u8]> for PooledBytes {
    fn as_mut(&mut self) -> &mut [u8] {
        &mut self.buf
    }
}

impl Drop for PooledBytes {
    fn drop(&mut self) {
        keep_larger(&mut self.pool.0.borrow_mut(), std::mem::take(&mut self.buf));
    }
}

/// A size-checked RGBA frame (alpha ignored).
#[derive(Clone, Copy)]
pub(crate) struct RgbaFrame<'a> {
    rgba: &'a [u8],
    size: [u32; 2],
}

impl<'a> RgbaFrame<'a> {
    pub(crate) fn new(rgba: &'a [u8], width: u32, height: u32) -> Result<Self, String> {
        validate_rgba(rgba, width, height)?;
        Ok(Self { rgba, size: [width, height] })
    }

    /// The RGB model input of `target` size, and how to map its boxes back to this frame. The same bytes as
    /// converting the whole frame to RGB and then resizing (`folo_data::world::resize_frame`) or letterboxing
    /// (`folo_data::letterbox`) it.
    pub(crate) fn fit(
        &self,
        target: [u32; 2],
        mode: FrameFitMode,
        scratch: &mut RgbaScratch,
    ) -> (Image, FrameFit) {
        let [w, h] = self.size;
        let opts = LetterboxOptions::default();
        let lb = match mode {
            FrameFitMode::Letterbox if self.size != target => {
                Letterbox::compute(w, h, target[0], target[1], &opts)
            }
            // The whole canvas is the window: a plain resize, or a copy when the sizes match.
            _ => Letterbox { orig: self.size, resized: target, out: target, ..Letterbox::identity(w, h) },
        };
        let image = fit_rgba_to_rgb(self.rgba, w, h, &lb, opts.pad_value, scratch);
        let fit = match mode {
            FrameFitMode::Stretch => FrameFit::Stretch { from: target, to: self.size },
            FrameFitMode::Letterbox => FrameFit::Letterbox(lb),
        };
        (image, fit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detector::rgba_to_image;
    use folo_data::letterbox;
    use folo_data::world::{ResizeMode, resize_frame};

    fn noise(w: u32, h: u32) -> Vec<u8> {
        let mut state = w.wrapping_mul(31).wrapping_add(h) | 1;
        (0..w as usize * h as usize * 4)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 24) as u8
            })
            .collect()
    }

    #[test]
    fn fit_matches_the_rgb_image_path_for_every_shape() {
        let mut scratch = RgbaScratch::default();
        let target = [32, 24];
        for [w, h] in [[32, 24], [64, 48], [96, 72], [33, 25], [1, 1], [1, 90], [90, 1], [7, 5], [101, 37]] {
            let rgba = noise(w, h);
            let rgb = rgba_to_image(&rgba, w, h).unwrap();
            let frame = RgbaFrame::new(&rgba, w, h).unwrap();

            let (stretched, fit) = frame.fit(target, FrameFitMode::Stretch, &mut scratch);
            assert_eq!(stretched, resize_frame(&rgb, target, ResizeMode::Stretch), "stretch {w}x{h}");
            assert_eq!(fit.output_size(), [w, h]);

            let (boxed, fit) = frame.fit(target, FrameFitMode::Letterbox, &mut scratch);
            let (want, lb) = letterbox(&rgb, target[0], target[1], &LetterboxOptions::default());
            assert_eq!(boxed, want, "letterbox {w}x{h}");
            let FrameFit::Letterbox(got) = fit else { panic!("letterbox mode must keep its geometry") };
            assert_eq!(format!("{got:?}"), format!("{lb:?}"), "geometry {w}x{h}");
        }
    }

    #[test]
    fn frames_are_checked_like_rgba_to_image() {
        for (len, w, h) in [(0, 0, 2), (0, 2, 0), (15, 2, 2), (20, 2, 2), (0, u32::MAX, u32::MAX)] {
            let rgba = vec![0; len];
            let got = RgbaFrame::new(&rgba, w, h).err();
            assert!(got.is_some() && got == rgba_to_image(&rgba, w, h).err(), "{len} {w}x{h}: {got:?}");
        }
    }

    #[test]
    fn pool_reuses_storage_and_survives_overlapping_calls() {
        let pool = Rc::new(RgbaPool::default());
        let first = pool.take(64).unwrap();
        let storage = first.buf.as_ptr();
        drop(first);
        let (again, overlapping) = (pool.take(48).unwrap(), pool.take(16).unwrap());
        assert_eq!((again.buf.as_ptr(), again.buf.len(), overlapping.buf.len()), (storage, 48, 16));
        assert_ne!(overlapping.buf.as_ptr(), storage);
        drop(again);
        drop(overlapping);
        let kept = pool.take(64).unwrap();
        assert_eq!(kept.buf.as_ptr(), storage, "the larger buffer is the one kept");
        assert_eq!(pool.take(0).unwrap().buf.len(), 0);
    }

    #[test]
    fn pool_grows_to_the_exact_size_and_reports_an_impossible_one() {
        let pool = Rc::new(RgbaPool::default());
        for len in [1000, 1001, 1500] {
            let taken = pool.take(len).unwrap();
            assert_eq!((taken.buf.len(), taken.buf.capacity()), (len, len), "not doubled");
        }
        // One byte more than any allocation may hold, as a doubled 1 GiB buffer is on wasm32.
        let len = isize::MAX as usize + 1;
        let err = pool.take(len).err().expect("larger than the address space allows");
        assert_eq!(err, format!("cannot allocate {len} bytes"));
        assert_eq!(pool.take(8).unwrap().buf, [0; 8], "usable after a failure");
    }
}
