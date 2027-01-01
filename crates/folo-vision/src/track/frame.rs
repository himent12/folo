//! What a tracker may read about a frame besides its detections ([`FrameContext`]).

use folo_data::Image;

use crate::error::Result;
use crate::tile::check_image;

use super::gmc::AffineWarp;

/// Borrowed packed RGB pixels whose length has been checked.
#[derive(Clone, Copy)]
pub(super) struct Pixels<'a> {
    pub(super) data: &'a [u8],
    pub(super) width: usize,
    pub(super) height: usize,
}

impl std::fmt::Debug for Pixels<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Pixels({}x{})", self.width, self.height)
    }
}

/// Optional inputs of one frame for [`super::BotSortTracker`], [`super::OcSortTracker`] and
/// [`super::MultiObjectTracker`]. All of them are borrowed, and a tracker ignores what it has no use for.
///
/// ```
/// use folo_vision::track::{BotSortTracker, FrameContext};
/// use folo_vision::{Detection, Xyxy};
///
/// let mut tracker = BotSortTracker::default();
/// let frame = vec![0u8; 320 * 240 * 3];
/// let found = [Detection { bbox: Xyxy::new(20.0, 30.0, 60.0, 110.0), score: 0.9, class: 0 }];
/// let tracks = tracker.update_with(&found, &FrameContext::new().with_rgb(320, 240, &frame)?)?;
/// assert_eq!(tracks[0].track_id, 1);
/// # Ok::<(), folo_vision::Error>(())
/// ```
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameContext<'a> {
    pub(super) pixels: Option<Pixels<'a>>,
    pub(super) warp: Option<AffineWarp>,
    pub(super) embeddings: Option<(&'a [f32], usize)>,
}

impl<'a> FrameContext<'a> {
    /// A frame known only by its detections.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds the frame's pixels, for camera motion compensation and the built-in appearance descriptor.
    pub fn with_image(self, image: &'a Image) -> Result<Self> {
        check_image(image)?;
        Ok(self.with_pixels(image.width as usize, image.height as usize, &image.data))
    }

    /// [`Self::with_image`] for `width * height * 3` borrowed bytes, `R G B` per pixel, rows top to bottom.
    pub fn with_rgb(self, width: u32, height: u32, data: &'a [u8]) -> Result<Self> {
        let expected = (width as usize).checked_mul(height as usize).and_then(|n| n.checked_mul(3));
        config_error_if!(
            width == 0 || height == 0 || expected != Some(data.len()),
            "frame buffer has {} bytes, expected {width}x{height}x3",
            data.len()
        );
        Ok(self.with_pixels(width as usize, height as usize, data))
    }

    fn with_pixels(mut self, width: usize, height: usize, data: &'a [u8]) -> Self {
        self.pixels = Some(Pixels { data, width, height });
        self
    }

    /// Adds the known camera motion from the frame of the last update to this one, for example from a gimbal or an IMU.
    /// It takes the place of the motion estimated from the pixels. A warp that mirrors, flattens, changes a length more
    /// than 100 times or shifts by more than a million pixels is refused.
    pub fn with_warp(mut self, warp: AffineWarp) -> Result<Self> {
        config_error_if!(
            !warp.is_usable(),
            "camera warp must be finite, not mirrored or flat, and of a plausible size, got {warp:?}"
        );
        self.warp = Some(warp);
        Ok(self)
    }

    /// Adds one appearance embedding of `dim` values per detection, in the order of the detections. They need not
    /// be normalized. A row of zeros or with a non-finite value counts as no embedding.
    pub fn with_embeddings(mut self, data: &'a [f32], dim: usize) -> Result<Self> {
        config_error_if!(
            dim == 0 || !data.len().is_multiple_of(dim),
            "{} embedding values are not a whole number of rows of {dim}",
            data.len()
        );
        self.embeddings = Some((data, dim));
        Ok(self)
    }

    /// Checks the number of embeddings, which needs the number of detections.
    pub(super) fn check(&self, detections: usize) -> Result<()> {
        if let Some((data, dim)) = self.embeddings {
            config_error_if!(
                data.len() / dim != detections,
                "got {} embeddings for {detections} detections",
                data.len() / dim
            );
        }
        Ok(())
    }
}
