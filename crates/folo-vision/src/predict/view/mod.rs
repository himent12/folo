//! Prediction from borrowed pixels: [`ImageView`] and the [`Predictor`] methods that take one.
//!
//! A camera, a video decoder or a foreign caller owns its frame. Wrapping it in an [`Image`] first costs a second
//! full-size buffer and a pass over all of its bytes. The network input is made straight from the borrowed rows
//! instead: `host.rs` on the CPU, [`Raw::upload`] for the device letterbox.

mod host;
mod kernel;
#[cfg(test)]
mod tests;

use std::borrow::Cow;
use std::ops::Range;

use folo_data::{Image, Letterbox, PAD_VALUE};
use rayon::prelude::*;

use super::letterbox::INV_255;
use super::{Prediction, Predictor, PreparedBatch};
use crate::error::{Error, Result};
use crate::tile::{TileConfig, check_image};

/// Borrowed 8-bit RGB, RGBA, BGR or BGRA pixels, rows top to bottom, that a [`Predictor`] reads without copying the
/// frame.
///
/// Detections are bit for bit those of the same pixels in an [`Image`]. Red and blue trade places while the network
/// input is made, so a BGR frame needs no swapped copy. Alpha is ignored. A view is small and [`Copy`], so pass it by
/// value.
///
/// ```
/// use folo_vision::predict::ImageView;
///
/// let frame = vec![0u8; 640 * 480 * 4];
/// let view = ImageView::rgba(640, 480, &frame)?;
/// assert_eq!((view.width(), view.height()), (640, 480));
/// // The length has to match the size.
/// assert!(ImageView::rgb(640, 480, &frame).is_err());
/// # Ok::<(), folo_vision::Error>(())
/// ```
#[derive(Clone, Copy)]
pub struct ImageView<'a> {
    width: u32,
    height: u32,
    pixels: Pixels<'a>,
}

#[derive(Clone, Copy)]
enum Pixels<'a> {
    /// folo-data resizes an owned image where it lies.
    Image(&'a Image),
    Raw(Raw<'a>),
}

/// The bytes of a borrowed pixel, in memory order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Layout {
    Rgb,
    Rgba,
    Bgr,
    Bgra,
}

impl Layout {
    const fn channels(self) -> usize {
        match self {
            Layout::Rgb | Layout::Bgr => 3,
            Layout::Rgba | Layout::Bgra => 4,
        }
    }

    /// Blue comes first.
    const fn is_bgr(self) -> bool {
        matches!(self, Layout::Bgr | Layout::Bgra)
    }
}

/// Checked raw pixels: `height` rows of `width` pixels, `stride` bytes apart.
#[derive(Clone, Copy)]
struct Raw<'a> {
    data: &'a [u8],
    width: usize,
    height: usize,
    layout: Layout,
    stride: usize,
}

impl std::fmt::Debug for ImageView<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ImageView({}x{})", self.width, self.height)
    }
}

impl<'a> From<&'a Image> for ImageView<'a> {
    fn from(img: &'a Image) -> Self {
        ImageView { width: img.width, height: img.height, pixels: Pixels::Image(img) }
    }
}

impl<'a> ImageView<'a> {
    /// `width * height * 3` bytes, `R G B` per pixel. An error if the size is zero or the length does not match.
    pub fn rgb(width: u32, height: u32, data: &'a [u8]) -> Result<Self> {
        Self::new(width, height, data, Layout::Rgb, None)
    }

    /// `width * height * 4` bytes, `R G B A` per pixel. An error if the size is zero or the length does not match.
    pub fn rgba(width: u32, height: u32, data: &'a [u8]) -> Result<Self> {
        Self::new(width, height, data, Layout::Rgba, None)
    }

    /// `width * height * 3` bytes, `B G R` per pixel, as OpenCV and many cameras deliver them. An error if the size is
    /// zero or the length does not match.
    ///
    /// ```
    /// use folo_vision::predict::ImageView;
    ///
    /// let red = ImageView::bgr(1, 1, &[0, 0, 255])?;
    /// assert_eq!(red.to_image().data, [255, 0, 0]);
    /// # Ok::<(), folo_vision::Error>(())
    /// ```
    pub fn bgr(width: u32, height: u32, data: &'a [u8]) -> Result<Self> {
        Self::new(width, height, data, Layout::Bgr, None)
    }

    /// `width * height * 4` bytes, `B G R A` per pixel. An error if the size is zero or the length does not match.
    pub fn bgra(width: u32, height: u32, data: &'a [u8]) -> Result<Self> {
        Self::new(width, height, data, Layout::Bgra, None)
    }

    /// [`Self::rgb`] for rows that start `stride` bytes apart. Bytes after a row's pixels are ignored, and the last
    /// row may end with its pixels.
    pub fn rgb_with_stride(width: u32, height: u32, data: &'a [u8], stride: usize) -> Result<Self> {
        Self::new(width, height, data, Layout::Rgb, Some(stride))
    }

    /// [`Self::rgba`] for rows that start `stride` bytes apart, as in [`Self::rgb_with_stride`].
    pub fn rgba_with_stride(width: u32, height: u32, data: &'a [u8], stride: usize) -> Result<Self> {
        Self::new(width, height, data, Layout::Rgba, Some(stride))
    }

    /// [`Self::bgr`] for rows that start `stride` bytes apart, as in [`Self::rgb_with_stride`].
    pub fn bgr_with_stride(width: u32, height: u32, data: &'a [u8], stride: usize) -> Result<Self> {
        Self::new(width, height, data, Layout::Bgr, Some(stride))
    }

    /// [`Self::bgra`] for rows that start `stride` bytes apart, as in [`Self::rgb_with_stride`].
    pub fn bgra_with_stride(width: u32, height: u32, data: &'a [u8], stride: usize) -> Result<Self> {
        Self::new(width, height, data, Layout::Bgra, Some(stride))
    }

    fn new(width: u32, height: u32, data: &'a [u8], layout: Layout, stride: Option<usize>) -> Result<Self> {
        config_error_if!(width == 0 || height == 0, "cannot predict an empty image ({width}x{height})");
        let (w, h, len, channels) = (width as usize, height as usize, data.len(), layout.channels());
        let overflow = || Error::Config("image dimensions overflow".into());
        let row = w.checked_mul(channels).ok_or_else(overflow)?;
        let step = stride.unwrap_or(row);
        config_error_if!(
            step < row,
            "image stride of {step} bytes is shorter than a row of {width}x{channels} ({row})"
        );
        let expected = step.checked_mul(h - 1).and_then(|n| n.checked_add(row)).ok_or_else(overflow)?;
        config_error_if!(
            stride.is_none() && len != expected,
            "image buffer has {len} bytes, expected {width}x{height}x{channels} ({expected})"
        );
        config_error_if!(
            len < expected,
            "image buffer has {len} bytes, expected at least {expected} for {width}x{height}x{channels} with a \
             stride of {step}"
        );
        let raw = Raw { data, width: w, height: h, layout, stride: step };
        Ok(ImageView { width, height, pixels: Pixels::Raw(raw) })
    }

    /// Width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    pub(super) fn size(&self) -> [u32; 2] {
        [self.width, self.height]
    }

    /// The `width * height` pixels whose top left one is at `(x, y)`, without copying them. An error if the part is
    /// empty or reaches past an edge.
    ///
    /// ```
    /// use folo_vision::predict::ImageView;
    ///
    /// let frame: Vec<u8> = (0..4 * 3 * 3).collect();
    /// let part = ImageView::rgb(4, 3, &frame)?.crop(2, 1, 2, 2)?;
    /// assert_eq!(part.to_image().data, [18, 19, 20, 21, 22, 23, 30, 31, 32, 33, 34, 35]);
    /// # Ok::<(), folo_vision::Error>(())
    /// ```
    pub fn crop(&self, x: u32, y: u32, width: u32, height: u32) -> Result<ImageView<'a>> {
        self.check()?;
        let inside =
            |start: u32, len: u32, size| len > 0 && start.checked_add(len).is_some_and(|end| end <= size);
        config_error_if!(
            !inside(x, width, self.width) || !inside(y, height, self.height),
            "a part of {width}x{height} pixels at ({x}, {y}) is not inside a {}x{} image",
            self.width,
            self.height
        );
        if [width, height] == self.size() {
            return Ok(*self);
        }
        let raw = match self.pixels {
            Pixels::Image(img) => Raw {
                data: &img.data,
                width: img.width as usize,
                height: img.height as usize,
                layout: Layout::Rgb,
                stride: img.stride(),
            },
            Pixels::Raw(raw) => raw,
        };
        let (w, h, channels) = (width as usize, height as usize, raw.layout.channels());
        let start = y as usize * raw.stride + x as usize * channels;
        let data = &raw.data[start..][..(h - 1) * raw.stride + w * channels];
        Ok(ImageView { width, height, pixels: Pixels::Raw(Raw { data, width: w, height: h, ..raw }) })
    }

    /// The pixels as an owned RGB [`Image`]. This is the full copy that predicting from the view avoids.
    pub fn to_image(&self) -> Image {
        self.image().into_owned()
    }

    /// The image behind the view, copied only if there is none.
    pub(super) fn image(&self) -> Cow<'a, Image> {
        match self.pixels {
            Pixels::Image(img) => Cow::Borrowed(img),
            Pixels::Raw(raw) => Cow::Owned(raw.to_image()),
        }
    }

    pub(super) fn as_image(&self) -> Option<&'a Image> {
        match self.pixels {
            Pixels::Image(img) => Some(img),
            Pixels::Raw(_) => None,
        }
    }

    /// An [`Image`] has public fields that may disagree. Raw pixels were checked when the view was made.
    pub(crate) fn check(&self) -> Result<()> {
        self.as_image().map_or(Ok(()), check_image)
    }

    /// Writes the `[3, H, W]` network input under `lb` to `dst`: red, green and blue planes in `0..=1`, with grey
    /// padding. The values are those of [`Letterbox::apply_planar_f32`] for [`Self::to_image`], without its copy.
    ///
    /// # Panics
    /// If `lb` is for an image of another size, or `dst` does not hold `3 * H * W` values.
    pub fn letterbox_planar(&self, lb: &Letterbox, dst: &mut [f32]) {
        assert_eq!(lb.orig, self.size(), "letterbox for an image of another size");
        let [w, h] = lb.out.map(|v| v as usize);
        assert_eq!(dst.len(), 3 * w * h, "network input of another size");
        match self.pixels {
            Pixels::Image(img) => lb.apply_planar_f32(img, PAD_VALUE, INV_255, dst),
            Pixels::Raw(raw) => host::letterbox(raw, lb, host::Canvas::planes(dst)),
        }
    }

    /// The `[H, W]` packed `[R, G, B, 0]` canvas under `lb`.
    pub(super) fn letterbox_rgb0(&self, lb: &Letterbox, dst: &mut [u32]) {
        match self.pixels {
            Pixels::Image(img) => lb.apply_rgb0_u8(img, PAD_VALUE, dst),
            Pixels::Raw(raw) => host::letterbox(raw, lb, host::Canvas::Words(dst)),
        }
    }

    /// Bytes of the packed RGB image that the device letterbox reads.
    pub(super) fn rgb_len(&self) -> usize {
        match self.pixels {
            Pixels::Image(img) => img.data.len(),
            Pixels::Raw(raw) => raw.width * raw.height * 3,
        }
    }

    /// Whether the bytes already lie as [`Self::upload`] writes them.
    pub(super) fn is_packed_rgb(&self) -> bool {
        match self.pixels {
            Pixels::Image(_) => true,
            Pixels::Raw(raw) => raw.is_packed_rgb(),
        }
    }

    /// Writes the packed RGB bytes from `start` on into mapped memory.
    pub(super) fn upload(&self, start: usize, mut dst: folo_gpu::WriteOnly<'_, [u8]>) {
        match self.pixels {
            Pixels::Image(img) => dst.copy_from_slice(&img.data[start..start + dst.len()]),
            Pixels::Raw(raw) => raw.upload(start, dst),
        }
    }
}

impl<'a> Raw<'a> {
    #[inline]
    fn row(&self, y: usize) -> &'a [u8] {
        &self.data[y * self.stride..][..self.width * self.layout.channels()]
    }

    fn is_packed_rgb(&self) -> bool {
        self.layout == Layout::Rgb && self.stride == self.width * 3
    }

    /// Copies a rectangle into packed 3-byte pixels, whose channels keep the order they have here.
    fn copy_opaque(&self, rows: Range<usize>, cols: Range<usize>, out: &mut [u8]) {
        let channels = self.layout.channels();
        let bytes = cols.start * channels..cols.end * channels;
        for (y, out) in rows.zip(out.chunks_exact_mut(cols.len() * 3)) {
            let src = &self.row(y)[bytes.clone()];
            if channels == 3 { out.copy_from_slice(src) } else { folo_data::rgba_to_rgb(src, out) }
        }
    }

    fn to_image(self) -> Image {
        // No more rows than there are, or the bytes of a chunk could overflow a 32-bit `usize`.
        let rows = self.height.min(16);
        let mut data = vec![0; self.width * self.height * 3];
        data.par_chunks_mut(rows * self.width * 3).enumerate().for_each(|(i, out)| {
            for (y, out) in (i * rows..).zip(out.chunks_exact_mut(self.width * 3)) {
                kernel::pack_rgb(self.row(y), self.layout, out);
            }
        });
        Image { width: self.width as u32, height: self.height as u32, data }
    }

    fn upload(&self, start: usize, mut dst: folo_gpu::WriteOnly<'_, [u8]>) {
        let (row, len) = (self.width * 3, dst.len());
        if self.is_packed_rgb() {
            return dst.copy_from_slice(&self.data[start..start + len]);
        }
        // Mapped memory cannot be read back, so other layouts are packed in a buffer that stays in the L1 cache.
        const PIXELS: usize = 1024;
        let (mut packed, channels) = ([0u8; 3 * PIXELS], self.layout.channels());
        let mut done = 0;
        while done < len {
            let (y, x) = ((start + done) / row, (start + done) % row);
            let mut n = (row - x).min(len - done);
            let src = self.row(y);
            if self.layout == Layout::Rgb {
                dst.slice(done..done + n).copy_from_slice(&src[x..x + n]);
            } else {
                // A part can start and end inside a pixel.
                let (first, skip) = (x / 3, x % 3);
                let pixels = (skip + n).div_ceil(3).min(PIXELS);
                n = n.min(pixels * 3 - skip);
                let src = &src[first * channels..][..pixels * channels];
                kernel::pack_rgb(src, self.layout, &mut packed[..pixels * 3]);
                dst.slice(done..done + n).copy_from_slice(&packed[skip..skip + n]);
            }
            done += n;
        }
    }
}

impl Predictor {
    /// [`Self::predict`] from `width * height * 3` borrowed RGB bytes.
    pub fn predict_rgb_bytes(&self, width: u32, height: u32, data: &[u8]) -> Result<Prediction> {
        self.predict_view(ImageView::rgb(width, height, data)?)
    }

    /// [`Self::predict`] from `width * height * 4` borrowed RGBA bytes, ignoring alpha.
    pub fn predict_rgba_bytes(&self, width: u32, height: u32, data: &[u8]) -> Result<Prediction> {
        self.predict_view(ImageView::rgba(width, height, data)?)
    }

    /// [`Self::predict`] from borrowed pixels, with bit-identical detections and no full-frame copy.
    ///
    /// The one exception is `tta_hflip` on a GPU, which copies the frame to sample both views from one upload.
    pub fn predict_view(&self, view: ImageView<'_>) -> Result<Prediction> {
        Ok(self.predict_batch_views(&[view])?.pop().expect("one image"))
    }

    /// [`Self::predict_batch`] from borrowed pixels, in input order. Formats, strides and sizes can differ, and
    /// `ImageView::from(&image)` mixes in owned images. See [`Self::predict_view`].
    pub fn predict_batch_views(&self, views: &[ImageView<'_>]) -> Result<Vec<Prediction>> {
        self.predict_image_views(views, self.refine_edges())
    }

    /// [`Self::predict_tiled`] from borrowed pixels, with bit-identical detections. The tiles are read from the
    /// caller's rows, so neither the frame nor a tile is copied.
    pub fn predict_tiled_view(&self, view: ImageView<'_>, tile_cfg: &TileConfig) -> Result<Prediction> {
        Ok(self.predict_batch_tiled_views(&[view], tile_cfg)?.pop().expect("one image"))
    }

    /// [`Self::prepare`] from borrowed pixels.
    pub fn prepare_views(&self, views: &[ImageView<'_>], rect: bool) -> Result<PreparedBatch> {
        self.prepare_for_canvas(views, rect, [self.config().imgsz; 2])
    }
}
