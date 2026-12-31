//! Baseline JPEG decoding of only the pixels a sample shows.
//!
//! A mosaic under scale jitter shows about a third of its four photos, and often none of one of them. This module
//! reads a JPEG in two steps so the rest is never reconstructed: [`Frame::parse`] checks the headers and the scan's
//! markers and gives the size, and [`Frame::decode_region`] later decodes the rows and columns a caller reads. Blocks
//! outside the region are only stepped over in the bit stream, and decoding stops after the region's last row.
//!
//! **Same bytes as `image`.** The pixels equal those of `image::load_from_memory` (`zune-jpeg`) bit for bit: the same
//! integer IDCT, triangle chroma upsampling and 14-bit colour conversion, checked against it by `tests.rs`. A `Frame`
//! exists only for files that decoder is certain to accept, so a photo nobody looks at needs no decoding to know that
//! it is readable. Everything else keeps using `image`: progressive files, unusual sampling or colour, cut-off or
//! corrupt data ([`Frame::decode_region`] returns `None` as soon as the bit stream is wrong), and CPUs without AVX2.

mod header;
#[cfg(target_arch = "x86_64")]
mod huffman;
#[cfg(target_arch = "x86_64")]
mod kernels;
#[cfg(target_arch = "x86_64")]
mod parallel;
#[cfg(target_arch = "x86_64")]
mod scan;
#[cfg(test)]
mod tests;

pub(crate) use header::Frame;

use crate::error::Result;
use crate::image::{Image, decode_with_path};
use std::path::{Path, PathBuf};

/// A JPEG file whose size is known and whose pixels are decoded when they are asked for.
pub(crate) struct Deferred {
    bytes: Vec<u8>,
    frame: Frame,
    path: PathBuf,
}

impl Deferred {
    /// Takes the file `bytes` read from `path`, or gives them back when they must be decoded to know that they can be.
    pub(crate) fn new(bytes: Vec<u8>, path: &Path) -> std::result::Result<Self, Vec<u8>> {
        match Frame::parse(&bytes) {
            Some(frame) => Ok(Deferred { bytes, frame, path: path.to_path_buf() }),
            None => Err(bytes),
        }
    }

    /// Upright `[width, height]`.
    pub(crate) fn size(&self) -> [u32; 2] {
        self.frame.upright_size()
    }

    /// The upright image, of which only the pixels `[x0, y0, x1, y1)` are specified.
    pub(crate) fn pixels(&self, region: [u32; 4]) -> Result<Image> {
        if self.frame.orientation == 1
            && let Some(img) = self.frame.decode_region(&self.bytes, region)
        {
            return Ok(img);
        }
        decode_with_path(&self.bytes, &self.path)
    }

    /// Gives the file's buffer back to this thread.
    pub(crate) fn recycle(self) {
        crate::buffers::recycle_file(self.bytes);
    }
}

/// Whether this CPU runs the crate's own decoder. On others, every [`Frame`] is left to `image`.
pub(crate) fn supported() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        scan::supported()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

impl Frame {
    /// Decodes the whole image as stored (before EXIF orientation), or `None` when `image` has to do it.
    pub(crate) fn decode(&self, bytes: &[u8]) -> Option<Image> {
        self.decode_region(bytes, [0, 0, self.width, self.height])
    }

    /// Decodes the whole image as stored into `data`, its `width * height * 3` RGB bytes, on up to `threads` threads of
    /// rayon's pool. Every byte is written, whatever was in it. `None` when `image` has to decode this file; `data`
    /// then holds anything.
    pub(crate) fn decode_into(&self, bytes: &[u8], threads: usize, data: &mut [u8]) -> Option<()> {
        #[cfg(target_arch = "x86_64")]
        {
            scan::decode_into(self, bytes, [0, 0, self.width, self.height], threads, data)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (bytes, threads, data);
            None
        }
    }

    /// Decodes the pixels `[x0, y0, x1, y1)` of the image as stored into an image of the full size. **The other pixels
    /// are unspecified** (left over from an earlier buffer): the caller must not read them. `None` when `image` has to
    /// decode this file.
    pub(crate) fn decode_region(&self, bytes: &[u8], region: [u32; 4]) -> Option<Image> {
        #[cfg(target_arch = "x86_64")]
        {
            scan::decode(self, bytes, region)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (bytes, region);
            None
        }
    }
}
