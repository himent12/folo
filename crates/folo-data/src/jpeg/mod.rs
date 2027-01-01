//! Baseline JPEG decoding of only the pixels a sample shows.
//!
//! A mosaic under scale jitter shows about a third of its four photos, and often none of one of them. This module
//! reads a JPEG in two steps so the rest is never reconstructed: [`Frame::parse`] checks the headers and the scan's
//! markers and gives the size, and [`Frame::decode_region`] later decodes the rows and columns a caller reads. Blocks
//! outside the region are only stepped over in the bit stream, and decoding stops after the region's last row. A loader
//! that decodes the same files in every epoch keeps [`RowStarts`], and then jumps over most of those blocks.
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
mod rows;
#[cfg(target_arch = "x86_64")]
mod scan;
#[cfg(test)]
mod tests;

pub(crate) use header::Frame;
pub(crate) use rows::RowStarts;

use crate::error::Result;
use crate::image::{Image, decode_with_path};
use rows::Rows;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// A JPEG file whose size is known and whose pixels are decoded when they are asked for.
pub(crate) struct Deferred {
    bytes: Vec<u8>,
    frame: Frame,
    path: PathBuf,
    /// The notes of its dataset, and which image of that it is.
    notes: Option<(Arc<RowStarts>, usize)>,
}

impl Deferred {
    /// Takes the file `bytes` read from `path`, or gives them back when they must be decoded to know that they can be.
    pub(crate) fn new(bytes: Vec<u8>, path: &Path) -> std::result::Result<Self, Vec<u8>> {
        match Frame::parse(&bytes) {
            Some(frame) => Ok(Deferred { bytes, frame, path: path.to_path_buf(), notes: None }),
            None => Err(bytes),
        }
    }

    /// Uses and extends what `notes` say about this file, image `index` of its dataset.
    pub(crate) fn with_notes(mut self, notes: &Arc<RowStarts>, index: usize) -> Self {
        // A scan with restart markers starts over at each of them, which the start of a row does not tell.
        self.notes = (self.frame.restart == 0).then(|| (notes.clone(), index));
        self
    }

    /// Upright `[width, height]`.
    pub(crate) fn size(&self) -> [u32; 2] {
        self.frame.upright_size()
    }

    /// The upright image, of which only the pixels `[x0, y0, x1, y1)` are specified.
    pub(crate) fn pixels(&self, region: [u32; 4]) -> Result<Image> {
        let decode = |rows: Option<&mut Rows>| self.frame.decode_region(&self.bytes, region, rows);
        let done = match &self.notes {
            _ if self.frame.orientation != 1 => None,
            Some((notes, index)) => notes.decode(*index, &self.bytes, |rows| decode(Some(rows))),
            None => decode(None),
        };
        done.map_or_else(|| decode_with_path(&self.bytes, &self.path), Ok)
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
        self.decode_region(bytes, [0, 0, self.width, self.height], None)
    }

    /// Decodes the whole image as stored into `data`, its `width * height * 3` RGB bytes, on up to `threads` threads of
    /// rayon's pool. Every byte is written, whatever was in it. `None` when `image` has to decode this file; `data`
    /// then holds anything.
    pub(crate) fn decode_into(&self, bytes: &[u8], threads: usize, data: &mut [u8]) -> Option<()> {
        #[cfg(target_arch = "x86_64")]
        {
            scan::decode_into(self, bytes, [0, 0, self.width, self.height], None, threads, data)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (bytes, threads, data);
            None
        }
    }

    /// Decodes the pixels `[x0, y0, x1, y1)` of the image as stored into an image of the full size. **The other pixels
    /// are unspecified** (left over from an earlier buffer): the caller must not read them. `None` when `image` has to
    /// decode this file. `rows`, for a scan without restart markers, holds what earlier decodes of the same bytes noted.
    fn decode_region(&self, bytes: &[u8], region: [u32; 4], rows: Option<&mut Rows>) -> Option<Image> {
        #[cfg(target_arch = "x86_64")]
        {
            scan::decode(self, bytes, region, rows)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (bytes, region, rows);
            None
        }
    }
}
