//! Monocular depth data: an image and how far away each of its pixels is.
//!
//! A dataset keeps its images in `images/{train,val}/` and a grayscale PNG of the same name in `depths/{train,val}/`.
//! A 16-bit PNG holds distances (millimetres by default) and an 8-bit PNG a normalised map ([`DepthUnits`]). Depth 0
//! means that nothing was measured there.
//!
//! ```
//! use folo_data::Split;
//! use folo_data::dataset::depth::{
//!     DepthDataset, DepthLoaderConfig, SyntheticDepth, SyntheticDepthConfig, epoch_batches,
//! };
//!
//! let cfg = SyntheticDepthConfig { images: 4, width: 64, height: 48, ..Default::default() };
//! let data = SyntheticDepth::new(cfg, Split::Train)?;
//! let loader = DepthLoaderConfig { batch_size: 2, imgsz: 64, ..Default::default() };
//! let batch = epoch_batches(&data, &loader, 0)?.next().unwrap()?;
//! assert_eq!(batch.shape, [2, 3, 64, 64]);
//! assert_eq!(batch.depth_shape, [2, 1, 16, 16]);
//! # Ok::<(), folo_data::DataError>(())
//! ```

use super::task::Unreadable;
use super::{IssueKind, LoadReport, Split, yolo};
use crate::convert::mkdir;
use crate::error::{DataError, Result, bail_cfg, bail_fmt, write_io};
use crate::image::{Image, ImageFormat, probe_size, read_image, write_image};
use crate::letterbox::{Letterbox, LetterboxOptions, PAD_VALUE};
use crate::loader::MAX_SUBSTITUTES;
use crate::rng::Rng;
use crate::synthetic::raster::hsv_to_rgb;
use image::{ColorType, ExtendedColorType, ImageDecoder, ImageEncoder, codecs::png};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::ffi::OsStr;
use std::io::{BufRead, BufReader, Cursor, Seek};
use std::path::{Path, PathBuf};

/// What the numbers of a depth PNG mean.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DepthUnits {
    /// Steps of a 16-bit map per metre: 1000 for millimetres (NYU, ScanNet), 256 for KITTI, 5000 for TUM RGB-D.
    pub depth_scale: f32,
    /// The depth that 255 stands for in an 8-bit map. At 1 the depths are normalised, not metric.
    pub normalized_max: f32,
}

impl Default for DepthUnits {
    fn default() -> Self {
        DepthUnits { depth_scale: 1000.0, normalized_max: 1.0 }
    }
}

impl DepthUnits {
    /// Fails when a value is not finite and positive.
    pub fn check(&self) -> Result<()> {
        for (name, v) in [("depth_scale", self.depth_scale), ("normalized_max", self.normalized_max)] {
            if !(v.is_finite() && v > 0.0) {
                bail_cfg!("{name} must be finite and positive, got {v}");
            }
        }
        Ok(())
    }
}

/// The depth of every pixel of an image, row by row. Only finite values above 0 count ([`DepthMap::is_valid`]).
#[derive(Clone, Debug, PartialEq)]
pub struct DepthMap {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// `width * height` depths, in metres for metric data.
    pub data: Vec<f32>,
}

impl DepthMap {
    /// Wraps depths given row by row.
    pub fn new(width: u32, height: u32, data: Vec<f32>) -> Result<Self> {
        if data.len() as u64 != u64::from(width) * u64::from(height) {
            bail_cfg!("a {width}x{height} depth map needs {width} x {height} values, got {}", data.len());
        }
        Ok(DepthMap { width, height, data })
    }

    /// Whether a depth was measured: 0, negative and non-finite values were not.
    pub fn is_valid(depth: f32) -> bool {
        depth > 0.0 && depth.is_finite()
    }

    /// Number of pixels with a measured depth.
    pub fn num_valid(&self) -> usize {
        self.data.iter().filter(|&&d| Self::is_valid(d)).count()
    }

    /// Mirrors the map left to right.
    pub fn flip_horizontal(&mut self) {
        if self.width > 0 {
            self.data.chunks_exact_mut(self.width as usize).for_each(<[f32]>::reverse);
        }
    }

    /// The map on a grid of `stride`-pixel cells over a letterboxed image: `out / stride` rows and columns.
    ///
    /// A cell gets the depth of the pixel at its centre, or of the measured pixel in the cell that is closest to the
    /// centre when there is none. Depths are never averaged, which would invent distances between an object and what
    /// is behind it. Cells whose centre is on the padding, and cells without a measured pixel, are 0.
    ///
    /// The map may be larger or smaller than the image, but has to show the same view.
    ///
    /// # Panics
    /// When the map is empty or `stride` is 0.
    pub fn letterboxed(&self, lb: &Letterbox, stride: u32) -> DepthMap {
        let [width, height] = lb.out.map(|v| v / stride);
        let mut data = vec![0.0; width as usize * height as usize];
        self.letterbox_into(lb, stride, &mut data);
        DepthMap { width, height, data }
    }

    fn letterbox_into(&self, lb: &Letterbox, stride: u32, dst: &mut [f32]) {
        assert!(self.width > 0 && self.height > 0, "cannot letterbox an empty depth map");
        let spans = |axis: usize, size: u32| -> Vec<Option<Span>> {
            (0..lb.out[axis] / stride)
                .map(|i| Span::of(i, stride, lb.pad[axis], lb.resized[axis], size))
                .collect()
        };
        let (cols, rows) = (spans(0, self.width), spans(1, self.height));
        let w = self.width as usize;
        for (line, row) in dst.chunks_exact_mut(cols.len().max(1)).zip(&rows) {
            for (out, col) in line.iter_mut().zip(&cols) {
                let (Some(row), Some(col)) = (row, col) else {
                    *out = 0.0;
                    continue;
                };
                let centre = self.data[row.nearest * w + col.nearest];
                *out = if Self::is_valid(centre) { centre } else { self.closest_in_cell(row, col) };
            }
        }
    }

    /// The measured depth closest to the centre of a cell, the first in reading order of equally close ones.
    fn closest_in_cell(&self, row: &Span, col: &Span) -> f32 {
        let (mut best, mut depth) = (f32::INFINITY, 0.0);
        for y in row.start..row.end {
            let dy = y as f32 + 0.5 - row.centre;
            let line = &self.data[y * self.width as usize..][col.start..col.end];
            for (x, &d) in (col.start..).zip(line) {
                let dx = x as f32 + 0.5 - col.centre;
                let off = dx * dx + dy * dy;
                if off < best && Self::is_valid(d) {
                    (best, depth) = (off, d);
                }
            }
        }
        depth
    }
}

/// The pixels of a depth map that one row or column of cells covers.
struct Span {
    /// The pixel at the centre.
    nearest: usize,
    /// The centre, in pixels of the depth map.
    centre: f32,
    /// The pixels whose centres are inside, `start..end`.
    start: usize,
    end: usize,
}

impl Span {
    /// Cell `i` of `stride` input pixels, on an axis where the picture has `resized` pixels after `pad`. `None` when its
    /// centre is on the padding.
    fn of(i: u32, stride: u32, pad: f32, resized: u32, size: u32) -> Option<Span> {
        let scale = size as f32 / resized as f32;
        let on_picture = |cell: f32| cell * stride as f32 - pad;
        // Before scaling, which can round a centre on the border of the padding into the picture.
        if !(0.0..resized as f32).contains(&on_picture(i as f32 + 0.5)) {
            return None;
        }
        let at = |cell: f32| on_picture(cell) * scale;
        let centre = at(i as f32 + 0.5);
        let edge = |v: f32| (v - 0.5).ceil().clamp(0.0, size as f32) as usize;
        let nearest = (centre as usize).min(size as usize - 1);
        Some(Span { nearest, centre, start: edge(at(i as f32)), end: edge(at(i as f32 + 1.0)) })
    }
}

fn png_error(path: &Path, e: impl ToString) -> DataError {
    DataError::image(path, e.to_string().trim())
}

/// A decoder of a PNG with one channel of 8 or 16 bits.
fn depth_decoder<R: BufRead + Seek>(mut src: R, path: &Path) -> Result<png::PngDecoder<R>> {
    // The decoder widens 1, 2 and 4 bits to 8 and does not tell. A PNG starts with its header, which has the bits per
    // channel in byte 24. A file that is too short for it is the decoder's to report.
    let mut head = [0; 25];
    let bits = if src.read_exact(&mut head).is_ok() { head[24] } else { 0 };
    src.rewind().map_err(|e| DataError::io(path, e))?;
    let limits = image::Limits::default();
    let dec = png::PngDecoder::with_limits(src, limits).map_err(|e| png_error(path, e))?;
    let found = match dec.color_type() {
        ColorType::L8 | ColorType::L16 if bits >= 8 => return Ok(dec),
        ColorType::L8 => format!("has {bits}"),
        color => format!("is {color:?}"),
    };
    let m = format!("a depth map must be a grayscale PNG with 8 or 16 bits per pixel, this one {found}");
    Err(png_error(path, m))
}

/// Decodes a grayscale PNG with 8 or 16 bits per pixel. The value 0 stays 0, not measured.
pub fn decode_depth(bytes: &[u8], units: &DepthUnits) -> Result<DepthMap> {
    decode_with_path(bytes, units, Path::new(""))
}

fn decode_with_path(bytes: &[u8], units: &DepthUnits, path: &Path) -> Result<DepthMap> {
    units.check()?;
    let mut dec = depth_decoder(Cursor::new(bytes), path)?;
    let mut limits = image::Limits::default();
    limits.reserve(dec.total_bytes()).map_err(|e| png_error(path, e))?;
    dec.set_limits(limits).map_err(|e| png_error(path, e))?;
    let ((width, height), wide) = (dec.dimensions(), dec.color_type() == ColorType::L16);
    let mut raw = crate::buffers::scratch(dec.total_bytes() as usize);
    dec.read_image(&mut raw).map_err(|e| png_error(path, e))?;
    let data = if wide {
        // `image` gives 16-bit samples in the byte order of the machine.
        let value = |&b: &[u8; 2]| f32::from(u16::from_ne_bytes(b)) / units.depth_scale;
        raw.as_chunks().0.iter().map(value).collect()
    } else {
        raw.iter().map(|&v| f32::from(v) * units.normalized_max / 255.0).collect()
    };
    crate::buffers::recycle(raw);
    DepthMap::new(width, height, data)
}

/// Reads a depth PNG.
pub fn read_depth(path: &Path, units: &DepthUnits) -> Result<DepthMap> {
    crate::buffers::read_file_bytes(path, |bytes| decode_with_path(bytes, units, path))
}

/// Encodes a map as a 16-bit grayscale PNG with `depth_scale` steps per metre.
///
/// Pixels that were not measured become 0, and measured ones at least 1. Fails when a depth does not fit into 16 bits.
pub fn encode_depth(map: &DepthMap, depth_scale: f32) -> Result<Vec<u8>> {
    DepthUnits { depth_scale, ..DepthUnits::default() }.check()?;
    let mut raw = Vec::with_capacity(2 * map.data.len());
    for &d in &map.data {
        let steps = if DepthMap::is_valid(d) { (d * depth_scale).round().max(1.0) } else { 0.0 };
        if steps > f32::from(u16::MAX) {
            bail_cfg!(
                "a depth of {d} does not fit into 16 bits at depth_scale {depth_scale}: use a smaller one"
            );
        }
        raw.extend_from_slice(&(steps as u16).to_ne_bytes());
    }
    let mut out = Vec::new();
    png::PngEncoder::new(&mut out)
        .write_image(&raw, map.width, map.height, ExtendedColorType::L16)
        .map_err(|e| png_error(Path::new(""), e))?;
    Ok(out)
}

/// An image and its depth map. The map may have another resolution, but shows the same view.
#[derive(Clone, Debug)]
pub struct DepthSample {
    /// The picture.
    pub image: Image,
    /// The depth of its pixels.
    pub depth: DepthMap,
}

impl DepthSample {
    /// Mirrors the image and its depth map.
    pub fn flip_horizontal(&mut self) {
        crate::augment::flip_lr_image(&mut self.image);
        self.depth.flip_horizontal();
    }
}

/// Fails unless both sizes have the same shape, up to one pixel of rounding.
fn check_sizes((w, h): (u32, u32), (dw, dh): (u32, u32)) -> Result<(), String> {
    if [w, h, dw, dh].contains(&0) {
        return Err(format!("the image ({w}x{h}) or its depth map ({dw}x{dh}) is empty"));
    }
    let [a, b] = [(w, dh), (h, dw)].map(|(a, b)| u64::from(a) * u64::from(b));
    if a.abs_diff(b) > u64::from(w.max(h).max(dw).max(dh)) {
        return Err(format!(
            "the depth map is {dw}x{dh}, which is another aspect ratio than its image ({w}x{h})"
        ));
    }
    Ok(())
}

/// Random access to images with depth maps.
pub trait DepthDataset: Send + Sync {
    /// Number of images.
    fn len(&self) -> usize;
    /// Whether there are no images.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Reads image `index` and its depth map.
    fn get(&self, index: usize) -> Result<DepthSample>;
}

/// One image file and its depth file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DepthEntry {
    /// Image file.
    pub image: PathBuf,
    /// Depth PNG.
    pub depth: PathBuf,
    /// Whether the PNG has 8 bits, so it holds a normalised map ([`DepthUnits::normalized_max`]).
    pub normalized: bool,
}

/// One split of an on-disk dataset. Files are read on [`DepthDataset::get`].
#[derive(Clone, Debug, Default)]
pub struct DepthFiles {
    units: DepthUnits,
    entries: Vec<DepthEntry>,
}

impl DepthFiles {
    /// The files, in order.
    pub fn entries(&self) -> &[DepthEntry] {
        &self.entries
    }
}

impl DepthDataset for DepthFiles {
    fn len(&self) -> usize {
        self.entries.len()
    }
    fn get(&self, index: usize) -> Result<DepthSample> {
        let e = self.entries.get(index).ok_or(DataError::OutOfRange { index, len: self.entries.len() })?;
        let (image, depth) = (read_image(&e.image)?, read_depth(&e.depth, &self.units)?);
        check_sizes((image.width, image.height), (depth.width, depth.height))
            .map_err(|m| DataError::image(&e.depth, m))?;
        Ok(DepthSample { image, depth })
    }
}

/// An opened depth dataset and the problems found while loading it.
#[derive(Clone, Debug)]
pub struct LoadedDepth {
    /// Dataset root directory.
    pub root: PathBuf,
    /// Training split.
    pub train: DepthFiles,
    /// Validation split.
    pub val: DepthFiles,
    /// Test split (often empty).
    pub test: DepthFiles,
    /// Problems found. Images without a usable depth map, and images that cannot be read, are left out.
    pub report: LoadReport,
}

/// The depth map of an image: the last `images` folder of its path becomes `depths` and the extension `.png`
/// (`ds/images/train/a.jpg` → `ds/depths/train/a.png`).
pub fn depth_path_for(image: &Path) -> PathBuf {
    let parts: Vec<_> = image.components().collect();
    let folders = &parts[..parts.len().saturating_sub(1)];
    let folder = folders.iter().rposition(|c| c.as_os_str() == OsStr::new("images"));
    let mut out: PathBuf = parts
        .iter()
        .enumerate()
        .map(|(i, c)| if Some(i) == folder { OsStr::new("depths") } else { c.as_os_str() })
        .collect();
    out.set_extension("png");
    out
}

/// Checks the headers of an image and its depth map, and returns whether the map has 8 bits.
fn probe(image: &Path, depth: &Path) -> Result<bool, (IssueKind, PathBuf, String)> {
    let not_found = |e: &DataError| matches!(e, DataError::Io { source, .. } if source.kind() == std::io::ErrorKind::NotFound);
    let size = probe_size(image).map_err(|e| {
        let kind = if not_found(&e) { IssueKind::MissingImage } else { IssueKind::CorruptImage };
        (kind, image.to_path_buf(), e.to_string())
    })?;
    let open = || {
        let file = crate::guard::check(depth).and_then(|()| std::fs::File::open(depth));
        let dec = depth_decoder(BufReader::new(file.map_err(|e| DataError::io(depth, e))?), depth)?;
        Ok((dec.dimensions(), dec.color_type() == ColorType::L8))
    };
    let broken = |message| (IssueKind::BrokenLabel, depth.to_path_buf(), message);
    let (map, normalized) = open().map_err(|e: DataError| {
        broken(if not_found(&e) { "the image has no depth map".into() } else { e.to_string() })
    })?;
    check_sizes(size, map).map_err(broken)?;
    Ok(normalized)
}

/// Opens a folder with `images/{train,val,test}/` and `depths/{train,val,test}/` ([`depth_path_for`]).
///
/// It reads the header of every file. Images without a depth map of the same shape are left out and reported.
pub fn open_depth(path: impl AsRef<Path>, units: &DepthUnits) -> Result<LoadedDepth> {
    open_depth_splits(path, units, &Split::ALL)
}

/// [`open_depth`] for some of the splits. The others stay empty, and the report does not count their images. Their folders
/// are still listed, but none of their files is opened.
pub fn open_depth_splits(
    path: impl AsRef<Path>,
    units: &DepthUnits,
    wanted: &[Split],
) -> Result<LoadedDepth> {
    let root = path.as_ref();
    units.check()?;
    if !root.is_dir() {
        let e = std::io::Error::new(std::io::ErrorKind::NotFound, "dataset folder not found");
        return Err(DataError::io(root, e));
    }
    crate::unfinished::check(root)?;
    let yolo::YoloScan { mut splits, mut report, .. } = yolo::scan_dir(root);
    if splits.values().all(Vec::is_empty) {
        bail_fmt!("{}: no images in images/train or images/val", crate::paths::shown(root));
    }
    splits.retain(|split, images| wanted.contains(split) && !images.is_empty());
    let found = !splits.is_empty();
    let [train, val, test] = Split::ALL.map(|split| {
        let images = splits.remove(&split).unwrap_or_default();
        let probed: Vec<_> = images
            .into_par_iter()
            .map(|image| {
                let depth = depth_path_for(&image);
                probe(&image, &depth).map(|normalized| DepthEntry { image, depth, normalized })
            })
            .collect();
        let mut entries = Vec::with_capacity(probed.len());
        for entry in probed {
            match entry {
                Ok(entry) => entries.push(entry),
                Err((kind, file, message)) => {
                    if kind == IssueKind::BrokenLabel {
                        report.record_skipped_label_image();
                    }
                    report.push(kind, file, message);
                }
            }
        }
        DepthFiles { units: *units, entries }
    });
    if found && [&train, &val, &test].iter().all(|s| s.is_empty()) {
        let first =
            report.issues.first().map(|i| format!(": {}: {}", crate::paths::shown(&i.path), i.message));
        let shown = crate::paths::shown(root);
        bail_fmt!("{shown}: no image has a usable depth map in depths/{}", first.unwrap_or_default());
    }
    Ok(LoadedDepth { root: root.to_path_buf(), train, val, test, report })
}

/// A batch ready for the network.
#[derive(Clone, Debug)]
pub struct DepthBatch {
    /// `[B, 3, imgsz, imgsz]` RGB values in `0..=1`.
    pub images: Vec<f32>,
    /// The shape of `images`.
    pub shape: [usize; 4],
    /// `[B, 1, imgsz / stride, imgsz / stride]` depths ([`DepthMap::letterboxed`]). 0 is not measured, or padding.
    pub depths: Vec<f32>,
    /// The shape of `depths`.
    pub depth_shape: [usize; 4],
    /// Per image, how it was fitted into the input.
    pub letterboxes: Vec<Letterbox>,
    /// Images that should be in this batch but could not be read. Others took their places.
    pub unreadable: Vec<Unreadable>,
}

/// Letterboxes samples into one square batch, with one depth per `stride` input pixels.
pub fn collate(samples: &[DepthSample], imgsz: u32, stride: u32) -> Result<DepthBatch> {
    if imgsz == 0 || stride == 0 || !imgsz.is_multiple_of(stride) {
        bail_cfg!("imgsz ({imgsz}) must be a positive multiple of the depth stride ({stride})");
    }
    for s in samples {
        check_sizes((s.image.width, s.image.height), (s.depth.width, s.depth.height))
            .map_err(DataError::Config)?;
    }
    let (side, cells) = (imgsz as usize, (imgsz / stride) as usize);
    let (shape, depth_shape) = ([samples.len(), 3, side, side], [samples.len(), 1, cells, cells]);
    let mut images = vec![0.0; shape.iter().product()];
    let mut depths = vec![0.0; depth_shape.iter().product()];
    let letterboxes = samples
        .par_iter()
        .zip(images.par_chunks_mut(3 * side * side))
        .zip(depths.par_chunks_mut(cells * cells))
        .map(|((s, image), depth)| {
            let (w, h) = (s.image.width, s.image.height);
            let lb = Letterbox::compute(w, h, imgsz, imgsz, &LetterboxOptions::default());
            lb.apply_planar_f32(&s.image, PAD_VALUE, 1.0 / 255.0, image);
            s.depth.letterbox_into(&lb, stride, depth);
            lb
        })
        .collect();
    Ok(DepthBatch { images, shape, depths, depth_shape, letterboxes, unreadable: Vec::new() })
}

/// How [`epoch_batches`] orders and changes the samples of an epoch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DepthLoaderConfig {
    /// Images per batch.
    pub batch_size: usize,
    /// Square input size in pixels.
    pub imgsz: u32,
    /// Input pixels per depth value and side: 4 for the depth model.
    pub stride: u32,
    /// Seed of the shuffle and the flips.
    pub seed: u64,
    /// Whether to shuffle the images of each epoch.
    pub shuffle: bool,
    /// Probability of mirroring an image.
    pub flip_lr: f32,
}

impl Default for DepthLoaderConfig {
    fn default() -> Self {
        DepthLoaderConfig { batch_size: 16, imgsz: 640, stride: 4, seed: 0, shuffle: true, flip_lr: 0.5 }
    }
}

/// Reads image `index`, or the next one that can be read, like the detection loader.
fn readable(dataset: &dyn DepthDataset, index: usize) -> Result<(DepthSample, Vec<Unreadable>)> {
    let mut unreadable = Vec::new();
    let mut last = DataError::OutOfRange { index, len: dataset.len() };
    for index in (0..MAX_SUBSTITUTES.min(dataset.len())).map(|k| (index + k) % dataset.len()) {
        match dataset.get(index) {
            Ok(sample) => return Ok((sample, unreadable)),
            Err(e) => {
                unreadable.push(Unreadable { index, reason: e.to_string() });
                last = e;
            }
        }
    }
    Err(last)
}

/// The batches of one epoch. They depend on the seed and the epoch only. The last batch can be smaller. The next
/// readable image takes the place of one that cannot be read ([`DepthBatch::unreadable`]).
pub fn epoch_batches<'a>(
    dataset: &'a dyn DepthDataset,
    cfg: &DepthLoaderConfig,
    epoch: usize,
) -> Result<impl ExactSizeIterator<Item = Result<DepthBatch>> + 'a> {
    let cfg = *cfg;
    if cfg.batch_size == 0 {
        bail_cfg!("batch_size must be positive");
    }
    if !(0.0..=1.0).contains(&cfg.flip_lr) {
        bail_cfg!("flip_lr must be in [0, 1], got {}", cfg.flip_lr);
    }
    collate(&[], cfg.imgsz, cfg.stride)?;
    let mut order: Vec<usize> = (0..dataset.len()).collect();
    if cfg.shuffle {
        Rng::derive(&[cfg.seed, epoch as u64]).shuffle(&mut order);
    }
    let starts: Vec<usize> = (0..order.len()).step_by(cfg.batch_size).collect();
    Ok(starts.into_iter().map(move |start| {
        let picked = &order[start..(start + cfg.batch_size).min(order.len())];
        let samples = picked
            .par_iter()
            .map(|&i| {
                let (mut s, unreadable) = readable(dataset, i)?;
                if Rng::derive(&[cfg.seed, epoch as u64, i as u64, 0xF11B]).chance(cfg.flip_lr) {
                    s.flip_horizontal();
                }
                Ok((s, unreadable))
            })
            .collect::<Result<Vec<_>>>()?;
        let (samples, unreadable): (Vec<_>, Vec<_>) = samples.into_iter().unzip();
        Ok(DepthBatch { unreadable: unreadable.concat(), ..collate(&samples, cfg.imgsz, cfg.stride)? })
    }))
}

/// Settings of [`SyntheticDepth`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SyntheticDepthConfig {
    /// Number of images over all splits.
    pub images: usize,
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Seed. Image `i` depends on the seed and `i` only.
    pub seed: u64,
    /// Largest number of spheres in a scene. The smallest is 1, or 0 when this is 0.
    pub max_spheres: usize,
    /// Fraction of the pixels without a measured depth, as from a real sensor.
    pub dropout: f32,
    /// Fraction of the images in the validation split, at the end.
    pub val_fraction: f32,
}

impl Default for SyntheticDepthConfig {
    fn default() -> Self {
        SyntheticDepthConfig {
            images: 200,
            width: 640,
            height: 480,
            seed: 0,
            max_spheres: 4,
            dropout: 0.02,
            val_fraction: 0.2,
        }
    }
}

impl SyntheticDepthConfig {
    /// Fails when a setting is out of range.
    pub fn check(&self) -> Result<()> {
        if !(16..=8192).contains(&self.width) || !(16..=8192).contains(&self.height) {
            bail_cfg!(
                "synthetic images must have 16 to 8192 pixels per side, got {}x{}",
                self.width,
                self.height
            );
        }
        for (name, f) in [("dropout", self.dropout), ("val_fraction", self.val_fraction)] {
            if !(0.0..=1.0).contains(&f) {
                bail_cfg!("{name} must be in [0, 1], got {f}");
            }
        }
        Ok(())
    }

    fn split_range(&self, split: Split) -> std::ops::Range<usize> {
        let val = ((self.images as f64 * f64::from(self.val_fraction)).round() as usize).min(self.images);
        match split {
            Split::Train => 0..self.images - val,
            Split::Val => self.images - val..self.images,
            Split::Test => self.images..self.images,
        }
    }
}

type Vec3 = [f32; 3];

fn dot(a: Vec3, b: Vec3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

struct Sphere {
    centre: Vec3,
    radius: f32,
    color: Vec3,
}

/// Direction to the light, of length 1.
const LIGHT: Vec3 = [-0.48, -0.64, -0.6];
/// Colour that far surfaces fade to.
const HAZE: Vec3 = [170.0, 185.0, 205.0];

/// A room seen by a camera at the origin that looks along `z`, with `y` pointing down: a floor, a wall across the view,
/// and spheres on the floor. Lengths are in metres.
struct Scene {
    floor_y: f32,
    /// The wall is where `z + slope * x = distance`.
    wall: [f32; 2],
    colors: [Vec3; 2],
    spheres: Vec<Sphere>,
}

impl Scene {
    fn random(rng: &mut Rng, max_spheres: usize) -> Scene {
        let mut color = |s: f32, v: f32| hsv_to_rgb(rng.f32(), s, v).map(|c| c * 255.0);
        let colors = [color(0.25, 0.7), color(0.3, 0.85)];
        let floor_y = rng.uniform(1.0, 1.8);
        let wall = [rng.uniform(5.0, 9.0), rng.uniform(-0.35, 0.35)];
        let count = if max_spheres == 0 { 0 } else { 1 + rng.below(max_spheres) };
        let spheres = (0..count)
            .map(|_| {
                let radius = rng.uniform(0.25, 0.75);
                // Far enough to be in view, and in front of the wall.
                let z = rng.uniform((2.5 * (floor_y - radius)).max(1.8), 4.2);
                let color = hsv_to_rgb(rng.f32(), rng.uniform(0.5, 0.9), 0.9).map(|c| c * 255.0);
                Sphere { centre: [rng.uniform(-0.45, 0.45) * z, floor_y - radius, z], radius, color }
            })
            .collect();
        Scene { floor_y, wall, colors, spheres }
    }

    /// The depth and colour of what the ray through `(x, y, 1)` meets first.
    fn trace(&self, x: f32, y: f32) -> (f32, Vec3) {
        // Two shades in a one-metre pattern, whose size in the image shows the distance.
        let shade = |a: f32, b: f32| if (a.floor() + b.floor()).rem_euclid(2.0) == 0.0 { 1.0 } else { 0.7 };
        let wall = self.wall[0] / (1.0 + self.wall[1] * x);
        let floor = if y > 0.0 { self.floor_y / y } else { f32::INFINITY };
        let (mut depth, mut color, mut light) = if floor < wall {
            (floor, self.colors[0], shade(floor * x, floor))
        } else {
            (wall, self.colors[1], shade(wall * x, 0.0))
        };
        let ray = [x, y, 1.0];
        for s in &self.spheres {
            let (a, b) = (dot(ray, ray), dot(ray, s.centre));
            let disc = b * b - a * (dot(s.centre, s.centre) - s.radius * s.radius);
            if disc <= 0.0 {
                continue;
            }
            let t = (b - disc.sqrt()) / a;
            if t < depth {
                let normal = [0, 1, 2].map(|i| (t * ray[i] - s.centre[i]) / s.radius);
                (depth, color, light) = (t, s.color, 0.35 + 0.65 * dot(normal, LIGHT).max(0.0));
            }
        }
        let clear = 1.0 / (1.0 + 0.08 * depth);
        (depth, [0, 1, 2].map(|i| color[i] * light * clear + HAZE[i] * (1.0 - clear)))
    }
}

/// Image `index` of a synthetic dataset and its exact depth map.
pub fn generate_depth(cfg: &SyntheticDepthConfig, index: usize) -> Result<DepthSample> {
    cfg.check()?;
    let mut rng = Rng::derive(&[cfg.seed, index as u64, 0xDE97]);
    let scene = Scene::random(&mut rng, cfg.max_spheres);
    let (w, h) = (cfg.width, cfg.height);
    // The camera sees 64 degrees along the longer side.
    let focal = 0.8 * w.max(h) as f32;
    let mut image = Image::new(w, h, [0; 3]);
    let mut data = Vec::with_capacity(w as usize * h as usize);
    for (i, rgb) in image.data.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        let (px, py) = (i as u32 % w, i as u32 / w);
        let ray = |p: u32, size: u32| (p as f32 + 0.5 - 0.5 * size as f32) / focal;
        let (depth, color) = scene.trace(ray(px, w), ray(py, h));
        rgb.iter_mut().zip(color).for_each(|(p, c)| *p = c.round().clamp(0.0, 255.0) as u8);
        data.push(if rng.chance(cfg.dropout) { 0.0 } else { depth });
    }
    Ok(DepthSample { image, depth: DepthMap { width: w, height: h, data } })
}

/// Rendered rooms with a floor, a wall and spheres, whose depth is known exactly. Images are drawn on
/// [`DepthDataset::get`], with the same pixels and depths on every computer.
#[derive(Clone, Debug)]
pub struct SyntheticDepth {
    cfg: SyntheticDepthConfig,
    range: std::ops::Range<usize>,
}

impl SyntheticDepth {
    /// One split of the dataset.
    pub fn new(cfg: SyntheticDepthConfig, split: Split) -> Result<Self> {
        cfg.check()?;
        let range = cfg.split_range(split);
        Ok(SyntheticDepth { cfg, range })
    }
}

impl DepthDataset for SyntheticDepth {
    fn len(&self) -> usize {
        self.range.len()
    }
    fn get(&self, index: usize) -> Result<DepthSample> {
        if index >= self.len() {
            return Err(DataError::OutOfRange { index, len: self.len() });
        }
        generate_depth(&self.cfg, self.range.start + index)
    }
}

/// Writes the synthetic dataset to the empty or new folder `dir`, with depths in millimetres. [`open_depth`] reads it.
pub fn write_depth(cfg: &SyntheticDepthConfig, dir: &Path, format: ImageFormat) -> Result<()> {
    cfg.check()?;
    let claim = crate::unfinished::claim(dir)?;
    for kind in ["images", "depths"] {
        for split in ["train", "val"] {
            mkdir(&dir.join(kind).join(split))?;
        }
    }
    let train = cfg.split_range(Split::Train).len();
    (0..cfg.images).into_par_iter().try_for_each(|i| {
        let s = generate_depth(cfg, i)?;
        let split = if i < train { "train" } else { "val" };
        let image = dir.join("images").join(split).join(format!("{i:06}.{}", format.extension()));
        write_image(&s.image, &image, format)?;
        write_io(&depth_path_for(&image), encode_depth(&s.depth, DepthUnits::default().depth_scale)?)
    })?;
    claim.finish()
}

#[cfg(test)]
mod tests;
