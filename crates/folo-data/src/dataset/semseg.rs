//! Semantic segmentation datasets: one PNG per image whose pixels are class IDs.
//!
//! The mask of `images/train/a.jpg` is `masks/train/a.png`: one channel, as large as the image, with
//! [`IGNORE_INDEX`] where no class is given. `data.yaml` can set `masks_dir`, `ignore_index` and `label_mapping`.

use super::task::{Problem, TaskLoaderConfig, Unreadable, epoch_samples, letterbox_all, probe_entry};
use super::{IssueKind, LoadReport, Split, read_classes_file, yolo};
use crate::convert::{format_yolo_yaml, mkdir};
use crate::error::{DataError, Result, bail_cfg, bail_fmt, read_guarded, read_string_guarded, write_io};
use crate::image::{Image, ImageFormat, header_reader, read_image, write_image};
use crate::letterbox::Letterbox;
use crate::synthetic::{SyntheticConfig, polygons::generate_seg};
use rayon::prelude::*;
use serde_yaml::Value;
use std::ffi::OsStr;
use std::io::Read as _;
use std::path::{Path, PathBuf};

/// The mask value of pixels without a class. They count neither for training nor for the metrics.
pub const IGNORE_INDEX: u8 = 255;

/// The class of every pixel of an image.
#[derive(Clone, PartialEq, Eq)]
pub struct ClassMask {
    width: usize,
    height: usize,
    data: Vec<u8>,
}

impl std::fmt::Debug for ClassMask {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ClassMask({}x{})", self.width, self.height)
    }
}

impl ClassMask {
    /// A mask of one class.
    pub fn new(width: usize, height: usize, class: u8) -> Self {
        let pixels = width.checked_mul(height).expect("mask dimensions overflow");
        ClassMask { width, height, data: vec![class; pixels] }
    }

    /// Wraps one class ID per pixel, row by row. Fails if the length does not match.
    pub fn from_raw(width: usize, height: usize, data: Vec<u8>) -> Result<Self> {
        if width.checked_mul(height) != Some(data.len()) {
            bail_cfg!("a {width}x{height} mask needs one value per pixel, got {}", data.len());
        }
        Ok(ClassMask { width, height, data })
    }

    /// Width in pixels.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Height in pixels.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Class IDs, row by row.
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// The class IDs without their size.
    pub fn into_data(self) -> Vec<u8> {
        self.data
    }

    /// The class of pixel `(x, y)`.
    ///
    /// # Panics
    /// If the pixel is outside the mask.
    pub fn get(&self, x: usize, y: usize) -> u8 {
        assert!(x < self.width && y < self.height, "({x}, {y}) is outside {self:?}");
        self.data[y * self.width + x]
    }

    /// Mirrors the mask left to right.
    pub fn flip_horizontal(&mut self) {
        self.data.chunks_exact_mut(self.width.max(1)).for_each(<[u8]>::reverse);
    }

    /// The mask fitted into the network input like its image, with `fill` in the padding. Each pixel takes the class
    /// of the nearest pixel centre, so no class appears that the mask does not have.
    ///
    /// # Panics
    /// If the geometry was computed for another size.
    pub fn letterbox(&self, lb: &Letterbox, fill: u8) -> ClassMask {
        assert_eq!(
            [self.width, self.height],
            lb.orig.map(|v| v as usize),
            "letterbox geometry computed for another size"
        );
        let (left, top, rw, rh) = lb.checked_window();
        let [ow, oh] = lb.out.map(|v| v as usize);
        let mut out = ClassMask::new(ow, oh, fill);
        let columns: Vec<usize> = (0..rw).map(|x| nearest(x, self.width, rw)).collect();
        for y in 0..rh {
            let src = &self.data[nearest(y, self.height, rh) * self.width..][..self.width];
            let dst = &mut out.data[(top + y) * ow + left..][..rw];
            for (d, &x) in dst.iter_mut().zip(&columns) {
                *d = src[x];
            }
        }
        out
    }

    /// Decodes a PNG of class IDs. Gray images give their values and palette images their indices, at 1, 2, 4 or 8
    /// bits per pixel. Images with more channels or 16 bits are refused.
    pub fn decode_png(bytes: &[u8]) -> Result<Self> {
        let error = |m: String| DataError::image(PathBuf::new(), m);
        let header = PngHeader::read(bytes).map_err(error)?;
        let mut reader = header_reader(std::io::Cursor::new(header.gray_png(bytes)));
        reader.set_format(image::ImageFormat::Png);
        let image::DynamicImage::ImageLuma8(gray) = reader.decode().map_err(|e| error(e.to_string()))? else {
            return Err(error("the mask did not decode to one channel".into()));
        };
        let mut data = gray.into_raw();
        // The decoder stretches fewer than 8 bits to the whole range.
        let step = 255 / ((1u16 << header.depth) - 1) as u8;
        if step > 1 {
            data.iter_mut().for_each(|v| *v /= step);
        }
        ClassMask::from_raw(header.width as usize, header.height as usize, data)
    }

    /// Reads a PNG file of class IDs ([`ClassMask::decode_png`]).
    pub fn read_png(path: &Path) -> Result<Self> {
        ClassMask::decode_png(&read_guarded(path)?).map_err(|e| match e {
            DataError::Image { message, .. } => DataError::image(path, message),
            other => other,
        })
    }

    /// The mask as an 8-bit gray PNG.
    pub fn encode_png(&self) -> Result<Vec<u8>> {
        use image::ImageEncoder;
        let mut out = Vec::new();
        image::codecs::png::PngEncoder::new(&mut out)
            .write_image(&self.data, self.width as u32, self.height as u32, image::ExtendedColorType::L8)
            .map_err(|e| DataError::image(PathBuf::new(), e))?;
        Ok(out)
    }

    /// Writes the mask as an 8-bit gray PNG file.
    pub fn write_png(&self, path: &Path) -> Result<()> {
        write_io(path, self.encode_png()?)
    }
}

const PNG_SIGNATURE: [u8; 8] = *b"\x89PNG\r\n\x1a\n";
/// The bytes of the signature and the header chunk.
const PNG_HEADER_LEN: usize = 33;

/// The header of a PNG with one value per pixel.
#[derive(Clone, Copy, Debug, PartialEq)]
struct PngHeader {
    width: u32,
    height: u32,
    /// Bits per pixel: 1, 2, 4 or 8.
    depth: u8,
}

fn crc32(bytes: &[u8]) -> u32 {
    let byte = |c: u32, b: &u8| {
        (0..8).fold(c ^ u32::from(*b), |c, _| (c >> 1) ^ (0xEDB8_8320 & (c & 1).wrapping_neg()))
    };
    !bytes.iter().fold(!0, byte)
}

impl PngHeader {
    fn read(bytes: &[u8]) -> Result<Self, String> {
        let head = bytes
            .get(..PNG_HEADER_LEN)
            .filter(|h| h.starts_with(&PNG_SIGNATURE) && h[8..16] == *b"\0\0\0\x0dIHDR")
            .ok_or("masks must be PNG files")?;
        let word = |at: usize| u32::from_be_bytes(head[at..at + 4].try_into().expect("four bytes"));
        if crc32(&head[12..29]) != word(29) {
            return Err("the PNG header is corrupt".into());
        }
        let (width, height, depth, color) = (word(16), word(20), head[24], head[25]);
        let gray_or_palette = matches!(color, 0 | 3);
        if width == 0 || height == 0 {
            Err("the mask has zero size".into())
        } else if gray_or_palette && matches!(depth, 1 | 2 | 4 | 8) {
            Ok(PngHeader { width, height, depth })
        } else if gray_or_palette {
            Err(format!("masks need one class ID of at most 8 bits per pixel, this one has {depth} bits"))
        } else {
            Err("masks need one class ID per pixel, this one has color or alpha channels".into())
        }
    }

    /// The same pixels as a gray PNG without other chunks. A palette would otherwise be applied, and two of its
    /// entries can have the same color.
    fn gray_png(&self, bytes: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(bytes.len());
        out.extend_from_slice(&bytes[..PNG_HEADER_LEN]);
        out[25] = 0;
        let crc = crc32(&out[12..29]);
        out[29..33].copy_from_slice(&crc.to_be_bytes());
        let mut rest = &bytes[PNG_HEADER_LEN..];
        while let Some((len, tail)) = rest.split_first_chunk::<4>() {
            // Length, type, data and checksum. A cut file keeps what it has, and the decoder reports it.
            let whole = (u32::from_be_bytes(*len) as usize).saturating_add(12).min(rest.len());
            if tail.starts_with(b"IDAT") || tail.starts_with(b"IEND") {
                out.extend_from_slice(&rest[..whole]);
            }
            rest = &rest[whole..];
        }
        out
    }
}

/// An image and the class of each of its pixels.
#[derive(Clone, Debug, PartialEq)]
pub struct SemSegSample {
    /// The picture.
    pub image: Image,
    /// Its classes. As large as the image.
    pub mask: ClassMask,
}

impl SemSegSample {
    /// Mirrors the image and its mask.
    pub fn flip_horizontal(&mut self) {
        crate::augment::flip_lr_image(&mut self.image);
        self.mask.flip_horizontal();
    }
}

/// Random access to images with class masks.
pub trait SemSegDataset: Send + Sync {
    /// Number of images.
    fn len(&self) -> usize;
    /// Whether there are no images.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Decodes image `index` and its mask. Every pixel of the mask is a class or [`SemSegDataset::ignore_index`].
    fn get(&self, index: usize) -> Result<SemSegSample>;
    /// Class names, indexed by the values of the masks.
    fn class_names(&self) -> &[String];
    /// The value of pixels without a class.
    fn ignore_index(&self) -> u8 {
        IGNORE_INDEX
    }
}

/// One image file and its mask.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SemSegEntry {
    /// Image file.
    pub image: PathBuf,
    /// Mask file.
    pub mask: PathBuf,
    /// `(width, height)` of both, after EXIF orientation of the image.
    pub size: (u32, u32),
}

/// What the values in mask files mean.
#[derive(Clone, Debug, PartialEq)]
struct ClassIds {
    names: Vec<String>,
    ignore: u8,
    /// The class of each value in the files, from `label_mapping`.
    map: [u8; 256],
}

impl ClassIds {
    /// Turns the values of a file into classes. Fails on values without a class.
    fn apply(&self, mask: &mut ClassMask) -> Result<(), String> {
        let mut seen = [false; 256];
        for v in &mut mask.data {
            seen[usize::from(*v)] = true;
            *v = self.map[usize::from(*v)];
        }
        let known = |class: u8| usize::from(class) < self.names.len() || class == self.ignore;
        match (0..=255u8).find(|&v| seen[usize::from(v)] && !known(self.map[usize::from(v)])) {
            None => Ok(()),
            Some(v) => Err(format!(
                "value {v} is not one of the {} classes and not the ignore index {}",
                self.names.len(),
                self.ignore
            )),
        }
    }
}

/// One split of an on-disk dataset. Images and masks are decoded on [`SemSegDataset::get`].
#[derive(Clone, Debug)]
pub struct SemSegFiles {
    ids: ClassIds,
    entries: Vec<SemSegEntry>,
}

impl SemSegFiles {
    /// The images and their masks.
    pub fn entries(&self) -> &[SemSegEntry] {
        &self.entries
    }
}

impl SemSegDataset for SemSegFiles {
    fn len(&self) -> usize {
        self.entries.len()
    }
    fn get(&self, index: usize) -> Result<SemSegSample> {
        let e = self.entries.get(index).ok_or(DataError::OutOfRange { index, len: self.entries.len() })?;
        let image = read_image(&e.image)?;
        let mut mask = ClassMask::read_png(&e.mask)?;
        same_size((image.width, image.height), (mask.width as u32, mask.height as u32))
            .and_then(|()| self.ids.apply(&mut mask))
            .map_err(|m| DataError::image(&e.mask, m))?;
        Ok(SemSegSample { image, mask })
    }
    fn class_names(&self) -> &[String] {
        &self.ids.names
    }
    fn ignore_index(&self) -> u8 {
        self.ids.ignore
    }
}

fn same_size(image: (u32, u32), mask: (u32, u32)) -> Result<(), String> {
    if image != mask {
        return Err(format!("the mask is {}x{} but its image is {}x{}", mask.0, mask.1, image.0, image.1));
    }
    Ok(())
}

/// The pixel whose area holds the centre of pixel `i` after scaling `from` pixels to `to`.
fn nearest(i: usize, from: usize, to: usize) -> usize {
    // Wide enough for every size of an image, also where `usize` has 32 bits.
    ((2 * i as u128 + 1) * from as u128 / (2 * to as u128)) as usize
}

/// An opened dataset: its splits, class names and the problems found while loading.
#[derive(Clone, Debug)]
pub struct LoadedSemSeg {
    /// Dataset root directory.
    pub root: PathBuf,
    /// Class names.
    pub classes: Vec<String>,
    /// The mask value of pixels without a class.
    pub ignore_index: u8,
    /// Training split.
    pub train: SemSegFiles,
    /// Validation split.
    pub val: SemSegFiles,
    /// Test split (often empty).
    pub test: SemSegFiles,
    /// Problems found. Images that cannot be read or have no usable mask are left out.
    pub report: LoadReport,
}

/// The keys of `data.yaml` about masks.
struct MaskKeys {
    dir: PathBuf,
    ignore: u8,
    map: [u8; 256],
    /// What `label_mapping` says, also about values that no mask can hold.
    given: Vec<(i64, u8)>,
}

impl MaskKeys {
    fn parse(yaml: &Value) -> Result<Self, String> {
        let dir = match yaml.get("masks_dir") {
            None | Some(Value::Null) => "masks",
            Some(v) => v.as_str().filter(|s| !s.is_empty()).ok_or("`masks_dir` must be a folder")?,
        };
        let ignore = match yaml.get("ignore_index") {
            None | Some(Value::Null) => IGNORE_INDEX,
            Some(v) => {
                v.as_u64().and_then(|v| u8::try_from(v).ok()).ok_or("`ignore_index` must be in 0..=255")?
            }
        };
        let mut map = std::array::from_fn(|v| v as u8);
        let mut given = Vec::new();
        let mapping = match yaml.get("label_mapping") {
            None | Some(Value::Null) => &serde_yaml::Mapping::new(),
            Some(v) => v.as_mapping().ok_or("`label_mapping` must map mask values to classes")?,
        };
        for (from, to) in mapping {
            let from = (from.as_i64().or_else(|| from.as_str()?.trim().parse().ok()))
                .ok_or_else(|| format!("`label_mapping` has {from:?}, which is not a mask value"))?;
            let to = match (to.as_str(), to.as_u64().and_then(|v| u8::try_from(v).ok())) {
                (Some("ignore_label"), _) => ignore,
                (_, Some(class)) => class,
                _ => return Err(format!("`label_mapping` gives {from} the class {to:?}")),
            };
            given.push((from, to));
            // Cityscapes lists -1, which no 8-bit mask can hold.
            if let Ok(from) = usize::try_from(from)
                && let Some(slot) = map.get_mut(from)
            {
                *slot = to;
            }
        }
        Ok(MaskKeys { dir: dir.into(), ignore, map, given })
    }
}

/// The mask of an image: its last `images` folder becomes `masks_dir` and the extension `.png`. `None` when the image
/// is not in such a folder.
fn mask_path_for(image: &Path, masks_dir: &Path) -> Option<PathBuf> {
    let parts: Vec<_> = image.components().collect();
    let at =
        parts[..parts.len().checked_sub(1)?].iter().rposition(|c| c.as_os_str() == OsStr::new("images"))?;
    let mut mask: PathBuf = parts[..at].iter().collect();
    mask.push(masks_dir);
    mask.extend(&parts[at + 1..]);
    mask.set_extension("png");
    Some(mask)
}

fn read_entry(image: PathBuf, masks_dir: &Path) -> Result<SemSegEntry, Problem> {
    let size = probe_entry(&image)?;
    let Some(mask) = mask_path_for(&image, masks_dir) else {
        let m = "the image is not in an `images` folder, so it has no mask".into();
        return Err((IssueKind::BrokenLabel, image, m));
    };
    let checked = || {
        if !super::guarded_is_file(&mask) {
            return Err(format!("no mask for {}", crate::paths::shown(&image)));
        }
        let mut head = Vec::with_capacity(PNG_HEADER_LEN);
        crate::guard::check(&mask)
            .and_then(|()| std::fs::File::open(&mask))
            .and_then(|f| f.take(PNG_HEADER_LEN as u64).read_to_end(&mut head))
            .map_err(|e| e.to_string())?;
        let header = PngHeader::read(&head)?;
        same_size(size, (header.width, header.height))
    };
    match checked() {
        Ok(()) => Ok(SemSegEntry { image, mask, size }),
        Err(m) => Err((IssueKind::BrokenLabel, mask, m)),
    }
}

/// Opens a semantic segmentation dataset: a `data.yaml`, or the folder that holds one or has `images/`, `masks/` and
/// `classes.txt`.
///
/// The YAML has the keys of a YOLO dataset and three optional ones: `masks_dir` (default `masks`) and `label_mapping`,
/// which Ultralytics reads too, and `ignore_index` (default [`IGNORE_INDEX`]). `label_mapping` goes from the values in the
/// files to classes or to `ignore_label`. Values without an entry stay as they are.
pub fn open_semseg(path: impl AsRef<Path>) -> Result<LoadedSemSeg> {
    open_semseg_splits(path, &Split::ALL)
}

/// [`open_semseg`] for some of the splits. The others stay empty, and the report does not count their images. Their folders
/// are still listed, but none of their files is opened.
pub fn open_semseg_splits(path: impl AsRef<Path>, wanted: &[Split]) -> Result<LoadedSemSeg> {
    let path = path.as_ref();
    let shown = crate::paths::shown(path);
    let yaml = if path.is_dir() {
        crate::unfinished::check(path)?;
        yolo::find_yaml(path)
    } else {
        Some(path.to_path_buf())
    };
    let (scan, keys) = match &yaml {
        Some(file) => {
            let text = read_string_guarded(file)?;
            crate::unfinished::check(crate::paths::parent_dir(file))?;
            let keys = serde_yaml::from_str(super::labels::strip_bom(&text))
                .map_err(|e| DataError::Format(format!("{shown}: invalid YAML: {e}")))?;
            (yolo::scan_yaml(file)?, keys)
        }
        None => (yolo::scan_dir(path), Value::Null),
    };
    let keys = MaskKeys::parse(&keys).map_err(|m| DataError::Format(format!("{shown}: {m}")))?;
    let yolo::YoloScan { root, names, mut splits, mut report, .. } = scan;
    let from_file = || {
        let file = root.join("classes.txt");
        file.is_file().then(|| read_classes_file(&file, &mut report, true)).flatten()
    };
    let Some(names) = names.or_else(from_file).filter(|n| !n.is_empty()) else {
        bail_fmt!("{shown}: masks need class names, as `names` in data.yaml or in classes.txt");
    };
    if names.len() > usize::from(keys.ignore) {
        bail_fmt!(
            "{shown}: the ignore index {} is one of the {} classes. Give pixels without a class another value with \
             `label_mapping`",
            keys.ignore,
            names.len()
        );
    }
    let known = |to: u8| usize::from(to) < names.len() || to == keys.ignore;
    if let Some((from, to)) = keys.given.iter().find(|(_, to)| !known(*to)) {
        bail_fmt!(
            "{shown}: `label_mapping` gives {from} the class {to}, but there are {} classes",
            names.len()
        );
    }
    let ids = ClassIds { names, ignore: keys.ignore, map: keys.map };
    let no_images = splits.values().all(Vec::is_empty);
    splits.retain(|split, _| wanted.contains(split));
    let (mut found, mut kept) = (0, 0);
    let [train, val, test] = Split::ALL.map(|split| {
        let images = splits.remove(&split).unwrap_or_default();
        found += images.len();
        let read: Vec<_> = images.into_par_iter().map(|image| read_entry(image, &keys.dir)).collect();
        let mut entries = Vec::with_capacity(read.len());
        for entry in read {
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
        kept += entries.len();
        SemSegFiles { ids: ids.clone(), entries }
    });
    if kept == 0 && (found > 0 || no_images) {
        let example = report.issues.last();
        let example =
            example.map(|i| format!(", for example {}: {}", crate::paths::shown(&i.path), i.message));
        bail_fmt!("{shown}: none of {found} images has a usable mask{}", example.unwrap_or_default());
    }
    Ok(LoadedSemSeg { root, classes: ids.names, ignore_index: ids.ignore, train, val, test, report })
}

/// A batch ready for the network.
#[derive(Clone, Debug)]
pub struct SemSegBatch {
    /// `[B, 3, imgsz, imgsz]` RGB values in `0..=1`.
    pub images: Vec<f32>,
    /// The shape of `images`.
    pub shape: [usize; 4],
    /// `[B, imgsz, imgsz]` classes. The padding has [`SemSegBatch::ignore_index`].
    pub masks: Vec<u8>,
    /// The value of pixels without a class.
    pub ignore_index: u8,
    /// Per image, how it was fitted into the input. Maps predictions back to the original image.
    pub letterboxes: Vec<Letterbox>,
    /// Images that should be in this batch but could not be read. Others took their places.
    pub unreadable: Vec<Unreadable>,
}

/// Letterboxes samples into one square batch.
pub fn collate(samples: Vec<SemSegSample>, imgsz: u32, ignore_index: u8) -> Result<SemSegBatch> {
    for s in &samples {
        let [image, mask] = [(s.image.width, s.image.height), (s.mask.width as u32, s.mask.height as u32)];
        same_size(image, mask).map_err(DataError::Config)?;
    }
    let place = |s: SemSegSample, lb: &Letterbox| s.mask.letterbox(lb, ignore_index).data;
    let (images, shape, masks, letterboxes) = letterbox_all(samples, imgsz, |s| &s.image, place)?;
    let unreadable = Vec::new();
    Ok(SemSegBatch { images, shape, masks: masks.concat(), ignore_index, letterboxes, unreadable })
}

/// The batches of one epoch. They depend on the seed and the epoch only. The last batch can be smaller. The next
/// readable image takes the place of one that cannot be read ([`SemSegBatch::unreadable`]).
pub fn epoch_batches<'a>(
    dataset: &'a dyn SemSegDataset,
    cfg: &TaskLoaderConfig,
    epoch: usize,
) -> Result<impl ExactSizeIterator<Item = Result<SemSegBatch>> + 'a> {
    let imgsz = cfg.imgsz;
    let flip = |s: &mut SemSegSample| {
        s.flip_horizontal();
        Ok(())
    };
    let batches = epoch_samples(dataset.len(), |i| dataset.get(i), flip, *cfg, epoch)?;
    Ok(batches.map(move |batch| {
        let (samples, unreadable) = batch?;
        Ok(SemSegBatch { unreadable, ..collate(samples, imgsz, dataset.ignore_index())? })
    }))
}

/// The synthetic shapes of [`crate::synthetic`] with a class mask. Class 0 is the background and class `i + 1` the
/// shape `i`. Images are drawn on demand, and the same config always gives the same ones.
#[derive(Clone, Debug)]
pub struct SyntheticSemSeg {
    cfg: SyntheticConfig,
    classes: Vec<String>,
    indices: std::ops::Range<usize>,
}

impl SyntheticSemSeg {
    /// The `split` part of the dataset `cfg` describes.
    pub fn new(cfg: SyntheticConfig, split: Split) -> Result<Self> {
        cfg.check()?;
        let classes: Vec<_> =
            std::iter::once("background".to_string()).chain(cfg.class_names().iter().cloned()).collect();
        if classes.len() > usize::from(IGNORE_INDEX) {
            bail_cfg!("a mask holds at most {IGNORE_INDEX} classes, got {}", classes.len());
        }
        let indices = cfg.split_range(split);
        Ok(SyntheticSemSeg { cfg, classes, indices })
    }

    fn sample(&self, index: usize) -> Result<SemSegSample> {
        let shapes = generate_seg(&self.cfg, index)?;
        let (w, h) = (shapes.image.width as usize, shapes.image.height as usize);
        let mut mask = ClassMask::new(w, h, 0);
        // In drawing order, so that a shape covers the ones before it.
        for shape in &shapes.labels {
            let covered = shape.mask(w, h);
            let Some([x0, y0, x1, y1]) = covered.bounds() else { continue };
            for y in y0..y1 {
                for x in (x0..x1).filter(|&x| covered.get(x, y)) {
                    mask.data[y * w + x] = shape.class as u8 + 1;
                }
            }
        }
        Ok(SemSegSample { image: shapes.image, mask })
    }
}

impl SemSegDataset for SyntheticSemSeg {
    fn len(&self) -> usize {
        self.indices.len()
    }
    fn get(&self, index: usize) -> Result<SemSegSample> {
        if index >= self.len() {
            return Err(DataError::OutOfRange { index, len: self.len() });
        }
        self.sample(self.indices.start + index)
    }
    fn class_names(&self) -> &[String] {
        &self.classes
    }
}

/// Writes the synthetic dataset to the empty or new folder `dir` and returns its `data.yaml`.
pub fn write_semseg(cfg: &SyntheticConfig, dir: &Path, format: ImageFormat) -> Result<PathBuf> {
    let [train, val] = [Split::Train, Split::Val].map(|s| SyntheticSemSeg::new(cfg.clone(), s));
    let (train, val) = (train?, val?);
    let claim = crate::unfinished::claim(dir)?;
    for (split, name) in [(&train, "train"), (&val, "val")] {
        let [images, masks] = ["images", "masks"].map(|kind| dir.join(kind).join(name));
        mkdir(&images)?;
        mkdir(&masks)?;
        (0..split.len()).into_par_iter().try_for_each(|i| {
            let (s, stem) = (split.get(i)?, format!("{:06}", split.indices.start + i));
            write_image(&s.image, &images.join(format!("{stem}.{}", format.extension())), format)?;
            s.mask.write_png(&masks.join(format!("{stem}.png")))
        })?;
    }
    let header =
        format!("# FOLO synthetic semantic segmentation dataset: {} images, seed {}", cfg.images, cfg.seed);
    let keys =
        format!("train: images/train\nval: images/val\nmasks_dir: masks\nignore_index: {IGNORE_INDEX}\n");
    let yaml = dir.join("data.yaml");
    write_io(&yaml, format_yolo_yaml(&header, &keys, &train.classes))?;
    claim.finish()?;
    Ok(yaml)
}

#[cfg(test)]
#[path = "semseg_tests.rs"]
mod tests;
