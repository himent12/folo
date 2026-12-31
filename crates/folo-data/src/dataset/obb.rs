//! Rotated-box (OBB) datasets: YOLO-OBB labels, a loader with rotation-aware augmentation, and synthetic shapes.
//!
//! A label line is `class x1 y1 x2 y2 x3 y3 x4 y4`: the four corners, divided by the image width and height (the
//! DOTA export of Ultralytics). A detection line, `class cx cy w h`, reads as an unrotated box, so ordinary YOLO
//! datasets can train an OBB model too. Labels keep their corners, because a rectangle in normalised coordinates is a
//! parallelogram unless the image is square: [`ObbLabel::to_box`] turns them into a pixel [`ObbBox`].
//!
//! ```no_run
//! use folo_data::dataset::obb::{ObbLoader, ObbLoaderConfig, open_obb};
//! use std::sync::Arc;
//!
//! # fn main() -> folo_data::Result<()> {
//! let ds = open_obb("DOTAv1/data.yaml")?;
//! let loader = ObbLoader::new(Arc::new(ds.train), ObbLoaderConfig { imgsz: 1024, ..Default::default() })?;
//! for batch in loader.epoch(0) {
//!     let batch = batch?;
//!     // batch.images: NCHW f32 in 0..1; batch.targets: per image, a class and a pixel ObbBox each
//!     assert_eq!(batch.targets.len(), batch.shape[0]);
//! }
//! # Ok(())
//! # }
//! ```

mod geometry;
mod loader;
mod synth;
#[cfg(test)]
mod tests;

pub use geometry::{ObbBox, quad_intersection_area};
pub use loader::{ObbBatch, ObbEpoch, ObbLoader, ObbLoaderConfig, ObbSample, aerial_augment, unletterbox};
pub use synth::{OBB_SHAPES, SyntheticObb, SyntheticObbConfig, write_synthetic_obb};

use super::batching::probe_images;
use super::labels::{LineError, MAX_CLASSES, check_class_range, parse_class_f32, parse_finite, strip_bom};
use super::yolo::{LabelPaths, YoloScan, find_yaml, looks_like_yolo_dir, scan_dir, scan_yaml};
use super::{IssueKind, LoadReport, Split, default_names, guarded_is_file};
use crate::error::{DataError, Result, bail_fmt, read_string_guarded};
use crate::image::read_image;
use rayon::prelude::*;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// How far outside `[0, 1]` a corner may lie before its file counts as broken. Corners within it are clipped.
const COORD_TOLERANCE: f32 = 0.01;

crate::data_structs! {
    /// One line of a YOLO-OBB label file.
    [Copy] ObbLabel {
        pub class: u32 => "Class id.",
        pub corners: [[f32; 2]; 4] => "The corners in order around the box, `x` divided by the image width and `y` by its height.",
    }
    /// A rotated box and its class.
    [Copy] ObbTarget {
        pub class: u32 => "Class id.",
        pub bbox: ObbBox => "The box in pixels, in [`ObbBox::canonical`] form.",
    }
}

impl ObbLabel {
    /// The label of `b` in a `width x height` image.
    pub fn from_box(class: u32, b: &ObbBox, width: u32, height: u32) -> Self {
        let (w, h) = (f64::from(width), f64::from(height));
        ObbLabel { class, corners: b.corners_f64().map(|[x, y]| [(x / w) as f32, (y / h) as f32]) }
    }

    /// The box in pixels of a `width x height` image, or `None` when the corners are nearly on one line there.
    pub fn to_box(&self, width: u32, height: u32) -> Option<ObbBox> {
        let (w, h) = (f64::from(width), f64::from(height));
        ObbBox::from_corners_f64(&self.corners.map(|[x, y]| [f64::from(x) * w, f64::from(y) * h]))
    }
}

fn parse_obb_line(
    line: &str,
    num_classes: Option<usize>,
) -> std::result::Result<(ObbLabel, bool), (LineError, String)> {
    let mut v = [0f32; 9];
    let mut n = 0;
    for tok in line.split_ascii_whitespace() {
        let value = parse_finite(tok)?;
        if let Some(slot) = v.get_mut(n) {
            *slot = value;
        }
        n += 1;
    }
    let mut corners = match n {
        9 => std::array::from_fn(|i| [v[1 + 2 * i], v[2 + 2 * i]]),
        5 => {
            let [_, cx, cy, w, h, ..] = v;
            if w < 0.0 || h < 0.0 {
                return Err((LineError::OutOfRange, format!("negative box size (w={w}, h={h})")));
            }
            let (hw, hh) = (0.5 * w, 0.5 * h);
            [[cx - hw, cy - hh], [cx + hw, cy - hh], [cx + hw, cy + hh], [cx - hw, cy + hh]]
        }
        _ => {
            let m =
                format!("expected 9 values (class x1 y1 x2 y2 x3 y3 x4 y4) or 5 (class cx cy w h), got {n}");
            return Err((LineError::Malformed, m));
        }
    };
    let class = check_class_range(parse_class_f32(v[0])?, num_classes)?;
    let mut clipped = false;
    for c in corners.iter_mut().flatten() {
        if !(-COORD_TOLERANCE..=1.0 + COORD_TOLERANCE).contains(c) {
            let m = format!("corner coordinate {c} is outside [0, 1]: labels must be normalised");
            return Err((LineError::OutOfRange, m));
        }
        let inside = c.clamp(0.0, 1.0);
        clipped |= (inside - *c).abs() > 1e-5;
        *c = inside;
    }
    Ok((ObbLabel { class, corners }, clipped))
}

/// Parses the text of a YOLO-OBB label file into its labels and warnings (duplicates dropped, corners clipped).
///
/// A malformed line, a class at or above `num_classes`, or a corner more than 1% outside the image is an error that
/// names the line, counted from 1.
pub fn parse_obb_labels(
    text: &str,
    num_classes: Option<usize>,
) -> std::result::Result<(Vec<ObbLabel>, Vec<String>), String> {
    let (mut out, mut clipped, mut duplicates) = (Vec::<ObbLabel>::new(), 0usize, 0usize);
    let mut seen = std::collections::HashSet::new();
    for (i, line) in strip_bom(text).lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        let (label, was_clipped) =
            parse_obb_line(line, num_classes).map_err(|(_, m)| format!("line {}: {m}", i + 1))?;
        // `+ 0.0` makes -0.0 and 0.0 the same key.
        if seen.insert((label.class, label.corners.map(|p| p.map(|v| (v + 0.0).to_bits())))) {
            clipped += usize::from(was_clipped);
            out.push(label);
        } else {
            duplicates += 1;
        }
    }
    let warnings = [(duplicates, "duplicate label(s) dropped"), (clipped, "label(s) clipped to the image")];
    Ok((out, warnings.into_iter().filter(|w| w.0 > 0).map(|(n, what)| format!("{n} {what}")).collect()))
}

/// The label file text of `labels`, one line each. Reading it back gives the same corners bit for bit.
pub fn format_obb_labels(labels: &[ObbLabel]) -> String {
    let mut text = String::with_capacity(labels.len() * 90);
    for l in labels {
        let _ = write!(text, "{}", l.class);
        for v in l.corners.iter().flatten() {
            let _ = write!(text, " {v}");
        }
        text.push('\n');
    }
    text
}

/// Random access to images with rotated boxes.
pub trait ObbSource: Send + Sync {
    /// Number of images.
    fn len(&self) -> usize;
    /// Whether there are no images.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Decodes image `index` with its boxes in pixels.
    fn get(&self, index: usize) -> Result<ObbSample>;
    /// Class names; `class` ids index into this.
    fn class_names(&self) -> &[String];
}

crate::data_structs! {
    /// One image of an [`ObbDataset`].
    @plain Clone, Debug, PartialEq ObbEntry {
        pub image: PathBuf => "Image file.",
        pub size: (u32, u32) => "`(width, height)` after EXIF orientation.",
        pub boxes: Vec<ObbTarget> => "The labelled boxes in pixels of this image.",
    }
    /// One split of an on-disk rotated-box dataset.
    @plain Clone, Debug ObbDataset {
        pub split: Split => "Which split this is.",
        pub classes: Vec<String> => "Class names.",
        pub entries: Vec<ObbEntry> => "The images, sorted by path.",
    }
    /// An opened rotated-box dataset ([`open_obb`]).
    @plain Clone, Debug LoadedObbDataset {
        pub root: PathBuf => "Dataset root directory.",
        pub classes: Vec<String> => "Class names.",
        pub train: ObbDataset => "Training split.",
        pub val: ObbDataset => "Validation split.",
        pub test: ObbDataset => "Test split (often empty).",
        pub report: LoadReport => "Problems found while loading. Images with a broken file or label are left out.",
    }
}

impl ObbSource for ObbDataset {
    fn len(&self) -> usize {
        self.entries.len()
    }
    fn get(&self, index: usize) -> Result<ObbSample> {
        let e = self.entries.get(index).ok_or(DataError::OutOfRange { index, len: self.entries.len() })?;
        Ok(ObbSample { image: read_image(&e.image)?, boxes: e.boxes.clone() })
    }
    fn class_names(&self) -> &[String] {
        &self.classes
    }
}

/// Opens a YOLO-OBB dataset: a `data.yaml`, or a folder with one or with `images/` and `labels/`.
///
/// Splits, class names and label paths work as in [`crate::open`]. An image without a label file is a background
/// image. A split folder may be called `val` or `valid`.
pub fn open_obb(path: impl AsRef<Path>) -> Result<LoadedObbDataset> {
    let path = path.as_ref();
    let scan = if guarded_is_file(path) {
        scan_yaml(path)?
    } else {
        crate::unfinished::check(path)?;
        match find_yaml(path) {
            Some(yaml) => scan_yaml(&yaml)?,
            None if looks_like_yolo_dir(path) => scan_dir(path),
            None => bail_fmt!(
                "no rotated-box dataset in {}: expected a data.yaml, or images/ + labels/ folders",
                crate::paths::shown(path)
            ),
        }
    };
    let YoloScan { root, names, mut splits, mut report, .. } = scan;
    let labels = LabelPaths::new(&root);
    let num_classes = names.as_ref().map(Vec::len);
    let mut built = Vec::with_capacity(3);
    for split in Split::ALL {
        let images = probe_images(splits.remove(&split).unwrap_or_default(), &mut report)?;
        let read: Vec<_> = images
            .into_par_iter()
            .map(|e| {
                let label = labels.of(&e.image);
                let size = e.size.expect("probed images have a size");
                let parsed = if guarded_is_file(&label) {
                    read_string_guarded(&label)
                        .map_err(|e| e.to_string())
                        .and_then(|text| parse_obb_labels(&text, num_classes))
                } else {
                    Ok((Vec::new(), Vec::new()))
                };
                (e.image, label, size, parsed)
            })
            .collect();
        let mut entries = Vec::with_capacity(read.len());
        for (image, label, size, parsed) in read {
            let (lines, mut warnings) = match parsed {
                Ok(p) => p,
                Err(m) => {
                    report.push(IssueKind::BrokenLabel, label, m);
                    report.record_skipped_label_image();
                    continue;
                }
            };
            let boxes: Vec<ObbTarget> = lines
                .iter()
                .filter_map(|l| Some(ObbTarget { class: l.class, bbox: l.to_box(size.0, size.1)? }))
                .collect();
            if boxes.len() < lines.len() {
                warnings.push(format!("{} zero-size box(es) dropped", lines.len() - boxes.len()));
            }
            for w in warnings {
                report.push(IssueKind::LabelWarning, &label, w);
            }
            entries.push(ObbEntry { image, size, boxes });
        }
        built.push(entries);
    }
    let classes = names.unwrap_or_else(|| {
        let boxes = built.iter().flatten().flat_map(|e| &e.boxes);
        default_names(boxes.map(|b| b.class as usize + 1).max().unwrap_or(0))
    });
    debug_assert!(classes.len() <= MAX_CLASSES);
    let mut next = |split| ObbDataset {
        split,
        classes: classes.clone(),
        entries: std::mem::take(&mut built[split as usize]),
    };
    let (train, val, test) = (next(Split::Train), next(Split::Val), next(Split::Test));
    Ok(LoadedObbDataset { root, classes, train, val, test, report })
}
