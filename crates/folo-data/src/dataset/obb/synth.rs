//! Synthetic rotated shapes with exact rotated boxes.

use super::{ObbBox, ObbLabel, ObbSample, ObbSource, ObbTarget, format_obb_labels, quad_intersection_area};
use crate::convert::{format_yolo_yaml, mkdir};
use crate::dataset::Split;
use crate::error::{DataError, Result, bail_cfg};
use crate::image::{ImageFormat, write_image};
use crate::rng::Rng;
use crate::synthetic::math::sin_cos;
use crate::synthetic::raster::Prim;
use crate::synthetic::{WrittenDataset, render_shapes};
use rayon::prelude::*;
use std::f32::consts::{PI, TAU};
use std::path::Path;

/// The shapes [`SyntheticObb`] can draw. Each fills its rotated box from side to side.
pub const OBB_SHAPES: [&str; 4] = ["bar", "ellipse", "arrow", "wedge"];

crate::data_structs! {
    /// Settings of the synthetic rotated-shapes dataset.
    #[serde(default)]
    @default SyntheticObbConfig {
        pub images: usize = 200 => "Number of images (train + val).",
        pub classes: Vec<String> = OBB_SHAPES.iter().map(|s| s.to_string()).collect() => "Class names, each one of [`OBB_SHAPES`]; class ids follow this order.",
        pub imgsz: u32 = 640 => "Width and height of each image in pixels.",
        pub seed: u64 => "Seed; the same seed gives byte-identical datasets.",
        pub min_objects: usize = 1 => "Fewest objects in an image (fewer when they do not fit).",
        pub max_objects: usize = 6 => "Most objects in an image.",
        pub long_side: [f32; 2] = [0.15, 0.45] => "Range of the long side, as a fraction of the image.",
        pub aspect: [f32; 2] = [1.6, 4.0] => "Range of long side / short side.",
        pub max_overlap: f32 = 0.1 => "Largest part of the smaller of two boxes that they may share.",
        pub val_fraction: f32 = 0.2 => "Fraction of images in the validation split.",
        pub grain: f32 = 5.0 => "Sensor grain amplitude in 8-bit levels.",
    }
}

impl SyntheticObbConfig {
    /// Fails with [`DataError::Config`] when the generator cannot use this config.
    pub fn check(&self) -> Result<()> {
        self.kinds().map(drop)
    }

    fn kinds(&self) -> Result<Vec<usize>> {
        if self.classes.is_empty() {
            bail_cfg!("synthetic dataset needs at least one class");
        }
        crate::synthetic::check_names(&self.classes)?;
        if self.imgsz < 32 {
            bail_cfg!("synthetic imgsz must be at least 32, got {}", self.imgsz);
        }
        if self.min_objects > self.max_objects {
            bail_cfg!("min_objects must not exceed max_objects");
        }
        let ([lo, hi], [a0, a1]) = (self.long_side, self.aspect);
        if !(lo > 0.0 && lo <= hi && hi <= 0.9) {
            bail_cfg!("long_side must be a range inside (0, 0.9], got {lo}..{hi}");
        }
        if !(a0 >= 1.0 && a0 <= a1 && a1 <= 50.0) {
            bail_cfg!("aspect must be a range inside [1, 50], got {a0}..{a1}");
        }
        for (name, f) in [("val_fraction", self.val_fraction), ("max_overlap", self.max_overlap)] {
            if !(0.0..=1.0).contains(&f) {
                bail_cfg!("{name} must be in [0, 1], got {f}");
            }
        }
        let known = OBB_SHAPES.join(", ");
        let find = |c: &String| {
            OBB_SHAPES
                .iter()
                .position(|s| s.eq_ignore_ascii_case(c))
                .ok_or_else(|| DataError::Config(format!("unknown rotated shape {c:?}; available: {known}")))
        };
        self.classes.iter().map(find).collect()
    }

    /// Number of training images; the rest are validation.
    pub fn train_count(&self) -> usize {
        let val = (self.images as f64 * f64::from(self.val_fraction)).round() as usize;
        self.images - val.min(self.images)
    }
}

/// The outline of shape `kind` in `b`, from sines and cosines that are the same on every platform.
fn outline(kind: usize, b: &ObbBox) -> Prim {
    let unit: Vec<[f32; 2]> = match OBB_SHAPES[kind] {
        "bar" => vec![[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]],
        "ellipse" => (0..32)
            .map(|i| {
                let (s, c) = sin_cos(TAU * i as f32 / 32.0);
                [c, s]
            })
            .collect(),
        "arrow" => {
            vec![[-1.0, -0.4], [0.2, -0.4], [0.2, -1.0], [1.0, 0.0], [0.2, 1.0], [0.2, 0.4], [-1.0, 0.4]]
        }
        _ => vec![[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0]],
    };
    let (s, c) = sin_cos(b.angle);
    let (hw, hh) = (0.5 * b.w, 0.5 * b.h);
    let place = |[x, y]: [f32; 2]| {
        let (u, v) = (x * hw, y * hh);
        [b.cx + u * c - v * s, b.cy + u * s + v * c]
    };
    Prim::Poly(unit.into_iter().map(place).collect())
}

fn layout(cfg: &SyntheticObbConfig, classes: usize, index: usize) -> (Vec<ObbTarget>, Rng) {
    let mut rng = Rng::derive(&[cfg.seed, index as u64, 0x0BB5]);
    let size = cfg.imgsz as f32;
    let n = cfg.min_objects + rng.below(cfg.max_objects - cfg.min_objects + 1);
    let mut boxes: Vec<ObbTarget> = Vec::with_capacity(n);
    for _ in 0..n {
        for _attempt in 0..32 {
            let class = rng.below(classes) as u32;
            let w = size * rng.uniform(cfg.long_side[0], cfg.long_side[1]);
            let h = (w / rng.uniform(cfg.aspect[0], cfg.aspect[1])).max(4.0);
            // Half the diagonal keeps every corner inside, whatever the angle.
            let r = 0.5 * (w * w + h * h).sqrt() + 1.0;
            if 2.0 * r >= size {
                continue;
            }
            let (cx, cy) = (rng.uniform(r, size - r), rng.uniform(r, size - r));
            let bbox = ObbBox::new(cx, cy, w, h, rng.uniform(0.0, PI));
            let clear = boxes.iter().all(|o| {
                let inter = quad_intersection_area(&o.bbox.corners_f64(), &bbox.corners_f64());
                inter <= f64::from(cfg.max_overlap * o.bbox.area().min(bbox.area()))
            });
            if clear {
                boxes.push(ObbTarget { class, bbox });
                break;
            }
        }
    }
    (boxes, rng)
}

/// One split of the dataset a [`SyntheticObbConfig`] describes, drawn on demand.
pub struct SyntheticObb {
    cfg: SyntheticObbConfig,
    kinds: Vec<usize>,
    range: std::ops::Range<usize>,
}

impl SyntheticObb {
    /// The `split` part of the dataset. The test split is empty.
    pub fn new(cfg: SyntheticObbConfig, split: Split) -> Result<Self> {
        let kinds = cfg.kinds()?;
        let range = match split {
            Split::Train => 0..cfg.train_count(),
            Split::Val => cfg.train_count()..cfg.images,
            Split::Test => cfg.images..cfg.images,
        };
        Ok(SyntheticObb { cfg, kinds, range })
    }
}

impl ObbSource for SyntheticObb {
    fn len(&self) -> usize {
        self.range.len()
    }

    fn get(&self, index: usize) -> Result<ObbSample> {
        if index >= self.len() {
            return Err(DataError::OutOfRange { index, len: self.len() });
        }
        let (mut boxes, mut rng) = layout(&self.cfg, self.kinds.len(), self.range.start + index);
        let shapes = boxes.iter().map(|t| vec![outline(self.kinds[t.class as usize], &t.bbox)]).collect();
        let image = render_shapes(self.cfg.imgsz, shapes, self.cfg.grain, &mut rng);
        boxes.iter_mut().for_each(|t| t.bbox = t.bbox.canonical());
        Ok(ObbSample { image, boxes })
    }

    fn class_names(&self) -> &[String] {
        &self.cfg.classes
    }
}

/// Writes the synthetic dataset to `dir` (which must be new or empty) in YOLO-OBB format, for
/// [`open_obb`](super::open_obb).
pub fn write_synthetic_obb(
    cfg: &SyntheticObbConfig,
    dir: &Path,
    format: ImageFormat,
) -> Result<WrittenDataset> {
    // Settings are checked before the folder is touched, so a corrected call can use it.
    let sets = [
        (Split::Train, SyntheticObb::new(cfg.clone(), Split::Train)?),
        (Split::Val, SyntheticObb::new(cfg.clone(), Split::Val)?),
    ];
    let claim = crate::unfinished::claim(dir)?;
    let (mut splits, mut total) = ([0; 2], 0);
    for (n, (split, set)) in splits.iter_mut().zip(sets) {
        let (images, labels) =
            (dir.join("images").join(split.as_str()), dir.join("labels").join(split.as_str()));
        mkdir(&images)?;
        mkdir(&labels)?;
        let counts: Vec<usize> = (0..set.len())
            .into_par_iter()
            .map(|i| {
                let s = set.get(i)?;
                let name = format!("{:06}", set.range.start + i);
                write_image(&s.image, &images.join(format!("{name}.{}", format.extension())), format)?;
                let (w, h) = (s.image.width, s.image.height);
                let lines: Vec<ObbLabel> =
                    s.boxes.iter().map(|t| ObbLabel::from_box(t.class, &t.bbox, w, h)).collect();
                let path = labels.join(format!("{name}.txt"));
                std::fs::write(&path, format_obb_labels(&lines)).map_err(|e| DataError::io(&path, e))?;
                Ok(lines.len())
            })
            .collect::<Result<_>>()?;
        *n = counts.len();
        total += counts.iter().sum::<usize>();
    }
    let header = format!(
        "# FOLO synthetic rotated shapes: {} images, seed {}, imgsz {}",
        cfg.images, cfg.seed, cfg.imgsz
    );
    let yaml = dir.join("data.yaml");
    let text = format_yolo_yaml(&header, "train: images/train\nval: images/val\n", &cfg.classes);
    std::fs::write(&yaml, text).map_err(|e| DataError::io(&yaml, e))?;
    claim.finish()?;
    Ok(WrittenDataset { root: dir.to_path_buf(), yaml, splits, boxes: total })
}
