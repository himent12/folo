//! The synthetic shapes dataset with outlines instead of boxes, for instance segmentation.
//!
//! Images are those of [`super::generate`]. An outline is the whole shape inside the image, including the part another
//! object covers. Set [`SyntheticConfig::max_occlusion`] to 0 for objects whose boxes do not overlap.

use super::raster::{Canvas, Prim};
use super::{Object, SHAPES, SyntheticConfig, layout, math, render_into};
use crate::dataset::Split;
use crate::dataset::seg::{SegLabel, SegSample, clip_polygon};
use crate::dataset::task::{TaskDataset, write_task};
use crate::error::{DataError, Result};
use crate::image::ImageFormat;
use rayon::prelude::*;
use std::f32::consts::{PI, TAU};
use std::path::{Path, PathBuf};

/// Vertices of a full circle. The outline stays within 0.3% of the radius.
const CIRCLE_POINTS: usize = 48;

/// `n + 1` points of a circle from angle `from` over `sweep` radians, both ends included.
fn arc(c: [f32; 2], r: f32, from: f32, sweep: f32, n: usize) -> impl Iterator<Item = [f32; 2]> {
    (0..=n).map(move |i| {
        let (s, co) = math::sin_cos(from + sweep * i as f32 / n as f32);
        [c[0] + r * co, c[1] + r * s]
    })
}

/// The outline of a shape in pixels. A ring is one polygon whose two circles are joined by a bridge.
fn outline(prims: &[Prim]) -> Vec<[f32; 2]> {
    match prims {
        [Prim::Poly(points)] => points.clone(),
        [Prim::Disc { c, r }] => arc(*c, *r, 0.0, TAU, CIRCLE_POINTS).take(CIRCLE_POINTS).collect(),
        [Prim::Annulus { c, mid, half }] => arc(*c, mid + half, 0.0, TAU, CIRCLE_POINTS)
            .chain(arc(*c, mid - half, TAU, -TAU, CIRCLE_POINTS))
            .collect(),
        // A heart: two sides of a square, then a half circle over each of the others.
        [Prim::Poly(square), lobes @ ..] => {
            let mut points = vec![square[0]];
            // The disc list starts with the lobe on the side of vertex 3.
            for (lobe, start) in lobes.iter().rev().zip([square[1], square[2]]) {
                let Prim::Disc { c, r } = lobe else { unreachable!("the lobes of a heart are discs") };
                let from = angle(start[0] - c[0], start[1] - c[1]);
                points.extend(arc(*c, *r, from, -PI, CIRCLE_POINTS / 2));
            }
            points
        }
        _ => unreachable!("every shape of {SHAPES:?} is covered"),
    }
}

/// The angle of a vector, from basic operations only, so that it is the same on every platform.
fn angle(x: f32, y: f32) -> f32 {
    // Bisection on the half circle that holds the vector: `sin_cos` is exact to a few ulp.
    let (mut lo, mut hi) = if y >= 0.0 { (0.0, PI) } else { (PI, TAU) };
    for _ in 0..24 {
        let mid = 0.5 * (lo + hi);
        let (s, c) = math::sin_cos(mid);
        if c * y - s * x > 0.0 { lo = mid } else { hi = mid }
    }
    0.5 * (lo + hi)
}

fn labels(objects: &[Object], width: u32, height: u32) -> Vec<SegLabel> {
    objects
        .iter()
        .map(|o| {
            let points: Vec<_> =
                outline(&o.prims).iter().map(|p| [p[0] / width as f32, p[1] / height as f32]).collect();
            SegLabel { class: o.class, polygon: clip_polygon(&points) }
        })
        .collect()
}

/// Image `index` (over train and val) of the dataset `cfg` describes, with outlines.
pub fn generate_seg(cfg: &SyntheticConfig, index: usize) -> Result<SegSample> {
    Ok(sample(cfg, &cfg.kinds()?, index))
}

fn sample(cfg: &SyntheticConfig, kinds: &[usize], index: usize) -> SegSample {
    let scene = layout(cfg, kinds, index);
    let labels = labels(&scene.objects, scene.width, scene.height);
    SegSample { image: render_into(&scene, cfg.grain, &mut Canvas::new(0, 0)).image, labels }
}

/// A synthetic segmentation split. Outlines are in memory, images are drawn on demand.
#[derive(Clone, Debug)]
pub struct SyntheticSegDataset {
    cfg: SyntheticConfig,
    kinds: Vec<usize>,
    start: usize,
    labels: Vec<Vec<SegLabel>>,
}

impl SyntheticSegDataset {
    /// The `split` part of the dataset `cfg` describes.
    pub fn new(cfg: SyntheticConfig, split: Split) -> Result<Self> {
        let kinds = cfg.kinds()?;
        let range = cfg.split_range(split);
        let start = range.start;
        let labels = range
            .into_par_iter()
            .map(|i| {
                let s = layout(&cfg, &kinds, i);
                labels(&s.objects, s.width, s.height)
            })
            .collect();
        Ok(SyntheticSegDataset { cfg, kinds, start, labels })
    }
}

impl TaskDataset<SegLabel> for SyntheticSegDataset {
    fn len(&self) -> usize {
        self.labels.len()
    }
    fn get(&self, index: usize) -> Result<SegSample> {
        if index >= self.len() {
            return Err(DataError::OutOfRange { index, len: self.len() });
        }
        Ok(sample(&self.cfg, &self.kinds, self.start + index))
    }
    fn labels(&self, index: usize) -> &[SegLabel] {
        &self.labels[index]
    }
    fn class_names(&self) -> &[String] {
        self.cfg.class_names()
    }
    fn layout(&self) -> &() {
        &()
    }
}

/// Writes the dataset in YOLO segmentation layout to the empty or new folder `dir` and returns its `data.yaml`.
pub fn write_seg_yolo(cfg: &SyntheticConfig, dir: &Path, format: ImageFormat) -> Result<PathBuf> {
    let kinds = cfg.kinds()?;
    let header = format!("# FOLO synthetic segmentation dataset: {} images, seed {}", cfg.images, cfg.seed);
    write_task(dir, [cfg.train_count(), cfg.images], format, cfg.class_names(), &header, "", |i| {
        Ok(sample(cfg, &kinds, i))
    })
}

#[cfg(test)]
mod tests {
    use super::super::{generate, shape_prims};
    use super::*;
    use crate::dataset::seg::{BitMask, open_seg, rasterize_polygon};
    use crate::dataset::task::TaskLabel;
    use crate::rng::Rng;
    use folo_test_support::TestDir;

    fn config() -> SyntheticConfig {
        SyntheticConfig {
            images: 10,
            imgsz: 96,
            seed: 5,
            classes: SHAPES.map(String::from).to_vec(),
            edge_fraction: 0.5,
            empty_fraction: 0.0,
            max_objects: 3,
            ..SyntheticConfig::default()
        }
    }

    #[test]
    fn outlines_cover_the_drawn_pixels_of_every_shape() {
        let mut rng = Rng::new(1);
        for (k, name) in SHAPES.iter().enumerate() {
            for rot in [0.0, 0.7, 2.9, 4.4] {
                let prims = shape_prims(k, [64.0, 60.0], 45.0, rot, &mut rng);
                let inside = |p: &Prim, x: f32, y: f32| match p {
                    Prim::Disc { c, r } => (x - c[0]).hypot(y - c[1]) < *r,
                    Prim::Annulus { c, mid, half } => ((x - c[0]).hypot(y - c[1]) - mid).abs() < *half,
                    Prim::Poly(v) => rasterize_polygon(v, 128, 128).get(x as usize, y as usize),
                };
                let mut drawn = BitMask::new(128, 128);
                for y in 0..128 {
                    for x in 0..128 {
                        if prims.iter().any(|p| inside(p, x as f32 + 0.5, y as f32 + 0.5)) {
                            drawn.fill_span(y, x, x + 1);
                        }
                    }
                }
                let mask = rasterize_polygon(&outline(&prims), 128, 128);
                assert!(mask.iou(&drawn) > 0.98, "{name} at {rot}: {} {mask:?} {drawn:?}", mask.iou(&drawn));
            }
        }
    }

    #[test]
    fn images_match_the_detection_dataset_and_boxes_match_the_outlines() {
        let cfg = config();
        let ds = SyntheticSegDataset::new(cfg.clone(), Split::Val).unwrap();
        assert_eq!(ds.len(), 2);
        assert!(ds.get(2).is_err());
        for i in 0..cfg.images {
            let (seg, det) = (generate_seg(&cfg, i).unwrap(), generate(&cfg, i).unwrap());
            assert_eq!(seg.image.data, det.image.data);
            assert_eq!(seg.labels.len(), det.boxes.len());
            for (label, b) in seg.labels.iter().zip(&det.boxes) {
                // The generator clips the box of a shape at the border, not the shape, so its box can be larger.
                let (got, full) = (label.bbox().xyxy(), b.xyxy());
                let whole = full.iter().all(|v| (0.001..0.999).contains(v));
                let within =
                    (0..4).all(|k| if k < 2 { got[k] > full[k] - 1e-3 } else { got[k] < full[k] + 1e-3 });
                assert!(label.class == b.class && within, "{got:?} {full:?}");
                assert!(!whole || label.bbox().iou(b) > 0.97, "{got:?} {full:?}");
            }
            if i >= 8 {
                assert_eq!(ds.labels(i - 8), &seg.labels[..]);
            }
        }
    }

    #[test]
    fn a_written_dataset_reads_back_with_the_same_outlines() {
        let dir = TestDir::new("seg-synth");
        let cfg = SyntheticConfig { images: 5, ..config() };
        let root = dir.join("ds");
        let yaml = write_seg_yolo(&cfg, &root, ImageFormat::Png).unwrap();
        let ds = open_seg(&yaml).unwrap();
        assert!(ds.report.issues.is_empty(), "{:?}", ds.report.issues);
        assert_eq!((ds.train.len(), ds.val.len(), ds.classes.len()), (4, 1, SHAPES.len()));
        for i in 0..4 {
            let (got, want) = (ds.train.get(i).unwrap(), generate_seg(&cfg, i).unwrap());
            assert_eq!((got.image.data, got.labels), (want.image.data, want.labels));
        }
        assert!(write_seg_yolo(&cfg, &root, ImageFormat::Png).is_err(), "the folder is not empty");
    }
}
