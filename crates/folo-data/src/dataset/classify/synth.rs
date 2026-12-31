//! Synthetic classification images: one shape each.

use super::ClassifySource;
use crate::convert::mkdir;
use crate::dataset::Split;
use crate::error::{DataError, Result, bail_cfg};
use crate::image::{Image, ImageFormat, write_image};
use crate::rng::Rng;
use crate::synthetic::{SHAPES, check_names, render_shapes, shape_prims};
use rayon::prelude::*;
use std::f32::consts::TAU;
use std::path::Path;

crate::data_structs! {
    /// Settings of the synthetic classification dataset: one shape per image, the same number for each class.
    #[serde(default)]
    @default SyntheticClassifyConfig {
        pub train_per_class: usize = 40 => "Training images of each class.",
        pub val_per_class: usize = 10 => "Validation images of each class.",
        pub classes: Vec<String> = SHAPES[..4].iter().map(|s| s.to_string()).collect() => "Class names, each one of [`SHAPES`]. Class ids follow the sorted names, as in an image folder.",
        pub imgsz: u32 = 224 => "Width and height of each image in pixels.",
        pub seed: u64 => "Seed; the same seed gives byte-identical datasets.",
        pub grain: f32 = 5.0 => "Sensor grain amplitude in 8-bit levels.",
    }
}

/// One split of the dataset a [`SyntheticClassifyConfig`] describes, drawn on demand. Image `i` has class
/// `i % classes`.
pub struct SyntheticClassify {
    cfg: SyntheticClassifyConfig,
    kinds: Vec<usize>,
    split: Split,
}

impl SyntheticClassify {
    /// The `split` part of the dataset. The test split is empty.
    pub fn new(mut cfg: SyntheticClassifyConfig, split: Split) -> Result<Self> {
        if cfg.classes.is_empty() {
            bail_cfg!("synthetic dataset needs at least one class");
        }
        check_names(&cfg.classes)?;
        if cfg.imgsz < 32 {
            bail_cfg!("synthetic imgsz must be at least 32, got {}", cfg.imgsz);
        }
        cfg.classes.sort_unstable();
        let find = |c: &String| {
            SHAPES.iter().position(|s| s.eq_ignore_ascii_case(c)).ok_or_else(|| {
                DataError::Config(format!("unknown synthetic class {c:?}; available: {}", SHAPES.join(", ")))
            })
        };
        let kinds = cfg.classes.iter().map(find).collect::<Result<_>>()?;
        Ok(SyntheticClassify { cfg, kinds, split })
    }

    fn per_class(&self) -> usize {
        [self.cfg.train_per_class, self.cfg.val_per_class, 0][self.split as usize]
    }
}

impl ClassifySource for SyntheticClassify {
    fn len(&self) -> usize {
        self.per_class() * self.kinds.len()
    }

    fn image(&self, index: usize) -> Result<Image> {
        if index >= self.len() {
            return Err(DataError::OutOfRange { index, len: self.len() });
        }
        let mut rng = Rng::derive(&[self.cfg.seed, self.split as u64, index as u64, 0xC1A5]);
        let size = self.cfg.imgsz as f32;
        let r = size * rng.uniform(0.22, 0.4);
        let c = [0; 2].map(|_| rng.uniform(r + 1.0, size - r - 1.0));
        let rot = rng.uniform(0.0, TAU);
        let prims = shape_prims(self.kinds[index % self.kinds.len()], c, r, rot, &mut rng);
        Ok(render_shapes(self.cfg.imgsz, vec![prims], self.cfg.grain, &mut rng))
    }

    fn label(&self, index: usize) -> u32 {
        (index % self.kinds.len()) as u32
    }

    fn class_names(&self) -> &[String] {
        &self.cfg.classes
    }
}

/// Writes the synthetic dataset to `dir` (which must be new or empty) as an image folder, for
/// [`open_image_folder`](super::open_image_folder). Returns the images per split, `[train, val]`.
pub fn write_synthetic_image_folder(
    cfg: &SyntheticClassifyConfig,
    dir: &Path,
    format: ImageFormat,
) -> Result<[usize; 2]> {
    let sets = [
        SyntheticClassify::new(cfg.clone(), Split::Train)?,
        SyntheticClassify::new(cfg.clone(), Split::Val)?,
    ];
    let claim = crate::unfinished::claim(dir)?;
    for set in sets.iter().filter(|s| !s.is_empty()) {
        let folders: Vec<_> =
            set.class_names().iter().map(|c| dir.join(set.split.as_str()).join(c)).collect();
        folders.iter().try_for_each(|f| mkdir(f))?;
        (0..set.len()).into_par_iter().try_for_each(|i| {
            let path = folders[set.label(i) as usize].join(format!("{i:06}.{}", format.extension()));
            write_image(&set.image(i)?, &path, format)
        })?;
    }
    claim.finish()?;
    Ok(sets.map(|s| s.len()))
}
