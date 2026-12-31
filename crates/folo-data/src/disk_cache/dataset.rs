//! A dataset whose images come from a [`DiskImageCache`].

use super::DiskImageCache;
use crate::bbox::BBox;
use crate::dataset::{Dataset, Split};
use crate::error::{Result, bail_cfg};
use crate::image::Sample;
use crate::stats::DatasetStats;
use std::path::Path;
use std::sync::Arc;

/// A dataset with a [`DiskImageCache`] in front of its image files. Samples are the same as without it.
///
/// Only images that [`Dataset::encoded_image`] names are cached. For others, such as generated ones,
/// [`Dataset::get`] of the inner dataset is called every time.
pub struct CachedDataset {
    inner: Arc<dyn Dataset>,
    cache: Arc<DiskImageCache>,
}

impl CachedDataset {
    /// Puts `cache` in front of `inner`. The cache must store images in full: a [`Dataset`] cannot tell the loader that
    /// an image was shrunk, so its boxes and sizes would refer to the wrong image size.
    pub fn new(inner: Arc<dyn Dataset>, cache: Arc<DiskImageCache>) -> Result<Self> {
        if let Some(max) = cache.options().max_side {
            bail_cfg!("a cached dataset needs a disk cache without max_side (it is {max})");
        }
        Ok(CachedDataset { inner, cache })
    }

    /// The cache, for its statistics.
    pub fn cache(&self) -> &Arc<DiskImageCache> {
        &self.cache
    }
}

/// Everything but the pixels is the inner dataset's. `encoded_image` stays `None`, so the loader calls `get`.
impl Dataset for CachedDataset {
    fn len(&self) -> usize {
        self.inner.len()
    }
    fn get(&self, index: usize) -> Result<Sample> {
        let Some(path) = self.inner.encoded_image(index) else { return self.inner.get(index) };
        Ok(Sample {
            image: self.cache.get_or_decode(path)?.image,
            boxes: self.inner.boxes(index).to_vec(),
            weights: self.inner.weights(index).map(<[f32]>::to_vec),
        })
    }
    fn boxes(&self, index: usize) -> &[BBox] {
        self.inner.boxes(index)
    }
    fn weights(&self, index: usize) -> Option<&[f32]> {
        self.inner.weights(index)
    }
    fn class_names(&self) -> &[String] {
        self.inner.class_names()
    }
    fn split(&self) -> Split {
        self.inner.split()
    }
    fn image_size(&self, index: usize) -> Option<(u32, u32)> {
        self.inner.image_size(index)
    }
    fn image_path(&self, index: usize) -> Option<&Path> {
        self.inner.image_path(index)
    }
    fn stats(&self) -> DatasetStats {
        self.inner.stats()
    }
}
