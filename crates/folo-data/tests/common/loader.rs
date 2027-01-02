//! Shared helpers for DataLoader and augmentation integration tests.
#![allow(dead_code)]

use super::random_rect_sample;
use folo_data::{
    AugmentConfig, BBox, Batch, DataError, DataLoader, Dataset, InMemoryDataset, LoaderConfig, Result,
    Sample, Split,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Shorthand training [`LoaderConfig`].
pub fn loader_cfg(
    batch_size: usize,
    imgsz: u32,
    workers: usize,
    seed: u64,
    augment: Option<AugmentConfig>,
) -> LoaderConfig {
    LoaderConfig { batch_size, imgsz, workers, seed, augment, ..Default::default() }
}

/// Permissive `AugmentConfig` that keeps tiny/clipped boxes for pixel-alignment checks.
pub fn permissive(cfg: AugmentConfig) -> AugmentConfig {
    AugmentConfig { min_box_px: 0.0, min_area_ratio: 0.0, max_aspect: 1e9, ..cfg }
}

/// Builds a 4-class `InMemoryDataset` of `n` random rect samples with widths `w + dw * k`.
pub fn rect_ds(n: usize, base_seed: u64, w: u32, dw: u32, h: u32, boxes: usize) -> Arc<dyn Dataset> {
    let samples =
        (0..n).map(|k| random_rect_sample(base_seed + k as u64, w + dw * k as u32, h, boxes)).collect();
    in_mem_ds(samples, &["a", "b", "c", "d"], Split::Train)
}

/// Builds an `InMemoryDataset` with `n` varying-width random rect samples.
pub fn rect_dataset(n: usize) -> Arc<dyn Dataset> {
    let samples = (0..n).map(|k| random_rect_sample(k as u64, 90 + (k as u32 % 5) * 13, 70, 4)).collect();
    in_mem_ds(samples, &["a", "b", "c", "d"], Split::Train)
}

/// Wraps `samples` in an `Arc<dyn Dataset>`.
pub fn in_mem_ds(samples: Vec<Sample>, classes: &[&str], split: Split) -> Arc<dyn Dataset> {
    Arc::new(InMemoryDataset { samples, classes: classes.iter().map(|s| (*s).to_string()).collect(), split })
}

/// Dataset wrapper delegating `get` to a closure (for failure injection or call counting).
pub struct WrapDs<F: Fn(usize) -> Result<Sample> + Send + Sync> {
    pub inner: Arc<dyn Dataset>,
    pub on_get: F,
}

impl<F: Fn(usize) -> Result<Sample> + Send + Sync> Dataset for WrapDs<F> {
    fn len(&self) -> usize {
        self.inner.len()
    }
    fn get(&self, index: usize) -> Result<Sample> {
        (self.on_get)(index)
    }
    fn boxes(&self, index: usize) -> &[BBox] {
        self.inner.boxes(index)
    }
    fn class_names(&self) -> &[String] {
        self.inner.class_names()
    }
    fn split(&self) -> Split {
        Split::Train
    }
}

/// Wraps `inner` so indices in `bad` fail with `DataError::Format`.
pub fn flaky(inner: Arc<dyn Dataset>, bad: Vec<usize>) -> Arc<dyn Dataset> {
    let ds = inner.clone();
    Arc::new(WrapDs {
        inner,
        on_get: move |i| {
            if bad.contains(&i) { Err(DataError::Format(format!("sample {i} is broken"))) } else { ds.get(i) }
        },
    })
}

/// Wraps `inner` and returns a counter incremented on every `Dataset::get`.
pub fn counting_ds(inner: Arc<dyn Dataset>) -> (Arc<dyn Dataset>, Arc<AtomicUsize>) {
    let gets = Arc::new(AtomicUsize::new(0));
    let (ds, calls) = (inner.clone(), gets.clone());
    let wrapped = Arc::new(WrapDs {
        inner,
        on_get: move |i| {
            calls.fetch_add(1, Ordering::SeqCst);
            ds.get(i)
        },
    });
    (wrapped, gets)
}

/// Collects all batches of `epoch` from `loader`.
#[track_caller]
pub fn collect_batches(loader: &DataLoader, epoch: u32) -> Vec<Batch> {
    loader.epoch(epoch).map(|b| b.unwrap()).collect()
}

/// Builds a `DataLoader` and collects `epoch`.
#[track_caller]
pub fn load_batches(ds: &Arc<dyn Dataset>, cfg: LoaderConfig, epoch: u32) -> Vec<Batch> {
    collect_batches(&DataLoader::new(ds.clone(), cfg).unwrap(), epoch)
}

/// Builds a `DataLoader` and returns the first batch of epoch 0.
#[track_caller]
pub fn first_batch(ds: &Arc<dyn Dataset>, cfg: LoaderConfig) -> Batch {
    DataLoader::new(ds.clone(), cfg).unwrap().epoch(0).next().unwrap().unwrap()
}

/// Flattens `images` and `meta.index` across batches for shard parity checks.
pub fn flat_batches(batches: Vec<Batch>) -> (Vec<f32>, Vec<usize>) {
    let (mut pixels, mut indices) = (Vec::new(), Vec::new());
    for b in batches {
        pixels.extend(b.images);
        indices.extend(b.meta.iter().map(|m| m.index));
    }
    (pixels, indices)
}

/// Asserts that `DataLoader` with each worker count in `workers_list` produces bit-identical batches to `base`.
#[track_caller]
pub fn assert_workers_parity(
    ds: &Arc<dyn Dataset>,
    base: &LoaderConfig,
    workers_list: &[usize],
    epoch: u32,
) -> Vec<Batch> {
    let reference = load_batches(ds, base.clone(), epoch);
    for &workers in workers_list {
        let got = load_batches(ds, LoaderConfig { workers, ..base.clone() }, epoch);
        assert_eq!(got, reference, "workers={workers}");
    }
    reference
}

/// Asserts that `CacheMode::Ram` produces bit-identical batches to `base` (returning `base`'s batches).
#[track_caller]
pub fn assert_ram_parity(ds: &Arc<dyn Dataset>, base: &LoaderConfig, epoch: u32) -> Vec<Batch> {
    let reference = load_batches(ds, base.clone(), epoch);
    assert_eq!(
        load_batches(ds, LoaderConfig { cache: folo_data::CacheMode::Ram, ..base.clone() }, epoch),
        reference
    );
    reference
}

/// Verifies every batch target unmaps back to its original dataset box within `tol` pixels.
#[track_caller]
pub fn assert_unmap_batch_boxes(batch: &Batch, ds: &dyn Dataset, net_w: u32, net_h: u32, tol: f32) {
    for (k, m) in batch.meta.iter().enumerate() {
        let src = ds.get(m.index).unwrap();
        let rows: Vec<_> = batch.targets.iter().filter(|t| t[0] as usize == k).collect();
        assert_eq!(rows.len(), src.boxes.len());
        for (t, sb) in rows.iter().zip(&src.boxes) {
            let back = m.unmap_xyxy(BBox::new(t[1] as u32, t[2], t[3], t[4], t[5]).pixel_xyxy(net_w, net_h));
            let want = sb.pixel_xyxy(src.image.width, src.image.height);
            assert!(
                back.iter().zip(want).all(|(a, w)| (a - w).abs() < tol),
                "unmap {back:?} vs {want:?} (tol={tol})"
            );
        }
    }
}
