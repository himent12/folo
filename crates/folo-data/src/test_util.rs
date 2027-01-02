//! Shared fixtures and bitwise comparisons for data unit tests.

use crate::dataset::{Dataset, Split};
use crate::{BBox, Batch, DataLoader, Image, ImageFormat, LoaderConfig, Result, Rng, Sample, VfmMeta};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, SystemTime};

/// Seeded byte stream for exact scalar and SIMD comparisons.
pub(crate) fn noisy_bytes(seed: u64, n: usize) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    (0..n).map(|_| rng.below(256) as u8).collect()
}

/// RGB image with the same byte pattern as [`noisy_bytes`].
pub(crate) fn noisy_image(seed: u64, w: u32, h: u32) -> Image {
    Image { width: w, height: h, data: noisy_bytes(seed, w as usize * h as usize * 3) }
}

/// Deterministic RGB image built by mapping byte index `i` with `f`.
pub(crate) fn pattern_img(w: u32, h: u32, f: impl Fn(usize) -> u8) -> Image {
    Image { width: w, height: h, data: (0..w as usize * h as usize * 3).map(f).collect() }
}

/// Deterministic RGB image built from per-pixel `(x, y) -> [r, g, b]`.
pub(crate) fn xy_img(w: u32, h: u32, f: impl Fn(u32, u32) -> [u8; 3]) -> Image {
    let data = (0..h).flat_map(|y| (0..w).flat_map(|x| f(x, y)).collect::<Vec<_>>()).collect();
    Image { width: w, height: h, data }
}

/// Converts interleaved RGB bytes into CHW planar `u8` and `f32` (`v / 255.0`) buffers.
pub(crate) fn planar_from_rgb(rgb: &[u8]) -> (Vec<u8>, Vec<f32>) {
    let area = rgb.len() / 3;
    let (mut u8s, mut f32s) = (vec![0u8; 3 * area], vec![0f32; 3 * area]);
    for (i, px) in rgb.as_chunks::<3>().0.iter().enumerate() {
        for c in 0..3 {
            (u8s[c * area + i], f32s[c * area + i]) = (px[c], px[c] as f32 / 255.0);
        }
    }
    (u8s, f32s)
}

/// Allocates 3 equal-length planes filled with `fill`, runs `f`, and returns them.
pub(crate) fn planes<T: Copy>(
    w: usize,
    fill: T,
    f: impl FnOnce(&mut [T], &mut [T], &mut [T]),
) -> [Vec<T>; 3] {
    let mut p: [Vec<T>; 3] = std::array::from_fn(|_| vec![fill; w]);
    let [r, g, b] = &mut p;
    f(r, g, b);
    p
}

/// Compare 3 planar `f32` slices bit-for-bit.
#[track_caller]
pub(crate) fn assert_planes_f32(got: &[Vec<f32>; 3], want: &[Vec<f32>; 3], ctx: &str) {
    for c in 0..3 {
        assert_f32_bits_eq(&got[c], &want[c], &format!("{ctx}[{c}]"));
    }
}

/// Asserts that `f` panics.
#[track_caller]
pub(crate) fn assert_panics(f: impl FnOnce(), ctx: &str) {
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err(), "{ctx}");
}

/// Compare every float by its bit pattern, including the sign of zero.
#[track_caller]
pub(crate) fn assert_f32_bits_eq(got: &[f32], want: &[f32], ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: len mismatch");
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "{ctx}[{i}]");
    }
}

/// Check class IDs and coordinate bits in output order.
#[track_caller]
pub(crate) fn assert_boxes_bit_exact(got: &[BBox], want: &[BBox], ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}");
    for (g, w) in got.iter().zip(want) {
        assert_eq!(g.class, w.class, "{ctx}");
        assert_eq!(
            [g.cx.to_bits(), g.cy.to_bits(), g.w.to_bits(), g.h.to_bits()],
            [w.cx.to_bits(), w.cy.to_bits(), w.w.to_bits(), w.h.to_bits()],
            "{ctx}"
        );
    }
}

/// Write a VFM feature bank with one scale and a signed byte grid per image.
pub(crate) fn write_vfm_bank(
    dir: &Path,
    grid_h: usize,
    grid_w: usize,
    channels: usize,
    records: &[(&str, f32, Vec<i8>)],
) {
    std::fs::create_dir_all(dir).unwrap();
    let record_bytes = 4 + grid_h * grid_w * channels;
    let meta = VfmMeta {
        version: 1,
        model: "vit_large_patch14_reg4_dinov2.lvd142m".into(),
        license: "Apache-2.0".into(),
        grid_h,
        grid_w,
        channels,
        dtype: "i8".into(),
        layout: "hwc".into(),
        count: records.len(),
        record_bytes,
        files: records.iter().map(|(f, _, _)| (*f).to_string()).collect(),
    };
    std::fs::write(dir.join("meta.json"), serde_json::to_string_pretty(&meta).unwrap()).unwrap();
    let mut bin = Vec::with_capacity(records.len() * record_bytes);
    for (_, scale, q) in records {
        assert_eq!(q.len(), grid_h * grid_w * channels);
        bin.extend_from_slice(&scale.to_le_bytes());
        bin.extend(q.iter().map(|&v| v as u8));
    }
    std::fs::write(dir.join("features.bin"), bin).unwrap();
}

/// Writes `bytes` to `path`, creating parent directories.
pub(crate) fn write_file(path: &Path, bytes: impl AsRef<[u8]>) {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::write(path, bytes).unwrap();
}

/// Writes a solid `w x h` PNG filled with `color`, creating parent directories.
pub(crate) fn write_png(path: &Path, w: u32, h: u32, color: [u8; 3]) {
    write_file(path, crate::image::encode(&Image::new(w, h, color), ImageFormat::Png).unwrap());
}

/// Sets the modification time of `path`.
pub(crate) fn set_mtime(path: &Path, t: SystemTime) {
    std::fs::File::options().write(true).open(path).unwrap().set_modified(t).unwrap();
}

/// Sets `path`'s modification time to `secs` seconds in the past.
pub(crate) fn age_file(path: &Path, secs: u64) {
    set_mtime(path, SystemTime::now() - Duration::from_secs(secs));
}

/// Asserts `res` is `Err` whose `Display` message contains `needle`.
#[track_caller]
pub(crate) fn assert_err_contains<T, E: std::fmt::Display>(res: std::result::Result<T, E>, needle: &str) {
    let msg = res.err().expect("expected Err").to_string();
    assert!(msg.contains(needle), "expected error containing {needle:?}, got: {msg}");
}

/// Converts string slices into owned `Vec<String>`.
pub(crate) fn strings(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| (*s).to_string()).collect()
}

/// Collects all batches of `epoch` from `loader`.
#[track_caller]
pub(crate) fn collect_batches(loader: &DataLoader, epoch: u32) -> Vec<Batch> {
    loader.epoch(epoch).map(Result::unwrap).collect()
}

/// Builds a `DataLoader` and collects `epoch`.
#[track_caller]
pub(crate) fn load_batches(ds: &Arc<dyn Dataset>, cfg: LoaderConfig, epoch: u32) -> Vec<Batch> {
    collect_batches(&DataLoader::new(ds.clone(), cfg).unwrap(), epoch)
}

/// Builds a solid-color `Sample` with the given boxes and `weights: None`.
pub(crate) fn solid_sample(w: u32, h: u32, color: [u8; 3], boxes: Vec<BBox>) -> Sample {
    Sample { image: Image::new(w, h, color), boxes, weights: None }
}

/// Wraps `samples` in an `Arc<dyn Dataset>` with `classes` and `Split::Train`.
pub(crate) fn mem_ds(samples: Vec<Sample>, classes: &[&str]) -> Arc<dyn Dataset> {
    Arc::new(crate::InMemoryDataset { samples, classes: strings(classes), split: Split::Train })
}

/// Dataset wrapper delegating `get` to `on_get`.
pub(crate) struct HookDataset<F: Fn(usize) -> Result<Sample> + Send + Sync> {
    pub(crate) inner: Arc<dyn Dataset>,
    pub(crate) on_get: F,
}

impl<F: Fn(usize) -> Result<Sample> + Send + Sync> Dataset for HookDataset<F> {
    fn len(&self) -> usize {
        self.inner.len()
    }
    fn get(&self, index: usize) -> Result<Sample> {
        (self.on_get)(index)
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
}
