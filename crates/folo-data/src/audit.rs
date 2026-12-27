//! Dataset auditing: 128-bit content-hash duplicate detection, optional 64-bit `dHash` perceptual
//! near-duplicate detection, cross-split leakage reporting, and class/empty-image health checks.

use crate::Split;
use crate::dataset::LoadedDataset;
use crate::error::Result;
use crate::image::Image;
use crate::stats::DatasetStats;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};

/// Default maximum Hamming distance (`0..=64`) between 64-bit `dHash` values for perceptual near-duplicates.
pub const DEFAULT_DHASH_THRESHOLD: u32 = 6;

/// Options controlling [`audit_dataset_with`] / [`LoadedDataset::audit_with`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct AuditOptions {
    /// Decode images and compute 64-bit `dHash` to detect perceptual near-duplicates (defaults to `false`).
    pub perceptual: bool,
    /// Maximum Hamming distance (`0..=64`, clamped) for perceptual near-duplicates (defaults to [`DEFAULT_DHASH_THRESHOLD`]).
    pub max_hamming_distance: u32,
}

impl Default for AuditOptions {
    fn default() -> Self {
        Self { perceptual: false, max_hamming_distance: DEFAULT_DHASH_THRESHOLD }
    }
}

impl AuditOptions {
    /// Enables 64-bit `dHash` perceptual near-duplicate detection with the given maximum Hamming distance.
    pub const fn perceptual(max_hamming_distance: u32) -> Self {
        Self { perceptual: true, max_hamming_distance }
    }
}

/// One image entry referenced in an [`AuditReport`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditImageRef {
    /// Split containing the image.
    pub split: Split,
    /// 0-based index in that split's [`crate::FileDataset`].
    pub index: usize,
    /// Image path on disk.
    pub path: PathBuf,
}

/// One image in a perceptual near-duplicate group, together with its 64-bit `dHash`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PerceptualImageRef {
    /// Split containing the image.
    pub split: Split,
    /// 0-based index in that split's [`crate::FileDataset`].
    pub index: usize,
    /// Image path on disk.
    pub path: PathBuf,
    /// 64-bit `dHash` formatted as 16 lowercase hex characters.
    pub dhash: String,
}

/// A group of two or more images with identical file bytes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DuplicateGroup {
    /// 128-bit content hash (32 lowercase hex characters).
    pub hash: String,
    /// File length in bytes.
    pub bytes: u64,
    /// Matching images in deterministic split and dataset order.
    pub images: Vec<AuditImageRef>,
}

/// Content-identical images appearing in more than one split.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SplitLeakage {
    /// 128-bit content hash (32 lowercase hex characters).
    pub hash: String,
    /// File length in bytes.
    pub bytes: u64,
    /// Distinct splits sharing these bytes, in split order (`train`, `val`, `test`).
    pub splits: Vec<Split>,
    /// Matching images across those splits, in deterministic split and dataset order.
    pub images: Vec<AuditImageRef>,
}

/// Single-linkage connected component of perceptually similar images with at least two byte-distinct files.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NearDuplicateGroup {
    /// 64-bit `dHash` of the first image in the group (16 lowercase hex characters).
    pub dhash: String,
    /// Exact maximum pairwise Hamming distance (`0..=64`) across this component.
    pub max_distance: u32,
    /// Matching images in deterministic split and dataset order.
    pub images: Vec<PerceptualImageRef>,
}

/// A perceptual near-duplicate component spanning two or more distinct splits.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NearDuplicateLeakage {
    /// 64-bit `dHash` of the first image in the group (16 lowercase hex characters).
    pub dhash: String,
    /// Exact maximum pairwise Hamming distance (`0..=64`) across this component.
    pub max_distance: u32,
    /// Distinct splits participating in this component, in split order (`train`, `val`, `test`).
    pub splits: Vec<Split>,
    /// Matching images in deterministic split and dataset order.
    pub images: Vec<PerceptualImageRef>,
}

/// An image that could not be read or decoded while auditing.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnreadableImage {
    /// Split containing the entry.
    pub split: Split,
    /// 0-based index in that split.
    pub index: usize,
    /// Image path on disk.
    pub path: PathBuf,
    /// Underlying read or decode error message.
    pub message: String,
}

/// Structured audit report produced by [`LoadedDataset::audit`] / [`audit_dataset`] and `_with` variants.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AuditReport {
    /// Number of images audited per split `[train, val, test]`.
    pub splits: [usize; 3],
    /// Exact-byte duplicate groups (intra-split and cross-split).
    pub duplicate_groups: Vec<DuplicateGroup>,
    /// Exact-byte duplicate groups spanning two or more splits.
    pub split_leakage: Vec<SplitLeakage>,
    /// Perceptual (`dHash`) near-duplicate groups (empty unless [`AuditOptions::perceptual`] is set).
    #[serde(default)]
    pub near_duplicate_groups: Vec<NearDuplicateGroup>,
    /// Perceptual (`dHash`) near-duplicate groups spanning two or more splits.
    #[serde(default)]
    pub near_duplicate_leakage: Vec<NearDuplicateLeakage>,
    /// Images that could not be read or decoded.
    pub unreadable: Vec<UnreadableImage>,
    /// Dataset label statistics across all splits.
    pub stats: DatasetStats,
    /// Class indices with zero boxes across the dataset.
    pub empty_classes: Vec<usize>,
}

impl AuditReport {
    /// Total redundant image copies across all exact duplicate groups.
    pub fn duplicate_image_count(&self) -> usize {
        self.duplicate_groups.iter().map(|g| g.images.len().saturating_sub(1)).sum()
    }

    /// Total redundant images across all perceptual near-duplicate groups.
    pub fn near_duplicate_image_count(&self) -> usize {
        self.near_duplicate_groups.iter().map(|g| g.images.len().saturating_sub(1)).sum()
    }

    /// True if any exact duplicate images were found.
    pub fn has_duplicates(&self) -> bool {
        !self.duplicate_groups.is_empty()
    }

    /// True if any perceptual near-duplicate images were found.
    pub fn has_near_duplicates(&self) -> bool {
        !self.near_duplicate_groups.is_empty()
    }

    /// True if any perceptual near-duplicate images span multiple splits.
    pub fn has_near_duplicate_leakage(&self) -> bool {
        !self.near_duplicate_leakage.is_empty()
    }

    /// True if any exact or perceptual duplicate group spans two or more splits.
    pub fn has_split_leakage(&self) -> bool {
        !self.split_leakage.is_empty() || !self.near_duplicate_leakage.is_empty()
    }

    /// True if any exact or perceptual duplicate group includes both `train` and `val`.
    pub fn has_train_val_leakage(&self) -> bool {
        let has_tv = |s: &[Split]| s.contains(&Split::Train) && s.contains(&Split::Val);
        self.split_leakage.iter().any(|l| has_tv(&l.splits))
            || self.near_duplicate_leakage.iter().any(|l| has_tv(&l.splits))
    }

    /// True when no duplicates, near-duplicates, leakage, or unreadable images were found.
    pub fn is_clean(&self) -> bool {
        self.duplicate_groups.is_empty()
            && self.near_duplicate_groups.is_empty()
            && self.unreadable.is_empty()
    }
}

#[inline]
fn rgb_luma(px: &[u8; 3]) -> u64 {
    77 * px[0] as u64 + 150 * px[1] as u64 + 29 * px[2] as u64
}

/// Computes the 64-bit horizontal gradient difference hash (`dHash`) of an RGB [`Image`].
///
/// Averages BT.601 luminance (`77*R + 150*G + 29*B`) over a `9x8` tile grid (or bilinearly resizes when
/// `< 9x8`) and sets bit `y * 8 + x` when column `x` strictly exceeds column `x + 1`. Returns `0` for empty
/// images and panics on truncated buffers.
pub fn dhash_image(image: &Image) -> u64 {
    if image.width == 0 || image.height == 0 {
        return 0;
    }
    crate::simd::assert_image_data(image);
    let (w, h) = (image.width as usize, image.height as usize);
    let mut hash = 0u64;

    if w >= 9 && h >= 8 {
        let x_edges: [usize; 10] = std::array::from_fn(|g| g * w / 9);
        let y_edges: [usize; 9] = std::array::from_fn(|g| g * h / 8);
        let stride = w * 3;
        for gy in 0..8 {
            let mut sums = [0u64; 9];
            for y in y_edges[gy]..y_edges[gy + 1] {
                let row = &image.data[y * stride..(y + 1) * stride];
                for gx in 0..9 {
                    let slice = &row[x_edges[gx] * 3..x_edges[gx + 1] * 3];
                    sums[gx] += slice.as_chunks::<3>().0.iter().map(rgb_luma).sum::<u64>();
                }
            }
            for gx in 0..8 {
                let (wl, wr) =
                    ((x_edges[gx + 1] - x_edges[gx]) as u128, (x_edges[gx + 2] - x_edges[gx + 1]) as u128);
                if (sums[gx] as u128) * wr > (sums[gx + 1] as u128) * wl {
                    hash |= 1u64 << (gy * 8 + gx);
                }
            }
        }
        return hash;
    }

    let small = crate::par::serial(|| crate::resize::resize(image, 9, 8));
    for (y, row) in small.data.as_chunks::<3>().0.as_chunks::<9>().0.iter().enumerate() {
        for x in 0..8 {
            if rgb_luma(&row[x]) > rgb_luma(&row[x + 1]) {
                hash |= 1u64 << (y * 8 + x);
            }
        }
    }
    hash
}

/// Decodes encoded image bytes (honouring EXIF orientation) and returns its 64-bit `dHash`.
pub fn dhash_bytes(bytes: &[u8]) -> Result<u64> {
    Ok(dhash_image(&crate::par::serial(|| crate::image::decode(bytes))?))
}

/// Reads and decodes the image at `path` (honouring EXIF orientation and [`crate::guard`]) and returns its `dHash`.
pub fn dhash_file(path: &Path) -> Result<u64> {
    Ok(dhash_image(&crate::read_image(path)?))
}

/// Hamming distance (`0..=64`) between two 64-bit perceptual hashes.
#[inline]
pub const fn hamming_distance(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

/// Audits an opened [`LoadedDataset`] for exact duplicate images, split leakage, unreadable files, and unused classes.
pub fn audit_dataset(dataset: &LoadedDataset) -> AuditReport {
    audit_dataset_with(dataset, &AuditOptions::default())
}

pub(crate) struct ScannedImage {
    pub(crate) split: Split,
    pub(crate) index: usize,
    pub(crate) path: PathBuf,
    pub(crate) content: std::result::Result<ScannedContent, String>,
}

#[derive(Clone, Copy)]
pub(crate) struct DecodedDhash {
    pub(crate) dhash: u64,
    pub(crate) size: (u32, u32),
}

pub(crate) struct ScannedContent {
    pub(crate) digest: u128,
    pub(crate) bytes: u64,
    pub(crate) perceptual: Option<std::result::Result<DecodedDhash, String>>,
}

/// Scans every image in `dataset` in parallel for 128-bit byte hash and optional `dHash` + dimensions.
pub(crate) fn scan_dataset_images(dataset: &LoadedDataset, perceptual: bool) -> Vec<ScannedImage> {
    let entries: Vec<(Split, usize, &Path)> = Split::ALL
        .into_iter()
        .flat_map(|s| {
            dataset.split(s).entries().iter().enumerate().map(move |(i, e)| (s, i, e.image.as_path()))
        })
        .collect();

    if !perceptual {
        return entries
            .par_iter()
            .map_init(
                || vec![0u8; 64 * 1024],
                |buf, &(split, index, path)| {
                    let content = hash128_file_with_buf(path, buf)
                        .map(|(digest, bytes)| ScannedContent { digest, bytes, perceptual: None })
                        .map_err(|e| e.to_string());
                    ScannedImage { split, index, path: path.to_path_buf(), content }
                },
            )
            .collect();
    }

    // Cache successful `DecodedDhash` by `(digest, len)` so byte-identical copies skip re-decoding.
    let cache: std::sync::Mutex<HashMap<(u128, u64), DecodedDhash>> = std::sync::Mutex::new(HashMap::new());
    entries
        .par_iter()
        .map(|&(split, index, path)| {
            let content = crate::guard::check(path)
                .and_then(|_| std::fs::read(path))
                .map_err(|e| e.to_string())
                .map(|raw| {
                    let key = (hash128(&raw), raw.len() as u64);
                    let decoded = match cache.lock().ok().and_then(|m| m.get(&key).copied()) {
                        Some(v) => Ok(v),
                        None => {
                            let res = crate::par::serial(|| {
                                crate::image::decode_with_path(&raw, path)
                                    .map(|img| DecodedDhash {
                                        dhash: dhash_image(&img),
                                        size: (img.width, img.height),
                                    })
                                    .map_err(|e| e.to_string())
                            });
                            if let Ok(v) = res
                                && let Ok(mut m) = cache.lock()
                            {
                                m.insert(key, v);
                            }
                            res
                        }
                    };
                    ScannedContent { digest: key.0, bytes: key.1, perceptual: Some(decoded) }
                });
            ScannedImage { split, index, path: path.to_path_buf(), content }
        })
        .collect()
}

/// Audits an opened [`LoadedDataset`] with configurable options (exact byte hashing plus optional `dHash` clustering).
pub fn audit_dataset_with(dataset: &LoadedDataset, opts: &AuditOptions) -> AuditReport {
    let (mut unreadable, mut group_order, mut perceptual_entries) = (Vec::new(), Vec::new(), Vec::new());
    let mut groups: HashMap<(u128, u64), Vec<AuditImageRef>> = HashMap::new();

    for ScannedImage { split, index, path, content } in scan_dataset_images(dataset, opts.perceptual) {
        match content {
            Ok(ScannedContent { digest, bytes, perceptual }) => {
                let key = (digest, bytes);
                groups
                    .entry(key)
                    .or_insert_with(|| {
                        group_order.push(key);
                        Vec::new()
                    })
                    .push(AuditImageRef { split, index, path: path.clone() });
                match perceptual {
                    Some(Ok(DecodedDhash { dhash, .. })) => {
                        perceptual_entries.push(PerceptualEntry { split, index, path, byte_key: key, dhash });
                    }
                    Some(Err(message)) => unreadable.push(UnreadableImage { split, index, path, message }),
                    None => {}
                }
            }
            Err(message) => unreadable.push(UnreadableImage { split, index, path, message }),
        }
    }

    let (mut duplicate_groups, mut split_leakage) = (Vec::new(), Vec::new());
    for key @ (digest, bytes) in group_order {
        let Some(images) = groups.remove(&key).filter(|v| v.len() >= 2) else { continue };
        let hash = format!("{digest:032x}");
        let splits = distinct_splits_of(images.iter().map(|i| i.split));
        if splits.len() >= 2 {
            split_leakage.push(SplitLeakage { hash: hash.clone(), bytes, splits, images: images.clone() });
        }
        duplicate_groups.push(DuplicateGroup { hash, bytes, images });
    }

    let (near_duplicate_groups, near_duplicate_leakage) = if opts.perceptual {
        cluster_perceptual(&perceptual_entries, opts.max_hamming_distance.min(64))
    } else {
        (Vec::new(), Vec::new())
    };

    let stats = dataset.stats();
    let empty_classes = (0..dataset.classes.len())
        .filter(|&c| stats.class_counts.get(c).copied().unwrap_or(0) == 0)
        .collect();

    AuditReport {
        splits: dataset.split_sizes(),
        duplicate_groups,
        split_leakage,
        near_duplicate_groups,
        near_duplicate_leakage,
        unreadable,
        stats,
        empty_classes,
    }
}

struct PerceptualEntry {
    split: Split,
    index: usize,
    path: PathBuf,
    byte_key: (u128, u64),
    dhash: u64,
}

fn distinct_splits_of(splits: impl Iterator<Item = Split>) -> Vec<Split> {
    let mut present = [false; 3];
    for s in splits {
        present[s as usize] = true;
    }
    Split::ALL.into_iter().filter(|&s| present[s as usize]).collect()
}

pub(crate) struct Dsu {
    parent: Vec<usize>,
    rank: Vec<u8>,
}

impl Dsu {
    pub(crate) fn new(n: usize) -> Self {
        Self { parent: (0..n).collect(), rank: vec![0; n] }
    }

    pub(crate) fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let p = self.parent[x];
            self.parent[x] = self.parent[p];
            x = p;
        }
        x
    }

    pub(crate) fn union(&mut self, a: usize, b: usize) {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra == rb {
            return;
        }
        if self.rank[ra] < self.rank[rb] {
            self.parent[ra] = rb;
        } else {
            self.parent[rb] = ra;
            if self.rank[ra] == self.rank[rb] {
                self.rank[ra] += 1;
            }
        }
    }
}

/// Connects unique hashes within `threshold` Hamming distance using pigeonhole multi-index hashing when large.
pub(crate) fn connect_hashes(hashes: &[u64], threshold: u32, dsu: &mut Dsu) {
    let m = hashes.len();
    if m < 2 || threshold == 0 {
        return;
    }
    if threshold >= 64 {
        for u in 1..m {
            dsu.union(0, u);
        }
        return;
    }
    if m <= 2048 || threshold > 7 {
        for (u, &hu) in hashes.iter().enumerate() {
            for (v, &hv) in hashes.iter().enumerate().skip(u + 1) {
                if hamming_distance(hu, hv) <= threshold {
                    dsu.union(u, v);
                }
            }
        }
        return;
    }
    let num_bands = (threshold + 1) as usize;
    let mut buckets: HashMap<u64, Vec<usize>> = HashMap::new();
    for b in 0..num_bands {
        buckets.clear();
        let bit_start = (b * 64) / num_bands;
        let mask = (1u64 << (((b + 1) * 64) / num_bands - bit_start)) - 1;
        for (idx, &h) in hashes.iter().enumerate() {
            buckets.entry((h >> bit_start) & mask).or_default().push(idx);
        }
        for idxs in buckets.values().filter(|v| v.len() >= 2) {
            for (i, &u) in idxs.iter().enumerate() {
                for &v in &idxs[i + 1..] {
                    if hamming_distance(hashes[u], hashes[v]) <= threshold {
                        dsu.union(u, v);
                    }
                }
            }
        }
    }
}

fn row_max_hamming(ha: u64, rest: &[u64]) -> u32 {
    let mut best = 0u32;
    for &hb in rest {
        best = best.max(hamming_distance(ha, hb));
        if best == 64 {
            break;
        }
    }
    best
}

/// Exact maximum pairwise Hamming distance across distinct 64-bit hashes.
pub(crate) fn exact_max_hamming(hashes: &[u64]) -> u32 {
    if hashes.len() < 2 {
        return 0;
    }
    if hashes.len() <= 1024 {
        let mut best = 0u32;
        for (i, &ha) in hashes.iter().enumerate() {
            best = best.max(row_max_hamming(ha, &hashes[i + 1..]));
            if best == 64 {
                return 64;
            }
        }
        return best;
    }
    (0..hashes.len())
        .into_par_iter()
        .map(|i| row_max_hamming(hashes[i], &hashes[i + 1..]))
        .reduce(|| 0, u32::max)
}

pub(crate) fn intern<K: Eq + std::hash::Hash, V>(
    map: &mut HashMap<K, usize>,
    vec: &mut Vec<V>,
    key: K,
    init: impl FnOnce() -> V,
) -> usize {
    *map.entry(key).or_insert_with(|| {
        let id = vec.len();
        vec.push(init());
        id
    })
}

/// Interns `(member_id, dhash)` pairs into unique hash buckets and connects them via `Dsu` within `threshold`.
pub(crate) fn cluster_dhashes<M>(
    items: impl IntoIterator<Item = (M, u64)>,
    threshold: u32,
) -> (Vec<u64>, Vec<Vec<M>>, Dsu) {
    let (mut hash_to_id, mut unique_hashes, mut buckets) = (HashMap::new(), Vec::new(), Vec::new());
    for (member, h) in items {
        let hid = intern(&mut hash_to_id, &mut buckets, h, || {
            unique_hashes.push(h);
            Vec::new()
        });
        buckets[hid].push(member);
    }
    let mut dsu = Dsu::new(unique_hashes.len());
    connect_hashes(&unique_hashes, threshold, &mut dsu);
    (unique_hashes, buckets, dsu)
}

fn cluster_perceptual(
    entries: &[PerceptualEntry],
    threshold: u32,
) -> (Vec<NearDuplicateGroup>, Vec<NearDuplicateLeakage>) {
    if entries.len() < 2 {
        return (Vec::new(), Vec::new());
    }

    let (unique_hashes, node_entries, mut dsu) =
        cluster_dhashes(entries.iter().enumerate().map(|(i, e)| (i, e.dhash)), threshold);

    let mut root_to_comp: HashMap<usize, usize> = HashMap::new();
    let mut comps: Vec<(Vec<usize>, Vec<u64>)> = Vec::new();
    for (node, members) in node_entries.into_iter().enumerate() {
        let comp = intern(&mut root_to_comp, &mut comps, dsu.find(node), || (Vec::new(), Vec::new()));
        comps[comp].0.extend(members);
        comps[comp].1.push(unique_hashes[node]);
    }
    comps.retain(|(m, _)| m.len() >= 2);
    for (m, _) in &mut comps {
        m.sort_unstable();
    }
    comps.sort_by_key(|(m, _)| m[0]);

    let (mut near_groups, mut near_leakage) = (Vec::new(), Vec::new());
    for (member_idxs, hashes) in comps {
        let first_key = entries[member_idxs[0]].byte_key;
        if member_idxs.iter().all(|&i| entries[i].byte_key == first_key) {
            continue;
        }
        let max_distance = exact_max_hamming(&hashes);
        let dhash = format!("{:016x}", entries[member_idxs[0]].dhash);
        let images: Vec<PerceptualImageRef> = member_idxs
            .iter()
            .map(|&i| {
                let e = &entries[i];
                PerceptualImageRef {
                    split: e.split,
                    index: e.index,
                    path: e.path.clone(),
                    dhash: format!("{:016x}", e.dhash),
                }
            })
            .collect();
        let splits = distinct_splits_of(images.iter().map(|i| i.split));
        if splits.len() >= 2 {
            near_leakage.push(NearDuplicateLeakage {
                dhash: dhash.clone(),
                max_distance,
                splits,
                images: images.clone(),
            });
        }
        near_groups.push(NearDuplicateGroup { dhash, max_distance, images });
    }
    (near_groups, near_leakage)
}

/// Streaming 128-bit content hasher (two 64-bit multiply-rotate lanes over 8-byte words).
pub(crate) struct Hasher128 {
    a: u64,
    b: u64,
    tail: [u8; 8],
    tail_len: usize,
    total_len: u64,
}

impl Hasher128 {
    const K1: u64 = 0x9e37_79b9_7f4a_7c15;
    const K2: u64 = 0xc2b2_ae3d_27d4_eb4f;

    pub(crate) fn new() -> Self {
        Self { a: 0x243f_6a88_85a3_08d3, b: 0x1319_8a2e_0370_7344, tail: [0; 8], tail_len: 0, total_len: 0 }
    }

    #[inline]
    fn mix_word(&mut self, w: [u8; 8]) {
        let v = u64::from_le_bytes(w);
        self.a = (self.a ^ v).wrapping_mul(Self::K1).rotate_left(29);
        self.b = (self.b ^ v.rotate_left(32)).wrapping_mul(Self::K2).rotate_left(31);
    }

    pub(crate) fn update(&mut self, mut bytes: &[u8]) {
        self.total_len = self.total_len.wrapping_add(bytes.len() as u64);
        if self.tail_len > 0 {
            let need = 8 - self.tail_len;
            if bytes.len() < need {
                self.tail[self.tail_len..self.tail_len + bytes.len()].copy_from_slice(bytes);
                self.tail_len += bytes.len();
                return;
            }
            self.tail[self.tail_len..8].copy_from_slice(&bytes[..need]);
            let w = self.tail;
            self.tail_len = 0;
            self.mix_word(w);
            bytes = &bytes[need..];
        }
        let (words, rem) = bytes.as_chunks::<8>();
        for &w in words {
            self.mix_word(w);
        }
        if !rem.is_empty() {
            self.tail[..rem.len()].copy_from_slice(rem);
            self.tail_len = rem.len();
        }
    }

    pub(crate) fn finish(self) -> u128 {
        let mut last = [0u8; 8];
        last[..self.tail_len].copy_from_slice(&self.tail[..self.tail_len]);
        let v = u64::from_le_bytes(last) ^ ((self.tail_len as u64) << 56);
        let a = crate::splitmix64(&mut ((self.a ^ self.total_len) ^ v));
        let b =
            crate::splitmix64(&mut ((self.b ^ self.total_len.rotate_left(32)) ^ v.wrapping_mul(Self::K1)));
        ((a as u128) << 64) | b as u128
    }
}

pub(crate) fn hash128(bytes: &[u8]) -> u128 {
    let mut h = Hasher128::new();
    h.update(bytes);
    h.finish()
}

fn hash128_file_with_buf(path: &Path, buf: &mut [u8]) -> std::io::Result<(u128, u64)> {
    crate::guard::check(path)?;
    let mut file = std::fs::File::open(path)?;
    let (mut h, mut total) = (Hasher128::new(), 0u64);
    loop {
        match file.read(buf) {
            Ok(0) => return Ok((h.finish(), total)),
            Ok(n) => {
                h.update(&buf[..n]);
                total += n as u64;
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_hash_matches_one_shot_across_chunk_sizes() {
        let data: Vec<u8> = (0..1027).map(|i| (i * 37 + 11) as u8).collect();
        let expected = hash128(&data);
        for chunk in [1, 3, 7, 8, 9, 13, 64, 511, 1027] {
            let mut h = Hasher128::new();
            data.chunks(chunk).for_each(|p| h.update(p));
            assert_eq!(h.finish(), expected, "chunk size {chunk}");
        }
        assert_ne!(hash128(b"abc"), hash128(b"abd"));
        assert_ne!(hash128(b""), hash128(b"\0"));
        assert_ne!(hash128(&[0u8; 8]), hash128(&[0u8; 9]));
    }

    #[test]
    fn dhash_invariance_and_multi_index_matches_bruteforce() {
        assert_eq!(dhash_image(&Image { width: 0, height: 0, data: Vec::new() }), 0);

        let mut img = Image::new(64, 48, [0, 0, 0]);
        for y in 0..48 {
            for x in 0..64 {
                img.set_pixel(
                    x,
                    y,
                    [
                        ((x * 4) as u8).saturating_add(if y > 24 { 40 } else { 0 }),
                        ((x * 3 + y * 2) % 255) as u8,
                        255u32.saturating_sub(x * 3) as u8,
                    ],
                );
            }
        }
        let h_orig = dhash_image(&img);
        assert!(hamming_distance(h_orig, dhash_image(&crate::resize::resize(&img, 32, 24))) <= 2);

        let mut inv = Image::new(64, 48, [0, 0, 0]);
        for y in 0..48 {
            for x in 0..64 {
                inv.set_pixel(x, y, img.pixel(63 - x, y));
            }
        }
        assert!(hamming_distance(h_orig, dhash_image(&inv)) >= 20);

        let mut rng = crate::Rng::new(2026);
        let mut hashes: Vec<u64> = (0..2100).map(|_| rng.next_u64()).collect();
        for &(src, dst, flips) in &[(10, 1500, 1u32), (20, 2099, 3), (30, 1024, 6), (40, 2050, 7)] {
            hashes[dst] = (0..flips).fold(hashes[src], |h, b| h ^ (1u64 << (b * 9 % 64)));
        }
        for threshold in [1u32, 3, 6, 7] {
            let (mut dsu_mih, mut dsu_bf) = (Dsu::new(hashes.len()), Dsu::new(hashes.len()));
            connect_hashes(&hashes, threshold, &mut dsu_mih);
            for u in 0..hashes.len() {
                for v in (u + 1)..hashes.len() {
                    if hamming_distance(hashes[u], hashes[v]) <= threshold {
                        dsu_bf.union(u, v);
                    }
                }
            }
            let canon = |dsu: &mut Dsu| -> Vec<usize> {
                let mut root_min = HashMap::new();
                (0..hashes.len()).for_each(|i| {
                    root_min.entry(dsu.find(i)).or_insert(i);
                });
                (0..hashes.len()).map(|i| root_min[&dsu.find(i)]).collect()
            };
            assert_eq!(canon(&mut dsu_mih), canon(&mut dsu_bf), "threshold {threshold}");
        }

        assert_eq!(dhash_image(&Image::new(4, 3, [120, 80, 40])), 0);
        let mut tiny = Image::new(5, 4, [0, 0, 0]);
        for y in 0..4 {
            for x in 0..5 {
                let v = (255 - x * 50) as u8;
                tiny.set_pixel(x, y, [v, v, v]);
            }
        }
        assert_eq!(dhash_image(&tiny), u64::MAX);

        let mut big: Vec<u64> = (0..512u64).collect();
        big.push(!511u64);
        assert_eq!(exact_max_hamming(&big), 64);

        let opts: AuditOptions = serde_json::from_str(r#"{"perceptual": true}"#).unwrap();
        assert_eq!(opts, AuditOptions::perceptual(DEFAULT_DHASH_THRESHOLD));
    }

    #[test]
    #[should_panic(expected = "image buffer")]
    fn dhash_image_panics_on_truncated_buffer() {
        let _ = dhash_image(&Image { width: 9, height: 8, data: Vec::new() });
    }
}
