//! Dataset exact and perceptual (`dHash`) near-duplicate deduplication and pruning.

use super::merge::{check_yolo_split_counts, write_yolo_splits};
use super::{CollisionPolicy, default_true};
use crate::Split;
use crate::audit::{
    DEFAULT_DHASH_THRESHOLD, DecodedDhash, Dsu, ScannedContent, UnreadableImage, connect_hashes,
    exact_max_hamming, scan_dataset_images,
};
use crate::dataset::{ImageEntry, LoadReport, LoadedDataset, open};
use crate::error::{DataError, Result};
use crate::image::probe_size;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

fn default_dhash_threshold() -> u32 {
    DEFAULT_DHASH_THRESHOLD
}

/// Which image to keep inside each duplicate / near-duplicate group.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DedupKeepPolicy {
    /// Keep the earliest image in deterministic split and dataset order. Default.
    #[default]
    KeepFirst,
    /// Keep the image with the largest pixel area (`width * height`); ties break by deterministic order.
    KeepLargestResolution,
    /// Keep the image with the most bounding-box annotations; ties break by deterministic order.
    KeepMostBoxes,
}

/// How duplicate / near-duplicate groups spanning multiple splits (`train`, `val`, `test`) are resolved.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CrossSplitPolicy {
    /// Prefer keeping a copy in `train` over `val` over `test`. Default.
    #[default]
    PreferTrain,
    /// Prefer keeping a copy in `val` over `test` over `train`.
    PreferVal,
    /// Prefer keeping a copy in `test` over `val` over `train`.
    PreferTest,
    /// Ignore split membership and apply [`DedupKeepPolicy`] globally across all members of the group.
    IgnoreSplit,
    /// Deduplicate only within each split independently; never match or drop images across different splits.
    WithinSplitOnly,
}

impl CrossSplitPolicy {
    fn split_priority_order(self) -> Option<[Split; 3]> {
        match self {
            CrossSplitPolicy::PreferTrain => Some([Split::Train, Split::Val, Split::Test]),
            CrossSplitPolicy::PreferVal => Some([Split::Val, Split::Test, Split::Train]),
            CrossSplitPolicy::PreferTest => Some([Split::Test, Split::Val, Split::Train]),
            CrossSplitPolicy::IgnoreSplit | CrossSplitPolicy::WithinSplitOnly => None,
        }
    }
}

/// How members of a [`DedupGroup`] were matched.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DedupMatchKind {
    /// Every member in the group has identical file bytes.
    Exact,
    /// At least two members have distinct file bytes and were linked via 64-bit `dHash` proximity.
    Perceptual,
}

/// Configuration for [`deduplicate_dataset`], [`write_deduplicated`], and [`deduplicate_path`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct DedupOptions {
    /// Decode images and cluster perceptual near-duplicates via 64-bit `dHash` alongside exact duplicates.
    #[serde(default = "default_true")]
    pub perceptual: bool,
    /// Maximum Hamming distance (`0..=64`) between two 64-bit `dHash` values to link them.
    #[serde(default = "default_dhash_threshold")]
    pub max_hamming_distance: u32,
    /// Policy choosing which image to keep within each duplicate group.
    pub keep: DedupKeepPolicy,
    /// How cross-split duplicate/near-duplicate matches are handled.
    pub cross_split: CrossSplitPolicy,
    /// When `true`, return the full [`DedupReport`] without creating or writing any output directory or files.
    pub dry_run: bool,
    /// How filename collisions within a split are disambiguated when materialising on disk.
    pub collisions: CollisionPolicy,
}

impl Default for DedupOptions {
    fn default() -> Self {
        Self {
            perceptual: true,
            max_hamming_distance: DEFAULT_DHASH_THRESHOLD,
            keep: DedupKeepPolicy::KeepFirst,
            cross_split: CrossSplitPolicy::PreferTrain,
            dry_run: false,
            collisions: CollisionPolicy::PrefixOnCollision,
        }
    }
}

/// One image participating in a [`DedupGroup`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DedupItem {
    /// Split containing the image.
    pub split: Split,
    /// 0-based index within that split's [`crate::FileDataset`].
    pub index: usize,
    /// Source image path on disk.
    pub path: PathBuf,
    /// File length in bytes.
    pub bytes: u64,
    /// Image `(width, height)` in pixels when known.
    pub resolution: Option<(u32, u32)>,
    /// Number of bounding-box annotations on this image.
    pub boxes: usize,
    /// 64-bit perceptual difference hash formatted as 16 lowercase hex characters.
    pub dhash: Option<String>,
}

/// One resolved duplicate or perceptual near-duplicate group, naming the single kept image and dropped items.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DedupGroup {
    /// Whether all members share identical bytes (`Exact`) or include byte-distinct `dHash` matches (`Perceptual`).
    pub kind: DedupMatchKind,
    /// Exact maximum pairwise Hamming distance (`0..=64`) across members (`0` for exact groups).
    pub max_distance: u32,
    /// `true` when the group contained images from two or more distinct splits.
    pub cross_split: bool,
    /// Representative image retained in the deduplicated dataset.
    pub kept: DedupItem,
    /// Redundant images pruned from the dataset, in deterministic `(split, index)` order.
    pub dropped: Vec<DedupItem>,
}

/// Summary report produced by [`deduplicate_dataset`], [`write_deduplicated`], and [`deduplicate_path`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DedupReport {
    /// Whether this run was a preview-only dry run (no files written).
    pub dry_run: bool,
    /// Output YOLO root directory when materialised on disk (`None` for in-memory or `dry_run`).
    pub out_root: Option<PathBuf>,
    /// Input image counts per split `[train, val, test]`.
    pub input_splits: [usize; 3],
    /// Surviving image counts per split `[train, val, test]`.
    pub output_splits: [usize; 3],
    /// Dropped image counts per split `[train, val, test]`.
    pub dropped_splits: [usize; 3],
    /// Resolved duplicate / near-duplicate groups in deterministic first-entry order.
    pub groups: Vec<DedupGroup>,
    /// Images that could not be read (or decoded when `perceptual` is `true`).
    pub unreadable: Vec<UnreadableImage>,
    /// Number of output image filenames disambiguated on disk.
    pub renamed_collisions: usize,
}

impl DedupReport {
    /// Total input images across all splits.
    pub fn total_input(&self) -> usize {
        self.input_splits.iter().sum()
    }
    /// Total surviving images across all splits.
    pub fn total_kept(&self) -> usize {
        self.output_splits.iter().sum()
    }
    /// Total dropped images across all splits.
    pub fn total_dropped(&self) -> usize {
        self.dropped_splits.iter().sum()
    }
    /// Number of duplicate / near-duplicate groups that spanned two or more splits.
    pub fn cross_split_groups(&self) -> usize {
        self.groups.iter().filter(|g| g.cross_split).count()
    }
    /// `true` when no duplicate or near-duplicate images were found and no unreadable images occurred.
    pub fn is_clean(&self) -> bool {
        self.groups.is_empty() && self.unreadable.is_empty()
    }
}

struct ReadableNode {
    split: Split,
    index: usize,
    path: PathBuf,
    byte_key: (u128, u64),
    dhash: Option<u64>,
    resolution: Option<(u32, u32)>,
    boxes: usize,
}

fn intern<K: Eq + std::hash::Hash, V>(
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

fn cluster_nodes(
    nodes: &[ReadableNode],
    subset: &[usize],
    perceptual: bool,
    threshold: u32,
) -> Vec<Vec<usize>> {
    if subset.len() < 2 {
        return Vec::new();
    }
    let mut dsu = Dsu::new(subset.len());

    let mut byte_first: HashMap<(u128, u64), usize> = HashMap::with_capacity(subset.len());
    for (local_i, &node_i) in subset.iter().enumerate() {
        if let Some(&first) = byte_first.get(&nodes[node_i].byte_key) {
            dsu.union(first, local_i);
        } else {
            byte_first.insert(nodes[node_i].byte_key, local_i);
        }
    }

    if perceptual {
        let (mut hash_to_id, mut unique_hashes, mut hash_members) = (HashMap::new(), Vec::new(), Vec::new());
        for (local_i, &node_i) in subset.iter().enumerate() {
            let Some(h) = nodes[node_i].dhash else { continue };
            let hid = intern(&mut hash_to_id, &mut hash_members, h, || {
                unique_hashes.push(h);
                Vec::new()
            });
            hash_members[hid].push(local_i);
        }
        let mut hash_dsu = Dsu::new(unique_hashes.len());
        if unique_hashes.len() >= 2 {
            connect_hashes(&unique_hashes, threshold, &mut hash_dsu);
        }
        let mut root_rep: HashMap<usize, usize> = HashMap::new();
        for (hid, members) in hash_members.iter().enumerate() {
            let first = members[0];
            for &m in &members[1..] {
                dsu.union(first, m);
            }
            if let Some(&prev) = root_rep.get(&hash_dsu.find(hid)) {
                dsu.union(prev, first);
            } else {
                root_rep.insert(hash_dsu.find(hid), first);
            }
        }
    }

    let (mut root_to_comp, mut comps) = (HashMap::new(), Vec::new());
    for (local_i, &node_i) in subset.iter().enumerate() {
        let cid = intern(&mut root_to_comp, &mut comps, dsu.find(local_i), Vec::new);
        comps[cid].push(node_i);
    }

    let mut out: Vec<Vec<usize>> = comps
        .into_iter()
        .filter(|c| c.len() >= 2)
        .map(|mut c| {
            c.sort_unstable();
            c
        })
        .collect();
    out.sort_by_key(|c| c[0]);
    out
}

fn select_winner(
    nodes: &[ReadableNode],
    members: &[usize],
    resolutions: &HashMap<usize, Option<(u32, u32)>>,
    opts: &DedupOptions,
) -> usize {
    let candidates: Vec<usize> = match opts.cross_split.split_priority_order() {
        Some(order) => {
            let best_split = order
                .into_iter()
                .find(|&sp| members.iter().any(|&ni| nodes[ni].split == sp))
                .expect("non-empty group has at least one split");
            members.iter().copied().filter(|&ni| nodes[ni].split == best_split).collect()
        }
        None => members.to_vec(),
    };
    let best_by = |score: &dyn Fn(usize) -> u64| {
        let mut best = candidates[0];
        let mut best_score = score(best);
        for &ni in &candidates[1..] {
            let s = score(ni);
            if s > best_score {
                best = ni;
                best_score = s;
            }
        }
        best
    };
    match opts.keep {
        DedupKeepPolicy::KeepFirst => candidates[0],
        DedupKeepPolicy::KeepLargestResolution => best_by(&|ni| {
            resolutions.get(&ni).copied().flatten().map_or(0, |(w, h)| (w as u64).saturating_mul(h as u64))
        }),
        DedupKeepPolicy::KeepMostBoxes => best_by(&|ni| nodes[ni].boxes as u64),
    }
}

/// Deduplicates an opened [`LoadedDataset`] in memory using [`crate::audit`]'s exact 128-bit content hash and
/// optional 64-bit `dHash` near-duplicate clustering.
pub fn deduplicate_dataset(
    dataset: &LoadedDataset,
    opts: &DedupOptions,
) -> Result<(LoadedDataset, DedupReport)> {
    let input_splits = dataset.split_sizes();
    let scanned = scan_dataset_images(dataset, opts.perceptual);

    let mut unreadable = Vec::new();
    let mut nodes = Vec::with_capacity(scanned.len());
    for item in scanned {
        let entry = &dataset.split(item.split).entries()[item.index];
        let mut push_unreadable = |path: PathBuf, message: String| {
            unreadable.push(UnreadableImage { split: item.split, index: item.index, path, message });
        };
        match item.content {
            Ok(ScannedContent { digest, bytes, perceptual }) => {
                let (dhash, resolution) = match perceptual {
                    Some(Ok(DecodedDhash { dhash, size })) => (Some(dhash), Some(size)),
                    Some(Err(message)) => {
                        push_unreadable(item.path.clone(), message);
                        (None, entry.size)
                    }
                    None => (None, entry.size),
                };
                nodes.push(ReadableNode {
                    split: item.split,
                    index: item.index,
                    path: item.path,
                    byte_key: (digest, bytes),
                    dhash,
                    resolution,
                    boxes: entry.boxes.len(),
                });
            }
            Err(message) => push_unreadable(item.path, message),
        }
    }

    let threshold = opts.max_hamming_distance.min(64);
    let raw_components = if opts.cross_split == CrossSplitPolicy::WithinSplitOnly {
        let mut all = Vec::new();
        for split in Split::ALL {
            let subset: Vec<usize> =
                nodes.iter().enumerate().filter(|(_, n)| n.split == split).map(|(i, _)| i).collect();
            all.extend(cluster_nodes(&nodes, &subset, opts.perceptual, threshold));
        }
        all.sort_by_key(|c| c[0]);
        all
    } else {
        let all_idxs: Vec<usize> = (0..nodes.len()).collect();
        cluster_nodes(&nodes, &all_idxs, opts.perceptual, threshold)
    };

    let mut resolutions: HashMap<usize, Option<(u32, u32)>> =
        raw_components.iter().flatten().map(|&ni| (ni, nodes[ni].resolution)).collect();
    if opts.keep == DedupKeepPolicy::KeepLargestResolution {
        let to_probe: Vec<usize> =
            raw_components.iter().flatten().copied().filter(|&ni| nodes[ni].resolution.is_none()).collect();
        let probed: Vec<(usize, Option<(u32, u32)>)> = to_probe
            .par_iter()
            .map(|&ni| (ni, crate::par::serial(|| probe_size(&nodes[ni].path)).ok()))
            .collect();
        for (ni, dims) in probed {
            if dims.is_some() {
                resolutions.insert(ni, dims);
            }
        }
    }

    let mut dropped_flags: [Vec<bool>; 3] = std::array::from_fn(|i| vec![false; input_splits[i]]);
    let mut dropped_splits = [0usize; 3];
    let mut groups = Vec::with_capacity(raw_components.len());

    let to_item = |ni: usize| {
        let n = &nodes[ni];
        DedupItem {
            split: n.split,
            index: n.index,
            path: n.path.clone(),
            bytes: n.byte_key.1,
            resolution: resolutions.get(&ni).copied().flatten().or(n.resolution),
            boxes: n.boxes,
            dhash: n.dhash.map(|h| format!("{h:016x}")),
        }
    };

    for comp in raw_components {
        let first_key = nodes[comp[0]].byte_key;
        let all_exact = comp.iter().all(|&ni| nodes[ni].byte_key == first_key);
        let kind = if all_exact { DedupMatchKind::Exact } else { DedupMatchKind::Perceptual };
        let max_distance = if all_exact {
            0
        } else {
            let mut hashes: Vec<u64> = comp.iter().filter_map(|&ni| nodes[ni].dhash).collect();
            hashes.sort_unstable();
            hashes.dedup();
            exact_max_hamming(&hashes)
        };
        let first_split = nodes[comp[0]].split;
        let cross_split = comp.iter().any(|&ni| nodes[ni].split != first_split);
        let kept_idx = select_winner(&nodes, &comp, &resolutions, opts);
        let kept = to_item(kept_idx);
        let mut dropped = Vec::with_capacity(comp.len() - 1);
        for &ni in &comp {
            if ni != kept_idx {
                let n = &nodes[ni];
                dropped_flags[n.split as usize][n.index] = true;
                dropped_splits[n.split as usize] += 1;
                dropped.push(to_item(ni));
            }
        }
        groups.push(DedupGroup { kind, max_distance, cross_split, kept, dropped });
    }

    let mut output_splits = [0usize; 3];
    let out_entries: [Vec<ImageEntry>; 3] = std::array::from_fn(|si| {
        let split = Split::ALL[si];
        let kept: Vec<ImageEntry> = dataset
            .split(split)
            .entries()
            .iter()
            .enumerate()
            .filter(|&(i, _)| !dropped_flags[si][i])
            .map(|(_, e)| e.clone())
            .collect();
        output_splits[si] = kept.len();
        kept
    });

    let pruned = LoadedDataset::from_split_vecs(
        dataset.format,
        dataset.root.clone(),
        dataset.classes.clone(),
        out_entries,
        LoadReport::default(),
        dataset.sources.clone(),
    );
    let report = DedupReport {
        dry_run: opts.dry_run,
        out_root: None,
        input_splits,
        output_splits,
        dropped_splits,
        groups,
        unreadable,
        renamed_collisions: 0,
    };
    Ok((pruned, report))
}

/// Deduplicates `dataset` according to `opts` and, unless `opts.dry_run` is `true`, materialises a clean YOLO
/// dataset into `out`.
pub fn write_deduplicated(dataset: &LoadedDataset, out: &Path, opts: &DedupOptions) -> Result<DedupReport> {
    let (pruned, mut report) = deduplicate_dataset(dataset, opts)?;
    if opts.dry_run {
        return Ok(report);
    }

    check_yolo_split_counts(
        report.output_splits,
        "nothing to write: deduplicated dataset has no surviving images",
        "a YOLO dataset needs train or val images, and the deduplicated dataset only has test images",
    )?;
    if let Some(bad) =
        report.unreadable.iter().find(|u| pruned.split(u.split).entries().iter().any(|e| e.image == u.path))
    {
        return Err(DataError::Config(format!(
            "cannot write deduplicated dataset with unreadable surviving image {} ({}): {}",
            bad.path.display(),
            bad.split,
            bad.message
        )));
    }
    if !opts.perceptual {
        let surviving: Vec<(Split, &Path)> = Split::ALL
            .into_iter()
            .flat_map(|s| pruned.split(s).entries().iter().map(move |e| (s, e.image.as_path())))
            .collect();
        let probed: Vec<Option<(Split, &Path, DataError)>> = surviving
            .par_iter()
            .map(|&(split, path)| crate::par::serial(|| probe_size(path)).err().map(|err| (split, path, err)))
            .collect();
        if let Some((split, path, err)) = probed.into_iter().flatten().next() {
            return Err(DataError::Config(format!(
                "cannot write deduplicated dataset with unreadable surviving image {} ({}): {err}",
                path.display(),
                split,
            )));
        }
    }

    let splits: [Vec<(usize, ImageEntry)>; 3] = std::array::from_fn(|i| {
        pruned.split(Split::ALL[i]).entries().iter().cloned().map(|e| (0usize, e)).collect()
    });
    let prefixes = [String::from("img")];
    let (_, _, renamed_collisions) = write_yolo_splits(
        out,
        &splits,
        &pruned.classes,
        &prefixes,
        opts.collisions,
        "# deduplicated by FOLO",
    )?;

    report.out_root = Some(out.to_path_buf());
    report.renamed_collisions = renamed_collisions;
    Ok(report)
}

/// Opens `input`, deduplicates it according to `opts`, and (unless `opts.dry_run`) writes a clean YOLO dataset.
pub fn deduplicate_path(input: impl AsRef<Path>, out: &Path, opts: &DedupOptions) -> Result<DedupReport> {
    write_deduplicated(&open(input)?, out, opts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dedup_options_defaults_and_serde_round_trip() {
        let def = DedupOptions::default();
        assert!(def.perceptual && !def.dry_run);
        assert_eq!(
            (def.max_hamming_distance, def.keep, def.cross_split, def.collisions),
            (
                DEFAULT_DHASH_THRESHOLD,
                DedupKeepPolicy::KeepFirst,
                CrossSplitPolicy::PreferTrain,
                CollisionPolicy::PrefixOnCollision
            )
        );
        let parsed: DedupOptions = serde_json::from_str(
            r#"{"keep":"keep_largest_resolution","cross_split":"prefer_val","dry_run":true}"#,
        )
        .unwrap();
        assert!(parsed.perceptual && parsed.dry_run);
        assert_eq!(
            (parsed.max_hamming_distance, parsed.keep, parsed.cross_split),
            (DEFAULT_DHASH_THRESHOLD, DedupKeepPolicy::KeepLargestResolution, CrossSplitPolicy::PreferVal)
        );
        assert_eq!(
            serde_json::from_str::<DedupOptions>(&serde_json::to_string(&parsed).unwrap()).unwrap(),
            parsed
        );
    }

    #[test]
    fn select_winner_respects_split_priority_and_keep_policies() {
        let mk = |split: Split, index: usize, resolution: Option<(u32, u32)>, boxes: usize| ReadableNode {
            split,
            index,
            path: PathBuf::from(format!("{split}_{index}.jpg")),
            byte_key: (index as u128, 100),
            dhash: Some(0),
            resolution,
            boxes,
        };
        let nodes = vec![
            mk(Split::Train, 0, Some((320, 240)), 1),
            mk(Split::Train, 1, Some((640, 480)), 5),
            mk(Split::Val, 0, Some((1280, 720)), 2),
            mk(Split::Test, 0, Some((1920, 1080)), 10),
        ];
        let members = [0usize, 1, 2, 3];
        let res_map: HashMap<usize, Option<(u32, u32)>> =
            nodes.iter().enumerate().map(|(i, n)| (i, n.resolution)).collect();

        for (keep, cross_split, want) in [
            (DedupKeepPolicy::KeepFirst, CrossSplitPolicy::PreferTrain, 0),
            (DedupKeepPolicy::KeepLargestResolution, CrossSplitPolicy::PreferTrain, 1),
            (DedupKeepPolicy::KeepFirst, CrossSplitPolicy::PreferVal, 2),
            (DedupKeepPolicy::KeepFirst, CrossSplitPolicy::PreferTest, 3),
            (DedupKeepPolicy::KeepLargestResolution, CrossSplitPolicy::IgnoreSplit, 3),
            (DedupKeepPolicy::KeepMostBoxes, CrossSplitPolicy::IgnoreSplit, 3),
        ] {
            let opts = DedupOptions { keep, cross_split, ..Default::default() };
            assert_eq!(select_winner(&nodes, &members, &res_map, &opts), want);
        }
    }
}
