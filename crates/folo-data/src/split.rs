//! Deterministic multi-label stratified dataset splitting (`train` / `val` / optional `test`).

use crate::convert::{Converted, convert};
use crate::dataset::{Dataset, FileDataset, ImageEntry, LoadReport, LoadedDataset};
use crate::error::{DataError, Result};
use crate::rng::Rng;
use crate::{Format, Split};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

/// Configuration for deterministic multi-label stratified splitting.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SplitConfig {
    /// Fraction of images assigned to `train` (finite, in `[0.0, 1.0]`).
    pub train: f64,
    /// Fraction of images assigned to `val` (finite, in `[0.0, 1.0]`).
    pub val: f64,
    /// Fraction of images assigned to `test` (finite, in `[0.0, 1.0]`).
    pub test: f64,
    /// Seed driving sample ordering and tie-breaking.
    pub seed: u64,
}

impl Default for SplitConfig {
    fn default() -> Self {
        Self::train_val(0.8, 0.2, 0)
    }
}

impl SplitConfig {
    /// Two-way `train` / `val` split (`test = 0.0`).
    pub const fn train_val(train: f64, val: f64, seed: u64) -> Self {
        Self { train, val, test: 0.0, seed }
    }

    /// Three-way `train` / `val` / `test` split.
    pub const fn train_val_test(train: f64, val: f64, test: f64, seed: u64) -> Self {
        Self { train, val, test, seed }
    }

    /// Ratios as `[train, val, test]`.
    pub const fn ratios(&self) -> [f64; 3] {
        [self.train, self.val, self.test]
    }

    /// Validates that ratios are finite, non-negative, and sum to `1.0` within `1e-6`.
    pub fn validate(&self) -> Result<()> {
        let ratios = self.ratios();
        for (name, r) in [("train", ratios[0]), ("val", ratios[1]), ("test", ratios[2])] {
            if !r.is_finite() || !(0.0..=1.0).contains(&r) {
                return Err(DataError::Config(format!(
                    "split ratio `{name}` must be finite and in [0.0, 1.0], got {r}"
                )));
            }
        }
        let sum: f64 = ratios.iter().sum();
        if !sum.is_finite() || (sum - 1.0).abs() > 1e-6 {
            return Err(DataError::Config(format!(
                "split ratios train ({}) + val ({}) + test ({}) must sum to 1.0, got {sum:.6}",
                self.train, self.val, self.test
            )));
        }
        Ok(())
    }
}

/// 0-based sample indices assigned to each split by [`stratified_indices`] or [`split_indices`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SplitIndices {
    /// Sample indices assigned to `train` (sorted ascending).
    pub train: Vec<usize>,
    /// Sample indices assigned to `val` (sorted ascending).
    pub val: Vec<usize>,
    /// Sample indices assigned to `test` (sorted ascending).
    pub test: Vec<usize>,
}

impl SplitIndices {
    /// Counts `[train, val, test]`.
    pub fn counts(&self) -> [usize; 3] {
        [self.train.len(), self.val.len(), self.test.len()]
    }

    /// Indices for one split.
    pub fn for_split(&self, split: Split) -> &[usize] {
        match split {
            Split::Train => &self.train,
            Split::Val => &self.val,
            Split::Test => &self.test,
        }
    }
}

/// Computes deterministic multi-label stratified split indices for any [`Dataset`].
pub fn split_indices<D: Dataset + ?Sized>(dataset: &D, config: &SplitConfig) -> Result<SplitIndices> {
    let labels: Vec<Vec<u32>> =
        (0..dataset.len()).map(|i| dataset.boxes(i).iter().map(|b| b.class).collect()).collect();
    stratified_indices(&labels, config)
}

/// Computes deterministic multi-label stratified split indices from per-sample class lists.
pub fn stratified_indices(sample_classes: &[Vec<u32>], config: &SplitConfig) -> Result<SplitIndices> {
    config.validate()?;
    let n = sample_classes.len();
    if n == 0 {
        return Err(DataError::Config("cannot split an empty dataset (0 samples)".into()));
    }

    let raw = config.ratios();
    let sum: f64 = raw.iter().sum();
    let ratios = [raw[0] / sum, raw[1] / sum, raw[2] / sum];
    let active: Vec<usize> = (0..3).filter(|&s| ratios[s] > 0.0).collect();
    let mut cap = target_capacities(n, &ratios, &active);

    let mut class_to_idx: BTreeMap<Option<u32>, usize> = BTreeMap::new();
    let mut sample_labels: Vec<Vec<usize>> = Vec::with_capacity(n);
    for classes in sample_classes {
        let mut uniq = Vec::new();
        let mut add = |key| {
            let next = class_to_idx.len();
            let id = *class_to_idx.entry(key).or_insert(next);
            if !uniq.contains(&id) {
                uniq.push(id);
            }
        };
        if classes.is_empty() {
            add(None);
        } else {
            classes.iter().for_each(|&c| add(Some(c)));
        }
        sample_labels.push(uniq);
    }
    let num_labels = class_to_idx.len();

    let mut rng = Rng::new(config.seed);
    let mut order: Vec<usize> = (0..n).collect();
    rng.shuffle(&mut order);

    let mut label_samples = vec![Vec::new(); num_labels];
    for &idx in &order {
        for &l in &sample_labels[idx] {
            label_samples[l].push(idx);
        }
    }
    let mut desired: Vec<[f64; 3]> = label_samples
        .iter()
        .map(|s| [s.len() as f64 * ratios[0], s.len() as f64 * ratios[1], s.len() as f64 * ratios[2]])
        .collect();
    let mut remaining_per_label: Vec<usize> = label_samples.iter().map(Vec::len).collect();
    let (mut assigned, mut buckets, mut remaining_total) =
        (vec![false; n], [Vec::new(), Vec::new(), Vec::new()], n);

    while remaining_total > 0 {
        let Some(rarest) = (0..num_labels)
            .filter(|&l| remaining_per_label[l] > 0)
            .min_by_key(|&l| (remaining_per_label[l], l))
        else {
            break;
        };
        for idx in std::mem::take(&mut label_samples[rarest]) {
            if assigned[idx] {
                continue;
            }
            let chosen = pick_split(rarest, &sample_labels[idx], &desired, &ratios, &cap, &active, &mut rng);
            assigned[idx] = true;
            remaining_total -= 1;
            cap[chosen] -= 1;
            buckets[chosen].push(idx);
            for &l in &sample_labels[idx] {
                remaining_per_label[l] -= 1;
                desired[l][chosen] -= 1.0;
            }
        }
    }

    buckets.iter_mut().for_each(|b| b.sort_unstable());
    let [train, val, test] = buckets;
    Ok(SplitIndices { train, val, test })
}

fn target_capacities(n: usize, ratios: &[f64; 3], active: &[usize]) -> [usize; 3] {
    let (mut cap, mut frac, mut used) = ([0usize; 3], [0.0f64; 3], 0usize);
    for &s in active {
        let exact = n as f64 * ratios[s];
        let floor = (exact.floor() as usize).min(n);
        cap[s] = floor;
        used += floor;
        frac[s] = exact - floor as f64;
    }
    let mut order: Vec<usize> = active.to_vec();
    order.sort_by(|&a, &b| {
        frac[b].total_cmp(&frac[a]).then_with(|| ratios[b].total_cmp(&ratios[a])).then_with(|| a.cmp(&b))
    });
    while used > n {
        let Some(&donor) = active.iter().filter(|&&d| cap[d] > 0).max_by_key(|&&d| cap[d]) else { break };
        cap[donor] -= 1;
        used -= 1;
    }
    for cursor in 0..n.saturating_sub(used) {
        cap[order[cursor % order.len()]] += 1;
    }
    if n >= active.len() {
        for &s in active {
            if cap[s] == 0
                && let Some(&donor) = active.iter().filter(|&&d| cap[d] > 1).max_by_key(|&&d| cap[d])
            {
                cap[donor] -= 1;
                cap[s] += 1;
            }
        }
    }
    debug_assert_eq!(cap.iter().sum::<usize>(), n);
    cap
}

fn best_by_score(candidates: &[usize], score: impl Fn(usize) -> Option<f64>) -> ([usize; 3], usize) {
    const EPS: f64 = 1e-9;
    let (mut best, mut out, mut len) = (f64::NEG_INFINITY, [0usize; 3], 0usize);
    for &s in candidates {
        let Some(v) = score(s) else { continue };
        if len == 0 || v > best + EPS {
            (best, out[0], len) = (v, s, 1);
        } else if (v - best).abs() <= EPS {
            out[len] = s;
            len += 1;
        }
    }
    (out, len)
}

fn pick_split(
    label: usize,
    sample_labels: &[usize],
    desired: &[[f64; 3]],
    ratios: &[f64; 3],
    cap: &[usize; 3],
    active: &[usize],
    rng: &mut Rng,
) -> usize {
    let (best, best_len) = best_by_score(active, |s| (cap[s] > 0).then(|| desired[label][s] / ratios[s]));
    if best_len == 1 {
        return best[0];
    }
    let (co, co_len) = best_by_score(&best[..best_len], |s| {
        Some(sample_labels.iter().filter(|&&l| l != label).map(|&l| desired[l][s] / ratios[s]).sum())
    });
    if co_len == 1 {
        return co[0];
    }
    let max_cap = co[..co_len].iter().map(|&s| cap[s]).max().unwrap_or(0);
    let (mut tied, mut tied_len) = ([0usize; 3], 0usize);
    for &s in &co[..co_len] {
        if cap[s] == max_cap {
            tied[tied_len] = s;
            tied_len += 1;
        }
    }
    if tied_len == 1 { tied[0] } else { tied[rng.below(tied_len)] }
}

fn take_split(split: Split, classes: &[String], entries: &[ImageEntry], idxs: &[usize]) -> FileDataset {
    FileDataset::new(split, classes.to_vec(), idxs.iter().map(|&i| entries[i].clone()).collect())
}

/// Re-splits a [`LoadedDataset`] across its existing splits into deterministic multi-label stratified splits.
pub fn split_dataset(dataset: &LoadedDataset, config: &SplitConfig) -> Result<LoadedDataset> {
    let entries: Vec<ImageEntry> =
        Split::ALL.into_iter().flat_map(|s| dataset.split(s).entries().iter().cloned()).collect();
    let labels: Vec<Vec<u32>> = entries.iter().map(|e| e.boxes.iter().map(|b| b.class).collect()).collect();
    let indices = stratified_indices(&labels, config)?;
    Ok(LoadedDataset {
        format: dataset.format,
        root: dataset.root.clone(),
        classes: dataset.classes.clone(),
        train: take_split(Split::Train, &dataset.classes, &entries, &indices.train),
        val: take_split(Split::Val, &dataset.classes, &entries, &indices.val),
        test: take_split(Split::Test, &dataset.classes, &entries, &indices.test),
        report: LoadReport::default(),
        sources: dataset.sources.clone(),
    })
}

/// Splits a single [`FileDataset`] into `(train, val, test)` [`FileDataset`]s using multi-label stratification.
pub fn split_file_dataset(
    dataset: &FileDataset,
    config: &SplitConfig,
) -> Result<(FileDataset, FileDataset, FileDataset)> {
    let indices = split_indices(dataset, config)?;
    let (classes, entries) = (dataset.class_names(), dataset.entries());
    Ok((
        take_split(Split::Train, classes, entries, &indices.train),
        take_split(Split::Val, classes, entries, &indices.val),
        take_split(Split::Test, classes, entries, &indices.test),
    ))
}

/// Splits `dataset` via [`split_dataset`] and materialises the result on disk in format `to` via [`convert`].
pub fn write_split(
    dataset: &LoadedDataset,
    out: &Path,
    to: Format,
    config: &SplitConfig,
) -> Result<Converted> {
    convert(&split_dataset(dataset, config)?, out, to)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_ratios_and_empty_inputs() {
        assert!(SplitConfig::train_val(0.8, 0.2, 0).validate().is_ok());
        assert!(SplitConfig::train_val_test(0.7, 0.2, 0.1, 0).validate().is_ok());
        for bad in [
            SplitConfig::train_val(0.8, 0.3, 0),
            SplitConfig::train_val(-0.1, 1.1, 0),
            SplitConfig::train_val(f64::NAN, 1.0, 0),
            SplitConfig::train_val(f64::INFINITY, 0.0, 0),
        ] {
            assert!(bad.validate().is_err());
        }
        assert!(stratified_indices(&[], &SplitConfig::default()).is_err());
    }

    #[test]
    fn preserves_rare_classes_ratios_and_edge_cases() {
        let mut labels = vec![vec![0]; 80];
        labels.extend(vec![vec![0, 1]; 8]);
        labels.extend(vec![vec![0, 2]; 2]);
        labels.extend(vec![vec![]; 10]);
        let cfg = SplitConfig::train_val(0.8, 0.2, 42);
        let split = stratified_indices(&labels, &cfg).unwrap();
        assert_eq!(split.counts(), [80, 20, 0]);
        assert_eq!(split, stratified_indices(&labels, &cfg).unwrap());
        assert_ne!(split, stratified_indices(&labels, &SplitConfig::train_val(0.8, 0.2, 99)).unwrap());
        let cnt = |idxs: &[usize], c: u32| idxs.iter().filter(|&&i| labels[i].contains(&c)).count();
        assert_eq!((cnt(&split.train, 2), cnt(&split.val, 2)), (1, 1));
        assert!((5..=7).contains(&cnt(&split.train, 1)) && (1..=3).contains(&cnt(&split.val, 1)));
        let bg = |idxs: &[usize]| idxs.iter().filter(|&&i| labels[i].is_empty()).count();
        assert_eq!((bg(&split.train), bg(&split.val)), (8, 2));

        let labels3: Vec<Vec<u32>> = (0..30).map(|i| vec![(i % 3) as u32]).collect();
        let split3 = stratified_indices(&labels3, &SplitConfig::train_val_test(0.7, 0.2, 0.1, 7)).unwrap();
        assert_eq!(split3.counts(), [21, 6, 3]);
        for c in 0..3u32 {
            assert_eq!(split3.test.iter().filter(|&&i| labels3[i] == [c]).count(), 1);
            assert_eq!(split3.val.iter().filter(|&&i| labels3[i] == [c]).count(), 2);
            assert_eq!(split3.train.iter().filter(|&&i| labels3[i] == [c]).count(), 7);
        }
        assert_eq!(
            stratified_indices(&[vec![0]], &SplitConfig::train_val(0.8, 0.2, 1)).unwrap().counts(),
            [1, 0, 0]
        );
        assert_eq!(
            stratified_indices(&[vec![0], vec![0]], &SplitConfig::train_val(0.8, 0.2, 1)).unwrap().counts(),
            [1, 1, 0]
        );

        for (cfg, n) in [
            (SplitConfig::train_val(0.999_999_1, 0.0, 0), 2_500_000usize),
            (SplitConfig::train_val(0.8, 0.199_999_1, 0), 2_222_223usize),
            (SplitConfig::train_val(0.500_000_4, 0.500_000_4, 0), 2_500_000usize),
        ] {
            cfg.validate().unwrap();
            let raw = cfg.ratios();
            let sum: f64 = raw.iter().sum();
            let norm = [raw[0] / sum, raw[1] / sum, raw[2] / sum];
            let active: Vec<usize> = (0..3).filter(|&s| norm[s] > 0.0).collect();
            assert_eq!(target_capacities(n, &norm, &active).iter().sum::<usize>(), n);
        }

        let mut co = vec![vec![0, 1], vec![0, 2]];
        co.extend((0..8).map(|_| vec![]));
        let s = stratified_indices(&co, &SplitConfig::train_val(0.8, 0.2, 11)).unwrap();
        assert_eq!(s.counts(), [8, 2, 0]);
        assert_eq!(
            (
                s.train.iter().filter(|&&i| co[i].contains(&0)).count(),
                s.val.iter().filter(|&&i| co[i].contains(&0)).count()
            ),
            (1, 1)
        );
    }
}
