//! Dataset curation: class remapping, subset filtering, multi-dataset merging, and exact / perceptual (`dHash`)
//! near-duplicate deduplication into clean YOLO datasets.

mod dedup;
mod merge;

pub use dedup::{
    CrossSplitPolicy, DedupGroup, DedupItem, DedupKeepPolicy, DedupMatchKind, DedupOptions, DedupReport,
    deduplicate_dataset, deduplicate_path, write_deduplicated,
};
pub use merge::{
    CollisionPolicy, MergeConfig, MergeReport, MergeSplitPolicy, merge_datasets, merge_paths, write_merged,
};

use crate::bbox::BBox;
use crate::convert::{Converted, convert};
use crate::dataset::labels::BoxDedup;
use crate::dataset::soft_scores::validate_entry_weights;
use crate::dataset::{ImageEntry, LoadReport, LoadedDataset};
use crate::error::{DataError, Result};
use crate::image::probe_size;
use crate::{Format, Split};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::Path;

pub(super) fn default_true() -> bool {
    true
}

/// How class names are matched and normalised during class remapping, subset filtering, or dataset merging.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClassNormalize {
    /// Exact string equality (case- and whitespace-sensitive). Default.
    #[default]
    Exact,
    /// Trim outer whitespace, collapse internal whitespace runs to a single space, and compare lowercase.
    CaseAndWhitespace,
}

impl ClassNormalize {
    /// Canonical comparison key for a class name under this normalisation mode.
    pub fn key(self, name: &str) -> String {
        match self {
            ClassNormalize::Exact => name.to_string(),
            ClassNormalize::CaseAndWhitespace => collapse_ws(name).to_lowercase(),
        }
    }

    /// Cleaned display form of a class name (trimmed + single-space collapsed when `CaseAndWhitespace`).
    pub fn display(self, name: &str) -> String {
        match self {
            ClassNormalize::Exact => name.to_string(),
            ClassNormalize::CaseAndWhitespace => collapse_ws(name),
        }
    }
}

fn collapse_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Configuration for [`remap_classes`] / [`LoadedDataset::remap_classes`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct RemapConfig {
    /// Explicit mapping from source class name to target class name (`Some(new_name)`) or drop (`None`).
    pub map: HashMap<String, Option<String>>,
    /// How source and target class names are matched and unified.
    pub normalize: ClassNormalize,
    /// When `true`, classes absent from `map` are dropped instead of kept as-is.
    pub drop_unmapped: bool,
    /// When `true`, remove images that end up with zero boxes after class dropping.
    pub drop_empty_images: bool,
}

/// Configuration for [`filter_dataset`] / [`LoadedDataset::filter`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FilterConfig {
    /// Keep only boxes whose class name is in this whitelist (`None` keeps all classes).
    pub include_classes: Option<Vec<String>>,
    /// Drop boxes whose class name is in this blacklist (applied after `include_classes`).
    pub exclude_classes: Vec<String>,
    /// How class names in `include_classes` / `exclude_classes` are matched against `dataset.classes`.
    pub normalize: ClassNormalize,
    /// When `true` (default), compact `classes` to retained classes and remap box class IDs to `0..n`.
    pub compact_classes: bool,
    /// Keep only these splits (`None` keeps all splits: `train`, `val`, `test`).
    pub splits: Option<Vec<Split>>,
    /// Minimum normalised box area `w * h` in `[0.0, 1.0]` (inclusive).
    pub min_box_area: Option<f32>,
    /// Maximum normalised box area `w * h` in `[0.0, 1.0]` (inclusive).
    pub max_box_area: Option<f32>,
    /// Minimum box width in pixels (inclusive).
    pub min_box_width_px: Option<f32>,
    /// Minimum box height in pixels (inclusive).
    pub min_box_height_px: Option<f32>,
    /// Maximum box width in pixels (inclusive).
    pub max_box_width_px: Option<f32>,
    /// Maximum box height in pixels (inclusive).
    pub max_box_height_px: Option<f32>,
    /// Minimum image width in pixels (inclusive).
    pub min_image_width: Option<u32>,
    /// Minimum image height in pixels (inclusive).
    pub min_image_height: Option<u32>,
    /// Maximum image width in pixels (inclusive).
    pub max_image_width: Option<u32>,
    /// Maximum image height in pixels (inclusive).
    pub max_image_height: Option<u32>,
    /// Always probe on-disk image headers for candidates needing pixel dimensions (default `false`).
    pub probe_image_sizes: bool,
    /// When `true`, remove images that have zero surviving boxes after filtering.
    pub drop_empty_images: bool,
}

impl Default for FilterConfig {
    fn default() -> Self {
        Self {
            include_classes: None,
            exclude_classes: Vec::new(),
            normalize: ClassNormalize::Exact,
            compact_classes: true,
            splits: None,
            min_box_area: None,
            max_box_area: None,
            min_box_width_px: None,
            min_box_height_px: None,
            max_box_width_px: None,
            max_box_height_px: None,
            min_image_width: None,
            min_image_height: None,
            max_image_width: None,
            max_image_height: None,
            probe_image_sizes: false,
            drop_empty_images: false,
        }
    }
}

impl FilterConfig {
    /// Validates numeric filter bounds.
    pub fn validate(&self) -> Result<()> {
        validate_opt_range("box area", self.min_box_area, self.max_box_area, 0.0, 1.0)?;
        validate_opt_range("box width (px)", self.min_box_width_px, self.max_box_width_px, 0.0, f32::MAX)?;
        validate_opt_range("box height (px)", self.min_box_height_px, self.max_box_height_px, 0.0, f32::MAX)?;
        for (field, min, max) in [
            ("image_width", self.min_image_width, self.max_image_width),
            ("image_height", self.min_image_height, self.max_image_height),
        ] {
            if let (Some(lo), Some(hi)) = (min, max)
                && lo > hi
            {
                return Err(DataError::Config(format!("min_{field} ({lo}) exceeds max_{field} ({hi})")));
            }
        }
        Ok(())
    }

    fn has_image_dim_bounds(&self) -> bool {
        [self.min_image_width, self.min_image_height, self.max_image_width, self.max_image_height]
            .iter()
            .any(Option::is_some)
    }

    fn has_box_px_bounds(&self) -> bool {
        [self.min_box_width_px, self.min_box_height_px, self.max_box_width_px, self.max_box_height_px]
            .iter()
            .any(Option::is_some)
    }
}

fn validate_opt_range(label: &str, min: Option<f32>, max: Option<f32>, lo: f32, hi: f32) -> Result<()> {
    for (bound, val) in [("min", min), ("max", max)] {
        if let Some(v) = val
            && (!v.is_finite() || v < lo || v > hi)
        {
            return Err(DataError::Config(format!(
                "{bound} {label} must be finite and in [{lo}, {hi}], got {v}"
            )));
        }
    }
    if let (Some(a), Some(b)) = (min, max)
        && a > b
    {
        return Err(DataError::Config(format!("min {label} ({a}) exceeds max {label} ({b})")));
    }
    Ok(())
}

/// Builds a deterministic lookup table from normalised source class key -> `Option<display_target>`.
pub(super) fn build_normalized_map(
    map: &HashMap<String, Option<String>>,
    normalize: ClassNormalize,
) -> Result<HashMap<String, Option<String>>> {
    let mut pairs: Vec<(&String, &Option<String>)> = map.iter().collect();
    pairs.sort_by_key(|(a, _)| *a);

    let mut out: HashMap<String, Option<String>> = HashMap::with_capacity(pairs.len());
    for (src, dst) in pairs {
        let src_key = normalize.key(src);
        let resolved = match dst {
            Some(name) => {
                let disp = normalize.display(name);
                if disp.trim().is_empty() {
                    return Err(DataError::Config(format!(
                        "remapped target class name for {src:?} cannot be empty or whitespace-only"
                    )));
                }
                Some(disp)
            }
            None => None,
        };
        if let Some(prev) = out.get(&src_key) {
            let same = match (prev, &resolved) {
                (None, None) => true,
                (Some(a), Some(b)) => normalize.key(a) == normalize.key(b),
                _ => false,
            };
            if !same {
                return Err(DataError::Config(format!(
                    "conflicting class remap entries normalise to the same key {src_key:?}: {prev:?} vs {resolved:?}"
                )));
            }
        } else {
            out.insert(src_key, resolved);
        }
    }
    Ok(out)
}

pub(super) type UnifiedClasses = (Vec<String>, Vec<Vec<Option<u32>>>);

/// Resolves input datasets' classes into one unified class list plus per-dataset `old_id -> Option<new_id>` LUTs.
pub(super) fn unify_classes(
    datasets: &[&LoadedDataset],
    normalize: ClassNormalize,
    class_map: &HashMap<String, Option<String>>,
    drop_unmapped: bool,
) -> Result<UnifiedClasses> {
    let norm_map = build_normalized_map(class_map, normalize)?;
    let mut unified = Vec::new();
    let mut key_to_id: HashMap<String, u32> = HashMap::new();
    let mut luts = Vec::with_capacity(datasets.len());

    for (ds_idx, ds) in datasets.iter().enumerate() {
        let mut lut = Vec::with_capacity(ds.classes.len());
        for (cls_idx, raw_name) in ds.classes.iter().enumerate() {
            let src_key = normalize.key(raw_name);
            let target_opt = match norm_map.get(&src_key) {
                Some(mapped) => mapped.clone(),
                None if drop_unmapped => None,
                None => {
                    let disp = normalize.display(raw_name);
                    if disp.trim().is_empty() {
                        return Err(DataError::Config(format!(
                            "dataset #{ds_idx} class #{cls_idx} ({raw_name:?}) is empty or whitespace-only; \
                             remap or drop it explicitly via class_map"
                        )));
                    }
                    Some(disp)
                }
            };
            let new_id = target_opt.map(|disp| {
                *key_to_id.entry(normalize.key(&disp)).or_insert_with(|| {
                    let next = unified.len() as u32;
                    unified.push(disp);
                    next
                })
            });
            lut.push(new_id);
        }
        luts.push(lut);
    }
    Ok((unified, luts))
}

fn lookup_class(lut: &[Option<u32>], class: u32, image: &Path, prefix: Option<&str>) -> Result<Option<u32>> {
    lut.get(class as usize).copied().ok_or_else(|| {
        let p = crate::paths::shown(image);
        match prefix {
            Some(lbl) => DataError::Config(format!(
                "{lbl}: box class id {class} is out of range for {} classes ({p})",
                lut.len()
            )),
            None => DataError::Config(format!(
                "box class id {class} is out of range for {} classes ({p})",
                lut.len()
            )),
        }
    })
}

/// Remaps an entry's boxes (and optional aligned weights) using `lut` and deduplicates exact duplicate boxes.
pub(super) fn remap_entry_boxes(
    entry: &ImageEntry,
    lut: &[Option<u32>],
    dataset_label: &str,
) -> Result<(Vec<BBox>, Option<Vec<f32>>)> {
    validate_entry_weights(entry)?;
    let mut out = Vec::with_capacity(entry.boxes.len());
    let mut out_w = entry.weights.as_ref().map(|w| Vec::with_capacity(w.len()));
    let mut dedup = BoxDedup::new(entry.boxes.len());
    for (idx, b) in entry.boxes.iter().enumerate() {
        let Some(new_class) = lookup_class(lut, b.class, &entry.image, Some(dataset_label))? else {
            continue;
        };
        let nb = BBox { class: new_class, ..*b };
        if !dedup.is_dup(&out, &nb) {
            out.push(nb);
            if let (Some(dst), Some(src)) = (out_w.as_mut(), entry.weights.as_deref()) {
                dst.push(src[idx]);
            }
        }
    }
    Ok((out, out_w.filter(|w| !w.is_empty())))
}

/// Remaps, unifies, or drops classes on an opened [`LoadedDataset`], compacting surviving class IDs to `0..n`.
pub fn remap_classes(dataset: &LoadedDataset, config: &RemapConfig) -> Result<LoadedDataset> {
    let (classes, luts) = unify_classes(&[dataset], config.normalize, &config.map, config.drop_unmapped)?;
    let lut = &luts[0];
    let label = crate::paths::shown(&dataset.root);

    let mut splits: [Vec<ImageEntry>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for split in Split::ALL {
        let entries = dataset.split(split).entries();
        let mut kept = Vec::with_capacity(entries.len());
        for e in entries {
            let (boxes, weights) = remap_entry_boxes(e, lut, &label)?;
            if !(config.drop_empty_images && boxes.is_empty()) {
                kept.push(ImageEntry {
                    image: e.image.clone(),
                    label: e.label.clone(),
                    size: e.size,
                    boxes,
                    weights,
                });
            }
        }
        splits[split as usize] = kept;
    }

    Ok(LoadedDataset::from_split_vecs(
        dataset.format,
        dataset.root.clone(),
        classes,
        splits,
        LoadReport::default(),
        dataset.sources.clone(),
    ))
}

/// Filters an opened [`LoadedDataset`] into a clean subset by class whitelist/blacklist, split selection,
/// normalised box area, pixel box/image dimensions, and optional empty-image dropping.
pub fn filter_dataset(dataset: &LoadedDataset, config: &FilterConfig) -> Result<LoadedDataset> {
    config.validate()?;

    let include_keys: Option<HashSet<String>> =
        config.include_classes.as_ref().map(|list| list.iter().map(|n| config.normalize.key(n)).collect());
    let exclude_keys: HashSet<String> =
        config.exclude_classes.iter().map(|n| config.normalize.key(n)).collect();

    let mut out_classes = Vec::new();
    let mut class_lut = Vec::with_capacity(dataset.classes.len());
    for (old_id, name) in dataset.classes.iter().enumerate() {
        let key = config.normalize.key(name);
        let keep = include_keys.as_ref().is_none_or(|set| set.contains(&key)) && !exclude_keys.contains(&key);
        class_lut.push(keep.then(|| {
            if config.compact_classes {
                let id = out_classes.len() as u32;
                out_classes.push(name.clone());
                id
            } else {
                old_id as u32
            }
        }));
    }
    if !config.compact_classes {
        out_classes = dataset.classes.clone();
    }

    let has_area_bounds = config.min_box_area.is_some() || config.max_box_area.is_some();
    let (has_img_bounds, has_px_bounds) = (config.has_image_dim_bounds(), config.has_box_px_bounds());
    let out_of_bounds = |val: f32, min: Option<f32>, max: Option<f32>| {
        (min.is_some() || max.is_some())
            && (!val.is_finite() || val < 0.0 || min.is_some_and(|m| val < m) || max.is_some_and(|m| val > m))
    };

    let (mut splits, mut kept): ([Vec<ImageEntry>; 3], _) =
        ([Vec::new(), Vec::new(), Vec::new()], Vec::new());
    for split in Split::ALL {
        if config.splits.as_ref().is_some_and(|allowed| !allowed.contains(&split)) {
            continue;
        }
        let entries = dataset.split(split).entries();
        let mut prefiltered: Vec<(usize, Vec<BBox>, Option<Vec<f32>>)> = Vec::with_capacity(entries.len());
        for (idx, e) in entries.iter().enumerate() {
            validate_entry_weights(e)?;
            let mut boxes = Vec::with_capacity(e.boxes.len());
            let mut weights = e.weights.as_ref().map(|w| Vec::with_capacity(w.len()));
            for (bi, b) in e.boxes.iter().enumerate() {
                let Some(new_class) = lookup_class(&class_lut, b.class, &e.image, None)? else { continue };
                if has_area_bounds
                    && (!b.w.is_finite()
                        || !b.h.is_finite()
                        || b.w < 0.0
                        || b.h < 0.0
                        || out_of_bounds(b.area(), config.min_box_area, config.max_box_area))
                {
                    continue;
                }
                boxes.push(BBox { class: new_class, ..*b });
                if let (Some(dst), Some(src)) = (weights.as_mut(), e.weights.as_deref()) {
                    dst.push(src[bi]);
                }
            }
            if !(config.drop_empty_images && boxes.is_empty()) {
                prefiltered.push((idx, boxes, weights));
            }
        }

        let resolved_sizes: Vec<Option<(u32, u32)>> = if has_img_bounds || has_px_bounds {
            prefiltered
                .par_iter()
                .map(|(idx, boxes, _)| {
                    let e = &entries[*idx];
                    if !(has_img_bounds || (has_px_bounds && !boxes.is_empty())) {
                        return Ok(e.size);
                    }
                    if config.probe_image_sizes {
                        let actual = probe_size(&e.image)?;
                        if matches!(dataset.format, Format::Coco | Format::Voc)
                            && let Some(d) = e.size
                            && d != actual
                        {
                            return Err(DataError::Config(format!(
                                "{}: metadata size {}x{} disagrees with image header {}x{}; reopen with \
                                 verify_images: true before filtering by pixel dimensions",
                                crate::paths::shown(&e.image),
                                d.0,
                                d.1,
                                actual.0,
                                actual.1,
                            )));
                        }
                        return Ok(Some(actual));
                    }
                    e.size.map_or_else(|| probe_size(&e.image).map(Some), |sz| Ok(Some(sz)))
                })
                .collect::<Result<_>>()?
        } else {
            prefiltered.iter().map(|(idx, _, _)| entries[*idx].size).collect()
        };

        kept.clear();
        for ((idx, mut boxes, mut weights), sz) in prefiltered.into_iter().zip(resolved_sizes) {
            let e = &entries[idx];
            if has_img_bounds
                && let Some((iw, ih)) = sz
                && (config.min_image_width.is_some_and(|m| iw < m)
                    || config.max_image_width.is_some_and(|m| iw > m)
                    || config.min_image_height.is_some_and(|m| ih < m)
                    || config.max_image_height.is_some_and(|m| ih > m))
            {
                continue;
            }
            if has_px_bounds && let Some((iw, ih)) = sz {
                let (fw, fh) = (iw as f32, ih as f32);
                let mut write = 0usize;
                for read in 0..boxes.len() {
                    let b = boxes[read];
                    if b.w.is_finite()
                        && b.h.is_finite()
                        && b.w >= 0.0
                        && b.h >= 0.0
                        && !out_of_bounds(b.w * fw, config.min_box_width_px, config.max_box_width_px)
                        && !out_of_bounds(b.h * fh, config.min_box_height_px, config.max_box_height_px)
                    {
                        boxes[write] = b;
                        if let Some(ws) = weights.as_mut() {
                            ws[write] = ws[read];
                        }
                        write += 1;
                    }
                }
                boxes.truncate(write);
                if let Some(ws) = weights.as_mut() {
                    ws.truncate(write);
                }
            }
            if !(config.drop_empty_images && boxes.is_empty()) {
                kept.push(ImageEntry {
                    image: e.image.clone(),
                    label: e.label.clone(),
                    size: sz,
                    boxes,
                    weights: weights.filter(|w| !w.is_empty()),
                });
            }
        }
        splits[split as usize] = std::mem::take(&mut kept);
    }

    Ok(LoadedDataset::from_split_vecs(
        dataset.format,
        dataset.root.clone(),
        out_classes,
        splits,
        LoadReport::default(),
        dataset.sources.clone(),
    ))
}

/// Filters `dataset` via [`filter_dataset`] and materialises the subset on disk in format `to` via [`convert`].
pub fn write_filtered(
    dataset: &LoadedDataset,
    out: &Path,
    to: Format,
    config: &FilterConfig,
) -> Result<Converted> {
    convert(&filter_dataset(dataset, config)?, out, to)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_conflict_and_filter_bounds() {
        assert_eq!(ClassNormalize::Exact.key(" Person "), " Person ");
        assert_eq!(ClassNormalize::CaseAndWhitespace.key("  Traffic   Light \t"), "traffic light");
        assert_eq!(ClassNormalize::CaseAndWhitespace.display("  Traffic   Light "), "Traffic Light");
        let bad =
            HashMap::from([("Car".into(), Some("vehicle".into())), ("car".into(), Some("auto".into()))]);
        assert!(build_normalized_map(&bad, ClassNormalize::CaseAndWhitespace).is_err());
        let ok =
            HashMap::from([("Car".into(), Some("Vehicle".into())), ("car".into(), Some("vehicle".into()))]);
        assert_eq!(
            build_normalized_map(&ok, ClassNormalize::CaseAndWhitespace).unwrap().get("car"),
            Some(&Some("Vehicle".into()))
        );

        assert!(FilterConfig::default().validate().is_ok());
        for bad in [
            FilterConfig { min_box_area: Some(-0.1), ..Default::default() },
            FilterConfig { max_box_area: Some(1.5), ..Default::default() },
            FilterConfig { min_box_area: Some(0.5), max_box_area: Some(0.2), ..Default::default() },
            FilterConfig { min_box_width_px: Some(f32::NAN), ..Default::default() },
            FilterConfig { min_image_width: Some(640), max_image_width: Some(320), ..Default::default() },
        ] {
            assert!(bad.validate().is_err());
        }
    }
}
