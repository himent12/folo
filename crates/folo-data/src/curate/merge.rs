//! Multi-dataset merging (`merge_datasets`, `write_merged`, `merge_paths`) with class unification,
//! split policies, and deterministic collision-safe YOLO materialisation.

use super::{ClassNormalize, build_normalized_map, remap_entry_boxes, unify_classes};
use crate::convert::{format_yolo_labels, format_yolo_yaml, image_extension, mkdir};
use crate::dataset::soft_scores::{SOFT_SCORES_FILE, format_sidecar_row, validate_entry_weights};
use crate::dataset::{ImageEntry, LoadReport, LoadedDataset, open};
use crate::error::{DataError, Result};
use crate::split::{SplitConfig, stratified_indices};
use crate::{Format, Split};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::fs::OpenOptions;
use std::io::Write as _;
use std::path::{Path, PathBuf};

/// How splits from input datasets are combined during [`merge_datasets`] / [`write_merged`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MergeSplitPolicy {
    /// Keep each image in its original split (`train` -> `train`, `val` -> `val`, `test` -> `test`). Default.
    #[default]
    Preserve,
    /// Pool all images from every input split into `train` (leaving `val` and `test` empty).
    PoolToTrain,
    /// Pool all images from every input dataset and re-split them via deterministic multi-label stratification.
    Stratified(SplitConfig),
}

/// How output image filenames are disambiguated when writing a merged dataset to disk.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CollisionPolicy {
    /// Keep original filenames when stems are unique within a split; prefix colliding entries with their source tag.
    #[default]
    PrefixOnCollision,
    /// Prefix every image filename with its source tag (`<prefix>_<stem>.<ext>`).
    AlwaysPrefix,
}

/// Configuration for [`merge_datasets`], [`write_merged`], and [`merge_paths`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MergeConfig {
    /// How class names across datasets are matched and unified (`Exact` or `CaseAndWhitespace`).
    #[serde(default)]
    pub normalize: ClassNormalize,
    /// Optional explicit class remap/drop table (`source_name -> Some(target_name)` or `None` to drop).
    #[serde(default)]
    pub class_map: HashMap<String, Option<String>>,
    /// When `true`, classes absent from `class_map` are dropped instead of kept.
    #[serde(default)]
    pub drop_unmapped: bool,
    /// When `true`, drop images that end up with zero boxes after class dropping.
    #[serde(default)]
    pub drop_empty_images: bool,
    /// How splits from input datasets are combined.
    #[serde(default)]
    pub splits: MergeSplitPolicy,
    /// How filename collisions are resolved when materialising on disk.
    #[serde(default)]
    pub collisions: CollisionPolicy,
    /// Optional per-dataset filename prefixes used when disambiguating collisions (defaults to `ds0`, `ds1`, ...).
    #[serde(default)]
    pub source_prefixes: Vec<String>,
}

/// Summary of a merged YOLO dataset written to disk by [`write_merged`] / [`merge_paths`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MergeReport {
    /// Output root directory.
    pub root: PathBuf,
    /// Unified class names written to `data.yaml`.
    pub classes: Vec<String>,
    /// Images written per split `[train, val, test]`.
    pub splits: [usize; 3],
    /// Total boxes written across all splits.
    pub boxes: usize,
    /// Number of output image filenames that were prefixed or suffixed.
    pub renamed_collisions: usize,
}

struct MergedInternal {
    classes: Vec<String>,
    splits: [Vec<(usize, ImageEntry)>; 3],
    sources: Vec<PathBuf>,
    root: PathBuf,
    prefixes: Vec<String>,
}

fn validate_merge_config(config: &MergeConfig, dataset_count: usize) -> Result<Vec<String>> {
    if dataset_count == 0 {
        return Err(DataError::Config("merge requires at least one dataset".into()));
    }
    if !config.source_prefixes.is_empty() && config.source_prefixes.len() != dataset_count {
        return Err(DataError::Config(format!(
            "source_prefixes length ({}) must match number of input datasets ({dataset_count})",
            config.source_prefixes.len(),
        )));
    }
    if let MergeSplitPolicy::Stratified(split_cfg) = config.splits {
        split_cfg.validate()?;
    }
    let _ = build_normalized_map(&config.class_map, config.normalize)?;
    resolve_prefixes(dataset_count, &config.source_prefixes)
}

fn merge_internal(datasets: &[&LoadedDataset], config: &MergeConfig) -> Result<MergedInternal> {
    let prefixes = validate_merge_config(config, datasets.len())?;
    let (classes, luts) = unify_classes(datasets, config.normalize, &config.class_map, config.drop_unmapped)?;

    let mut sources = Vec::new();
    let mut seen_sources = HashSet::new();
    for ds in datasets {
        for s in &ds.sources {
            if seen_sources.insert(s.clone()) {
                sources.push(s.clone());
            }
        }
    }

    let mut splits: [Vec<(usize, ImageEntry)>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut pooled: Vec<(usize, ImageEntry)> = Vec::new();
    for (ds_idx, (ds, lut)) in datasets.iter().zip(&luts).enumerate() {
        let label = format!("dataset #{ds_idx} ({})", crate::paths::shown(&ds.root));
        for split in Split::ALL {
            for e in ds.split(split).entries() {
                let (boxes, weights) = remap_entry_boxes(e, lut, &label)?;
                if config.drop_empty_images && boxes.is_empty() {
                    continue;
                }
                let item = (
                    ds_idx,
                    ImageEntry {
                        image: e.image.clone(),
                        label: e.label.clone(),
                        size: e.size,
                        boxes,
                        weights,
                    },
                );
                match config.splits {
                    MergeSplitPolicy::Preserve => splits[split as usize].push(item),
                    MergeSplitPolicy::PoolToTrain => splits[Split::Train as usize].push(item),
                    MergeSplitPolicy::Stratified(_) => pooled.push(item),
                }
            }
        }
    }
    if let MergeSplitPolicy::Stratified(split_cfg) = config.splits {
        let labels: Vec<Vec<u32>> =
            pooled.iter().map(|(_, e)| e.boxes.iter().map(|b| b.class).collect()).collect();
        let idxs = stratified_indices(&labels, &split_cfg)?;
        for (split, list) in [(Split::Train, &idxs.train), (Split::Val, &idxs.val), (Split::Test, &idxs.test)]
        {
            splits[split as usize] = list.iter().map(|&i| pooled[i].clone()).collect();
        }
    }

    Ok(MergedInternal { classes, splits, sources, root: datasets[0].root.clone(), prefixes })
}

/// Validates that every box can be serialised to YOLO text and read back cleanly without losing annotations.
pub(super) fn validate_yolo_boxes(entry: &ImageEntry, num_classes: usize) -> Result<()> {
    let shown = || crate::paths::shown(&entry.image);
    for b in &entry.boxes {
        if (b.class as usize) >= num_classes {
            return Err(DataError::Config(format!(
                "box class id {} is out of range for {num_classes} classes ({})",
                b.class,
                shown()
            )));
        }
        if !b.cx.is_finite() || !b.cy.is_finite() || !b.w.is_finite() || !b.h.is_finite() {
            return Err(DataError::Config(format!("non-finite box coordinates in {}", shown())));
        }
        if b.w <= 0.0 || b.h <= 0.0 {
            return Err(DataError::Config(format!("non-positive box size ({}x{}) in {}", b.w, b.h, shown())));
        }
        let [x1, y1, x2, y2] = b.xyxy();
        if x1 < -0.01 || y1 < -0.01 || x2 > 1.01 || y2 > 1.01 {
            return Err(DataError::Config(format!(
                "out-of-range normalised box [{x1}, {y1}, {x2}, {y2}] in {}",
                shown()
            )));
        }
        let clamped = b.clipped();
        if clamped.w <= 0.0 || clamped.h <= 0.0 {
            return Err(DataError::Config(format!(
                "degenerate box ({}x{} at {}, {}) collapses to zero size inside [0, 1] in {}",
                b.w,
                b.h,
                b.cx,
                b.cy,
                shown()
            )));
        }
    }
    validate_entry_weights(entry)
}

fn open_exclusive(path: &Path) -> std::io::Result<std::fs::File> {
    OpenOptions::new().write(true).create_new(true).open(path)
}

fn copy_exclusive(from: &Path, to: &Path) -> Result<()> {
    crate::guard::check(from).map_err(|e| DataError::io(from, e))?;
    let mut src = std::fs::File::open(from).map_err(|e| DataError::io(from, e))?;
    let mut dst = open_exclusive(to).map_err(|e| DataError::io(to, e))?;
    std::io::copy(&mut src, &mut dst).map_err(|e| DataError::io(to, e))?;
    Ok(())
}

fn write_exclusive(to: &Path, content: &[u8]) -> Result<()> {
    open_exclusive(to).and_then(|mut dst| dst.write_all(content)).map_err(|e| DataError::io(to, e))
}

fn write_entry_resolving_os_aliases(
    entry: &ImageEntry,
    initial_stem: &str,
    ext: &str,
    img_dir: &Path,
    lbl_dir: &Path,
) -> Result<(String, bool)> {
    crate::guard::check(&entry.image).map_err(|e| DataError::io(&entry.image, e))?;
    let label_text = format_yolo_labels(&entry.boxes);
    let (mut candidate, mut n) = (initial_stem.to_string(), 0usize);
    loop {
        let lbl_path = lbl_dir.join(format!("{candidate}.txt"));
        match open_exclusive(&lbl_path) {
            Ok(mut lbl_file) => {
                let img_path = img_dir.join(format!("{candidate}{ext}"));
                let img_err = match open_exclusive(&img_path) {
                    Ok(mut img_file) => {
                        let mut src =
                            std::fs::File::open(&entry.image).map_err(|e| DataError::io(&entry.image, e))?;
                        std::io::copy(&mut src, &mut img_file).map_err(|e| DataError::io(&img_path, e))?;
                        lbl_file.write_all(label_text.as_bytes()).map_err(|e| DataError::io(&lbl_path, e))?;
                        return Ok((candidate, n > 0));
                    }
                    Err(e) => e,
                };
                {
                    let _close = lbl_file;
                }
                let _ = std::fs::remove_file(&lbl_path);
                if img_err.kind() == std::io::ErrorKind::AlreadyExists {
                    n += 1;
                    candidate = format!("{initial_stem}_{n}");
                } else {
                    return Err(DataError::io(&img_path, img_err));
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                n += 1;
                candidate = format!("{initial_stem}_{n}");
            }
            Err(e) => return Err(DataError::io(&lbl_path, e)),
        }
    }
}

pub(super) fn check_yolo_split_counts(
    counts: [usize; 3],
    empty_msg: &str,
    test_only_msg: &str,
) -> Result<()> {
    let [train, val, test] = counts;
    if train + val + test == 0 {
        return Err(DataError::Config(empty_msg.into()));
    }
    if train + val == 0 {
        return Err(DataError::Config(test_only_msg.into()));
    }
    Ok(())
}

/// Borrowed view of one entry to write into a YOLO split, carrying its source dataset index for collision prefixing.
pub(super) trait YoloSplitItem: Sync {
    fn source_index(&self) -> usize;
    fn entry(&self) -> &ImageEntry;
}

impl YoloSplitItem for ImageEntry {
    fn source_index(&self) -> usize {
        0
    }
    fn entry(&self) -> &ImageEntry {
        self
    }
}

impl YoloSplitItem for (usize, ImageEntry) {
    fn source_index(&self) -> usize {
        self.0
    }
    fn entry(&self) -> &ImageEntry {
        &self.1
    }
}

/// Validates boxes, claims `out`, and writes a clean collision-safe YOLO dataset (`images/`, `labels/`, `data.yaml`).
/// Returns `(split_counts, total_boxes, renamed_collisions)`.
pub(super) fn write_yolo_splits<T: YoloSplitItem>(
    out: &Path,
    splits: [&[T]; 3],
    classes: &[String],
    prefixes: &[String],
    collisions: CollisionPolicy,
    yaml_header: &str,
) -> Result<([usize; 3], usize, usize)> {
    for split in Split::ALL {
        for item in splits[split as usize] {
            validate_yolo_boxes(item.entry(), classes.len())?;
        }
    }

    let claim = crate::unfinished::claim(out)?;
    let (mut split_counts, mut boxes, mut renamed_collisions) = ([0usize; 3], 0usize, 0usize);
    let mut yaml_splits = String::new();
    let mut sidecar_rows: Vec<String> = Vec::new();

    for split in Split::ALL {
        let items = splits[split as usize];
        if items.is_empty() {
            continue;
        }
        let img_dir = out.join("images").join(split.as_str());
        let lbl_dir = out.join("labels").join(split.as_str());
        mkdir(&img_dir)?;
        mkdir(&lbl_dir)?;

        let (resolved, split_renames) = resolve_merge_filenames(items, prefixes, collisions);
        renamed_collisions += split_renames;

        if resolved.iter().any(|(stem, _, _)| !stem.is_ascii()) {
            for (item, (stem, ext, already_renamed)) in items.iter().zip(&resolved) {
                let (final_stem, os_renamed) =
                    write_entry_resolving_os_aliases(item.entry(), stem, ext, &img_dir, &lbl_dir)?;
                if os_renamed && !already_renamed {
                    renamed_collisions += 1;
                }
                if let Some(ws) = item.entry().weights.as_deref().filter(|w| !w.is_empty()) {
                    sidecar_rows.push(format_sidecar_row(&format!("images/{split}/{final_stem}{ext}"), ws)?);
                }
            }
        } else {
            items.par_iter().zip(&resolved).try_for_each(|(item, (stem, ext, _))| {
                copy_exclusive(&item.entry().image, &img_dir.join(format!("{stem}{ext}")))
            })?;
            items.par_iter().zip(&resolved).try_for_each(|(item, (stem, _, _))| {
                write_exclusive(
                    &lbl_dir.join(format!("{stem}.txt")),
                    format_yolo_labels(&item.entry().boxes).as_bytes(),
                )
            })?;
            for (item, (stem, ext, _)) in items.iter().zip(&resolved) {
                if let Some(ws) = item.entry().weights.as_deref().filter(|w| !w.is_empty()) {
                    sidecar_rows.push(format_sidecar_row(&format!("images/{split}/{stem}{ext}"), ws)?);
                }
            }
        }

        let _ = writeln!(yaml_splits, "{split}: images/{split}");
        split_counts[split as usize] = items.len();
        boxes += items.iter().map(|item| item.entry().boxes.len()).sum::<usize>();
    }

    let yaml = format_yolo_yaml(yaml_header, &yaml_splits, classes);
    mkdir(out)?;
    write_exclusive(&out.join("data.yaml"), yaml.as_bytes())?;
    if !sidecar_rows.is_empty() {
        let mut text = String::new();
        for row in &sidecar_rows {
            text.push_str(row);
            text.push('\n');
        }
        write_exclusive(&out.join(SOFT_SCORES_FILE), text.as_bytes())?;
    }
    claim.finish()?;
    Ok((split_counts, boxes, renamed_collisions))
}

/// Combines one or more opened [`LoadedDataset`]s in memory with unified classes and split handling.
pub fn merge_datasets(datasets: &[&LoadedDataset], config: &MergeConfig) -> Result<LoadedDataset> {
    let merged = merge_internal(datasets, config)?;
    let splits = merged.splits.map(|items| items.into_iter().map(|(_, e)| e).collect());
    Ok(LoadedDataset::from_split_vecs(
        Format::Yolo,
        merged.root,
        merged.classes,
        splits,
        LoadReport::default(),
        merged.sources,
    ))
}

/// Combines one or more `datasets` according to `config` and writes a clean YOLO dataset to `out`.
pub fn write_merged(datasets: &[&LoadedDataset], out: &Path, config: &MergeConfig) -> Result<MergeReport> {
    let merged = merge_internal(datasets, config)?;
    check_yolo_split_counts(
        std::array::from_fn(|i| merged.splits[i].len()),
        "nothing to merge: combined dataset has no readable images",
        "a YOLO dataset needs train or val images, and the merged dataset only has test images",
    )?;
    let (splits, boxes, renamed_collisions) = write_yolo_splits(
        out,
        merged.splits.each_ref().map(Vec::as_slice),
        &merged.classes,
        &merged.prefixes,
        config.collisions,
        &format!("# merged by FOLO from {} datasets", datasets.len()),
    )?;
    Ok(MergeReport { root: out.to_path_buf(), classes: merged.classes, splits, boxes, renamed_collisions })
}

/// Opens every input dataset path, merges them according to `config`, and writes a clean YOLO dataset to `out`.
pub fn merge_paths(inputs: &[impl AsRef<Path>], out: &Path, config: &MergeConfig) -> Result<MergeReport> {
    let _ = validate_merge_config(config, inputs.len())?;
    let opened: Vec<LoadedDataset> = inputs.iter().map(open).collect::<Result<_>>()?;
    let refs: Vec<&LoadedDataset> = opened.iter().collect();
    write_merged(&refs, out, config)
}

fn resolve_prefixes(count: usize, custom: &[String]) -> Result<Vec<String>> {
    if custom.is_empty() {
        return Ok((0..count).map(|i| format!("ds{i}")).collect());
    }
    custom
        .iter()
        .enumerate()
        .map(|(i, raw)| {
            let cleaned: String = raw
                .trim()
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '-' | '_') { c } else { '_' })
                .collect();
            if !cleaned.chars().any(|c| c.is_ascii_alphanumeric()) {
                return Err(DataError::Config(format!(
                    "source_prefixes[{i}] ({raw:?}) must contain at least one ASCII alphanumeric character"
                )));
            }
            Ok(cleaned)
        })
        .collect()
}

fn clean_stem(p: &Path) -> String {
    let raw = p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "image".into());
    let trimmed = raw.trim_end_matches(['.', ' ']);
    if trimmed.is_empty() { "image".to_string() } else { trimmed.to_string() }
}

pub(super) fn resolve_merge_filenames<T: YoloSplitItem>(
    items: &[T],
    prefixes: &[String],
    policy: CollisionPolicy,
) -> (Vec<(String, String, bool)>, usize) {
    let mut stem_counts: HashMap<String, usize> = HashMap::with_capacity(items.len());
    let raw_stems: Vec<String> = items
        .iter()
        .map(|item| {
            let s = clean_stem(&item.entry().image);
            *stem_counts.entry(s.to_lowercase()).or_insert(0) += 1;
            s
        })
        .collect();
    let (mut taken, mut names, mut renamed) =
        (HashSet::with_capacity(items.len()), Vec::with_capacity(items.len()), 0usize);
    for (item, stem) in items.iter().zip(raw_stems) {
        let ext = format!(".{}", image_extension(&item.entry().image));
        let prefix = policy == CollisionPolicy::AlwaysPrefix
            || stem_counts.get(&stem.to_lowercase()).copied().unwrap_or(0) > 1;
        let base = if prefix { format!("{}_{stem}", prefixes[item.source_index()]) } else { stem.clone() };
        let candidate = crate::convert::next_unique_stem(&base, &mut taken, &mut 0);
        let was_renamed = candidate != stem;
        renamed += usize::from(was_renamed);
        names.push((candidate, ext, was_renamed));
    }
    (names, renamed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_filename_collision_and_prefixes() {
        let make = |p: &str| ImageEntry {
            image: PathBuf::from(p),
            label: None,
            size: None,
            boxes: vec![],
            weights: None,
        };
        let items = vec![
            (0, make("a/0001.jpg")),
            (0, make("a/unique.png")),
            (1, make("b/0001.png")),
            (1, make("b/0001.JPG")),
            (0, make("a/ds1_0001.jpg")),
        ];
        let prefixes = vec!["ds0".into(), "ds1".into()];
        let (p1, r1) = resolve_merge_filenames(&items, &prefixes, CollisionPolicy::PrefixOnCollision);
        assert_eq!(
            p1.into_iter().map(|(s, e, _)| format!("{s}{e}")).collect::<Vec<_>>(),
            ["ds0_0001.jpg", "unique.png", "ds1_0001.png", "ds1_0001_1.JPG", "ds1_0001_2.jpg"]
        );
        let (p2, r2) = resolve_merge_filenames(&items, &prefixes, CollisionPolicy::AlwaysPrefix);
        assert_eq!(
            p2.into_iter().map(|(s, e, _)| format!("{s}{e}")).collect::<Vec<_>>(),
            ["ds0_0001.jpg", "ds0_unique.png", "ds1_0001.png", "ds1_0001_1.JPG", "ds0_ds1_0001.jpg"]
        );
        assert_eq!((r1, r2), (4, 5));

        for bad in [&["---".into(), "ok".into()][..], &["-_-".into(), "ok".into()], &["   ".into()]] {
            assert!(resolve_prefixes(bad.len(), bad).is_err());
        }
        assert_eq!(
            resolve_prefixes(2, &["coco-2017".into(), "voc_12".into()]).unwrap(),
            ["coco-2017", "voc_12"]
        );
    }
}
