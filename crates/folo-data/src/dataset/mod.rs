//! Datasets: [`Dataset`] trait, YOLO/COCO/Pascal VOC readers with format auto-detection, and load reporting.

mod batching;
pub(crate) mod cache;
pub mod classify;
mod coco;
pub mod depth;
pub(crate) mod file_log;
mod files;
pub(crate) mod labels;
pub mod obb;
pub mod pose;
pub mod seg;
pub mod semseg;
pub(crate) mod soft_scores;
pub mod task;
mod view;
pub(crate) mod voc;
pub(crate) mod yolo;

pub use batching::image_to_chw;
pub use coco::{
    CocoAnnotation, CocoGroundTruth, CocoImage, coco_annotation_files, open_coco_ground_truth,
    read_coco_ground_truth,
};
pub use file_log::{FileLog, FileRole, LeftOut, LoggedFile, open_recorded};
pub use view::{ClassMap, DatasetView, SINGLE_CLASS_NAME};
pub use voc::{VocAnnotation, VocCoordMode, VocObject, VocOptions, open_voc_with, parse_voc_xml};
pub use yolo::label_path_for;

pub(crate) use files::{files_with_ext, guarded_is_dir, guarded_is_file, is_plain_name};

use crate::bbox::BBox;
use crate::error::{DataError, Result};
use crate::image::{Sample, decode_with_path, probe_size, read_image};
use crate::stats::DatasetStats;
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

crate::data_enums! {
    /// A dataset split.
    #[serde(rename_all = "lowercase")]
    [Hash, PartialOrd, Ord] Split {
        Train => "Training images.",
        Val => "Validation images.",
        Test => "Test images.",
    }
    /// On-disk dataset format.
    #[serde(rename_all = "lowercase")]
    [Default] Format {
        #[default] Auto => "Detect from the files present.",
        Yolo => "YOLO txt labels (`images/` + `labels/`, optional `data.yaml`).",
        Coco => "COCO instances JSON.",
        Voc => "Pascal VOC XML (`Annotations/*.xml`, `JPEGImages/`, optional `ImageSets/Main/*.txt`).",
    }
}

impl Split {
    /// All splits in order.
    pub const ALL: [Split; 3] = [Split::Train, Split::Val, Split::Test];
    /// Lower-case name (`train`, `val`, `test`).
    pub fn as_str(self) -> &'static str {
        ["train", "val", "test"][self as usize]
    }
}

impl std::fmt::Display for Split {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl Format {
    /// Lower-case name (`auto`, `yolo`, `coco`, `voc`).
    pub fn as_str(self) -> &'static str {
        ["auto", "yolo", "coco", "voc"][self as usize]
    }
}

/// Random access to labelled images (labels in memory, images decoded on [`Dataset::get`]).
pub trait Dataset: Send + Sync {
    /// Number of samples.
    fn len(&self) -> usize;
    /// Whether the dataset has no samples.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Decodes sample `index`.
    fn get(&self, index: usize) -> Result<Sample>;
    /// Boxes of sample `index` without decoding the image.
    fn boxes(&self, index: usize) -> &[BBox];
    /// Optional per-box soft weights of sample `index` without decoding the image (`None` = all `1.0`).
    fn weights(&self, _index: usize) -> Option<&[f32]> {
        None
    }
    /// Class names; box `class` ids index into this.
    fn class_names(&self) -> &[String];
    /// Which split this is.
    fn split(&self) -> Split;
    /// Image `(width, height)` if known without decoding.
    fn image_size(&self, _index: usize) -> Option<(u32, u32)> {
        None
    }
    /// Image file path, for file-backed datasets.
    fn image_path(&self, _index: usize) -> Option<&Path> {
        None
    }
    /// The image file of sample `index`, when [`Dataset::get`] does no more than decode it with
    /// [`crate::read_image`] and attach [`Dataset::boxes`] and [`Dataset::weights`]. The loader then reads the file
    /// itself and decodes only the pixels that a sample shows. `None` (the default) makes it call `get`.
    fn encoded_image(&self, _index: usize) -> Option<&Path> {
        None
    }
    /// The files the dataset was read from, when it was opened with [`open_recorded`]. [`Dataset::get`] then fails for a
    /// picture with other content than recorded.
    fn file_log(&self) -> Option<&Arc<FileLog>> {
        None
    }
    /// Statistics over all samples (labels only; no image decoding).
    fn stats(&self) -> DatasetStats {
        DatasetStats::compute(self.class_names().len(), (0..self.len()).map(|i| self.boxes(i)), 0)
    }
}

crate::data_structs! {
    /// One image of a file-backed dataset.
    @plain Clone, Debug, PartialEq ImageEntry {
        pub image: PathBuf => "Image file.",
        pub label: Option<PathBuf> => "YOLO `.txt` or Pascal VOC `.xml` label file, when there is one on disk.",
        pub size: Option<(u32, u32)> => "`(width, height)` after EXIF orientation, when known.",
        pub boxes: Vec<BBox> => "Boxes in normalised `cx, cy, w, h`.",
        pub weights: Option<Vec<f32>> => "Optional per-box soft confidence scores in `(0.0, 1.0]`, aligned 1:1 with `boxes` (`None` = all `1.0`).",
    }
}

/// A split of an on-disk dataset (YOLO, COCO, or Pascal VOC).
#[derive(Clone, Debug)]
pub struct FileDataset {
    split: Split,
    classes: Vec<String>,
    entries: Vec<ImageEntry>,
    log: Option<Arc<FileLog>>,
}

impl FileDataset {
    /// Builds a dataset from entries.
    pub fn new(split: Split, classes: Vec<String>, entries: Vec<ImageEntry>) -> Self {
        FileDataset { split, classes, entries, log: None }
    }
    /// The images and their labels.
    pub fn entries(&self) -> &[ImageEntry] {
        &self.entries
    }
}

macro_rules! impl_vec_dataset_core {
    ($field:ident) => {
        fn len(&self) -> usize {
            self.$field.len()
        }
        fn boxes(&self, index: usize) -> &[BBox] {
            &self.$field[index].boxes
        }
        fn weights(&self, index: usize) -> Option<&[f32]> {
            self.$field[index].weights.as_deref()
        }
        fn class_names(&self) -> &[String] {
            &self.classes
        }
        fn split(&self) -> Split {
            self.split
        }
    };
}

impl Dataset for FileDataset {
    impl_vec_dataset_core!(entries);
    fn get(&self, index: usize) -> Result<Sample> {
        let e = self.entries.get(index).ok_or(DataError::OutOfRange { index, len: self.entries.len() })?;
        let image = if self.log.is_some() {
            let bytes = file_log::read_image_file(self, &e.image)?;
            let image = decode_with_path(&bytes, &e.image);
            crate::buffers::recycle_file(bytes);
            image?
        } else {
            read_image(&e.image)?
        };
        Ok(Sample { image, boxes: e.boxes.clone(), weights: e.weights.clone() })
    }
    fn image_size(&self, index: usize) -> Option<(u32, u32)> {
        self.entries.get(index).and_then(|e| e.size)
    }
    fn image_path(&self, index: usize) -> Option<&Path> {
        self.entries.get(index).map(|e| e.image.as_path())
    }
    fn encoded_image(&self, index: usize) -> Option<&Path> {
        self.image_path(index)
    }
    fn file_log(&self) -> Option<&Arc<FileLog>> {
        self.log.as_ref()
    }
}

crate::data_structs! {
    /// A dataset held entirely in memory.
    @plain Clone, Debug InMemoryDataset {
        pub samples: Vec<Sample> => "The samples.",
        pub classes: Vec<String> => "Class names.",
        pub split: Split => "Split tag.",
    }
}

impl Dataset for InMemoryDataset {
    impl_vec_dataset_core!(samples);
    fn get(&self, index: usize) -> Result<Sample> {
        self.samples.get(index).cloned().ok_or(DataError::OutOfRange { index, len: self.samples.len() })
    }
    fn image_size(&self, index: usize) -> Option<(u32, u32)> {
        self.samples.get(index).map(|s| (s.image.width, s.image.height))
    }
}

crate::data_enums! {
    /// What kind of problem an [`Issue`] is.
    #[serde(rename_all = "snake_case")]
    [Hash] IssueKind {
        CorruptImage => "The image file exists but cannot be decoded; skipped.",
        MissingImage => "The image file is missing; skipped.",
        BrokenLabel => "The label file (or COCO annotation) is malformed; skipped.",
        LabelWarning => "A fixable label problem (duplicate, clipped or zero-size box); kept.",
        Other => "Anything else worth knowing (missing split, size mismatch, ...).",
    }
}

crate::data_structs! {
    /// One problem found while loading.
    Issue {
        pub kind: IssueKind => "The kind of problem.",
        pub path: PathBuf => "The file involved.",
        pub message: String => "Human-readable details.",
    }
    /// Problems found while opening a dataset. Bad images and labels are skipped rather than fatal.
    [Default] LoadReport {
        pub issues: Vec<Issue> => "All issues, in discovery order.",
        @def skipped_label_images: usize,
    }
}

impl LoadReport {
    pub(crate) fn from_issues(issues: Vec<Issue>, skipped_label_images: usize) -> Self {
        Self { issues, skipped_label_images }
    }
    /// Number of issues of `kind`.
    pub fn count(&self, kind: IssueKind) -> usize {
        self.issues.iter().filter(|i| i.kind == kind).count()
    }
    /// Broken labels ([`IssueKind::BrokenLabel`] issues). Not a count of images.
    pub fn broken_labels(&self) -> usize {
        self.count(IssueKind::BrokenLabel)
    }
    /// Images skipped because they are missing or cannot be decoded.
    pub fn skipped_images(&self) -> usize {
        self.count(IssueKind::CorruptImage) + self.count(IssueKind::MissingImage)
    }
    /// Candidate images skipped because their own label file or annotations were broken.
    pub fn skipped_label_images(&self) -> usize {
        self.skipped_label_images
    }
    /// Images left out of the dataset: missing, unreadable or with a broken label. A second row of a COCO file with the
    /// same image id is left out too, but only reported as [`IssueKind::Other`] and not counted here.
    pub fn left_out(&self) -> usize {
        self.skipped_images() + self.skipped_label_images
    }
    /// Says how many images are [left out](Self::left_out), with one of them and its reason as an example, if that is
    /// certain. `None` if none is.
    pub fn left_out_warning(&self) -> Option<String> {
        if self.left_out() == 0 {
            return None;
        }
        let counts = [
            (self.skipped_images(), "missing or unreadable"),
            (self.skipped_label_images, "with a broken label"),
        ];
        let counts: Vec<_> = counts.iter().filter(|c| c.0 > 0).map(|(n, why)| format!("{n} {why}")).collect();
        // Each image with a broken label adds such an issue. So do a broken category of a COCO file and an annotation
        // without an image, which leave no image out.
        let sure = self.broken_labels() == self.skipped_label_images;
        let example = self.issues.iter().find(|i| match i.kind {
            IssueKind::MissingImage | IssueKind::CorruptImage => true,
            IssueKind::BrokenLabel => sure,
            IssueKind::LabelWarning | IssueKind::Other => false,
        });
        let example = match example {
            Some(i) => format!(", for example {}: {}", crate::paths::shown(&i.path), i.message),
            None => "; `folo dataset check` names them".into(),
        };
        Some(format!("{} image(s) are left out ({}){}", self.left_out(), counts.join(", "), example))
    }
    pub(crate) fn push(&mut self, kind: IssueKind, path: impl Into<PathBuf>, message: impl Into<String>) {
        self.issues.push(Issue { kind, path: path.into(), message: message.into() });
    }
    pub(crate) fn record_skipped_label_image(&mut self) {
        self.skipped_label_images += 1;
    }
}

crate::data_structs! {
    /// Options for [`open_with`].
    @default @plain Clone, Copy, Debug, PartialEq, Eq OpenOptions {
        pub format: Format => "Format to read; `Auto` detects it.",
        pub verify_images: bool = true => "Read every image header while opening so corrupt files are skipped up front. Default `true`.",
    }
    /// An opened on-disk dataset: its splits, class names and load report.
    @plain Clone, Debug LoadedDataset {
        pub format: Format => "The format that was read (never `Auto`).",
        pub root: PathBuf => "Dataset root directory.",
        pub classes: Vec<String> => "Class names.",
        pub train: FileDataset => "Training split.",
        pub val: FileDataset => "Validation split.",
        pub test: FileDataset => "Test split (often empty).",
        pub report: LoadReport => "Problems found while loading.",
        pub sources: Vec<PathBuf> => "Every file and folder the dataset was read from, for change detection.",
    }
}

impl LoadedDataset {
    pub(crate) fn from_split_vecs(
        format: Format,
        root: PathBuf,
        classes: Vec<String>,
        [train, val, test]: [Vec<ImageEntry>; 3],
        report: LoadReport,
        sources: Vec<PathBuf>,
    ) -> Self {
        LoadedDataset {
            format,
            root,
            train: FileDataset::new(Split::Train, classes.clone(), train),
            val: FileDataset::new(Split::Val, classes.clone(), val),
            test: FileDataset::new(Split::Test, classes.clone(), test),
            classes,
            report,
            sources,
        }
    }

    pub(crate) fn from_split_map(
        format: Format,
        root: PathBuf,
        classes: Vec<String>,
        mut built: BTreeMap<Split, Vec<ImageEntry>>,
        report: LoadReport,
        sources: Vec<PathBuf>,
    ) -> Self {
        let vecs = Split::ALL.map(|s| built.remove(&s).unwrap_or_default());
        Self::from_split_vecs(format, root, classes, vecs, report, sources)
    }

    /// One split.
    pub fn split(&self, split: Split) -> &FileDataset {
        match split {
            Split::Train => &self.train,
            Split::Val => &self.val,
            Split::Test => &self.test,
        }
    }

    /// Statistics over all splits, with `broken_labels` from the load report.
    pub fn stats(&self) -> DatasetStats {
        let boxes = Split::ALL.into_iter().flat_map(|s| {
            let d = self.split(s);
            (0..d.len()).map(move |i| d.boxes(i))
        });
        DatasetStats::compute(self.classes.len(), boxes, self.report.broken_labels() as u64)
    }

    /// Number of images per split, `[train, val, test]`.
    pub fn split_sizes(&self) -> [usize; 3] {
        [self.train.len(), self.val.len(), self.test.len()]
    }
    /// Audits this dataset for exact duplicates, cross-split leakage, unreadable files, and unused classes.
    pub fn audit(&self) -> crate::audit::AuditReport {
        crate::audit::audit_dataset(self)
    }
    /// Audits this dataset with custom [`crate::audit::AuditOptions`].
    pub fn audit_with(&self, opts: &crate::audit::AuditOptions) -> crate::audit::AuditReport {
        crate::audit::audit_dataset_with(self, opts)
    }
    /// Re-splits this dataset into deterministic multi-label stratified `train` / `val` / `test` splits.
    pub fn split_stratified(&self, config: &crate::split::SplitConfig) -> Result<LoadedDataset> {
        crate::split::split_dataset(self, config)
    }
    /// Remaps, unifies, or drops classes on this dataset.
    pub fn remap_classes(&self, config: &crate::curate::RemapConfig) -> Result<LoadedDataset> {
        crate::curate::remap_classes(self, config)
    }
    /// Filters this dataset into a subset by class, split, box area/size, or image dimensions.
    pub fn filter(&self, config: &crate::curate::FilterConfig) -> Result<LoadedDataset> {
        crate::curate::filter_dataset(self, config)
    }
    /// Deduplicates exact and/or perceptual (`dHash`) near-duplicate images in memory.
    pub fn deduplicate(
        &self,
        opts: &crate::curate::DedupOptions,
    ) -> Result<(LoadedDataset, crate::curate::DedupReport)> {
        crate::curate::deduplicate_dataset(self, opts)
    }
}

/// Opens a dataset at `path`, detecting the format. See [`open_with`].
pub fn open(path: impl AsRef<Path>) -> Result<LoadedDataset> {
    open_with(path, &OpenOptions::default())
}

/// Opens a dataset (`data.yaml`, COCO `.json`, Pascal VOC `.xml`, or directory).
pub fn open_with(path: impl AsRef<Path>, opts: &OpenOptions) -> Result<LoadedDataset> {
    open_splits(path, opts, &Split::ALL)
}

/// [`open_with`] for some splits only: unrequested splits are left empty and their images/labels are not probed.
pub fn open_splits(path: impl AsRef<Path>, opts: &OpenOptions, splits: &[Split]) -> Result<LoadedDataset> {
    match detect(path.as_ref(), opts.format)? {
        Source::Yaml(yaml) => yolo::finish(yolo::scan_yaml(&yaml)?, opts, splits),
        Source::Coco { root, jsons } => coco::open_jsons(&root, jsons, opts, splits),
        Source::YoloDir(root) => yolo::finish(yolo::scan_dir(&root), opts, splits),
        Source::Voc { root, single_xml } => voc::open_voc(&root, single_xml.as_deref(), opts, splits),
    }
}

pub(crate) enum Source {
    Yaml(PathBuf),
    Coco { root: PathBuf, jsons: Vec<(Split, PathBuf)> },
    YoloDir(PathBuf),
    Voc { root: PathBuf, single_xml: Option<PathBuf> },
}

fn check_unfinished_with_parent(file: &Path) -> Result<()> {
    let dir = crate::paths::parent_dir(file);
    crate::unfinished::check(dir)?;
    crate::unfinished::check(&dir.join(".."))
}

pub(crate) fn detect(path: &Path, format: Format) -> Result<Source> {
    if !path.exists() {
        return Err(DataError::io(
            path,
            std::io::Error::new(std::io::ErrorKind::NotFound, "dataset path not found"),
        ));
    }
    if path.is_dir() {
        crate::unfinished::check(path)?;
    }
    let source = locate(path, format)?;
    match &source {
        Source::Yaml(yaml) => crate::unfinished::check(crate::paths::parent_dir(yaml))?,
        Source::YoloDir(root) => crate::unfinished::check(root)?,
        Source::Coco { root, jsons } => {
            crate::unfinished::check(root)?;
            for (_, json) in jsons {
                check_unfinished_with_parent(json)?;
            }
        }
        Source::Voc { root, single_xml } => {
            crate::unfinished::check(root)?;
            if is_annotations_dir(root, true) {
                crate::unfinished::check(&root.join(".."))?;
            }
            if let Some(xml) = single_xml {
                check_unfinished_with_parent(xml)?;
            }
        }
    }
    Ok(source)
}

pub(crate) fn is_annotations_dir(p: &Path, ignore_case: bool) -> bool {
    if ignore_case {
        p.file_name().is_some_and(|n| n.eq_ignore_ascii_case("annotations"))
    } else {
        p.ends_with("annotations")
    }
}

fn root_above_annotations(parent: &Path, ignore_case: bool) -> PathBuf {
    (if is_annotations_dir(parent, ignore_case) { crate::paths::parent_dir(parent) } else { parent })
        .to_path_buf()
}

fn locate(path: &Path, format: Format) -> Result<Source> {
    if path.is_file() {
        let ext = path.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase());
        let parent = crate::paths::parent_dir(path);
        return match (format, ext.as_deref()) {
            (Format::Auto | Format::Yolo, Some("yaml" | "yml")) => Ok(Source::Yaml(path.to_path_buf())),
            (Format::Auto | Format::Coco, Some("json")) => Ok(Source::Coco {
                root: root_above_annotations(parent, false),
                jsons: vec![(coco::guess_split(path), path.to_path_buf())],
            }),
            (Format::Auto | Format::Voc, Some("xml")) => Ok(Source::Voc {
                root: root_above_annotations(parent, true),
                single_xml: Some(path.to_path_buf()),
            }),
            (wanted, Some(actual_ext @ ("yaml" | "yml" | "json" | "xml"))) => {
                let (actual_file, actual_name) = match actual_ext {
                    "yaml" | "yml" => ("YOLO data.yaml", "YOLO"),
                    "json" => ("COCO .json file", "COCO"),
                    _ => ("Pascal VOC .xml file", "Pascal VOC"),
                };
                let wanted_name = ["", "YOLO", "COCO", "Pascal VOC"][wanted as usize];
                Err(DataError::Format(format!(
                    "{} is a {actual_file}, not {wanted_name}: read it as {actual_name} (or detect the format)",
                    crate::paths::shown(path),
                )))
            }
            _ => Err(DataError::Format(format!(
                "{} is not a data.yaml, a COCO .json, or a Pascal VOC .xml file",
                crate::paths::shown(path),
            ))),
        };
    }
    let want = |f: Format| format == Format::Auto || format == f;
    if want(Format::Yolo)
        && let Some(yaml) = yolo::find_yaml(path)
    {
        return Ok(Source::Yaml(yaml));
    }
    if want(Format::Coco) {
        let jsons = coco::find_jsons(path);
        if !jsons.is_empty() {
            return Ok(Source::Coco { root: path.to_path_buf(), jsons });
        }
    }
    if want(Format::Voc) && voc::looks_like_voc_dir(path, format == Format::Auto) {
        return Ok(Source::Voc { root: path.to_path_buf(), single_xml: None });
    }
    if want(Format::Yolo) && yolo::looks_like_yolo_dir(path) {
        return Ok(Source::YoloDir(path.to_path_buf()));
    }
    Err(DataError::Format(format!(
        "{UNDETECTED} in {}: expected a data.yaml, COCO instances JSON, Pascal VOC XML, or images/ + labels/ folders",
        crate::paths::shown(path)
    )))
}

/// Start of the [`DataError::Format`] message when no dataset is found at a path (see [`detect_format`]).
pub const UNDETECTED: &str = "could not detect a dataset";

/// The format of the dataset at `path` without reading it (`format` restricts the search; `Auto` tries all).
pub fn detect_format(path: impl AsRef<Path>, format: Format) -> Result<Format> {
    Ok(match detect(path.as_ref(), format)? {
        Source::Yaml(_) | Source::YoloDir(_) => Format::Yolo,
        Source::Coco { .. } => Format::Coco,
        Source::Voc { .. } => Format::Voc,
    })
}

pub(crate) enum LabelSource {
    Yolo(PathBuf),
    PixelBoxes {
        boxes: Vec<(u32, [f32; 4])>,
        weights: Option<Vec<f32>>,
        declared: Option<(u32, u32)>,
        broken: Option<(PathBuf, String)>,
        label: Option<PathBuf>,
        source_kind: &'static str,
    },
}

pub(crate) struct Candidate {
    pub image: PathBuf,
    pub labels: LabelSource,
}

pub(crate) fn build_entries(
    candidates: Vec<Candidate>,
    num_classes: Option<usize>,
    opts: &OpenOptions,
    soft_scores: Option<(&Path, &soft_scores::SoftScoresSidecar)>,
    report: &mut LoadReport,
) -> Result<Vec<ImageEntry>> {
    let files = candidates.iter().flat_map(|c| {
        let label = match &c.labels {
            LabelSource::Yolo(l) => Some(l.as_path()),
            LabelSource::PixelBoxes { .. } => None,
        };
        std::iter::once(c.image.as_path()).chain(label)
    });
    let probes = cache::probe::Probes::new(files, cache::Settings::current());
    let results: Result<Vec<Checked>> = candidates
        .into_par_iter()
        .map(|c| check_candidate(c, num_classes, opts, soft_scores, &probes))
        .collect();
    let results = results?;
    let (mut entries, mut fresh) = (Vec::with_capacity(results.len()), Vec::new());
    for (e, issues, learnt) in results {
        if e.is_none() && issues.iter().any(|i| i.kind == IssueKind::BrokenLabel) {
            report.skipped_label_images += 1;
        }
        report.issues.extend(issues);
        entries.extend(e);
        fresh.extend(learnt);
    }
    probes.save(fresh);
    Ok(entries)
}

type Checked = (Option<ImageEntry>, Vec<Issue>, Vec<cache::probe::Fresh>);

fn probe_image(
    image: &Path,
    stamp: Option<cache::Stamp>,
    probes: &cache::probe::Probes,
    fresh: &mut Vec<cache::probe::Fresh>,
) -> std::result::Result<(u32, u32), (IssueKind, String)> {
    use cache::probe::{Fresh, ImageProbe};
    if let Some(p) = stamp.and_then(|s| probes.image(image, s)) {
        return match p {
            ImageProbe::Size(w, h) => Ok((*w, *h)),
            ImageProbe::Corrupt(m) => Err((IssueKind::CorruptImage, DataError::image(image, m).to_string())),
        };
    }
    let probed = file_log::current().map_or_else(|| probe_size(image), |log| log.probe_size(image));
    if let Some(s) = probes.cacheable(image, stamp) {
        if let Ok((w, h)) = probed {
            fresh.push(Fresh::Image(image.to_path_buf(), s, ImageProbe::Size(w, h)));
        } else if let Err(DataError::Image { message, .. }) = &probed {
            fresh.push(Fresh::Image(image.to_path_buf(), s, ImageProbe::Corrupt(message.clone())));
        }
    }
    probed.map_err(|e| match e {
        DataError::Io { source, .. } if source.kind() == std::io::ErrorKind::NotFound => {
            (IssueKind::MissingImage, "image file not found".to_string())
        }
        e => (IssueKind::CorruptImage, e.to_string()),
    })
}

type ParsedYoloResult = std::result::Result<(Vec<BBox>, Option<Vec<f32>>, Vec<String>), String>;

fn align_yolo_opt(
    soft_scores: Option<(&Path, &soft_scores::SoftScoresSidecar)>,
    image: &Path,
    label: &Path,
    raw_lines: usize,
    dropped: impl ExactSizeIterator<Item = usize>,
) -> Result<Option<Vec<f32>>> {
    match soft_scores {
        Some((root, sc)) => sc.align_yolo(image, root, label, raw_lines, dropped),
        None => Ok(None),
    }
}

fn parse_label(
    image: &Path,
    label: &Path,
    stamp: Option<cache::Stamp>,
    num_classes: Option<usize>,
    soft_scores: Option<(&Path, &soft_scores::SoftScoresSidecar)>,
    probes: &cache::probe::Probes,
    fresh: &mut Vec<cache::probe::Fresh>,
) -> Result<ParsedYoloResult> {
    use cache::probe::{Fresh, LabelParse};
    if let Some(p) = stamp.and_then(|s| probes.label(label, s, num_classes)) {
        return match p {
            LabelParse::Parsed { boxes, warnings, raw_lines, dropped_indices } => {
                let w = align_yolo_opt(
                    soft_scores,
                    image,
                    label,
                    *raw_lines as usize,
                    dropped_indices.iter().map(|&i| i as usize),
                )?;
                Ok(Ok((boxes.clone(), w, warnings.clone())))
            }
            LabelParse::Broken(m) => Ok(Err(m.clone())),
        };
    }
    let bytes = match file_log::read_label(label) {
        Ok(b) => b,
        Err(e) => return Ok(Err(e.to_string())),
    };
    let raw_parsed = match std::str::from_utf8(&bytes) {
        Ok(text) => labels::parse_yolo(text, num_classes).map_err(|(l, m)| format!("line {l}: {m}")),
        Err(_) => Err("label file is not UTF-8 text".to_string()),
    };
    let cached = probes.cacheable(label, stamp).and_then(|s| {
        let entry = match &raw_parsed {
            Ok(p) => LabelParse::Parsed {
                boxes: p.boxes.clone(),
                warnings: p.warnings.clone(),
                raw_lines: u32::try_from(p.raw_lines).ok()?,
                dropped_indices: p
                    .dropped_indices
                    .iter()
                    .map(|&i| u32::try_from(i))
                    .collect::<std::result::Result<Vec<_>, _>>()
                    .ok()?,
            },
            Err(m) => LabelParse::Broken(m.clone()),
        };
        Some(Fresh::Label(label.to_path_buf(), s, num_classes, entry))
    });
    fresh.extend(cached);
    match raw_parsed {
        Ok(p) => Ok(Ok((
            p.boxes,
            align_yolo_opt(soft_scores, image, label, p.raw_lines, p.dropped_indices.iter().copied())?,
            p.warnings,
        ))),
        Err(m) => Ok(Err(m)),
    }
}

fn check_candidate(
    c: Candidate,
    num_classes: Option<usize>,
    opts: &OpenOptions,
    soft_scores: Option<(&Path, &soft_scores::SoftScoresSidecar)>,
    probes: &cache::probe::Probes,
) -> Result<Checked> {
    let (mut issues, mut fresh) = (Vec::new(), Vec::new());
    let log = file_log::current().map(|log| (log, c.image.clone()));
    let run = (|| -> Result<std::result::Result<ImageEntry, Issue>> {
        let err = |kind, path: &Path, message: String| Issue { kind, path: path.to_path_buf(), message };
        if let Err(e) = crate::guard::check(&c.image) {
            return Ok(Err(err(IssueKind::CorruptImage, &c.image, DataError::io(&c.image, e).to_string())));
        }
        let Some(image) = probes.stat(&c.image).filter(|e| e.is_file) else {
            return Ok(Err(err(IssueKind::MissingImage, &c.image, "image file not found".into())));
        };
        let need_size =
            opts.verify_images || matches!(&c.labels, LabelSource::PixelBoxes { declared: None, .. });
        let size = match need_size.then(|| probe_image(&c.image, image.stamp, probes, &mut fresh)).transpose()
        {
            Ok(s) => s,
            Err((k, m)) => return Ok(Err(err(k, &c.image, m))),
        };
        match c.labels {
            LabelSource::Yolo(label) => {
                let (boxes, weights, label) = match probes.stat(&label).filter(|e| e.is_file) {
                    Some(l) => match parse_label(
                        &c.image,
                        &label,
                        l.stamp,
                        num_classes,
                        soft_scores,
                        probes,
                        &mut fresh,
                    )? {
                        Ok((boxes, weights, warnings)) => {
                            issues.extend(
                                warnings.into_iter().map(|w| err(IssueKind::LabelWarning, &label, w)),
                            );
                            (boxes, weights, Some(label))
                        }
                        Err(m) => return Ok(Err(err(IssueKind::BrokenLabel, &label, m))),
                    },
                    None => (
                        Vec::new(),
                        align_yolo_opt(soft_scores, &c.image, &label, 0, std::iter::empty())?,
                        None,
                    ),
                };
                Ok(Ok(ImageEntry { image: c.image, label, size, boxes, weights }))
            }
            LabelSource::PixelBoxes { boxes, weights, declared, broken, label, source_kind } => {
                if let Some((report_path, msg)) = broken {
                    return Ok(Err(err(IssueKind::BrokenLabel, &report_path, msg)));
                }
                if let (Some(d), Some(s)) = (declared, size)
                    && d != s
                {
                    issues.push(err(
                        IssueKind::Other,
                        &c.image,
                        format!(
                            "{source_kind} says {}x{} but the image is {}x{}; using the image size",
                            d.0, d.1, s.0, s.1
                        ),
                    ));
                }
                let Some((w, h)) = size.or(declared) else {
                    return Ok(Err(err(IssueKind::CorruptImage, &c.image, "unknown image size".into())));
                };
                let (fw, fh) = (w as f32, h as f32);
                let (mut out, mut out_weights, mut dropped) = (
                    Vec::with_capacity(boxes.len()),
                    weights.as_ref().map(|ws| Vec::with_capacity(ws.len())),
                    0usize,
                );
                for (idx, (class, [x1, y1, x2, y2])) in boxes.into_iter().enumerate() {
                    let b = [x1.clamp(0.0, fw), y1.clamp(0.0, fh), x2.clamp(0.0, fw), y2.clamp(0.0, fh)];
                    if b[2] - b[0] <= 0.0 || b[3] - b[1] <= 0.0 {
                        dropped += 1;
                    } else {
                        out.push(BBox::from_pixel_xyxy(class, b, w, h));
                        if let (Some(dst_w), Some(src_w)) = (out_weights.as_mut(), weights.as_deref()) {
                            dst_w.push(src_w[idx]);
                        }
                    }
                }
                if dropped > 0 {
                    issues.push(err(
                        IssueKind::LabelWarning,
                        label.as_deref().unwrap_or(&c.image),
                        format!("{dropped} zero-size box(es) dropped"),
                    ));
                }
                Ok(Ok(ImageEntry {
                    image: c.image,
                    label,
                    size: Some((w, h)),
                    boxes: out,
                    weights: out_weights.filter(|w| !w.is_empty()),
                }))
            }
        }
    })()?;
    Ok(match run {
        Ok(entry) => (Some(entry), issues, fresh),
        Err(fatal) => {
            if let Some((log, image)) = log {
                log.leave_out(crate::paths::normalize(&image), &fatal.path, fatal.kind);
            }
            issues.push(fatal);
            (None, issues, fresh)
        }
    })
}

pub(crate) fn default_names(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("class{i}")).collect()
}
pub(crate) fn read_classes_file(
    p: &Path,
    report: &mut LoadReport,
    report_io_err: bool,
) -> Option<Vec<String>> {
    match file_log::read_text(p) {
        Ok(text) => Some(
            labels::strip_bom(&text)
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(String::from)
                .collect(),
        ),
        Err(e) => {
            if report_io_err || e.to_string().contains(crate::guard::DENIED) {
                report.push(IssueKind::Other, p, format!("cannot read class names: {e}"));
            }
            None
        }
    }
}
