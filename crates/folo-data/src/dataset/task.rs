//! What segmentation ([`super::seg`]) and pose ([`super::pose`]) datasets share: samples, file-backed splits,
//! mirroring, letterboxing and batching. Only the label type and the text of a label line differ.

use super::labels::{MAX_CLASSES, estimate_label_lines, strip_bom};
use super::{Format, IssueKind, LoadReport, Source, Split, default_names, detect, yolo};
use crate::bbox::BBox;
use crate::convert::{format_yolo_yaml, mkdir};
use crate::error::{DataError, Result, bail_cfg, read_string_guarded, write_io};
use crate::image::{Image, ImageFormat, probe_size, read_image, write_image};
use crate::letterbox::{Letterbox, LetterboxOptions, PAD_VALUE};
use crate::loader::MAX_SUBSTITUTES;
use crate::rng::Rng;
use rayon::prelude::*;
use std::path::{Path, PathBuf};

/// The label of one object in a task that needs more than a box.
pub trait TaskLabel: Clone + std::fmt::Debug + PartialEq + Send + Sync {
    /// What a dataset says about all its labels: `()` for polygons, the keypoint layout for poses.
    type Layout: Clone + std::fmt::Debug + Send + Sync;

    /// Class index.
    fn class(&self) -> u32;
    /// The object's box, normalised to the image.
    fn bbox(&self) -> BBox;
    /// Whether [`TaskLabel::flip_horizontal`] is possible with this layout.
    fn can_flip(layout: &Self::Layout) -> bool;
    /// Mirrors the label left to right. Fails, leaving it as it is, when the layout does not allow that.
    fn flip_horizontal(&mut self, layout: &Self::Layout) -> Result<()>;
    /// Moves a label of the original image onto the letterboxed one.
    fn letterbox(&mut self, lb: &Letterbox);
    /// Appends the label as one line of a YOLO label file, without the line break.
    fn write_line(&self, out: &mut String);
}

/// An image and the labels of its objects, normalised to the image.
#[derive(Clone, Debug)]
pub struct TaskSample<L> {
    /// The picture.
    pub image: Image,
    /// One label per object.
    pub labels: Vec<L>,
}

impl<L: TaskLabel> TaskSample<L> {
    /// Mirrors the image and its labels. Fails, leaving both as they are, when the layout cannot be mirrored.
    pub fn flip_horizontal(&mut self, layout: &L::Layout) -> Result<()> {
        if !L::can_flip(layout) {
            bail_cfg!("these labels cannot be mirrored: the dataset has no flip_idx");
        }
        let mut labels = self.labels.clone();
        labels.iter_mut().try_for_each(|l| l.flip_horizontal(layout))?;
        crate::augment::flip_lr_image(&mut self.image);
        self.labels = labels;
        Ok(())
    }
}

/// Random access to images with task labels.
pub trait TaskDataset<L: TaskLabel>: Send + Sync {
    /// Number of images.
    fn len(&self) -> usize;
    /// Whether there are no images.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Decodes image `index` and returns it with its labels.
    fn get(&self, index: usize) -> Result<TaskSample<L>>;
    /// The labels of image `index`, without decoding it.
    fn labels(&self, index: usize) -> &[L];
    /// Class names, indexed by [`TaskLabel::class`].
    fn class_names(&self) -> &[String];
    /// What all labels share.
    fn layout(&self) -> &L::Layout;
}

/// One image file and its labels.
#[derive(Clone, Debug, PartialEq)]
pub struct TaskEntry<L> {
    /// Image file.
    pub image: PathBuf,
    /// Label file, when the image has one. An image without one is a background image.
    pub label: Option<PathBuf>,
    /// `(width, height)` after EXIF orientation.
    pub size: (u32, u32),
    /// The labels, normalised to the image.
    pub labels: Vec<L>,
}

/// One split of an on-disk dataset. Labels are in memory; images are decoded on [`TaskDataset::get`].
#[derive(Clone, Debug)]
pub struct TaskFiles<L: TaskLabel> {
    classes: Vec<String>,
    layout: L::Layout,
    entries: Vec<TaskEntry<L>>,
}

impl<L: TaskLabel> TaskFiles<L> {
    /// The images and their labels.
    pub fn entries(&self) -> &[TaskEntry<L>] {
        &self.entries
    }
}

impl<L: TaskLabel> TaskDataset<L> for TaskFiles<L> {
    fn len(&self) -> usize {
        self.entries.len()
    }
    fn get(&self, index: usize) -> Result<TaskSample<L>> {
        let e = self.entries.get(index).ok_or(DataError::OutOfRange { index, len: self.entries.len() })?;
        Ok(TaskSample { image: read_image(&e.image)?, labels: e.labels.clone() })
    }
    fn labels(&self, index: usize) -> &[L] {
        &self.entries[index].labels
    }
    fn class_names(&self) -> &[String] {
        &self.classes
    }
    fn layout(&self) -> &L::Layout {
        &self.layout
    }
}

/// An opened dataset: its splits, class names and the problems found while loading.
#[derive(Clone, Debug)]
pub struct LoadedTask<L: TaskLabel> {
    /// Dataset root directory.
    pub root: PathBuf,
    /// Class names.
    pub classes: Vec<String>,
    /// What all labels share.
    pub layout: L::Layout,
    /// Training split.
    pub train: TaskFiles<L>,
    /// Validation split.
    pub val: TaskFiles<L>,
    /// Test split (often empty).
    pub test: TaskFiles<L>,
    /// Problems found. Images with a broken label file or that cannot be read are left out.
    pub report: LoadReport,
}

/// What one label line holds.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum TaskLine<L> {
    Label {
        label: L,
        clipped: bool,
    },
    /// An object without area.
    Empty,
}

pub(super) const COORD_TOLERANCE: f32 = 0.01;
const ROUNDING_SLACK: f32 = 1e-5;

pub(super) fn parse_number(token: &str) -> Result<f32, String> {
    token
        .parse()
        .ok()
        .filter(|v: &f32| v.is_finite())
        .ok_or_else(|| format!("not a finite number: {token:?}"))
}

/// A normalised coordinate moved into `0..=1`, and whether that changed it by more than rounding.
pub(super) fn parse_coord(token: &str) -> Result<(f32, bool), String> {
    let v = parse_number(token)?;
    if !(-COORD_TOLERANCE..=1.0 + COORD_TOLERANCE).contains(&v) {
        return Err(format!("coordinate {v} is outside [0, 1]: labels must be normalised"));
    }
    Ok((v.clamp(0.0, 1.0), !(-ROUNDING_SLACK..=1.0 + ROUNDING_SLACK).contains(&v)))
}

pub(super) fn parse_class(token: &str, num_classes: Option<usize>) -> Result<u32, String> {
    let c = parse_number(token)?;
    if c < 0.0 || c.fract() != 0.0 {
        return Err(format!("class id must be a non-negative integer, got {c}"));
    }
    let limit = num_classes.unwrap_or(MAX_CLASSES);
    if c as usize >= limit {
        return Err(format!("class id {c} out of range for {limit} classes"));
    }
    Ok(c as u32)
}

type ParsedText<L> = (Vec<L>, Vec<String>);

/// Parses a label file line by line. `Err((line, message))` makes the whole file broken.
pub(super) fn parse_text<L: PartialEq>(
    text: &str,
    parse_line: impl Fn(&str) -> Result<TaskLine<L>, String>,
) -> Result<ParsedText<L>, (usize, String)> {
    let text = strip_bom(text);
    let (mut labels, mut warnings) = (Vec::with_capacity(estimate_label_lines(text)), Vec::new());
    let (mut clipped, mut empty) = (0usize, 0usize);
    for (i, line) in text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        match parse_line(line).map_err(|m| (i + 1, m))? {
            TaskLine::Empty => empty += 1,
            TaskLine::Label { label, clipped: moved } => {
                clipped += usize::from(moved);
                if labels.contains(&label) {
                    warnings.push(format!("line {}: duplicate label removed", i + 1));
                } else {
                    labels.push(label);
                }
            }
        }
    }
    if clipped > 0 {
        warnings.push(format!("{clipped} object(s) slightly outside the image were clipped"));
    }
    if empty > 0 {
        warnings.push(format!("{empty} zero-size object(s) dropped"));
    }
    Ok((labels, warnings))
}

/// Opens a YOLO-layout dataset (`data.yaml` or its folder). `layout_of` reads the task's own keys from the YAML
/// mapping, which is null for a folder without one.
pub(super) fn open_task<L: TaskLabel>(
    path: &Path,
    layout_of: impl FnOnce(&serde_yaml::Value, &str) -> Result<L::Layout>,
    parse_line: impl Fn(&str, Option<usize>, &L::Layout) -> Result<TaskLine<L>, String> + Sync,
) -> Result<LoadedTask<L>> {
    let scan = match detect(path, Format::Yolo)? {
        Source::Yaml(file) => yolo::scan_yaml(&file)?,
        Source::YoloDir(root) => yolo::scan_dir(&root),
        Source::Coco { .. } | Source::Voc { .. } => unreachable!("only YOLO layouts were asked for"),
    };
    let layout = layout_of(&scan.yaml, &crate::paths::shown(path))?;
    let yolo::YoloScan { root, names, mut splits, mut report, .. } = scan;
    let label_paths = yolo::LabelPaths::new(&root);
    let nc = names.as_ref().map(Vec::len);
    let mut read = |split: Split| {
        let images = splits.remove(&split).unwrap_or_default();
        let entries: Vec<_> = images
            .into_par_iter()
            .map(|image| {
                let label = label_paths.of(&image);
                read_entry(image, label, |line| parse_line(line, nc, &layout))
            })
            .collect();
        let mut kept = Vec::with_capacity(entries.len());
        for (entry, issues) in entries {
            for problem in issues {
                record_problem(&mut report, problem);
            }
            kept.extend(entry);
        }
        kept
    };
    let entries = Split::ALL.map(&mut read);
    let classes = names.unwrap_or_else(|| {
        let labels = entries.iter().flatten().flat_map(|e| &e.labels);
        default_names(labels.map(|l| l.class() as usize + 1).max().unwrap_or(0))
    });
    let [train, val, test] =
        entries.map(|entries| TaskFiles { classes: classes.clone(), layout: layout.clone(), entries });
    Ok(LoadedTask { root, classes, layout, train, val, test, report })
}

pub(super) type Problem = (IssueKind, PathBuf, String);

/// Maps a normalised `[x, y]` coordinate through `lb` into normalised output coordinates.
pub(super) fn map_norm_point(lb: &Letterbox, [x, y]: [f32; 2]) -> [f32; 2] {
    [
        (x * lb.orig[0] as f32 * lb.ratio[0] + lb.pad[0]) / lb.out[0] as f32,
        (y * lb.orig[1] as f32 * lb.ratio[1] + lb.pad[1]) / lb.out[1] as f32,
    ]
}

/// Records a skipped-image or warning problem on `report`, counting skipped broken-label images.
pub(super) fn record_problem(report: &mut LoadReport, (kind, file, message): Problem) {
    if kind == IssueKind::BrokenLabel {
        report.record_skipped_label_image();
    }
    report.push(kind, file, message);
}

/// Partitions parallel probe results into kept entries and recorded problems.
pub(super) fn collect_probed<T>(probed: Vec<Result<T, Problem>>, report: &mut LoadReport) -> Vec<T> {
    let mut entries = Vec::with_capacity(probed.len());
    for item in probed {
        match item {
            Ok(entry) => entries.push(entry),
            Err(problem) => record_problem(report, problem),
        }
    }
    entries
}

/// `(width, height)` of an image file, or why it is left out of the dataset.
pub(super) fn probe_entry(image: &Path) -> Result<(u32, u32), Problem> {
    probe_size(image).map_err(|e| {
        let missing =
            matches!(&e, DataError::Io { source, .. } if source.kind() == std::io::ErrorKind::NotFound);
        let kind = if missing { IssueKind::MissingImage } else { IssueKind::CorruptImage };
        (kind, image.to_path_buf(), e.to_string())
    })
}

fn read_entry<L: PartialEq>(
    image: PathBuf,
    label: PathBuf,
    parse_line: impl Fn(&str) -> Result<TaskLine<L>, String>,
) -> (Option<TaskEntry<L>>, Vec<Problem>) {
    let size = match probe_entry(&image) {
        Ok(size) => size,
        Err(problem) => return (None, vec![problem]),
    };
    if !label.is_file() {
        return (Some(TaskEntry { image, label: None, size, labels: Vec::new() }), Vec::new());
    }
    let parsed = read_string_guarded(&label)
        .map_err(|e| e.to_string())
        .and_then(|text| parse_text(&text, parse_line).map_err(|(line, m)| format!("line {line}: {m}")));
    match parsed {
        Ok((labels, warnings)) => {
            let issues = warnings.into_iter().map(|w| (IssueKind::LabelWarning, label.clone(), w)).collect();
            (Some(TaskEntry { image, label: Some(label), size, labels }), issues)
        }
        Err(message) => (None, vec![(IssueKind::BrokenLabel, label, message)]),
    }
}

/// Writes `count` samples as a YOLO-layout dataset into the empty or new folder `dir`: `images/{train,val}`,
/// `labels/{train,val}` and `data.yaml`, which also gets the lines of `yaml_extra`. The first `train` samples are the
/// training split.
pub(crate) fn write_task<L: TaskLabel>(
    dir: &Path,
    [train, count]: [usize; 2],
    format: ImageFormat,
    classes: &[String],
    header: &str,
    yaml_extra: &str,
    sample: impl Fn(usize) -> Result<TaskSample<L>> + Sync,
) -> Result<PathBuf> {
    let claim = crate::unfinished::claim(dir)?;
    for split in ["train", "val"] {
        for kind in ["images", "labels"] {
            mkdir(&dir.join(kind).join(split))?;
        }
    }
    (0..count).into_par_iter().try_for_each(|i| {
        let split = if i < train { "train" } else { "val" };
        let s = sample(i)?;
        let image = dir.join("images").join(split).join(format!("{i:06}.{}", format.extension()));
        write_image(&s.image, &image, format)?;
        let mut text = String::new();
        for l in &s.labels {
            l.write_line(&mut text);
            text.push('\n');
        }
        write_io(&dir.join("labels").join(split).join(format!("{i:06}.txt")), text)
    })?;
    let yaml = dir.join("data.yaml");
    let keys = format!("train: images/train\nval: images/val\n{yaml_extra}");
    write_io(&yaml, format_yolo_yaml(header, &keys, classes))?;
    claim.finish()?;
    Ok(yaml)
}

crate::data_structs! {
    /// An image that could not be read.
    [Eq] Unreadable {
        pub index: usize => "Its index in the dataset.",
        pub reason: String => "What went wrong.",
    }
}

/// A batch ready for the network.
#[derive(Clone, Debug)]
pub struct TaskBatch<L> {
    /// `[B, 3, imgsz, imgsz]` RGB values in `0..=1`.
    pub images: Vec<f32>,
    /// The shape of `images`.
    pub shape: [usize; 4],
    /// Per image, its labels normalised to the letterboxed input.
    pub labels: Vec<Vec<L>>,
    /// Per image, how it was fitted into the input. Maps predictions back to the original image.
    pub letterboxes: Vec<Letterbox>,
    /// Images that should be in this batch but could not be read. Others took their places.
    pub unreadable: Vec<Unreadable>,
}

/// The images of a batch as one planar buffer, its shape, what `place` made of each sample, and how each image was
/// fitted.
type Placed<T> = (Vec<f32>, [usize; 4], Vec<T>, Vec<Letterbox>);

/// Letterboxes the images of `samples` into one square batch. `place` moves the rest of a sample along.
pub(super) fn letterbox_all<S: Send, T: Send>(
    samples: Vec<S>,
    imgsz: u32,
    image: impl Fn(&S) -> &Image + Sync,
    place: impl Fn(S, &Letterbox) -> T + Sync,
) -> Result<Placed<T>> {
    if imgsz == 0 {
        bail_cfg!("imgsz must be positive");
    }
    if let Some(i) = samples.iter().map(&image).find(|i| i.width == 0 || i.height == 0) {
        bail_cfg!("cannot batch an empty image ({}x{})", i.width, i.height);
    }
    let side = imgsz as usize;
    let shape = [samples.len(), 3, side, side];
    let mut images = vec![0.0; shape.iter().product()];
    let placed: Vec<_> = samples
        .into_par_iter()
        .zip(images.par_chunks_mut(3 * side * side))
        .map(|(s, dst)| {
            let img = image(&s);
            let lb = Letterbox::compute(img.width, img.height, imgsz, imgsz, &LetterboxOptions::default());
            lb.apply_planar_f32(img, PAD_VALUE, 1.0 / 255.0, dst);
            (place(s, &lb), lb)
        })
        .collect();
    let (rest, letterboxes) = placed.into_iter().unzip();
    Ok((images, shape, rest, letterboxes))
}

/// Letterboxes samples into one square batch.
pub fn collate<L: TaskLabel>(samples: Vec<TaskSample<L>>, imgsz: u32) -> Result<TaskBatch<L>> {
    let place = |mut s: TaskSample<L>, lb: &Letterbox| {
        s.labels.iter_mut().for_each(|l| l.letterbox(lb));
        s.labels
    };
    let (images, shape, labels, letterboxes) = letterbox_all(samples, imgsz, |s| &s.image, place)?;
    Ok(TaskBatch { images, shape, labels, letterboxes, unreadable: Vec::new() })
}

crate::data_structs! {
    /// How [`epoch_batches`] orders and changes the samples of an epoch.
    @default @plain Clone, Copy, Debug, PartialEq TaskLoaderConfig {
        pub batch_size: usize = 16 => "Images per batch.",
        pub imgsz: u32 = 640 => "Square input size in pixels.",
        pub seed: u64 => "Seed of the shuffle and the flips.",
        pub shuffle: bool = true => "Whether to shuffle the images of each epoch.",
        pub flip_lr: f32 = 0.5 => "Probability of mirroring an image. Ignored for labels that cannot be mirrored.",
    }
}

/// Reads image `index` of `len`, or the next one that can be read, like the detection loader.
fn readable<S>(len: usize, index: usize, get: impl Fn(usize) -> Result<S>) -> Result<(S, Vec<Unreadable>)> {
    let mut unreadable = Vec::new();
    let mut last = DataError::OutOfRange { index, len };
    for index in (0..MAX_SUBSTITUTES.min(len)).map(|k| (index + k) % len) {
        match get(index) {
            Ok(sample) => return Ok((sample, unreadable)),
            Err(e) => {
                unreadable.push(Unreadable { index, reason: e.to_string() });
                last = e;
            }
        }
    }
    Err(last)
}

/// The samples of each batch of one epoch over `len` images that `get` reads and `flip` mirrors, and the images that
/// could not be read.
pub(super) fn epoch_samples<S: Send>(
    len: usize,
    get: impl Fn(usize) -> Result<S> + Sync,
    flip: impl Fn(&mut S) -> Result<()> + Sync,
    cfg: TaskLoaderConfig,
    epoch: usize,
) -> Result<impl ExactSizeIterator<Item = Result<(Vec<S>, Vec<Unreadable>)>>> {
    if cfg.batch_size == 0 || cfg.imgsz == 0 {
        bail_cfg!("batch_size and imgsz must be positive");
    }
    if !(0.0..=1.0).contains(&cfg.flip_lr) {
        bail_cfg!("flip_lr must be in [0, 1], got {}", cfg.flip_lr);
    }
    let mut order: Vec<usize> = (0..len).collect();
    if cfg.shuffle {
        Rng::derive(&[cfg.seed, epoch as u64]).shuffle(&mut order);
    }
    let starts: Vec<usize> = (0..len).step_by(cfg.batch_size).collect();
    Ok(starts.into_iter().map(move |start| {
        let picked = &order[start..(start + cfg.batch_size).min(len)];
        let samples = picked
            .par_iter()
            .map(|&i| {
                let (mut s, unreadable) = readable(len, i, &get)?;
                if Rng::derive(&[cfg.seed, epoch as u64, i as u64, 0xF11B]).chance(cfg.flip_lr) {
                    flip(&mut s)?;
                }
                Ok((s, unreadable))
            })
            .collect::<Result<Vec<_>>>()?;
        let (samples, unreadable): (Vec<_>, Vec<_>) = samples.into_iter().unzip();
        Ok((samples, unreadable.concat()))
    }))
}

/// The batches of one epoch. They depend on the seed and the epoch only. The last batch can be smaller. The next
/// readable image takes the place of one that cannot be read ([`TaskBatch::unreadable`]).
pub fn epoch_batches<'a, L: TaskLabel + 'a>(
    dataset: &'a dyn TaskDataset<L>,
    cfg: &TaskLoaderConfig,
    epoch: usize,
) -> Result<impl ExactSizeIterator<Item = Result<TaskBatch<L>>> + 'a> {
    let imgsz = cfg.imgsz;
    let flip = |s: &mut TaskSample<L>| match L::can_flip(dataset.layout()) {
        true => s.flip_horizontal(dataset.layout()),
        false => Ok(()),
    };
    let batches = epoch_samples(dataset.len(), |i| dataset.get(i), flip, *cfg, epoch)?;
    Ok(batches.map(move |batch| {
        let (samples, unreadable) = batch?;
        Ok(TaskBatch { unreadable, ..collate(samples, imgsz)? })
    }))
}
