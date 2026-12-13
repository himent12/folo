//! Dataset validation (`folo dataset check`): reports every label, image, and duplicate issue without modifying disk.

use crate::dataset::labels::{BoxKey, DEDUP_HASH_THRESHOLD, Line, LineError, box_key, parse_line, strip_bom};
use crate::dataset::{IssueKind, OpenOptions, Source, detect, open_with, yolo};
use crate::error::Result;
use crate::{Format, Split};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};

/// What kind of problem a [`CheckIssue`] is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckKind {
    /// Malformed label line or unreadable label file.
    BrokenLabel,
    /// Class id at or above class count (or not a non-negative integer).
    ClassOverflow,
    /// Box clearly outside `[0, 1]` or with negative size.
    OutOfRangeBox,
    /// Box slightly outside the image (within 0.01 tolerance); clipped by the loader.
    ClippedBox,
    /// Box with zero area inside the image; dropped by the loader.
    ZeroSizeBox,
    /// Duplicate box in one label file.
    DuplicateLabel,
    /// Unreadable or undecodable image file.
    CorruptImage,
    /// Missing image file or orphaned YOLO label file.
    MissingImage,
    /// Image with bytes identical to an earlier image.
    DuplicateImage,
    /// Image without boxes (background image). Informational.
    EmptyImage,
    /// Any other dataset-level issue (missing split path, declared/actual size mismatch, ...).
    Other,
}

impl CheckKind {
    /// The kind's snake_case name, as serialised.
    pub fn as_str(self) -> &'static str {
        use CheckKind::*;
        match self {
            BrokenLabel => "broken_label",
            ClassOverflow => "class_overflow",
            OutOfRangeBox => "out_of_range_box",
            ClippedBox => "clipped_box",
            ZeroSizeBox => "zero_size_box",
            DuplicateLabel => "duplicate_label",
            CorruptImage => "corrupt_image",
            MissingImage => "missing_image",
            DuplicateImage => "duplicate_image",
            EmptyImage => "empty_image",
            Other => "other",
        }
    }

    /// How serious this kind is.
    pub fn severity(self) -> Severity {
        use CheckKind::*;
        match self {
            BrokenLabel | ClassOverflow | OutOfRangeBox | CorruptImage | MissingImage => Severity::Error,
            ClippedBox | ZeroSizeBox | DuplicateLabel | DuplicateImage | Other => Severity::Warning,
            EmptyImage => Severity::Info,
        }
    }
}

/// How serious an issue is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Severity {
    /// The image is skipped by the loader.
    Error,
    /// Fixed up on load, or suspicious.
    Warning,
    /// Not a problem.
    Info,
}

/// One problem found by [`check`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CheckIssue {
    /// What is wrong.
    pub kind: CheckKind,
    /// The file it is in.
    pub file: PathBuf,
    /// 1-based line in `file`, for label-line problems.
    pub line: Option<usize>,
    /// Human-readable details.
    pub message: String,
    /// What a cleanup would do about it (`None` for infos).
    pub fix: Option<String>,
}

impl CheckIssue {
    fn new(
        kind: CheckKind,
        file: &Path,
        line: Option<usize>,
        message: impl Into<String>,
        fix: Option<String>,
    ) -> Self {
        CheckIssue { kind, file: file.to_path_buf(), line, message: message.into(), fix }
    }

    fn with_fix(kind: CheckKind, file: &Path, message: impl Into<String>, fix: impl Into<String>) -> Self {
        Self::new(kind, file, None, message, Some(fix.into()))
    }

    /// The issue's severity.
    pub fn severity(&self) -> Severity {
        self.kind.severity()
    }
}

/// Options for [`check`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CheckOptions {
    /// Format to read; `Auto` detects it.
    pub format: Format,
    /// Decode every image fully (default). Off reads only the header.
    pub decode: bool,
}

impl Default for CheckOptions {
    fn default() -> Self {
        CheckOptions { format: Format::Auto, decode: true }
    }
}

/// The result of [`check`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CheckReport {
    /// The format that was read.
    pub format: Format,
    /// Dataset root.
    pub root: PathBuf,
    /// Class names (empty when the dataset declares none).
    pub classes: Vec<String>,
    /// Images examined per split `[train, val, test]`.
    pub splits: [usize; 3],
    /// Every issue, grouped by image in dataset order, then YOLO orphan labels.
    pub issues: Vec<CheckIssue>,
}

impl CheckReport {
    /// Total images examined.
    pub fn images(&self) -> usize {
        self.splits.iter().sum()
    }

    /// Issues of a severity.
    pub fn count(&self, severity: Severity) -> usize {
        self.issues.iter().filter(|i| i.severity() == severity).count()
    }

    /// True when there are no errors and no warnings.
    pub fn is_clean(&self) -> bool {
        self.issues.iter().all(|i| i.severity() == Severity::Info)
    }

    /// Number of issues per kind, in kind order.
    pub fn counts(&self) -> BTreeMap<CheckKind, usize> {
        let mut m = BTreeMap::new();
        for i in &self.issues {
            *m.entry(i.kind).or_insert(0) += 1;
        }
        m
    }
}

/// Checks the dataset at `path` without modifying anything.
pub fn check(path: impl AsRef<Path>, opts: &CheckOptions) -> Result<CheckReport> {
    let path = path.as_ref();
    match detect(path, opts.format)? {
        Source::Yaml(yaml) => check_yolo(yolo::scan_yaml(&yaml)?, opts),
        Source::YoloDir(root) => check_yolo(yolo::scan_dir(&root), opts),
        Source::Coco { .. } => check_coco(path, opts),
        Source::Voc { .. } => check_voc(path, opts),
    }
}

struct ImageCheck {
    issues: Vec<CheckIssue>,
    hash: Option<(u128, u64)>,
    size: Option<(u32, u32)>,
}

fn check_yolo(scan: yolo::YoloScan, opts: &CheckOptions) -> Result<CheckReport> {
    let nc = scan.names.as_ref().map(Vec::len);
    let mut issues: Vec<CheckIssue> = scan.report.issues.iter().map(from_load_issue).collect();
    let mut splits = [0usize; 3];
    let images: Vec<(Split, &PathBuf)> = Split::ALL
        .into_iter()
        .flat_map(|s| scan.splits.get(&s).into_iter().flatten().map(move |p| (s, p)))
        .collect();
    for (s, _) in &images {
        splits[*s as usize] += 1;
    }
    let label_paths = yolo::LabelPaths::new(&scan.root);
    let results: Vec<ImageCheck> = images
        .par_iter()
        .map(|(_, image)| {
            let mut c = read_image_file(image, opts);
            let readable = c.hash.is_some();
            c.issues.extend(
                lint_label_file(image, &label_paths.of(image), nc)
                    .into_iter()
                    .filter(|i| readable || i.kind != CheckKind::EmptyImage),
            );
            c
        })
        .collect();
    merge(&mut issues, images.iter().map(|(s, p)| (*s, p.as_path())), results, &scan.root);
    issues.extend(orphan_labels(&scan));
    Ok(CheckReport {
        format: Format::Yolo,
        root: scan.root,
        classes: scan.names.unwrap_or_default(),
        splits,
        issues,
    })
}

/// Label files whose image is gone in a label folder paired with a separate image folder inside the dataset root.
fn orphan_labels(scan: &yolo::YoloScan) -> Vec<CheckIssue> {
    let fold = |s: &std::ffi::OsStr| s.to_string_lossy().to_lowercase();
    type Folder = (PathBuf, BTreeSet<PathBuf>, bool, HashSet<String>);
    let (mut pairs, mut real): (BTreeMap<PathBuf, Folder>, HashMap<PathBuf, Option<PathBuf>>) =
        (BTreeMap::new(), HashMap::new());
    let Ok(root) = std::fs::canonicalize(&scan.root) else { return Vec::new() };
    let label_paths = yolo::LabelPaths::new(&scan.root);
    for image in scan.splits.values().flatten() {
        let label = label_paths.of(image);
        let (dir, images) = (crate::paths::parent_dir(&label), crate::paths::parent_dir(image));
        let Some(key) = real
            .entry(dir.to_path_buf())
            .or_insert_with(|| std::fs::canonicalize(dir).ok().filter(|k| k.starts_with(&root)))
        else {
            continue;
        };
        let (_, folders, held, stems) = pairs
            .entry(key.clone())
            .or_insert_with(|| (dir.to_path_buf(), BTreeSet::new(), false, HashSet::new()));
        if dir != images {
            folders.insert(images.to_path_buf());
            *held = *held || image.is_file();
        }
        stems.extend(label.file_stem().map(fold));
    }
    let files = |dir: &Path| -> Vec<PathBuf> {
        if crate::guard::check(dir).is_err() {
            return Vec::new();
        }
        std::fs::read_dir(dir)
            .into_iter()
            .flatten()
            .filter_map(std::result::Result::ok)
            .filter(|e| e.file_type().is_ok_and(|t| !t.is_dir()))
            .map(|e| e.path())
            .collect()
    };
    let mut out = Vec::new();
    for (dir, folders, held, mut stems) in pairs.into_values() {
        if !held {
            continue;
        }
        let (labels, beside): (Vec<_>, Vec<_>) = files(&dir)
            .into_iter()
            .partition(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("txt")));
        for f in folders.iter().map(|f| files(f)).chain([beside]) {
            stems.extend(f.iter().filter_map(|p| p.file_stem()).map(fold));
        }
        let mut orphans: Vec<PathBuf> = labels
            .into_iter()
            .filter(|p| p.file_name().is_some_and(|n| !n.eq_ignore_ascii_case("classes.txt")))
            .filter(|p| p.file_stem().is_some_and(|s| !stems.contains(&fold(s))))
            .collect();
        orphans.sort();
        let images =
            folders.iter().map(|f| crate::paths::relative_to(f, &scan.root)).collect::<Vec<_>>().join(" or ");
        for label in orphans {
            let stem = label.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            out.push(CheckIssue::with_fix(
                CheckKind::MissingImage,
                &label,
                format!("no image named {stem} in {images}, so training ignores this label file"),
                format!(
                    "delete the label file, or put its image back in {images} (and in the split's image list, if it \
                     has one)"
                ),
            ));
        }
    }
    out
}

fn check_loaded(
    path: &Path,
    format: Format,
    run: impl for<'a> FnOnce(&[(Split, &'a crate::ImageEntry)], &mut Vec<CheckIssue>) -> Vec<ImageCheck>,
) -> Result<CheckReport> {
    let ds = open_with(path, &OpenOptions { format, verify_images: false })?;
    let mut issues: Vec<CheckIssue> = ds.report.issues.iter().map(from_load_issue).collect();
    let (mut splits, mut images) = ([0usize; 3], Vec::new());
    for s in Split::ALL {
        let entries = ds.split(s).entries();
        splits[s as usize] = entries.len();
        images.extend(entries.iter().map(|e| (s, e)));
    }
    let checks = run(&images, &mut issues);
    merge(&mut issues, images.iter().map(|(s, e)| (*s, e.image.as_path())), checks, &ds.root);
    Ok(CheckReport { format, root: ds.root, classes: ds.classes, splits, issues })
}

fn check_loaded_image<'a>(
    e: &'a crate::ImageEntry,
    opts: &CheckOptions,
    on_mismatch: impl FnOnce(&'a crate::ImageEntry, (u32, u32), (u32, u32), &mut Vec<CheckIssue>) -> Option<usize>,
) -> ImageCheck {
    let mut c = read_image_file(&e.image, opts);
    let mut effective_boxes = e.boxes.len();
    if let (Some(declared), Some(actual)) = (e.size, c.size)
        && declared != actual
        && let Some(n) = on_mismatch(e, declared, actual, &mut c.issues)
    {
        effective_boxes = n;
    }
    if effective_boxes == 0 && c.hash.is_some() {
        c.issues.push(CheckIssue::new(
            CheckKind::EmptyImage,
            &e.image,
            None,
            "no annotations (background image)",
            None,
        ));
    }
    c
}

fn check_coco(path: &Path, opts: &CheckOptions) -> Result<CheckReport> {
    check_loaded(path, Format::Coco, |images, _| {
        images
            .par_iter()
            .map(|(_, e)| {
                check_loaded_image(e, opts, |e, d, a, out| {
                    out.push(CheckIssue::with_fix(
                        CheckKind::Other,
                        &e.image,
                        format!("JSON says {}x{} but the image is {}x{}", d.0, d.1, a.0, a.1),
                        format!("set width {} and height {} in the JSON", a.0, a.1),
                    ));
                    None
                })
            })
            .collect()
    })
}

fn check_voc(path: &Path, opts: &CheckOptions) -> Result<CheckReport> {
    check_loaded(path, Format::Voc, |images, issues| {
        let stale: std::sync::Mutex<HashSet<&Path>> = std::sync::Mutex::new(HashSet::new());
        let checks: Vec<ImageCheck> = images
            .par_iter()
            .map(|(_, e)| {
                check_loaded_image(e, opts, |e, d, a, out| {
                    out.push(CheckIssue::with_fix(
                        CheckKind::Other,
                        &e.image,
                        format!("XML says {}x{} but the image is {}x{}", d.0, d.1, a.0, a.1),
                        format!("set <width>{}</width> and <height>{}</height> in the XML", a.0, a.1),
                    ));
                    let xml_path = e.label.as_deref()?;
                    let ann = crate::dataset::voc::read_and_parse_xml(xml_path).ok()?;
                    let (fw, fh) = (a.0 as f32, a.1 as f32);
                    let (mut kept, mut dropped) = (0usize, 0usize);
                    for obj in ann.objects {
                        let [x1, y1, x2, y2] =
                            crate::dataset::voc::voc_box_to_xyxy(obj.bbox, crate::VocCoordMode::default());
                        if x2.clamp(0.0, fw) <= x1.clamp(0.0, fw) || y2.clamp(0.0, fh) <= y1.clamp(0.0, fh) {
                            dropped += 1;
                        } else {
                            kept += 1;
                        }
                    }
                    if dropped > 0 {
                        out.push(CheckIssue::with_fix(
                            CheckKind::ZeroSizeBox,
                            xml_path,
                            format!("{dropped} zero-size box(es) dropped"),
                            "remove the degenerate annotation",
                        ));
                    }
                    stale.lock().unwrap_or_else(|p| p.into_inner()).insert(xml_path);
                    Some(kept)
                })
            })
            .collect();
        let stale = stale.into_inner().unwrap_or_else(|p| p.into_inner());
        if !stale.is_empty() {
            issues.retain(|i| !(i.kind == CheckKind::ZeroSizeBox && stale.contains(i.file.as_path())));
        }
        checks
    })
}

fn merge<'a>(
    issues: &mut Vec<CheckIssue>,
    paths: impl Iterator<Item = (Split, &'a Path)>,
    results: Vec<ImageCheck>,
    root: &Path,
) {
    let entries: Vec<(Split, &'a Path)> = paths.collect();
    let mut path_counts: HashMap<PathBuf, usize> = HashMap::with_capacity(entries.len());
    for &(_, p) in &entries {
        *path_counts.entry(crate::paths::normalize(p)).or_insert(0) += 1;
    }
    let mut seen: HashMap<(u128, u64), (Split, &'a Path)> = HashMap::new();
    for ((split, path), r) in entries.into_iter().zip(results) {
        issues.extend(r.issues);
        let Some(key) = r.hash else { continue };
        match seen.get(&key) {
            Some(&(first_split, first)) => {
                let rel_first = crate::paths::relative_to(first, root);
                let rel_this = crate::paths::relative_to(path, root);
                let shared = path_counts.get(&crate::paths::normalize(path)).copied().unwrap_or(0) > 1;
                let (message, fix) = match (first_split != split, shared) {
                    (true, true) => (
                        format!(
                            "split leakage ({split} shares a file with another entry; same bytes as {rel_first})"
                        ),
                        format!(
                            "remove {rel_this} from the {split} split list so it belongs to only one split"
                        ),
                    ),
                    (true, false) => (
                        format!(
                            "split leakage ({split} duplicates {first_split}): same bytes as {rel_first}"
                        ),
                        format!(
                            "remove this {split} copy (and its label file) to prevent {first_split}/{split} leakage; keep {rel_first}"
                        ),
                    ),
                    (false, true) => (
                        format!(
                            "duplicate entry in {split}: shares the same file as an earlier entry ({rel_this})"
                        ),
                        format!("remove the duplicate {rel_this} entry from the {split} split list"),
                    ),
                    (false, false) => (
                        format!("same bytes as {rel_first}"),
                        format!("remove this copy (and its label file); keep {rel_first}"),
                    ),
                };
                issues.push(CheckIssue::with_fix(CheckKind::DuplicateImage, path, message, fix));
            }
            None => {
                seen.insert(key, (split, path));
            }
        }
    }
}

fn from_load_issue(i: &crate::Issue) -> CheckIssue {
    let (kind, fix) = match i.kind {
        IssueKind::CorruptImage => (CheckKind::CorruptImage, "remove the image and its labels"),
        IssueKind::MissingImage => (CheckKind::MissingImage, "remove the entry that names the image"),
        IssueKind::BrokenLabel => (CheckKind::BrokenLabel, "fix or remove the broken annotation"),
        IssueKind::LabelWarning => (CheckKind::ZeroSizeBox, "remove the degenerate annotation"),
        IssueKind::Other => (CheckKind::Other, "correct data.yaml or the COCO JSON to match the files"),
    };
    CheckIssue::with_fix(kind, &i.path, i.message.clone(), fix)
}

fn read_image_file(image: &Path, opts: &CheckOptions) -> ImageCheck {
    let fail = |kind, msg: String, fix: &str| ImageCheck {
        issues: vec![CheckIssue::with_fix(kind, image, msg, fix)],
        hash: None,
        size: None,
    };
    let corrupt = |msg: String| fail(CheckKind::CorruptImage, msg, "remove the image and its label file");
    let bytes = match crate::guard::check(image).and_then(|_| std::fs::read(image)) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return fail(
                CheckKind::MissingImage,
                "image file not found".into(),
                "remove the entry that names the image",
            );
        }
        Err(e) => return corrupt(format!("cannot read: {e}")),
    };
    let size = if opts.decode {
        match crate::image::decode(&bytes) {
            Ok(_) if crate::image::jpeg_truncated(&bytes) => Err(format!(
                "truncated JPEG: the data ends before the end-of-image marker ({} bytes; it decodes with grey rows where the data is missing)",
                bytes.len()
            )),
            Ok(i) => Ok((i.width, i.height)),
            Err(crate::DataError::Image { message, .. }) => Err(format!("cannot decode: {message}")),
            Err(e) => Err(format!("cannot decode: {e}")),
        }
    } else {
        crate::image::header_reader(std::io::Cursor::new(&bytes))
            .with_guessed_format()
            .map_err(|e| e.to_string())
            .and_then(|r| r.into_dimensions().map_err(|e| e.to_string()))
            .and_then(|(w, h)| if w == 0 || h == 0 { Err("image has zero size".into()) } else { Ok((w, h)) })
            .map(
                |(w, h)| {
                    if crate::jpeg_exif_orientation(&bytes).is_some_and(|o| o >= 5) { (h, w) } else { (w, h) }
                },
            )
    };
    match size {
        Ok(size) => ImageCheck {
            issues: Vec::new(),
            hash: Some((crate::audit::hash128(&bytes), bytes.len() as u64)),
            size: Some(size),
        },
        Err(e) if opts.decode => corrupt(e),
        Err(e) => corrupt(format!("cannot decode: {}", e.trim())),
    }
}

fn lint_label_file(image: &Path, label: &Path, nc: Option<usize>) -> Vec<CheckIssue> {
    let broken = |msg: String| {
        vec![CheckIssue::with_fix(CheckKind::BrokenLabel, label, msg, "rewrite or delete the label file")]
    };
    let bytes = match crate::guard::check(label).and_then(|_| std::fs::read(label)) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return vec![CheckIssue::new(
                CheckKind::EmptyImage,
                image,
                None,
                "no label file (background image)",
                None,
            )];
        }
        Err(e) => return broken(format!("cannot read: {e}")),
    };
    let Ok(text) = std::str::from_utf8(&bytes) else { return broken("label file is not UTF-8 text".into()) };
    let (lint, boxes) = lint_labels(text, nc);
    let mut out: Vec<CheckIssue> = lint
        .into_iter()
        .map(|(kind, line, message, fix)| CheckIssue::new(kind, label, Some(line), message, Some(fix)))
        .collect();
    if boxes == 0 && out.is_empty() {
        out.push(CheckIssue::new(
            CheckKind::EmptyImage,
            image,
            None,
            "label file has no boxes (background image)",
            None,
        ));
    }
    out
}

type LineIssue = (CheckKind, usize, String, String);

fn lint_labels(text: &str, nc: Option<usize>) -> (Vec<LineIssue>, usize) {
    let text = strip_bom(text);
    let est = if text.is_empty() {
        0
    } else {
        (text.as_bytes().iter().filter(|&&b| b == b'\n').count() + 1).min(text.len() / 9 + 1)
    };
    let mut out = Vec::new();
    let mut kept: Vec<(crate::BBox, usize)> = Vec::with_capacity(est);
    let mut kept_map: Option<HashMap<BoxKey, usize>> = None;
    for (i, raw) in text.lines().enumerate() {
        let (ln, line) = (i + 1, raw.trim());
        if line.is_empty() {
            continue;
        }
        match parse_line(line, nc) {
            Err((e, msg)) => {
                let kind = match e {
                    LineError::Malformed => CheckKind::BrokenLabel,
                    LineError::ClassId => CheckKind::ClassOverflow,
                    LineError::OutOfRange => CheckKind::OutOfRangeBox,
                };
                out.push((
                    kind,
                    ln,
                    format!("{msg} (the loader skips this image)"),
                    format!("delete line {ln}"),
                ));
            }
            Ok(Line::Degenerate { .. }) => {
                out.push((
                    CheckKind::ZeroSizeBox,
                    ln,
                    "box has no area inside the image".into(),
                    format!("delete line {ln}"),
                ));
            }
            Ok(Line::Box { b, clipped }) => {
                if clipped {
                    out.push((
                        CheckKind::ClippedBox,
                        ln,
                        "box extends slightly past the image edge".into(),
                        format!("clip the box on line {ln} to the image"),
                    ));
                }
                let first_line = if let Some(map) = kept_map.as_mut() {
                    match map.entry(box_key(&b)) {
                        std::collections::hash_map::Entry::Occupied(e) => Some(*e.get()),
                        std::collections::hash_map::Entry::Vacant(e) => {
                            e.insert(ln);
                            kept.push((b, ln));
                            None
                        }
                    }
                } else if let Some((_, first)) = kept.iter().find(|(k, _)| *k == b) {
                    Some(*first)
                } else {
                    kept.push((b, ln));
                    if kept.len() >= DEDUP_HASH_THRESHOLD {
                        kept_map = Some(kept.iter().map(|&(kb, kln)| (box_key(&kb), kln)).collect());
                    }
                    None
                };
                if let Some(first) = first_line {
                    out.push((
                        CheckKind::DuplicateLabel,
                        ln,
                        format!("same box as line {first}"),
                        format!("delete line {ln}"),
                    ));
                }
            }
        }
    }
    (out, kept.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audit::hash128;

    #[test]
    fn a_description_problem_says_what_to_edit() {
        let i = crate::Issue { kind: IssueKind::Other, path: "data.yaml".into(), message: "x".into() };
        assert_eq!(
            from_load_issue(&i).fix.as_deref(),
            Some("correct data.yaml or the COCO JSON to match the files")
        );
    }

    #[test]
    fn line_lint() {
        let text = "0 0.5 0.5 0.2 0.2\n0 0.5 0.5 0.2 0.2\n3 0.5 0.5 0.1 0.1\n0 50 50 10 10\nx\n\n0 0.5 0.5 0 0.1\n\
                    0 0.995 0.5 0.02 0.1\n";
        let (issues, boxes) = lint_labels(text, Some(2));
        assert_eq!(boxes, 2);
        let kinds: Vec<(CheckKind, usize)> = issues.into_iter().map(|(k, l, ..)| (k, l)).collect();
        assert_eq!(
            kinds,
            vec![
                (CheckKind::DuplicateLabel, 2),
                (CheckKind::ClassOverflow, 3),
                (CheckKind::OutOfRangeBox, 4),
                (CheckKind::BrokenLabel, 5),
                (CheckKind::ZeroSizeBox, 7),
                (CheckKind::ClippedBox, 8),
            ]
        );
        assert_eq!(lint_labels("0 0.5 0.5 0.2 0.2\n1 0.1 0.1 0.3 0.1 0.3 0.3\n", Some(2)), (vec![], 2));
        assert_ne!(hash128(b"abc"), hash128(b"abd"));
        assert_eq!(hash128(b"same bytes here!"), hash128(b"same bytes here!"));
    }
}
