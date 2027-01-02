//! YOLO format: `data.yaml`, `images/` + `labels/`.

use super::labels::{MAX_CLASSES, strip_bom};
use super::{
    Candidate, Format, IssueKind, LabelSource, LoadReport, LoadedDataset, OpenOptions, Split, build_entries,
    default_names, files_with_ext, read_classes_file,
};
use crate::error::{DataError, Result, read_string_guarded};
use crate::image::is_image_path;
use crate::world::bail_fmt;
use rayon::prelude::*;
use serde_yaml::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ffi::OsStr;
use std::path::{Component, Path, PathBuf};

/// Replaces the last `images` directory component of `image` with `folder` and sets the extension to `ext`.
/// Returns `None` if `image` has no `images` directory component.
pub(super) fn sibling_path_for(image: &Path, folder: &Path, ext: &str) -> Option<PathBuf> {
    let parts: Vec<_> = image.components().collect();
    let at =
        parts[..parts.len().checked_sub(1)?].iter().rposition(|c| c.as_os_str() == OsStr::new("images"))?;
    let mut out: PathBuf = parts[..at].iter().collect();
    out.push(folder);
    out.extend(&parts[at + 1..]);
    out.set_extension(ext);
    Some(out)
}

/// The YOLO label path for an image: the last `images` directory component becomes `labels` and the extension
/// becomes `.txt` (`ds/images/train/a.jpg` → `ds/labels/train/a.txt`). Without an `images` component the label sits
/// next to the image.
pub fn label_path_for(image: &Path) -> PathBuf {
    let comps: Vec<_> = image.components().collect();
    let replace = comps
        .iter()
        .rposition(|c| c.as_os_str() == OsStr::new("images"))
        .filter(|&pos| pos + 1 < comps.len());
    let mut out = PathBuf::with_capacity(image.as_os_str().len() + 8);
    for (i, c) in comps.into_iter().enumerate() {
        out.push(if Some(i) == replace { OsStr::new("labels") } else { c.as_os_str() });
    }
    out.set_extension("txt");
    out
}

pub(crate) struct LabelPaths {
    root: PathBuf,
    mirror: Option<PathBuf>,
    beside: bool,
}

impl LabelPaths {
    pub(crate) fn new(root: &Path) -> Self {
        let spelled = Path::new(".").join(root);
        let full = std::path::absolute(&spelled).unwrap_or_else(|_| spelled.clone());
        let comps: Vec<Component> = full.components().collect();
        let mirror = comps.iter().rposition(|c| c.as_os_str() == OsStr::new("images")).map(|i| {
            let mut m: PathBuf = comps[..i].iter().collect();
            m.push("labels");
            m.extend(&comps[i + 1..]);
            m
        });
        let beside = mirror.as_ref().is_some_and(|m| !m.is_dir());
        LabelPaths { root: crate::paths::normalize(&spelled), mirror, beside }
    }

    pub(crate) fn of(&self, image: &Path) -> PathBuf {
        let beside = self.beside
            && crate::paths::normalize(&Path::new(".").join(image))
                .strip_prefix(&self.root)
                .is_ok_and(|below| !below.components().any(|c| c.as_os_str() == OsStr::new("images")));
        if beside { image.with_extension("txt") } else { label_path_for(image) }
    }

    /// [`Self::of`] for a run of images, which are mostly in the same folder as the one before.
    pub(crate) fn run(&self) -> LabelRun<'_> {
        LabelRun { paths: self, image_dir: PathBuf::new(), label_dir: None }
    }
}

pub(crate) struct LabelRun<'a> {
    paths: &'a LabelPaths,
    image_dir: PathBuf,
    /// The label folder of the images in `image_dir`; `None` before the first image.
    label_dir: Option<PathBuf>,
}

impl LabelRun<'_> {
    /// The label path of `image`, and whether the image's folder differs from the one before.
    pub(crate) fn next(&mut self, image: &Path) -> (PathBuf, bool) {
        // Only a file called `images` has a label path that does not follow from its folder's.
        let parts = image.parent().zip(image.file_name()).filter(|(_, n)| *n != OsStr::new("images"));
        let Some((dir, name)) = parts.filter(|_| !self.paths.beside) else {
            self.label_dir = None;
            return (self.paths.of(image), true);
        };
        if let Some(labels) =
            self.label_dir.as_ref().filter(|_| dir.as_os_str() == self.image_dir.as_os_str())
        {
            let mut label = PathBuf::with_capacity(labels.as_os_str().len() + name.len() + 5);
            label.push(labels);
            label.push(name);
            label.set_extension("txt");
            return (label, false);
        }
        let label = label_path_for(image);
        self.image_dir = dir.to_path_buf();
        self.label_dir = label.parent().map(Path::to_path_buf);
        (label, true)
    }
}

pub(crate) fn find_yaml(dir: &Path) -> Option<PathBuf> {
    ["data.yaml", "data.yml", "dataset.yaml", "dataset.yml"]
        .into_iter()
        .map(|n| dir.join(n))
        .find(|p| p.is_file())
        .or_else(|| {
            files_with_ext(dir, &["yaml", "yml"]).into_iter().find(|p| {
                crate::guard::check(p)
                    .and_then(|_| std::fs::read_to_string(p))
                    .ok()
                    .and_then(|t| serde_yaml::from_str::<Value>(strip_bom(&t)).ok())
                    .is_some_and(|v| v.get("train").is_some())
            })
        })
}

pub(crate) fn looks_like_yolo_dir(dir: &Path) -> bool {
    (dir.join("images").is_dir() && dir.join("labels").is_dir())
        || ["train", "valid", "val"].iter().any(|s| dir.join(s).join("images").is_dir())
}

pub(crate) struct YoloScan {
    pub root: PathBuf,
    pub names: Option<Vec<String>>,
    pub splits: BTreeMap<Split, Vec<PathBuf>>,
    pub report: LoadReport,
    pub sources: Vec<PathBuf>,
    /// Parsed top-level YAML document (`Value::Null` for directory scans).
    pub yaml: Value,
}

pub(crate) fn scan_yaml(yaml: &Path) -> Result<YoloScan> {
    let text = read_string_guarded(yaml)?;
    let shown = crate::paths::shown(yaml);
    let v: Value = serde_yaml::from_str(strip_bom(&text))
        .map_err(|e| DataError::Format(format!("{shown}: invalid YAML: {e}")))?;
    scan_yaml_value(yaml, v)
}

pub(crate) fn scan_yaml_value(yaml: &Path, v: Value) -> Result<YoloScan> {
    let shown = crate::paths::shown(yaml);
    if !v.is_mapping() {
        bail_fmt!("{shown}: expected a mapping at the top level");
    }
    let yaml_dir = crate::paths::parent_dir(yaml).to_path_buf();
    let (mut report, mut deps) = (LoadReport::default(), vec![yaml.to_path_buf()]);
    let root = match v.get("path").and_then(scalar_string) {
        Some(p) if !p.is_empty() => {
            let p = PathBuf::from(p);
            let cand = if p.is_absolute() { p } else { yaml_dir.join(p) };
            if cand.is_dir() {
                cand
            } else {
                report.push(
                    IssueKind::Other,
                    yaml,
                    format!(
                        "`path` {} does not exist; using the YAML's directory",
                        crate::paths::shown(&cand)
                    ),
                );
                deps.push(cand);
                yaml_dir.clone()
            }
        }
        _ => yaml_dir.clone(),
    };
    crate::unfinished::check(&root)?;
    let names = parse_names(&v, yaml)?;
    let mut splits: BTreeMap<Split, Vec<PathBuf>> = BTreeMap::new();
    let mut found: Vec<(Split, std::result::Result<PathBuf, String>)> = Vec::new();
    for (split, keys) in
        [(Split::Train, &["train"][..]), (Split::Val, &["val", "valid"][..]), (Split::Test, &["test"][..])]
    {
        let Some(val) = keys.iter().find_map(|k| v.get(*k)) else { continue };
        let sources: Vec<String> = match val {
            Value::Null => Vec::new(),
            Value::Sequence(seq) => seq.iter().filter_map(scalar_string).collect(),
            other => scalar_string(other).into_iter().collect(),
        };
        splits.insert(split, Vec::new());
        found.extend(
            sources
                .into_iter()
                .filter(|s| !s.is_empty())
                .map(|src| (split, resolve(&root, &yaml_dir, &src).ok_or(src))),
        );
    }
    let walked = collect_all(found.iter().map(|(_, src)| src.as_deref().ok()).collect(), &root);
    for ((split, src), (images, walk)) in found.into_iter().zip(walked) {
        report.issues.extend(walk.issues);
        splits.entry(split).or_default().extend(images);
        match src {
            Ok(p) => deps.push(p),
            Err(src) => {
                report.push(IssueKind::Other, yaml, format!("{split} path {src:?} does not exist"));
                deps.push(root.join(&src));
            }
        }
    }
    if splits.is_empty() && looks_like_yolo_dir(&root) {
        let mut scan = scan_dir(&root);
        scan.names = names.or(scan.names);
        report.issues.append(&mut scan.report.issues);
        scan.report = report;
        scan.sources.extend(deps);
        scan.yaml = v;
        return Ok(scan);
    }
    if splits.get(&Split::Train).is_none_or(Vec::is_empty)
        && splits.get(&Split::Val).is_none_or(Vec::is_empty)
    {
        let why = report
            .issues
            .iter()
            .find(|i| i.message.contains(crate::guard::DENIED))
            .map(|i| format!(" ({})", i.message));
        bail_fmt!("{shown}: no train or val images found{}", why.unwrap_or_default());
    }
    Ok(YoloScan { root, names, splits, report, sources: deps, yaml: v })
}

pub(crate) fn scan_dir(root: &Path) -> YoloScan {
    let (mut report, mut splits, images) =
        (LoadReport::default(), BTreeMap::<Split, Vec<PathBuf>>::new(), root.join("images"));
    let mut dirs: Vec<(Split, PathBuf)> =
        [(Split::Train, "train"), (Split::Val, "val"), (Split::Val, "valid"), (Split::Test, "test")]
            .into_iter()
            .flat_map(|(split, name)| [(split, images.join(name)), (split, root.join(name).join("images"))])
            .filter(|(_, dir)| dir.is_dir())
            .collect();
    if dirs.is_empty() && images.is_dir() {
        dirs.push((Split::Train, images));
    }
    let walked = collect_all(dirs.iter().map(|(_, dir)| Some(dir.as_path())).collect(), root);
    for ((split, _), (images, walk)) in dirs.into_iter().zip(walked) {
        report.issues.extend(walk.issues);
        splits.entry(split).or_default().extend(images);
    }
    let names = ["classes.txt", "labels/classes.txt"]
        .into_iter()
        .map(|n| root.join(n))
        .find(|p| p.is_file())
        .and_then(|p| read_classes_file(&p, &mut report, false));
    YoloScan {
        root: root.to_path_buf(),
        names,
        splits,
        report,
        sources: vec![root.to_path_buf()],
        yaml: Value::Null,
    }
}

pub(crate) fn finish(scan: YoloScan, opts: &OpenOptions, wanted: &[Split]) -> Result<LoadedDataset> {
    let YoloScan { root, names, mut splits, mut report, sources, .. } = scan;
    let mut sidecar = super::soft_scores::SoftScoresSidecar::load(&root)?;
    if let Some(sc) = sidecar.as_mut() {
        // Compute ambiguous basenames across ALL scanned splits before filtering to `wanted`,
        // so `open_splits(&[Split::Val])` still catches cross-split basename collisions.
        let (mut seen, mut ambiguous) = (HashMap::<String, PathBuf>::new(), HashSet::<String>::new());
        for image in splits.values().flatten() {
            if let Some(name) = image.file_name().and_then(|n| n.to_str()) {
                let lex = crate::paths::lexical(image);
                match seen.entry(name.to_string()) {
                    std::collections::hash_map::Entry::Vacant(e) => {
                        e.insert(lex);
                    }
                    std::collections::hash_map::Entry::Occupied(e) if *e.get() != lex => {
                        ambiguous.insert(name.to_string());
                    }
                    std::collections::hash_map::Entry::Occupied(_) => {}
                }
            }
        }
        sc.set_ambiguous_names(ambiguous);
    }
    if names.is_some() {
        splits.retain(|s, _| wanted.contains(s));
    }
    let nc = names.as_ref().map(Vec::len);
    let mut deps: BTreeSet<PathBuf> = sources.into_iter().collect();
    let labels = LabelPaths::new(&root);
    deps.extend(labels.mirror.clone());
    if let Some(sc) = &sidecar {
        deps.insert(sc.path().to_path_buf());
    }
    let soft_ctx = sidecar.as_ref().map(|sc| (root.as_path(), sc));
    let mut built: BTreeMap<Split, Vec<super::ImageEntry>> = BTreeMap::new();
    // Without names, every split is read for its classes, but the report is only about the asked ones.
    let mut unasked = LoadReport::default();
    for (split, images) in splits {
        let mut candidates = Vec::with_capacity(images.len());
        let mut run = labels.run();
        for image in images {
            let (label, new_folder) = run.next(&image);
            if new_folder {
                for dir in [crate::paths::parent_dir(&image), crate::paths::parent_dir(&label)] {
                    if !deps.contains(dir) {
                        deps.insert(dir.to_path_buf());
                    }
                }
            }
            candidates.push(Candidate { image, labels: LabelSource::Yolo(label) });
        }
        let report = if wanted.contains(&split) { &mut report } else { &mut unasked };
        built.insert(split, build_entries(candidates, nc, opts, soft_ctx, report)?);
    }
    let classes = names.unwrap_or_else(|| {
        default_names(
            built
                .values()
                .flatten()
                .flat_map(|e| e.boxes.iter().map(|b| b.class as usize + 1))
                .max()
                .unwrap_or(0),
        )
    });
    Ok(LoadedDataset::from_split_map(Format::Yolo, root, classes, built, report, deps.into_iter().collect()))
}

fn scalar_string(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        Value::Bool(b) => Some(b.to_string()),
        _ => None,
    }
}

fn parse_names(v: &Value, yaml: &Path) -> Result<Option<Vec<String>>> {
    let shown = || crate::paths::shown(yaml);
    let nc = v.get("nc").and_then(Value::as_u64).map(|n| n as usize);
    if let Some(c) = nc.filter(|&n| n > MAX_CLASSES) {
        bail_fmt!("{}: nc {c} is implausibly large", shown());
    }
    let names = match v.get("names") {
        Some(Value::Sequence(seq)) => {
            Some(seq.iter().map(|x| scalar_string(x).unwrap_or_default()).collect::<Vec<_>>())
        }
        Some(Value::Mapping(map)) => {
            let mut by_id = BTreeMap::new();
            for (k, name) in map {
                let id = k.as_u64().or_else(|| k.as_str().and_then(|s| s.trim().parse().ok())).ok_or_else(
                    || DataError::Format(format!("{}: names key {k:?} is not a class id", shown())),
                )?;
                if id as usize >= MAX_CLASSES {
                    bail_fmt!("{}: class id {id} is implausibly large", shown());
                }
                by_id.insert(id as usize, scalar_string(name).unwrap_or_default());
            }
            let n = by_id.keys().next_back().map_or(0, |m| m + 1);
            Some((0..n).map(|i| by_id.remove(&i).unwrap_or_else(|| format!("class{i}"))).collect())
        }
        Some(Value::Null) | None => None,
        Some(other) => bail_fmt!("{}: `names` must be a list or a map, got {other:?}", shown()),
    };
    match (names, nc) {
        (Some(n), Some(c)) if n.len() != c => {
            bail_fmt!("{}: `nc` is {c} but `names` has {} entries", shown(), n.len())
        }
        (Some(n), _) => Ok(Some(n)),
        (None, Some(c)) => Ok(Some(default_names(c))),
        (None, None) => Ok(None),
    }
}

fn resolve(root: &Path, yaml_dir: &Path, src: &str) -> Option<PathBuf> {
    let p = Path::new(src);
    if p.is_absolute() {
        return p.exists().then(|| p.to_path_buf());
    }
    let stripped: PathBuf =
        p.components().skip_while(|c| matches!(c, Component::ParentDir | Component::CurDir)).collect();
    [root.join(p), yaml_dir.join(p), root.join(&stripped), yaml_dir.join(&stripped)]
        .into_iter()
        .find(|c| c.exists())
}

/// [`collect_images`] of each source, several at a time, with the problems found (nothing for `None`).
fn collect_all(sources: Vec<Option<&Path>>, root: &Path) -> Vec<(Vec<PathBuf>, LoadReport)> {
    let collect = |src: Option<&Path>| {
        let (mut images, mut report) = (Vec::new(), LoadReport::default());
        if let Some(src) = src {
            collect_images(src, root, &mut images, &mut report);
        }
        (images, report)
    };
    sources.into_par_iter().map(collect).collect()
}

fn collect_images(src: &Path, root: &Path, out: &mut Vec<PathBuf>, report: &mut LoadReport) {
    if let Err(e) = crate::guard::check(src) {
        report.push(IssueKind::Other, src, format!("cannot read image source: {e}"));
        return;
    }
    if src.is_dir() {
        let mut denied = Vec::new();
        let files: Vec<_> = walkdir::WalkDir::new(src)
            .follow_links(true)
            .into_iter()
            .filter_entry(|e| {
                !e.file_type().is_dir()
                    || crate::guard::check(e.path())
                        .map_err(|err| denied.push((e.path().to_path_buf(), err)))
                        .is_ok()
            })
            .filter_map(std::result::Result::ok)
            .filter(|e| e.file_type().is_file() && is_image_path(e.path()))
            .collect();
        denied
            .into_iter()
            .for_each(|(dir, err)| report.push(IssueKind::Other, dir, format!("cannot read folder: {err}")));
        let mut found = Vec::new();
        for e in files {
            match crate::guard::check(e.path()) {
                Ok(()) => found.push(e.into_path()),
                Err(err) => report.push(IssueKind::Other, e.path(), format!("cannot read image: {err}")),
            }
        }
        super::files::sort_below(src, &mut found);
        out.extend(found);
    } else if src.extension().is_some_and(|e| e.eq_ignore_ascii_case("txt")) {
        let text = match super::file_log::read_text(src) {
            Ok(t) => t,
            Err(e) => return report.push(IssueKind::Other, src, format!("cannot read image list: {e}")),
        };
        let (parent, body) = (crate::paths::parent_dir(src), strip_bom(&text));
        out.reserve((body.as_bytes().iter().filter(|&&b| b == b'\n').count() + 1).min(body.len() / 4 + 1));
        for line in body.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
            let p = Path::new(line);
            out.push(if p.is_absolute() {
                p.to_path_buf()
            } else if let Some(rest) = line.strip_prefix("./") {
                parent.join(rest)
            } else {
                let joined = root.join(p);
                if joined.exists() { joined } else { parent.join(p) }
            });
        }
    } else if is_image_path(src) {
        out.push(src.to_path_buf());
    } else {
        report.push(IssueKind::Other, src, "not a directory, .txt image list or image");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn label_paths_and_non_utf8_classes_txt() {
        assert_eq!(
            label_path_for(Path::new("ds/images/train/a.jpg")),
            PathBuf::from("ds/labels/train/a.txt")
        );
        assert_eq!(
            label_path_for(Path::new("x/images/ds/images/v/b.PNG")),
            PathBuf::from("x/images/ds/labels/v/b.txt")
        );
        assert_eq!(label_path_for(Path::new("flat/c.jpeg")), PathBuf::from("flat/c.txt"));
        assert_eq!(
            label_path_for(Path::new("ds/images/train/images")),
            PathBuf::from("ds/images/train/images.txt")
        );

        let dir = folo_test_support::TestDir::new("yolo-bad-classes-txt");
        std::fs::create_dir_all(dir.join("images")).unwrap();
        std::fs::create_dir_all(dir.join("labels")).unwrap();
        std::fs::write(dir.join("classes.txt"), [0xff, 0xfe, 0x00]).unwrap();
        let scan = scan_dir(dir.path());
        assert!(scan.names.is_none() && scan.report.issues.is_empty());
    }
}
