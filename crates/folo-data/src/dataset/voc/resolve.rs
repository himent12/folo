//! Pascal VOC layout detection, `ImageSets/Main` split scanning, and guarded image path resolution.

use super::super::labels::strip_bom;
use super::super::{IssueKind, LoadReport, Split, files_with_ext, guarded_is_dir, guarded_is_file};
use crate::image::IMAGE_EXTENSIONS;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Component, Path, PathBuf};

#[derive(Clone, Debug)]
pub(crate) enum VocItem {
    Xml(PathBuf),
    StemOnly { exact_stem: PathBuf, stripped_stem: Option<PathBuf>, raw: String, split_file: PathBuf },
}

pub(crate) struct VocScan {
    pub root: PathBuf,
    pub splits: BTreeMap<Split, Vec<VocItem>>,
    pub sources: BTreeSet<PathBuf>,
    pub report: LoadReport,
}

fn first_guarded_dir(dir: &Path, names: &[&str]) -> Option<PathBuf> {
    names.iter().map(|n| dir.join(n)).find(|p| guarded_is_dir(p))
}

fn find_annotations_dir(dir: &Path) -> Option<PathBuf> {
    first_guarded_dir(dir, &["Annotations", "annotations"])
}

fn has_xml_files(dir: &Path) -> bool {
    let Ok(rd) = crate::guard::check(dir).and_then(|_| std::fs::read_dir(dir)) else { return false };
    rd.filter_map(|e| e.ok().map(|e| e.path()))
        .any(|p| p.is_file() && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("xml")))
}

fn has_voc_xml_files(dir: &Path) -> bool {
    files_with_ext(dir, &["xml"]).into_iter().take(8).any(|p| looks_like_voc_xml(&p))
}

fn looks_like_voc_xml(p: &Path) -> bool {
    use std::io::Read;
    let Ok(f) = crate::guard::check(p).and_then(|_| std::fs::File::open(p)) else { return false };
    let mut head = Vec::with_capacity(4096);
    f.take(4096).read_to_end(&mut head).is_ok() && String::from_utf8_lossy(&head).contains("<annotation")
}

/// Whether `dir` looks like a Pascal VOC dataset directory without reading every annotation.
pub(crate) fn looks_like_voc_dir(dir: &Path, require_voc_root: bool) -> bool {
    let check_ann = |ann: &Path| if require_voc_root { has_voc_xml_files(ann) } else { has_xml_files(ann) };
    if find_annotations_dir(dir).is_some_and(|ann| check_ann(&ann)) {
        return true;
    }
    for sub in ["train", "val", "valid", "test"] {
        let sub_dir = dir.join(sub);
        if guarded_is_dir(&sub_dir)
            && (find_annotations_dir(&sub_dir).is_some_and(|ann| check_ann(&ann))
                || has_voc_xml_files(&sub_dir))
        {
            return true;
        }
    }
    has_voc_xml_files(dir)
}

/// Discovers splits and annotation files in a VOC dataset.
pub(crate) fn scan_voc(root: &Path, single_xml: Option<&Path>) -> VocScan {
    let mut report = LoadReport::default();
    let mut splits: BTreeMap<Split, Vec<VocItem>> = BTreeMap::new();
    let mut sources: BTreeSet<PathBuf> = BTreeSet::from([root.to_path_buf()]);

    if let Some(xml_path) = single_xml {
        sources.insert(xml_path.to_path_buf());
        sources.insert(crate::paths::parent_dir(xml_path).to_path_buf());
        splits.insert(guess_split_from_parent(xml_path), vec![VocItem::Xml(xml_path.to_path_buf())]);
        return VocScan { root: root.to_path_buf(), splits, sources, report };
    }

    let ann_dir = find_annotations_dir(root);
    if let Some(ref d) = ann_dir {
        sources.insert(d.clone());
    }

    // 1. Classic Pascal VOC `ImageSets/Main/{train,val,trainval,test}.txt`
    if let Some(main_dir) =
        first_guarded_dir(root, &["ImageSets/Main", "imagesets/main", "ImageSets/main", "imagesets/Main"])
    {
        let (mut split_files, mut has_tv) = (Vec::new(), false);
        for (split, name) in [(Split::Train, "train.txt"), (Split::Val, "val.txt")] {
            let p = main_dir.join(name);
            if guarded_is_file(&p) {
                has_tv = true;
                split_files.push((split, p));
            }
        }
        for (cond, split, name) in [(!has_tv, Split::Train, "trainval.txt"), (true, Split::Test, "test.txt")]
        {
            let p = main_dir.join(name);
            if cond && guarded_is_file(&p) {
                split_files.push((split, p));
            }
        }

        if !split_files.is_empty() {
            sources.insert(main_dir);
            let xml_index = build_xml_stem_index(ann_dir.as_deref().unwrap_or(root));
            for (split, txt) in split_files {
                sources.insert(txt.clone());
                let items = read_imageset_file(&txt, &xml_index, &mut report);
                splits.entry(split).or_default().extend(items);
            }
            return VocScan { root: root.to_path_buf(), splits, sources, report };
        }
    }

    // 2. Split subdirectories (`train/`, `val/`, `valid/`, `test/`).
    let mut found_split_dirs = false;
    for (split, name) in
        [(Split::Train, "train"), (Split::Val, "val"), (Split::Val, "valid"), (Split::Test, "test")]
    {
        let sub = root.join(name);
        if !guarded_is_dir(&sub) {
            continue;
        }
        let xmls = if let Some(sub_ann) = find_annotations_dir(&sub) {
            sources.insert(sub_ann.clone());
            files_with_ext(&sub_ann, &["xml"])
        } else {
            files_with_ext(&sub, &["xml"])
        };
        if !xmls.is_empty() {
            found_split_dirs = true;
            sources.insert(sub);
            splits.entry(split).or_default().extend(xmls.into_iter().map(VocItem::Xml));
        }
    }
    if found_split_dirs {
        return VocScan { root: root.to_path_buf(), splits, sources, report };
    }

    // 3. Flat `Annotations/*.xml` or root `*.xml` -> `Split::Train`.
    let xmls = files_with_ext(ann_dir.as_deref().unwrap_or(root), &["xml"]);
    if !xmls.is_empty() {
        splits.insert(Split::Train, xmls.into_iter().map(VocItem::Xml).collect());
    }
    VocScan { root: root.to_path_buf(), splits, sources, report }
}

fn guess_split_from_parent(xml_path: &Path) -> Split {
    let parent = crate::paths::parent_dir(xml_path);
    let check_dir = if parent.file_name().is_some_and(|n| n.eq_ignore_ascii_case("annotations")) {
        crate::paths::parent_dir(parent)
    } else {
        parent
    };
    match check_dir.file_name().and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase().as_str() {
        "val" | "valid" | "validation" => Split::Val,
        "test" => Split::Test,
        _ => Split::Train,
    }
}

fn build_xml_stem_index(dir: &Path) -> HashMap<String, PathBuf> {
    let mut map = HashMap::new();
    for p in files_with_ext(dir, &["xml"]) {
        if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
            map.entry(stem.to_string()).or_insert(p);
        }
    }
    map
}

fn read_imageset_file(
    txt: &Path,
    xml_index: &HashMap<String, PathBuf>,
    report: &mut LoadReport,
) -> Vec<VocItem> {
    let text = match crate::guard::check(txt).and_then(|_| std::fs::read_to_string(txt)) {
        Ok(t) => t,
        Err(e) => {
            report.push(IssueKind::Other, txt, format!("cannot read ImageSets split file: {e}"));
            return Vec::new();
        }
    };
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let push_xml = |key: &str, seen: &mut HashSet<String>, out: &mut Vec<VocItem>| -> bool {
        if let Some(xml_path) = xml_index.get(key) {
            if seen.insert(key.to_string()) {
                out.push(VocItem::Xml(xml_path.clone()));
            }
            true
        } else {
            false
        }
    };
    for line in strip_bom(&text).lines().map(str::trim).filter(|l| !l.is_empty()) {
        if push_xml(line, &mut seen, &mut out) || line.starts_with('#') {
            continue;
        }
        let candidate = strip_trailing_voc_flag(line);
        if push_xml(candidate, &mut seen, &mut out) {
            continue;
        }
        let Some(exact_stem) = safe_relative_subpath(candidate) else {
            report.push(
                IssueKind::Other,
                txt,
                format!("ignoring unsafe image ID {candidate:?} in ImageSets split file"),
            );
            continue;
        };
        let stripped = strip_known_ext(candidate);
        if stripped != candidate && push_xml(stripped, &mut seen, &mut out) {
            continue;
        }
        let stripped_stem = (stripped != candidate).then(|| safe_relative_subpath(stripped)).flatten();
        if seen.insert(candidate.to_string()) {
            out.push(VocItem::StemOnly {
                exact_stem,
                stripped_stem,
                raw: candidate.to_string(),
                split_file: txt.to_path_buf(),
            });
        }
    }
    out
}

fn strip_trailing_voc_flag(line: &str) -> &str {
    if let Some((head, tail)) = line.rsplit_once(char::is_whitespace) {
        let (head, tail) = (head.trim_end(), tail.trim());
        if !head.is_empty() && matches!(tail, "-1" | "0" | "1") {
            return head;
        }
    }
    line
}

fn strip_known_ext(token: &str) -> &str {
    if let Some(ext) = Path::new(token).extension().and_then(|e| e.to_str()) {
        let lower = ext.to_ascii_lowercase();
        if lower == "xml" || IMAGE_EXTENSIONS.contains(&lower.as_str()) {
            let cut = token.len().saturating_sub(ext.len() + 1);
            if cut > 0 && token.as_bytes().get(cut) == Some(&b'.') {
                return &token[..cut];
            }
        }
    }
    token
}

fn push_unique_dir(dirs: &mut Vec<PathBuf>, p: PathBuf) {
    if guarded_is_dir(&p) && !dirs.contains(&p) {
        dirs.push(p);
    }
}

/// Split-level image directories that exist on disk and pass the read guard, in priority order.
pub(crate) fn existing_split_image_dirs(root: &Path, split: Split) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    for p in [
        root.join("JPEGImages"),
        root.join("jpegimages"),
        root.join("images").join(split.as_str()),
        root.join("images"),
        root.join(split.as_str()),
    ] {
        push_unique_dir(&mut dirs, p);
    }
    if split == Split::Val {
        push_unique_dir(&mut dirs, root.join("images").join("valid"));
        push_unique_dir(&mut dirs, root.join("valid"));
    }
    push_unique_dir(&mut dirs, root.to_path_buf());
    dirs
}

fn dirs_for_xml(root: &Path, split_dirs: &[PathBuf], xml_path: &Path, folder: Option<&str>) -> Vec<PathBuf> {
    let mut dirs = Vec::with_capacity(split_dirs.len() + 4);
    let xml_dir = crate::paths::parent_dir(xml_path);
    push_unique_dir(&mut dirs, xml_dir.to_path_buf());
    if xml_dir.file_name().is_some_and(|n| n.eq_ignore_ascii_case("annotations")) {
        let up = crate::paths::parent_dir(xml_dir);
        for p in [up.join("JPEGImages"), up.join("jpegimages"), up.join("images"), up.to_path_buf()] {
            push_unique_dir(&mut dirs, p);
        }
    }
    for d in split_dirs {
        if !dirs.contains(d) {
            dirs.push(d.clone());
        }
    }
    if let Some(safe) = folder.and_then(safe_relative_subpath) {
        push_unique_dir(&mut dirs, root.join(safe));
    }
    dirs
}

fn safe_relative_subpath(raw: &str) -> Option<PathBuf> {
    let normalized = raw.replace('\\', "/");
    let p = Path::new(&normalized);
    if p.is_absolute() || has_windows_drive_prefix(&normalized) {
        return None;
    }
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::Normal(s) if !s.to_str().is_some_and(has_windows_drive_prefix) => out.push(s),
            Component::CurDir => {}
            _ => return None,
        }
    }
    (!out.as_os_str().is_empty()
        && !out.is_absolute()
        && out.components().all(|c| matches!(c, Component::Normal(_))))
    .then_some(out)
}

fn has_windows_drive_prefix(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':'
}

fn filename_basename(raw: &str) -> Option<&str> {
    let s = raw.rsplit(['/', '\\']).next().unwrap_or(raw).trim();
    if s.is_empty() || has_windows_drive_prefix(s) {
        return None;
    }
    let mut comps = Path::new(s).components();
    matches!((comps.next(), comps.next()), (Some(Component::Normal(_)), None)).then_some(s)
}

/// Resolves the image file on disk corresponding to a VOC XML annotation.
pub(crate) fn resolve_voc_image(
    root: &Path,
    split_dirs: &[PathBuf],
    xml_path: &Path,
    filename: Option<&str>,
    folder: Option<&str>,
) -> PathBuf {
    let dirs = dirs_for_xml(root, split_dirs, xml_path, folder);
    let mut names = Vec::new();
    if let Some(raw) = filename {
        if let Some(rel) = safe_relative_subpath(raw) {
            names.push(rel);
        }
        if let Some(base) = filename_basename(raw) {
            let bp = PathBuf::from(base);
            if !names.contains(&bp) {
                names.push(bp);
            }
        }
    }
    for dir in &dirs {
        for name in &names {
            let cand = dir.join(name);
            if guarded_is_file(&cand) {
                return cand;
            }
        }
    }
    let mut stems = Vec::new();
    let mut push_stem = |raw: &str| {
        if let Some(safe) = safe_relative_subpath(raw)
            && !stems.contains(&safe)
        {
            stems.push(safe);
        }
    };
    if let Some(st) =
        filename.and_then(filename_basename).and_then(|b| Path::new(b).file_stem()).and_then(|s| s.to_str())
    {
        push_stem(st);
    }
    if let Some(st) = xml_path.file_stem().and_then(|s| s.to_str()) {
        push_stem(st);
    }
    for dir in &dirs {
        for stem in &stems {
            if let Some(found) = find_image_with_stem(dir, stem) {
                return found;
            }
        }
    }
    let fallback_name = names
        .into_iter()
        .next()
        .or_else(|| {
            stems.into_iter().next().map(|s| {
                let mut p = s.into_os_string();
                p.push(".jpg");
                PathBuf::from(p)
            })
        })
        .unwrap_or_else(|| PathBuf::from("image.jpg"));
    let fallback_dir = if guarded_is_dir(&root.join("JPEGImages")) {
        root.join("JPEGImages")
    } else {
        crate::paths::parent_dir(xml_path).to_path_buf()
    };
    fallback_dir.join(fallback_name)
}

pub(crate) fn resolve_stem_image(
    split_dirs: &[PathBuf],
    exact_stem: &Path,
    stripped_stem: Option<&Path>,
) -> Option<PathBuf> {
    split_dirs
        .iter()
        .find_map(|dir| find_image_with_stem(dir, exact_stem))
        .or_else(|| {
            split_dirs
                .iter()
                .map(|dir| dir.join(exact_stem))
                .find(|cand| crate::is_image_path(cand) && guarded_is_file(cand))
        })
        .or_else(|| {
            stripped_stem.and_then(|s| split_dirs.iter().find_map(|dir| find_image_with_stem(dir, s)))
        })
}

fn find_image_with_stem(dir: &Path, stem: &Path) -> Option<PathBuf> {
    let base = dir.join(stem);
    for ext in IMAGE_EXTENSIONS {
        let upper = ext.to_ascii_uppercase();
        for suffix in [*ext, upper.as_str()] {
            let mut p = base.as_os_str().to_os_string();
            p.push(".");
            p.push(suffix);
            let cand = PathBuf::from(p);
            if guarded_is_file(&cand) {
                return Some(cand);
            }
        }
    }
    None
}
