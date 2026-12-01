//! Dangling symlink and Windows directory junction detection for YOLO and COCO datasets.
//!
//! Shared by `folo-server`'s dataset index (`GET /api/datasets/{id}/issues`) and `folo dataset check` so both
//! report identical broken-link diagnostics that `folo-data`'s directory walks otherwise skip (#382).

use std::collections::{BTreeSet, HashSet};
use std::path::{Path, PathBuf};

use folo_data::Format;
use folo_data::check::{CheckIssue, CheckKind, CheckReport};

const FIX_LINK: &str = "fix the symlink target or remove the broken symlink";
const FIX_LABEL_LINK: &str = "fix the symlink target or delete the broken label symlink";

fn has_ext(p: &Path, ext: &str) -> bool {
    p.extension().is_some_and(|e| e.eq_ignore_ascii_case(ext))
}

fn maybe_link(meta: &std::fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        meta.file_type().is_symlink() || (meta.file_attributes() & 0x0400) != 0
    }
    #[cfg(not(windows))]
    {
        meta.file_type().is_symlink()
    }
}

/// Returns `true` when `folo_data::guard` allows probing `p` (walking to the nearest resolvable ancestor for
/// unresolvable paths such as dangling symlinks).
pub(crate) fn guard_allows_probe(p: &Path) -> bool {
    if !folo_data::guard::installed() {
        return true;
    }
    if folo_data::guard::check(p).is_err() {
        return false;
    }
    if std::fs::canonicalize(p).is_ok() {
        return true;
    }
    let abs = super::resolve_dotdot(&std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf()));
    for anc in abs.ancestors().skip(1).take_while(|a| !a.as_os_str().is_empty()) {
        if folo_data::guard::check(anc).is_err() {
            return false;
        }
        if std::fs::canonicalize(anc).is_ok() {
            return true;
        }
    }
    false
}

/// Returns a clear diagnostic when `p` is a dangling/broken symlink or Windows directory junction; `None`
/// otherwise (regular files/dirs, working symlinks, guard-refused, or absent paths).
pub fn dangling_link_message(p: &Path) -> Option<String> {
    if !guard_allows_probe(p) {
        return None;
    }
    let meta = std::fs::symlink_metadata(p).ok()?;
    if !maybe_link(&meta) {
        return None;
    }
    let target = std::fs::read_link(p).ok();
    if !meta.file_type().is_symlink() && target.is_none() {
        return None;
    }
    let err = std::fs::metadata(p).err()?;
    let arrow = target.as_deref().map(|t| format!(" -> {}", folo_api::json::path(t))).unwrap_or_default();
    if err.kind() == std::io::ErrorKind::NotFound {
        Some(format!("dangling symlink{arrow} (target does not exist)"))
    } else if is_symlink_loop(&err) {
        Some(format!("broken symlink{arrow} (symlink loop)"))
    } else {
        Some(format!("broken symlink{arrow} ({err})"))
    }
}

fn is_symlink_loop(err: &std::io::Error) -> bool {
    match err.raw_os_error() {
        #[cfg(target_os = "linux")]
        Some(40) => return true,
        #[cfg(target_os = "macos")]
        Some(62) => return true,
        #[cfg(windows)]
        Some(1921) => return true,
        _ => {}
    }
    let msg = err.to_string().to_ascii_lowercase();
    msg.contains("too many levels of symbolic links") || msg.contains("symbolic link")
}

fn push_dangling(
    report: &mut CheckReport,
    reported: &mut HashSet<PathBuf>,
    mut items: Vec<(PathBuf, String)>,
    kind: CheckKind,
    fix: &str,
) {
    items.sort_by(|a, b| a.0.cmp(&b.0));
    for (file, message) in items {
        if reported.insert(folo_data::paths::normalize(&file)) {
            report.issues.push(CheckIssue { kind, file, line: None, message, fix: Some(fix.into()) });
        }
    }
}

fn classify_dir(p: PathBuf, dirs: &mut BTreeSet<PathBuf>, extra_links: &mut BTreeSet<PathBuf>) {
    if dangling_link_message(&p).is_some() {
        extra_links.insert(p);
    } else if guard_allows_probe(&p) && p.is_dir() {
        dirs.insert(p);
    }
}

/// Detects dangling / broken symlinks (and Windows directory junctions) inside the dataset that `folo-data`'s
/// directory walks silently skip or misreport as missing files / empty background images (#382).
pub fn enrich_dangling_symlinks(input_path: &Path, report: &mut CheckReport) {
    let mut reported: HashSet<PathBuf> = HashSet::new();
    let is_yolo = report.format == Format::Yolo;
    for issue in &mut report.issues {
        if issue.message.contains(folo_data::guard::DENIED) {
            continue;
        }
        let Some(detail) = dangling_link_message(&issue.file) else { continue };
        let (kind, fix) = if is_yolo
            && has_ext(&issue.file, "txt")
            && matches!(issue.kind, CheckKind::MissingImage | CheckKind::BrokenLabel)
        {
            (CheckKind::BrokenLabel, FIX_LABEL_LINK)
        } else if matches!(issue.kind, CheckKind::MissingImage | CheckKind::CorruptImage) {
            (CheckKind::MissingImage, FIX_LINK)
        } else if issue.kind == CheckKind::BrokenLabel {
            (CheckKind::BrokenLabel, FIX_LABEL_LINK)
        } else {
            continue;
        };
        issue.kind = kind;
        issue.message = detail;
        issue.fix = Some(fix.into());
        reported.insert(folo_data::paths::normalize(&issue.file));
    }

    match report.format {
        Format::Yolo => enrich_yolo_dangling_symlinks(input_path, report, &mut reported),
        Format::Coco => {
            let links = coco_dangling_annotation_links(&report.root);
            push_dangling(report, &mut reported, links, CheckKind::BrokenLabel, FIX_LINK);
        }
        Format::Auto | Format::Voc => {}
    }
}

fn enrich_yolo_dangling_symlinks(
    input_path: &Path,
    report: &mut CheckReport,
    reported: &mut HashSet<PathBuf>,
) {
    let root = &report.root;
    let (mut image_dirs, mut label_dirs, mut extra_links) =
        (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());

    if let Some(yaml) = find_yolo_yaml(input_path, root) {
        for group in yaml_split_candidate_groups(&yaml, root) {
            for cand in group {
                if dangling_link_message(&cand).is_some() {
                    extra_links.insert(cand);
                    break;
                }
                if cand.is_dir() {
                    image_dirs.insert(cand);
                    break;
                }
            }
        }
    }
    let images_root = root.join("images");
    if dangling_link_message(&images_root).is_some() {
        extra_links.insert(images_root.clone());
    }
    for name in ["train", "val", "valid", "test"] {
        for cand in [images_root.join(name), root.join(name).join("images")] {
            classify_dir(cand, &mut image_dirs, &mut extra_links);
        }
        for lbl in [root.join("labels").join(name), root.join(name).join("labels")] {
            classify_dir(lbl, &mut label_dirs, &mut extra_links);
        }
    }
    if guard_allows_probe(&images_root) && images_root.is_dir() && image_dirs.is_empty() {
        image_dirs.insert(images_root);
    }
    classify_dir(root.join("labels"), &mut label_dirs, &mut extra_links);

    for dir in image_dirs.iter().cloned().collect::<Vec<_>>() {
        if let Some(lbl_dir) = folo_data::label_path_for(&dir.join("probe.jpg")).parent() {
            classify_dir(lbl_dir.to_path_buf(), &mut label_dirs, &mut extra_links);
        }
    }

    let (mut dangling_images, mut dangling_labels) = (Vec::new(), Vec::new());
    let mut dangling_other: Vec<_> =
        extra_links.into_iter().filter_map(|p| dangling_link_message(&p).map(|m| (p, m))).collect();
    let mut visited = HashSet::new();
    for dir in &image_dirs {
        walk_dangling(dir, &mut visited, &mut |p, msg| {
            let bucket = if folo_data::is_image_path(p) {
                &mut dangling_images
            } else if has_ext(p, "txt") {
                &mut dangling_labels
            } else {
                &mut dangling_other
            };
            bucket.push((p.to_path_buf(), msg));
        });
    }
    for dir in &label_dirs {
        walk_dangling(dir, &mut visited, &mut |p, msg| {
            if has_ext(p, "txt") {
                dangling_labels.push((p.to_path_buf(), msg));
            }
        });
    }

    for issue in &report.issues {
        if issue.kind == CheckKind::EmptyImage && issue.message.starts_with("no label file") {
            for cand in [folo_data::label_path_for(&issue.file), issue.file.with_extension("txt")] {
                if let Some(msg) = dangling_link_message(&cand) {
                    dangling_labels.push((cand, msg));
                }
            }
        }
    }
    if !dangling_labels.is_empty() {
        let label_set: HashSet<PathBuf> =
            dangling_labels.iter().map(|(p, _)| folo_data::paths::normalize(p)).collect();
        report.issues.retain(|issue| {
            !(issue.kind == CheckKind::EmptyImage
                && issue.message.starts_with("no label file")
                && [folo_data::label_path_for(&issue.file), issue.file.with_extension("txt")]
                    .iter()
                    .any(|p| label_set.contains(&folo_data::paths::normalize(p))))
        });
    }

    push_dangling(report, reported, dangling_images, CheckKind::MissingImage, FIX_LINK);
    push_dangling(report, reported, dangling_labels, CheckKind::BrokenLabel, FIX_LABEL_LINK);
    push_dangling(report, reported, dangling_other, CheckKind::Other, FIX_LINK);
}

fn scan_coco_json_dir<F: Fn(&Path) -> bool>(
    dir: &Path,
    found: &mut Vec<(PathBuf, String)>,
    make_select: impl FnOnce(&[PathBuf]) -> F,
) {
    if let Some(msg) = dangling_link_message(dir) {
        found.push((dir.to_path_buf(), msg));
        return;
    }
    if folo_data::guard::check(dir).is_err() {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| has_ext(p, "json")).collect();
    let select = make_select(&entries);
    for p in entries {
        if select(&p)
            && let Some(msg) = dangling_link_message(&p)
        {
            found.push((p, msg));
        }
    }
}

fn file_name_str(p: &Path) -> &str {
    p.file_name().and_then(|n| n.to_str()).unwrap_or("")
}

/// Returns every dangling symlink / junction for COCO annotation files or split/annotations directories under
/// `root`, following `folo-data`'s COCO discovery rules.
pub fn coco_dangling_annotation_links(root: &Path) -> Vec<(PathBuf, String)> {
    let mut found = Vec::new();
    scan_coco_json_dir(&root.join("annotations"), &mut found, |entries| {
        let has_inst = entries.iter().any(|q| file_name_str(q).starts_with("instances"));
        move |p| {
            let name = file_name_str(p);
            if has_inst {
                name.starts_with("instances")
            } else {
                !name.starts_with("captions") && !name.starts_with("person_keypoints")
            }
        }
    });
    for dir in
        std::iter::once(root.to_path_buf()).chain(["train", "val", "valid", "test"].map(|s| root.join(s)))
    {
        scan_coco_json_dir(&dir, &mut found, |_| {
            |p: &Path| {
                let n = file_name_str(p).to_ascii_lowercase();
                n.contains("coco") || n.starts_with("instances") || n.contains("annotations")
            }
        });
    }
    found.sort_by(|a, b| a.0.cmp(&b.0));
    found
}

fn walk_dangling(dir: &Path, visited: &mut HashSet<PathBuf>, on_dangling: &mut impl FnMut(&Path, String)) {
    if folo_data::guard::check(dir).is_err() || std::fs::canonicalize(dir).is_ok_and(|c| !visited.insert(c)) {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    entries.sort();
    for p in entries {
        if let Some(msg) = dangling_link_message(&p) {
            on_dangling(&p, msg);
        } else if guard_allows_probe(&p) && p.is_dir() {
            walk_dangling(&p, visited, on_dangling);
        }
    }
}

fn find_yolo_yaml(input_path: &Path, root: &Path) -> Option<PathBuf> {
    if guard_allows_probe(input_path)
        && input_path.is_file()
        && (has_ext(input_path, "yaml") || has_ext(input_path, "yml"))
    {
        return Some(input_path.to_path_buf());
    }
    for dir in [input_path, root].into_iter().filter(|d| guard_allows_probe(d) && d.is_dir()) {
        for name in ["data.yaml", "data.yml", "dataset.yaml", "dataset.yml"] {
            let p = dir.join(name);
            if guard_allows_probe(&p) && p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

fn parse_yaml_split_paths(text: &str) -> Vec<String> {
    let mut active_split = false;
    let mut raw_paths = Vec::new();
    for line in text.strip_prefix('\u{feff}').unwrap_or(text).lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if active_split && (trimmed == "-" || trimmed.starts_with("- ") || trimmed.starts_with("-\t")) {
            let val = unquote_yaml_scalar(strip_yaml_comment(&trimmed[1..]).trim());
            if !val.is_empty() {
                raw_paths.push(val);
            }
            continue;
        }
        if !line.starts_with([' ', '\t']) {
            active_split = false;
            if let Some((key, rest)) = trimmed.split_once(':')
                && matches!(key.trim(), "train" | "val" | "valid" | "test")
            {
                active_split = true;
                let val = strip_yaml_comment(rest).trim();
                if let Some(inner) = val.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
                    raw_paths.extend(
                        split_yaml_flow_items(inner)
                            .into_iter()
                            .map(|item| unquote_yaml_scalar(item.trim()))
                            .filter(|s| !s.is_empty()),
                    );
                    active_split = false;
                } else if !val.is_empty() && !matches!(val, "null" | "~") {
                    let s = unquote_yaml_scalar(val);
                    if !s.is_empty() {
                        raw_paths.push(s);
                    }
                    active_split = false;
                }
            }
        }
    }
    raw_paths
}

fn scan_yaml_unquoted(s: &str, mut on_byte: impl FnMut(usize, u8) -> bool) {
    let (mut sq, mut dq, mut esc) = (false, false, false);
    for (i, &b) in s.as_bytes().iter().enumerate() {
        if dq {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                dq = false;
            }
        } else if sq {
            sq = b != b'\'';
        } else if b == b'\'' {
            sq = true;
        } else if b == b'"' {
            dq = true;
        } else if on_byte(i, b) {
            break;
        }
    }
}

fn split_yaml_flow_items(inner: &str) -> Vec<&str> {
    let (mut items, mut start) = (Vec::new(), 0);
    scan_yaml_unquoted(inner, |i, b| {
        if b == b',' {
            items.push(&inner[start..i]);
            start = i + 1;
        }
        false
    });
    items.push(&inner[start..]);
    items
}

fn strip_yaml_comment(s: &str) -> &str {
    let (mut end, bytes) = (s.len(), s.as_bytes());
    scan_yaml_unquoted(s, |i, b| {
        if b == b'#' && (i == 0 || bytes[i - 1].is_ascii_whitespace()) {
            end = i;
            return true;
        }
        false
    });
    &s[..end]
}

fn yaml_split_candidate_groups(yaml: &Path, root: &Path) -> Vec<Vec<PathBuf>> {
    if folo_data::guard::check(yaml).is_err() {
        return Vec::new();
    }
    let Ok(text) = std::fs::read_to_string(yaml) else { return Vec::new() };
    let yaml_dir = yaml.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    parse_yaml_split_paths(&text)
        .into_iter()
        .map(|raw| {
            let p = Path::new(&raw);
            let candidates = if p.is_absolute() {
                vec![p.to_path_buf()]
            } else {
                let stripped: PathBuf = p
                    .components()
                    .skip_while(|c| {
                        matches!(c, std::path::Component::ParentDir | std::path::Component::CurDir)
                    })
                    .collect();
                vec![root.join(p), yaml_dir.join(p), root.join(&stripped), yaml_dir.join(&stripped)]
            };
            candidates.into_iter().filter(|c| guard_allows_probe(c)).collect()
        })
        .collect()
}

/// Guarded diagnostic split candidate paths that [`enrich_dangling_symlinks`] may inspect for a YOLO dataset,
/// returned so [`Index::build`](super::Index::build) watches them before fingerprinting.
pub(crate) fn diagnostic_watch_paths(input_path: &Path, root: &Path, format: Format) -> Vec<PathBuf> {
    if format != Format::Yolo {
        return Vec::new();
    }
    let Some(yaml) = find_yolo_yaml(input_path, root) else { return Vec::new() };
    let mut out = Vec::new();
    for cand in yaml_split_candidate_groups(&yaml, root).into_iter().flatten() {
        if let Some(lbl_dir) = folo_data::label_path_for(&cand.join("probe.jpg")).parent()
            && guard_allows_probe(lbl_dir)
        {
            out.push(lbl_dir.to_path_buf());
        }
        out.push(cand);
    }
    out
}

fn unquote_yaml_scalar(s: &str) -> String {
    if let Some(inner) = s.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')) {
        return inner.replace("''", "'");
    }
    if let Some(inner) = s.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
        return serde_json::from_str::<String>(s).unwrap_or_else(|_| inner.to_string());
    }
    s.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dangling_link_message_is_none_for_regular_or_missing_paths() {
        let dir = folo_test_support::TestDir::new("server-index-dangling-unit");
        let regular = dir.join("a.txt");
        std::fs::write(&regular, "ok").unwrap();
        assert_eq!(dangling_link_message(&regular), None);
        assert_eq!(dangling_link_message(dir.path()), None);
        assert_eq!(dangling_link_message(&dir.join("absent.txt")), None);
    }

    #[test]
    fn parse_yaml_split_paths_handles_quoted_commas_and_column_zero_sequences() {
        let yaml = "train: ['custom,train', \"quoted,dir\", images/train]\nval:\n- col0/val\n- 'col0,val2'\ntest:\n  - indented/test # trailing comment\nnames: [circle]\n";
        assert_eq!(
            parse_yaml_split_paths(yaml),
            vec!["custom,train", "quoted,dir", "images/train", "col0/val", "col0,val2", "indented/test"]
        );
    }
}
