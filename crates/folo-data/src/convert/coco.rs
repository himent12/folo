//! Spec-compliant COCO instances JSON export ([`export_coco`]).

use crate::Split;
use crate::dataset::{ImageEntry, LoadedDataset};
use crate::error::{DataError, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::io::ErrorKind;
use std::path::{Component, Path, PathBuf};

use super::{
    LinkAttempt, clean_ext, copy, deterministic_entries, mkdir, next_unique_stem, probe_entry_sizes,
    reserve_image, resolve_link_source, select_splits, validate_common_entries, validate_single_component,
    write_file_atomic,
};

/// How [`export_coco`] handles source images.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CocoImageMode {
    /// Copy images byte for byte into `<out>/images/<split>/` (default; self-contained).
    #[default]
    Copy,
    /// Hard-link images into `<out>/images/<split>/`, falling back to a byte-for-byte copy if unsupported.
    Link,
    /// Reference source images via relative paths from `<out>/annotations/` (or absolute paths across roots).
    Reference,
}

/// Options for [`export_coco`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CocoExportOptions {
    /// Splits to export (empty exports every non-empty split in canonical `[Train, Val, Test]` order).
    pub splits: Vec<Split>,
    /// How source images are materialized or referenced.
    pub images: CocoImageMode,
    /// Pretty-print JSON instead of compact single-line output.
    pub pretty: bool,
    /// Optional `info.description` string; defaults to `"exported by FOLO from <root>"`.
    pub description: Option<String>,
}

/// Per-split summary inside [`CocoExportReport`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CocoSplitReport {
    /// Exported split.
    pub split: Split,
    /// Written annotation file (`<out>/annotations/instances_<split>.json`).
    pub annotation_file: PathBuf,
    /// Images exported in this split.
    pub images: usize,
    /// Annotations (boxes) exported in this split.
    pub annotations: usize,
    /// Images materialized via hard links.
    pub linked_images: usize,
    /// Images materialized via byte-for-byte copies.
    pub copied_images: usize,
    /// Images referenced in place without copying or linking.
    pub referenced_images: usize,
}

/// Summary of what [`export_coco`] wrote.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CocoExportReport {
    /// Output root directory.
    pub root: PathBuf,
    /// Image handling mode used.
    pub image_mode: CocoImageMode,
    /// Number of categories written to each annotation file (`ds.classes.len()`).
    pub categories: usize,
    /// Images written per split `[train, val, test]`.
    pub splits: [usize; 3],
    /// Total bounding-box annotations written across all exported splits.
    pub boxes: usize,
    /// Per-split details in canonical `[Train, Val, Test]` order.
    pub exported_splits: Vec<CocoSplitReport>,
}

#[derive(Serialize)]
struct CocoDocument<'a> {
    info: CocoInfo<'a>,
    images: &'a [CocoImageEntry],
    annotations: &'a [CocoAnnotationEntry],
    categories: &'a [CocoCategoryEntry<'a>],
}

#[derive(Serialize)]
struct CocoInfo<'a> {
    description: &'a str,
}

#[derive(Serialize)]
struct CocoImageEntry {
    id: u64,
    file_name: String,
    width: u32,
    height: u32,
}

#[derive(Serialize)]
struct CocoAnnotationEntry {
    id: u64,
    image_id: u64,
    category_id: u32,
    bbox: [f64; 4],
    area: f64,
    iscrowd: u8,
}

#[derive(Serialize)]
struct CocoCategoryEntry<'a> {
    id: u32,
    name: &'a str,
    supercategory: &'static str,
}

/// Exports `ds` to `out` as spec-compliant COCO instances JSON (`annotations/instances_<split>.json`).
pub fn export_coco(ds: &LoadedDataset, out: &Path, opts: &CocoExportOptions) -> Result<CocoExportReport> {
    let selected = select_splits(ds, &opts.splits)?;
    validate_entries(ds, &selected, opts.images)?;

    let claim = crate::unfinished::claim(out)?;
    let ann_dir = out.join("annotations");
    mkdir(&ann_dir)?;

    let description = opts
        .description
        .clone()
        .unwrap_or_else(|| format!("exported by FOLO from {}", crate::paths::shown(&ds.root)));
    let categories: Vec<CocoCategoryEntry<'_>> = ds
        .classes
        .iter()
        .enumerate()
        .map(|(i, name)| CocoCategoryEntry { id: (i + 1) as u32, name: name.as_str(), supercategory: "" })
        .collect();

    let (mut splits, mut total_boxes) = ([0usize; 3], 0usize);
    let mut exported_splits = Vec::with_capacity(selected.len());

    for split in selected {
        let ordered = deterministic_entries(ds.split(split).entries());
        let sizes = probe_entry_sizes(&ordered)?;

        let (file_names, linked_images, copied_images, referenced_images) = match opts.images {
            CocoImageMode::Copy | CocoImageMode::Link => {
                let img_dir = out.join("images").join(split.as_str());
                mkdir(&img_dir)?;
                let (names, linked, copied) =
                    materialize_images(&img_dir, &ordered, opts.images == CocoImageMode::Link)?;
                (names, linked, copied, 0)
            }
            CocoImageMode::Reference => {
                let ann_base = canonical_existing(&ann_dir)?;
                let mut names = Vec::with_capacity(ordered.len());
                for e in &ordered {
                    crate::guard::check(&e.image).map_err(|err| DataError::io(&e.image, err))?;
                    names.push(reference_file_name(&ann_base, &e.image)?);
                }
                let count = names.len();
                (names, 0, 0, count)
            }
        };

        let mut images = Vec::with_capacity(ordered.len());
        let mut anns = Vec::with_capacity(ordered.iter().map(|e| e.boxes.len()).sum());
        for (i, ((e, file_name), &(w, h))) in ordered.iter().zip(file_names).zip(&sizes).enumerate() {
            let image_id = (i + 1) as u64;
            images.push(CocoImageEntry { id: image_id, file_name, width: w, height: h });
            let (wf, hf) = (w as f64, h as f64);
            for b in &e.boxes {
                let [rx1, ry1, rx2, ry2] = b.pixel_xyxy(w, h);
                let (x1, y1) = ((rx1 as f64).clamp(0.0, wf), (ry1 as f64).clamp(0.0, hf));
                let (x2, y2) = ((rx2 as f64).clamp(x1, wf), (ry2 as f64).clamp(y1, hf));
                let (bw, bh) = (x2 - x1, y2 - y1);
                anns.push(CocoAnnotationEntry {
                    id: (anns.len() + 1) as u64,
                    image_id,
                    category_id: b.class + 1,
                    bbox: [x1, y1, bw, bh],
                    area: bw * bh,
                    iscrowd: 0,
                });
            }
        }

        let ann_path = ann_dir.join(format!("instances_{split}.json"));
        let doc = CocoDocument {
            info: CocoInfo { description: &description },
            images: &images,
            annotations: &anns,
            categories: &categories,
        };
        write_file_atomic(&ann_path, |writer| {
            let ser = if opts.pretty {
                serde_json::to_writer_pretty(writer, &doc)
            } else {
                serde_json::to_writer(writer, &doc)
            };
            ser.map_err(|e| DataError::Format(format!("failed to serialize {}: {e}", ann_path.display())))
        })?;

        let (n_imgs, n_anns) = (images.len(), anns.len());
        splits[split as usize] = n_imgs;
        total_boxes += n_anns;
        exported_splits.push(CocoSplitReport {
            split,
            annotation_file: ann_path,
            images: n_imgs,
            annotations: n_anns,
            linked_images,
            copied_images,
            referenced_images,
        });
    }

    claim.finish()?;
    Ok(CocoExportReport {
        root: out.to_path_buf(),
        image_mode: opts.images,
        categories: ds.classes.len(),
        splits,
        boxes: total_boxes,
        exported_splits,
    })
}

fn validate_entries(ds: &LoadedDataset, splits: &[Split], image_mode: CocoImageMode) -> Result<()> {
    validate_common_entries(ds, splits)?;
    if image_mode == CocoImageMode::Reference {
        for &split in splits {
            for e in ds.split(split).entries() {
                if e.image.to_str().is_none() {
                    return Err(DataError::Config(format!(
                        "image path is not valid UTF-8 for COCO JSON: {}",
                        e.image.display()
                    )));
                }
            }
        }
    }
    Ok(())
}

fn sanitize_stem_and_ext(p: &Path) -> (String, String) {
    let raw_stem = p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let mut stem: String = raw_stem
        .chars()
        .map(|c| if matches!(c, '/' | '\\' | ':' | '\0') || c.is_control() { '_' } else { c })
        .collect();
    if stem.is_empty() || stem == "." || stem == ".." || stem.chars().all(|c| c == '.') {
        stem = "image".into();
    }
    (stem, clean_ext(p))
}

fn next_candidate_name(stem: &str, ext: &str, taken: &mut HashSet<String>, n: &mut usize) -> Result<String> {
    let candidate = next_unique_stem(stem, taken, n);
    let file_name = format!("{candidate}.{ext}");
    validate_single_component(&file_name)?;
    Ok(file_name)
}

fn materialize_images(
    img_dir: &Path,
    ordered: &[&ImageEntry],
    link: bool,
) -> Result<(Vec<String>, usize, usize)> {
    let mut taken = HashSet::with_capacity(ordered.len());
    let mut names = Vec::with_capacity(ordered.len());
    let mut copy_jobs: Vec<(PathBuf, PathBuf)> = Vec::new();
    let mut linked = 0usize;

    for e in ordered {
        let src = if link { resolve_link_source(&e.image)? } else { e.image.clone() };
        let (stem, ext) = sanitize_stem_and_ext(&e.image);
        let mut n = 0usize;
        loop {
            let file_name = next_candidate_name(&stem, &ext, &mut taken, &mut n)?;
            let dest = img_dir.join(&file_name);
            match reserve_image(link.then_some(src.as_path()), &dest)? {
                LinkAttempt::Linked => {
                    linked += 1;
                    names.push(file_name);
                    break;
                }
                LinkAttempt::CopyReserved => {
                    copy_jobs.push((src, dest));
                    names.push(file_name);
                    break;
                }
                LinkAttempt::AlreadyExists => continue,
            }
        }
    }

    let copied = copy_jobs.len();
    copy_jobs.par_iter().try_for_each(|(src, dest)| copy(src, dest))?;
    Ok((names, linked, copied))
}

fn reference_file_name(base: &Path, target: &Path) -> Result<String> {
    let target_norm = canonical_existing(target)?;
    crate::guard::check(&target_norm).map_err(|e| DataError::io(&target_norm, e))?;
    if !std::fs::metadata(&target_norm).map_err(|e| DataError::io(&target_norm, e))?.is_file() {
        return Err(DataError::io(
            &target_norm,
            std::io::Error::new(ErrorKind::InvalidInput, "referenced image path is not a regular file"),
        ));
    }
    let chosen = diff_paths(&target_norm, base).unwrap_or(target_norm);
    let s = chosen.to_str().ok_or_else(|| {
        DataError::Config(format!("image path is not valid UTF-8 for COCO JSON: {}", target.display()))
    })?;
    if s.contains('\0') {
        return Err(DataError::Config(format!("image path contains NUL byte: {}", target.display())));
    }
    Ok(if cfg!(windows) { s.replace('\\', "/") } else { s.to_string() })
}

fn canonical_existing(p: &Path) -> Result<PathBuf> {
    let canon = std::fs::canonicalize(p).map_err(|e| DataError::io(p, e))?;
    Ok(lexical_normalize(&strip_windows_verbatim(canon)))
}

fn strip_windows_verbatim(p: PathBuf) -> PathBuf {
    #[cfg(windows)]
    {
        let s = p.to_string_lossy();
        if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
            return PathBuf::from(format!(r"\\{rest}"));
        } else if let Some(rest) = s.strip_prefix(r"\\?\") {
            return PathBuf::from(rest);
        }
    }
    p
}

fn lexical_normalize(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in p.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => match out.components().next_back() {
                Some(Component::Normal(_)) => {
                    out.pop();
                }
                Some(Component::RootDir | Component::Prefix(_)) => {}
                _ => out.push(comp),
            },
            other => out.push(other),
        }
    }
    out
}

fn diff_paths(target: &Path, base: &Path) -> Option<PathBuf> {
    let (t, b): (Vec<_>, Vec<_>) = (target.components().collect(), base.components().collect());
    let mut common = 0usize;
    while common < t.len() && common < b.len() && components_equal(t[common], b[common]) {
        common += 1;
    }
    if common == 0
        && (matches!(t.first(), Some(Component::Prefix(_) | Component::RootDir))
            || matches!(b.first(), Some(Component::Prefix(_) | Component::RootDir)))
    {
        return None;
    }
    let mut rel = PathBuf::new();
    for comp in &b[common..] {
        if matches!(comp, Component::Normal(_)) {
            rel.push("..");
        } else {
            return None;
        }
    }
    for comp in &t[common..] {
        rel.push(comp.as_os_str());
    }
    if rel.as_os_str().is_empty() {
        rel.push(".");
    }
    Some(rel)
}

fn components_equal(a: Component<'_>, b: Component<'_>) -> bool {
    #[cfg(windows)]
    if let (Component::Prefix(pa), Component::Prefix(pb)) = (a, b) {
        return pa.as_os_str().to_string_lossy().eq_ignore_ascii_case(&pb.as_os_str().to_string_lossy());
    }
    a == b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safe_coco_names_prevent_traversal_and_collisions() {
        let paths =
            [Path::new("dir/a.jpg"), Path::new("other/A.png"), Path::new("x/.."), Path::new("y/a:b.jpg")];
        let mut taken = HashSet::new();
        let got: Vec<String> = paths
            .into_iter()
            .map(|p| {
                let (stem, ext) = sanitize_stem_and_ext(p);
                next_candidate_name(&stem, &ext, &mut taken, &mut 0).unwrap()
            })
            .collect();
        assert_eq!(got, vec!["a.jpg", "A_1.png", "image.jpg", "a_b.jpg"]);
        for name in &got {
            assert!(!name.contains(['/', '\\', ':', '\0']) && !name.contains(".."), "{name}");
        }
    }

    #[test]
    fn diff_paths_and_lexical_normalize_handle_roots() {
        let rel = diff_paths(
            Path::new("/tmp/work/yolo/images/train/img_01.png"),
            Path::new("/tmp/work/coco-ref/annotations"),
        )
        .unwrap();
        assert_eq!(rel.to_string_lossy().replace('\\', "/"), "../../yolo/images/train/img_01.png");
        assert_eq!(lexical_normalize(Path::new("/../a/b/../c")), Path::new("/a/c"));
    }
}
