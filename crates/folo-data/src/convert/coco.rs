//! Spec-compliant COCO instances JSON export ([`export_coco`]).

use crate::Split;
use crate::dataset::LoadedDataset;
use crate::error::{DataError, Result};
use rayon::prelude::*;
use serde::Serialize;
use std::collections::HashSet;
use std::io::ErrorKind;
use std::path::{Component, Path, PathBuf};

use super::{
    clean_ext, deterministic_entries, mkdir, probe_entry_sizes, reserve_and_materialize_images,
    select_splits, validate_common_entries, write_file_atomic,
};

crate::data_enums! {
    /// How [`export_coco`] handles source images.
    #[serde(rename_all = "snake_case")]
    [Default] CocoImageMode {
        #[default] Copy => "Copy images byte for byte into `<out>/images/<split>/` (default; self-contained).",
        Link => "Hard-link images into `<out>/images/<split>/`, falling back to a byte-for-byte copy if unsupported.",
        Reference => "Reference source images via relative paths from `<out>/annotations/` (or absolute paths across roots).",
    }
}

crate::data_structs! {
    /// Options for [`export_coco`].
    [Default, Eq] CocoExportOptions {
        pub splits: Vec<Split> => "Splits to export (empty exports every non-empty split in canonical `[Train, Val, Test]` order).",
        pub images: CocoImageMode => "How source images are materialized or referenced.",
        pub pretty: bool => "Pretty-print JSON instead of compact single-line output.",
        pub description: Option<String> => "Optional `info.description` string; defaults to `\"exported by FOLO from <root>\"`.",
    }
    /// Per-split summary inside [`CocoExportReport`].
    [Eq] CocoSplitReport {
        pub split: Split => "Exported split.",
        pub annotation_file: PathBuf => "Written annotation file (`<out>/annotations/instances_<split>.json`).",
        pub images: usize => "Images exported in this split.",
        pub annotations: usize => "Annotations (boxes) exported in this split.",
        pub linked_images: usize => "Images materialized via hard links.",
        pub copied_images: usize => "Images materialized via byte-for-byte copies.",
        pub referenced_images: usize => "Images referenced in place without copying or linking.",
    }
    /// Summary of what [`export_coco`] wrote.
    [Eq] CocoExportReport {
        pub root: PathBuf => "Output root directory.",
        pub image_mode: CocoImageMode => "Image handling mode used.",
        pub categories: usize => "Number of categories written to each annotation file (`ds.classes.len()`).",
        pub splits: [usize; 3] => "Images written per split `[train, val, test]`.",
        pub boxes: usize => "Total bounding-box annotations written across all exported splits.",
        pub exported_splits: Vec<CocoSplitReport> => "Per-split details in canonical `[Train, Val, Test]` order.",
    }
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
    #[serde(skip_serializing_if = "Option::is_none")]
    score: Option<f32>,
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
                let mut taken = HashSet::with_capacity(ordered.len());
                let (targets, linked, copied) = reserve_and_materialize_images(
                    &ordered,
                    &img_dir,
                    None,
                    opts.images == CocoImageMode::Link,
                    true,
                    &mut taken,
                    sanitize_stem_and_ext,
                )?;
                (targets.into_iter().map(|(_, f)| f).collect(), linked, copied, 0)
            }
            CocoImageMode::Reference => {
                let ann_base = canonical_existing(&ann_dir)?;
                let names: Vec<Result<String>> = ordered
                    .par_iter()
                    .map(|e| {
                        crate::guard::check(&e.image).map_err(|err| DataError::io(&e.image, err))?;
                        reference_file_name(&ann_base, &e.image)
                    })
                    .collect();
                // The first error in order.
                let names = names.into_iter().collect::<Result<Vec<_>>>()?;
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
            for (bi, b) in e.boxes.iter().enumerate() {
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
                    score: e.weights.as_deref().map(|ws| ws[bi]),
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
                    crate::error::bail_cfg!(
                        "image path is not valid UTF-8 for COCO JSON: {}",
                        e.image.display()
                    );
                }
            }
        }
    }
    Ok(())
}

fn sanitize_stem_and_ext(p: &Path) -> (String, String) {
    let raw = p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let mut stem: String = raw
        .chars()
        .map(|c| if matches!(c, '/' | '\\' | ':' | '\0') || c.is_control() { '_' } else { c })
        .collect();
    if stem.is_empty() || stem.chars().all(|c| c == '.') {
        stem = "image".into();
    }
    (stem, clean_ext(p))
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
        crate::error::bail_cfg!("image path contains NUL byte: {}", target.display());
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
    let common = t.iter().zip(&b).take_while(|&(&a, &b)| components_equal(a, b)).count();
    if common == 0
        && (matches!(t.first(), Some(Component::Prefix(_) | Component::RootDir))
            || matches!(b.first(), Some(Component::Prefix(_) | Component::RootDir)))
    {
        return None;
    }
    if b[common..].iter().any(|c| !matches!(c, Component::Normal(_))) {
        return None;
    }
    let mut rel = PathBuf::new();
    for _ in &b[common..] {
        rel.push("..");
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
    fn safe_coco_names_and_diff_paths() {
        let mut taken = HashSet::new();
        let got: Vec<String> =
            [Path::new("dir/a.jpg"), Path::new("other/A.png"), Path::new("x/.."), Path::new("y/a:b.jpg")]
                .into_iter()
                .map(|p| {
                    let (stem, ext) = sanitize_stem_and_ext(p);
                    let f = format!("{}.{ext}", super::super::next_unique_stem(&stem, &mut taken, &mut 0));
                    super::super::validate_single_component(&f).unwrap();
                    f
                })
                .collect();
        assert_eq!(got, vec!["a.jpg", "A_1.png", "image.jpg", "a_b.jpg"]);
        assert!(got.iter().all(|n| !n.contains(['/', '\\', ':', '\0']) && !n.contains("..")));

        let rel = diff_paths(
            Path::new("/tmp/work/yolo/images/train/img_01.png"),
            Path::new("/tmp/work/coco-ref/annotations"),
        )
        .unwrap();
        assert_eq!(rel.to_string_lossy().replace('\\', "/"), "../../yolo/images/train/img_01.png");
        assert_eq!(lexical_normalize(Path::new("/../a/b/../c")), Path::new("/a/c"));
    }
}
