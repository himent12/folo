//! Format conversion (`folo dataset convert`), COCO export ([`export_coco`]), and Pascal VOC export ([`export_voc`]).

mod coco;
mod voc;

pub use coco::{CocoExportOptions, CocoExportReport, CocoImageMode, CocoSplitReport, export_coco};
pub use voc::{VocExportOptions, VocExportReport, VocImageMode, VocSplitReport, export_voc};

use crate::bbox::BBox;
use crate::dataset::soft_scores::{SOFT_SCORES_FILE, format_sidecar_row, validate_entry_weights};
use crate::dataset::{Dataset, ImageEntry, LoadedDataset};
use crate::error::{DataError, Result};
use crate::image::probe_size;
use crate::{Format, Split};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fmt::Write as _;
use std::io::{BufWriter, ErrorKind, Write as _};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// What [`convert`] wrote.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Converted {
    /// Output root.
    pub root: PathBuf,
    /// Output format.
    pub format: Format,
    /// Images written per split `[train, val, test]`.
    pub splits: [usize; 3],
    /// Boxes written.
    pub boxes: usize,
}

/// Writes `ds` to `out` in `to` format (`Yolo`, `Coco`, or `Voc`).
pub fn convert(ds: &LoadedDataset, out: &Path, to: Format) -> Result<Converted> {
    if to == Format::Auto {
        return Err(DataError::Config("convert needs a target format (yolo, coco, or voc)".into()));
    }
    let [train, val, test] = ds.split_sizes();
    if train + val + test == 0 {
        return Err(DataError::Config(format!(
            "nothing to convert: {} has no readable images",
            crate::paths::shown(&ds.root)
        )));
    }
    match to {
        Format::Coco => {
            let r = export_coco(
                ds,
                out,
                &CocoExportOptions {
                    description: Some(format!("converted by FOLO from {}", ds.root.display())),
                    ..CocoExportOptions::default()
                },
            )?;
            return Ok(Converted { root: r.root, format: Format::Coco, splits: r.splits, boxes: r.boxes });
        }
        Format::Voc => {
            let r = export_voc(ds, out, &VocExportOptions::default())?;
            return Ok(Converted { root: r.root, format: Format::Voc, splits: r.splits, boxes: r.boxes });
        }
        Format::Yolo if train + val == 0 => {
            return Err(DataError::Config(
                "a YOLO dataset needs train or val images, and this one only has test images (convert to coco instead)"
                    .into(),
            ));
        }
        _ => {}
    }

    for split in Split::ALL {
        for e in ds.split(split).entries() {
            validate_entry_weights(e)?;
        }
    }

    let claim = crate::unfinished::claim(out)?;
    let (mut splits, mut boxes, mut yaml_splits) = ([0usize; 3], 0usize, String::new());
    let mut sidecar = String::new();
    for split in Split::ALL {
        let d = ds.split(split);
        if d.is_empty() {
            continue;
        }
        let (img_dir, lbl_dir) =
            (out.join("images").join(split.as_str()), out.join("labels").join(split.as_str()));
        mkdir(&img_dir)?;
        mkdir(&lbl_dir)?;
        let names = unique_names(d.entries().iter().map(|e| e.image.as_path()));
        d.entries().par_iter().zip(&names).try_for_each(|(e, name)| copy(&e.image, &img_dir.join(name)))?;
        d.entries().par_iter().zip(&names).try_for_each(|(e, name)| {
            let p = lbl_dir.join(Path::new(name).with_extension("txt"));
            std::fs::write(&p, format_yolo_labels(&e.boxes)).map_err(|err| DataError::io(&p, err))
        })?;
        for (e, name) in d.entries().iter().zip(&names) {
            append_sidecar_row(&mut sidecar, e.weights.as_deref(), || format!("images/{split}/{name}"))?;
        }
        let _ = writeln!(yaml_splits, "{split}: images/{split}");
        splits[split as usize] = d.len();
        boxes += d.entries().iter().map(|e| e.boxes.len()).sum::<usize>();
    }
    let yaml = format_yolo_yaml(
        &format!("# converted by FOLO from {}", ds.root.display()),
        &yaml_splits,
        &ds.classes,
    );
    mkdir(out)?;
    let p = out.join("data.yaml");
    std::fs::write(&p, yaml).map_err(|e| DataError::io(&p, e))?;
    if !sidecar.is_empty() {
        let sp = out.join(SOFT_SCORES_FILE);
        std::fs::write(&sp, sidecar).map_err(|e| DataError::io(&sp, e))?;
    }
    claim.finish()?;
    Ok(Converted { root: out.to_path_buf(), format: to, splits, boxes })
}

pub(crate) fn append_sidecar_row<P: AsRef<str>>(
    out: &mut String,
    weights: Option<&[f32]>,
    image_path: impl FnOnce() -> P,
) -> Result<()> {
    if let Some(ws) = weights.filter(|w| !w.is_empty()) {
        out.push_str(&format_sidecar_row(image_path().as_ref(), ws)?);
        out.push('\n');
    }
    Ok(())
}

pub(crate) fn format_yolo_labels(boxes: &[BBox]) -> String {
    let mut text = String::with_capacity(boxes.len() * 48);
    for b in boxes {
        let _ = writeln!(text, "{} {} {} {} {}", b.class, b.cx, b.cy, b.w, b.h);
    }
    text
}

pub(crate) fn format_yolo_yaml(header: &str, splits_yaml: &str, classes: &[String]) -> String {
    let mut yaml = format!("{header}\n{splits_yaml}names:\n");
    for (i, c) in classes.iter().enumerate() {
        let _ = writeln!(yaml, "  {i}: {}", serde_json::to_string(c).expect("strings serialize"));
    }
    yaml
}

pub(crate) fn mkdir(p: &Path) -> Result<()> {
    std::fs::create_dir_all(p).map_err(|e| DataError::io(p, e))
}

pub(super) fn copy(from: &Path, to: &Path) -> Result<()> {
    crate::guard::check(from).map_err(|e| DataError::io(from, e))?;
    std::fs::copy(from, to).map(|_| ()).map_err(|e| DataError::io(from, e))
}

pub(super) fn select_splits(ds: &LoadedDataset, requested: &[Split]) -> Result<Vec<Split>> {
    let candidates: Vec<Split> = Split::ALL
        .into_iter()
        .filter(|&s| (requested.is_empty() || requested.contains(&s)) && !ds.split(s).is_empty())
        .collect();
    if candidates.is_empty() {
        let root = crate::paths::shown(&ds.root);
        return Err(DataError::Config(if requested.is_empty() {
            format!("nothing to export: {root} has no readable images")
        } else {
            let names: Vec<&str> = requested.iter().map(|s| s.as_str()).collect();
            format!(
                "nothing to export: {root} has no readable images in requested splits [{}]",
                names.join(", ")
            )
        }));
    }
    Ok(candidates)
}

pub(super) fn validate_common_entries(ds: &LoadedDataset, splits: &[Split]) -> Result<()> {
    let nc = ds.classes.len();
    for &split in splits {
        for e in ds.split(split).entries() {
            if e.image.to_string_lossy().contains('\0') {
                return Err(DataError::Config(format!(
                    "cannot export image path containing NUL byte: {}",
                    e.image.display()
                )));
            }
            for b in &e.boxes {
                if (b.class as usize) >= nc {
                    return Err(DataError::Config(format!(
                        "cannot export {}: box class {} is out of range for {nc} classes",
                        crate::paths::shown(&e.image),
                        b.class,
                    )));
                }
                if ![b.cx, b.cy, b.w, b.h].iter().all(|v| v.is_finite()) || b.w < 0.0 || b.h < 0.0 {
                    return Err(DataError::Config(format!(
                        "cannot export {}: invalid box coordinates ({}, {}, {}, {})",
                        crate::paths::shown(&e.image),
                        b.cx,
                        b.cy,
                        b.w,
                        b.h
                    )));
                }
            }
            validate_entry_weights(e)?;
        }
    }
    Ok(())
}

/// Orders entries deterministically so exports do not depend on filesystem directory iteration order.
pub(super) fn deterministic_entries(entries: &[ImageEntry]) -> Vec<&ImageEntry> {
    #[cfg(windows)]
    {
        let mut ordered: Vec<(&ImageEntry, String)> =
            entries.iter().map(|e| (e, e.image.to_string_lossy().replace('\\', "/"))).collect();
        ordered.sort_by(|a, b| a.1.cmp(&b.1));
        ordered.into_iter().map(|(e, _)| e).collect()
    }
    #[cfg(not(windows))]
    {
        let mut ordered: Vec<&ImageEntry> = entries.iter().collect();
        ordered.sort_by(|a, b| a.image.as_os_str().cmp(b.image.as_os_str()));
        ordered
    }
}

/// Probes missing or zero image dimensions in parallel while enforcing the read guard.
pub(super) fn probe_entry_sizes(ordered: &[&ImageEntry]) -> Result<Vec<(u32, u32)>> {
    ordered
        .par_iter()
        .map(|e| e.size.filter(|&(w, h)| w > 0 && h > 0).map_or_else(|| probe_size(&e.image), Ok))
        .collect()
}

pub(super) fn validate_single_component(name: &str) -> Result<()> {
    let mut comps = Path::new(name).components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(_)), None) if !name.contains(['/', '\\', '\0']) => Ok(()),
        _ => Err(DataError::Config(format!("unsafe exported filename {name:?}"))),
    }
}

pub(super) fn clean_ext(p: &Path) -> String {
    let ext: String = image_extension(p).chars().filter(|c| c.is_ascii_alphanumeric()).collect();
    if ext.is_empty() { "jpg".to_string() } else { ext }
}

/// Picks the next stem not yet in `taken` (case-insensitively).
pub(crate) fn next_unique_stem(base: &str, taken: &mut HashSet<String>, n: &mut usize) -> String {
    loop {
        let stem = if *n == 0 { base.to_string() } else { format!("{base}_{}", *n) };
        *n += 1;
        if taken.insert(stem.to_lowercase()) {
            return stem;
        }
    }
}

/// Exclusively creates a placeholder file via `create_new(true)`. Returns `Ok(false)` on `AlreadyExists`.
pub(super) fn reserve_placeholder(path: &Path) -> Result<bool> {
    match std::fs::OpenOptions::new().write(true).create_new(true).open(path) {
        Ok(_placeholder) => Ok(true),
        Err(err) if err.kind() == ErrorKind::AlreadyExists => Ok(false),
        Err(err) => Err(DataError::io(path, err)),
    }
}

pub(super) enum LinkAttempt {
    Linked,
    CopyReserved,
    AlreadyExists,
}

/// Hard-links `link_src` to `dest` when `Some` (falling back to a copy placeholder), or reserves a copy
/// placeholder when `None`.
pub(super) fn reserve_image(link_src: Option<&Path>, dest: &Path) -> Result<LinkAttempt> {
    match link_src {
        Some(src) => match std::fs::hard_link(src, dest) {
            Ok(()) => Ok(LinkAttempt::Linked),
            Err(err) if err.kind() == ErrorKind::AlreadyExists => Ok(LinkAttempt::AlreadyExists),
            Err(err) if should_fallback_from_link(&err) => reserve_image(None, dest),
            Err(err) => Err(DataError::io(src, err)),
        },
        None => Ok(if reserve_placeholder(dest)? {
            LinkAttempt::CopyReserved
        } else {
            LinkAttempt::AlreadyExists
        }),
    }
}

/// Resolves a source path for hard-linking, checking the read guard before and after symlink resolution.
pub(super) fn resolve_link_source(from: &Path) -> Result<PathBuf> {
    crate::guard::check(from).map_err(|e| DataError::io(from, e))?;
    let meta = std::fs::symlink_metadata(from).map_err(|e| DataError::io(from, e))?;
    if meta.file_type().is_symlink() {
        let target = std::fs::canonicalize(from).map_err(|e| DataError::io(from, e))?;
        crate::guard::check(&target).map_err(|e| DataError::io(&target, e))?;
        Ok(target)
    } else {
        Ok(from.to_path_buf())
    }
}

fn should_fallback_from_link(e: &std::io::Error) -> bool {
    matches!(e.kind(), ErrorKind::CrossesDevices | ErrorKind::Unsupported | ErrorKind::PermissionDenied)
        || (cfg!(windows) && matches!(e.raw_os_error(), Some(1 | 17 | 50 | 1142)))
}

/// Writes `path` atomically via a unique sibling temporary file and rename.
pub(crate) fn write_file_atomic(
    path: &Path,
    write_fn: impl FnOnce(&mut BufWriter<std::fs::File>) -> Result<()>,
) -> Result<()> {
    let parent = crate::paths::parent_dir(path);
    let tmp = parent.join(format!(
        ".folo-tmp.{}-{}.tmp",
        std::process::id(),
        TMP_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)
        .map_err(|e| DataError::io(&tmp, e))?;

    let write_res = (|| -> Result<()> {
        let mut writer = BufWriter::with_capacity(256 << 10, file);
        write_fn(&mut writer)?;
        writer.flush().map_err(|e| DataError::io(&tmp, e))
    })();
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(err);
    }
    if let Err(err) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(DataError::io(path, err));
    }
    Ok(())
}

pub(crate) fn write_text_atomic(path: &Path, text: &str) -> Result<()> {
    write_file_atomic(path, |w| w.write_all(text.as_bytes()).map_err(|e| DataError::io(path, e)))
}

pub(super) fn write_lines_atomic<'a>(path: &Path, lines: impl IntoIterator<Item = &'a str>) -> Result<()> {
    let mut text = String::new();
    for line in lines {
        let _ = writeln!(text, "{line}");
    }
    write_text_atomic(path, &text)
}

/// The extension an image is written with: its own when readable, else inferred from file content.
pub(crate) fn image_extension(p: &Path) -> String {
    if crate::is_image_path(p) {
        return p.extension().map(|e| e.to_string_lossy().into_owned()).unwrap_or_default();
    }
    let mut head = Vec::with_capacity(64);
    if let Ok(f) = crate::guard::check(p).and_then(|_| std::fs::File::open(p)) {
        use std::io::Read;
        let _ = f.take(64).read_to_end(&mut head);
    }
    match image::guess_format(&head) {
        Ok(image::ImageFormat::Png) => "png",
        Ok(image::ImageFormat::Bmp) => "bmp",
        Ok(image::ImageFormat::WebP) => "webp",
        _ => "jpg",
    }
    .to_string()
}

fn unique_names<'a>(paths: impl Iterator<Item = &'a Path>) -> Vec<String> {
    let mut taken = HashSet::new();
    paths
        .map(|p| {
            let stem =
                p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "image".into());
            let mut n = 0;
            let candidate = next_unique_stem(&stem, &mut taken, &mut n);
            format!("{candidate}.{}", image_extension(p))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_unique_by_stem() {
        let paths = [Path::new("x/a.jpg"), Path::new("y/a.png"), Path::new("z/A.jpg"), Path::new("a_1.jpg")];
        assert_eq!(unique_names(paths.into_iter()), vec!["a.jpg", "a_1.png", "A_2.jpg", "a_1_1.jpg"]);
    }
}
