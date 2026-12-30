//! Format conversion (`folo dataset convert`), COCO export ([`export_coco`]), and Pascal VOC export ([`export_voc`]).

mod coco;
mod voc;

pub use coco::{CocoExportOptions, CocoExportReport, CocoImageMode, CocoSplitReport, export_coco};
pub use voc::{VocExportOptions, VocExportReport, VocImageMode, VocSplitReport, export_voc};

use crate::bbox::BBox;
use crate::dataset::soft_scores::{SOFT_SCORES_FILE, format_sidecar_row, validate_entry_weights};
use crate::dataset::{Dataset, ImageEntry, LoadedDataset, is_plain_name};
use crate::error::{DataError, Result, bail_cfg};
use crate::image::probe_size;
use crate::{Format, Split};
use rayon::prelude::*;
use std::collections::HashSet;
use std::fmt::Write as _;
use std::io::{BufReader, BufWriter, ErrorKind, Write as _};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// How many threads create small text files at a time. Windows usually scans every new file for viruses, and those
/// scans wait for each other: with 28 threads, 2000 label files took 1.4 times as long as with 4.
const TEXT_WRITERS: usize = if cfg!(windows) { 4 } else { usize::MAX };
/// Holds most images whole, where [`std::io::copy`] alone reads and writes 8 KB at a time.
const COPY_BUFFER: usize = 256 << 10;

/// `write(0)` to `write(n - 1)`, which create small files, on up to [`TEXT_WRITERS`] threads. The error, if any, is the
/// first one in order; files after one that failed are skipped.
fn write_texts<T: Send>(n: usize, write: impl Fn(usize) -> Result<T> + Send + Sync) -> Result<Vec<T>> {
    let min_len = (n / TEXT_WRITERS).max(1);
    // Files before the first failure so far still get their turn, because an earlier one may fail too.
    let failed = AtomicUsize::new(usize::MAX);
    let write = |i| {
        (i < failed.load(Ordering::Relaxed)).then(|| {
            write(i).inspect_err(|_| {
                failed.fetch_min(i, Ordering::Relaxed);
            })
        })
    };
    let written: Vec<_> = (0..n).into_par_iter().with_min_len(min_len).map(write).collect();
    // Whatever was skipped comes after an error.
    written.into_iter().flatten().collect()
}

crate::data_structs! {
    /// What [`convert`] wrote.
    Converted {
        pub root: PathBuf => "Output root.",
        pub format: Format => "Output format.",
        pub splits: [usize; 3] => "Images written per split `[train, val, test]`.",
        pub boxes: usize => "Boxes written.",
    }
}

/// Writes `ds` to `out` in `to` format (`Yolo`, `Coco`, or `Voc`).
pub fn convert(ds: &LoadedDataset, out: &Path, to: Format) -> Result<Converted> {
    if to == Format::Auto {
        bail_cfg!("convert needs a target format (yolo, coco, or voc)");
    }
    let [train, val, test] = ds.split_sizes();
    if train + val + test == 0 {
        bail_cfg!("nothing to convert: {} has no readable images", crate::paths::shown(&ds.root));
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
            bail_cfg!(
                "a YOLO dataset needs train or val images, and this one only has test images (convert to coco instead)"
            );
        }
        _ => {}
    }

    for split in Split::ALL {
        for e in ds.split(split).entries() {
            validate_entry_weights(e)?;
        }
    }
    let split_slices = std::array::from_fn(|i| ds.split(Split::ALL[i]).entries());
    let (splits, boxes, _) = write_yolo_dataset(
        out,
        split_slices,
        &ds.classes,
        &format!("# converted by FOLO from {}", ds.root.display()),
        |items| {
            let names = unique_names(items.iter().map(|e| e.image.as_path()));
            (names.into_iter().map(|(s, ext)| (s, ext, false)).collect(), 0)
        },
    )?;
    Ok(Converted { root: out.to_path_buf(), format: to, splits, boxes })
}

pub(crate) trait YoloSplitItem: Sync {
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

fn open_exclusive(path: &Path) -> std::io::Result<std::fs::File> {
    std::fs::OpenOptions::new().write(true).create_new(true).open(path)
}

fn copy_exclusive(from: &Path, to: &Path) -> Result<()> {
    crate::guard::check(from).map_err(|e| DataError::io(from, e))?;
    let src = std::fs::File::open(from).map_err(|e| DataError::io(from, e))?;
    let mut dst = open_exclusive(to).map_err(|e| DataError::io(to, e))?;
    let mut src = BufReader::with_capacity(COPY_BUFFER, src);
    std::io::copy(&mut src, &mut dst).map_err(|e| DataError::io(to, e))?;
    Ok(())
}

fn write_exclusive(to: &Path, content: &[u8]) -> Result<()> {
    open_exclusive(to).and_then(|mut dst| dst.write_all(content)).map_err(|e| DataError::io(to, e))
}

/// Removes a file just created, closed first because Windows keeps open ones.
fn discard(file: std::fs::File, path: &Path) {
    {
        let _closed = file;
    }
    let _ = std::fs::remove_file(path);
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
                match open_exclusive(&img_path) {
                    Ok(mut img_file) => {
                        let mut src =
                            std::fs::File::open(&entry.image).map_err(|e| DataError::io(&entry.image, e))?;
                        std::io::copy(&mut src, &mut img_file).map_err(|e| DataError::io(&img_path, e))?;
                        lbl_file.write_all(label_text.as_bytes()).map_err(|e| DataError::io(&lbl_path, e))?;
                        return Ok((candidate, n > 0));
                    }
                    Err(e) => {
                        discard(lbl_file, &lbl_path);
                        if e.kind() != ErrorKind::AlreadyExists {
                            return Err(DataError::io(&img_path, e));
                        }
                    }
                }
            }
            Err(e) if e.kind() != ErrorKind::AlreadyExists => return Err(DataError::io(&lbl_path, e)),
            Err(_) => {}
        }
        n += 1;
        candidate = format!("{initial_stem}_{n}");
    }
}

/// Claims `out` and writes YOLO `images/`, `labels/`, `data.yaml`, and optional `soft_scores.jsonl`.
/// Returns `(split_counts, total_boxes, renamed_collisions)`.
pub(crate) fn write_yolo_dataset<T: YoloSplitItem>(
    out: &Path,
    splits: [&[T]; 3],
    classes: &[String],
    yaml_header: &str,
    resolve_names: impl Fn(&[T]) -> (Vec<(String, String, bool)>, usize),
) -> Result<([usize; 3], usize, usize)> {
    let claim = crate::unfinished::claim(out)?;
    let (mut split_counts, mut boxes, mut renamed) = ([0usize; 3], 0usize, 0usize);
    let (mut yaml_splits, mut sidecar) = (String::new(), String::new());
    for split in Split::ALL {
        let items = splits[split as usize];
        if items.is_empty() {
            continue;
        }
        let (img_dir, lbl_dir) =
            (out.join("images").join(split.as_str()), out.join("labels").join(split.as_str()));
        mkdir(&img_dir)?;
        mkdir(&lbl_dir)?;
        let (resolved, split_renames) = resolve_names(items);
        renamed += split_renames;
        if resolved.iter().any(|(stem, _, _)| !stem.is_ascii()) {
            for (item, (stem, ext, already_renamed)) in items.iter().zip(&resolved) {
                let (final_stem, os_renamed) =
                    write_entry_resolving_os_aliases(item.entry(), stem, ext, &img_dir, &lbl_dir)?;
                renamed += usize::from(os_renamed && !already_renamed);
                append_sidecar_row(&mut sidecar, item.entry().weights.as_deref(), || {
                    format!("images/{split}/{final_stem}{ext}")
                })?;
            }
        } else {
            items.par_iter().zip(&resolved).try_for_each(|(item, (stem, ext, _))| {
                copy_exclusive(&item.entry().image, &img_dir.join(format!("{stem}{ext}")))
            })?;
            write_texts(items.len(), |i| {
                let text = format_yolo_labels(&items[i].entry().boxes);
                write_exclusive(&lbl_dir.join(format!("{}.txt", resolved[i].0)), text.as_bytes())
            })?;
            for (item, (stem, ext, _)) in items.iter().zip(&resolved) {
                append_sidecar_row(&mut sidecar, item.entry().weights.as_deref(), || {
                    format!("images/{split}/{stem}{ext}")
                })?;
            }
        }
        let _ = writeln!(yaml_splits, "{split}: images/{split}");
        split_counts[split as usize] = items.len();
        boxes += items.iter().map(|item| item.entry().boxes.len()).sum::<usize>();
    }
    mkdir(out)?;
    write_exclusive(&out.join("data.yaml"), format_yolo_yaml(yaml_header, &yaml_splits, classes).as_bytes())?;
    if !sidecar.is_empty() {
        write_exclusive(&out.join(SOFT_SCORES_FILE), sidecar.as_bytes())?;
    }
    claim.finish()?;
    Ok((split_counts, boxes, renamed))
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
                bail_cfg!("cannot export image path containing NUL byte: {}", e.image.display());
            }
            for b in &e.boxes {
                if (b.class as usize) >= nc {
                    bail_cfg!(
                        "cannot export {}: box class {} is out of range for {nc} classes",
                        crate::paths::shown(&e.image),
                        b.class,
                    );
                }
                if ![b.cx, b.cy, b.w, b.h].iter().all(|v| v.is_finite()) || b.w < 0.0 || b.h < 0.0 {
                    bail_cfg!(
                        "cannot export {}: invalid box coordinates ({}, {}, {}, {})",
                        crate::paths::shown(&e.image),
                        b.cx,
                        b.cy,
                        b.w,
                        b.h
                    );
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

pub(crate) fn validate_single_component(name: &str) -> Result<()> {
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

pub(super) type MaterializedImages = (Vec<(String, String)>, usize, usize);

/// Where the XML of each image goes, and its text by position and image file name.
pub(super) type XmlFiles<'a> = (&'a Path, &'a (dyn Fn(usize, &str) -> String + Sync));

/// Creates a file for every image under a unique `(stem, file_name)` (plus its XML when there is `xml`), hard-links
/// when `link` is set (falling back to copy), and copies the remaining images. Returns `(targets, linked, copied)`.
pub(super) fn reserve_and_materialize_images(
    ordered: &[&ImageEntry],
    img_dir: &Path,
    xml: Option<XmlFiles<'_>>,
    link: bool,
    materialize_images: bool,
    taken: &mut HashSet<String>,
    sanitize: impl Fn(&Path) -> (String, String) + Sync,
) -> Result<MaterializedImages> {
    // Creates the files of image `i`, or returns `None` when there is a file with that name.
    let reserve = |i: usize, stem: &str, file_name: &str| -> Result<Option<Reserved>> {
        let image = &ordered[i].image;
        let link_src = (materialize_images && link).then(|| resolve_link_source(image)).transpose()?;
        validate_single_component(file_name)?;
        let mut xml_dest = None;
        if let Some((dir, text)) = xml {
            let xml_name = format!("{stem}.xml");
            validate_single_component(&xml_name)?;
            let dest = dir.join(xml_name);
            if !create_with(&dest, |file| file.write_all(text(i, file_name).as_bytes()))? {
                return Ok(None);
            }
            xml_dest = Some(dest);
        }
        if !materialize_images {
            return Ok(Some(Reserved::Nothing));
        }
        let img_dest = img_dir.join(file_name);
        let reserved = match reserve_image(link_src.as_deref(), &img_dest) {
            Ok(LinkAttempt::Linked) => return Ok(Some(Reserved::Linked)),
            Ok(LinkAttempt::CopyReserved) => {
                return Ok(Some(Reserved::Copy(link_src.unwrap_or_else(|| image.clone()), img_dest)));
            }
            Ok(LinkAttempt::AlreadyExists) => Ok(None),
            Err(err) => Err(err),
        };
        if let Some(x) = xml_dest {
            let _ = std::fs::remove_file(x);
        }
        reserved
    };

    let names: Vec<(String, String)> = ordered.par_iter().map(|e| sanitize(&e.image)).collect();
    // Names that no file system confuses are chosen before there are files, which can then be created in any order.
    let plain = names.iter().all(|(stem, ext)| is_plain_name(format!("{stem}.{ext}").as_bytes()));
    let mut made: Vec<Option<(String, String, Reserved)>> = if plain {
        let targets: Vec<(String, String)> = names
            .iter()
            .map(|(base, ext)| {
                let stem = next_unique_stem(base, taken, &mut 0);
                let file_name = format!("{stem}.{ext}");
                (stem, file_name)
            })
            .collect();
        let reserved = write_texts(targets.len(), |i| reserve(i, &targets[i].0, &targets[i].1))?;
        targets.into_iter().zip(reserved).map(|((s, f), r)| r.map(|r| (s, f, r))).collect()
    } else {
        names.iter().map(|_| None).collect()
    };
    for (i, (slot, (base, ext))) in made.iter_mut().zip(&names).enumerate() {
        let mut n = 0usize;
        while slot.is_none() {
            let stem = next_unique_stem(base, taken, &mut n);
            let file_name = format!("{stem}.{ext}");
            *slot = reserve(i, &stem, &file_name)?.map(|r| (stem, file_name, r));
        }
    }

    let (mut targets, mut copy_jobs, mut linked) = (Vec::with_capacity(made.len()), Vec::new(), 0usize);
    for (stem, file_name, reserved) in made.into_iter().flatten() {
        match reserved {
            Reserved::Linked => linked += 1,
            Reserved::Copy(src, dest) => copy_jobs.push((src, dest)),
            Reserved::Nothing => {}
        }
        targets.push((stem, file_name));
    }
    copy_jobs.par_iter().try_for_each(|(src, dest)| copy(src, dest))?;
    Ok((targets, linked, copy_jobs.len()))
}

/// What [`reserve_and_materialize_images`] did for an image.
enum Reserved {
    Linked,
    /// Created an empty file to copy the image over: source, destination.
    Copy(PathBuf, PathBuf),
    Nothing,
}

/// Creates `path` and fills it with `write`, unless it exists. Nothing is left of a file that could not be filled.
fn create_with(path: &Path, write: impl FnOnce(&mut std::fs::File) -> std::io::Result<()>) -> Result<bool> {
    match open_exclusive(path) {
        Ok(mut file) => match write(&mut file) {
            Ok(()) => Ok(true),
            Err(e) => {
                discard(file, path);
                Err(DataError::io(path, e))
            }
        },
        Err(err) if err.kind() == ErrorKind::AlreadyExists => Ok(false),
        Err(err) => Err(DataError::io(path, err)),
    }
}

enum LinkAttempt {
    Linked,
    CopyReserved,
    AlreadyExists,
}

fn reserve_image(link_src: Option<&Path>, dest: &Path) -> Result<LinkAttempt> {
    match link_src {
        Some(src) => match std::fs::hard_link(src, dest) {
            Ok(()) => Ok(LinkAttempt::Linked),
            Err(err) if err.kind() == ErrorKind::AlreadyExists => Ok(LinkAttempt::AlreadyExists),
            Err(err) if should_fallback_from_link(&err) => reserve_image(None, dest),
            Err(err) => Err(DataError::io(src, err)),
        },
        None => Ok(if create_with(dest, |_| Ok(()))? {
            LinkAttempt::CopyReserved
        } else {
            LinkAttempt::AlreadyExists
        }),
    }
}

fn resolve_link_source(from: &Path) -> Result<PathBuf> {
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

fn unique_names<'a>(paths: impl Iterator<Item = &'a Path>) -> Vec<(String, String)> {
    let mut taken = HashSet::new();
    paths
        .map(|p| {
            let stem =
                p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "image".into());
            (next_unique_stem(&stem, &mut taken, &mut 0), format!(".{}", image_extension(p)))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_unique_by_stem() {
        let paths = [Path::new("x/a.jpg"), Path::new("y/a.png"), Path::new("z/A.jpg"), Path::new("a_1.jpg")];
        let got: Vec<String> =
            unique_names(paths.into_iter()).into_iter().map(|(s, e)| format!("{s}{e}")).collect();
        assert_eq!(got, vec!["a.jpg", "a_1.png", "A_2.jpg", "a_1_1.jpg"]);
    }

    #[test]
    fn a_file_that_cannot_be_filled_is_removed() {
        let dir = folo_test_support::TestDir::new("convert-create");
        let path = dir.join("a.xml");
        let full = |file: &mut std::fs::File| {
            file.write_all(b"<annotation>")?;
            Err(ErrorKind::StorageFull.into())
        };
        assert!(create_with(&path, full).unwrap_err().to_string().contains("a.xml"));
        assert!(!path.exists());
        assert!(create_with(&path, |file| file.write_all(b"whole")).unwrap());
        // A file that was there before is neither changed nor removed.
        assert!(!create_with(&path, full).unwrap());
        assert_eq!(std::fs::read(&path).unwrap(), b"whole");
    }

    #[test]
    fn text_writers_stop_after_the_first_error_in_order() {
        let (n, tried) = (100_000, AtomicUsize::new(0));
        let got = write_texts(n, |i| {
            tried.fetch_add(1, Ordering::Relaxed);
            if i == 40 || i % 1000 == 999 { Err(DataError::Config(format!("text {i}"))) } else { Ok(i) }
        });
        assert_eq!(got.unwrap_err().to_string(), DataError::Config("text 40".into()).to_string());
        assert!(tried.into_inner() < n);
        assert!(write_texts(n, Ok).unwrap().into_iter().eq(0..n));
    }
}
