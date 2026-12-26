//! Safe, atomic, staged YOLO dataset export bridge ([`export_world_split_to_yolo`]) for box-annotated world
//! datasets.

use super::{FrameBox, load_world_boxes, parse_split_name};
use crate::bbox::BBox;
use crate::convert::{format_yolo_labels, format_yolo_yaml, mkdir, write_text_atomic};
use crate::dataset::Split;
use crate::dataset::labels::BoxDedup;
use crate::error::{DataError, Result};
use crate::image::{ImageFormat, is_image_path, write_image};
use crate::world::dataset::{WorldDataset, open_world};
use crate::world::{bail_cfg, bail_fmt, guard_io, strip_bom};
use rayon::prelude::*;
use std::fmt::Write as _;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static STAGE_SEQ: AtomicU64 = AtomicU64::new(0);

const EXPORT_LOCK_FILE: &str = ".folo-export.lock";

struct ExportLock {
    path: PathBuf,
}

impl ExportLock {
    fn acquire(out_dir: &Path) -> Result<Self> {
        let path = out_dir.join(EXPORT_LOCK_FILE);
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        let mut file = opts.open(&path).map_err(|e| {
            if e.kind() == ErrorKind::AlreadyExists {
                DataError::io(
                    &path,
                    std::io::Error::new(
                        ErrorKind::AlreadyExists,
                        format!(
                            "another export is already committing to {} ({EXPORT_LOCK_FILE} is held)",
                            crate::paths::shown(out_dir),
                        ),
                    ),
                )
            } else {
                DataError::io(&path, e)
            }
        })?;
        let _ = std::io::Write::write_all(&mut file, format!("pid={}\n", std::process::id()).as_bytes());
        Ok(ExportLock { path })
    }
}

impl Drop for ExportLock {
    fn drop(&mut self) {
        for _ in 0..11 {
            match std::fs::remove_file(&self.path) {
                Ok(()) => break,
                Err(e)
                    if e.kind() == ErrorKind::PermissionDenied
                        || (cfg!(windows) && e.raw_os_error() == Some(32)) =>
                {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                Err(_) => break,
            }
        }
    }
}

struct ExistingYoloYaml {
    classes: Vec<String>,
    splits: [bool; 3],
}

fn sanitize_filename_component(s: &str) -> String {
    let out: String =
        s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).collect();
    if out.is_empty() { "ep".into() } else { out }
}

fn parse_existing_yolo_yaml(yaml_path: &Path) -> Result<ExistingYoloYaml> {
    guard_io(yaml_path)?;
    let shown = crate::paths::shown(yaml_path);
    let text = std::fs::read_to_string(yaml_path).map_err(|e| DataError::io(yaml_path, e))?;
    let v: serde_yaml::Value = serde_yaml::from_str(strip_bom(&text))
        .map_err(|e| DataError::Format(format!("{shown}: invalid YAML: {e}")))?;
    if !v.is_mapping() {
        bail_fmt!("{shown}: expected a mapping at the top level");
    }
    if v.get("path").is_some_and(|p| !p.is_null() && !matches!(p.as_str(), Some("" | "." | "./"))) {
        bail_cfg!("{shown}: existing data.yaml declares unsupported `path` entry");
    }
    if v.get("valid").is_some_and(|p| !p.is_null()) {
        bail_cfg!(
            "{shown}: existing data.yaml declares unsupported `valid` split key (expected canonical `val: images/val`)"
        );
    }
    let mut splits = [false; 3];
    for split in Split::ALL {
        let key = split.as_str();
        let Some(val) = v.get(key).filter(|val| !val.is_null()) else { continue };
        let expected = format!("images/{key}");
        if val.as_str() != Some(expected.as_str()) {
            bail_cfg!(
                "{shown}: existing data.yaml declares unsupported `{key}` split path (expected \"{expected}\")"
            );
        }
        splits[split as usize] = true;
    }
    Ok(ExistingYoloYaml { classes: parse_yaml_class_names(&v, &shown)?, splits })
}

fn parse_yaml_class_names(v: &serde_yaml::Value, shown: &str) -> Result<Vec<String>> {
    let ferr = |msg: &str| DataError::Format(format!("{shown}: {msg}"));
    match v.get("names").ok_or_else(|| ferr("existing data.yaml is missing `names`"))? {
        serde_yaml::Value::Sequence(seq) => seq
            .iter()
            .map(|item| item.as_str().map(str::to_string).ok_or_else(|| ferr("non-string entry in `names`")))
            .collect(),
        serde_yaml::Value::Mapping(map) => {
            let mut indexed = map
                .iter()
                .map(|(k, val)| {
                    let raw = k.as_u64().ok_or_else(|| ferr("non-integer key in `names`"))?;
                    let idx = usize::try_from(raw)
                        .map_err(|_| ferr(&format!("`names` index {raw} overflows usize")))?;
                    let name = val.as_str().ok_or_else(|| ferr("non-string value in `names`"))?;
                    Ok((idx, name.to_string()))
                })
                .collect::<Result<Vec<_>>>()?;
            indexed.sort_by_key(|(idx, _)| *idx);
            if let Some((expected, (idx, _))) = indexed.iter().enumerate().find(|(e, (i, _))| i != e) {
                bail_fmt!("{shown}: non-contiguous `names` index {idx} (expected {expected})");
            }
            Ok(indexed.into_iter().map(|(_, n)| n).collect())
        }
        _ => bail_fmt!("{shown}: `names` must be a sequence or integer-keyed mapping"),
    }
}

fn dir_is_empty_or_missing(dir: &Path) -> Result<bool> {
    match std::fs::read_dir(dir) {
        Ok(mut rd) => rd.next().transpose().map(|o| o.is_none()).map_err(|e| DataError::io(dir, e)),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(true),
        Err(e) => Err(DataError::io(dir, e)),
    }
}

fn dir_has_only_marker(dir: &Path) -> bool {
    std::fs::read_dir(dir).is_ok_and(|mut rd| {
        rd.all(|e| matches!(e, Ok(entry) if entry.file_name() == crate::unfinished::MARKER))
    })
}

/// Returns `true` when `dir` exists as a directory and contains at least one supported readable image file
/// (matching `folo_data::open`'s requirement for a non-empty `train` or `val` split).
fn split_dir_has_supported_image(dir: &Path) -> Result<bool> {
    guard_io(dir)?;
    Ok(dir.is_dir()
        && walkdir::WalkDir::new(dir)
            .follow_links(true)
            .into_iter()
            .filter_entry(|e| !e.file_type().is_dir() || crate::guard::check(e.path()).is_ok())
            .flatten()
            .any(|e| {
                e.file_type().is_file() && is_image_path(e.path()) && crate::guard::check(e.path()).is_ok()
            }))
}

/// Ensures `out_dir/<name>` (if it already exists) is a directory whose canonical path stays strictly
/// inside `canon_out`, refusing symlinks/junctions escaping `out_dir`.
fn check_parent_dir_inside(out_dir: &Path, canon_out: &Path, name: &str) -> Result<(PathBuf, bool)> {
    let dir = out_dir.join(name);
    match std::fs::symlink_metadata(&dir) {
        Ok(_) => {
            let canon = std::fs::canonicalize(&dir).map_err(|e| DataError::io(&dir, e))?;
            if !canon.starts_with(canon_out) || canon == *canon_out {
                bail_cfg!(
                    "refusing to write outside output directory {}: {} resolves outside root",
                    crate::paths::shown(out_dir),
                    crate::paths::shown(&dir),
                );
            }
            if !canon.is_dir() {
                bail_cfg!("expected {} to be a directory", crate::paths::shown(&dir));
            }
            Ok((dir, true))
        }
        Err(e) if e.kind() == ErrorKind::NotFound => Ok((dir, false)),
        Err(e) => Err(DataError::io(&dir, e)),
    }
}

fn ensure_target_absent(target: &Path, split_str: &str, out_dir: &Path) -> Result<()> {
    match std::fs::symlink_metadata(target) {
        Ok(_) => bail_cfg!("YOLO split {split_str:?} already exists in {}", crate::paths::shown(out_dir)),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(()),
        Err(e) => Err(DataError::io(target, e)),
    }
}

#[derive(Default)]
struct SplitStageGuard {
    dirs: [Option<PathBuf>; 4],
    remove_empty_parents: Vec<PathBuf>,
}

impl SplitStageGuard {
    fn disarm(&mut self) {
        self.dirs = Default::default();
        self.remove_empty_parents.clear();
    }
}

impl Drop for SplitStageGuard {
    fn drop(&mut self) {
        for p in self.dirs.iter().flatten() {
            let _ = std::fs::remove_dir_all(p);
        }
        for parent in &self.remove_empty_parents {
            let _ = std::fs::remove_dir(parent);
        }
    }
}

fn dedup_frame_boxes_as_bboxes(boxes: &[FrameBox]) -> Vec<BBox> {
    let mut out = Vec::with_capacity(boxes.len());
    let mut dedup = BoxDedup::new(boxes.len());
    for fb in boxes {
        let b = fb.to_bbox().clipped();
        if b.w <= 0.0 || b.h <= 0.0 {
            continue;
        }
        if !dedup.is_dup(&out, &b) {
            out.push(b);
        }
    }
    out
}

/// Exports a box-annotated world dataset split into a standard FOLO/YOLO detection dataset directory
/// (`data.yaml`, `images/<split>/`, `labels/<split>/`) and returns the number of exported frames.
///
/// May be called once for a fresh directory (e.g. `"train"` or `"val"`) or repeatedly into the same
/// `out_dir` across distinct splits (`"train"`, `"val"`, `"test"`) sharing identical classes to build a
/// complete multi-split YOLO dataset for apples-to-apples detector benchmarks.
pub fn export_world_split_to_yolo(
    world_root: &Path,
    split: &str,
    out_dir: &Path,
    frame_stride: usize,
) -> Result<usize> {
    if frame_stride == 0 {
        bail_cfg!("frame_stride must be at least 1");
    }
    let split_enum = parse_split_name(split)?;
    let loaded = open_world(world_root)?;
    let ds = loaded.split(split_enum);
    if ds.is_empty() {
        bail_cfg!(
            "world dataset at {} has zero episodes in split {split:?}",
            crate::paths::shown(&loaded.root)
        );
    }
    let sidecar = load_world_boxes(&loaded.root, split)?.ok_or_else(|| {
        DataError::Format(format!(
            "world dataset at {} is missing {split}_boxes.json sidecar",
            crate::paths::shown(&loaded.root)
        ))
    })?;
    if sidecar.classes.is_empty() {
        bail_fmt!("world box sidecar for split {split:?} declares zero classes");
    }

    // Validate unique episode IDs and exact episode/frame alignment upfront before touching out_dir.
    let aligned = sidecar.align_to_dataset(ds, Some(split))?;
    let mut jobs: Vec<(usize, usize, String, Vec<BBox>)> = Vec::new();
    for (ep, ep_boxes) in aligned.into_iter().enumerate() {
        let safe_id = sanitize_filename_component(ds.episode_id(ep));
        for frame_idx in (0..ep_boxes.len()).step_by(frame_stride) {
            jobs.push((
                ep,
                frame_idx,
                format!("ep{ep:06}_{safe_id}_f{frame_idx:06}"),
                dedup_frame_boxes_as_bboxes(&ep_boxes[frame_idx]),
            ));
        }
    }

    let split_str = split_enum.as_str();
    crate::unfinished::check(out_dir)?;
    let yaml_path = out_dir.join("data.yaml");

    let (claim, lock, existing_splits) = if dir_is_empty_or_missing(out_dir)? {
        if split_enum == Split::Test {
            bail_cfg!(
                "cannot export \"test\" split into a fresh YOLO directory without an existing \"train\" or \"val\" split"
            );
        }
        let claim = crate::unfinished::claim(out_dir)?;
        let lock = match ExportLock::acquire(out_dir) {
            Ok(lock) => lock,
            Err(err) => {
                if dir_has_only_marker(claim.dir()) {
                    let _ = claim.finish();
                }
                return Err(err);
            }
        };
        (Some(claim), lock, [false; 3])
    } else {
        // Check `.folo-unfinished` before acquiring ExportLock so we never stall a fresh claim's rollback.
        crate::unfinished::check(out_dir)?;
        let lock = ExportLock::acquire(out_dir)?;
        // Re-check `.folo-unfinished` after acquiring the lock in case a fresh writer raced in.
        crate::unfinished::check(out_dir)?;
        guard_io(&yaml_path)?;
        if !yaml_path.is_file() {
            bail_cfg!("output directory {} is non-empty and has no data.yaml", crate::paths::shown(out_dir));
        }
        let existing = parse_existing_yolo_yaml(&yaml_path)?;
        if existing.classes != sidecar.classes {
            bail_cfg!(
                "existing data.yaml classes {:?} do not match world box classes {:?}",
                existing.classes,
                sidecar.classes
            );
        }
        if existing.splits[split_enum as usize] {
            bail_cfg!("YOLO split {split_str:?} already exists in {}", crate::paths::shown(out_dir));
        }
        if split_enum == Split::Test {
            let mut has_train_or_val = false;
            for req in [Split::Train, Split::Val] {
                if existing.splits[req as usize]
                    && split_dir_has_supported_image(&out_dir.join("images").join(req.as_str()))?
                {
                    has_train_or_val = true;
                    break;
                }
            }
            if !has_train_or_val {
                bail_cfg!(
                    "cannot export \"test\" split into a YOLO directory without a committed \"train\" or \"val\" split containing at least one supported image"
                );
            }
        }
        (None, lock, existing.splits)
    };

    let stage_result = (|| -> Result<usize> {
        let canon_out = std::fs::canonicalize(out_dir).map_err(|e| DataError::io(out_dir, e))?;
        let (images_parent, images_existed) = check_parent_dir_inside(out_dir, &canon_out, "images")?;
        let (labels_parent, labels_existed) = check_parent_dir_inside(out_dir, &canon_out, "labels")?;

        let img_dir = images_parent.join(split_str);
        let lbl_dir = labels_parent.join(split_str);
        ensure_target_absent(&img_dir, split_str, out_dir)?;
        ensure_target_absent(&lbl_dir, split_str, out_dir)?;

        let mut remove_empty_parents = Vec::new();
        for (parent, existed) in [(&images_parent, images_existed), (&labels_parent, labels_existed)] {
            if !existed {
                mkdir(parent)?;
                remove_empty_parents.push(parent.clone());
            }
        }
        // Re-verify canonicalized parents after any creation.
        let _ = check_parent_dir_inside(out_dir, &canon_out, "images")?;
        let _ = check_parent_dir_inside(out_dir, &canon_out, "labels")?;

        let tag = format!(
            ".folo-tmp-{split_str}-{}-{}",
            std::process::id(),
            STAGE_SEQ.fetch_add(1, Ordering::Relaxed)
        );
        let (stage_img, stage_lbl) = (images_parent.join(&tag), labels_parent.join(&tag));

        let mut guard = SplitStageGuard { dirs: Default::default(), remove_empty_parents };
        for (i, stage) in [&stage_img, &stage_lbl].into_iter().enumerate() {
            std::fs::create_dir(stage).map_err(|e| DataError::io(stage, e))?;
            guard.dirs[i] = Some(stage.clone());
        }

        jobs.par_iter().try_for_each(|(ep, frame_idx, stem, boxes)| -> Result<()> {
            write_image(
                &ds.get_frame(*ep, *frame_idx)?,
                &stage_img.join(format!("{stem}.png")),
                ImageFormat::Png,
            )?;
            let lbl_path = stage_lbl.join(format!("{stem}.txt"));
            std::fs::write(&lbl_path, format_yolo_labels(boxes)).map_err(|e| DataError::io(&lbl_path, e))
        })?;

        for (i, (stage, target)) in [(stage_img, img_dir), (stage_lbl, lbl_dir)].into_iter().enumerate() {
            ensure_target_absent(&target, split_str, out_dir)?;
            std::fs::rename(&stage, &target).map_err(|e| DataError::io(&target, e))?;
            (guard.dirs[i], guard.dirs[i + 2]) = (None, Some(target));
        }

        // Emit committed splits from existing data.yaml plus the newly promoted split in canonical order.
        let mut splits_yaml = String::new();
        for s in Split::ALL {
            if s == split_enum || existing_splits[s as usize] {
                let s_name = s.as_str();
                let _ = writeln!(splits_yaml, "{s_name}: images/{s_name}");
            }
        }
        let safe_root: String = loaded
            .root
            .display()
            .to_string()
            .chars()
            .map(|c| if c == '\r' || c == '\n' { ' ' } else { c })
            .collect();
        let header = format!("# exported by FOLO world box bridge from {safe_root}");
        let yaml = format_yolo_yaml(&header, &splits_yaml, &sidecar.classes);
        write_text_atomic(&yaml_path, &yaml)?;

        guard.disarm();
        Ok(jobs.len())
    })();

    // Release the per-destination lockfile before checking `dir_has_only_marker` or finishing the
    // `.folo-unfinished` claim so `.folo-export.lock` never interferes with marker cleanup.
    drop(lock);

    match stage_result {
        Ok(n) => {
            if let Some(c) = claim {
                c.finish()?;
            }
            Ok(n)
        }
        Err(err) => {
            // If we claimed a fresh directory and rolled back all staged artifacts cleanly,
            // release the marker so a retry into the same empty directory succeeds.
            if let Some(c) = claim
                && dir_has_only_marker(c.dir())
            {
                let _ = c.finish();
            }
            Err(err)
        }
    }
}
