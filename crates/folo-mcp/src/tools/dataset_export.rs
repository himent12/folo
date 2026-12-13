//! `dataset_export`: spec-compliant COCO instances JSON export (`folo_data::convert::export_coco`) for
//! registered datasets, supporting split filtering, `copy` / `link` / `reference` image modes, confinement, and
//! safe cleanup on failure.

use std::path::{Path, PathBuf};

use folo_api::{Split, Splits};
use folo_data::convert::{CocoExportOptions, CocoImageMode, export_coco};
use folo_data::{DataError, LoadedDataset};
use http::StatusCode;

use super::curate::{allocate_unique_dir, data_error, open_checked, slug, to_data_format, to_data_split};
use super::dispatch::run_blocking;
use super::results::{Output, enum_word, out};
use crate::errors::{Error, invalid_arguments};
use crate::paths::PathPolicy;
use crate::server::Inner;
use crate::types::*;

fn resolve_target(dir: &Path) -> Option<PathBuf> {
    std::fs::canonicalize(dir).ok().or_else(|| crate::paths::resolve_nonexistent(dir, 0))
}

/// Enforces `--confine` on a caller-supplied export destination with a write-specific hint.
fn check_export_out_inside(paths: &PathPolicy, dir: &Path) -> Result<(), Error> {
    paths.check_dir_inside(dir).map_err(|err| {
        if err.body.code == "path_outside_data_dir" {
            err.hint(
                "pick an output directory inside --data-dir, omit `out` to export under <data_dir>/exports/, \
                 or restart without --confine",
            )
        } else {
            err
        }
    })
}

/// Checks that `dir` does not lie inside (or, when `forbid_parent` is true, enclose) the input dataset or its
/// source folders.
fn check_no_input_overlap(
    dir: &Path,
    input: &Path,
    ds: &LoadedDataset,
    forbid_parent: bool,
) -> Result<(), Error> {
    let Some(canon_out) = resolve_target(dir) else { return Ok(()) };
    let input_dir = if input.is_dir() {
        input.to_path_buf()
    } else {
        let abs = folo_data::paths::normalize(input);
        abs.parent().map_or(abs.clone(), Path::to_path_buf)
    };
    for p in ds.sources.iter().map(PathBuf::as_path).chain([ds.root.as_path(), input_dir.as_path()]) {
        if let Ok(canon_in) = std::fs::canonicalize(p)
            && (canon_out.starts_with(&canon_in) || (forbid_parent && canon_in.starts_with(&canon_out)))
        {
            let (out_s, in_s) = (folo_api::json::path(dir), folo_api::json::path(p));
            return Err(invalid_arguments(if forbid_parent {
                format!("out ({out_s}) overlaps the input dataset ({in_s}); pick a separate output folder")
            } else {
                format!(
                    "default export folder ({out_s}) lies inside the input dataset ({in_s}); pass an explicit `out` outside it"
                )
            }));
        }
    }
    Ok(())
}

/// Refuses an existing file or non-empty directory before starting export.
fn ensure_empty_export_target(out_dir: &Path) -> Result<(), Error> {
    let p = folo_api::json::path(out_dir);
    let exists_err = |why: &str| {
        Error::new(StatusCode::CONFLICT, "output_exists", format!("{p} already exists and {why}"))
    };
    match std::fs::symlink_metadata(out_dir) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(Error::internal(format!("{p}: {e}"))),
        Ok(m) if !m.is_dir() => Err(exists_err("is not a folder")),
        Ok(_) => {
            let empty = std::fs::read_dir(out_dir)
                .map_err(|e| Error::internal(format!("{p}: {e}")))?
                .next()
                .is_none();
            empty.then_some(()).ok_or_else(|| exists_err("is not empty"))
        }
    }
}

fn export_error(e: DataError) -> Error {
    match &e {
        DataError::Io { source, .. }
            if matches!(
                source.kind(),
                std::io::ErrorKind::AlreadyExists | std::io::ErrorKind::DirectoryNotEmpty
            ) =>
        {
            Error::new(StatusCode::CONFLICT, "output_exists", e.to_string())
        }
        DataError::Io { .. } => Error::internal(e.to_string()),
        DataError::Config(m) => Error::new(StatusCode::BAD_REQUEST, "invalid_dataset", m.clone()),
        _ => data_error(e),
    }
}

impl Inner {
    pub(super) async fn dataset_export(&self, a: DatasetExportArgs) -> Result<Output, Error> {
        let DatasetExportFormat::Coco = a.format;
        let explicit_out = a
            .out
            .map(|raw| {
                if raw.trim().is_empty() {
                    return Err(invalid_arguments("out must not be empty"));
                }
                let p = Path::new(&raw);
                Ok(if p.is_absolute() { p.to_path_buf() } else { self.paths.data_dir.join(p) })
            })
            .transpose()?;
        let write_root = self.local_write_root("dataset_export", None).await?;
        let (ds, path) = self.resolve_local_dataset("dataset_export", &a.dataset_id).await?;
        let (src_fmt, ds_name) = (to_data_format(ds.format), ds.name);
        let confine_paths = self.confinement.active().then(|| self.paths.clone());
        let opts = CocoExportOptions {
            splits: a.splits.unwrap_or_default().into_iter().map(to_data_split).collect(),
            images: match a.images {
                DatasetExportImageMode::Copy => CocoImageMode::Copy,
                DatasetExportImageMode::Link => CocoImageMode::Link,
                DatasetExportImageMode::Reference => CocoImageMode::Reference,
            },
            pretty: a.pretty,
            description: a.description,
        };

        let report = run_blocking(move || {
            if let (Some(dir), Some(paths)) = (explicit_out.as_ref(), confine_paths.as_ref()) {
                check_export_out_inside(paths, dir)?;
            }
            let loaded = open_checked(&path, src_fmt, export_error)?;
            let (out_dir, cleanup_on_err) = match explicit_out {
                Some(dir) => {
                    check_no_input_overlap(&dir, &path, &loaded, true)?;
                    let write_dir = resolve_target(&dir)
                        .map(|p| PathBuf::from(folo_api::json::path(&p)))
                        .unwrap_or_else(|| folo_data::paths::normalize(&dir));
                    ensure_empty_export_target(&write_dir)?;
                    (write_dir, false)
                }
                None => {
                    let exports_root = write_root.join("exports");
                    check_no_input_overlap(&exports_root, &path, &loaded, false)?;
                    let dir = allocate_unique_dir(
                        &exports_root,
                        &format!("{}-coco", slug(&ds_name)),
                        "export ",
                        |r| confine_paths.as_ref().map_or(Ok(()), |p| check_export_out_inside(p, r)),
                    )?;
                    if let Err(err) = check_no_input_overlap(&dir, &path, &loaded, true) {
                        let _ = std::fs::remove_dir_all(&dir);
                        return Err(err);
                    }
                    (dir, true)
                }
            };
            export_coco(&loaded, &out_dir, &opts).map_err(|e| {
                if cleanup_on_err {
                    let _ = std::fs::remove_dir_all(&out_dir);
                }
                export_error(e)
            })
        })
        .await?;

        let exported_splits = report
            .exported_splits
            .iter()
            .map(|s| DatasetExportSplitSummary {
                split: match s.split {
                    folo_data::Split::Train => Split::Train,
                    folo_data::Split::Val => Split::Val,
                    folo_data::Split::Test => Split::Test,
                },
                annotation_file: folo_api::json::path(&s.annotation_file),
                images: s.images,
                annotations: s.annotations,
                linked_images: s.linked_images,
                copied_images: s.copied_images,
                referenced_images: s.referenced_images,
            })
            .collect();
        let total_images: usize = report.splits.iter().sum();
        let res = DatasetExportResult {
            dataset_id: a.dataset_id.clone(),
            path: folo_api::json::path(&report.root),
            format: DatasetExportFormat::Coco,
            images: match report.image_mode {
                CocoImageMode::Copy => DatasetExportImageMode::Copy,
                CocoImageMode::Link => DatasetExportImageMode::Link,
                CocoImageMode::Reference => DatasetExportImageMode::Reference,
            },
            categories: report.categories,
            splits: Splits {
                train: report.splits[0] as u64,
                val: report.splits[1] as u64,
                test: report.splits[2] as u64,
            },
            boxes: report.boxes,
            exported_splits,
        };
        let summary = format!(
            "exported {} to {} as COCO ({}): {total_images} images (train {}, val {}, test {}), {} boxes, {} categories",
            a.dataset_id,
            res.path,
            enum_word(res.images),
            res.splits.train,
            res.splits.val,
            res.splits.test,
            res.boxes,
            res.categories,
        );
        out(&res, summary)
    }
}
