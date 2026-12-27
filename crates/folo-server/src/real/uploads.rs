//! Adopting finished uploads into registered datasets or listed models.

use std::path::Path;

use axum::http::StatusCode;
use folo_api::{
    Dataset, Model, RegisterWorldDataset, UploadKind, Uploaded, WorldDataset, WorldDatasetFormat,
};

use crate::error::{Error, Result};
use crate::models::file_model_id;
use crate::store::{WeightsFormat, weights_file_name};
use crate::uploads::Finished;
use crate::util::{claim_dir, dir_content_digest, slug};
use crate::world::WorldStore as _;

use super::RealStore;
use super::datasets::Naming;

impl RealStore {
    pub(super) fn uploaded(&self, kind: UploadKind, fingerprint: &str) -> Option<Uploaded> {
        let known = self.uploads.known(kind, fingerprint)?;
        let matches = |actual: &dyn Fn() -> Option<String>| {
            known.content.as_deref().is_none_or(|exp| actual().as_deref() == Some(exp))
        };
        match kind {
            UploadKind::Dataset => {
                let e = self.entry(&known.id).ok()?;
                let idx = self.fresh_index(&e).ok()?;
                let live = crate::index::Fingerprint::of(&idx.watched, &idx.excluded);
                (live == idx.fingerprint && matches(&|| Some(dataset_content_tag(&live)))).then(|| Uploaded {
                    dataset: Some(Self::meta(&e.reg(), Some(&idx))),
                    model: None,
                    world_dataset: None,
                })
            }
            UploadKind::Model => {
                let m = self.model(&known.id).ok()?;
                matches(&|| model_content_tag(&m.path)).then_some(Uploaded {
                    dataset: None,
                    model: Some(m.model),
                    world_dataset: None,
                })
            }
            UploadKind::WorldDataset => {
                let wd = self.worlds.get_dataset(&known.id).ok()?;
                matches(&|| world_dataset_content_tag(Path::new(&wd.path))).then_some(Uploaded {
                    dataset: None,
                    model: None,
                    world_dataset: Some(wd),
                })
            }
        }
    }

    pub(super) fn adopt_world_dataset(&self, done: &Finished) -> Result<WorldDataset> {
        let dir = claim_dir(&self.worlds.root().join("datasets"), &slug(done.name(), "world-dataset"))
            .map_err(|e| Error::io(format!("creating world dataset dir: {e}")))?;
        let path = dir.to_string_lossy().into_owned();
        move_children(done.root(), &dir)
            .and_then(|()| {
                self.worlds.register_dataset(RegisterWorldDataset {
                    path,
                    name: Some(done.name().to_string()),
                    format: WorldDatasetFormat::Auto,
                })
            })
            .inspect_err(|_| {
                let _ = std::fs::remove_dir_all(&dir);
            })
    }

    pub(super) fn adopt_dataset(&self, done: &Finished) -> Result<Dataset> {
        let dir = self.claim_dataset_dir(&slug(done.name(), "dataset"))?;
        let path = dir.to_string_lossy().into_owned();
        move_children(done.root(), &dir)
            .and_then(|()| self.register(Naming::Given(done.name().to_string()), path, done.format()))
            .map_err(|e| wrapped_archive(e, &dir))
            .inspect_err(|_| {
                let _ = std::fs::remove_dir_all(&dir);
            })
    }

    pub(super) fn adopt_model(&self, done: &Finished) -> Result<Model> {
        let file = done.file();
        crate::models::read_meta(&file).map_err(|e| {
            Error::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "invalid_weights",
                format!("the upload is not a readable .folo file: {}", e.body.message),
            )
            .hint("upload a FOLO weights file or checkpoint (docs/FORMAT.md)")
        })?;
        let dir = self.models.models_dir();
        std::fs::create_dir_all(&dir).map_err(|e| Error::io(format!("creating {}: {e}", dir.display())))?;
        let name = weights_file_name(done.name(), WeightsFormat::Stored);
        let stem = name.trim_end_matches(".folo");
        let name = |n: u32| {
            let tag = if n == 1 { String::new() } else { format!("-{n}") };
            dir.join(format!("{stem}{tag}.folo"))
        };
        let path = folo_nn::io::publish_free(&file, name)
            .map_err(|e| Error::io(format!("moving {} to {}: {e}", file.display(), name(1).display())))?;
        self.model(&file_model_id(&path)).map(|m| m.model)
    }
}

fn wrapped_archive(e: Error, dir: &Path) -> Error {
    if e.body.code != "unknown_format" {
        return e;
    }
    let Some(below) = crate::index::dataset_below(dir, crate::index::DIAGNOSE_ENTRIES) else { return e };
    let inner = below.strip_prefix(dir).unwrap_or(&below).to_string_lossy().replace('\\', "/");
    Error::new(
        StatusCode::BAD_REQUEST,
        "unknown_format",
        format!("the archive is not a dataset at its top, but its folder '{inner}' holds one"),
    )
    .hint(format!(
        "pack what '{inner}' holds (data.yaml, images/ + labels/, or annotations/) at the archive's top level and \
         upload it again"
    ))
}

pub(super) fn dataset_content_tag(fp: &crate::index::Fingerprint) -> String {
    format!("{}:{}:{}", fp.files, fp.bytes, fp.hash)
}

pub(super) fn model_content_tag(path: &Path) -> Option<String> {
    crate::label::dataset::sha256_file(path).ok()
}

pub(super) fn world_dataset_content_tag(root: &Path) -> Option<String> {
    let (count, total, hash) = dir_content_digest(root)?;
    Some(format!("{count}:{total}:{hash:016x}"))
}

fn move_children(from: &Path, to: &Path) -> Result<()> {
    let entries =
        std::fs::read_dir(from).map_err(|e| Error::io(format!("reading {}: {e}", from.display())))?;
    for e in entries {
        let e = e.map_err(|e| Error::io(format!("reading {}: {e}", from.display())))?;
        let dest = to.join(e.file_name());
        std::fs::rename(e.path(), &dest).map_err(|err| {
            Error::io(format!("moving {} to {}: {err}", e.path().display(), dest.display()))
        })?;
    }
    Ok(())
}
