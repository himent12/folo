//! `DELETE /api/datasets/{id}?files=true`: deletes a server-owned dataset folder when nothing reads it.

use std::collections::HashSet;
use std::path::Path;

use axum::http::StatusCode;

use crate::error::{Error, Result};
use crate::index::reads;

use super::{RealStore, read_rw, write_rw};

impl RealStore {
    pub(super) fn delete_own_dataset(&self, id: &str) -> Result<()> {
        self.registry_loaded()?;
        let _files = write_rw(&self.files);
        let reg = self.entry(id)?.reg();
        let own = std::fs::canonicalize(self.data_dir.join("datasets")).ok();
        let at = std::fs::canonicalize(&reg.path).ok();
        let folder = own
            .zip(at)
            .and_then(|(o, a)| a.strip_prefix(&o).ok().and_then(|r| r.components().next()).map(|c| o.join(c)))
            .ok_or_else(|| {
                let path = folo_data::paths::shown(&reg.path);
                Error::new(
                    StatusCode::BAD_REQUEST,
                    "invalid_query",
                    format!(
                        "'{path}' is not a folder FOLO wrote into its data dir; its files are never deleted"
                    ),
                )
                .hint("unregister it without files=true")
            })?;
        let runs = self.runs.entries();
        if let Some(run) = runs.iter().map(|e| e.run()).find(|r| r.status.is_active()) {
            return Err(Error::conflict(
                "run_active",
                format!("run {} is queued or training; files are deleted only while no run is", run.name),
            )
            .hint("wait for it to end, or stop it first"));
        }
        let in_use = |m: String| Error::conflict("dataset_in_use", m);
        let reads_folder = |name: &str, path: &str, format| {
            if matches!(Path::new(path).try_exists(), Ok(false)) {
                return Ok(false);
            }
            match reads(path, format) {
                Ok(paths) => Ok(paths.iter().any(|p| p.starts_with(&folder) || folder.starts_with(p))),
                Err(e) => Err(in_use(format!(
                    "the files of {name} could not be checked ({e}), so they may be in that folder"
                ))
                .hint(format!("fix {name} first, or unregister this dataset without files=true"))),
            }
        };
        let others: Vec<_> =
            read_rw(&self.entries).list.iter().filter(|e| e.id != id).map(|e| e.reg()).collect();
        let mut readers = Vec::new();
        for r in others {
            if reads_folder(&r.name, &r.path, r.format)? {
                readers.push(r.name);
            }
        }
        if !readers.is_empty() {
            return Err(in_use(format!("{} also read files in that folder", readers.join(", ")))
                .hint("remove those datasets first, or unregister this one without files=true"));
        }
        let kept: HashSet<String> =
            self.read_registry_cached()?.tombstones.into_iter().map(|t| t.id).collect();
        for e in &runs {
            let ds = e.dataset();
            if kept.contains(&ds.id) && reads_folder(&ds.name, &ds.path, ds.format)? {
                return Err(in_use(format!(
                    "run {} of the unregistered dataset {} reads files in that folder",
                    e.run().name,
                    ds.name
                ))
                .hint("delete that run first, or unregister this dataset without files=true"));
            }
        }
        self.unregister(id)?;
        std::fs::remove_dir_all(&folder).map_err(|e| {
            let folder = folo_data::paths::shown(&folder);
            Error::internal(format!("{} was unregistered, but deleting '{folder}' failed: {e}", reg.name))
        })
    }
}
