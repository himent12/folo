//! `--confine` enforcement for world-model datasets (both embedded and local-proxy modes):
//! checks dataset registration paths, `world.yaml` manifests, and every referenced split/shard/episode
//! entry before `folo-server` opens any files on disk.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use folo_api::{WorldActionSpace, WorldDataset};
use folo_data::world::{WORLD_MANIFEST_FILE, WorldManifest, locate_world};
use folo_server::Store;

use super::{Confinement, forbidden, resolve_under};
use crate::errors::Error;
use crate::paths::PathPolicy;

const MAX_WORLD_TREE_DEPTH: usize = 8;

impl Confinement {
    /// Checks one registered [`WorldDataset`] against local `--data-dir` confinement without
    /// calling `get_dataset` (never opening dataset files before verifying paths). Blocking.
    pub fn check_world_dataset_local(&self, d: &WorldDataset) -> Result<(), Error> {
        if d.path.starts_with("mock://") {
            return Ok(());
        }
        check_world_dir_confined(&self.policy, Path::new(&d.path), false)
            .map_err(|e| in_world_dataset(e, &d.id))
    }

    /// Filters a list of [`WorldDataset`] entries to those confined inside `--data-dir`
    /// (a no-op when `--confine` is off or proxying a verified remote server). Blocking.
    pub fn filter_world_datasets(&self, all: Vec<WorldDataset>) -> Result<Vec<WorldDataset>, Error> {
        if !self.policy.confine || self.is_verified_remote_proxy()? {
            return Ok(all);
        }
        Ok(all.into_iter().filter(|d| self.check_world_dataset_local(d).is_ok()).collect())
    }

    /// Verifies world dataset `id` is confined inside `--data-dir`, looking it up via
    /// `list_datasets()` FIRST so `get_dataset()` never opens files on disk outside `--data-dir`.
    /// Blocking.
    pub fn world_dataset(&self, store: &dyn Store, id: &str) -> Result<(), Error> {
        if !self.policy.confine || self.is_verified_remote_proxy()? {
            return Ok(());
        }
        let ds = store
            .worlds()?
            .list_datasets()?
            .into_iter()
            .find(|d| d.id == id)
            .ok_or_else(|| folo_server::world::err_dataset_not_found(id))?;
        self.check_world_dataset_local(&ds)
    }

    /// Validates a local world dataset path, its `world.yaml` manifest, and all referenced
    /// split/episode/frame entries BEFORE registering it with an embedded or local proxy store.
    /// Blocking.
    pub fn pre_register_world_local(&self, path: &Path, is_mock: bool) -> Result<(), Error> {
        if !self.policy.confine {
            return Ok(());
        }
        if is_mock || self.proxy.as_ref().is_some_and(|p| p.is_mock()) || self.is_verified_remote_proxy()? {
            return Ok(());
        }
        check_world_dir_confined(&self.policy, path, true)
    }

    /// Verifies that `world_eval` will not read any world dataset outside `--data-dir` — whether
    /// `dataset_id` is explicit, inherited from `model.dataset_id`, or resolved by action-space
    /// fallback when `model.dataset_id` is `None`. Blocking.
    pub fn check_world_eval_target(
        &self,
        store: &dyn Store,
        model_id: &str,
        dataset_id: Option<&str>,
    ) -> Result<(), Error> {
        if !self.policy.confine || self.is_verified_remote_proxy()? {
            return Ok(());
        }
        if let Some(ds_id) = dataset_id {
            return self.world_dataset(store, ds_id);
        }
        let w = store.worlds()?;
        let model = w.get_model(model_id)?;
        let datasets = w.list_datasets()?;
        if let Some(ds_id) = model.dataset_id.as_deref() {
            if let Some(ds) = datasets.iter().find(|d| d.id == ds_id) {
                return self.check_world_dataset_local(ds);
            }
            return Ok(());
        }
        for ds in &datasets {
            if action_spaces_match(&ds.action_space, &model.action_space) {
                self.check_world_dataset_local(ds)?;
            }
        }
        Ok(())
    }
}

fn action_spaces_match(a: &WorldActionSpace, b: &WorldActionSpace) -> bool {
    match (a, b) {
        (WorldActionSpace::Discrete { names: x }, WorldActionSpace::Discrete { names: y }) => {
            x.len() == y.len()
        }
        (WorldActionSpace::Continuous { dim: x, .. }, WorldActionSpace::Continuous { dim: y, .. }) => x == y,
        _ => false,
    }
}

fn check_world_dir_confined(
    policy: &PathPolicy,
    path: &Path,
    preserve_format_err: bool,
) -> Result<(), Error> {
    let canon = policy.check_existing_inside(path)?;
    if canon.is_file() {
        let parent = path.parent().unwrap_or(path);
        policy.check_existing_inside(parent)?;
    } else {
        policy.check_path_if_present(&path.join(WORLD_MANIFEST_FILE))?;
    }

    let loc = locate_world(path).map_err(|e| map_world_open_err(e, path, preserve_format_err))?;
    policy.check_existing_inside(&loc.root)?;
    policy.check_existing_inside(&loc.manifest)?;

    let manifest = WorldManifest::read_from(&loc.manifest)
        .map_err(|e| map_world_open_err(e, &loc.manifest, preserve_format_err))?;

    let mut visited = HashSet::new();
    for raw in manifest.splits.train.iter().chain(&manifest.splits.val).chain(&manifest.splits.test) {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(if preserve_format_err {
                folo_server::world::err_invalid_dataset("world.yaml split entry must not be empty")
            } else {
                forbidden("world.yaml split entry must not be empty")
            });
        }
        let candidate = resolve_under(&loc.root, trimmed);
        policy.check_dir_inside(&candidate)?;
        if std::fs::symlink_metadata(&candidate).is_ok() {
            let canon_target = policy.check_existing_inside(&candidate)?;
            if canon_target.is_dir() {
                check_world_tree_inside(policy, &candidate, 0, &mut visited)?;
            }
        }
    }
    Ok(())
}

fn check_world_tree_inside(
    policy: &PathPolicy,
    dir: &Path,
    depth: usize,
    visited: &mut HashSet<PathBuf>,
) -> Result<(), Error> {
    if depth > MAX_WORLD_TREE_DEPTH {
        return Err(forbidden(format!(
            "world dataset directory nesting exceeds limit at {}",
            folo_api::json::path(dir)
        )));
    }
    let canon_dir = policy.check_existing_inside(dir)?;
    if !visited.insert(canon_dir) {
        return Ok(());
    }
    let rd = std::fs::read_dir(dir).map_err(|e| {
        forbidden(format!("cannot inspect world dataset folder {}: {e}", folo_api::json::path(dir)))
    })?;
    for entry in rd {
        let entry = entry.map_err(|e| {
            forbidden(format!("cannot inspect world dataset folder {}: {e}", folo_api::json::path(dir)))
        })?;
        let child = entry.path();
        policy.check_path_if_present(&child)?;
        let canon_child = policy.check_existing_inside(&child)?;
        if canon_child.is_dir() {
            check_world_tree_inside(policy, &child, depth + 1, visited)?;
        }
    }
    Ok(())
}

fn map_world_open_err(e: folo_data::DataError, path: &Path, preserve_format_err: bool) -> Error {
    if e.to_string().contains(folo_data::guard::DENIED) {
        return forbidden(e.to_string());
    }
    if preserve_format_err
        && matches!(e, folo_data::DataError::Format(_) | folo_data::DataError::Unfinished(_))
    {
        return match &e {
            folo_data::DataError::Format(m) if m.starts_with("UNDETECTED:") => {
                folo_server::world::err_unknown_format(m.clone())
            }
            _ => folo_server::data_error(e, &path.to_string_lossy()),
        };
    }
    forbidden(format!("cannot verify world dataset manifest locally: {e}"))
}

fn in_world_dataset(mut e: Error, id: &str) -> Error {
    if e.body.code == "path_outside_data_dir" {
        e.body.message = format!("world dataset '{id}' reads files outside the data dir: {}", e.body.message);
    }
    e
}
