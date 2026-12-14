//! `--confine` enforcement for world-model datasets (both embedded and local-proxy modes):
//! checks dataset registration paths, `world.yaml` manifests, and every referenced split/shard/episode
//! entry before `folo-server` opens any files on disk.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use folo_api::{WorldActionSpace, WorldDataset};
use folo_data::world::{WORLD_MANIFEST_FILE, WorldManifest, locate_world};
use folo_server::Store;

use super::{Confinement, forbidden, prefix_outside, resolve_under};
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
        let prefix = format!("world dataset '{}' reads files outside the data dir", d.id);
        check_world_dir_confined(&self.policy, Path::new(&d.path), false)
            .map_err(|e| prefix_outside(e, &prefix))
    }

    /// Filters a list of [`WorldDataset`] entries to those confined inside `--data-dir`
    /// (a no-op when `--confine` is off or proxying a verified remote server). Blocking.
    pub fn filter_world_datasets(&self, all: Vec<WorldDataset>) -> Result<Vec<WorldDataset>, Error> {
        if self.skip_local()? {
            return Ok(all);
        }
        Ok(all.into_iter().filter(|d| self.check_world_dataset_local(d).is_ok()).collect())
    }

    /// Verifies world dataset `id` is confined inside `--data-dir`, looking it up via
    /// `list_datasets()` FIRST so `get_dataset()` never opens files on disk outside `--data-dir`. Blocking.
    pub fn world_dataset(&self, store: &dyn Store, id: &str) -> Result<(), Error> {
        if self.skip_local()? {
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
    /// split/episode/frame entries BEFORE registering it with an embedded or local proxy store. Blocking.
    pub fn pre_register_world_local(&self, path: &Path, is_mock: bool) -> Result<(), Error> {
        if is_mock || self.proxy.as_ref().is_some_and(|p| p.is_mock()) || self.skip_local()? {
            return Ok(());
        }
        check_world_dir_confined(&self.policy, path, true)
    }

    /// Verifies that `world_eval` will not read any world dataset outside `--data-dir` — whether
    /// `dataset_id` is explicit, inherited from `model.dataset_id`, or resolved by action-space fallback. Blocking.
    pub fn check_world_eval_target(
        &self,
        store: &dyn Store,
        model_id: &str,
        dataset_id: Option<&str>,
    ) -> Result<(), Error> {
        if self.skip_local()? {
            return Ok(());
        }
        if let Some(ds_id) = dataset_id {
            return self.world_dataset(store, ds_id);
        }
        let w = store.worlds()?;
        let (model, datasets) = (w.get_model(model_id)?, w.list_datasets()?);
        if let Some(ds_id) = model.dataset_id.as_deref() {
            return datasets
                .iter()
                .find(|d| d.id == ds_id)
                .map_or(Ok(()), |ds| self.check_world_dataset_local(ds));
        }
        for ds in datasets.iter().filter(|d| action_spaces_match(&d.action_space, &model.action_space)) {
            self.check_world_dataset_local(ds)?;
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
    if policy.check_existing_inside(path)?.is_file() {
        policy.check_existing_inside(path.parent().unwrap_or(path))?;
    } else {
        policy.check_path_if_present(&path.join(WORLD_MANIFEST_FILE))?;
        policy.check_path_if_present(&path.join("world.yml"))?;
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
        // Check both the exact entry passed to `open_world` (`raw`) and the trimmed form so
        // whitespace-padded split paths can never bypass confinement on Unix or Windows.
        for entry in [raw.as_str(), trimmed] {
            let candidate = resolve_under(&loc.root, entry);
            policy.check_dir_inside(&candidate)?;
            if std::fs::symlink_metadata(&candidate).is_ok()
                && policy.check_existing_inside(&candidate)?.is_dir()
            {
                check_world_tree_inside(policy, &candidate, 0, &mut visited)?;
            }
        }
        if raw != trimmed {
            return Err(if preserve_format_err {
                folo_server::world::err_invalid_dataset(format!(
                    "world.yaml split entry `{raw}` must not have leading or trailing whitespace"
                ))
            } else {
                forbidden(format!(
                    "world.yaml split entry `{raw}` must not have leading or trailing whitespace"
                ))
            });
        }
    }
    for split_name in ["train", "val", "test"] {
        policy.check_path_if_present(&loc.root.join(format!("{split_name}_boxes.json")))?;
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
    if !visited.insert(policy.check_existing_inside(dir)?) {
        return Ok(());
    }
    let io_err =
        |e| forbidden(format!("cannot inspect world dataset folder {}: {e}", folo_api::json::path(dir)));
    for entry in std::fs::read_dir(dir).map_err(io_err)? {
        let child = entry.map_err(io_err)?.path();
        policy.check_path_if_present(&child)?;
        if policy.check_existing_inside(&child)?.is_dir() {
            check_world_tree_inside(policy, &child, depth + 1, visited)?;
        }
    }
    Ok(())
}

fn map_world_open_err(e: folo_data::DataError, path: &Path, preserve_format_err: bool) -> Error {
    if e.to_string().contains(folo_data::guard::DENIED) {
        return forbidden(e.to_string());
    }
    if preserve_format_err {
        match &e {
            folo_data::DataError::Format(m) if m.starts_with("UNDETECTED:") => {
                return folo_server::world::err_unknown_format(m.clone());
            }
            folo_data::DataError::Format(_) | folo_data::DataError::Unfinished(_) => {
                return folo_server::data_error(e, &path.to_string_lossy());
            }
            folo_data::DataError::Config(m) => {
                return folo_server::world::err_invalid_dataset(m.clone());
            }
            _ => {}
        }
    }
    forbidden(format!("cannot verify world dataset manifest locally: {e}"))
}
