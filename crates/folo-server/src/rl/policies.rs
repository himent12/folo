//! Saved RL policy catalog (`<data_dir>/rl/policies.json` + `<data_dir>/rl/policies/<id>.folo`).

use std::path::{Path, PathBuf};
use std::sync::RwLock;

use axum::http::StatusCode;
use folo_api::{RlBaseModelKind, RlPolicy, WorldActionSpace};
use folo_omni::{FoloOmniModel, OmniWeightsMeta, save_omni_weights};
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::index::write_atomic;
use crate::store::{Weights, WeightsFormat, weights_file_name};
use crate::util::{fnv1a, rfc3339, unique_id, unix_now};

use super::{err_policy_not_found, omni_error};

/// Persisted policy metadata plus server-local paths for resumption and weight streaming.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct PolicyRecord {
    pub(crate) policy: RlPolicy,
    pub(crate) weights_path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) parent_omni_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) vae_path: Option<String>,
    #[serde(default = "default_policy_resolution")]
    pub(crate) resolution: [u32; 2],
    #[serde(default)]
    pub(crate) classes: Vec<String>,
}

fn default_policy_resolution() -> [u32; 2] {
    [64, 64]
}

#[derive(Default, Serialize, Deserialize)]
struct PolicyCatalogFile {
    #[serde(default)]
    policies: Vec<PolicyRecord>,
}

/// Parameters for registering a freshly trained RL policy into [`RlPolicies`].
pub(crate) struct RegisterTrainedPolicy<'a> {
    pub(crate) name: String,
    pub(crate) run_id: String,
    pub(crate) base_model_id: String,
    pub(crate) base_model_kind: RlBaseModelKind,
    pub(crate) base_model_name: String,
    pub(crate) env_ids: Vec<String>,
    pub(crate) action_space: WorldActionSpace,
    pub(crate) mean_return: Option<f32>,
    pub(crate) resolution: [u32; 2],
    pub(crate) classes: Vec<String>,
    pub(crate) src_weights: &'a Path,
    pub(crate) parent_omni_path: Option<PathBuf>,
    pub(crate) parent_omni_to_save: Option<(&'a FoloOmniModel, &'a OmniWeightsMeta)>,
    pub(crate) vae_path: Option<PathBuf>,
}

/// Manages saved RL policies on disk under `<data_dir>/rl/policies/` and `policies.json`.
pub struct RlPolicies {
    weights_dir: PathBuf,
    index_path: PathBuf,
    records: RwLock<Vec<PolicyRecord>>,
}

impl RlPolicies {
    /// Opens or initializes the RL policy catalog rooted at `weights_dir` (`<data_dir>/rl/policies`).
    pub fn open(weights_dir: PathBuf) -> Self {
        let index_path = weights_dir.with_extension("json");
        let records = std::fs::read(&index_path)
            .ok()
            .and_then(|b| match serde_json::from_slice::<PolicyCatalogFile>(&b) {
                Ok(f) => Some(f.policies),
                Err(e) => {
                    tracing::warn!("ignoring unreadable {}: {e}", index_path.display());
                    None
                }
            })
            .unwrap_or_default();
        Self { weights_dir, index_path, records: RwLock::new(records) }
    }

    /// Lists all saved RL policies, newest first.
    pub fn list(&self) -> Vec<RlPolicy> {
        let mut policies: Vec<RlPolicy> =
            self.records.read().unwrap_or_else(|p| p.into_inner()).iter().map(|r| r.policy.clone()).collect();
        policies.sort_by(|a, b| b.created.cmp(&a.created).then_with(|| b.id.cmp(&a.id)));
        policies
    }

    pub(crate) fn records(&self) -> Vec<PolicyRecord> {
        self.records.read().unwrap_or_else(|p| p.into_inner()).clone()
    }

    pub(crate) fn find_record(&self, id: &str) -> Option<PolicyRecord> {
        self.records.read().unwrap_or_else(|p| p.into_inner()).iter().find(|r| r.policy.id == id).cloned()
    }

    /// Returns one saved RL policy by id.
    pub fn get(&self, id: &str) -> Result<RlPolicy> {
        self.find_record(id).map(|r| r.policy).ok_or_else(|| err_policy_not_found(id))
    }

    /// Opens the `.folo` weights file of policy `id` for raw streaming download.
    pub fn weights(&self, id: &str) -> Result<Weights> {
        let rec = self.find_record(id).ok_or_else(|| err_policy_not_found(id))?;
        let path = PathBuf::from(&rec.weights_path);
        let file_name = weights_file_name(&rec.policy.name, WeightsFormat::Stored);
        Weights::open(&path, id, file_name)
            .map_err(|e| if e.status == StatusCode::NOT_FOUND { err_policy_not_found(id) } else { e })
    }

    /// Deletes a saved RL policy and its `.folo` weights file (plus its owned `.omni.folo` backbone
    /// when no other saved policy still references it).
    pub fn delete(&self, id: &str) -> Result<()> {
        let mut guard = self.records.write().unwrap_or_else(|p| p.into_inner());
        let pos = guard.iter().position(|r| r.policy.id == id).ok_or_else(|| err_policy_not_found(id))?;
        let rec = guard.remove(pos);
        if let Err(e) = self.persist_locked(&guard) {
            guard.insert(pos, rec);
            return Err(e);
        }
        let weights_dir_key = folo_api::json::path(&self.weights_dir);
        let orphan_omni = rec.parent_omni_path.as_deref().and_then(|p| {
            let pb = PathBuf::from(p);
            let in_weights_dir =
                pb.parent().map(folo_api::json::path).as_deref() == Some(weights_dir_key.as_str());
            let is_owned_omni =
                pb.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.ends_with(".omni.folo"));
            let referenced = guard.iter().any(|other| other.parent_omni_path.as_deref() == Some(p));
            (in_weights_dir && is_owned_omni && !referenced).then_some(pb)
        });
        drop(guard);

        let path = PathBuf::from(&rec.weights_path);
        if let Err(e) = std::fs::remove_file(&path)
            && e.kind() != std::io::ErrorKind::NotFound
        {
            tracing::warn!("removing policy weights {}: {e}", path.display());
        }
        if let Some(omni_path) = orphan_omni
            && let Err(e) = std::fs::remove_file(&omni_path)
            && e.kind() != std::io::ErrorKind::NotFound
        {
            tracing::warn!("removing orphaned policy omni backbone {}: {e}", omni_path.display());
        }
        Ok(())
    }

    /// Copies a freshly saved `omni-rl` `.folo` file into `<data_dir>/rl/policies/<id>.folo`,
    /// optionally persists a derived `FoloOmniModel` into `<data_dir>/rl/policies/<id>.omni.folo`,
    /// and writes the updated policy catalog atomically.
    pub(crate) fn register_trained(&self, req: RegisterTrainedPolicy<'_>) -> Result<RlPolicy> {
        std::fs::create_dir_all(&self.weights_dir)
            .map_err(|e| Error::io(format!("creating {}: {e}", self.weights_dir.display())))?;

        let bytes = std::fs::read(req.src_weights)
            .map_err(|e| Error::io(format!("reading {}: {e}", req.src_weights.display())))?;
        let size_bytes = bytes.len() as u64;

        let mut guard = self.records.write().unwrap_or_else(|p| p.into_inner());
        let seed = fnv1a(req.name.as_bytes()) ^ fnv1a(req.run_id.as_bytes()) ^ unix_now().to_bits();
        let id = unique_id("rlpol", seed, |cand| {
            guard.iter().any(|r| r.policy.id == cand)
                || self.weights_dir.join(format!("{cand}.folo")).exists()
                || self.weights_dir.join(format!("{cand}.omni.folo")).exists()
        });
        let dest = self.weights_dir.join(format!("{id}.folo"));
        write_atomic(&dest, &bytes).map_err(|e| Error::io(format!("writing {}: {e}", dest.display())))?;

        let (parent_omni_path, saved_omni_dest) = if let Some((omni_model, omni_meta)) =
            req.parent_omni_to_save
        {
            let omni_dest = self.weights_dir.join(format!("{id}.omni.folo"));
            if let Err(e) = save_omni_weights(&omni_dest, omni_model, omni_meta, None).map_err(omni_error) {
                let _ = std::fs::remove_file(&dest);
                let _ = std::fs::remove_file(&omni_dest);
                return Err(e);
            }
            (Some(folo_api::json::path(&omni_dest)), Some(omni_dest))
        } else {
            (req.parent_omni_path.map(folo_api::json::path), None)
        };

        let policy = RlPolicy {
            id: id.clone(),
            name: req.name,
            run_id: Some(req.run_id),
            base_model_id: req.base_model_id,
            base_model_kind: req.base_model_kind,
            base_model_name: req.base_model_name,
            env_ids: req.env_ids,
            action_space: req.action_space,
            mean_return: req.mean_return,
            size_bytes,
            created: rfc3339(unix_now()),
        };
        let rec = PolicyRecord {
            policy: policy.clone(),
            weights_path: folo_api::json::path(&dest),
            parent_omni_path,
            vae_path: req.vae_path.map(folo_api::json::path),
            resolution: req.resolution,
            classes: req.classes,
        };
        guard.push(rec);
        if let Err(e) = self.persist_locked(&guard) {
            guard.pop();
            let _ = std::fs::remove_file(&dest);
            if let Some(omni_dest) = saved_omni_dest {
                let _ = std::fs::remove_file(&omni_dest);
            }
            return Err(e);
        }
        Ok(policy)
    }

    fn persist_locked(&self, records: &[PolicyRecord]) -> Result<()> {
        let bytes = serde_json::to_vec_pretty(&PolicyCatalogFile { policies: records.to_vec() })
            .map_err(|e| Error::internal(format!("serializing {}: {e}", self.index_path.display())))?;
        write_atomic(&self.index_path, &bytes)
            .map_err(|e| Error::io(format!("writing {}: {e}", self.index_path.display())))
    }
}
