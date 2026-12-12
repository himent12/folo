//! `runs/<id>/cloud.json`: owner-only private state for resuming/following a cloud run across restarts.

use std::path::Path;

use folo_api::RunStatus;
use serde::{Deserialize, Serialize};

use super::files;

/// Final run outcome persisted until its cloud instance is released.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Outcome {
    pub status: RunStatus,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub error_code: Option<String>,
}

impl Outcome {
    pub fn plain(status: RunStatus) -> Outcome {
        Outcome { status, error: None, error_code: None }
    }

    pub fn failed(code: &str, message: impl Into<String>) -> Outcome {
        Outcome { status: RunStatus::Failed, error: Some(message.into()), error_code: Some(code.into()) }
    }
}

/// Private state of one cloud run (`token` is redacted in `Debug`).
#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct Private {
    pub instance_id: Option<String>,
    /// Followers of this attempt. Only the leader needs their tokens, held in RAM on the worker.
    pub swarm_instances: Vec<String>,
    pub worker_url: Option<String>,
    pub tls_ca_pem: Option<String>,
    pub token: Option<String>,
    pub deadline: Option<f64>,
    pub classes: Vec<String>,
    pub run_id: Option<String>,
    pub after_step: u64,
    pub after_epoch: u32,
    pub after_log: u64,
    pub synced: Option<f64>,
    pub preemptions: u32,
    pub prior_instance_ids: Vec<String>,
    pub recovering_preemption: bool,
    pub outcome: Option<Outcome>,
}

// Not derived: `token` is a credential and must never reach logs via `{:?}`.
impl std::fmt::Debug for Private {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Private")
            .field("instance_id", &self.instance_id)
            .field("worker_url", &self.worker_url)
            .field("run_id", &self.run_id)
            .field("preemptions", &self.preemptions)
            .finish_non_exhaustive()
    }
}

impl Private {
    /// Loads `runs/<id>/cloud.json`, falling back to empty defaults when missing or corrupt.
    pub fn load(run_dir: &Path) -> Private {
        std::fs::read(run_dir.join("cloud.json"))
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default()
    }

    /// Writes `runs/<id>/cloud.json` owner-only.
    pub fn save(&self, run_dir: &Path) {
        let path = run_dir.join("cloud.json");
        if let Err(e) = files::write_json_private(&path, self) {
            tracing::warn!("{}", e.body.message);
        }
    }
}
