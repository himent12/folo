//! Arguments and compact results for the FOLO-Omni real-world inspection & dataset compatibility MCP tools.
//! Output schemas are rendered with `terse_output` (descriptions stripped), so only input `*Args` carry field docs.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

args_structs! {
    /// `inspect_omni_model`: inspect a local FOLO-Omni `.folo` weights or checkpoint file without GPU init.
    InspectOmniModelArgs {
        /// Local `.folo` FOLO-Omni weights or checkpoint path (absolute, or relative to `--data-dir`).
        pub path: String,
    }
    /// `check_omni_dataset_compat`: validate compatibility between an Omni `.folo` model and a local world dataset.
    CheckOmniDatasetCompatArgs {
        /// Local `.folo` FOLO-Omni weights or checkpoint path (absolute, or relative to `--data-dir`).
        pub model_path: String,
        /// Local world dataset directory or `world.yaml` path (absolute, or relative to `--data-dir`).
        pub dataset_path: String,
    }
}

/// Action space summary reported by `inspect_omni_model` and `check_omni_dataset_compat`.
#[derive(Debug, Clone, PartialEq, Serialize, JsonSchema)]
pub struct OmniActionSummary {
    /// `"discrete"` or `"continuous"`.
    pub kind: String,
    /// Number of discrete actions or continuous action vector dimension.
    pub size: u32,
    /// True when the action space is single-action passive (`discrete` with `size == 1`).
    pub passive: bool,
    /// Optional human-readable action or dimension names (bounded to first 100 entries).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub names: Option<Vec<String>>,
    /// Inclusive lower bounds per dimension (continuous spaces with metadata only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub low: Option<Vec<f32>>,
    /// Inclusive upper bounds per dimension (continuous spaces with metadata only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub high: Option<Vec<f32>>,
}

/// Structured real-world capability flags derived from a FOLO-Omni checkpoint header.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, JsonSchema)]
pub struct OmniCapabilities {
    pub temporal_memory: bool,
    pub occlusion_recovery: bool,
    pub object_conditioned_dynamics: bool,
    pub latent_space: bool,
    pub reward_done_prediction: bool,
    pub iou_quality_head: bool,
    pub nms_free_o2o: bool,
    pub action_conditioned: bool,
    pub action_kind: String,
    pub has_named_classes: bool,
    pub has_named_actions: bool,
    pub has_ema_weights: bool,
}

/// Severity of one compatibility diagnostic in `check_omni_dataset_compat`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CompatSeverity {
    Error,
    Warning,
    Info,
}

/// One actionable compatibility finding between an Omni checkpoint and a world dataset.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, JsonSchema)]
pub struct OmniCompatIssue {
    pub severity: CompatSeverity,
    pub category: String,
    pub message: String,
    pub fix_hint: String,
}

/// Per-category pass/fail summary for `check_omni_dataset_compat`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, JsonSchema)]
pub struct OmniCompatChecks {
    pub action_space_ok: bool,
    pub class_names_ok: bool,
    pub rewards_dones_ok: bool,
    pub episodes_ok: bool,
    pub resolution_ok: bool,
}

/// Episode counts across splits in a world dataset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, JsonSchema)]
pub struct OmniEpisodeCounts {
    pub train: u64,
    pub val: u64,
    pub test: u64,
    pub total: u64,
}

/// Presence of additive `<split>_boxes.json` entity bounding-box sidecars.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, JsonSchema)]
pub struct OmniBoxSidecarPresence {
    pub train: bool,
    pub val: bool,
    pub test: bool,
}

dto_structs! {
    /// `inspect_omni_model` result: architecture summary, footprint estimates, capabilities, and readiness warnings.
    InspectOmniModelResult {
        pub path: String,
        pub file_kind: String,
        pub dtype: String,
        pub scale: String,
        pub image_size: [u32; 2],
        pub operating_size: [u32; 2],
        pub num_classes: u32,
        pub class_names: Vec<String>,
        pub context_len: u32,
        pub latent_space: bool,
        pub latent_channels: u32,
        pub effective_downsample: u32,
        pub memory_channels: u32,
        pub has_object_prior: bool,
        pub has_predictive_fusion: bool,
        pub has_reward_done: bool,
        pub has_iou_head: bool,
        pub has_o2o: bool,
        #[schemars(with = "Map<String, Value>")]
        pub action_space: OmniActionSummary,
        pub default_solver: String,
        pub default_denoise_steps: u32,
        pub format_spec: u32,
        pub tensor_count: u64,
        pub model_tensor_count: u64,
        pub approx_weight_bytes: u64,
        pub estimated_weights_bytes: u64,
        pub estimated_context_bytes: u64,
        pub file_bytes: u64,
        #[serde(skip_serializing_if = "Option::is_none")]
        pub vae_fingerprint: Option<String>,
        #[schemars(with = "Map<String, Value>")]
        pub capabilities: OmniCapabilities,
        pub readiness_warnings: Vec<String>,
    }
    /// Compact model summary embedded in `check_omni_dataset_compat`.
    OmniCompatModelSummary {
        pub scale: String,
        pub image_size: [u32; 2],
        pub operating_size: [u32; 2],
        pub latent_space: bool,
        pub context_len: u32,
        pub num_classes: u32,
        pub class_names: Vec<String>,
        #[schemars(with = "Map<String, Value>")]
        pub action_space: OmniActionSummary,
        pub has_reward_done: bool,
    }
    /// Compact world dataset summary embedded in `check_omni_dataset_compat`.
    OmniCompatDatasetSummary {
        #[serde(skip_serializing_if = "Option::is_none")]
        pub environment: Option<String>,
        pub storage: String,
        pub resolution: [u32; 2],
        pub fps: f32,
        #[schemars(with = "Map<String, Value>")]
        pub action_space: OmniActionSummary,
        pub has_rewards: bool,
        pub has_dones: bool,
        #[schemars(with = "Map<String, Value>")]
        pub episodes: OmniEpisodeCounts,
        #[schemars(with = "Map<String, Value>")]
        pub box_sidecars: OmniBoxSidecarPresence,
        pub box_classes: Vec<String>,
    }
    /// `check_omni_dataset_compat` result: pass/fail verdict, summaries, checks, and actionable diagnostics.
    CheckOmniDatasetCompatResult {
        pub compatible: bool,
        pub model_path: String,
        pub dataset_path: String,
        #[schemars(with = "Map<String, Value>")]
        pub model: OmniCompatModelSummary,
        #[schemars(with = "Map<String, Value>")]
        pub dataset: OmniCompatDatasetSummary,
        #[schemars(with = "Map<String, Value>")]
        pub checks: OmniCompatChecks,
        pub error_count: u32,
        pub warning_count: u32,
        #[schemars(with = "Vec<Map<String, Value>>")]
        pub issues: Vec<OmniCompatIssue>,
    }
}
