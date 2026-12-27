//! Arguments and compact results for the FOLO-Omni real-world inspection & dataset compatibility MCP tools.
//! Output schemas are rendered with `terse_output` (descriptions stripped), so only input `*Args` carry field docs.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

mcp_args! {
    /// `inspect_omni_model`: inspect a local FOLO-Omni `.folo` weights or checkpoint file without GPU init.
    InspectOmniModelArgs {
        path: String => "Local `.folo` FOLO-Omni weights or checkpoint path (absolute, or relative to `--data-dir`).",
    }
    /// `check_omni_dataset_compat`: validate compatibility between an Omni `.folo` model and a local world dataset.
    CheckOmniDatasetCompatArgs {
        model_path: String => "Local `.folo` FOLO-Omni weights or checkpoint path (absolute, or relative to `--data-dir`).",
        dataset_path: String => "Local world dataset directory or `world.yaml` path (absolute, or relative to `--data-dir`).",
    }
}

/// Severity of one compatibility diagnostic in `check_omni_dataset_compat`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CompatSeverity {
    Error,
    Warning,
    Info,
}

dto_structs! {
    /// Action space summary reported by `inspect_omni_model` and `check_omni_dataset_compat`.
    #[derive(PartialEq)]
    OmniActionSummary {
        /// `"discrete"` or `"continuous"`.
        kind: String,
        /// Number of discrete actions or continuous action vector dimension.
        size: u32,
        /// True when the action space is single-action passive (`discrete` with `size == 1`).
        passive: bool,
        /// Optional human-readable action or dimension names (bounded to first 100 entries).
        @opt names: Option<Vec<String>>,
        /// Inclusive lower bounds per dimension (continuous spaces with metadata only).
        @opt low: Option<Vec<f32>>,
        /// Inclusive upper bounds per dimension (continuous spaces with metadata only).
        @opt high: Option<Vec<f32>>,
    }
    /// Structured real-world capability flags derived from a FOLO-Omni checkpoint header.
    #[derive(PartialEq, Eq)]
    OmniCapabilities {
        temporal_memory: bool, occlusion_recovery: bool, object_conditioned_dynamics: bool,
        latent_space: bool, reward_done_prediction: bool, iou_quality_head: bool,
        nms_free_o2o: bool, action_conditioned: bool, action_kind: String,
        has_named_classes: bool, has_named_actions: bool, has_ema_weights: bool,
    }
    /// One actionable compatibility finding between an Omni checkpoint and a world dataset.
    #[derive(PartialEq, Eq)]
    OmniCompatIssue { severity: CompatSeverity, category: String, message: String, fix_hint: String }
    /// Per-category pass/fail summary for `check_omni_dataset_compat`.
    #[derive(PartialEq, Eq)]
    OmniCompatChecks { action_space_ok: bool, class_names_ok: bool, rewards_dones_ok: bool, episodes_ok: bool, resolution_ok: bool }
    /// Episode counts across splits in a world dataset.
    #[derive(Copy, PartialEq, Eq)]
    OmniEpisodeCounts { train: u64, val: u64, test: u64, total: u64 }
    /// Presence of additive `<split>_boxes.json` entity bounding-box sidecars.
    #[derive(Copy, PartialEq, Eq)]
    OmniBoxSidecarPresence { train: bool, val: bool, test: bool }
    /// `inspect_omni_model` result: architecture summary, footprint estimates, capabilities, and readiness warnings.
    InspectOmniModelResult {
        path: String, file_kind: String, dtype: String, scale: String, image_size: [u32; 2], operating_size: [u32; 2],
        num_classes: u32, class_names: Vec<String>, context_len: u32, latent_space: bool, latent_channels: u32,
        effective_downsample: u32, memory_channels: u32, has_object_prior: bool, has_predictive_fusion: bool,
        has_reward_done: bool, has_iou_head: bool, has_o2o: bool, @map action_space: OmniActionSummary,
        default_solver: String, default_denoise_steps: u32, format_spec: u32, tensor_count: u64,
        model_tensor_count: u64, approx_weight_bytes: u64, estimated_weights_bytes: u64, estimated_context_bytes: u64,
        file_bytes: u64, @opt vae_fingerprint: Option<String>, @map capabilities: OmniCapabilities, readiness_warnings: Vec<String>,
    }
    /// Compact model summary embedded in `check_omni_dataset_compat`.
    OmniCompatModelSummary {
        scale: String, image_size: [u32; 2], operating_size: [u32; 2], latent_space: bool, context_len: u32,
        num_classes: u32, class_names: Vec<String>, @map action_space: OmniActionSummary, has_reward_done: bool,
    }
    /// Compact world dataset summary embedded in `check_omni_dataset_compat`.
    OmniCompatDatasetSummary {
        @opt environment: Option<String>, storage: String, resolution: [u32; 2], fps: f32,
        @map action_space: OmniActionSummary, has_rewards: bool, has_dones: bool,
        @map episodes: OmniEpisodeCounts, @map box_sidecars: OmniBoxSidecarPresence, box_classes: Vec<String>,
    }
    /// `check_omni_dataset_compat` result: pass/fail verdict, summaries, checks, and actionable diagnostics.
    CheckOmniDatasetCompatResult {
        compatible: bool, model_path: String, dataset_path: String, @map model: OmniCompatModelSummary,
        @map dataset: OmniCompatDatasetSummary, @map checks: OmniCompatChecks,
        error_count: u32, warning_count: u32, @map_vec issues: Vec<OmniCompatIssue>,
    }
}
