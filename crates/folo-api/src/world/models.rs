//! World models (docs/API.md, *World models*): trained world model weights, evaluation
//! requests/reports and exports.

use serde::{Deserialize, Serialize};

use super::finite_opt_f32;
use crate::{
    ModelPrecision, Split, WorldActionSpace, WorldArch, WorldHorizonMetric, WorldOdeSolver, is_zero_u32,
};

api_enums! {
    /// Export format for a trained world model.
    [Default, Hash] WorldExportFormat(ALL, parse) {
        #[default] FoloF16 = "folo-f16" => "`.folo` with f16 weights.", FoloF32 = "folo-f32" => "`.folo` with f32 weights.", Onnx = "onnx" => "ONNX.",
    }
}

api_structs! {
    /// `GET /api/world/models`.
    WorldModelList { pub models: Vec<WorldModel> => "World models, newest first." }
    /// A trained world model (`.folo` weights).
    WorldModel {
        pub id: String => "Opaque id, e.g. `wm_31aa`.", pub name: String => "Display name.", pub arch: WorldArch => "World model architecture.",
        pub imgsz: u32 => "Square frame size in pixels.", pub context_frames: u32 => "Number of context frames expected by the model.",
        pub denoise_steps: u32 => "Default number of ODE denoising steps per frame.", @def pub solver: WorldOdeSolver => "Default ODE solver.",
        pub action_space: WorldActionSpace => "Action space this model was trained on.",
        @def pub predict_reward: bool => "True when the model includes a reward prediction head.",
        @def pub predict_done: bool => "True when the model includes a terminal (`done`) head.",
        pub params: u64 => "Parameter count.", pub bytes: u64 => "File size in bytes.", pub created: String => "RFC 3339 creation time.",
        pub run_id: Option<String> => "The world training run that produced it, if any.",
        @opt pub dataset_id: Option<String> => "Dataset id the model was trained on, if known.",
        @opt pub eval: Option<WorldEvalReport> => "Latest evaluation report for these weights, if known.",
        #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "crate::models::lenient_precision")]
        pub precision: Option<ModelPrecision> => "Stored weight dtype (`f16` or `f32`); absent when unknown (unknown strings decode as `null`).",
        @opt pub path: Option<String> => "Weights file path on the server's machine (`/` separators); absent in mock mode.",
        @opt pub width: Option<u32> => "Frame width in pixels.", @opt pub height: Option<u32> => "Frame height in pixels.",
        #[serde(default, skip_serializing_if = "is_zero_u32")] pub memory_channels: u32 => "Recurrent spatial bottleneck memory channels (`0` for stateless models).",
        @flag pub latent_space: bool => "True when the model operates in a spatial VAE latent space.",
    }
    /// `POST /api/world/models/{id}/eval` body.
    #[serde(default)] [Default] WorldEvalRequest {
        pub dataset_id: Option<String> => "World dataset to evaluate on; absent uses the model's training dataset.",
        pub split: Option<Split> => "Split to evaluate (default `val`).", pub episodes: Option<u32> => "Maximum episodes to evaluate; absent evaluates the full split.",
        pub rollout_horizon: Option<u32> => "Autoregressive rollout horizon; absent uses the model's default.",
        pub denoise_steps: Option<u32> => "Override ODE denoising steps; absent uses the model's default.",
        pub solver: Option<WorldOdeSolver> => "Override ODE solver; absent uses the model's default.",
        pub seed: u64 => "RNG seed for deterministic sampling and probes.",
    }
    /// Evaluation report of a [`WorldModel`].
    WorldEvalReport {
        @fin_opt32 pub psnr_1step: Option<f32> => "1-step PSNR (dB), or `null` when MSE is zero / non-finite.", pub ssim_1step: f32 => "1-step SSIM.",
        @fin_opt32 pub copy_last_delta_psnr: Option<f32> => "PSNR gain (dB) over copying the last context frame, or `null` when either MSE is zero / non-finite (e.g. a static clip).",
        pub acs_acc: f32 => "Action-conditioning sensitivity accuracy.", pub acs_div: f32 => "Action-conditioning sensitivity divergence (mean L1 pixel diff).",
        @def pub rollout: Vec<WorldHorizonMetric> => "Metrics across autoregressive rollout horizons.",
        pub step_ms: f64 => "Mean wall-clock latency per predicted frame in milliseconds.", pub fps: f64 => "Achieved interactive frame rate (`1000.0 / step_ms`).",
        @def pub reward_mae: Option<f32> => "Mean absolute error of reward predictions, or `null` when unavailable.",
        @def pub done_f1: Option<f32> => "F1 score of terminal (`done`) predictions, or `null` when unavailable.",
    }
    /// `POST /api/world/models/{id}/export` body.
    #[serde(default)] [Copy, Default, Eq] WorldExportSpec {
        pub format: WorldExportFormat => "Target export format.", pub dynamic: bool => "Symbolic batch dimension for ONNX exports (ignored for `.folo` exports).",
    }
    /// Result of `POST /api/world/models/{id}/export`.
    WorldExportResult { pub path: String => "Where the exported file was written.", pub bytes: u64 => "Exported file size in bytes.", pub format: WorldExportFormat => "Export format that was written." }
}
