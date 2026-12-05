//! What a world training run reports while it trains (docs/API.md, *World models*): losses,
//! steps, epochs and rollout horizon metrics (`/metrics`), filmstrip samples (`/samples`),
//! and the SSE events of `GET /api/world/runs/{id}/events`.

use serde::{Deserialize, Serialize};

use super::{
    deserialize_finite_opt_f32, deserialize_finite_opt_f32_vec, serialize_finite_opt_f32,
    serialize_finite_opt_f32_vec,
};
use crate::{LogLine, RunCloud, StatusEvent};

api_structs! {
    /// World training loss components.
    [Copy]
    WorldLoss {
        pub flow: f32 => "Flow-matching velocity prediction loss.",
        #[serde(default)] pub reward: f32 => "Auxiliary reward prediction loss (0 when `predict_reward` is false).",
        #[serde(default)] pub done: f32 => "Auxiliary terminal-flag BCE loss (0 when `predict_done` is false).",
        pub total: f32 => "Weighted total loss.",
    }
    /// One optimizer step of a world run (SSE `step`, and `/metrics` history).
    [Copy]
    WorldStep {
        pub epoch: u32 => "Epoch the step belongs to, 1-based.",
        pub step: u64 => "Global step number, 1-based.",
        pub lr: f32 => "Learning rate used for this step.",
        pub loss: WorldLoss => "Training loss for this batch.",
        pub samples_per_s: f32 => "Throughput in samples per second.",
        pub eta_s: f64 => "Estimated seconds remaining.",
        #[serde(default)] pub steps_per_epoch: u64 =>
            "Optimizer steps per epoch (`WorldRun.steps_per_epoch`); 0 when unknown.",
        #[serde(default)] pub epochs: u32 =>
            "Total epochs of the run (`WorldRun.epochs`); 0 when unknown.",
    }
    /// Validation quality measured at one autoregressive rollout horizon step.
    [Copy]
    WorldHorizonMetric {
        pub horizon: u32 => "Autoregressive rollout step, 1-based (e.g. 1, 4, 8, 16).",
        #[serde(default, serialize_with = "serialize_finite_opt_f32", deserialize_with = "deserialize_finite_opt_f32")]
        pub psnr: Option<f32> => "Peak signal-to-noise ratio (dB), or `null` when MSE is zero / non-finite.",
        pub ssim: f32 => "Structural similarity index.",
        pub mse: f32 => "Mean squared error in `[0, 1]` pixel space.",
        pub delta_l1: f32 => "Mean L1 pixel delta against the previous frame.",
    }
    /// One finished epoch with validation metrics (SSE `epoch`, and `/metrics` history).
    WorldEpoch {
        pub epoch: u32 => "Epoch number, 1-based.",
        pub train_loss: WorldLoss => "Mean training loss over the epoch.",
        #[serde(default, serialize_with = "serialize_finite_opt_f32", deserialize_with = "deserialize_finite_opt_f32")]
        pub val_psnr_1step: Option<f32> => "1-step validation PSNR (dB), or `null` when MSE is zero / non-finite.",
        pub val_ssim_1step: f32 => "1-step validation SSIM.",
        #[serde(default, serialize_with = "serialize_finite_opt_f32", deserialize_with = "deserialize_finite_opt_f32")]
        pub copy_last_delta_psnr: Option<f32> =>
            "PSNR gain (dB) over copying the last context frame (positive beats copy-last), or `null` when either MSE is zero / non-finite (e.g. a static clip).",
        pub acs_acc: f32 =>
            "Action-conditioning sensitivity accuracy: fraction of probes where the true action yields lower error than a counterfactual action.",
        pub acs_div: f32 =>
            "Action-conditioning sensitivity divergence: mean L1 pixel difference between true and counterfactual action predictions.",
        #[serde(default)] pub rollout: Vec<WorldHorizonMetric> =>
            "Validation metrics across autoregressive rollout horizons.",
        pub duration_s: f64 => "Wall time of the epoch in seconds, including validation and checkpointing.",
    }
    /// One validation rollout filmstrip sample (SSE `sample`, and `/samples`).
    WorldSample {
        pub epoch: u32 => "Epoch the rollout sample was generated at.",
        pub sample_id: String => "Opaque sample id.",
        pub episode_id: String => "Source validation episode id.",
        pub start_frame: u32 => "0-based starting frame index within the episode.",
        pub horizon: u32 => "Number of rolled-out future frames.",
        #[serde(default, serialize_with = "serialize_finite_opt_f32_vec", deserialize_with = "deserialize_finite_opt_f32_vec")]
        pub psnr_per_step: Vec<Option<f32>> =>
            "Per-step PSNR (dB) across the rollout horizon (`null` entries denote exact zero-MSE / non-finite steps).",
        pub filmstrip_url: String =>
            "Relative URL to the rendered ground-truth vs prediction filmstrip image.",
    }
    /// `GET /api/world/runs/{id}/metrics`.
    WorldRunMetrics {
        pub steps: Vec<WorldStep> => "Step history, oldest first.",
        pub epochs: Vec<WorldEpoch> => "Epoch history, oldest first.",
    }
    /// `GET /api/world/runs/{id}/samples`.
    WorldRunSamples {
        pub epoch: u32 => "Epoch the samples come from.",
        pub samples: Vec<WorldSample> => "Rollout filmstrip samples for this epoch.",
    }
}

/// One event of `GET /api/world/runs/{id}/events`. On the wire the SSE `event:` field is [`WorldEvent::name`]
/// and `data:` is the JSON of the payload alone.
#[derive(Clone, Debug, PartialEq)]
pub enum WorldEvent {
    /// `status`.
    Status(StatusEvent),
    /// `step`.
    Step(WorldStep),
    /// `epoch`.
    Epoch(WorldEpoch),
    /// `sample`.
    Sample(WorldSample),
    /// `log`.
    Log(LogLine),
    /// `cloud`: the world run's [`RunCloud`] after a phase, transfer progress, or cost change.
    Cloud(Box<RunCloud>),
}

sse_event!(WorldEvent {
    Status(p) => "status",
    Step(p) => "step",
    Epoch(p) => "epoch",
    Sample(p) => "sample",
    Log(p) => "log",
    Cloud(p) => "cloud",
});
