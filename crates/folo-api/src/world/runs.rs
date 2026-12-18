//! World training runs (docs/API.md, *World models*): training configuration, ODE solvers, runs
//! and best-epoch summaries.

use serde::{Deserialize, Serialize};

use super::{deserialize_finite_opt_f32, is_false, is_one_u32, is_zero_u32, serialize_finite_opt_f32};
use crate::{Compute, Optimizer, RunCloud, RunStatus, WorldArch};

defaults! {
    fn default_world_epochs() -> u32 = 50;
    fn default_world_batch() -> u32 = 16;
    fn default_world_imgsz() -> u32 = 64;
    fn default_context_frames() -> u32 = 4;
    fn default_rollout_horizon() -> u32 = 8;
    fn default_denoise_steps() -> u32 = 4;
    fn default_world_lr0() -> f32 = 3e-4;
    fn default_world_device() -> String = "auto".into();
}

api_enums! {
    /// ODE integrator used for flow-matching sampling and rollouts.
    #[serde(rename_all = "lowercase")]
    [Default, Hash]
    WorldOdeSolver {
        #[default] Euler => "First-order explicit Euler integrator.",
        Midpoint => "Second-order explicit midpoint integrator.",
        Heun => "Second-order Heun predictor-corrector integrator.",
        UniPc2 => "Second-order variable-step multi-step predictor (AB2 / UniPC-2, 1 NFE/step).",
        #[serde(other)] #[cfg_attr(feature = "schema", schemars(skip))] Unknown =>
            "An ODE solver this build does not know (from a newer server or client): decodes instead of failing the whole list, and is refused in requests (`invalid_config`). Never sent; not in the schema.",
    }
}

enum_str!(WorldOdeSolver [ALL, parse] {
    Euler => "euler",
    Midpoint => "midpoint",
    Heun => "heun",
    UniPc2 => "unipc2",
} extra {
    Unknown => "unknown",
});

api_structs! {
    /// `GET /api/world/runs`.
    WorldRunList {
        pub runs: Vec<WorldRun> => "World training runs, newest first.",
    }
    /// Training configuration (`POST /api/world/runs` body). Every field except `dataset_id` has a default.
    WorldTrainConfig {
        #[serde(default)] pub name: String =>
            "Run name; empty means `<dataset name>-<arch suffix>`.",
        pub dataset_id: String => "World dataset to train on.",
        #[serde(default)] pub arch: WorldArch => "World model architecture.",
        #[serde(default = "default_world_epochs")] pub epochs: u32 => "Training epochs.",
        #[serde(default = "default_world_batch")] pub batch: u32 => "Batch size.",
        #[serde(default = "default_world_imgsz")] pub imgsz: u32 => "Square frame size in pixels.",
        #[serde(default = "default_context_frames")] pub context_frames: u32 =>
            "Number of past context frames conditioned on per transition.",
        #[serde(default = "default_rollout_horizon")] pub rollout_horizon: u32 =>
            "Autoregressive rollout horizon evaluated during validation.",
        #[serde(default = "default_denoise_steps")] pub denoise_steps: u32 =>
            "Number of flow-matching ODE denoising steps per frame.",
        #[serde(default)] pub solver: WorldOdeSolver =>
            "ODE solver used for sampling and validation rollouts.",
        #[serde(default = "default_world_lr0")] pub lr0: f32 => "Initial learning rate.",
        #[serde(default)] pub optimizer: Optimizer => "Optimizer.",
        #[serde(default = "default_world_device")] pub device: String =>
            "`auto`, `cpu` or `gpu:<ordinal>`.",
        #[serde(default)] pub amp: bool =>
            "Mixed-precision training (f16 on GPU tensor cores).",
        #[serde(default)] pub seed: u64 => "RNG seed.",
        #[serde(default)] pub predict_reward: bool =>
            "Train an auxiliary reward prediction head.",
        #[serde(default)] pub predict_done: bool =>
            "Train an auxiliary terminal (`done`) prediction head.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub width: Option<u32> =>
            "Frame width in pixels (divisible by 8, `>= 8`); absent falls back to `imgsz`.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub height: Option<u32> =>
            "Frame height in pixels (divisible by 8, `>= 8`); absent falls back to `imgsz`.",
        #[serde(default, skip_serializing_if = "is_zero_u32")] pub memory_channels: u32 =>
            "Recurrent spatial bottleneck memory channels (`0` disables recurrent memory).",
        #[serde(default = "crate::default_one_u32", skip_serializing_if = "is_one_u32")] pub bptt_steps: u32 =>
            "Truncated BPTT rollout steps per training batch (`>= 1`, default `1`).",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub self_forcing_prob: Option<f32> =>
            "Self-Forcing context substitution probability in `[0, 1]`; absent uses the trainer default.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub terminal_oversample: Option<u32> =>
            "Oversampling repeat factor (`1..=64`) for terminal (`done`) transitions; absent uses the trainer default.",
        #[serde(default, skip_serializing_if = "is_false")] pub cache_ram: bool =>
            "Cache resized training episodes in RAM under the process-wide 80% memory budget.",
        #[serde(default, skip_serializing_if = "is_false")] pub flip_augment: bool =>
            "Enable horizontal-flip sequence augmentation when supported.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub vae_id: Option<String> =>
            "Optional trained spatial VAE codec id for latent-space world training.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub compute: Option<Compute> =>
            "Train on a cloud connection instead of this machine (docs/CLOUD.md); `null` or missing trains locally on `device`.",
    }
    /// The best validation epoch of a [`WorldRun`].
    [Copy]
    WorldBestEpoch {
        pub epoch: u32 => "Epoch number, 1-based.",
        #[serde(default, serialize_with = "serialize_finite_opt_f32", deserialize_with = "deserialize_finite_opt_f32")]
        pub val_psnr_1step: Option<f32> => "1-step validation PSNR (dB), or `null` when MSE is zero / non-finite.",
        #[serde(default)] pub val_ssim_1step: f32 => "1-step validation SSIM.",
        #[serde(default)] pub acs_acc: f32 => "Action-conditioning sensitivity accuracy at this epoch.",
    }
    /// A world model training run.
    WorldRun {
        pub id: String => "Opaque id, e.g. `wrun_7d1e`.",
        pub name: String => "Run name (from the config).",
        pub status: RunStatus => "Lifecycle state.",
        pub config: WorldTrainConfig => "Configuration the run was started with (defaults filled in).",
        pub created: String => "RFC 3339 creation time.",
        pub started: Option<String> => "RFC 3339 time training started, if it has.",
        pub finished: Option<String> => "RFC 3339 time it reached `stopped`, `completed` or `failed`.",
        pub epoch: u32 => "Current epoch, 1-based; 0 before the first step.",
        pub epochs: u32 => "Total planned epochs.",
        pub step: u64 => "Global optimizer steps completed.",
        pub steps_per_epoch: u64 => "Optimizer steps per epoch.",
        pub eta_s: Option<f64> => "Estimated seconds remaining, `null` when not running.",
        pub best: Option<WorldBestEpoch> => "Best epoch so far by validation quality.",
        pub device: String => "Device description, e.g. `NVIDIA GeForce RTX 4080 SUPER (vulkan)`.",
        pub model_id: Option<String> => "World model produced by this run (best weights), once one exists.",
        pub error: Option<String> => "Error message when `failed`.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub error_code: Option<String> =>
            "Stable error code (`folo_api::codes`) when `failed`; absent otherwise.",
        #[serde(default)] pub queue_position: Option<u32> =>
            "1-based place in the queue while waiting, else `null`.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub dataset_name: Option<String> =>
            "Snapshot of the dataset name when the run was created.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub cloud: Option<RunCloud> =>
            "Where a cloud world run (`config.compute`) executes and how far it is; absent for local runs.",
        #[serde(default, skip_serializing_if = "is_false")] pub has_checkpoint: bool =>
            "True once `weights/last.folo` or `weights/best.folo` exists on disk for mid-run session play.",
        #[serde(default, skip_serializing_if = "is_false")] pub has_best: bool =>
            "True once `weights/best.folo` exists on disk.",
    }
}

impl WorldTrainConfig {
    /// Effective `[width, height]` frame resolution, falling back to `[imgsz, imgsz]` when omitted.
    pub fn resolved_size(&self) -> [u32; 2] {
        [self.width.unwrap_or(self.imgsz), self.height.unwrap_or(self.imgsz)]
    }
}
