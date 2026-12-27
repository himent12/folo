//! World training runs (docs/API.md, *World models*): training configuration, ODE solvers, runs
//! and best-epoch summaries.

use serde::{Deserialize, Serialize};

use super::{finite_opt_f32, is_one_u32};
use crate::{Compute, Optimizer, RunCloud, RunStatus, WorldArch, is_zero_u32};

defaults! {
    fn default_world_epochs() -> u32 = 50; fn default_world_batch() -> u32 = 16;
    fn default_world_imgsz() -> u32 = 64; fn default_context_frames() -> u32 = 4;
    fn default_rollout_horizon() -> u32 = 8; fn default_denoise_steps() -> u32 = 4;
    fn default_world_lr0() -> f32 = 3e-4; fn default_world_device() -> String = "auto".into();
}

api_enums! {
    /// ODE integrator used for flow-matching sampling and rollouts.
    #[serde(rename_all = "lowercase")] [Default, Hash] WorldOdeSolver(ALL, parse) {
        #[default] Euler = "euler" => "First-order explicit Euler integrator.", Midpoint = "midpoint" => "Second-order explicit midpoint integrator.",
        Heun = "heun" => "Second-order Heun predictor-corrector integrator.", UniPc2 = "unipc2" => "Second-order AB2 / UniPC-2 integrator.",
        @other #[cfg_attr(feature = "schema", schemars(skip))] Unknown = "unknown" =>
            "An ODE solver this build does not know (from a newer server or client): decodes instead of failing the whole list, and is refused in requests (`invalid_config`). Never sent; not in the schema.",
    }
}

api_structs! {
    /// `GET /api/world/runs`.
    WorldRunList { pub runs: Vec<WorldRun> => "World training runs, newest first." }
    /// Training configuration (`POST /api/world/runs` body). Every field except `dataset_id` has a default.
    WorldTrainConfig {
        @def pub name: String => "Run name; empty means `<dataset name>-<arch suffix>`.", pub dataset_id: String => "World dataset to train on.",
        @def pub arch: WorldArch => "World model architecture.", @def("default_world_epochs") pub epochs: u32 => "Training epochs.",
        @def("default_world_batch") pub batch: u32 => "Batch size.", @def("default_world_imgsz") pub imgsz: u32 => "Square frame size in pixels.",
        @def("default_context_frames") pub context_frames: u32 => "Number of past context frames conditioned on per transition.",
        @def("default_rollout_horizon") pub rollout_horizon: u32 => "Autoregressive rollout horizon evaluated during validation.",
        @def("default_denoise_steps") pub denoise_steps: u32 => "Number of flow-matching ODE denoising steps per frame.",
        @def pub solver: WorldOdeSolver => "ODE solver used for sampling and validation rollouts.",
        @def("default_world_lr0") pub lr0: f32 => "Initial learning rate.", @def pub optimizer: Optimizer => "Optimizer.",
        @def("default_world_device") pub device: String => "`auto`, `cpu` or `gpu:<ordinal>`.", @def pub amp: bool => "Mixed-precision training (f16 on GPU tensor cores).",
        @def pub seed: u64 => "RNG seed.", @def pub predict_reward: bool => "Train an auxiliary reward prediction head.",
        @def pub predict_done: bool => "Train an auxiliary terminal (`done`) prediction head.",
        @opt pub width: Option<u32> => "Frame width in pixels (divisible by 8, `>= 8`); absent falls back to `imgsz`.",
        @opt pub height: Option<u32> => "Frame height in pixels (divisible by 8, `>= 8`); absent falls back to `imgsz`.",
        #[serde(default, skip_serializing_if = "is_zero_u32")] pub memory_channels: u32 => "Recurrent spatial bottleneck memory channels (`0` disables recurrent memory).",
        #[serde(default = "crate::default_one_u32", skip_serializing_if = "is_one_u32")] pub bptt_steps: u32 => "Truncated BPTT rollout steps per training batch (`>= 1`, default `1`).",
        @opt pub self_forcing_prob: Option<f32> => "Self-Forcing context substitution probability in `[0, 1]`; absent uses the trainer default.",
        @opt pub terminal_oversample: Option<u32> => "Oversampling repeat factor (`1..=64`) for terminal (`done`) transitions; absent uses the trainer default.",
        @flag pub cache_ram: bool => "Cache resized training episodes in RAM under the process-wide 80% memory budget.",
        @flag pub flip_augment: bool => "Enable horizontal-flip sequence augmentation when supported.",
        @opt pub vae_id: Option<String> => "Optional trained spatial VAE codec id for latent-space world training.",
        @opt pub compute: Option<Compute> => "Train on a cloud connection instead of this machine (docs/CLOUD.md); `null` or missing trains locally on `device`.",
    }
    /// The best validation epoch of a [`WorldRun`].
    [Copy] WorldBestEpoch {
        pub epoch: u32 => "Epoch number, 1-based.",
        @fin_opt32 pub val_psnr_1step: Option<f32> => "1-step validation PSNR (dB), or `null` when MSE is zero / non-finite.",
        @def pub val_ssim_1step: f32 => "1-step validation SSIM.", @def pub acs_acc: f32 => "Action-conditioning sensitivity accuracy at this epoch.",
    }
    /// A world model training run.
    WorldRun {
        pub id: String => "Opaque id, e.g. `wrun_7d1e`.", pub name: String => "Run name (from the config).", pub status: RunStatus => "Lifecycle state.",
        pub config: WorldTrainConfig => "Configuration the run was started with (defaults filled in).",
        pub created: String => "RFC 3339 creation time.", pub started: Option<String> => "RFC 3339 time training started, if it has.",
        pub finished: Option<String> => "RFC 3339 time it reached `stopped`, `completed` or `failed`.",
        pub epoch: u32 => "Current epoch, 1-based; 0 before the first step.", pub epochs: u32 => "Total planned epochs.",
        pub step: u64 => "Global optimizer steps completed.", pub steps_per_epoch: u64 => "Optimizer steps per epoch.",
        pub eta_s: Option<f64> => "Estimated seconds remaining, `null` when not running.", pub best: Option<WorldBestEpoch> => "Best epoch so far by validation quality.",
        pub device: String => "Device description, e.g. `NVIDIA GeForce RTX 4080 SUPER (vulkan)`.",
        pub model_id: Option<String> => "World model produced by this run (best weights), once one exists.", pub error: Option<String> => "Error message when `failed`.",
        @opt pub error_code: Option<String> => "Stable error code (`folo_api::codes`) when `failed`; absent otherwise.",
        @def pub queue_position: Option<u32> => "1-based place in the queue while waiting, else `null`.",
        @opt pub dataset_name: Option<String> => "Snapshot of the dataset name when the run was created.",
        @opt pub cloud: Option<RunCloud> => "Where a cloud world run (`config.compute`) executes and how far it is; absent for local runs.",
        @flag pub has_checkpoint: bool => "True once `weights/last.folo` or `weights/best.folo` exists on disk for mid-run session play.",
        @flag pub has_best: bool => "True once `weights/best.folo` exists on disk.",
    }
}

impl WorldTrainConfig {
    /// Effective `[width, height]` frame resolution, falling back to `[imgsz, imgsz]` when omitted.
    pub fn resolved_size(&self) -> [u32; 2] {
        [self.width.unwrap_or(self.imgsz), self.height.unwrap_or(self.imgsz)]
    }
}
