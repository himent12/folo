//! World-model evaluation ([`WorldEvaluator`]) against built-in [`folo_data::world::Environment`]s or
//! held-out [`folo_data::world::WorldDataset`] splits.

mod accum;
mod batched;
mod dataset;
mod env;

use folo_api::WorldEvalReport;
use folo_data::world::{EnvConfig, WorldDataset};
use serde::{Deserialize, Serialize};

use crate::error::{Result, WorldError};
use crate::model::WorldModel;
use crate::rollout::RolloutEngine;
use crate::sampler::SampleConfig;

/// Finite upper cap (dB) applied to exact-match PSNR (matching `folo_bench::world::MAX_PSNR_DB`).
pub const MAX_EVAL_PSNR_DB: f64 = 100.0;

/// Default number of episodes/windows evaluated in parallel via [`crate::BatchedRolloutEngine`].
pub const DEFAULT_EVAL_BATCH_SIZE: usize = 4;

fn default_eval_batch_size() -> usize {
    DEFAULT_EVAL_BATCH_SIZE
}

/// Configuration for [`WorldEvaluator`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WorldEvalConfig {
    /// ODE sampling configuration used during rollouts.
    pub sample: SampleConfig,
    /// Autoregressive rollout horizon `H >= 1`.
    pub horizon: usize,
    /// Maximum episodes evaluated (`>= 1`).
    pub max_episodes: usize,
    /// Number of counterfactual action-sensitivity pairs (`0` skips ACS).
    pub counterfactual_pairs: usize,
    /// Rollout length per counterfactual branch (`>= 1` when `counterfactual_pairs > 0`).
    pub counterfactual_horizon: usize,
    /// Per-channel RGB tolerance for colour-signature entity tracking on built-in environments.
    pub entity_color_tol: u8,
    /// Deterministic evaluation seed.
    pub seed: u64,
    /// Number of episodes/windows evaluated in parallel via [`crate::BatchedRolloutEngine`] (`>= 1`).
    ///
    /// `1` runs the single-stream [`RolloutEngine`] reference path; values `> 1` batch multi-episode
    /// rollouts, terminal-aligned probes, and counterfactual ACS pairs while preserving exact
    /// per-episode and per-pair Philox noise parity.
    #[serde(default = "default_eval_batch_size")]
    pub eval_batch_size: usize,
}

impl Default for WorldEvalConfig {
    fn default() -> Self {
        Self {
            sample: SampleConfig::default(),
            horizon: 8,
            max_episodes: 4,
            counterfactual_pairs: 4,
            counterfactual_horizon: 4,
            entity_color_tol: 36,
            seed: 42,
            eval_batch_size: DEFAULT_EVAL_BATCH_SIZE,
        }
    }
}

impl WorldEvalConfig {
    /// Set [`Self::eval_batch_size`] (`>= 1`) for batched GPU rollout evaluation.
    pub fn with_eval_batch_size(mut self, eval_batch_size: usize) -> Self {
        self.eval_batch_size = eval_batch_size;
        self
    }

    /// Validate evaluation settings.
    pub fn validate(&self) -> Result<()> {
        self.sample.validate()?;
        if self.horizon == 0 {
            return Err(WorldError::Invalid("WorldEvalConfig::horizon must be >= 1".into()));
        }
        if self.max_episodes == 0 {
            return Err(WorldError::Invalid("WorldEvalConfig::max_episodes must be >= 1".into()));
        }
        if self.counterfactual_pairs > 0 && self.counterfactual_horizon == 0 {
            return Err(WorldError::Invalid(
                "WorldEvalConfig::counterfactual_horizon must be >= 1 when counterfactual_pairs > 0".into(),
            ));
        }
        if self.eval_batch_size == 0 {
            return Err(WorldError::Invalid("WorldEvalConfig::eval_batch_size must be >= 1".into()));
        }
        Ok(())
    }
}

/// Complete output of [`WorldEvaluator::evaluate_env`] or [`WorldEvaluator::evaluate_dataset`].
#[derive(Debug, Clone, PartialEq)]
pub struct WorldEvalResult {
    /// Wire-format [`WorldEvalReport`] (`folo-api`) ready for HTTP/CLI/Studio reporting.
    pub report: WorldEvalReport,
    /// Actual number of episodes scored (capped by dataset split length or `max_episodes`).
    pub episodes_evaluated: usize,
    /// Mean Euclidean entity centroid error in pixels (populated for built-in environments).
    pub mean_centroid_err_px: Option<f32>,
    /// Mean active entity visibility recall in `[0, 1]` (populated for built-in environments).
    pub entity_presence_recall: Option<f32>,
    /// Mean temporal motion-delta error across rollout steps.
    pub mean_motion_delta_error: f32,
}

/// Stateless evaluator running autoregressive rollouts, counterfactual probes, entity tracking, and
/// reward/done calibration over any [`RolloutEngine`].
pub struct WorldEvaluator;

impl WorldEvaluator {
    /// Evaluate `engine` against a built-in synthetic environment (`"arena"`, `"breakout"`, or `"drive"`).
    ///
    /// When `cfg.eval_batch_size > 1`, multi-episode rollouts and counterfactual ACS pairs execute in
    /// parallel via [`crate::BatchedRolloutEngine`]'s core, and `report.step_ms` / `report.fps` report
    /// amortized per-frame wall-clock latency and aggregate evaluation throughput across active slots.
    /// `engine`'s internal rollout state after evaluation is unspecified; call a reset method before
    /// reusing `engine` for interactive stepping.
    pub fn evaluate_env<W: WorldModel>(
        engine: &mut RolloutEngine<W>,
        env_name: &str,
        env_cfg: EnvConfig,
        cfg: &WorldEvalConfig,
    ) -> Result<WorldEvalResult> {
        env::evaluate_env(engine, env_name, env_cfg, cfg)
    }

    /// Evaluate `engine` against held-out episodes in a [`WorldDataset`].
    ///
    /// Frames whose native dataset resolution differs from `engine.model().config().image_size` are resized
    /// with [`ResizeMode::default`](folo_data::world::ResizeMode::default) (matching `SequenceLoader`).
    /// Because a static dataset has ground truth only for the logged trajectory, dataset counterfactual
    /// probing is 1-step (`counterfactual_horizon` is used for multi-step counterfactual rollouts in
    /// [`Self::evaluate_env`]).
    ///
    /// Horizon visual metrics (PSNR/SSIM/MSE/motion delta), timing, and ACS are always scored from frame 0
    /// (`0..context_len + horizon`). When `ds.has_dones()` and the model declares
    /// `config().predict_reward_done` or emits `done_logits` during the initial rollout, any evaluated
    /// episode whose first natural [`DoneFlag::Terminated`](folo_data::world::DoneFlag::Terminated)
    /// transition falls after the initial rollout window (`term_t >= context_len - 1 + horizon`) also runs
    /// a dedicated terminal-aligned `horizon`-step rollout ending on `term_t`; transitions beyond the
    /// initial window are scored into `done_f1` and `reward_mae` without altering horizon visual metrics
    /// or double-counting overlapping transitions. For recurrent models (`memory_channels > 0`), the
    /// terminal probe cold-starts recurrent memory at zero at `probe_ctx_start` (matching truncated BPTT
    /// training windows). When `cfg.eval_batch_size > 1`, `report.step_ms` / `report.fps` report
    /// amortized per-frame wall-clock latency and aggregate evaluation throughput across active slots,
    /// and `engine`'s internal rollout state after evaluation is unspecified (reset before interactive
    /// stepping).
    pub fn evaluate_dataset<W: WorldModel>(
        engine: &mut RolloutEngine<W>,
        ds: &dyn WorldDataset,
        cfg: &WorldEvalConfig,
    ) -> Result<WorldEvalResult> {
        dataset::evaluate_dataset(engine, ds, cfg)
    }
}
