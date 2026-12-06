//! `folo world` training, evaluation, benchmarking, rollout, and MPC planning argument structs.

use std::path::PathBuf;

use clap::Args;

use super::super::SplitArg;
use super::{
    WorldCacheArg, WorldOptimizerArg, WorldPlannerArg, WorldPolicyArg, WorldScaleArg, WorldSolverArg,
};

/// `folo world train`.
#[derive(Debug, Args)]
pub struct WorldTrainArgs {
    /// World dataset folder or `world.yaml` path.
    #[arg(long, value_name = "DIR")]
    pub data: PathBuf,
    /// Separate validation world dataset [default: the `val` split inside `--data` if non-empty].
    #[arg(long, value_name = "DIR", conflicts_with = "no_val")]
    pub val: Option<PathBuf>,
    /// Disable in-loop validation even when `--data` has a `val` split.
    #[arg(long, conflicts_with = "val")]
    pub no_val: bool,
    /// World model capacity preset (`tiny`, `folo-world-n`, `folo-world-s`, `folo-world-m`).
    #[arg(long, value_enum, default_value_t = WorldScaleArg::FoloWorldN)]
    pub scale: WorldScaleArg,
    /// Total training epochs [1..=10000].
    #[arg(long, default_value_t = 50)]
    pub epochs: u32,
    /// Training minibatch size [>= 1].
    #[arg(long, default_value_t = 16)]
    pub batch: usize,
    /// Gradient accumulation micro-batches per optimizer step [>= 1].
    #[arg(long, default_value_t = 1)]
    pub grad_accum: usize,
    /// Frame resolution as square `N` or `WxH` (`8..=1024` and divisible by 8 per side).
    #[arg(long, value_name = "WxH", default_value = "64")]
    pub size: String,
    /// Number of past context frames concatenated along channels [>= 1].
    #[arg(long, default_value_t = 4)]
    pub context: usize,
    /// Peak learning rate in (0, 10).
    #[arg(long, default_value_t = 3e-4)]
    pub lr: f64,
    /// Optimizer (`adamw` or `musgd`).
    #[arg(long, value_enum, default_value_t = WorldOptimizerArg::Adamw)]
    pub optimizer: WorldOptimizerArg,
    /// Device: `auto`, `cpu`, `gpu`, or `gpu:<n>`.
    #[arg(long, default_value = "auto")]
    pub device: String,
    /// Enable mixed-precision training (`f16` autocast + `GradScaler`; requires GPU tensor cores).
    #[arg(long)]
    pub amp: bool,
    /// Disable `PC-PEMA` exponential moving average shadow weights.
    #[arg(long)]
    pub no_ema: bool,
    /// Enable the auxiliary symlog reward prediction head and loss.
    #[arg(long)]
    pub reward: bool,
    /// Enable the auxiliary terminal (`done`) prediction head and loss.
    #[arg(long)]
    pub done: bool,
    /// Enable activation checkpointing across UNet blocks to reduce training memory.
    #[arg(long)]
    pub grad_checkpoint: bool,
    /// Optional path to a frozen `.folo` (`world-vae`) model for latent-space world training.
    #[arg(long, value_name = "PATH")]
    pub vae: Option<PathBuf>,
    /// Recurrent spatial bottleneck ConvGRU memory channels (`0` disables memory, `4`, or a multiple of scale groups `8` in 4..=512; `tiny` accepts any multiple of `4`).
    #[arg(long, default_value_t = 0)]
    pub memory_channels: usize,
    /// Consecutive rollout steps unrolled per training batch for truncated BPTT [>= 1].
    #[arg(long, default_value_t = 1)]
    pub bptt_steps: usize,
    /// Optional override for Self-Forcing context-replacement probability [0..=1] [default: 0.2].
    #[arg(long, value_name = "F32")]
    pub self_forcing: Option<f32>,
    /// Number of chained detached 1-step Self-Forcing context rollouts when `--bptt-steps` is 1 [1..=context].
    #[arg(long, value_name = "N", default_value_t = 1)]
    pub self_forcing_steps: usize,
    /// Linear ramp duration in epochs after `warmup_iters` over which Self-Forcing ramps from `0` to `--self-forcing` (`0` switches immediately).
    #[arg(long, visible_alias = "self-forcing-warmup-epochs", value_name = "N", default_value_t = 0)]
    pub self_forcing_ramp_epochs: u32,
    /// Weight multiplying the Rectified-Flow Shortcut self-consistency distillation velocity MSE loss [>= 0] (`0` disables).
    #[arg(long, value_name = "F32", default_value_t = 0.0)]
    pub shortcut_weight: f32,
    /// Teacher half-step size `dt` in `(0, 0.5]` for Shortcut self-consistency distillation (`0.5` distills 1-step from 2-step; `0.25` distills 2-step from 4-step).
    #[arg(long, value_name = "F32", default_value_t = 0.25)]
    pub shortcut_dt: f32,
    /// Fraction of each training batch in `(0, 1]` supervised by Shortcut self-consistency distillation when `--shortcut-weight > 0`.
    #[arg(long, value_name = "F32", default_value_t = 0.25)]
    pub shortcut_fraction: f32,
    /// Diffusion Forcing independent per-context-frame zero-mean Gaussian noise std [>= 0] (`0` disables).
    #[arg(long, visible_alias = "context-noise-std", value_name = "F32", default_value_t = 0.0)]
    pub context_noise: f32,
    /// Probability in `[0..=1]` of applying FlowObjective scalar `tau` context noise augmentation during training.
    #[arg(long, value_name = "F32", default_value_t = 0.15)]
    pub context_noise_prob: f32,
    /// Optional override for terminal (`done == 1`) transition oversampling factor [1..=64] [default: 4].
    #[arg(long, value_name = "N")]
    pub terminal_oversample: Option<usize>,
    /// Training episode frame cache mode (`none` or `ram`).
    #[arg(long, value_enum, default_value_t = WorldCacheArg::None)]
    pub cache: WorldCacheArg,
    /// Enable temporally consistent 50% horizontal-flip augmentation with automatically inferred action remapping.
    #[arg(long)]
    pub flip_augment: bool,
    /// Run validation every N epochs (0 disables in-loop validation).
    #[arg(long, default_value_t = 5)]
    pub eval_every: u32,
    /// Maximum episodes evaluated per validation pass [>= 1].
    #[arg(long, default_value_t = 4)]
    pub eval_episodes: usize,
    /// Autoregressive rollout horizon during validation [>= 1].
    #[arg(long, default_value_t = 8)]
    pub eval_horizon: usize,
    /// Default ODE solver stored in weights metadata and used for validation rollouts.
    #[arg(long, value_enum, default_value_t = WorldSolverArg::Euler)]
    pub solver: WorldSolverArg,
    /// Default ODE denoising steps per frame stored in weights metadata and used for validation [>= 1].
    #[arg(long, default_value_t = 4)]
    pub denoise_steps: usize,
    /// ODE flow-time schedule used for validation rollouts (`uniform`, `cosine`, or `shifted:<S>` with finite `S > 0`).
    #[arg(long, value_name = "SPEC", default_value = "uniform")]
    pub schedule: String,
    /// Classifier-free guidance scale for validation rollouts [>= 0] (`1.0` disables CFG; pair with `--cfg-rescale` when `--cfg != 1`).
    #[arg(long, default_value_t = 1.0)]
    pub cfg: f32,
    /// CFG variance-rescaling strength `phi` in `[0..=1]` for validation sampling (`0` disables; active when `--cfg != 1`).
    #[arg(long, value_name = "F32", default_value_t = 0.0)]
    pub cfg_rescale: f32,
    /// Resume bit-exactly from a saved `.folo` world training checkpoint (`weights/last.folo`).
    #[arg(long, value_name = "CKPT")]
    pub resume: Option<PathBuf>,
    /// Master deterministic RNG seed.
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
    /// Optional output run directory for saving `weights/last.folo`, `weights/best.folo`, and `folo stop` lock/marker.
    #[arg(long, value_name = "DIR")]
    pub out: Option<PathBuf>,
    /// Arguments given explicitly on the command line (populated by `main` for `--resume` compatibility checks).
    #[arg(skip)]
    pub explicit: Vec<String>,
}

/// `folo world eval`.
#[derive(Debug, Args)]
#[command(group(clap::ArgGroup::new("source").required(true).args(["data", "env"])))]
pub struct WorldEvalArgs {
    /// Path to a `.folo` (`TaskKind::World`) weights or checkpoint file.
    #[arg(long, value_name = "PATH")]
    pub model: PathBuf,
    /// Path to the matching `.folo` (`world-vae`) codec (required for latent-space world models).
    #[arg(long, value_name = "PATH")]
    pub vae: Option<PathBuf>,
    /// World dataset folder or `world.yaml` path to evaluate on.
    #[arg(long, value_name = "DIR")]
    pub data: Option<PathBuf>,
    /// With `--data`: dataset split to evaluate (`val`, `train`, or `test`) [default: val].
    #[arg(long, value_enum, requires = "data", conflicts_with = "env")]
    pub split: Option<SplitArg>,
    /// Built-in environment name to evaluate on (run `folo world envs` to list all available environments).
    #[arg(long, value_name = "ENV")]
    pub env: Option<String>,
    /// Autoregressive rollout horizon in steps [>= 1].
    #[arg(long, default_value_t = 8)]
    pub horizon: usize,
    /// Maximum number of episodes to evaluate [>= 1].
    #[arg(long, default_value_t = 4)]
    pub episodes: usize,
    /// Number of episodes/windows evaluated in parallel via `BatchedRolloutEngine` [>= 1] (`1` uses single-stream `RolloutEngine`).
    #[arg(long, value_name = "N", default_value_t = folo_world::DEFAULT_EVAL_BATCH_SIZE)]
    pub eval_batch_size: usize,
    /// ODE solver override [default: the model's stored default solver].
    #[arg(long, value_enum)]
    pub solver: Option<WorldSolverArg>,
    /// ODE denoising steps per frame override [>= 1] [default: the model's stored default].
    #[arg(long)]
    pub denoise_steps: Option<usize>,
    /// ODE flow-time schedule (`uniform`, `cosine`, or `shifted:<S>` with finite `S > 0`).
    #[arg(long, value_name = "SPEC", default_value = "uniform")]
    pub schedule: String,
    /// Classifier-free guidance scale [>= 0] (`1.0` disables CFG).
    #[arg(long, default_value_t = 1.0)]
    pub cfg: f32,
    /// CFG variance-rescaling strength `phi` in `[0..=1]` (`0` disables; active when `--cfg != 1`).
    #[arg(long, value_name = "F32", default_value_t = 0.0)]
    pub cfg_rescale: f32,
    /// Device: `auto`, `cpu`, `gpu`, or `gpu:<n>`.
    #[arg(long, default_value = "auto")]
    pub device: String,
    /// Deterministic evaluation seed.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
}

/// `folo world bench`.
#[derive(Debug, Args)]
pub struct WorldBenchArgs {
    /// Path to a `.folo` (`TaskKind::World`) weights or checkpoint file.
    #[arg(long, value_name = "PATH")]
    pub model: PathBuf,
    /// Comma-separated built-in 4-axis benchmark environments (`arena`, `breakout`, `drive`; run `folo world envs` for all built-in environments)
    /// [default: inferred from the model's action space].
    #[arg(long, value_name = "ENVS", value_delimiter = ',')]
    pub envs: Vec<String>,
    /// Autoregressive rollout horizon in steps [>= 1].
    #[arg(long, default_value_t = 16)]
    pub horizon: u32,
    /// Episodes evaluated per environment [>= 1].
    #[arg(long, default_value_t = 4)]
    pub episodes: u32,
    /// ODE solver override [default: the model's stored default solver].
    #[arg(long, value_enum)]
    pub solver: Option<WorldSolverArg>,
    /// ODE denoising steps per frame override [>= 1] [default: the model's stored default].
    #[arg(long)]
    pub denoise_steps: Option<usize>,
    /// Classifier-free guidance scale [>= 0] (`1.0` disables CFG).
    #[arg(long, default_value_t = 1.0)]
    pub cfg: f32,
    /// Device: `auto`, `cpu`, `gpu`, or `gpu:<n>`.
    #[arg(long, default_value = "auto")]
    pub device: String,
    /// Deterministic benchmark seed.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
}

/// `folo world rollout`.
#[derive(Debug, Args)]
#[command(group(clap::ArgGroup::new("source").required(true).args(["data", "env"])))]
pub struct WorldRolloutArgs {
    /// Path to a `.folo` (`TaskKind::World`) weights or checkpoint file.
    #[arg(long, value_name = "PATH")]
    pub model: PathBuf,
    /// Path to the matching `.folo` (`world-vae`) codec (required for latent-space world models).
    #[arg(long, value_name = "PATH")]
    pub vae: Option<PathBuf>,
    /// Built-in environment name to seed the context window and ground truth (run `folo world envs` to list all available environments).
    #[arg(long, value_name = "ENV")]
    pub env: Option<String>,
    /// World dataset folder or `world.yaml` path to seed the context window and ground truth.
    #[arg(long, value_name = "DIR")]
    pub data: Option<PathBuf>,
    /// With `--data`: dataset split to read the seed episode from (`val`, `train`, or `test`) [default: val].
    #[arg(long, value_enum, requires = "data", conflicts_with = "env")]
    pub split: Option<SplitArg>,
    /// With `--data`: 0-based episode index inside the chosen split [default: 0].
    #[arg(long, requires = "data", conflicts_with = "env")]
    pub episode: Option<usize>,
    /// Action sequence: comma-separated discrete indices (`1,2,3`), action names (`up,right,down`), or JSON list
    /// (`[0,1,2]` or `[[0.5,0.2],[-0.5,0.2]]`).
    #[arg(long, value_name = "SPEC", allow_hyphen_values = true)]
    pub actions: Option<String>,
    /// Number of rollout steps [>= 1] [default: length of `--actions`, or 8 when `--actions` is omitted].
    #[arg(long)]
    pub steps: Option<usize>,
    /// With `--env` and no `--actions`: scripted policy generating rollout actions [default: mixed].
    #[arg(long, value_enum, requires = "env", conflicts_with = "data")]
    pub policy: Option<WorldPolicyArg>,
    /// Optional PNG path to write a horizontal rollout filmstrip (ground-truth top row + predicted bottom row when GT is available).
    #[arg(long, value_name = "PATH")]
    pub out: Option<PathBuf>,
    /// ODE solver override [default: the model's stored default solver].
    #[arg(long, value_enum)]
    pub solver: Option<WorldSolverArg>,
    /// ODE denoising steps per frame override [>= 1] [default: the model's stored default].
    #[arg(long)]
    pub denoise_steps: Option<usize>,
    /// ODE flow-time schedule (`uniform`, `cosine`, or `shifted:<S>` with finite `S > 0`).
    #[arg(long, value_name = "SPEC", default_value = "uniform")]
    pub schedule: String,
    /// Classifier-free guidance scale [>= 0] (`1.0` disables CFG).
    #[arg(long, default_value_t = 1.0)]
    pub cfg: f32,
    /// CFG variance-rescaling strength `phi` in `[0..=1]` (`0` disables; active when `--cfg != 1`).
    #[arg(long, value_name = "F32", default_value_t = 0.0)]
    pub cfg_rescale: f32,
    /// Device: `auto`, `cpu`, `gpu`, or `gpu:<n>`.
    #[arg(long, default_value = "auto")]
    pub device: String,
    /// Deterministic rollout seed.
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
}

/// `folo world plan`.
#[derive(Debug, Args)]
pub struct WorldPlanArgs {
    /// Path to a `.folo` (`TaskKind::World`) weights or checkpoint file.
    #[arg(long, value_name = "PATH")]
    pub model: PathBuf,
    /// Path to the matching `.folo` (`world-vae`) codec (required for latent-space world models).
    #[arg(long, value_name = "PATH")]
    pub vae: Option<PathBuf>,
    /// Built-in environment name for closed-loop MPC (run `folo world envs` to list all available environments).
    #[arg(long, value_name = "ENV", conflicts_with = "frames")]
    pub env: Option<String>,
    /// Directory of initial image frames (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.webp`) to seed imagined MPC rollouts
    /// [default: synthetic initial frame when neither `--env` nor `--frames` is set].
    #[arg(long, value_name = "DIR", conflicts_with = "env")]
    pub frames: Option<PathBuf>,
    /// MPC planning strategy (`beam`, `cem`, `mppi`, or `exhaustive`) [default: `beam` for discrete, `cem` for continuous].
    #[arg(long, value_enum)]
    pub planner: Option<WorldPlannerArg>,
    /// Planning lookahead horizon in macro-steps [>= 1].
    #[arg(long, default_value_t = 6)]
    pub horizon: usize,
    /// Candidate trajectory / branch budget (`num_samples` for `cem`/`mppi`, `max_branches` for `exhaustive`,
    /// `continuous_branch_factor` for continuous `beam`, or discrete `beam` budget when `--beam-width` is omitted) [>= 1].
    #[arg(long)]
    pub branches: Option<usize>,
    /// Surviving beams kept per step for `--planner beam` [>= 1] [default: 8].
    #[arg(long)]
    pub beam_width: Option<usize>,
    /// Optimization rounds for `cem` [default: 3] and `mppi` [default: 1] [>= 1].
    #[arg(long)]
    pub iterations: Option<usize>,
    /// Top elite trajectories refitted per round for `cem` [>= 1] [default: min(8, max(1, branches / 4))].
    #[arg(long)]
    pub elites: Option<usize>,
    /// Softmax inverse-temperature for `--planner mppi` (> 0).
    #[arg(long, default_value_t = 1.0)]
    pub temperature: f64,
    /// Per-step reward discount factor in (0, 1].
    #[arg(long, default_value_t = 0.99)]
    pub discount: f64,
    /// Non-negative penalty subtracted proportionally to predicted termination probability [>= 0].
    #[arg(long, default_value_t = 0.0)]
    pub terminal_penalty: f64,
    /// Consecutive world-model transitions per planned macro-action [>= 1].
    #[arg(long, default_value_t = 1)]
    pub action_repeat: usize,
    /// Disable receding-horizon warm-start shifting between consecutive decisions.
    #[arg(long)]
    pub no_warm_start: bool,
    /// Maximum control steps per episode [>= 1].
    #[arg(long, default_value_t = 16)]
    pub steps: usize,
    /// Number of episodes to run [>= 1].
    #[arg(long, default_value_t = 1)]
    pub episodes: usize,
    /// Run a matched-seed uniform random baseline alongside MPC and report both returns and `return_gain`.
    #[arg(long)]
    pub compare_random: bool,
    /// ODE solver override [default: the model's stored default solver].
    #[arg(long, value_enum)]
    pub solver: Option<WorldSolverArg>,
    /// ODE denoising steps per frame override [>= 1] [default: the model's stored default].
    #[arg(long)]
    pub denoise_steps: Option<usize>,
    /// Classifier-free guidance scale [>= 0] (`1.0` disables CFG).
    #[arg(long, default_value_t = 1.0)]
    pub cfg: f64,
    /// Device: `auto`, `cpu`, `gpu`, or `gpu:<n>`.
    #[arg(long, default_value = "auto")]
    pub device: String,
    /// Deterministic master RNG seed.
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
}
