//! `folo world` subcommands and arguments (`envs`, `synth`, `stats`, `check`, `train`, `eval`, `bench`,
//! `rollout`, `export`, `inspect`).

use std::path::PathBuf;

use clap::{Args, Subcommand, ValueEnum};

use super::SplitArg;

/// `folo world`: world-model environments, episode datasets, training, evaluation, benchmarks, rollouts and weights.
#[derive(Debug, Args)]
pub struct WorldArgs {
    #[command(subcommand)]
    pub command: WorldCommand,
}

/// Subcommands of `folo world`.
#[derive(Debug, Subcommand)]
#[allow(clippy::large_enum_variant)]
pub enum WorldCommand {
    /// List built-in deterministic simulation environments (`arena`, `breakout`, `drive`).
    Envs,
    /// Generate a synthetic world episode dataset from a built-in environment (`packed` `.fep` shards or loose `frames/`).
    Synth(WorldSynthArgs),
    /// Print world dataset statistics (splits, episodes, frames, action distribution, rewards and dones).
    Stats(WorldStatsArgs),
    /// Validate a world dataset (`.fep` digests, frame decoding, transitions, action ranges, leakage and degeneracy).
    /// Exits 1 when errors are found.
    Check(WorldCheckArgs),
    /// Train a `FlowWorldModel` on a world episode dataset.
    Train(WorldTrainArgs),
    /// Evaluate a `.folo` world model on a held-out dataset split or built-in environment.
    Eval(WorldEvalArgs),
    /// Run the 4-axis world-model benchmark suite (`folo-bench::world`) on a `.folo` world model.
    Bench(WorldBenchArgs),
    /// Run an autoregressive world-model rollout from a built-in environment or dataset episode, with optional PNG filmstrip output.
    Rollout(WorldRolloutArgs),
    /// Export `.folo` world weights to `f16` or `f32`.
    Export(WorldExportArgs),
    /// Inspect `.folo` (`TaskKind::World`) header metadata, architecture, action space, precision and parameter count.
    Inspect(WorldInspectArgs),
}

/// On-disk storage format of `folo world synth`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum WorldFormatArg {
    /// Packed `.fep` binary episode shards (`shards/<split>-XXXX.fep`).
    #[default]
    Packed,
    /// Loose episode directories (`episodes/<split>/<ep>/frames/*.png` + `steps.jsonl`).
    Frames,
}

/// Scripted rollout policy for `folo world synth` and `folo world rollout`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum WorldPolicyArg {
    /// Blend of expert control, sticky random exploration and edge-probe bursts.
    #[default]
    Mixed,
    /// Deterministic closed-loop expert tailored to the environment.
    Expert,
    /// Pure uniform random action selection.
    Random,
    /// Sticky random exploration (repeats the previous action with probability 0.65).
    Explore,
}

impl WorldPolicyArg {
    /// Convert to `folo_data::world::PolicyKind`.
    pub fn to_policy_kind(self) -> folo_data::world::PolicyKind {
        match self {
            Self::Mixed => folo_data::world::PolicyKind::default(),
            Self::Expert => folo_data::world::PolicyKind::Expert,
            Self::Random => folo_data::world::PolicyKind::Random { sticky_prob: 0.0 },
            Self::Explore => folo_data::world::PolicyKind::Random { sticky_prob: 0.65 },
        }
    }
}

/// Capacity scale preset of `folo world train`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum WorldScaleArg {
    /// Compact scale for fast CPU tests and smoke checks (`folo-world-tiny`).
    #[value(name = "tiny", alias = "folo-world-tiny")]
    Tiny,
    /// Nano interactive world model (`folo-world-n`).
    #[default]
    #[value(name = "folo-world-n", alias = "n")]
    FoloWorldN,
    /// Small world model (`folo-world-s`).
    #[value(name = "folo-world-s", alias = "s")]
    FoloWorldS,
    /// Medium world model (`folo-world-m`).
    #[value(name = "folo-world-m", alias = "m")]
    FoloWorldM,
}

impl WorldScaleArg {
    /// Convert to `folo_world::WorldScale`.
    pub const fn to_world_scale(self) -> folo_world::WorldScale {
        match self {
            Self::Tiny => folo_world::WorldScale::TinyTest,
            Self::FoloWorldN => folo_world::WorldScale::Nano,
            Self::FoloWorldS => folo_world::WorldScale::Small,
            Self::FoloWorldM => folo_world::WorldScale::Medium,
        }
    }
}

/// Optimizer of `folo world train`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum WorldOptimizerArg {
    /// Decoupled AdamW.
    #[default]
    Adamw,
    /// Hybrid Muon + SGD (`MuSgd`).
    Musgd,
}

impl WorldOptimizerArg {
    /// Convert to `folo_world::WorldOptimizerChoice`.
    pub const fn to_optimizer(self) -> folo_world::WorldOptimizerChoice {
        match self {
            Self::Adamw => folo_world::WorldOptimizerChoice::AdamW,
            Self::Musgd => folo_world::WorldOptimizerChoice::MuSgd,
        }
    }
}

/// Explicit ODE integrator for Rectified Flow sampling.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum WorldSolverArg {
    /// First-order explicit Euler (1 NFE per step).
    #[default]
    Euler,
    /// Second-order explicit midpoint (2 NFE per step).
    Midpoint,
    /// Second-order Heun predictor-corrector (2 NFE per step).
    Heun,
}

impl WorldSolverArg {
    /// Convert to `folo_world::OdeSolver`.
    pub const fn to_solver(self) -> folo_world::OdeSolver {
        match self {
            Self::Euler => folo_world::OdeSolver::Euler,
            Self::Midpoint => folo_world::OdeSolver::Midpoint,
            Self::Heun => folo_world::OdeSolver::Heun,
        }
    }

    /// Canonical lowercase name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Euler => "euler",
            Self::Midpoint => "midpoint",
            Self::Heun => "heun",
        }
    }
}

/// Target precision of `folo world export`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum WorldExportDtypeArg {
    /// Half-precision (`F16`) `.folo` world weights.
    #[default]
    F16,
    /// Single-precision (`F32`) `.folo` world weights.
    F32,
}

/// `folo world synth`.
#[derive(Debug, Args)]
pub struct WorldSynthArgs {
    /// Built-in environment name (`arena`, `breakout`, or `drive`).
    #[arg(long, value_name = "ENV")]
    pub env: String,
    /// Output dataset folder (staged atomically; must not exist or be empty).
    #[arg(long, value_name = "DIR")]
    pub out: PathBuf,
    /// Total episodes to generate across `train` and `val` [>= 1].
    #[arg(long, default_value_t = 32)]
    pub episodes: usize,
    /// Maximum rollout steps per episode [>= 1].
    #[arg(long, default_value_t = 32)]
    pub steps: u32,
    /// Frame resolution as square `N` or `WxH` (`32..=1024` per side).
    #[arg(long, value_name = "WxH", default_value = "64")]
    pub size: String,
    /// Storage layout: `packed` (`.fep` shards) or `frames` (loose PNG folders + `steps.jsonl`).
    #[arg(long, value_enum, default_value_t = WorldFormatArg::Packed)]
    pub format: WorldFormatArg,
    /// Scripted policy driving episode rollouts.
    #[arg(long, value_enum, default_value_t = WorldPolicyArg::Mixed)]
    pub policy: WorldPolicyArg,
    /// Fraction of episodes assigned to the `val` split [0..=1].
    #[arg(long, default_value_t = 0.2)]
    pub val_fraction: f32,
    /// Master deterministic RNG seed.
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
    /// Force continuous action space instead of the environment's default.
    #[arg(long)]
    pub continuous: bool,
}

/// `folo world stats`.
#[derive(Debug, Args)]
pub struct WorldStatsArgs {
    /// World dataset folder or `world.yaml` path.
    pub data: PathBuf,
}

/// `folo world check`.
#[derive(Debug, Args)]
pub struct WorldCheckArgs {
    /// World dataset folder or `world.yaml` path.
    pub data: PathBuf,
    /// Skip decoding every frame (checks headers, transitions, action ranges, leakage and digests only).
    #[arg(long)]
    pub headers_only: bool,
    /// Skip 64-bit FNV-1a payload digest checks on `.fep` shards.
    #[arg(long)]
    pub skip_digests: bool,
}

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
    /// World dataset folder or `world.yaml` path to evaluate on.
    #[arg(long, value_name = "DIR")]
    pub data: Option<PathBuf>,
    /// With `--data`: dataset split to evaluate (`val`, `train`, or `test`) [default: val].
    #[arg(long, value_enum, requires = "data", conflicts_with = "env")]
    pub split: Option<SplitArg>,
    /// Built-in environment name (`arena`, `breakout`, or `drive`) to evaluate on.
    #[arg(long, value_name = "ENV")]
    pub env: Option<String>,
    /// Autoregressive rollout horizon in steps [>= 1].
    #[arg(long, default_value_t = 8)]
    pub horizon: usize,
    /// Maximum number of episodes to evaluate [>= 1].
    #[arg(long, default_value_t = 4)]
    pub episodes: usize,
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
    /// Comma-separated built-in environments to benchmark (`arena`, `breakout`, `drive`)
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
    /// Built-in environment name (`arena`, `breakout`, or `drive`) to seed the context window and ground truth.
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
    /// Classifier-free guidance scale [>= 0] (`1.0` disables CFG).
    #[arg(long, default_value_t = 1.0)]
    pub cfg: f32,
    /// Device: `auto`, `cpu`, `gpu`, or `gpu:<n>`.
    #[arg(long, default_value = "auto")]
    pub device: String,
    /// Deterministic rollout seed.
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
}

/// `folo world export`.
#[derive(Debug, Args)]
pub struct WorldExportArgs {
    /// Path to a `.folo` (`TaskKind::World`) weights or checkpoint file.
    #[arg(long, value_name = "PATH")]
    pub model: PathBuf,
    /// Target floating-point precision (`f16` or `f32`).
    #[arg(long, value_enum, default_value_t = WorldExportDtypeArg::F16)]
    pub dtype: WorldExportDtypeArg,
    /// Output `.folo` file [default: next to `--model` as `<stem>-f16.folo` or `<stem>-f32.folo`, with `-2`, `-3`, ... when taken].
    #[arg(long, visible_alias = "out", value_name = "PATH")]
    pub output: Option<PathBuf>,
}

/// `folo world inspect`.
#[derive(Debug, Args)]
pub struct WorldInspectArgs {
    /// Path to a `.folo` (`TaskKind::World`) weights or checkpoint file.
    pub model: PathBuf,
}
