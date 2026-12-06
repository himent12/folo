//! `folo world` subcommands and shared value enums (`envs`, `synth`, `stats`, `check`, `pack`,
//! `split`, `import`, `vae`, `train`, `eval`, `bench`, `rollout`, `plan`, `export`, `inspect`).

mod data;
mod model;

use clap::{Args, Subcommand, ValueEnum};

pub use data::*;
pub use model::*;

/// `folo world`: world-model environments, episode datasets, VAE training, world training, evaluation,
/// benchmarks, rollouts, planning, and weights.
#[derive(Debug, Args)]
pub struct WorldArgs {
    #[command(subcommand)]
    pub command: WorldCommand,
}

/// Subcommands of `folo world`.
#[derive(Debug, Subcommand)]
#[allow(clippy::large_enum_variant)]
pub enum WorldCommand {
    /// List all built-in deterministic simulation environments (core 2D physics, 2D arcade, and 3D game worlds).
    Envs,
    /// Generate a synthetic world episode dataset from a built-in environment (`packed` `.fep` shards or loose `frames/`).
    Synth(WorldSynthArgs),
    /// Print world dataset statistics (splits, episodes, frames, action distribution, rewards and dones).
    Stats(WorldStatsArgs),
    /// Validate a world dataset (`.fep` digests, frame decoding, transitions, action ranges, leakage and degeneracy).
    /// Exits 1 when errors are found.
    Check(WorldCheckArgs),
    /// Pack a loose `frames` (or existing `packed`) world dataset into `.fep` binary episode shards.
    Pack(WorldPackArgs),
    /// Deterministically re-split a world dataset at the episode level into train/val/test `.fep` shards.
    Split(WorldSplitArgs),
    /// Import custom recordings (frames + CSV/JSONL log, video + log via ffmpeg, or `episodes.jsonl`) into a world dataset.
    Import(WorldImportArgs),
    /// Train, export, and inspect convolutional `WorldVae` spatial codecs (`folo.task = "world-vae"`).
    Vae(WorldVaeArgs),
    /// Train a `FlowWorldModel` on a world episode dataset (pixel-space or latent-space with `--vae`).
    Train(WorldTrainArgs),
    /// Evaluate a `.folo` world model on a held-out dataset split or built-in environment.
    Eval(WorldEvalArgs),
    /// Run the 4-axis world-model benchmark suite (`folo-bench::world`) on a `.folo` world model.
    Bench(WorldBenchArgs),
    /// Run an autoregressive world-model rollout from a built-in environment or dataset episode, with optional PNG filmstrip output.
    Rollout(WorldRolloutArgs),
    /// Run GPU/CPU Model Predictive Control planning (`beam`, `cem`, `mppi`, or `exhaustive`) with a `.folo` world model.
    Plan(WorldPlanArgs),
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

/// Target precision of `folo world export` and `folo world vae export`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum WorldExportDtypeArg {
    /// Half-precision (`F16`) `.folo` weights.
    #[default]
    F16,
    /// Single-precision (`F32`) `.folo` weights.
    F32,
}

/// Episode frame caching mode for `folo world train` and `folo world vae train`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum WorldCacheArg {
    /// Stream frames from disk shards / loose files on demand.
    #[default]
    None,
    /// Cache decoded & resized training episodes in RAM (`WorldRamCache`; ignored in `--vae` latent mode of `world train`).
    Ram,
}

/// Frame encoding codec for `folo world pack` and `folo world import`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum WorldCodecArg {
    /// Uncompressed raw RGB24 bytes (`packed` storage only; fastest training decode).
    #[value(name = "raw", alias = "raw_rgb24")]
    Raw,
    /// Lossless PNG frames.
    #[default]
    Png,
    /// Lossy JPEG frames.
    #[value(name = "jpeg", alias = "jpg")]
    Jpeg,
}

impl WorldCodecArg {
    /// Convert to `folo_data::world::FrameCodec`.
    pub const fn to_frame_codec(self) -> folo_data::world::FrameCodec {
        match self {
            Self::Raw => folo_data::world::FrameCodec::RawRgb24,
            Self::Png => folo_data::world::FrameCodec::Png,
            Self::Jpeg => folo_data::world::FrameCodec::Jpeg,
        }
    }
}

/// Input layout detection mode for `folo world import`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum WorldImportModeArg {
    /// Detect input layout automatically from `--src` (video file, `episodes.jsonl`, or frames + log folder).
    #[default]
    Auto,
    /// Single episode folder (`frames/` + CSV/JSONL log) or parent folder of episode subdirectories.
    Frames,
    /// Video file (`.mp4`, `.mkv`, `.webm`, `.avi`, `.mov`) extracted via `ffmpeg` paired with `--log <FILE>`.
    Video,
    /// Standard RL/robotics episode export (`episodes.jsonl` or flat grouped frames + action log).
    Episodes,
}

/// MPC planning algorithm of `folo world plan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum WorldPlannerArg {
    /// Batched beam search with on-device branch pruning (`beam` or `beam-search`).
    #[value(name = "beam", alias = "beam-search", alias = "beam_search")]
    Beam,
    /// Cross-Entropy Method over discrete categorical or continuous diagonal Gaussian trajectories.
    Cem,
    /// Model Predictive Path Integral with softmax importance-weighted trajectory updates.
    Mppi,
    /// Exact exhaustive tree search over all `A^H` discrete action sequences (bounded by `--branches`).
    Exhaustive,
}

impl WorldPlannerArg {
    /// Convert to `folo_world::PlannerKind`.
    pub const fn to_planner_kind(self) -> folo_world::PlannerKind {
        match self {
            Self::Beam => folo_world::PlannerKind::BeamSearch,
            Self::Cem => folo_world::PlannerKind::Cem,
            Self::Mppi => folo_world::PlannerKind::Mppi,
            Self::Exhaustive => folo_world::PlannerKind::Exhaustive,
        }
    }

    /// Canonical lowercase CLI name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Beam => "beam",
            Self::Cem => "cem",
            Self::Mppi => "mppi",
            Self::Exhaustive => "exhaustive",
        }
    }
}
