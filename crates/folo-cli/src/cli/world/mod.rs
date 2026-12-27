//! `folo world` subcommands and shared value enums (`envs`, `synth`, `stats`, `check`, `pack`,
//! `split`, `import`, `vae`, `train`, `eval`, `bench`, `rollout`, `plan`, `export`, `inspect`).

mod data;
mod model;

use super::bounds::{define_args, define_subcommands, define_value_enums, impl_enum_map};
pub use data::*;
pub use model::*;

define_args! {
    /// `folo world`: world-model environments, episode datasets, VAE training, world training, evaluation,
    /// benchmarks, rollouts, planning, and weights.
    pub struct WorldArgs { #[command(subcommand)] pub command: WorldCommand, }
}

define_subcommands! {
    /// Subcommands of `folo world`.
    #[allow(clippy::large_enum_variant)]
    pub enum WorldCommand {
        Envs => "List all built-in deterministic simulation environments (core 2D physics, 2D arcade, and 3D game worlds).",
        Synth(WorldSynthArgs) => "Generate a synthetic world episode dataset from a built-in environment (`packed` `.fep` shards or loose `frames/`).",
        Stats(WorldStatsArgs) => "Print world dataset statistics (splits, episodes, frames, action distribution, rewards and dones).",
        Check(WorldCheckArgs) => "Validate a world dataset (`.fep` digests, frame decoding, transitions, action ranges, leakage and degeneracy).\nExits 1 when errors are found.",
        Pack(WorldPackArgs) => "Pack a loose `frames` (or existing `packed`) world dataset into `.fep` binary episode shards.",
        Split(WorldSplitArgs) => "Deterministically re-split a world dataset at the episode level into train/val/test `.fep` shards.",
        Import(WorldImportArgs) => "Import custom recordings (frames + CSV/JSONL log, video + log via ffmpeg, or `episodes.jsonl`) into a world dataset.",
        Vae(WorldVaeArgs) => "Train, export, and inspect convolutional `WorldVae` spatial codecs (`folo.task = \"world-vae\"`).",
        Train(WorldTrainArgs) => "Train a `FlowWorldModel` on a world episode dataset (pixel-space or latent-space with `--vae`).",
        Eval(WorldEvalArgs) => "Evaluate a `.folo` world model on a held-out dataset split or built-in environment.",
        Bench(WorldBenchArgs) => "Run the 4-axis world-model benchmark suite (`folo-bench::world`) on a `.folo` world model.",
        Rollout(WorldRolloutArgs) => "Run an autoregressive world-model rollout from a built-in environment or dataset episode, with optional PNG filmstrip output.",
        Plan(WorldPlanArgs) => "Run GPU/CPU Model Predictive Control planning (`beam`, `cem`, `mppi`, or `exhaustive`) with a `.folo` world model.",
        Export(WorldExportArgs) => "Export `.folo` world weights to `f16` or `f32`.",
        Inspect(WorldInspectArgs) => "Inspect `.folo` (`TaskKind::World`) header metadata, architecture, action space, precision and parameter count.",
    }
}

define_value_enums! {
    /// On-disk storage format of `folo world synth`.
    pub enum WorldFormatArg [Default] {
        #[default] Packed => "Packed `.fep` binary episode shards (`shards/<split>-XXXX.fep`).",
        Frames => "Loose episode directories (`episodes/<split>/<ep>/frames/*.png` + `steps.jsonl`).",
    }
    /// Scripted rollout policy for `folo world synth` and `folo world rollout`.
    pub enum WorldPolicyArg [Default] {
        #[default] Mixed => "Blend of expert control, sticky random exploration and edge-probe bursts.",
        Expert => "Deterministic closed-loop expert tailored to the environment.",
        Random => "Pure uniform random action selection.",
        Explore => "Sticky random exploration (repeats the previous action with probability 0.65).",
        Paired => "Perturb a sustained continuous command in opposite pairs, or repeat each random discrete action twice.",
    }
    /// Capacity scale preset of `folo world train`.
    pub enum WorldScaleArg [Default] {
        #[value(name = "tiny", alias = "folo-world-tiny")] Tiny => "Compact scale for fast CPU tests and smoke checks (`folo-world-tiny`).",
        #[default] #[value(name = "folo-world-n", alias = "n")] FoloWorldN => "Nano interactive world model (`folo-world-n`).",
        #[value(name = "folo-world-s", alias = "s")] FoloWorldS => "Small world model (`folo-world-s`).",
        #[value(name = "folo-world-m", alias = "m")] FoloWorldM => "Medium world model (`folo-world-m`).",
    }
    /// Optimizer of `folo world train`.
    pub enum WorldOptimizerArg [Default] {
        #[default] Adamw => "Decoupled AdamW.",
        Musgd => "Hybrid Muon + SGD (`MuSgd`).",
    }
    /// Initialization for a World or Omni point forecast.
    #[serde(rename_all = "lowercase")]
    pub enum ForecastNoiseArg [Default, serde::Serialize] {
        #[default] Gaussian => "Start each step at one Gaussian draw.",
        Zero => "Start at zero, with no random draw for this trajectory.",
        Antithetic => "Solve from a Gaussian draw and its negative. Average the raw results before feedback.",
    }
    /// Explicit ODE integrator for Rectified Flow sampling.
    pub enum WorldSolverArg [Default] {
        #[default] Euler => "First-order explicit Euler (1 NFE per step).",
        Midpoint => "Second-order explicit midpoint (2 NFE per step).",
        Heun => "Second-order Heun predictor-corrector (2 NFE per step).",
        #[value(name = "unipc2")] UniPc2 => "Second-order variable-step Adams-Bashforth / UniPC-2 multi-step predictor (1 NFE per step).",
    }
    /// Target precision of `folo world export` and `folo world vae export`.
    pub enum WorldExportDtypeArg [Default] {
        #[default] F16 => "Half-precision (`F16`) `.folo` weights.",
        F32 => "Single-precision (`F32`) `.folo` weights.",
    }
    /// Episode frame caching mode for `folo world train` and `folo world vae train`.
    pub enum WorldCacheArg [Default] {
        #[default] None => "Stream frames from disk shards / loose files on demand.",
        Ram => "Cache decoded & resized training episodes in RAM (`WorldRamCache`; ignored in `--vae` latent mode of `world train`).",
    }
    /// Frame encoding codec for `folo world pack` and `folo world import`.
    pub enum WorldCodecArg [Default] {
        #[value(name = "raw", alias = "raw_rgb24")] Raw => "Uncompressed raw RGB24 bytes (`packed` storage only; fastest training decode).",
        #[default] Png => "Lossless PNG frames.",
        #[value(name = "jpeg", alias = "jpg")] Jpeg => "Lossy JPEG frames.",
    }
    /// Input layout detection mode for `folo world import`.
    pub enum WorldImportModeArg [Default] {
        #[default] Auto => "Detect input layout automatically from `--src` (video file, `episodes.jsonl`, or frames + log folder).",
        Frames => "Single episode folder (`frames/` + CSV/JSONL log) or parent folder of episode subdirectories.",
        Video => "Video file (`.mp4`, `.mkv`, `.webm`, `.avi`, `.mov`) extracted via `ffmpeg` paired with `--log <FILE>`.",
        Episodes => "Standard RL/robotics episode export (`episodes.jsonl` or flat grouped frames + action log).",
    }
    /// MPC planning algorithm of `folo world plan`.
    pub enum WorldPlannerArg {
        #[value(name = "beam", alias = "beam-search", alias = "beam_search")] Beam => "Batched beam search with on-device branch pruning (`beam` or `beam-search`).",
        Cem => "Cross-Entropy Method over discrete categorical or continuous diagonal Gaussian trajectories.",
        Mppi => "Model Predictive Path Integral with softmax importance-weighted trajectory updates.",
        Exhaustive => "Exact exhaustive tree search over all `A^H` discrete action sequences (bounded by `--branches`).",
    }
}

impl WorldPolicyArg {
    /// Convert to `folo_data::world::PolicyKind`.
    pub fn to_policy_kind(self) -> folo_data::world::PolicyKind {
        use folo_data::world::PolicyKind;
        match self {
            Self::Mixed => PolicyKind::default(),
            Self::Expert => PolicyKind::Expert,
            Self::Random => PolicyKind::Random { sticky_prob: 0.0 },
            Self::Explore => PolicyKind::Random { sticky_prob: 0.65 },
            Self::Paired => PolicyKind::Paired,
        }
    }
}
impl ForecastNoiseArg {
    /// Select a noise mode without changing the integration schedule.
    pub fn apply(self, cfg: folo_world::SampleConfig) -> folo_world::SampleConfig {
        cfg.with_deterministic_init(self == Self::Zero).with_antithetic_mean(self == Self::Antithetic)
    }
}
impl_enum_map!(WorldScaleArg, "Convert to `folo_world::WorldScale`.", to_world_scale -> folo_world::WorldScale {
    Tiny => folo_world::WorldScale::TinyTest, FoloWorldN => folo_world::WorldScale::Nano,
    FoloWorldS => folo_world::WorldScale::Small, FoloWorldM => folo_world::WorldScale::Medium,
});
impl_enum_map!(WorldOptimizerArg, "Convert to `folo_world::WorldOptimizerChoice`.", to_optimizer -> folo_world::WorldOptimizerChoice {
    Adamw => folo_world::WorldOptimizerChoice::AdamW, Musgd => folo_world::WorldOptimizerChoice::MuSgd,
});
impl_enum_map!(WorldSolverArg, "Convert to `folo_world::OdeSolver`.", to_solver -> folo_world::OdeSolver {
    Euler => folo_world::OdeSolver::Euler, Midpoint => folo_world::OdeSolver::Midpoint, Heun => folo_world::OdeSolver::Heun, UniPc2 => folo_world::OdeSolver::UniPc2,
});
impl_enum_map!(WorldSolverArg, "Canonical lowercase name.", as_str -> &'static str {
    Euler => "euler", Midpoint => "midpoint", Heun => "heun", UniPc2 => "unipc2",
});
impl_enum_map!(WorldCodecArg, "Convert to `folo_data::world::FrameCodec`.", to_frame_codec -> folo_data::world::FrameCodec {
    Raw => folo_data::world::FrameCodec::RawRgb24, Png => folo_data::world::FrameCodec::Png, Jpeg => folo_data::world::FrameCodec::Jpeg,
});
impl_enum_map!(WorldPlannerArg, "Convert to `folo_world::PlannerKind`.", to_planner_kind -> folo_world::PlannerKind {
    Beam => folo_world::PlannerKind::BeamSearch, Cem => folo_world::PlannerKind::Cem,
    Mppi => folo_world::PlannerKind::Mppi, Exhaustive => folo_world::PlannerKind::Exhaustive,
});
impl_enum_map!(WorldPlannerArg, "Canonical lowercase CLI name.", as_str -> &'static str {
    Beam => "beam", Cem => "cem", Mppi => "mppi", Exhaustive => "exhaustive",
});
