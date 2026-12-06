//! `folo world` dataset, VAE, and weight management argument structs (`vae`, `pack`, `split`,
//! `import`, `synth`, `stats`, `check`, `export`, `inspect`).

use std::path::PathBuf;

use clap::{Args, Subcommand};

use super::{
    WorldCacheArg, WorldCodecArg, WorldExportDtypeArg, WorldFormatArg, WorldImportModeArg, WorldPolicyArg,
};

/// `folo world vae`: train, export, and inspect convolutional `WorldVae` spatial codecs.
#[derive(Debug, Args)]
pub struct WorldVaeArgs {
    #[command(subcommand)]
    pub command: WorldVaeCommand,
}

/// Subcommands of `folo world vae`.
#[derive(Debug, Subcommand)]
pub enum WorldVaeCommand {
    /// Train a convolutional `WorldVae` spatial codec on a world episode dataset.
    Train(WorldVaeTrainArgs),
    /// Export `.folo` (`world-vae`) weights to `f16` or `f32`.
    Export(WorldVaeExportArgs),
    /// Inspect `.folo` (`world-vae`) architecture, downsample, channels, latent scale, precision and parameters.
    Inspect(WorldVaeInspectArgs),
}

/// `folo world vae train`.
#[derive(Debug, Args)]
pub struct WorldVaeTrainArgs {
    /// World dataset folder or `world.yaml` path.
    #[arg(long, value_name = "DIR")]
    pub data: PathBuf,
    /// Spatial downsampling factor (`4` or `8`).
    #[arg(long, default_value_t = 8)]
    pub downsample: usize,
    /// Number of latent channels `C_z` [1..=512].
    #[arg(long, default_value_t = 8)]
    pub latent_channels: usize,
    /// Base convolutional channel width at full resolution [1..=1024].
    #[arg(long, default_value_t = 32)]
    pub base_channels: usize,
    /// Number of groups in every `GroupNorm` layer (must divide `--base-channels`) [>= 1].
    #[arg(long, default_value_t = 8)]
    pub groups: usize,
    /// Frame resolution as square `N` or `WxH` (divisible by `--downsample` per side).
    #[arg(long, value_name = "WxH", default_value = "64")]
    pub size: String,
    /// Total training epochs [1..=10000].
    #[arg(long, default_value_t = 16)]
    pub epochs: u32,
    /// Training minibatch size [>= 1].
    #[arg(long, default_value_t = 16)]
    pub batch: usize,
    /// Peak AdamW learning rate in (0, 10).
    #[arg(long, default_value_t = 3e-4)]
    pub lr: f64,
    /// Device: `auto`, `cpu`, `gpu`, or `gpu:<n>`.
    #[arg(long, default_value = "auto")]
    pub device: String,
    /// Enable mixed-precision training (`f16` autocast + `GradScaler`; requires GPU tensor cores).
    #[arg(long)]
    pub amp: bool,
    /// Training episode frame cache mode (`none` or `ram`).
    #[arg(long, value_enum, default_value_t = WorldCacheArg::None)]
    pub cache: WorldCacheArg,
    /// Master deterministic RNG seed.
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
    /// Optional output run directory for saving `weights/best.folo` and `weights/last.folo`.
    #[arg(long, value_name = "DIR")]
    pub out: Option<PathBuf>,
}

/// `folo world vae export`.
#[derive(Debug, Args)]
pub struct WorldVaeExportArgs {
    /// Path to a `.folo` (`world-vae`) weights file.
    #[arg(long, value_name = "PATH")]
    pub model: PathBuf,
    /// Output `.folo` file path (must not already exist).
    #[arg(long, visible_alias = "output", value_name = "PATH")]
    pub out: PathBuf,
    /// Target floating-point precision (`f16` or `f32`).
    #[arg(long, value_enum, default_value_t = WorldExportDtypeArg::F16)]
    pub dtype: WorldExportDtypeArg,
}

/// `folo world vae inspect`.
#[derive(Debug, Args)]
pub struct WorldVaeInspectArgs {
    /// Path to a `.folo` (`world-vae`) weights file.
    pub model: PathBuf,
}

/// `folo world pack`.
#[derive(Debug, Args)]
pub struct WorldPackArgs {
    /// Source world dataset folder or `world.yaml` path.
    #[arg(long, value_name = "DIR")]
    pub data: PathBuf,
    /// Output dataset folder (must not exist or be empty).
    #[arg(long, value_name = "DIR")]
    pub out: PathBuf,
    /// Target frame encoding codec inside `.fep` shards (`raw`, `png`, or `jpeg`).
    #[arg(long, value_enum, default_value_t = WorldCodecArg::Raw)]
    pub codec: WorldCodecArg,
    /// JPEG quality when `--codec jpeg` is selected [1..=100].
    #[arg(long, default_value_t = 90)]
    pub jpeg_quality: u8,
}

/// `folo world split`.
#[derive(Debug, Args)]
pub struct WorldSplitArgs {
    /// Source world dataset folder or `world.yaml` path.
    #[arg(long, value_name = "DIR")]
    pub data: PathBuf,
    /// Output dataset folder (must not exist or be empty).
    #[arg(long, value_name = "DIR")]
    pub out: PathBuf,
    /// Fraction of episodes assigned to the `val` split [0..=1].
    #[arg(long, default_value_t = 0.2)]
    pub val_fraction: f32,
    /// Fraction of episodes assigned to the `test` split [0..=1].
    #[arg(long, default_value_t = 0.0)]
    pub test_fraction: f32,
    /// Master deterministic shuffle seed.
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
}

/// `folo world import`.
#[derive(Debug, Args)]
pub struct WorldImportArgs {
    /// Source folder (frames/episodes), `episodes.jsonl` manifest, or video file.
    #[arg(long, value_name = "PATH")]
    pub src: PathBuf,
    /// Output world dataset folder (must not exist or be empty).
    #[arg(long, value_name = "DIR")]
    pub out: PathBuf,
    /// Optional action log file path (CSV/JSONL; required for `--mode video`, optional filename or path for `--mode frames`).
    #[arg(long, value_name = "FILE")]
    pub log: Option<PathBuf>,
    /// Input layout detection mode (`auto`, `frames`, `video`, or `episodes`).
    #[arg(long, value_enum, default_value_t = WorldImportModeArg::Auto)]
    pub mode: WorldImportModeArg,
    /// Nominal framerate written to `world.yaml` and used for timestamp alignment / video extraction (> 0).
    #[arg(long, default_value_t = 15.0)]
    pub fps: f32,
    /// Optional target frame resolution (`N` or `WxH`) to resize imported frames to.
    #[arg(long, value_name = "WxH")]
    pub size: Option<String>,
    /// Output storage layout (`packed` `.fep` shards or loose `frames`).
    #[arg(long, value_enum, default_value_t = WorldFormatArg::Packed)]
    pub format: WorldFormatArg,
    /// Output frame codec (`png`, `jpeg`, or `raw`; `raw` requires `--format packed`).
    #[arg(long, value_enum, default_value_t = WorldCodecArg::Png)]
    pub codec: WorldCodecArg,
    /// Fraction of episodes assigned to the `val` split [0..=1].
    #[arg(long, default_value_t = 0.2)]
    pub val_fraction: f32,
    /// With `--mode video`: split extracted frames into fixed-length episodes of N frames [>= 2].
    #[arg(long, value_name = "N")]
    pub episode_len: Option<usize>,
    /// With `--mode video` and `--episode-len`: shared boundary frames between consecutive chunks.
    #[arg(long, value_name = "N", requires = "episode_len")]
    pub chunk_overlap: Option<usize>,
    /// Master deterministic split seed.
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
}

/// `folo world synth`.
#[derive(Debug, Args)]
pub struct WorldSynthArgs {
    /// Built-in environment name (run `folo world envs` to list all core 2D, arcade, and 3D environments).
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
    /// Force continuous action space instead of the environment's default (supported by `arena`, `breakout`, `drive`, `pong`, `fps3d`, `flight3d`, `racer3d`; rejected on discrete-only envs `snake`, `shooter`, `pacman`).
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
