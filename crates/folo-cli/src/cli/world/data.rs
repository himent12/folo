//! `folo world` dataset, VAE, and weight management argument structs (`vae`, `pack`, `split`,
//! `import`, `synth`, `stats`, `check`, `export`, `inspect`).

use std::path::PathBuf;

use super::super::bounds::{define_args, define_subcommands};
use super::{WorldCodecArg, WorldExportDtypeArg, WorldFormatArg, WorldImportModeArg};

define_subcommands! {
    /// Subcommands of `folo world vae`.
    pub enum WorldVaeCommand {
        Train(WorldVaeTrainArgs) => "Train a convolutional `WorldVae` spatial codec on a world episode dataset.",
        Export(WorldVaeExportArgs) => "Export `.folo` (`world-vae`) weights to `f16` or `f32`.",
        Inspect(WorldVaeInspectArgs) => "Inspect `.folo` (`world-vae`) architecture, downsample, channels, latent scale, precision and parameters.",
    }
}

define_args! {
    /// `folo world vae`: train, export, and inspect convolutional `WorldVae` spatial codecs.
    pub struct WorldVaeArgs { #[command(subcommand)] pub command: WorldVaeCommand, }
    /// `folo world vae train`.
    pub struct WorldVaeTrainArgs {
        @world_data,
        @def(downsample: usize = 8, "Spatial downsampling factor (`4` or `8`)."),
        @def(latent_channels: usize = 8, "Number of latent channels `C_z` [1..=512]."),
        @def(base_channels: usize = 32, "Base convolutional channel width at full resolution [1..=1024]."),
        @def(groups: usize = 8, "Number of groups in every `GroupNorm` layer (must divide `--base-channels`) [>= 1]."),
        @arg(size: String, [long, value_name = "WxH", default_value = "64"], "Frame resolution as square `N` or `WxH` (divisible by `--downsample` per side)."),
        @def(epochs: u32 = 16, "Total training epochs [1..=10000]."),
        @def(batch: usize = 16, "Training minibatch size [>= 1]."),
        @def(lr: f64 = 3e-4, "Peak AdamW learning rate in (0, 10)."),
        @device, @amp, @world_cache, @seed,
        @opt_vn(out: PathBuf, "DIR", "Optional output run directory for saving `weights/best.folo` and `weights/last.folo`."),
    }
    /// `folo world vae export`.
    pub struct WorldVaeExportArgs {
        @arg(model: PathBuf, [long, value_name = "PATH"], "Path to a `.folo` (`world-vae`) weights file."),
        @arg(out: PathBuf, [long, visible_alias = "output", value_name = "PATH"], "Output `.folo` file path (must not already exist)."),
        @enum_def(dtype: WorldExportDtypeArg = WorldExportDtypeArg::F16, "Target floating-point precision (`f16` or `f32`)."),
    }
    /// `folo world vae inspect`.
    pub struct WorldVaeInspectArgs { @pos(model: PathBuf, "Path to a `.folo` (`world-vae`) weights file."), }
    /// `folo world pack`.
    pub struct WorldPackArgs {
        @world_src_out,
        @enum_def(codec: WorldCodecArg = WorldCodecArg::Raw, "Target frame encoding codec inside `.fep` shards (`raw`, `png`, or `jpeg`)."),
        @def(jpeg_quality: u8 = 90, "JPEG quality when `--codec jpeg` is selected [1..=100]."),
    }
    /// `folo world split`.
    pub struct WorldSplitArgs {
        @world_src_out, @val_fraction,
        @def(test_fraction: f32 = 0.0, "Fraction of episodes assigned to the `test` split [0..=1]."),
        @seed_u64(0, "Master deterministic shuffle seed."),
    }
    /// `folo world import`.
    pub struct WorldImportArgs {
        @arg(src: PathBuf, [long, value_name = "PATH"], "Source folder (frames/episodes), `episodes.jsonl` manifest, or video file."),
        @arg(out: PathBuf, [long, value_name = "DIR"], "Output world dataset folder (must not exist or be empty)."),
        @opt_vn(log: PathBuf, "FILE", "Optional action log file path (CSV/JSONL; required for `--mode video`, optional filename or path for `--mode frames`)."),
        @enum_def(mode: WorldImportModeArg = WorldImportModeArg::Auto, "Input layout detection mode (`auto`, `frames`, `video`, or `episodes`)."),
        @def(fps: f32 = 15.0, "Nominal framerate written to `world.yaml` and used for timestamp alignment / video extraction (> 0)."),
        @opt_vn(size: String, "WxH", "Optional target frame resolution (`N` or `WxH`) to resize imported frames to."),
        @enum_def(format: WorldFormatArg = WorldFormatArg::Packed, "Output storage layout (`packed` `.fep` shards or loose `frames`)."),
        @enum_def(codec: WorldCodecArg = WorldCodecArg::Png, "Output frame codec (`png`, `jpeg`, or `raw`; `raw` requires `--format packed`)."),
        @val_fraction,
        @opt_vn(episode_len: usize, "N", "With `--mode video`: split extracted frames into fixed-length episodes of N frames [>= 2]."),
        @arg(chunk_overlap: Option<usize>, [long, value_name = "N", requires = "episode_len"], "With `--mode video` and `--episode-len`: shared boundary frames between consecutive chunks."),
        @seed_u64(0, "Master deterministic split seed."),
    }
    /// `folo world synth`.
    pub struct WorldSynthArgs {
        @arg(env: String, [long, value_name = "ENV"], "Built-in environment name (run `folo world envs` to list all core 2D, arcade, and 3D environments)."),
        @arg(out: PathBuf, [long, value_name = "DIR"], "Output dataset folder (staged atomically; must not exist or be empty)."),
        @synth_counts,
        @arg(size: String, [long, value_name = "WxH", default_value = "64"], "Frame resolution as square `N` or `WxH` (`32..=1024` per side)."),
        @enum_def(format: WorldFormatArg = WorldFormatArg::Packed, "Storage layout: `packed` (`.fep` shards) or `frames` (loose PNG folders + `steps.jsonl`)."),
        @synth_policy, @val_fraction, @seed,
        @flag(continuous, "Force continuous action space instead of the environment's default (supported by `arena`, `breakout`, `drive`, `pong`, `fps3d`, `flight3d`, `racer3d`; rejected on discrete-only envs `snake`, `shooter`, `pacman`)."),
    }
    /// `folo world stats`.
    pub struct WorldStatsArgs { @pos(data: PathBuf, "World dataset folder or `world.yaml` path."), }
    /// `folo world check`.
    pub struct WorldCheckArgs {
        @pos(data: PathBuf, "World dataset folder or `world.yaml` path."),
        @flag(headers_only, "Skip decoding every frame (checks headers, transitions, action ranges, leakage and digests only)."),
        @flag(skip_digests, "Skip 64-bit FNV-1a payload digest checks on `.fep` shards."),
    }
    /// `folo world export`.
    pub struct WorldExportArgs {
        @world_model,
        @enum_def(dtype: WorldExportDtypeArg = WorldExportDtypeArg::F16, "Target floating-point precision (`f16` or `f32`)."),
        @arg(output: Option<PathBuf>, [long, visible_alias = "out", value_name = "PATH"], "Output `.folo` file [default: next to `--model` as `<stem>-f16.folo` or `<stem>-f32.folo`, with `-2`, `-3`, ... when taken]."),
    }
    /// `folo world inspect`.
    pub struct WorldInspectArgs { @pos(model: PathBuf, "Path to a `.folo` (`TaskKind::World`) weights or checkpoint file."), }
}
