//! Real-world urban dashcam Vision + World + RL/MPC example for FOLO-Omni.
//!
//! Runs the four-stage pipeline on `vijpandaturtle/roadscapes-video` (4 Hz, 192×192):
//!
//! 1. `label` — 4-view multi-scale flip TTA auto-labeling (`folo-vision`) + `.fep` packing.
//! 2. `train` — `FoloOmniModel` joint training (COCO warm-start, EMA Self-Perceptual flow,
//!    calibrated `FuturePyramid`, multi-step Self-Forcing BPTT, optional `SpatialMemoryCell`)
//!    + TD(λ) `WorldValueHead`.
//! 3. `eval` — Unseen real-street evaluation across forecasting horizons (`+0.5s..+2.0s`),
//!    low-light/blackout recovery, ACS, and offline RL+MPC.
//! 4. `video-infer` — 6-clip (30.0 s) live 4 Hz telemetry + imagined frame generation for the HUD.

mod eval;
mod label;
mod train;
mod video_infer;

use std::path::PathBuf;
use std::str::FromStr;

use folo_data::world::ActionSpace;
use serde::{Deserialize, Serialize};

pub const IMG_SIZE: u32 = 192;
pub const FPS: f64 = 4.0;
pub const DT_SEC: f64 = 0.25;
pub const CONTEXT_LEN: usize = 4;
pub const NUM_CLASSES: usize = 3;
pub const CLASS_NAMES: [&str; 3] = ["vehicle", "cyclist", "pedestrian"];
pub const ACTION_NAMES: [&str; 5] = ["Stop/Yield", "Cruise", "Accel", "Steer Left", "Steer Right"];

pub fn action_space() -> ActionSpace {
    ActionSpace::Discrete { names: ACTION_NAMES.iter().map(|s| (*s).to_string()).collect() }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct HumanMeta {
    #[serde(default)]
    pub action: String,
    #[serde(default)]
    pub justification: String,
    #[serde(default)]
    pub instruction: String,
    #[serde(default)]
    pub surroundings: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ClipMeta {
    pub clip_id: String,
    pub split: String,
    pub source_path: String,
    pub num_frames: usize,
    pub actions: Vec<u32>,
    pub speeds: Vec<f32>,
    pub yaws: Vec<f32>,
    #[serde(default)]
    pub human_meta: HumanMeta,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DatasetMetaJson {
    pub hz: f64,
    pub num_frames_per_clip: usize,
    pub action_names: Vec<String>,
    pub train: Vec<ClipMeta>,
    pub val: Vec<ClipMeta>,
}

/// Parse an optional `--flag <value>` or `--flag=<value>` argument, returning an error if missing.
pub fn parse_arg_str(args: &[String], flag: &str) -> Result<Option<String>, Box<dyn std::error::Error>> {
    let prefix = format!("{flag}=");
    let mut i = 0;
    while i < args.len() {
        if let Some(val) = args[i].strip_prefix(&prefix) {
            if val.is_empty() {
                return Err(format!("flag `{flag}` requires a non-empty value").into());
            }
            return Ok(Some(val.to_string()));
        }
        if args[i] == flag {
            let val = args.get(i + 1).ok_or_else(|| format!("flag `{flag}` requires a value"))?;
            if val.starts_with("--") {
                return Err(format!("flag `{flag}` requires a value (got `{val}`)").into());
            }
            return Ok(Some(val.clone()));
        }
        i += 1;
    }
    Ok(None)
}

/// Parse a typed `--flag <value>` argument with default fallback, failing loudly on malformed values.
pub fn parse_arg<T: FromStr>(args: &[String], flag: &str, default: T) -> Result<T, Box<dyn std::error::Error>>
where
    T::Err: std::fmt::Display,
{
    match parse_arg_str(args, flag)? {
        Some(raw) => raw.parse::<T>().map_err(|e| format!("invalid value `{raw}` for `{flag}`: {e}").into()),
        None => Ok(default),
    }
}

pub fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

/// Reject unknown/typo flags and stray positional tokens before doing any device or filesystem work.
pub fn validate_known_flags(
    args: &[String],
    value_flags: &[&str],
    bool_flags: &[&str],
) -> Result<(), Box<dyn std::error::Error>> {
    let mut i = 0;
    while i < args.len() {
        let tok = args[i].as_str();
        if let Some((flag, _)) = tok.split_once('=') {
            if !value_flags.contains(&flag) {
                return Err(format!("unknown flag `{flag}` in `{tok}`").into());
            }
            i += 1;
        } else if value_flags.contains(&tok) {
            if i + 1 >= args.len() || args[i + 1].starts_with("--") {
                return Err(format!("flag `{tok}` requires a value").into());
            }
            i += 2;
        } else if bool_flags.contains(&tok) {
            i += 1;
        } else {
            return Err(format!("unknown argument `{tok}`").into());
        }
    }
    Ok(())
}

pub fn work_dir_from_args(args: &[String]) -> Result<PathBuf, Box<dyn std::error::Error>> {
    Ok(parse_arg_str(args, "--work-dir")?
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("work-omni-dashcam")))
}

/// Scalar ego-corridor hazard risk in `[0.0, 2.0]` computed from normalized traffic detections.
pub fn corridor_hazard_risk(boxes: &[(u32, f32, f32, f32, f32)]) -> f32 {
    let mut risks = Vec::with_capacity(boxes.len());
    for &(cls, cx, cy, w, h) in boxes {
        let y2 = (cy + 0.5 * h).min(0.85);
        let lat = (1.0 - ((cx - 0.5).abs() / 0.34).min(1.0)).powi(2);
        if lat <= 0.01 {
            continue;
        }
        let prox = ((y2 - 0.36) / 0.42).clamp(0.0, 1.0);
        let scale = ((w * h).sqrt() * 2.2).clamp(0.0, 1.0);
        let cls_w = match cls {
            2 => 2.1,
            1 => 1.5,
            _ => 1.05,
        };
        risks.push(cls_w * lat * (0.65 * prox + 0.35 * scale));
    }
    if risks.is_empty() {
        return 0.0;
    }
    risks.sort_by(|a, b| b.total_cmp(a));
    let top = risks[0];
    let rest: f32 = risks[1..].iter().sum();
    (top + 0.25 * rest).clamp(0.0, 2.0)
}

fn print_usage() {
    eprintln!(
        "Usage: cargo run --release -p folo-omni --example omni-dashcam -- <subcommand> [options]\n\
         \n\
         Subcommands:\n\
         \x20 label        Auto-label extracted frames with a COCO teacher and pack .fep shards\n\
         \x20 train        Train FoloOmniModel + DreamerV3 TD(lambda) WorldValueHead\n\
         \x20 eval         Evaluate on unseen clips (forecasting, blackout recovery, ACS, RL+MPC)\n\
         \x20 video-infer  Generate 30s live 4 Hz telemetry and imagined frames for the HUD video\n\
         \n\
         Common options:\n\
         \x20 --work-dir <DIR>      Working directory for frames, dataset, and outputs (default: work-omni-dashcam)\n\
         \x20 --out-subdir <NAME>   Output subdirectory inside --work-dir (default: out)\n\
         \x20 --value-head <PATH>   Optional explicit path to value_head_real_dashcam.folo (eval / video-infer)\n\
         \x20 --device <gpu|cpu>    Execution device (default: gpu)"
    );
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print_usage();
        return Ok(());
    }
    match args.first().map(String::as_str) {
        None | Some("help") => {
            print_usage();
            Ok(())
        }
        Some("label") => label::run_label(&args[1..]),
        Some("train") => train::run_train(&args[1..]),
        Some("eval") => eval::run_eval(&args[1..]),
        Some("video-infer") => video_infer::run_video_infer(&args[1..]),
        Some(other) => {
            print_usage();
            Err(format!("unknown subcommand `{other}`").into())
        }
    }
}
