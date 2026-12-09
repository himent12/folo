//! Real-world urban dashcam Vision + World + RL/MPC example for FOLO-Omni.
//!
//! Runs the full four-stage pipeline on `vijpandaturtle/roadscapes-video` (4 Hz, 192×192):
//!
//! 1. `label` — 4-view multi-scale flip TTA auto-labeling (`folo-vision`) + `.fep` packing.
//! 2. `train` — `FoloOmniModel` joint training (COCO warm-start, EMA Self-Perceptual flow,
//!    calibrated `FuturePyramid`, BPTT `SpatialMemoryCell`) + TD(λ) `WorldValueHead`.
//! 3. `eval` — Apples-to-apples unseen real-street evaluation across forecasting horizons
//!    (`+0.5s..+2.0s`), low-light/blackout recovery, ACS, and offline RL+MPC.
//! 4. `video-infer` — 6-clip (30.0 s) live 4 Hz telemetry + imagined frame generation for the HUD.

mod eval;
mod label;
mod train;
mod video_infer;

use std::path::PathBuf;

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

pub fn parse_arg_str(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

pub fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

pub fn work_dir_from_args(args: &[String]) -> PathBuf {
    parse_arg_str(args, "--work-dir").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("work-omni-dashcam"))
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
         \x20 eval         Evaluate on unseen test clips (forecasting, blackout recovery, ACS, RL+MPC)\n\
         \x20 video-infer  Generate 30s live 4 Hz telemetry and imagined frames for the HUD video\n\
         \n\
         Common options:\n\
         \x20 --work-dir <DIR>    Working directory for frames, dataset, and outputs (default: work-omni-dashcam)\n\
         \x20 --out-subdir <NAME> Output subdirectory inside --work-dir (default: out)\n\
         \x20 --device <gpu|cpu>  Execution device (default: gpu)"
    );
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str).unwrap_or("help") {
        "label" => label::run_label(&args[1..])?,
        "train" => train::run_train(&args[1..])?,
        "eval" => eval::run_eval(&args[1..])?,
        "video-infer" => video_infer::run_video_infer(&args[1..])?,
        _ => print_usage(),
    }
    Ok(())
}
