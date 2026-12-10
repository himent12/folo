//! Path of Exile 2 (PoE2) Vision + World + Imagination RL/MPC Bot example for FOLO-Omni.
//!
//! Runs the complete five-stage pipeline on real PoE2 boss/endgame gameplay footage (4 Hz, 192×192)
//! and/or the built-in deterministic pure-Rust PoE2 Boss Arena Simulator (`sim/`):
//!
//! 1. `pack` — Pack real PoE2 extracted frames + GPU-labeled boxes (`train_boxes.json` /
//!    `val_boxes.json`) + HUD Life/Mana + inverse optical-flow actions into `.fep`
//!    world shards, OR generate a pure-Rust `poe2_boss_arena` dataset (`--from-sim`).
//! 2. `train` — Train `FoloOmniModel` (`OmniTrainer`, `Joint` mode) + DreamerV3/TD-MPC2
//!    `OmniActorCritic` (`OmniRlTrainer`) + optional TD(λ) `WorldValueHead`.
//! 3. `eval` — Evaluate on unseen held-out PoE2 clips: per-class clean detection mAP@50,
//!    `+0.5s..+2.0s` open-loop imagination & `FuturePyramid` anticipation, temporal
//!    occlusion recovery (`TemporalDetectEngine`), 8-action batched ACS
//!    (`BatchedOmniRolloutEngine`), and offline RL+MPC policy scoring.
//! 4. `sim-eval` — Closed-loop head-to-head stress-test inside the deterministic PoE2 Boss
//!    Arena Simulator comparing `OmniActorCritic`, `OmniPlanner` (Policy-Guided &
//!    Object-Aware GPU MPC), `Scripted Tactical Oracle`, and `Random Policy`.
//! 5. `video-infer` — Run live 4 Hz `TemporalDetectEngine` + 8-branch `BatchedOmniRolloutEngine` +
//!    critic inference on held-out PoE2 clips to feed `scripts/render_poe2_hud.py`.

mod eval;
mod pack;
mod sim;
mod sim_eval;
mod train;
mod video_infer;

use std::path::PathBuf;
use std::str::FromStr;

use folo_api::OmniPlanObjective;
use folo_data::world::ActionSpace;
use serde::{Deserialize, Serialize};

pub const IMG_SIZE: u32 = 192;
pub const FPS: f64 = 4.0;
pub const DT_SEC: f64 = 0.25;
pub const CONTEXT_LEN: usize = 4;
pub const NUM_CLASSES: usize = 5;
pub const CLASS_NAMES: [&str; NUM_CLASSES] = ["player", "enemy", "aoe_hazard", "projectile", "loot"];
pub const NUM_ACTIONS: usize = 8;
pub const ACTION_NAMES: [&str; NUM_ACTIONS] = [
    "Hold/Attack",
    "Move/Kite North",
    "Move/Kite South",
    "Move/Kite West",
    "Move/Kite East",
    "Dodge Roll",
    "Skill Burst",
    "Life Flask",
];

pub fn action_space() -> ActionSpace {
    ActionSpace::Discrete { names: ACTION_NAMES.iter().map(|s| (*s).to_string()).collect() }
}

/// Default object-aware + neural-reward planning objectives for PoE2 tactical combat.
pub fn poe2_objectives() -> Vec<OmniPlanObjective> {
    vec![
        OmniPlanObjective::NeuralReward { weight: 1.0 },
        OmniPlanObjective::Avoid {
            actor_class: "player".into(),
            hazard_class: "aoe_hazard".into(),
            min_dist_norm: 0.24,
            penalty: 0.85,
        },
        OmniPlanObjective::Avoid {
            actor_class: "player".into(),
            hazard_class: "projectile".into(),
            min_dist_norm: 0.18,
            penalty: 0.55,
        },
        OmniPlanObjective::Approach {
            actor_class: "player".into(),
            target_class: "loot".into(),
            weight: 0.18,
        },
        OmniPlanObjective::KeepVisible { class_name: "enemy".into(), bonus: 0.06 },
    ]
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ClipMeta {
    pub clip_id: String,
    pub split: String,
    #[serde(default)]
    pub source_id: String,
    #[serde(default)]
    pub scenario: String,
    #[serde(default)]
    pub title: String,
    pub num_frames: usize,
    pub actions: Vec<u32>,
    pub hp_pct: Vec<f32>,
    pub mana_pct: Vec<f32>,
    #[serde(default)]
    pub flow_dx: Vec<f32>,
    #[serde(default)]
    pub flow_dy: Vec<f32>,
    #[serde(default)]
    pub flow_speed: Vec<f32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DatasetMetaJson {
    pub hz: f64,
    pub num_frames_per_clip: usize,
    pub action_names: Vec<String>,
    #[serde(default)]
    pub class_names: Vec<String>,
    pub train: Vec<ClipMeta>,
    pub val: Vec<ClipMeta>,
}

/// Parse an optional `--flag <value>` or `--flag=<value>` argument, failing on missing values.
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

/// Reject unknown/typo flags and stray positional tokens before touching devices or files.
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
        .unwrap_or_else(|| PathBuf::from("work-omni-poe2")))
}

/// Scalar PoE2 tactical danger around the center-tracked hero in `[0.0, 2.5]` computed from
/// normalized entity boxes `(class_id, cx, cy, w, h)` and optional `hp_pct in [0, 1]`.
pub fn tactical_threat_risk(boxes: &[(u32, f32, f32, f32, f32)], hp_pct: f32) -> f32 {
    // Anchor hero near center (PoE2 camera tracks the hero at ~(0.50, 0.46)).
    let (mut px, mut py) = (0.50f32, 0.46f32);
    let mut best_center_d = f32::INFINITY;
    for &(cls, cx, cy, _, _) in boxes {
        if cls == 0 {
            let d = (cx - 0.50).hypot(cy - 0.46);
            if d < 0.20 && d < best_center_d {
                best_center_d = d;
                px = cx;
                py = cy;
            }
        }
    }

    let mut risks = Vec::with_capacity(boxes.len());
    for &(cls, cx, cy, w, h) in boxes {
        let dist = (cx - px).hypot(cy - py);
        match cls {
            // 2: aoe_hazard (telegraphed slam zones & ground pools)
            2 => {
                let rad = 0.5 * w.hypot(h).max(0.08);
                let inside = (1.0 - (dist / (rad + 0.12)).min(1.0)).powf(1.3);
                if inside > 0.02 {
                    risks.push(1.65 * inside);
                }
            }
            // 3: projectile (incoming bolts/orbs/beams)
            3 => {
                let prox = (1.0 - (dist / 0.28).min(1.0)).powi(2);
                if prox > 0.02 {
                    risks.push(1.20 * prox);
                }
            }
            // 1: enemy (boss/elite melee pressure)
            1 => {
                let rad = 0.5 * w.max(h);
                let prox = (1.0 - ((dist - rad * 0.5).max(0.0) / 0.25).min(1.0)).powf(1.5);
                if prox > 0.02 {
                    let boss_boost = if w * h > 0.022 { 1.35 } else { 0.80 };
                    risks.push(boss_boost * prox);
                }
            }
            _ => {}
        }
    }
    if risks.is_empty() {
        return 0.0;
    }
    risks.sort_by(|a, b| b.total_cmp(a));
    let top = risks[0];
    let rest: f32 = risks[1..].iter().sum();
    let hp_mult = if hp_pct < 0.35 {
        1.35
    } else if hp_pct < 0.60 {
        1.12
    } else {
        1.0
    };
    ((top + 0.28 * rest) * hp_mult).clamp(0.0, 2.5)
}

fn print_usage() {
    eprintln!(
        "Usage: cargo run --release -p folo-omni --example omni-poe2 -- <subcommand> [options]\n\
         \n\
         Subcommands:\n\
         \x20 pack         Pack real PoE2 frames + GPU boxes into .fep shards (or --from-sim)\n\
         \x20 train        Train FoloOmniModel + OmniActorCritic RL + optional TD(lambda) ValueHead\n\
         \x20 eval         Evaluate on unseen PoE2 clips (forecasting, occlusion, ACS, RL+MPC)\n\
         \x20 sim-eval     Closed-loop PoE2 Boss Arena Simulator head-to-head RL/MPC stress-test\n\
         \x20 video-infer  Run live 4 Hz TemporalDetect + 8-branch BatchedRollout HUD inference\n\
         \n\
         Common options:\n\
         \x20 --work-dir <DIR>      Working directory outside git (default: work-omni-poe2)\n\
         \x20 --out-subdir <NAME>   Output subdirectory inside --work-dir (default: out)\n\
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
        Some("pack") => pack::run_pack(&args[1..]),
        Some("train") => train::run_train(&args[1..]),
        Some("eval") => eval::run_eval(&args[1..]),
        Some("sim-eval") => sim_eval::run_sim_eval(&args[1..]),
        Some("video-infer") => video_infer::run_video_infer(&args[1..]),
        Some(other) => {
            print_usage();
            Err(format!("unknown subcommand `{other}`").into())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use folo_data::world::{Action, Environment};

    #[test]
    fn poe2_sim_is_deterministic_and_emits_valid_boxes() {
        let cfg = sim::Poe2BossArenaEnv::default_config(64, 24);
        let mut e1 = sim::Poe2BossArenaEnv::new(cfg.clone());
        let mut e2 = sim::Poe2BossArenaEnv::new(cfg);
        let r1 = e1.reset(12345);
        let r2 = e2.reset(12345);
        assert_eq!(r1.frame.data, r2.frame.data);
        assert_eq!(e1.render_boxes(), e2.render_boxes());
        assert!(e1.render_boxes().iter().any(|b| b.class_id == 0), "hero box present");
        assert!(e1.render_boxes().iter().any(|b| b.class_id == 1), "enemy box present");

        let mut seen_aoe = false;
        let mut seen_proj = false;
        for step in 0..20 {
            let a = if step % 3 == 0 { e1.oracle_action() } else { Action::Discrete((step % 8) as u32) };
            let o1 = e1.step(&a);
            let o2 = e2.step(&a);
            assert_eq!(o1.frame.data, o2.frame.data);
            assert_eq!(o1.reward.to_bits(), o2.reward.to_bits());
            assert_eq!(o1.done, o2.done);
            let boxes = e1.render_boxes();
            for b in &boxes {
                assert!(b.class_id < NUM_CLASSES as u32);
                assert!(b.cx >= 0.0 && b.cx <= 1.0 && b.cy >= 0.0 && b.cy <= 1.0);
                assert!(b.w > 0.0 && b.w <= 1.0 && b.h > 0.0 && b.h <= 1.0);
                if b.class_id == 2 {
                    seen_aoe = true;
                }
                if b.class_id == 3 {
                    seen_proj = true;
                }
            }
            if o1.done.is_done() {
                break;
            }
        }
        assert!(seen_aoe || seen_proj, "boss must spawn AoE telegraphs or projectiles");
    }

    #[test]
    fn tactical_threat_risk_ranks_aoe_and_low_hp_higher() {
        let calm = vec![(0, 0.50, 0.46, 0.08, 0.10), (1, 0.85, 0.20, 0.10, 0.10)];
        let slam = vec![(0, 0.50, 0.46, 0.08, 0.10), (2, 0.52, 0.47, 0.22, 0.20)];
        let r_calm = tactical_threat_risk(&calm, 0.90);
        let r_slam_hi = tactical_threat_risk(&slam, 0.90);
        let r_slam_lo = tactical_threat_risk(&slam, 0.25);
        assert!(r_slam_hi > r_calm + 0.5);
        assert!(r_slam_lo > r_slam_hi);
    }

    #[test]
    fn poe2_objectives_compile_against_class_names() {
        let classes: Vec<String> = CLASS_NAMES.iter().map(|s| (*s).to_string()).collect();
        let scorer = folo_omni::ObjectAwareBranchScorer::new(poe2_objectives(), &classes, NUM_CLASSES);
        assert!(scorer.is_ok(), "poe2_objectives should validate cleanly: {scorer:?}");
    }
}
