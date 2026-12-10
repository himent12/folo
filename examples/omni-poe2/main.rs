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

use std::path::{Path, PathBuf};
use std::str::FromStr;

use folo_api::OmniPlanObjective;
use folo_data::world::ActionSpace;
use serde::{Deserialize, Serialize};
use serde_json::Value;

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

/// Selected terminal critic checkpoint for `eval` and `video-infer`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CriticPath {
    None,
    ActorCritic(PathBuf),
    ValueHead(PathBuf),
}

/// Resolve `--actor-critic` / `--value-head` flags cleanly:
/// - Rejects passing both flags explicitly (mutually exclusive).
/// - Fails loudly if an explicitly supplied path does not exist as a file.
/// - When `--value-head` is explicitly passed, skips auto-discovering `omni_actor_critic_poe2.folo`.
/// - When neither is passed, auto-discovers `omni_actor_critic_poe2.folo`, then `value_head_poe2.folo`.
pub fn resolve_critic_path(
    args: &[String],
    out_dir: &Path,
) -> Result<CriticPath, Box<dyn std::error::Error>> {
    let explicit_ac = parse_arg_str(args, "--actor-critic")?.map(PathBuf::from);
    let explicit_vh = parse_arg_str(args, "--value-head")?.map(PathBuf::from);
    match (explicit_ac, explicit_vh) {
        (Some(_), Some(_)) => {
            Err("flags `--actor-critic` and `--value-head` are mutually exclusive; specify at most one"
                .into())
        }
        (Some(path), None) => {
            if !path.is_file() {
                return Err(format!("explicit `--actor-critic` file not found: `{}`", path.display()).into());
            }
            Ok(CriticPath::ActorCritic(path))
        }
        (None, Some(path)) => {
            if !path.is_file() {
                return Err(format!("explicit `--value-head` file not found: `{}`", path.display()).into());
            }
            Ok(CriticPath::ValueHead(path))
        }
        (None, None) => {
            let default_ac = out_dir.join("omni_actor_critic_poe2.folo");
            if default_ac.is_file() {
                return Ok(CriticPath::ActorCritic(default_ac));
            }
            let default_vh = out_dir.join("value_head_poe2.folo");
            if default_vh.is_file() {
                return Ok(CriticPath::ValueHead(default_vh));
            }
            Ok(CriticPath::None)
        }
    }
}

/// Return `v` if finite, else `0.0` so non-finite values never leak into JSON telemetry or reports.
pub fn finite_f64(v: f64) -> f64 {
    if v.is_finite() { v } else { 0.0 }
}

/// Return `v` if finite, else `0.0`.
pub fn finite_f32(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

/// Argmax over branch scores that maps any non-finite (`NaN`/`±Inf`) score to `f64::NEG_INFINITY`
/// so a `NaN` or `+Inf` branch can never beat valid finite scores.
pub fn argmax_finite(scores: &[f64]) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = f64::NEG_INFINITY;
    for (i, &s) in scores.iter().enumerate() {
        let v = if s.is_finite() { s } else { f64::NEG_INFINITY };
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx
}

fn find_json_null_path(val: &Value, path: &str) -> Option<String> {
    match val {
        Value::Null => Some(path.to_string()),
        Value::Array(items) => {
            for (i, item) in items.iter().enumerate() {
                if let Some(found) = find_json_null_path(item, &format!("{path}[{i}]")) {
                    return Some(found);
                }
            }
            None
        }
        Value::Object(map) => {
            for (k, v) in map {
                let child = if path.is_empty() { k.clone() } else { format!("{path}.{k}") };
                if let Some(found) = find_json_null_path(v, &child) {
                    return Some(found);
                }
            }
            None
        }
        _ => None,
    }
}

/// Serialize a report/telemetry struct with no optional fields and fail if any `NaN`/`Inf` float
/// serialized as JSON `null`.
pub fn serialize_finite_json_pretty<T: Serialize>(value: &T) -> Result<String, Box<dyn std::error::Error>> {
    let json_val = serde_json::to_value(value)?;
    if let Some(null_path) = find_json_null_path(&json_val, "") {
        return Err(format!("refusing to write non-finite float (JSON null) at `{null_path}`").into());
    }
    Ok(serde_json::to_string_pretty(&json_val)?)
}

/// Scalar PoE2 tactical danger around the center-tracked hero in `[0.0, 2.5]` computed from
/// normalized entity boxes `(class_id, cx, cy, w, h)` and optional `hp_pct in [0, 1]`.
pub fn tactical_threat_risk(boxes: &[(u32, f32, f32, f32, f32)], hp_pct: f32) -> f32 {
    // Anchor hero near center (PoE2 camera tracks the hero at ~(0.50, 0.46)).
    let (mut px, mut py) = (0.50f32, 0.46f32);
    let mut best_center_d = f32::INFINITY;
    for &(cls, cx, cy, w, h) in boxes {
        if !cx.is_finite() || !cy.is_finite() || !w.is_finite() || !h.is_finite() {
            continue;
        }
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
        if !cx.is_finite() || !cy.is_finite() || !w.is_finite() || !h.is_finite() || w < 0.0 || h < 0.0 {
            continue;
        }
        let dist = (cx - px).hypot(cy - py);
        if !dist.is_finite() {
            continue;
        }
        let risk = match cls {
            // 2: aoe_hazard (telegraphed slam zones & ground pools)
            2 => {
                let rad = 0.5 * w.hypot(h).max(0.08);
                let inside = (1.0 - (dist / (rad + 0.12)).min(1.0)).powf(1.3);
                (inside > 0.02).then_some(1.65 * inside)
            }
            // 3: projectile (incoming bolts/orbs/beams)
            3 => {
                let prox = (1.0 - (dist / 0.28).min(1.0)).powi(2);
                (prox > 0.02).then_some(1.20 * prox)
            }
            // 1: enemy (boss/elite melee pressure)
            1 => {
                let rad = 0.5 * w.max(h);
                let prox = (1.0 - ((dist - rad * 0.5).max(0.0) / 0.25).min(1.0)).powf(1.5);
                (prox > 0.02).then(|| {
                    let boss_boost = if w * h > 0.022 { 1.35 } else { 0.80 };
                    boss_boost * prox
                })
            }
            _ => None,
        };
        if let Some(r) = risk
            && r.is_finite()
        {
            risks.push(r);
        }
    }
    if risks.is_empty() {
        return 0.0;
    }
    risks.sort_by(|a, b| b.total_cmp(a));
    let top = risks[0];
    let rest: f32 = risks[1..].iter().sum();
    let hp = if hp_pct.is_finite() { hp_pct.clamp(0.0, 1.0) } else { 0.8 };
    let hp_mult = if hp < 0.35 {
        1.35
    } else if hp < 0.60 {
        1.12
    } else {
        1.0
    };
    let total = ((top + 0.28 * rest) * hp_mult).clamp(0.0, 2.5);
    if total.is_finite() { total } else { 0.0 }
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

    #[test]
    fn resolve_critic_path_honors_explicit_flags_and_rejects_missing_or_both() {
        let td = folo_test_support::TestDir::new("poe2-critic-resolve");
        let out_dir = td.path();
        let default_ac = out_dir.join("omni_actor_critic_poe2.folo");
        let default_vh = out_dir.join("value_head_poe2.folo");
        let custom_vh = out_dir.join("custom_vh.folo");
        let missing = out_dir.join("does_not_exist.folo");

        // Empty out_dir -> auto-discovers None.
        assert_eq!(resolve_critic_path(&[], out_dir).unwrap(), CriticPath::None);

        // Only default value head exists -> auto-discovers ValueHead.
        std::fs::write(&default_vh, b"vh").unwrap();
        assert_eq!(resolve_critic_path(&[], out_dir).unwrap(), CriticPath::ValueHead(default_vh.clone()));

        // Both defaults exist -> auto-discovers ActorCritic by default.
        std::fs::write(&default_ac, b"ac").unwrap();
        assert_eq!(resolve_critic_path(&[], out_dir).unwrap(), CriticPath::ActorCritic(default_ac.clone()));

        // Explicit --value-head MUST NOT auto-discover default ActorCritic!
        std::fs::write(&custom_vh, b"custom").unwrap();
        let args_vh = vec!["--value-head".to_string(), custom_vh.display().to_string()];
        assert_eq!(resolve_critic_path(&args_vh, out_dir).unwrap(), CriticPath::ValueHead(custom_vh.clone()));

        // Explicit missing --actor-critic or --value-head MUST fail loudly (never fall back to None).
        let args_missing_ac = vec!["--actor-critic".to_string(), missing.display().to_string()];
        assert!(resolve_critic_path(&args_missing_ac, out_dir).is_err());
        let args_missing_vh = vec!["--value-head".to_string(), missing.display().to_string()];
        assert!(resolve_critic_path(&args_missing_vh, out_dir).is_err());

        // Passing both explicitly MUST error as mutually exclusive.
        let args_both = vec![
            "--actor-critic".to_string(),
            default_ac.display().to_string(),
            "--value-head".to_string(),
            custom_vh.display().to_string(),
        ];
        let err = resolve_critic_path(&args_both, out_dir).unwrap_err().to_string();
        assert!(err.contains("mutually exclusive"), "unexpected error: {err}");
    }

    #[test]
    fn argmax_finite_rejects_nan_and_inf_and_strict_json_blocks_nulls() {
        assert_eq!(argmax_finite(&[-10.0, f64::NAN, f64::INFINITY, -2.5]), 3);
        assert_eq!(argmax_finite(&[f64::NAN, f64::NEG_INFINITY, f64::INFINITY]), 0);
        assert_eq!(argmax_finite(&[0.2, 0.9, 0.5]), 1);

        let risk = tactical_threat_risk(
            &[(0, f32::NAN, 0.46, 0.1, 0.1), (2, 0.50, 0.46, f32::INFINITY, 0.2), (1, 0.55, 0.46, 0.1, 0.1)],
            f32::NAN,
        );
        assert!(risk.is_finite() && (0.0..=2.5).contains(&risk));

        #[derive(Serialize)]
        struct Sample {
            ok: f64,
            bad: f64,
        }
        assert!(serialize_finite_json_pretty(&Sample { ok: 1.0, bad: f64::NAN }).is_err());
        assert!(serialize_finite_json_pretty(&Sample { ok: 1.0, bad: f64::INFINITY }).is_err());
        assert!(serialize_finite_json_pretty(&Sample { ok: 1.0, bad: 2.5 }).is_ok());
    }
}
