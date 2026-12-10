//! Path of Exile 2 (PoE2) Vision + World + Imagination RL/MPC Bot example for FOLO-Omni.
//!
//! Runs the complete six-stage pipeline on real PoE2 boss/endgame gameplay footage (4 Hz, 192×192)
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
//! 6. `live` — Run the strictly read-only real-time PoE2 Tactical Co-Pilot RPC engine
//!    (`--stdin-frames` binary `FLV1`/`FLR1` streaming for `scripts/live_poe2_hud.py`, or
//!    `--benchmark-ticks <N>` latency benchmarking) with zero OS input injection and zero
//!    game memory reading.

mod eval;
mod live;
mod pack;
mod sim;
mod sim_eval;
mod train;
mod video_infer;

use std::path::{Path, PathBuf};
use std::str::FromStr;

use folo_api::OmniPlanObjective;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::ActionSpace;
use folo_nn::Module;
use folo_omni::{
    BatchedOmniRolloutEngine, BatchedPriorMode, FoloOmniModel, FuturePyramid, OmniActorCritic,
    OmniRlFeatureMode, extract_rl_features_from_batched_state_mode, extract_rl_features_from_future_mode,
    load_omni_weights,
};
use folo_world::WorldValueHead;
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

/// Validate a subdirectory name flag (`--dataset-subdir`, `--out-subdir`, `--demo-subdir`) as a
/// single relative `Component::Normal` segment with no path separators, traversal, or drive prefix.
pub fn validate_subdir_name(flag: &str, name: &str) -> Result<String, Box<dyn std::error::Error>> {
    if name.is_empty()
        || name.contains('/')
        || name.contains('\\')
        || name.contains('\0')
        || name.contains(':')
    {
        return Err(format!(
            "invalid `{flag}` value `{name}`: expected a single relative directory name without path separators or drive prefixes"
        )
        .into());
    }
    let mut comps = Path::new(name).components();
    match (comps.next(), comps.next()) {
        (Some(std::path::Component::Normal(_)), None) => Ok(name.to_string()),
        _ => Err(format!(
            "invalid `{flag}` value `{name}`: expected a single normal directory name (no `.`, `..`, or absolute paths)"
        )
        .into()),
    }
}

/// Initialize the execution device, optionally requesting cooperative-matrix tensor cores BEFORE
/// `folo_gpu::init()` on GPU.
pub fn init_device(device_str: &str, tensor_cores: bool) -> Result<Device, Box<dyn std::error::Error>> {
    match device_str {
        "cpu" => Ok(Device::Cpu),
        "gpu" => {
            if tensor_cores {
                folo_gpu::request_tensor_cores();
            }
            folo_gpu::init()?;
            Ok(Device::Gpu(0))
        }
        other => Err(format!("invalid --device `{other}` (expected `gpu` or `cpu`)").into()),
    }
}

pub(crate) fn format_vram_stats_values(
    peak_live_bytes: u64,
    dedicated_bytes: u64,
    live_bytes: u64,
    pooled_bytes: u64,
    pressure_trims: u64,
) -> String {
    const MIB: f64 = 1024.0 * 1024.0;
    let peak_mib = peak_live_bytes as f64 / MIB;
    let live_mib = live_bytes as f64 / MIB;
    let pooled_mib = pooled_bytes as f64 / MIB;
    if dedicated_bytes > 0 {
        let total_mib = dedicated_bytes as f64 / MIB;
        format!(
            "VRAM peak_live={peak_mib:.1} MiB / total={total_mib:.1} MiB (live={live_mib:.1} MiB, pooled={pooled_mib:.1} MiB, trims={pressure_trims})"
        )
    } else {
        format!(
            "VRAM peak_live={peak_mib:.1} MiB (live={live_mib:.1} MiB, pooled={pooled_mib:.1} MiB, trims={pressure_trims})"
        )
    }
}

/// Format GPU VRAM telemetry (peak live, live, pooled, and dedicated total in MiB when known) on GPU.
pub fn format_vram_stats(device: Device) -> Option<String> {
    folo_gpu::context_for(device).map(|c| {
        let s = c.vram_stats();
        format_vram_stats_values(
            s.peak_live_bytes,
            s.dedicated_bytes,
            s.live_bytes,
            s.pooled_bytes,
            s.pressure_trims,
        )
    })
}

/// Load a `FoloOmniModel` onto `device` in eval mode, optionally converting to `DType::F16` on GPU
/// when `folo_core::backend::computes_f16(device)` is supported. Returns `(model, is_f16)`.
pub fn load_omni_model_on_device(
    path: &Path,
    device: Device,
    want_f16: bool,
    warn_on_fallback: bool,
) -> Result<(FoloOmniModel, bool), Box<dyn std::error::Error>> {
    let (mut m, _) = load_omni_weights(path)?;
    if !device.is_cpu() {
        m.to_device(device)?;
    }
    let use_f16 = if want_f16 {
        if !device.is_cpu() && folo_core::backend::computes_f16(device) {
            m.to_dtype(DType::F16)?;
            true
        } else {
            if warn_on_fallback {
                eprintln!(
                    "  [WARN] --f16 requested, but device {device:?} lacks native F16 compute; keeping F32."
                );
            }
            false
        }
    } else {
        m.weight_dtype() == DType::F16
    };
    m.eval();
    Ok((m, use_f16))
}

/// Return whether cooperative-matrix GPU tensor cores are actually active on `device`.
pub fn gpu_tensor_cores_active(device: Device) -> bool {
    folo_gpu::context_for(device).is_some_and(|c| c.tensor_cores())
}

/// Format a concise precision badge (`F16+TC`, `F16`, `F32`) from `(using_f16, tc_active)`.
pub(crate) fn format_precision_label(using_f16: bool, tc_active: bool) -> String {
    match (using_f16, tc_active) {
        (true, true) => "F16+TC".to_string(),
        (true, false) => "F16".to_string(),
        (false, _) => "F32".to_string(),
    }
}

/// Concise precision badge label (`F16+TC`, `F16`, `F32`) reflecting actual active GPU tensor cores.
pub fn precision_label(using_f16: bool, device: Device) -> String {
    let tc_active = gpu_tensor_cores_active(device);
    format_precision_label(using_f16, tc_active)
}

/// Concise RL/critic runtime badge label for telemetry & logs.
pub fn rl_mode_label(ac_opt: Option<&OmniActorCritic>, vh_opt: Option<&WorldValueHead>) -> String {
    if let Some(ac) = ac_opt {
        let cfg = ac.config();
        let feat = match cfg.feature_mode {
            OmniRlFeatureMode::GeoSpatial => "GeoSpatial",
            OmniRlFeatureMode::LegacyPool => "LegacyPool",
        };
        let crit = if cfg.use_q_critic { "Q-Critic" } else { "V-Critic" };
        format!("{feat} {crit} ({}b)", cfg.twohot.num_bins)
    } else if vh_opt.is_some() {
        "TD(lambda) ValueHead".to_string()
    } else {
        "Reward-Only MPC".to_string()
    }
}

/// Canonical string label for [`BatchedPriorMode`].
pub fn prior_mode_label(mode: BatchedPriorMode) -> String {
    match mode {
        BatchedPriorMode::FuturePyramidReuse => "future_pyramid_reuse".to_string(),
        BatchedPriorMode::FullEncode => "full_encode".to_string(),
    }
}

pub(crate) fn can_use_fast_future_rl_features(
    batched: &BatchedOmniRolloutEngine<FoloOmniModel>,
    last_future: Option<&FuturePyramid>,
    prev_future_f3: Option<&Tensor>,
) -> bool {
    if batched.prior_mode() != BatchedPriorMode::FuturePyramidReuse {
        return false;
    }
    let Some(fp) = last_future else {
        return false;
    };
    let Some(state_fp) = batched.state().last_future.as_ref() else {
        return false;
    };
    let b = batched.batch_size();
    if fp.f3.dims().first() != Some(&b)
        || fp.f4.dims().first() != Some(&b)
        || fp.f5.dims().first() != Some(&b)
    {
        return false;
    }
    if fp.f3.id() != state_fp.f3.id()
        || fp.f3.storage_version() != state_fp.f3.storage_version()
        || fp.f4.id() != state_fp.f4.id()
        || fp.f4.storage_version() != state_fp.f4.storage_version()
        || fp.f5.id() != state_fp.f5.id()
        || fp.f5.storage_version() != state_fp.f5.storage_version()
    {
        return false;
    }
    let need_prev = batched.omni_model().config().context_len >= 2;
    match prev_future_f3 {
        Some(prev) => {
            prev.dims().first() == Some(&b) && prev.dims() == fp.f3.dims() && prev.device() == fp.f3.device()
        }
        None => !need_prev,
    }
}

/// Evaluate batched terminal critic values `[B]` in strict `F32` (under `with_autocast(false)`),
/// supporting both v1 (`LegacyPool` V-critic) and v2 (`GeoSpatial + SimNorm + 65-bin Q-Critic`)
/// `OmniActorCritic` checkpoints as well as `WorldValueHead` on both `F32` and `F16` world models.
///
/// When `batched.prior_mode() == BatchedPriorMode::FuturePyramidReuse` and `last_future` (matching
/// `batched.state().last_future` with batch size `B`, plus matching `prev_future_f3` whenever
/// `context_len >= 2`) are supplied, reuses `FuturePyramid` directly via
/// [`extract_rl_features_from_future_mode`] with zero redundant perception passes; otherwise falls
/// back cleanly to [`extract_rl_features_from_batched_state_mode`].
pub fn eval_batched_critic_values(
    ac_opt: Option<&OmniActorCritic>,
    vh_opt: Option<&WorldValueHead>,
    batched: &BatchedOmniRolloutEngine<FoloOmniModel>,
    last_future: Option<&FuturePyramid>,
    prev_future_f3: Option<&Tensor>,
) -> Result<Vec<f64>, Box<dyn std::error::Error>> {
    let b = batched.batch_size();
    let _ng = no_grad();
    if let Some(ac) = ac_opt {
        let vals = folo_core::with_autocast(false, || -> folo_omni::Result<Vec<f32>> {
            let omni = batched.omni_model();
            let mode = ac.config().feature_mode;
            let use_fast_future = can_use_fast_future_rl_features(batched, last_future, prev_future_f3);
            let feats = if use_fast_future {
                extract_rl_features_from_future_mode(
                    omni,
                    last_future.expect("checked by can_use_fast_future_rl_features"),
                    prev_future_f3,
                    batched.state().memory.as_ref(),
                    mode,
                )?
            } else {
                extract_rl_features_from_batched_state_mode(omni, batched.state(), None, mode)?
            };
            let v = ac.predict_value(feats.as_tensor())?;
            Ok(v.to_dtype(DType::F32)?.to_device(Device::Cpu)?.to_vec::<f32>()?)
        })?;
        return Ok(vals.into_iter().map(f64::from).collect());
    }
    if let Some(vh) = vh_opt {
        let vals = folo_core::with_autocast(false, || -> Result<Vec<f32>, Box<dyn std::error::Error>> {
            let v = vh.predict_value(&batched.state().context)?;
            Ok(v.to_dtype(DType::F32)?.to_device(Device::Cpu)?.to_vec::<f32>()?)
        })?;
        return Ok(vals.into_iter().map(f64::from).collect());
    }
    Ok(vec![0.0; b])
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
         \x20 live         Run real-time read-only Co-Pilot RPC engine (--stdin-frames / --benchmark-ticks)\n\
         \n\
         Common options:\n\
         \x20 --work-dir <DIR>         Working directory outside git (default: work-omni-poe2)\n\
         \x20 --dataset-subdir <NAME>  Dataset subdirectory under --work-dir (default: dataset / sim_dataset)\n\
         \x20 --out-subdir <NAME>      Output subdirectory inside --work-dir (default: out / out_sim)\n\
         \x20 --device <gpu|cpu>       Execution device (default: gpu)\n\
         \x20 --tensor-cores           Request GPU cooperative-matrix Tensor Cores before init\n\
         \x20 --f16                    Convert FoloOmniModel to F16 on GPU (eval/sim-eval/video-infer; critic stays F32)"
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
        Some("live") => live::run_live(&args[1..]),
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

    #[test]
    fn eval_batched_critic_values_supports_v1_legacy_and_v2_geospatial_q_critic() {
        use folo_core::rng::Rng;
        use folo_data::Image;
        use folo_omni::{OmniActorCriticConfig, OmniModelConfig, OmniScale};
        use folo_world::{OdeSolver, SampleConfig, WorldActionConfig};

        let action_cfg = WorldActionConfig::from_action_space(&action_space()).unwrap();
        let mcfg = OmniModelConfig::new(OmniScale::TinyTest, [32, 32], NUM_CLASSES, 2, action_cfg)
            .with_class_names(CLASS_NAMES.iter().map(|s| (*s).to_string()).collect())
            .with_reward_done(true)
            .with_iou_head(true)
            .with_object_prior(true)
            .with_predictive_fusion(true);
        let model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(11)).unwrap();

        let ac_v1_cfg = OmniActorCriticConfig::for_model(&mcfg).with_hidden_dim(32).with_num_critics(2);
        let ac_v1 = OmniActorCritic::new(ac_v1_cfg, &mut Rng::seed(12)).unwrap();
        assert_eq!(rl_mode_label(Some(&ac_v1), None), "LegacyPool V-Critic (255b)");

        let ac_v2_cfg = OmniActorCriticConfig::sota_for_model(&mcfg).with_hidden_dim(32).with_num_critics(2);
        let ac_v2 = OmniActorCritic::new(ac_v2_cfg, &mut Rng::seed(13)).unwrap();
        assert_eq!(rl_mode_label(Some(&ac_v2), None), "GeoSpatial Q-Critic (65b)");

        let sample_cfg = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
        let frame = Image::from_raw(32, 32, vec![96u8; 32 * 32 * 3]).unwrap();
        let ctx_frames = [frame.clone(), frame];
        let ctx_acts = [Action::Discrete(0)];
        let step_acts = [Action::Discrete(0), Action::Discrete(5)];

        for prior_mode in [BatchedPriorMode::FuturePyramidReuse, BatchedPriorMode::FullEncode] {
            let mut batched =
                BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), sample_cfg, 2, 42)
                    .unwrap()
                    .with_prior_mode(prior_mode);
            batched.reset_broadcast(&ctx_frames, &ctx_acts, Some(7)).unwrap();
            let s1 = batched.step_batch(&step_acts).unwrap();
            let prev_f3 = s1.future_pyramid.as_ref().map(|fp| fp.f3.clone());
            let s2 = batched.step_batch(&step_acts).unwrap();
            let last_fp = s2.future_pyramid.as_ref();

            for ac in [&ac_v1, &ac_v2] {
                // Fast FuturePyramid path (when FuturePyramidReuse) + batched-state fallback path.
                let vals_fast =
                    eval_batched_critic_values(Some(ac), None, &batched, last_fp, prev_f3.as_ref()).unwrap();
                assert_eq!(vals_fast.len(), 2);
                assert!(vals_fast.iter().all(|v| v.is_finite()));

                let vals_state = eval_batched_critic_values(Some(ac), None, &batched, None, None).unwrap();
                assert_eq!(vals_state.len(), 2);
                assert!(vals_state.iter().all(|v| v.is_finite()));
            }
            let zeros = eval_batched_critic_values(None, None, &batched, last_fp, prev_f3.as_ref()).unwrap();
            assert_eq!(zeros, vec![0.0, 0.0]);

            if prior_mode == BatchedPriorMode::FuturePyramidReuse {
                assert!(can_use_fast_future_rl_features(&batched, last_fp, prev_f3.as_ref()));
                // Stale FuturePyramid from an earlier step must NOT pass ID check, and must fall back cleanly.
                assert!(!can_use_fast_future_rl_features(
                    &batched,
                    s1.future_pyramid.as_ref(),
                    prev_f3.as_ref()
                ));
                let vals_stale = eval_batched_critic_values(
                    Some(&ac_v2),
                    None,
                    &batched,
                    s1.future_pyramid.as_ref(),
                    prev_f3.as_ref(),
                )
                .unwrap();
                assert_eq!(vals_stale.len(), 2);
                assert!(vals_stale.iter().all(|v| v.is_finite()));

                // Mismatched batch dimension on prev_future_f3 or last_future must fall back cleanly.
                let bad_prev = prev_f3.as_ref().unwrap().narrow(0, 0, 1).unwrap();
                assert!(!can_use_fast_future_rl_features(&batched, last_fp, Some(&bad_prev)));
                let vals_bad_prev =
                    eval_batched_critic_values(Some(&ac_v2), None, &batched, last_fp, Some(&bad_prev))
                        .unwrap();
                assert_eq!(vals_bad_prev.len(), 2);
                assert!(vals_bad_prev.iter().all(|v| v.is_finite()));

                let fp_ref = last_fp.unwrap();
                let bad_fp = FuturePyramid {
                    f3: fp_ref.f3.narrow(0, 0, 1).unwrap(),
                    f4: fp_ref.f4.narrow(0, 0, 1).unwrap(),
                    f5: fp_ref.f5.narrow(0, 0, 1).unwrap(),
                };
                assert!(!can_use_fast_future_rl_features(&batched, Some(&bad_fp), prev_f3.as_ref()));
                let vals_bad_fp =
                    eval_batched_critic_values(Some(&ac_v2), None, &batched, Some(&bad_fp), prev_f3.as_ref())
                        .unwrap();
                assert_eq!(vals_bad_fp.len(), 2);
                assert!(vals_bad_fp.iter().all(|v| v.is_finite()));
            } else {
                assert!(!can_use_fast_future_rl_features(&batched, last_fp, prev_f3.as_ref()));
            }
        }
    }

    #[test]
    fn validate_subdir_name_rejects_traversal_separators_drives_and_accepts_simple_names() {
        for ok in ["dataset_v2", "dataset.v2", "out_sim", "video_demo-2"] {
            assert_eq!(validate_subdir_name("--dataset-subdir", ok).unwrap(), ok);
        }
        for bad in ["", ".", "..", "../escape", "/abs/path", "a/b", "a\\b", "C:\\foo", "dataset_v2/"] {
            assert!(
                validate_subdir_name("--dataset-subdir", bad).is_err(),
                "expected `{bad}` to be rejected"
            );
        }
    }

    #[test]
    fn precision_label_and_vram_stats_formatting() {
        assert_eq!(format_precision_label(true, true), "F16+TC");
        assert_eq!(format_precision_label(true, false), "F16");
        assert_eq!(format_precision_label(false, true), "F32");
        assert_eq!(format_precision_label(false, false), "F32");
        assert_eq!(precision_label(true, Device::Cpu), "F16");
        assert_eq!(precision_label(false, Device::Cpu), "F32");

        let unknown_total = format_vram_stats_values(512 * 1024 * 1024, 0, 256 * 1024 * 1024, 0, 1);
        assert!(unknown_total.contains("peak_live=512.0 MiB"));
        assert!(
            !unknown_total.contains("total="),
            "must omit total when dedicated_bytes==0: {unknown_total}"
        );

        let known_total = format_vram_stats_values(
            512 * 1024 * 1024,
            16 * 1024 * 1024 * 1024,
            256 * 1024 * 1024,
            128 * 1024 * 1024,
            2,
        );
        assert!(known_total.contains("/ total=16384.0 MiB"));
    }
}
